"""Known motion through the actual OpenGL splat shaders. No neural runtime needed."""

import unittest
from types import SimpleNamespace

import moderngl as gl
import numpy as np

from studio.assets import ROOT
from studio.avatar import Basis
from studio.creator import rest_mesh
from studio.dlss_assets import SIZE
from studio.dlss_view import DlssPass
from studio.metrics import FrameTiming
from studio.renderer import BACKGROUND_VERT, HeadRenderer
from studio.texture import normals
from studio.video import Enhanced
from tests.fixtures import sample_avatar


class Echo:
    """Complete immediately, like the offline renderer, preserving the captured pose."""

    result = None
    accept = True

    def offer(self, frame):
        if self.accept:
            self.result = Enhanced(frame, frame.rgb, 0)
        return self.accept

    def take(self):
        value, self.result = self.result, None
        return value

    def available(self):
        return self.result is None


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            ctx = gl.create_standalone_context(require=330)
        except (ValueError, OSError, RuntimeError, gl.Error) as exc:
            raise unittest.SkipTest(f"Offscreen OpenGL unavailable: {exc}") from exc
        cls.addClassCleanup(ctx.release)
        cls.scene = HeadRenderer()
        cls.scene.configure()
        cls.scene.initialize_buffers(ctx)
        avatar = sample_avatar(with_hair=True)
        cls.rest = rest_mesh(avatar)
        cls.scene.set_avatar(avatar, True, cls.rest)
        cls.post = DlssPass(ctx, BACKGROUND_VERT, native=True)
        cls.fb = ctx.simple_framebuffer((SIZE, SIZE), components=3)

    def setUp(self):
        self.scene.reset()
        self.scene.mirror = True
        self.post.reset()
        self.worker = Echo()

    def render(self, tick, mesh=None):
        self.scene.submit(mesh or self.rest, FrameTiming(tick, tick / 30, (0.0, 0.0, 0.0)))
        self.post.draw(self.scene, self.fb, self.worker, 1.0)
        result = self.post.draw(self.scene, self.fb, self.worker, 1.0)
        self.assertIsNotNone(result)
        self.assertEqual(self.scene.drawn_timing.number, tick)
        self.assertEqual(self.scene.ctx.error, "GL_NO_ERROR")
        return result.source.guides

    def test_idle_depth_and_cuts(self):
        first = self.render(0)
        self.assertEqual(first.shape, (SIZE, SIZE, 4))
        self.assertEqual(first.dtype, np.float32)
        self.assertFalse(first[:, :, :2].any())
        self.assertTrue(np.isfinite(first).all())
        self.assertLess(first[384, 384, 2], 0.49)
        self.assertTrue((first[:24, :, 2] == 1).all())
        self.assertLess(np.max(np.abs(self.render(1)[:, :, :2])), 0.02)
        self.scene.yaw = 0.07
        turned = self.render(2)
        self.assertLess(turned[384, 384, 0], -10.0)
        self.assertFalse(turned[:24, :, :2].any())
        self.scene.mirror = False
        self.assertFalse(self.render(3)[:, :, :2].any())
        self.scene.pitch = 0.05
        self.assertFalse(self.render(50)[:, :, :2].any())

    def test_mesh_antialiasing_resolves_and_releases_on_mode_switch(self):
        avatar = self.scene.avatar
        self.addCleanup(self.scene.set_avatar, avatar, True, self.rest)
        self.scene.set_avatar(avatar, False, self.rest)
        self.scene.submit(self.rest)
        self.scene.draw(self.fb)
        if self.scene.ctx.max_samples >= 4:
            self.assertEqual(self.scene.mesh_target.samples, 4)
            self.assertEqual(self.scene.mesh_target.size, self.fb.size)
        self.assertGreater(np.frombuffer(self.fb.read(components=3), "u1").std(), 5)
        self.assertEqual(self.scene.ctx.error, "GL_NO_ERROR")
        self.scene.set_avatar(avatar, True, self.rest)
        self.render(0)
        self.assertIsNone(self.scene.mesh_target)

    def test_native_readback_matches_moderngl(self):
        self.render(0)
        self.scene.yaw = 0.07
        guides = self.render(1)
        target = self.post.targets[self.post.index]
        color = target.read(components=3, alignment=1)
        geometry = target.read(attachment=1, components=4, dtype="f4")
        self.assertTrue(color == self.post.reference.rgb[::-1].tobytes())
        self.assertTrue(geometry == guides[::-1].tobytes())
        reader = self.post.motion.readback
        original = reader.gl
        self.addCleanup(setattr, reader, "gl", original)
        reader.gl = None
        fallback_rgb, fallback_guides = reader.read(target)
        np.testing.assert_array_equal(fallback_rgb, self.post.reference.rgb)
        np.testing.assert_array_equal(fallback_guides, guides)

    def test_age_reversal_and_motion_follow_the_presented_shape(self):
        self.addCleanup(self.scene.set_age, 0)
        self.render(0)
        initial = self.post.reference.rgb.copy()
        base = self.scene.vertices.copy()
        self.scene.set_age(100)
        velocity = self.render(1)
        self.assertGreater(np.linalg.norm(velocity[:, :, :2], axis=2).max(), 1.0)
        self.assertGreater(np.abs(initial.astype("f") - self.post.reference.rgb).mean(), 0.15)
        self.assertLess(np.abs(self.render(2)[:, :, :2]).max(), 0.02)
        self.scene.set_age(-100)
        self.render(3)
        self.assertGreater(np.linalg.norm(self.scene.vertices - base, axis=1).max(), 0.002)
        self.scene.set_age(0)
        self.render(4)
        np.testing.assert_array_equal(self.scene.vertices, base)
        np.testing.assert_array_equal(self.post.reference.rgb, initial)

    def test_community_readback_keeps_original_and_result_paired(self):
        post = DlssPass(self.scene.ctx, BACKGROUND_VERT)
        self.scene.submit(self.rest, FrameTiming(2, 0.05, (0.0, 0.0, 0.0)))
        post.draw(self.scene, self.fb, self.worker, 1.0)
        result = post.draw(self.scene, self.fb, self.worker, 1.0)
        self.assertIsNone(result.source.guides)
        self.assertEqual(self.scene.drawn_timing.number, 2)
        raw = post.targets[post.index].read(components=3, alignment=1)
        self.assertTrue(result.source.rgb[::-1].tobytes() == raw)
        self.assertEqual(self.scene.ctx.error, "GL_NO_ERROR")

    def test_overlapped_frames_match_serial_motion_and_timing(self):
        # A two-frame gap exceeds the cut threshold. Motion must refer to
        # the previous submission even while its result is still in flight.
        expected = []
        for tick in (0, 10, 20):
            self.scene.yaw = tick * 0.005
            expected.append(self.render(tick).copy())
        self.post.reset()
        submissions = []

        def enqueue(frame):
            submissions.append(frame)
            return True

        self.worker.offer = enqueue
        for tick in (0, 10, 20):
            self.scene.yaw = tick * 0.005
            self.scene.submit(self.rest, FrameTiming(tick, tick / 30, (0.0, 0.0, 0.0)))
            self.post.draw(self.scene, self.fb, self.worker, 1.0)
        self.assertEqual(len(submissions), 2)
        for i in range(3):
            source = submissions[i]
            self.worker.result = Enhanced(source, source.rgb, 0)
            result = self.post.draw(self.scene, self.fb, self.worker, 1.0)
            self.assertIs(result.source, source)
            self.assertEqual(self.scene.drawn_timing.number, 10 * i)
            target = self.post.targets[self.post.index]
            self.assertTrue(target.read(components=3) == source.rgb[::-1].tobytes())
            np.testing.assert_array_equal(source.guides, expected[i])
            if i == 0:
                self.post.draw(self.scene, self.fb, self.worker, 1.0)
                self.assertEqual(len(submissions), 3)
        self.assertFalse(self.post.pending)

    def test_zoom_and_skipped_pose(self):
        self.render(0)
        # A dropped submission must not change the reference for the next accepted pose.
        self.worker.accept = False
        self.scene.zoom = 0.95
        self.scene.submit(self.rest, FrameTiming(1, 1 / 30, (0.0, 0.0, 0.0)))
        self.post.draw(self.scene, self.fb, self.worker, 1.0)
        self.worker.accept = True
        self.scene.zoom = 1.06
        guides = self.render(2)
        y, x = np.mgrid[:SIZE, :SIZE]
        expected = (np.stack([x, y], axis=2) + 0.5 - SIZE / 2) * (1 / self.scene.zoom - 1)
        face = (abs(x - SIZE / 2) < 100) & (abs(y - SIZE / 2) < 100)
        error = np.abs(guides[:, :, :2] - expected)
        self.assertLess(np.percentile(error[face], 95), 0.06)
        # Hair beyond the opaque mesh must contribute velocity and device depth.
        target = self.post.targets[self.post.index]
        raw = target.read(attachment=-1, components=1, dtype="f4")
        opaque = np.frombuffer(raw, "f").reshape(SIZE, SIZE)[::-1]
        hair = (opaque == 1) & (guides[:, :, 2] < 0.65) & (abs(x - SIZE / 2) > 150)
        self.assertGreater(hair.sum(), 500)
        self.assertLess(np.median(error[hair]), 1.0)

    def test_expression_without_camera_motion(self):
        self.render(0)
        basis = Basis()
        with np.load(ROOT / "assets/expressions.npz") as poses:
            offset = np.einsum("i,ivc->vc", poses["MouthOpen"], basis.expr)
        vertices = self.rest.vertices + offset.astype("f") * np.float32([0.45, -0.45, -0.45])
        opened = SimpleNamespace(vertices=vertices, normals=normals(vertices, basis.faces))
        velocity = np.linalg.norm(self.render(1, opened)[:, :, :2], axis=2)
        self.assertGreater(np.percentile(velocity[420:570, 290:478], 95), 2.0)
        self.assertLess(np.median(velocity[160:230, 300:468]), 1.0)

    def test_refined_blink_and_lash_motion(self):
        from dataclasses import replace

        self.addCleanup(self.scene.set_avatar, self.scene.avatar, True, self.rest)
        light = np.zeros((29, 3), "f")
        light[0] = 1
        light[12] = [0.48, 0.49, 0.6]
        self.scene.set_avatar(
            replace(self.scene.avatar, refined=True, lighting=light), True, self.rest
        )
        self.render(0)
        original = self.scene.lash_points.copy()
        rig = Basis()
        with np.load(ROOT / "assets/expressions.npz") as poses:
            delta = np.einsum("i,ivc->vc", poses["BlinkLeft"] + poses["BlinkRight"], rig.expr)
        vertices = self.rest.vertices + delta.astype("f") * np.float32([1, -1, -1])
        closed = SimpleNamespace(vertices=vertices, normals=normals(vertices, rig.faces))
        guides = self.render(1, closed)
        self.assertTrue(np.isfinite(guides).all())
        self.assertGreater(np.max(np.abs(guides[240:380, 235:533, 1])), 3)
        self.assertGreater(np.linalg.norm(original - self.scene.lash_points, axis=2).max(), 0.002)
        expected = (self.scene.lash_points - self.scene.center) @ self.scene.matrix.T
        np.testing.assert_allclose(self.post.motion.lashes, expected, atol=1e-6)
        self.assertLess(np.max(np.abs(self.render(2, closed)[:, :, :2])), 0.02)
