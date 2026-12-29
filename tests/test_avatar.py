import json
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from studio.appearance import guide_mask, strand_direction
from studio.assets import MODELS, ROOT
from studio.avatar import Avatar, Basis, View, camera, fit, select_views
from studio.glb import export
from studio.groom import complete, long_strands, portrait
from studio.hair_mesh import ribbons
from studio.head import Parameters
from studio.lids import clean_lids, clean_profile_lids, lid_mask, margins
from studio.splats import FacialMotion, hair_gaussians, samples
from studio.strand_field import GUIDE, STEPS
from studio.texture import projection, raster, register_landmarks
from tests.fixtures import sample_avatar


class ProfileTests(unittest.TestCase):
    def test_capture_lighting_roundtrip(self):
        original = sample_avatar()
        light = np.zeros((29, 3), "f")
        light[0] = [0.97, 0.95, 0.91]
        light[12] = [0.42, 0.44, 0.53]
        light[-1] = [0.12, 0.08, 0.02]
        fitted = replace(original, refined=True, lighting=light)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibrated.npz"
            fitted.save(path)
            loaded = Avatar.portrait(path)
            np.testing.assert_array_equal(loaded.lighting, light)
            np.testing.assert_array_equal(loaded.texture, original.texture)
        for invalid in [light[:-1], light.astype("d"), light + np.inf, light + 9]:
            with self.assertRaises(ValueError):
                replace(fitted, lighting=invalid)

    def test_refinement_preserves_identity_and_only_retouches_lids_once(self):
        original = sample_avatar()
        skin = np.full((2048, 2048, 3), 170, "u1")
        np.testing.assert_array_equal(clean_lids(skin), skin)
        for eye in margins()[1]:
            for curve in eye:
                points = np.rint(curve * len(skin)).astype("i")
                cv2.polylines(skin, [points], False, (36, 22, 19), 4)
        before = skin.copy()
        old = replace(original, texture=skin, hair=np.empty((0, 11), "f"))
        new = portrait(old)
        np.testing.assert_array_equal(skin, before)
        self.assertTrue(new.refined)
        changed = (skin != new.texture).any(2)
        self.assertGreater(changed.sum(), 100)
        self.assertLess(changed.mean(), 0.02)
        self.assertFalse(changed[lid_mask(len(skin)) == 0].any())
        x, y = np.rint(margins()[1][:, :, 5:11].reshape(-1, 2) * len(skin)).astype("i").T
        self.assertGreater(new.texture[y, x].min(), 150)
        np.testing.assert_array_equal(new.identity, old.identity)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "portrait.npz"
            new.save(path)
            reopened = Avatar.portrait(path)
            self.assertTrue(reopened.refined)
            np.testing.assert_array_equal(new.texture, reopened.texture)

    def test_lash_cleanup_matches_skin_and_preserves_eyeshadow(self):
        skin = (170, 127, 105)
        deep = (78, 58, 43)
        for size in (1024, 2048):
            scale = size / 2048
            arcs = margins()[1][:, 0] * size
            for color in (skin, deep, (106, 57, 145), (130, 76, 67), (70, 110, 80)):
                with self.subTest(size=size, color=color):
                    texture = np.full((size, size, 3), deep if color == deep else skin, "u1")
                    for arc in arcs:
                        band = np.rint(arc - [0, 6 * scale]).astype("i")
                        lash = np.rint(arc - [0, 2 * scale]).astype("i")
                        cv2.polylines(texture, [band], False, color, round(16 * scale))
                        cv2.polylines(texture, [lash], False, (14, 9, 10), round(4 * scale))
                    cleaned = clean_lids(texture)
                    x, y = np.rint(arcs[:, 5:12].reshape(-1, 2) - [0, 2 * scale]).astype("i").T
                    self.assertLessEqual(np.abs(cleaned[y, x] - np.array(color)).max(), 9)

    def test_lid_cleanup_neutralizes_only_the_local_directional_response(self):
        original = sample_avatar()
        response = np.full((3, 512, 512, 4), 82, "u1")
        cleaned = clean_profile_lids(replace(original, response=response, refined=True))
        protected = lid_mask(512) > 0.5
        self.assertTrue(protected.any())
        self.assertTrue((cleaned.response[:, protected] == 128).all())
        self.assertTrue((cleaned.response[:, ~protected] == 82).all())
        self.assertTrue((response == 82).all())

    def test_tapered_hair_matches_gaussian_segments(self):
        hair = np.tile(
            np.float32([0.01, 0.4, 0.03, 0.4, 0.3, 0.2, 0.001, 0.8, GUIDE, 0, 0]), (STEPS, 1)
        )
        hair[:, 0] += np.arange(STEPS) * 0.002
        points, normals_, colors, indices = ribbons(hair)
        self.assertEqual(indices.max(), len(points) - 1)
        self.assertEqual(len(indices), 6 * (STEPS - 1))
        self.assertTrue(np.isfinite([points, normals_, colors]).all())
        self.assertLess(
            np.linalg.norm(points[-1] - points[-2]), np.linalg.norm(points[1] - points[0])
        )
        gaussians = hair_gaussians(hair)
        self.assertEqual(gaussians.shape, (STEPS - 1, 12))
        np.testing.assert_allclose(gaussians[:, :3], (hair[:-1, :3] + hair[1:, :3]) * 0.5)
        self.assertLess(gaussians[-1, -1], gaussians[0, -1])

    def test_long_locks_require_observations_below_both_ears(self):
        samples = np.tile(
            np.float32([0.078, 0.18, 0.09, 0.36, 0.26, 0.20, 0.001, 0.8, 0, 1, 0]), (1000, 1)
        )
        tint = samples[0, 3:6]
        rng = np.random.default_rng(14)
        self.assertFalse(len(long_strands(samples, tint, rng)))
        samples[:500, 0] *= -1
        locks = long_strands(samples, tint, rng)
        self.assertGreater(len(locks), 10000)
        self.assertLess(len(locks), 50000)
        self.assertTrue(np.isfinite(locks).all())
        self.assertGreater(((locks[:, 2] < -0.04) & (locks[:, 1] < 0.2)).sum(), 300)
        self.assertLess(samples[:, 2].max(), 0.05)

    def test_hair_direction_and_photo_guided_silhouette(self):
        gray = np.zeros((96, 96), "u1")
        gray[:, 48:] = 220
        mask = cv2.GaussianBlur((gray > 0).astype("f"), (0, 0), 4)
        result = guide_mask(mask, gray, 8)
        self.assertGreater(result[40, 48] - result[40, 47], mask[40, 48] - mask[40, 47])
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        y, x = np.array([40, 40]), np.array([48, 5])
        axis, coherence = strand_direction(gray, y, x, 1.2)
        self.assertGreater(abs(axis[0, 1]), 0.99)
        self.assertGreater(coherence[0], 0.95)
        self.assertEqual(coherence[1], 0)

    def test_high_resolution_profile_preserves_iris_and_hair(self):
        legacy = sample_avatar()
        tile = np.full((64, 128, 3), 128, "u1")
        tile[30, :32] = 180
        sharp = replace(
            legacy,
            texture=cv2.resize(legacy.texture, (2048, 2048)),
            hair=np.zeros((170000, 11), "f"),
            eye_detail=tile,
        )
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "high.npz"
            sharp.save(file)
            loaded = Avatar.load(file)
            np.testing.assert_array_equal(loaded.texture, sharp.texture)
            np.testing.assert_array_equal(loaded.eye_detail, tile)
            self.assertEqual(len(loaded.hair), 170000)
        with self.assertRaises(ValueError):
            replace(legacy, eye_detail=tile[:32])
        with self.assertRaises(ValueError):
            replace(legacy, texture=np.zeros((2048, 100, 3), "u1"))

    def test_registration_reduces_local_residual_and_ignores_outliers(self):
        pts = np.mgrid[128:354:8, 128:354:8].reshape(2, -1).T.astype("f")
        expected = pts + np.float32([1.5, -1])
        noisy = expected.copy()
        noisy[::10] += 136
        warped = register_landmarks(pts, pts, noisy, np.ones(len(pts), "f"), (480, 480))
        self.assertLess(np.abs(warped - expected).mean(), 0.5)
        self.assertLessEqual(np.abs(warped - pts).max(), 2.0)

    def test_profile_roundtrip_and_rejection(self):
        profile = sample_avatar()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            profile.save(path)
            copied = Avatar.load(path)
            np.testing.assert_array_equal(profile.identity, copied.identity)
            np.testing.assert_array_equal(profile.texture, copied.texture)
            np.testing.assert_array_equal(profile.hair, copied.hair)
            with np.load(path, allow_pickle=False) as d:
                self.assertEqual(
                    set(d.files),
                    {
                        "identity",
                        "format",
                        "texture",
                        "iris",
                        "hair",
                        "views",
                        "yaw",
                        "error",
                    },
                )
        with self.assertRaises(ValueError):
            replace(profile, identity=np.full(253, np.nan, "f"))
        with self.assertRaises(ValueError):
            replace(profile, hair=np.ones((3, 4), "f"))

    def test_view_selection_preserves_turns(self):
        def view(yaw, q):
            return View(None, None, None, None, yaw, q)

        sequence = [view(0, 1), view(2, 0.95), view(28, 0.7), view(-25, 0.6)]
        kept = select_views(sequence, 3)
        self.assertEqual([v.yaw for v in kept], [0, 28, -25])
        with self.assertRaises(ValueError):
            View.take(None, None)
        with self.assertRaises(ValueError):
            fit(None, sequence[:2])

    def test_barycentric_samples(self):
        tri = np.float32([[[1, 0], [0, 2], [0, 0]], [[0, 0], [0, 0], [0, 0]]])
        for y, x, ids, bc in raster(tri, 4, 4):
            self.assertTrue((ids == 0).all())
            np.testing.assert_allclose(bc @ tri[0], np.column_stack([x, y]), atol=1e-5)


@unittest.skipUnless((MODELS / "gnm_head.npz").exists(), "Needs GNM Head from Setup.cmd")
class RigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Basis()
        cls.avatar = sample_avatar()

    def test_shared_identity_improves_known_projection(self):
        views = []
        rig = self.rig
        expected = np.zeros(253, "f")
        expected[1:4] = [0.45, -0.6, 0.54]
        for i, yaw in enumerate((-0.45, 0, 0.45)):
            r = np.tile(np.eye(3, dtype="f"), (4, 1, 1))
            r[0] = np.diag([1, -1, -1])
            r[1] = cv2.Rodrigues(np.float32([0, yaw, 0]))[0]
            pose = Parameters(expected, np.zeros(383, "f"), r, np.float32([0, 0.022, 0.67]))
            v = View(
                np.zeros((720, 1280, 3), np.uint8),
                pose,
                None,
                np.ones(729, "f"),
                yaw,
                1,
            )
            v.points = projection(rig.posed(pose, rig.lm), camera(v))
            v.pose = replace(pose, identity=np.zeros(253, "f"))
            views.append(v)
        estimated, obs, error = fit(rig, views)
        self.assertLess(np.linalg.norm(estimated[:4] - expected[:4]), np.linalg.norm(expected[:4]))
        self.assertLess(error, 0.5)
        for o in obs:
            landmarks = projection(o.vertices(rig, estimated)[rig.lm], o.K)
            self.assertLess(np.median(np.linalg.norm(landmarks - o.view.points, axis=1)), 0.5)

    def test_gaussians_on_valid_faces(self):
        ids, attr = samples()
        self.assertGreater(len(ids), 150000)
        self.assertEqual(attr.shape[1], 13)
        self.assertGreater(np.abs(attr[:, 8:12]).max(), 0.001)
        self.assertTrue(np.isfinite(attr).all())
        self.assertTrue(np.all((ids >= 0) & (ids < 17821)))
        np.testing.assert_allclose(attr[:, :3].sum(1), 1, atol=1e-5)
        self.assertTrue(np.all(attr[:, -1] > 0))

    def test_hair_completion_has_rear_coverage_and_is_repeatable(self):
        bare = replace(self.avatar, hair=np.empty((0, 11), "f"))
        self.assertIs(complete(bare, self.rig), bare)
        cloud = np.tile(
            np.float32([0, 0.392, 0.086, 0.17, 0.13, 0.11, 0.001, 0.9, 0, 1, 0]),
            (500, 1),
        )
        scan = replace(bare, hair=cloud)
        result = complete(scan, self.rig)
        self.assertIs(complete(result, self.rig), result)
        np.testing.assert_array_equal(scan.identity, result.identity)
        np.testing.assert_array_equal(complete(scan, self.rig).hair, result.hair)
        x, y, z = result.hair[:, :3].T
        for lo, hi in ((0.233, 0.28), (0.28, 0.34), (0.34, 0.385)):
            back = (z < -0.04) & (y > lo) & (y < hi)
            self.assertGreater(np.sum(back & (x < 0)), 100)
            self.assertGreater(np.sum(back & (x > 0)), 100)
        self.assertTrue((result.hair[:, 6] > 0).all())
        self.assertTrue(((result.hair[:, 7] > 0) & (result.hair[:, 7] <= 1)).all())

    def test_crease_drivers_reject_rigid_motion(self):
        motion = FacialMotion()
        head = self.rig.neutral(self.avatar.identity)[0]
        motion.neutral = motion.distances(head)
        rot = cv2.Rodrigues(np.float32([0.2, 0.8, -0.3]))[0]
        moved = head @ rot.T + np.float32([0, 0.02, 0.6])
        np.testing.assert_allclose(motion.activity(moved), 0, atol=1e-4)
        with np.load(ROOT / "assets" / "expressions.npz") as presets:
            grin = head + np.einsum("i,ivc->vc", presets["SmileWide"], self.rig.expr)
            self.assertGreater(motion.activity(grin)[0], 0.4)

    def test_binary_glb_structure_and_skin(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "head.glb"
            export(self.avatar, file)
            data = file.read_bytes()
        magic, version, size, n, kind = struct.unpack_from("<4sIII4s", data)
        self.assertEqual((magic, version, size, kind), (b"glTF", 2, len(data), b"JSON"))
        doc = json.loads(data[20 : 20 + n])
        binary = data[28 + n :]
        self.assertEqual(len(binary), doc["buffers"][0]["byteLength"])
        mesh = doc["meshes"][0]
        primitive = mesh["primitives"][0]
        self.assertEqual(len(primitive["targets"]), 23)
        self.assertIn("SmileWide", mesh["extras"]["targetNames"])
        self.assertEqual(len(doc["skins"][0]["joints"]), 4)
        weights = doc["accessors"][primitive["attributes"]["WEIGHTS_0"]]
        off = doc["bufferViews"][weights["bufferView"]]["byteOffset"]
        values = np.frombuffer(binary, dtype="<f4", count=weights["count"] * 4, offset=off)
        np.testing.assert_allclose(values.reshape(-1, 4).sum(1), 1, atol=1e-5)
        png = doc["bufferViews"][doc["images"][0]["bufferView"]]
        self.assertEqual(binary[png["byteOffset"] :][:4], b"\x89PNG")
