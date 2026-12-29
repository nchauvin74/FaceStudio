"""Full-circle pose, independent hair capture and guide registration checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from studio.avatar import ScanIssue, View
from studio.creator import Creator
from studio.groom import photo_fields
from studio.hair_mesh import ribbons
from studio.scalp import (
    HeadPose,
    ScalpPhoto,
    ScanCamera,
    camera_axes,
    correction,
)
from studio.scan_angles import (
    ANNOUNCEMENTS,
    FACE_TARGETS,
    HAIR_TARGETS,
    TARGETS,
    edge_cue,
    face_cue,
    in_range,
)
from studio.texture import texture_views
from studio.tracking import Crop
from studio.voice import CUES, Voice
from studio.worker import Worker


class ScanTests(unittest.TestCase):
    def test_both_sides_of_rear_wrap(self):
        self.assertEqual(TARGETS, (0, 25, 60, -25, -60, "top", "chin_up", "rear"))
        self.assertEqual(HAIR_TARGETS, ("top", "rear"))
        for target in TARGETS:
            self.assertIn(ANNOUNCEMENTS.get(target, target), CUES)
        for target in (60, -60):
            self.assertIn("sixty degrees", CUES[ANNOUNCEMENTS[target]])
        for yaw in (-180, -179, -160, 160, 165, 179, 180, 200):
            self.assertEqual(correction("rear", yaw, 0, 0), "hold")
        for yaw in (-10, 0, 10):
            self.assertEqual(correction("rear", yaw, 0, 0), "rear")
        self.assertEqual(correction("rear", 180, -39, 0), "level")
        self.assertEqual(correction("rear", -169, 0, 22), "level")
        self.assertEqual(correction("top", 0, -60, 0), "hold")
        for pitch in (-80, -77, -43, -40):
            self.assertEqual(correction("top", 0, pitch, 0), "hold")
        self.assertEqual(correction("top", 0, -39.9, 0), "lower")
        self.assertEqual(correction("top", 0, -80.1, 0), "raise")
        self.assertEqual(correction("top", 55, -60, 0), "front")
        self.assertEqual(correction("top", 0, -60, -27), "level")
        np.testing.assert_allclose(camera_axes(180, 0, 0)[2], [0, 0, -1], atol=1e-6)
        np.testing.assert_allclose(camera_axes(0, -60, 0)[2], [0, np.sqrt(0.75), 0.5], atol=1e-6)

    def test_rear_turn_is_wearer_relative_on_approach_and_after_overshoot(self):
        # HFHPE yaw increases to the wearer's right, including past 180°.
        self.assertIn("to your left", CUES["rear"])
        for sign, side, opposite in ((-1, "left", "right"), (1, "right", "left")):
            for angle in (40, 90, 119):
                key = correction("rear", sign * angle, 0, 0)
                self.assertEqual(key, f"body_{side}")
                self.assertIn(f"body to your {side}", CUES[key])
            for angle in (120, 145, 159.9, 200.1, 215, 240):
                direction = side if angle < 180 else opposite
                key = correction("rear", sign * angle, 0, 0)
                self.assertEqual(key, f"rear_{direction}")
                self.assertIn(f"head a little more to your {direction}", CUES[key])

    def test_stable_rear_cue_interrupts_announcement_and_reverses_after_overshoot(self):
        scan = Mock()
        scan.held = 0
        scan.voice = Voice()
        scan.voice.model = "phonon-31m-en"
        scan.voice.enabled = True
        scan.targets, scan.views = HAIR_TARGETS, [Mock()]
        winsound = SimpleNamespace(PlaySound=Mock(), SND_ASYNC=1, SND_FILENAME=2, SND_NODEFAULT=4)
        with (
            patch.dict("sys.modules", winsound=winsound),
            patch("studio.voice.wave.open") as read,
            patch("studio.creator.monotonic") as now,
            patch("studio.voice.time.monotonic", now),
        ):
            audio = read.return_value.__enter__.return_value
            audio.getnframes.return_value = 96000
            audio.getframerate.return_value = 24000
            now.return_value = 0
            Creator.announce(scan)

            def sample(yaw):
                now.return_value += 0.25
                scan.pose_camera.estimate.return_value = HeadPose((64, 64, 80, 92), yaw, 0, 0)
                Creator.guide_scalp(scan, None, "rear")

            sample(-132)
            sample(-144)
            self.assertIn(CUES["rear_left"], scan.feedback.call_args.args[0])
            self.assertEqual(scan.voice.last, "rear_left")
            sample(155)
            sample(-153)
            sample(152)
            self.assertEqual(scan.voice.last, "rear_left")
            sample(151)
            self.assertEqual(scan.voice.last, "rear_right")
            self.assertIn(CUES["rear_right"], scan.feedback.call_args.args[0])
            sample(150)
            self.assertEqual(winsound.PlaySound.call_count, 3)
            scan.request_photo.assert_not_called()
            for yaw in (163, 179, -175):
                sample(yaw)
            scan.request_photo.assert_called_once()

    def test_face_windows_match_preview_and_high_resolution_still(self):
        for target in FACE_TARGETS:
            for delta in [-15.1, -15, -12, 0, 12, 15, 15.1]:
                yaw = target + delta
                expected = abs(delta) <= 15
                with self.subTest(target=target, delta=delta):
                    self.assertEqual(in_range(yaw, target), expected)
                    self.assertEqual(face_cue(yaw, target) == "hold", expected)
                    scan = Mock()
                    scan.host.closing = False
                    scan.capturing = True
                    scan.retries = 0
                    scan.views = []
                    scan.targets = (target,)
                    scan.timer.isActive.return_value = True
                    frame = View(np.zeros((2, 2, 3), "u1"), None, None, None, yaw, 1.0)
                    Creator.received_photo(scan, scan.pending, frame, "")
                    self.assertEqual(bool(scan.views), expected)

    def test_overlap_does_not_capture_an_unchanged_pose(self):
        for before, target in [(12, 25), (-12, -25), (39, 60), (-39, -60)]:
            self.assertEqual(face_cue(before, target, before), "left" if target > 0 else "right")
            self.assertEqual(face_cue(target, target, before), "hold")

    def test_wearer_relative_corrections(self):
        for yaw, move_from_left, move_from_right in [
            (0, "move_left", "move_right"),
            (25, "move_forward", "move_back"),
            (60, "move_forward", "move_back"),
            (-25, "move_back", "move_forward"),
            (-60, "move_back", "move_forward"),
            (155, "move_right", "move_left"),
            (179, "move_right", "move_left"),
            (-179, "move_right", "move_left"),
        ]:
            for left, right, expected in [
                (True, False, move_from_left),
                (False, True, move_from_right),
                (True, True, "away"),
                (False, False, None),
            ]:
                self.assertEqual(
                    edge_cue(yaw, left=left, right=right, top=False, bottom=False), expected
                )
        self.assertEqual(
            edge_cue(None, left=False, right=False, top=True, bottom=False), "move_down"
        )
        self.assertEqual(edge_cue(None, left=False, right=False, top=False, bottom=True), "move_up")
        self.assertEqual(CUES["move_forward"], "Move your head forward.")
        self.assertEqual(CUES["closer"], "Move towards the camera.")
        self.assertNotIn("center", " ".join(CUES.values()).lower())
        self.assertEqual(face_cue(42, 25), "right")
        self.assertEqual(face_cue(-42, -25), "left")

    def test_overshooting_a_turn_requests_a_turn_back(self):
        scan = Mock()
        scan.host.closing = False
        scan.capturing = True
        scan.views = []
        scan.targets = [25]
        scan.retries = 0
        scan.timer.isActive.return_value = True
        photo = View(None, None, None, None, 44, 1)
        Creator.received_photo(scan, scan.pending, photo, "")
        scan.voice.say.assert_called_once_with("right", urgent=True)
        self.assertIn(CUES["right"], scan.feedback.call_args.args[0])
        self.assertFalse(scan.views)

    def test_face_guide_uses_head_detector_when_landmarks_disappear(self):
        scan = Mock()
        scan.pending = scan.host.camera.prediction = None
        scan.resuming = False
        scan.views = []
        scan.targets = [60]
        scan.pose_camera.estimate.side_effect = ValueError("move_forward")
        Creator.guide_photo(scan)
        scan.voice.say.assert_called_once_with("move_forward")
        scan.feedback.assert_called_once_with(CUES["move_forward"])
        scan.request_photo.assert_not_called()

    def test_off_axis_face_and_detail_scan_accept_natural_drift(self):
        scan = Mock()
        scan.pending = None
        scan.pose_camera = None
        scan.resuming = False
        scan.host.detail_scan = True
        scan.views = []
        scan.targets = [0]
        scan.held = 0
        rng = np.random.default_rng(3)
        for w, h, fx, fy in [
            (1280, 720, 0.10, 0.24),
            (640, 480, 0.5, 0.5),
            (1920, 1080, 0.90, 0.72),
        ]:
            cx, cy, size = fx * w, fy * h, 0.20 * h
            points = np.float32(
                [[cx - size * 0.4, cy - size * 0.5], [cx + size * 0.4, cy + size * 0.5]]
            )
            crop = Crop.box(*points.min(0), *np.ptp(points, axis=0))
            # Looking at the lens from a position away from the optical axis.
            ray = np.array([w / 2 - cx, h / 2 - cy, -np.hypot(w, h) * np.sqrt(3) / 2])
            rotations = np.tile(np.eye(3), (2, 1, 1))
            rotations[0, :, 2] = ray / np.linalg.norm(ray)
            raw = SimpleNamespace(rotations=rotations, expression=np.zeros(383))
            p = SimpleNamespace(raw=raw, points=points, sigmas=np.full(2, 0.1), crop=crop)
            image = rng.integers(0, 255, size=(h, w, 3), dtype="u1")
            view = View.take(image, p)
            np.testing.assert_allclose([view.yaw, view.pitch], [0, 0], atol=0.001)
            scan.host.camera.frame, scan.host.camera.prediction = image, p
            Creator.guide_photo(scan)
        scan.request_photo.assert_called_once()
        scan.voice.say.assert_not_called()
        p.points = np.float32([[500, 200], [540, 250]])
        with self.assertRaises(ScanIssue) as error:
            View.take(image, p)
        self.assertEqual(error.exception.cue, "closer")

    def test_chin_up_preview_and_still(self):
        for pitch, expected in [
            (9.9, "raise"),
            (10, "hold"),
            (30, "hold"),
            (50, "hold"),
            (50.1, "lower"),
        ]:
            self.assertEqual(face_cue(0, "chin_up", pitch=pitch), expected)
            scan = Mock()
            scan.host.closing = False
            scan.capturing = True
            scan.retries = 0
            scan.views = []
            scan.targets = ("chin_up",)
            scan.timer.isActive.return_value = True
            photo = View(np.zeros((2, 2, 3), "u1"), None, None, None, 0, 1, pitch=pitch)
            Creator.received_photo(scan, scan.pending, photo, "")
            self.assertEqual(bool(scan.views), expected == "hold")
        self.assertEqual(face_cue(16, "chin_up", pitch=30), "straight")

    @patch("studio.worker.photo_device")
    @patch("studio.worker.capture_photo")
    @patch("studio.avatar.angles")
    def test_extreme_allowed_angles_pass_camera_and_still_checks(self, angles, shoot, _device):
        image = np.random.default_rng(3).integers(0, 255, (240, 320, 3), dtype="u1")
        shoot.return_value = image
        p = SimpleNamespace(
            raw=SimpleNamespace(expression=np.zeros(383)),
            crop=Crop.box(90, 50, 140, 140),
            points=np.float32([[90, 50], [230, 190]]),
            sigmas=np.full(2, 0.1),
        )
        tracker = Mock()
        tracker.predict.return_value = p
        worker = Worker("auto")
        worker.select(1, True)
        results = []
        worker.photo_ready.connect(lambda *values: results.append(values))
        for target, yaw, pitch in [(60, 75, 0), (-60, -75, 0), ("chin_up", 0, 50)]:
            # Raw GNM pitch is positive looking down.
            angles.return_value = (yaw, -pitch)
            scan = Mock()
            scan.host.worker = worker
            scan.host.camera.frame, scan.host.camera.prediction = image, p
            scan.pending = scan.pose_camera = None
            scan.resuming = False
            scan.targets, scan.views, scan.held = [target], [], 2
            scan.timer.isActive.return_value = True
            Creator.guide_photo(scan)
            scan.request_photo.assert_called_once()
            self.assertIn("±20°" if pitch else "±15°", scan.feedback.call_args.args[0])
            Creator.request_photo(scan)
            worker._photograph(1, worker.generation, scan.pending, tracker)
            request, view, message = results[-1]
            self.assertIs(request, scan.pending)
            self.assertEqual(message, "")
            self.assertEqual(
                (view.yaw, view.pitch, view.chin_up), (yaw, pitch, target == "chin_up")
            )
        with self.assertRaises(ScanIssue):
            View.take(image, p)

    def test_chin_up_supplements_level_frontal_texture(self):
        views = [
            SimpleNamespace(view=View(None, None, None, None, yaw, 1.0)) for yaw in FACE_TARGETS
        ]
        chin = SimpleNamespace(view=View(None, None, None, None, 0, 2.0, pitch=30, chin_up=True))
        order = texture_views([chin, *views])
        self.assertIs(order[0], views[0])
        self.assertIs(order[-1], chin)
        self.assertEqual(len(order), 6)

    def test_in_range_jitter_keeps_hold_timer(self):
        for kind, angles in [
            ("top", [(0, -40), (7, -42), (-3, -43)]),
            ("rear", [(171, 2), (-178, -5), (174, 4)]),
        ]:
            scan = Mock()
            scan.held = 0
            scan.pose_started = -10
            for i, (yaw, pitch) in enumerate(angles):
                scan.pose_camera.estimate.return_value = HeadPose(
                    (100 + i * 35, 100 + i * 15, 110, 130), yaw, pitch, 0
                )
                Creator.guide_scalp(scan, None, kind)
            scan.request_photo.assert_called_once()

    def test_scalp_searches_the_full_frame_and_checks_real_edges(self):
        scanner = ScanCamera.__new__(ScanCamera)

        def segment(image):
            probs = np.zeros((256, 256, 6), "f")
            probs[:, :, 1] = image[:, :, 0] == 255
            return probs

        scanner.segment = segment
        scanner._angles = Mock(return_value=(180, 0, 0))
        for w, h, x, y in [(512, 256, 6, 10), (512, 256, 435, 100), (256, 512, 135, 405)]:
            image = np.zeros((h, w, 3), "u1")
            image[y : y + 88, x : x + 70] = 255
            pose = scanner.estimate(image)
            np.testing.assert_allclose(pose.box, [x + 35, y + 44, 70, 88], atol=2)
        scanner._angles.side_effect = [None, (-50, 0, 0)]
        image = np.zeros((256, 512, 3), "u1")
        image[70:160, :65] = 255
        with self.assertRaisesRegex(ValueError, "move_forward"):
            scanner.estimate(image)
        view = View(image, None, np.float32([[5, 85], [55, 145]]), None, 50, 1)
        self.assertEqual(scanner.face_edge(view), "move_forward")
        image[:, :6] = 0
        self.assertIsNone(scanner.face_edge(view))
        image[:] = 0
        image[70:100, 10:33] = 255
        with self.assertRaisesRegex(ValueError, "closer"):
            scanner.estimate(image)

    def test_bowed_head_rejects_isolated_extreme_crop(self):
        scanner = ScanCamera.__new__(ScanCamera)
        probs = np.zeros((256, 256, 6), "f")
        probs[60:185, 81:175, 1] = 1
        scanner.segment = Mock(return_value=probs)
        scanner._angles = Mock(side_effect=[(0, p, 0) for p in (-111, -47, -48, -51, -54)])
        pose = scanner.estimate(np.zeros((256, 256, 3), "u1"))
        self.assertEqual(pose.pitch, -51)
        self.assertEqual(pose.cue("top"), "hold")

    @patch("studio.worker.photo_device")
    @patch("studio.worker.capture_photo")
    @patch("studio.scalp.ScanCamera")
    def test_still_rechecks_pose_without_facial_landmarks(self, scanner, shoot, _device):
        worker = Worker("auto")
        worker.select(1, True)
        tracker = Mock()
        results = []
        worker.photo_ready.connect(lambda *values: results.append(values))
        for kind in HAIR_TARGETS:
            request = worker.request_photo(hair_view=kind)
            worker._photograph(1, worker.generation, request, tracker)
            scanner.return_value.take.assert_called_with(shoot.return_value, kind)
            self.assertIs(results[-1][1], scanner.return_value.take.return_value)
        tracker.predict.assert_not_called()
        tracker.landmarks.assert_not_called()

    def test_moved_during_camera_mode_change(self):
        scanner = ScanCamera.__new__(ScanCamera)
        for yaw, cue in ((10, "rear"), (-147, "rear_left"), (152, "rear_right")):
            scanner.estimate = Mock(return_value=HeadPose((64, 64, 80, 92), yaw, 0, 0))
            with self.assertRaisesRegex(ValueError, f"^{cue}$") as error:
                scanner.take(np.zeros((128, 128, 3), "u1"), "rear")
            scan = Mock()
            scan.host.closing = False
            scan.capturing = True
            scan.retries = 0
            scan.timer.isActive.return_value = True
            Creator.received_photo(scan, scan.pending, None, str(error.exception))
            scan.voice.say.assert_called_once_with(cue, urgent=True)
            self.assertIn(CUES[cue], scan.feedback.call_args.args[0])

    def test_crown_still_uses_same_pitch_limits_as_preview(self):
        scanner = ScanCamera.__new__(ScanCamera)
        scanner.segment = Mock(return_value=np.ones((256, 256, 6), "f"))
        image = np.random.default_rng(2).integers(10, 235, (128, 128, 3), dtype="u1")
        for pitch in (-80, -40, -80.1, -39.9):
            pose = HeadPose((64, 64, 80, 92), 0, pitch, 0)
            scanner.estimate = Mock(return_value=pose)
            if pose.cue("top") == "hold":
                self.assertIs(scanner.take(image, "top").pose, pose)
            else:
                with self.assertRaisesRegex(ValueError, pose.cue("top")):
                    scanner.take(image, "top")

    def test_color_coverage_and_orientation_are_local(self):
        head = np.float32([[-0.08, 0.22, 0], [0.08, 0.40, 0]])
        photo = ScalpPhoto(
            "rear",
            np.full((128, 128, 3), [10, 30, 200], "u1"),
            HeadPose((64, 64, 100, 110), 180, 0, 0),
            np.ones((128, 128), "f"),
            (0, 0),
        )
        photo.image[:, 64:, 2] = 100
        p = np.float32([[0, 0.31, -0.07], [0, 0.31, 0.07]])
        n = np.float32([[0, 0, -1], [0, 0, 1]])
        base = np.float32([0.12, 0.13, 0.14])
        flow = np.float32([[1, -0.1, 0], [1, 0, 0]])
        tint, density, axis = photo_fields([photo.register(head)], p, n, base, flow)
        self.assertGreater(tint[0, 0], 0.35)
        np.testing.assert_allclose(tint[1], base)
        self.assertGreater(abs(axis[0, 1]), 0.9)
        np.testing.assert_allclose(density, 1)
        photo.mask[:] = 0
        _, density, _ = photo_fields([photo.register(head)], p, n, base)
        np.testing.assert_allclose(density, [0, 1])

    def test_continuous_hair_strip_and_empty_mesh(self):
        self.assertIsNone(ribbons(np.empty((0, 11), "f")))
        hair = np.tile(
            np.float32([0, 0.32, -0.06, 0.22, 0.18, 0.16, 0.001, 0.8, 0, -1.65, 0]), (3, 1)
        )
        hair[1, 1] -= 0.004
        hair[2, 0] += 0.05
        pos, norms, tint, index = ribbons(hair)
        self.assertEqual(pos.shape, (12, 3))
        self.assertTrue(np.isfinite(norms).all())
        np.testing.assert_allclose(pos[2:4], pos[4:6])
        self.assertGreater(np.linalg.norm(pos[6:8] - pos[8:10]), 0.04)
        self.assertEqual(index.max(), len(tint) - 1)

    def test_voice_rate_limit_and_urgent_interruption(self):
        v = Voice()
        v.model = "phonon-6.8m-en"
        v.enabled = True
        winsound = SimpleNamespace(PlaySound=Mock(), SND_ASYNC=1, SND_FILENAME=2, SND_NODEFAULT=4)
        with patch.dict("sys.modules", winsound=winsound), patch("studio.voice.wave.open") as read:
            audio = read.return_value.__enter__.return_value
            audio.getnframes.return_value = 48000
            audio.getframerate.return_value = 24000
            v.say("top")
            v.say("lower")
            winsound.PlaySound.assert_called_once()
            v.say("hold", urgent=True)
            self.assertIn("hold.wav", winsound.PlaySound.call_args.args[0])
            v.enabled = False
            v.say("done", urgent=True)
            self.assertEqual(winsound.PlaySound.call_count, 2)
