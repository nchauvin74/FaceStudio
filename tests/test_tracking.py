import unittest

import cv2
import numpy as np

from studio.assets import DEMO
from studio.head import Parameters
from studio.tracking import Crop, Tracker


class GeometryTests(unittest.TestCase):
    def test_full_to_crop_intrinsics(self):
        roi = Crop.box(10, 130, 160, 200)
        self.assertAlmostEqual(roi.side, 240)
        w, h = 1280, 720
        xy = np.float32([[0, 0.03, 0.4], [0.12, 0, 0.5]])
        projected = xy @ roi.intrinsics(w, h)[0].T
        expected = xy[:, :2] / xy[:, 2:] * np.hypot(w, h) * np.sqrt(3) / 2 + [w / 2, h / 2]
        np.testing.assert_allclose(
            roi.map(projected[:, :2] / projected[:, 2:], 252), expected, atol=0.0002
        )

    def test_pose_crossing_pi_and_identity_lock(self):
        def pose(angle):
            r = np.tile(cv2.Rodrigues(np.float32([angle, 0, 0]))[0], (4, 1, 1))
            return Parameters(np.full(253, angle), np.zeros(383), r, np.zeros(3))

        a, b = pose(3.13), pose(-3.13)
        mixed = a.smooth(b, 0.5, True)
        self.assertLess(mixed.rotations[0, 1, 1], -0.999)
        np.testing.assert_allclose(np.linalg.det(mixed.rotations), 1.0, atol=1e-5)
        np.testing.assert_array_equal(mixed.identity, b.identity)

    def test_reject_bad_landmarks_and_reset(self):
        tracker = Tracker.__new__(Tracker)
        tracker.roi = Crop(0, 0, 448)
        tracker.last_sigma = 3.0
        tracker.pose = object()
        tracker.glr = lambda **kwargs: {
            "landmarks_pixel": np.full((1, 729, 2), 200, np.float32),
            "landmarks_variances": np.full((1, 729, 1), 500, np.float32),
        }
        self.assertIsNone(tracker.predict(np.zeros((448, 448, 3), np.uint8)))
        self.assertIsNone(tracker.pose)
        self.assertIsNone(tracker.roi)

    def test_capture_loop_and_release(self):
        from studio.capture import Stream

        self.assertTrue(DEMO.is_file())
        with Stream(None) as stream:
            first = stream.next(timeout=3)
            self.assertIsNotNone(first)
            second = stream.next(first.number, timeout=3)
            self.assertGreater(second.number, first.number)
        self.assertFalse(stream.reader.is_alive())


if __name__ == "__main__":
    unittest.main()
