import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from studio.video import (
    DLSS_MODES,
    RENDER_MODES,
    Enhanced,
    RenderFrame,
    VideoWorker,
    compatible,
)


def sample(stamp=1.0):
    return RenderFrame(
        np.full((64, 64, 3), 110, "u1"), np.zeros((50, 4), "f"), np.eye(3, dtype="f"), stamp, True
    )


class VideoTests(unittest.TestCase):
    def test_avatar_outputs_and_video_backends(self):
        self.assertEqual(tuple(RENDER_MODES), ("mesh", "splats", "dlss5", "dlss5-native"))
        self.assertEqual(tuple(DLSS_MODES), ("dlss5", "dlss5-native"))
        worker = VideoWorker()
        for backend in (None, "mesh", "splats", "unknown"):
            with self.assertRaises(ValueError):
                worker.select(True, backend)
        self.assertFalse(worker.isRunning())

    def test_history_is_bounded_and_resets(self):
        first = sample()
        second = sample(1.03)
        self.assertTrue(compatible(first, second))
        for x, y in [(0.08, 0), (0, 0.08), (0.06, 0.06)]:
            jump = second.coordinates.copy()
            jump[:, :2] = x, y
            self.assertFalse(compatible(first, replace(second, coordinates=jump)))
        for item in [
            sample(0.8),
            sample(1.78),
            replace(second, tracked=False),
            replace(second, coordinates=first.coordinates + 0.25),
            replace(second, orientation=np.diag([-1, 1, -1])),
        ]:
            self.assertFalse(compatible(first, item))

    def test_switch_discards_an_inflight_result(self):
        entered = threading.Event()
        resume = threading.Event()

        class Delayed:
            def __init__(self, status, cancelled, *, native):
                self.cancelled = cancelled

            def process(self, frame):
                entered.set()
                resume.wait(3)
                return Enhanced(frame, frame.rgb, 0.0)

            def close(self):
                pass

        worker = VideoWorker()

        def until(fn):
            end = time.monotonic() + 3
            while time.monotonic() < end:
                val = fn()
                if val:
                    return val
                time.sleep(0.005)
            self.fail("Worker did not respond")

        with patch("studio.dlss.DlssProcessor", Delayed):
            try:
                worker.select(True, "dlss5")
                until(worker.available)
                self.assertTrue(worker.offer(sample()))
                self.assertTrue(entered.wait(2))
                self.assertTrue(worker.offer(sample()))
                self.assertFalse(worker.offer(sample()))
                worker.select(False)
                worker.select(True, "dlss5")
                resume.set()
                until(worker.available)
                self.assertIsNone(worker.take())
                current = sample(1.01)
                self.assertTrue(worker.offer(current))
                self.assertIs(until(worker.take).source, current)
            finally:
                resume.set()
                worker.close()
                self.assertTrue(worker.wait(3000))
