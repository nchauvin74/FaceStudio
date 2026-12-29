import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from studio import capture
from studio.metrics import FrameRate
from studio.worker import Worker


class RealtimeTests(unittest.TestCase):
    @patch.object(capture.sys, "platform", "win32")
    @patch.object(
        capture, "cameras", return_value=[("Internal", 0), ("MX Brio 705 for Business", 1)]
    )
    @patch.object(capture.cv2, "VideoCapture")
    def test_directshow_stream_request(self, open_camera, devices):
        for index, codec in ((1, "YUY2"), (0, "MJPG")):
            with self.subTest(index=index):
                stream = capture._open(index)
                open_camera.assert_called_with(index, cv2.CAP_DSHOW)
                self.assertEqual(
                    dict(call.args for call in stream.set.call_args_list),
                    {
                        cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*codec),
                        cv2.CAP_PROP_FRAME_WIDTH: 1280,
                        cv2.CAP_PROP_FRAME_HEIGHT: 720,
                        cv2.CAP_PROP_FPS: 60,
                        cv2.CAP_PROP_BUFFERSIZE: 1,
                    },
                )
                open_camera.reset_mock()

    def test_max_photo_format_is_independent_of_preview_rate(self):
        from studio.still import best_format

        def mode(w, h, fps):
            return SimpleNamespace(
                width=w,
                height=h,
                type="Video",
                frame_rate=SimpleNamespace(numerator=fps, denominator=1),
            )

        for highest in (mode(3840, 2160, 30), mode(4032, 3024, 10)):
            self.assertIs(best_format([mode(1280, 720, 60), mode(3840, 2160, 5), highest]), highest)
        with self.assertRaises(RuntimeError):
            best_format([])

    def test_still_matches_selected_camera(self):
        from studio.still import select_device

        devices = [
            SimpleNamespace(name="USB", id="left#{1}"),
            SimpleNamespace(name="USB", id="right#{2}"),
        ]
        self.assertIs(select_device(devices, "RIGHT#{9}", "USB"), devices[1])
        for path in ("", "wrong#{1}"):
            with self.assertRaises(RuntimeError):
                select_device(devices, path, "USB")

    def test_still_rejects_preview_and_preserves_native_pixels(self):
        image = np.random.default_rng(4).integers(0, 256, (256, 320, 3), "u1")
        data = cv2.imencode(".bmp", image)[1].tobytes()
        np.testing.assert_array_equal(
            capture.decode_photo(struct.pack("<II", 320, 256) + data), image
        )
        with self.assertRaises(RuntimeError):
            capture.decode_photo(struct.pack("<II", 3840, 2160) + data)
        with self.assertRaises(RuntimeError):
            capture.decode_photo(b"broken")

    @patch("studio.worker.photo_device", return_value=("id", "camera"))
    @patch("studio.worker.capture_photo")
    @patch("studio.avatar.View.take")
    def test_shot_retracks_the_still_and_rejects_stale_results(self, take, shoot, _device):
        worker = Worker("auto")
        worker.select(1, True)
        tracker = Mock()
        shot = worker.request_photo(more_poses=True)
        self.assertIsNone(worker.request_photo())
        results = []
        worker.photo_ready.connect(lambda *args: results.append(args))
        worker._photograph(1, worker.generation, shot, tracker)
        tracker.reset.assert_called_once()
        tracker.landmarks.assert_called_once_with(shoot.return_value)
        tracker.predict.assert_called_once_with(shoot.return_value, smoothing=False)
        take.assert_called_once_with(
            shoot.return_value, tracker.predict.return_value, chin_up=False
        )
        self.assertEqual(results, [(shot, take.return_value, "")])

        def interrupted(device, cancelled):
            self.assertFalse(cancelled())
            worker.cancel_photo()
            self.assertTrue(cancelled())

        shoot.side_effect = interrupted
        worker._photograph(1, worker.generation, worker.request_photo(), tracker)
        self.assertEqual(len(results), 1)
        self.assertFalse(worker.framing)
        self.assertIsNone(worker.shot)
        shoot.side_effect = RuntimeError("driver error")
        shot = worker.request_photo(more_poses=True)
        worker._photograph(1, worker.generation, shot, tracker)
        self.assertEqual(results[-1], (shot, None, "driver error"))
        self.assertFalse(worker.framing)
        self.assertIsNone(worker.shot)

    def test_counter_excludes_misses_until_they_age_out(self):
        rate = FrameRate(size=3)
        self.assertEqual(rate.observe(0), 0)
        self.assertEqual(rate.observe(1 / 60, False), 0)
        self.assertAlmostEqual(rate.observe(2 / 60), 30)
        self.assertAlmostEqual(rate.observe(3 / 60), 60)

    def test_skips_affect_view_but_not_capture_rate(self):
        camera, view = FrameRate(), FrameRate()
        camera.observe(1, number=21)
        view.observe(1)
        self.assertAlmostEqual(camera.observe(1.1, number=27), 60)
        self.assertAlmostEqual(view.observe(1.1), 10)
