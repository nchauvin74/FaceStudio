"""Test the DLSS integration without loading third-party modules or using a GPU."""

import io
import struct
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from studio.dlss import DlssProcessor
from studio.dlss_assets import SIZE, digest, verify_modules
from studio.video import Enhanced, RenderFrame, VideoWorker


def frame():
    rgb = np.full((SIZE, SIZE, 3), [80, 90, 100], "u1")
    return RenderFrame(rgb, np.zeros((50, 4), "f"), np.eye(3, dtype="f"), 1.0, True)


class DlssTests(unittest.TestCase):
    def test_native_pipeline_is_bounded_and_ordered(self):
        entered, release = threading.Event(), threading.Event()
        processing_second = threading.Event()
        first, second = frame(), frame()

        class Delayed:
            def __init__(self, status, cancelled, *, native):
                self.cancelled = cancelled

            def process(self, item):
                if item is first:
                    entered.set()
                    release.wait(4)
                else:
                    processing_second.set()
                return Enhanced(item, item.rgb, 0.0)

            def close(self):
                pass

        def wait_for(get):
            end = time.monotonic() + 3
            while time.monotonic() < end:
                if value := get():
                    return value
                time.sleep(0.005)
            self.fail("Video worker timed out")

        worker = VideoWorker()
        with patch("studio.dlss.DlssProcessor", Delayed):
            try:
                worker.select(True, "dlss5-native")
                wait_for(worker.available)
                self.assertTrue(worker.offer(first))
                self.assertTrue(entered.wait(3))
                self.assertTrue(worker.offer(second))
                self.assertFalse(worker.offer(frame()))
                release.set()
                self.assertTrue(processing_second.wait(3))
                self.assertFalse(worker.available())
                self.assertIs(wait_for(worker.take).source, first)
                self.assertIs(wait_for(worker.take).source, second)
                self.assertIsNone(worker.take())
            finally:
                release.set()
                worker.close()
                self.assertTrue(worker.wait(4000))

    def test_runtime_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "expected.dll"
            path.write_bytes(b"abc")
            entries = [{"destination": path.name, "size": 3, "sha256": digest(path)}]
            verify_modules(root, entries)
            path.write_bytes(b"xyz")
            with self.assertRaisesRegex(RuntimeError, "failed verification"):
                verify_modules(root, entries)
            (root / "other.addon64").touch()
            with self.assertRaisesRegex(RuntimeError, "Unexpected module"):
                verify_modules(root, entries)

    @unittest.skipUnless(sys.platform == "win32", "Windows helper transport")
    def test_native_guide_handshake_and_frame_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "renderer.exe"
            pixels = bytes(SIZE * SIZE * 4)
            proc = Mock(
                stdin=io.BytesIO(), stdout=io.BytesIO(f"FSNR2 {SIZE}\n".encode() + pixels * 2)
            )
            with (
                patch("studio.dlss.prepare", return_value=exe),
                patch("studio.dlss.subprocess.Popen", return_value=proc) as start,
            ):
                processor = DlssProcessor(lambda _: None, threading.Event(), native=True)
                try:
                    self.assertEqual(start.call_args.args[0], [exe, "--geometry"])
                    first = frame()
                    with self.assertRaisesRegex(ValueError, "geometry guides"):
                        processor.process(first)
                    self.assertEqual(proc.stdin.tell(), 0)
                    first.guides = np.zeros((SIZE, SIZE, 4), np.float32)
                    processor.process(first)
                    offset = proc.stdin.tell()
                    self.assertEqual(offset, 1 + len(pixels) + 4 + first.guides.nbytes)
                    guides = first.guides.copy()
                    guides[0, 0] = [-8.0, 3.0, 0.375, 1.0]
                    processor.process(replace(first, stamp=1.025, guides=guides))
                    packet = proc.stdin.getvalue()[offset:]
                    self.assertEqual(packet[0], 0)
                    self.assertEqual(
                        struct.unpack_from("<5f", packet, 1 + len(pixels)),
                        (25.0, -8.0, 3.0, 0.375, 1.0),
                    )
                finally:
                    processor.close()

    @unittest.skipUnless(sys.platform == "win32", "Windows helper transport")
    def test_first_run_restart_color_order_history_and_short_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            configuring = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
            configuring.wait.return_value = 24
            reply = bytes([9, 4, 1, 255]) * (SIZE * SIZE)
            proc = Mock(
                stdin=io.BytesIO(), stdout=io.BytesIO(f"FSNR1 {SIZE}\n".encode() + reply * 3)
            )
            proc.wait.return_value = 1
            with (
                patch("studio.dlss.prepare", return_value=Path(tmp) / "renderer.exe"),
                patch("studio.dlss.subprocess.Popen", side_effect=[configuring, proc]) as start,
            ):
                processor = DlssProcessor(lambda _: None, threading.Event())
                try:
                    first = frame()
                    output = processor.process(first)
                    self.assertIs(output.source, first)
                    np.testing.assert_array_equal(output.rgb[0, 0], [1, 4, 9])
                    processor.process(replace(first, stamp=1.03))
                    processor.process(replace(first, stamp=1.06, tracked=False))
                    stream = proc.stdin.getvalue()
                    self.assertEqual(stream[:: 1 + len(reply)], b"\1\0\1")
                    self.assertEqual(stream[1:5], bytes([100, 90, 80, 255]))
                    self.assertEqual(start.call_count, 2)
                    with self.assertRaisesRegex(RuntimeError, "stopped"):
                        processor.process(first)
                finally:
                    processor.close()
                self.assertTrue(proc.stdin.closed and proc.stdout.closed)

    def test_community_to_native_drops_stale_frame_and_closes_helper(self):
        entered, closed = threading.Event(), threading.Event()
        started = []

        class Delayed:
            def __init__(self, status, cancelled, *, native):
                self.cancelled = cancelled
                started.append(native)

            def process(self, item):
                entered.set()
                self.cancelled.wait(3)
                return Enhanced(item, item.rgb, 0.0)

            def close(self):
                closed.set()

        def wait_ready(worker):
            end = time.monotonic() + 3
            while not worker.available() and time.monotonic() < end:
                time.sleep(0.005)
            self.assertTrue(worker.available())

        worker = VideoWorker()
        with patch("studio.dlss.DlssProcessor", Delayed):
            try:
                worker.select(True, "dlss5")
                wait_ready(worker)
                self.assertTrue(worker.offer(frame()))
                self.assertTrue(entered.wait(3))
                self.assertTrue(worker.offer(frame()))
                self.assertFalse(worker.available())
                self.assertEqual(started, [False])
                worker.select(True, "dlss5-native")
                wait_ready(worker)
                self.assertEqual(started, [False, True])
                self.assertTrue(closed.is_set())
                self.assertIsNone(worker.take())
            finally:
                worker.close()
                self.assertTrue(worker.wait(4000))
