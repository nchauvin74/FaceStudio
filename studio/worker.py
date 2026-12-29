"""Keep camera and GPU waits off the Qt event loop."""

import threading
import time
import traceback
from dataclasses import dataclass, replace

from PySide6.QtCore import QThread, Signal

from .capture import Stream, capture_photo, photo_device
from .metrics import FrameRate
from .tracking import Tracker


@dataclass(frozen=True)
class PhotoRequest:
    hair_view: str | None
    chin_up: bool = False


class Worker(QThread):
    status = Signal(str)
    failed = Signal(str)
    ready = Signal(str)
    frame_ready = Signal()
    photo_ready = Signal(object, object, str)

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.smooth = True
        self.lock = False
        self.expression_gain = 1.0
        self.identity = None
        self.gate = threading.Condition()
        self.generation = 0
        self.running = False
        self.closing = False
        self.output = None
        self.source = None
        self.shot = None
        self.framing = False

    def request_photo(self, more_poses=False, hair_view=None, *, chin_up=False):
        with self.gate:
            if self.source is None or not self.running or self.closing or self.shot is not None:
                return None
            self.shot = PhotoRequest(hair_view, chin_up)
            self.framing = more_poses
            return self.shot

    def cancel_photo(self):
        with self.gate:
            self.shot = None
            self.framing = False

    def select(self, source, running):
        with self.gate:
            self.running = running
            self.generation += 1
            self.source = source
            self.shot = None
            self.framing = False
            self.output = None
            self.gate.notify()

    def take(self):
        with self.gate:
            data, self.output = self.output, None
            return data

    def close(self):
        with self.gate:
            self.closing = True
            self.generation += 1
            self.gate.notify()

    def run(self):
        try:
            tracker = Tracker(self.device, self.status.emit)
        except Exception as error:  # noqa: BLE001 - report startup errors across the Qt thread boundary
            traceback.print_exc()
            self.failed.emit(f"Could not load models. {error}")
            return
        self.ready.emit(tracker.backend)
        while True:
            with self.gate:
                self.gate.wait_for(lambda: self.running or self.closing)
                if self.closing:
                    return
                source, token = self.source, self.generation
            try:
                self._process(source, token, tracker)
            except Exception as error:  # noqa: BLE001 - keep the UI usable after a failed input
                traceback.print_exc()
                with self.gate:
                    if self.generation == token:
                        self.running = False
                        self.failed.emit(str(error))

    def _process(self, source, token, tracker):
        offset = 0
        while token == self.generation:
            offset = self._preview(source, token, tracker, offset)
            with self.gate:
                if token != self.generation:
                    return
                request = self.shot
            if request is not None:
                self._photograph(source, token, request, tracker)

    def _photograph(self, source, token, request, tracker):
        from .avatar import ScanIssue, View

        def cancelled():
            return token != self.generation or self.shot is not request

        view, message = None, ""
        try:
            image = capture_photo(photo_device(source), cancelled)
            if cancelled():
                return
            # The high-resolution photo may have a different field of view.
            # Locate the face afresh and refine its crop on the actual still.
            tracker.reset()
            if request.hair_view is not None:
                from .scalp import ScanCamera

                view = ScanCamera().take(image, request.hair_view)
            else:
                tracker.landmarks(image)
                view = View.take(
                    image, tracker.predict(image, smoothing=False), chin_up=request.chin_up
                )
        except ScanIssue as error:
            message = error.cue
        except Exception as error:  # noqa: BLE001 - resume preview even on driver failure
            message = str(error) or "The photo could not be taken."
        with self.gate:
            if not cancelled():
                if view is None:
                    self.framing = False
                self.shot = None
                self.photo_ready.emit(request, view, message)

    def _preview(self, source, token, tracker, offset):
        tracker.reset()
        rate = FrameRate()
        last = loop = 0
        last_read = time.perf_counter()
        framing = self.framing
        with Stream(source, framing=framing) as stream:
            while token == self.generation and self.shot is None and framing == self.framing:
                frame = stream.next(last)
                if frame is None:
                    if time.perf_counter() - last_read > 12:
                        raise RuntimeError(
                            "Input timed out. Check camera permissions or choose another source."
                        )
                    continue
                last_read = time.perf_counter()
                if frame.loop != loop:
                    tracker.reset()
                last, loop = frame.number, frame.loop
                if offset:
                    frame = replace(frame, number=last + offset)
                p = tracker.predict(
                    frame.image,
                    self.smooth,
                    self.lock,
                    self.identity,
                    expression_gain=self.expression_gain,
                )
                fps = rate.observe(time.perf_counter(), p is not None)
                with self.gate:
                    if token == self.generation:
                        notify = self.output is None
                        self.output = (frame, p, fps)
                        if notify:
                            self.frame_ready.emit()
        return offset + last
