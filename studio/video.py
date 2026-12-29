"""Bounded local video-to-video stage. No camera buffers enter this worker."""

import threading
import traceback
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal

DLSS_MODES = {"dlss5": "DLSS 5 · Community", "dlss5-native": "DLSS 5 · Native motion"}
RENDER_MODES = {"mesh": "Standard mesh", "splats": "Gaussian splatting", **DLSS_MODES}


@dataclass
class RenderFrame:
    rgb: np.ndarray
    coordinates: np.ndarray
    orientation: np.ndarray
    stamp: float
    tracked: bool
    guides: np.ndarray | None = None


@dataclass
class Enhanced:
    source: RenderFrame
    rgb: np.ndarray
    elapsed_ms: float


def compatible(previous, current):
    """Drop history on jumps, tracking loss or a large change in viewing direction."""
    return (
        previous is not None
        and current.tracked == previous.tracked
        and 0 <= current.stamp - previous.stamp < 0.55
        and np.sum(previous.orientation * current.orientation) > 2.68
        # Use planar distance so horizontal and vertical jumps are treated like diagonal ones.
        and np.linalg.norm(
            previous.coordinates[::24, :2] - current.coordinates[::24, :2], axis=1
        ).mean()
        < 0.065
    )


class VideoWorker(QThread):
    changed = Signal()
    status = Signal(int, str)
    failed = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.gate = threading.Condition()
        self.backend = None
        self.cancelled = threading.Event()
        self.epoch = 0
        self.enabled = self.closing = self.ready = self.busy = False
        self.work = self.result = None

    def select(self, enabled, backend=None):
        if enabled and backend not in DLSS_MODES:
            raise ValueError(f"Unsupported video backend: {backend}")
        with self.gate:
            target = backend if enabled else None
            if target != self.backend:
                self.cancelled.set()
                self.cancelled = threading.Event()
            self.backend = target
            self.ready = False
            self.epoch += 1
            self.enabled = enabled
            self.result = self.work = None
            self.gate.notify()
        if enabled and not self.isRunning() and not self.closing:
            self.start()

    def close(self):
        with self.gate:
            self.closing = True
            self.cancelled.set()
            self.enabled = False
            self.epoch += 1
            self.result = self.work = None
            self.gate.notify()

    def available(self):
        with self.gate:
            # At most two outstanding poses, including completed frames until
            # the UI takes ownership of them.
            return (
                self.enabled
                and self.ready
                and self.work is None
                and int(self.busy) + int(self.result is not None) < 2
            )

    def offer(self, frame):
        with self.gate:
            if not self.available():
                return False
            self.work = frame
            self.gate.notify()
            return True

    def take(self):
        with self.gate:
            result, self.result = self.result, None
            if result is not None:
                self.gate.notify()
            return result

    def run(self):
        dlss = None
        last_epoch = -1
        while True:
            with self.gate:
                while not self.closing and self.epoch == last_epoch and self.work is None:
                    self.gate.wait()
                if self.closing:
                    break
                epoch, backend, cancelled = self.epoch, self.backend, self.cancelled
                reset = last_epoch != epoch
                last_epoch = epoch
                frame, self.work = self.work, None
                self.busy = self.enabled
            if dlss is not None and dlss.cancelled is not cancelled:
                dlss.close()
                dlss = None
            if backend is None:
                continue

            def status(msg, epoch=epoch):
                self.status.emit(epoch, msg)

            try:
                if dlss is None:
                    from .dlss import DlssProcessor

                    dlss = DlssProcessor(status, cancelled, native=backend == "dlss5-native")
                if reset:
                    dlss.previous = None
                output = dlss.process(frame) if frame is not None else None
                with self.gate:
                    # Start evaluation as soon as the preceding pose finishes.
                    # Wait only to publish, never overwriting an unconsumed pose.
                    while self.result is not None and self.epoch == epoch and not self.closing:
                        self.gate.wait()
                    self.busy = False
                    if self.enabled and self.epoch == epoch:
                        self.ready = True
                        self.result = output
                self.changed.emit()
            except Exception as e:  # noqa: BLE001 - route setup and GPU errors back to the viewer
                if dlss is not None:
                    dlss.close()
                    dlss = None
                with self.gate:
                    self.busy = self.ready = False
                    if epoch != self.epoch:
                        continue
                    self.enabled = False
                    self.work = None
                traceback.print_exc()
                self.failed.emit(epoch, str(e))
        if dlss is not None:
            dlss.close()
