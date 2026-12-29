"""Bounded camera capture. There is always at most one pending frame."""

import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import DEMO, ROOT


def cameras():
    if sys.platform == "win32":
        from cv2_enumerate_cameras import enumerate_cameras

        devices = [(c.name, c.index) for c in enumerate_cameras(cv2.CAP_DSHOW)]
        devices.sort(
            key=lambda item: ("mx brio" not in item[0].lower(), "brio" not in item[0].lower())
        )
        if devices:
            return devices
    return [("Camera 0", 0), ("Camera 1", 1)]


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float
    number: int
    loop: int


def photo_device(index):
    if sys.platform != "win32":
        raise RuntimeError(
            "Native still capture requires Windows. Use create_avatar.py with photos."
        )
    from cv2_enumerate_cameras import enumerate_cameras

    for device in enumerate_cameras(cv2.CAP_DSHOW):
        if device.index == index:
            return device.path or "", device.name
    raise RuntimeError("Camera disconnected. Select the camera again.")


def decode_photo(payload):
    if len(payload) < 10 or payload[8:10] != b"BM":
        raise RuntimeError("Incomplete still from the camera. Please try again.")
    width, height = struct.unpack_from("<II", payload)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8, offset=8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (height, width):
        raise RuntimeError(f"Camera did not deliver the requested {width} × {height} photo.")
    return image


def capture_photo(device, cancelled):
    """Run after releasing DirectShow. Bound driver waits and discard cancelled shots."""
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    command = [python, "-m", "studio.still", *device]
    with subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as proc:
        deadline = time.monotonic() + 18
        while True:
            if cancelled() or time.monotonic() >= deadline:
                proc.kill()
                proc.communicate()
                raise RuntimeError("Photo interrupted or timed out. Please try again.")
            try:
                payload, error = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
    if proc.returncode:
        raise RuntimeError(
            error.decode(errors="replace").strip()[-180:] or "Windows photo capture failed."
        )
    return decode_photo(payload)


def _open(index, framing=False):
    if index is None:
        return cv2.VideoCapture(str(DEMO))
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    brio = sys.platform == "win32" and any(
        idx == index and "mx brio" in name.lower() for name, idx in cameras()
    )
    capture = cv2.VideoCapture(index, api)
    if framing and brio:
        # Between guided stills the default Brio stream is ready in one
        # second. Each DirectShow size/rate renegotiation reopens the device.
        return capture
    if capture.isOpened():
        # Windows exposes the MX Brio's native 720p60 stream as YUY2. Avoid
        # asking DirectShow to negotiate a compressed mode it doesn't list.
        codec = "YUY2" if brio else "MJPG"
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_FPS, 60)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class Stream:
    def __init__(self, index, framing=False):
        self.index = index
        self.framing = framing
        self.stop = threading.Event()
        self.arrived = threading.Condition()
        self.latest = None
        self.error = None
        self.reader = threading.Thread(target=self._read, name="capture", daemon=True)

    def __enter__(self):
        self.reader.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.reader.join(timeout=3)

    def next(self, after=0, timeout=0.5):
        with self.arrived:
            self.arrived.wait_for(
                lambda: self.error or (self.latest and self.latest.number > after), timeout
            )
            if self.error:
                raise RuntimeError(self.error)
            return self.latest if self.latest and self.latest.number > after else None

    def _read(self):
        cap = None
        timer = None
        try:
            if self.index is not None and sys.platform == "win32":
                # The DirectShow reader polls for a sample. A 15.6 ms Windows
                # timer quantum can otherwise bunch frames in pairs.
                from ctypes import windll

                if windll.winmm.timeBeginPeriod(1) == 0:
                    timer = windll.winmm
            cap = _open(self.index, framing=True) if self.framing else _open(self.index)
            if not cap.isOpened():
                raise RuntimeError(
                    "Camera unavailable. Close other camera apps or select another input."
                )
            demo = self.index is None
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            start = time.perf_counter()
            number = loop = 0
            while not self.stop.is_set():
                if demo and self.stop.wait(max(0, start + number / fps - time.perf_counter())):
                    break
                ok, frame = cap.read()
                if not ok and demo:
                    loop += 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        "No video frames. Check the camera and Windows camera permissions."
                    )
                number += 1
                with self.arrived:
                    self.latest = Frame(frame, time.perf_counter(), number, loop)
                    self.arrived.notify_all()
        except (cv2.error, RuntimeError, OSError, ValueError) as exc:
            with self.arrived:
                self.error = str(exc)
                self.arrived.notify_all()
        finally:
            if cap is not None:
                cap.release()
            if timer is not None:
                timer.timeEndPeriod(1)
