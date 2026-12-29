"""Send rendered images and optional engine geometry to one persistent D3D12 process."""

import struct
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np

from .dlss_assets import SIZE, prepare
from .video import Enhanced, compatible


class DlssProcessor:
    def __init__(self, status, cancelled, *, native=False):
        import msvcrt

        self.previous = self.child = None
        self.native = native
        self.cancelled = cancelled
        self.done = threading.Event()
        self.deadline = None
        self.timeout = False
        status("Verifying DLSS 5 runtime")
        exe = prepare()
        # The runtime writes a single session log. Concurrent helpers would
        # invalidate each other's neural evidence.
        self.resources = ExitStack()
        try:
            lease = self.resources.enter_context((exe.parent / "session.lock").open("a+b"))
            lease.seek(0)
            try:
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("DLSS 5 is in use by another Face Studio window.") from exc
            self.errors = self.resources.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
            monitor = threading.Thread(target=self.watchdog, daemon=True)
            monitor.start()
            self.resources.callback(monitor.join)
            status("Starting DLSS 5 with native motion" if native else "Starting DLSS 5 on RTX")
            args = [exe, "--geometry"] if native else [exe]
            header = f"FSNR{2 if native else 1} {SIZE}\n".encode()
            # The proxy reads its INI before main(). A first-run configuration
            # change takes effect on the next launch, hence one bounded retry.
            for attempt in range(2):
                if cancelled.is_set():
                    raise RuntimeError("DLSS 5 cancelled.")
                self.deadline = time.monotonic() + 75
                self.child = subprocess.Popen(
                    args,
                    cwd=exe.parent,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self.errors,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                reply = self.child.stdout.readline(80)
                if reply == header:
                    self.deadline = None
                    return
                code = self.stop_child()
                if reply.startswith(b"FSNR"):
                    raise RuntimeError("Renderer version mismatch. Run Setup DLSS 5.cmd.")
                if code != 24 or attempt:
                    raise self.failure(code)
        except BaseException:
            self.close()
            raise

    def watchdog(self):
        # Windows pipe reads and writes can both block after a driver hang.
        while not self.done.wait(0.1):
            proc, end = self.child, self.deadline
            if proc is None or end is None:
                continue
            if self.cancelled.is_set() and self.done.wait(0.25):
                return  # Let a healthy frame finish and the renderer shut down cleanly.
            if self.cancelled.is_set() or time.monotonic() > end:
                self.timeout = not self.cancelled.is_set()
                if proc.poll() is None:
                    proc.kill()
                return

    def stop_child(self):
        proc = self.child
        if proc is None:
            return None
        self.child = None
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.stdout.close()
        try:
            return proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()

    def close(self):
        self.done.set()
        try:
            self.stop_child()
        finally:
            self.resources.close()

    def failure(self, code):
        if self.timeout:
            return RuntimeError("DLSS 5 timed out. Check the NVIDIA driver.")
        self.errors.seek(0)
        message = self.errors.read(1024).decode(errors="replace").strip()
        return RuntimeError(
            message or f"DLSS 5 stopped ({code}). Check neural-runtime/ReShade.log."
        )

    def process(self, frame):
        if frame.rgb.shape != (SIZE, SIZE, 3) or frame.rgb.dtype != np.uint8:
            raise ValueError(f"DLSS 5 requires a {SIZE} × {SIZE} RGB8 portrait.")
        start = time.perf_counter()
        pixels = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGRA)
        reset = not compatible(self.previous, frame)
        if self.native:
            guides = frame.guides
            if (
                guides is None
                or guides.shape != (SIZE, SIZE, 4)
                or guides.dtype != np.float32
                or not guides.flags.c_contiguous
            ):
                raise ValueError("Native motion requires full-resolution RGBA32F geometry guides.")
            elapsed = 1000 / 30 if reset else max(1.0, (frame.stamp - self.previous.stamp) * 1000)
        self.deadline = start + 15
        try:
            self.child.stdin.write(bytes([reset]))
            self.child.stdin.write(memoryview(pixels))
            if self.native:
                self.child.stdin.write(struct.pack("<f", elapsed))
                self.child.stdin.write(memoryview(guides))
            self.child.stdin.flush()
            data = self.child.stdout.read(pixels.nbytes)
        except OSError as exc:
            raise self.failure(self.stop_child()) from exc
        finally:
            self.deadline = None
        if len(data) != pixels.nbytes:
            raise self.failure(self.stop_child())
        image = np.frombuffer(data, np.uint8).reshape(pixels.shape)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        self.previous = frame
        return Enhanced(frame, rgb, (time.perf_counter() - start) * 1000)
