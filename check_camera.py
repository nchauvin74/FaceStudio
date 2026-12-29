"""Run a bounded camera test. Print aggregate timings only."""

import argparse
import time
from types import SimpleNamespace

import cv2
import numpy as np

from studio.assets import DEMO
from studio.capture import Stream, cameras
from studio.tracking import Tracker


def check(index, seconds):
    tracker = Tracker(status=lambda msg: print(msg, flush=True))
    times = []
    read = tracked = last = 0
    with Stream(index) as source:
        first = source.next(timeout=12)
        if first is None:
            raise RuntimeError("Timed out waiting for the camera")
        h, w = first.image.shape[:2]
        start = time.perf_counter()
        last = first.number
        while time.perf_counter() < start + seconds:
            frame = source.next(last)
            if frame is None:
                continue
            last = frame.number
            read += 1
            p = tracker.predict(frame.image)
            if p:
                times.append((time.perf_counter() - frame.timestamp) * 1000)
                tracked += 1
        elapsed = time.perf_counter() - start
    print(
        f"{w}x{h}  {read} processed  {tracked} tracked  {(last - first.number) / elapsed:.1f} capture fps  {read / elapsed:.1f} processed fps"
    )
    if times:
        print(
            f"Read to vertices median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms"
        )
    if not read:
        raise RuntimeError("The camera stopped producing frames")


class SyntheticCamera:
    """Predecode 100 synthetic frames and deliver a paced 720p60 test stream."""

    def __init__(self, _):
        self.frames = []
        cap = cv2.VideoCapture(str(DEMO))
        try:
            while len(self.frames) < 100:
                ok, image = cap.read()
                if not ok:
                    break
                frame = np.full((720, 1280, 3), 23, np.uint8)
                frame[:, 352:928] = cv2.resize(image, (576, 720))
                self.frames.append(frame)
        finally:
            cap.release()
        self.index = 0
        self.start = time.perf_counter()

    def read(self):
        delay = self.start + self.index / 60 - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        frame = self.frames[self.index % len(self.frames)]
        self.index += 1
        return True, frame

    def isOpened(self):
        return bool(self.frames)

    def get(self, _):
        return 60

    def release(self):
        self.frames.clear()


def preview(index, seconds, profile=None, postprocess=None, age=None):
    """Measure swaps of unique frames, including frames with no face."""
    from PySide6.QtCore import QTimer

    from app import Window, create_app

    app = create_app(multisampling=0 if profile else 4)
    window = Window(
        SimpleNamespace(
            camera=index, device="auto", demo=False, render=postprocess or "splats", age=age
        )
    )
    if window.input.currentData() != index:
        window.close()
        app.exec()
        raise RuntimeError(f"Camera {index} is unavailable")
    window.input.setEnabled(False)
    if profile:
        from studio.avatar import Avatar

        window.creator.start_job("Testing avatar", lambda _: Avatar.portrait(profile), "Splat test")
    samples = []
    enhanced = []
    latest_result = None
    errors = []
    finished = False

    def sample(timing, now):
        nonlocal finished
        if postprocess and (
            window.enhanced_frames < 12 or window.creator.postprocess != postprocess
        ):
            return
        if finished or timing.number <= 120 or (profile and not window.creator.selected):
            return
        if not samples:
            h, w = window.camera.frame.shape[:2]
            print(f"{window.input.currentText()}  {w}x{h}  measuring for {seconds:g} s", flush=True)
        elif (
            latest_result is not None
            and latest_result[0] is timing
            and timing.stages_ms is not None
        ):
            # DLSS presents the processed pose. Ignore repeated paints and
            # results superseded before the display actually swapped.
            enhanced.append(latest_result[1])
        samples.append((timing, now))
        if now - samples[0][1] >= seconds:
            finished = True
            QTimer.singleShot(0, window.close)

    window.presented.connect(sample)

    def on_update(ms):
        nonlocal latest_result
        latest_result = window.view.drawn_timing, ms

    window.view.enhanced.connect(on_update)
    window.video.status.connect(lambda _, s: print(s, flush=True))
    window.video.failed.connect(lambda _, s: errors.append(s))
    window.video.failed.connect(lambda *_: window.close())
    window.worker.status.connect(lambda msg: print(msg, flush=True))
    window.worker.failed.connect(lambda _: window.close())
    QTimer.singleShot(int((seconds + 75) * 1000), window.close)
    window.show()
    app.exec()
    if not finished:
        if not errors and window.frames_shown and not samples and postprocess:
            raise RuntimeError(
                f"Received {window.frames_shown} preview frames but too few tracked "
                "results to benchmark. Keep your face visible in the camera view."
            )
        raise RuntimeError(f"Preview check ended early. {errors or window.camera.message}")
    first, start = samples[0]
    last, end = samples[-1]
    elapsed = end - start
    frames = samples[1:]  # The first swap is the time origin.
    captured = last.number - first.number
    valid = [(f, t) for f, t in frames if f.stages_ms is not None]
    print(
        f"{elapsed:.2f} s   {captured / (last.captured - first.captured):.2f} capture FPS   "
        f"{len(frames) / elapsed:.2f} preview FPS   {len(valid) / elapsed:.2f} tracked mesh FPS"
    )
    print(f"{len(valid)}/{len(frames)} displayed frames tracked, {captured - len(frames)} skipped")
    if postprocess:
        from studio.video import DLSS_MODES

        label = DLSS_MODES[postprocess]
        if not enhanced:
            raise RuntimeError(f"No new {label} results during the measurement")
        print(
            f"{label} {len(enhanced) / elapsed:.2f} updates/s, {len(enhanced)} outputs, "
            f"{np.median(enhanced):.2f} ms median, {np.percentile(enhanced, 95):.2f} ms p95"
        )
    if valid:
        stages = np.array([f.stages_ms for f, _ in valid])
        latency = [(t - f.captured) * 1000 for f, t in valid]
        for label, times in zip(
            ["GLR", "GMR", "Head", "Tracking", "Read to swap"],
            [*stages.T, stages.sum(axis=1), latency],
            strict=True,
        ):
            median, p95 = np.percentile(times, [50, 95])
            print(f"{label:14} {median:.2f} ms median   {p95:.2f} ms p95")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int)
    source.add_argument("--mx-brio", action="store_true", help="Require an MX Brio by device name")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--preview", action="store_true", help="Include the visible OpenGL viewer")
    parser.add_argument("--avatar", help="Test a saved avatar with the live splat renderer")
    parser.add_argument("--age", type=int, help="Relative age adjustment (-100 to +100)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dlss5-native",
        action="store_const",
        const="dlss5-native",
        dest="mode",
        help="Measure DLSS 5 with per-pixel renderer motion and depth",
    )
    modes.add_argument(
        "--dlss5",
        action="store_const",
        const="dlss5",
        dest="mode",
        help="Measure community DLSS 5 outputs separately",
    )
    source.add_argument(
        "--synthetic", action="store_true", help="Use a 720p60 test stream without a webcam"
    )
    args = parser.parse_args()
    if args.age is not None and (not args.avatar or not -100 <= args.age <= 100):
        parser.error("--age requires --avatar and a value between -100 and 100")
    if args.mode and not args.avatar:
        parser.error(f"--{args.mode} requires --avatar")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    if args.mx_brio:
        args.camera = next((i for name, i in cameras() if "mx brio" in name.lower()), None)
        if args.camera is None:
            parser.error("MX Brio not found. Connect the camera and try again.")
    elif args.camera is None and not args.synthetic:
        args.camera = cameras()[0][1]
    if args.synthetic:
        from unittest.mock import patch

        with (
            patch("studio.capture._open", SyntheticCamera),
            patch("studio.ui.cameras", return_value=[("Synthetic 60 FPS", 99)]),
        ):
            preview(99, args.seconds, args.avatar, args.mode, args.age)
    elif args.preview or args.avatar:
        preview(args.camera, args.seconds, args.avatar, args.mode, args.age)
    else:
        check(args.camera, args.seconds)
