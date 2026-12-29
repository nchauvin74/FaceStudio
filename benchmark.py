"""Local, unpaced pipeline benchmark. Camera frames are never saved."""

import argparse
import time

import cv2
import numpy as np

from studio.assets import DEMO
from studio.tracking import Tracker


def benchmark(device, frames, source):
    tracker = Tracker(device, lambda msg: print(msg, flush=True))
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("Could not open the test video")
    results = []
    duration = []
    try:
        for i in range(frames + 5):
            ok, img = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = capture.read()
                tracker.reset()
            if not ok:
                raise RuntimeError("Could not read test video")
            start = time.perf_counter()
            p = tracker.predict(img)
            if i >= 5 and p:
                duration.append((time.perf_counter() - start) * 1000)
                results.append(p.ms)
    finally:
        capture.release()
    if not results:
        raise RuntimeError("No face found")
    print(f"{tracker.backend}   {len(results)}/{frames} frames tracked")
    for label, values in zip(
        ["GLR + crop", "GMR + crop/filter", "Head", "Total"], [*np.array(results).T, duration]
    ):
        median, tail = np.percentile(values, [50, 95])
        print(f"{label:20} {median:.2f} ms median   {tail:.2f} ms p95")
    print(
        f"{1000 / np.mean(duration):.1f} processed frames/s (excludes capture, display and untracked frames)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--frames", type=int, default=95)
    parser.add_argument("--video", default=DEMO)
    args = parser.parse_args()
    benchmark(args.device, args.frames, args.video)
