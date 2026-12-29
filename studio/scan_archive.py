"""Lossless local originals for the eight-shot guided capture."""

import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from .assets import ROOT
from .scan_angles import TARGETS

# Keep the original angles and filenames when replaying earlier eight-shot scans.
LEGACY_TARGETS = (
    (0, 25, 50, -25, -50, "top", "chin_up", "rear"),
    (0, 25, 55, -25, -55, "top", "chin_up", "rear"),
)


def _filename(index, target):
    name = {0: "front", "top": "crown", "chin_up": "chin-up", "rear": "back"}.get(target)
    if name is None:
        side = "left" if target > 0 else "right"
        name = f"{side}-{abs(target)}"
    return f"{index + 1:02d}-{name}.png"


def matching_scan(avatar, root=None):
    """Suggest only an unambiguous archive. The fitter also checks the recovered identity."""
    root = Path(root) if root is not None else ROOT / "Scans"
    matches = []
    for path in root.glob("*/scan.json"):
        try:
            manifest = json.loads(path.read_text("utf8"))
            shots = manifest["photos"]
            if not manifest["complete"] or len(shots) != avatar.views:
                continue
            angles = [float(p["yaw"]) for p in shots if p["target"] not in ("top", "rear")]
            if abs(max(angles) - min(angles) - avatar.yaw_span) < 0.001:
                matches.append(path.parent)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return matches[0] if len(matches) == 1 else None


def read_photos(folder):
    """Validate a completed archive before feeding the originals back into GNM."""
    folder = Path(folder)
    manifest = json.loads((folder / "scan.json").read_text("utf8"))
    shots = manifest["photos"]
    if manifest.get("schema") != 1 or not manifest.get("complete") or len(shots) != len(TARGETS):
        raise ValueError("A complete eight-photo Face Studio scan is required.")
    targets = tuple(shot["target"] for shot in shots)
    if targets not in (TARGETS, *LEGACY_TARGETS):
        raise ValueError("Unexpected scan photo order")
    for i, (target, shot) in enumerate(zip(targets, shots, strict=True)):
        name = _filename(i, target)
        if shot["file"] != name:
            raise ValueError(f"Expected {name} in scan order")
        photo = cv2.imdecode(np.fromfile(folder / name, "u1"), cv2.IMREAD_COLOR)
        if photo is None or photo.shape[:2] != (shot["height"], shot["width"]):
            raise ValueError(f"Missing or resized photograph: {name}")
        yield target, photo


def load_views(folder, tracker):
    from .avatar import View
    from .scalp import ScanCamera
    from .scan_angles import HAIR_TARGETS

    camera = ScanCamera()
    for target, image in read_photos(folder):
        if target in HAIR_TARGETS:
            yield camera.take(image, target)
        else:
            tracker.reset()
            tracker.landmarks(image)
            yield View.take(
                image, tracker.predict(image, smoothing=False), chin_up=target == "chin_up"
            )


def _publish(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ScanArchive:
    def __init__(self, root=None):
        root = Path(root) if root is not None else ROOT / "Scans"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y-%m-%d_%H-%M-%S_"), dir=root))
        self.shots = []

    def append(self, target, view):
        index = len(self.shots)
        if index >= len(TARGETS) or target != TARGETS[index]:
            raise ValueError("Unexpected scan photo order")
        name = _filename(index, target)
        h, w = view.image.shape[:2]
        ok, png = cv2.imencode(".png", view.image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("PNG encoding failed")
        _publish(self.folder / name, png)
        pose = view.pose if target in ("top", "rear") else view
        record = {
            "file": name,
            "width": w,
            "height": h,
            "target": target,
            "yaw": float(pose.yaw),
            "pitch": float(pose.pitch),
            "roll": float(getattr(pose, "roll", 0)),
        }
        shots = [*self.shots, record]
        manifest = {"schema": 1, "complete": len(shots) == len(TARGETS), "photos": shots}
        _publish(
            self.folder / "scan.json",
            json.dumps(manifest, indent=2, allow_nan=False).encode("utf8"),
        )
        self.shots = shots
        return name
