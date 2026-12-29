"""Acceptance, privacy and image fidelity of guided capture."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from studio.avatar import View
from studio.creator import Creator
from studio.scalp import HeadPose, ScalpPhoto
from studio.scan_angles import TARGETS
from studio.scan_archive import ScanArchive, read_photos


class PhotoArchiveTests(unittest.TestCase):
    def scan(self, folder):
        c = Mock()
        c.host.closing = False
        c.capturing = True
        c.retries = 0
        c.timer.isActive.return_value = True
        c.targets, c.views, c.archive = TARGETS, [], ScanArchive(folder)
        return c

    def test_full_resolution_accepted_only_and_preserved_between_scans(self):
        with tempfile.TemporaryDirectory() as temp:
            c = self.scan(temp)
            folder = c.archive.folder
            frame = np.zeros((1080, 1920, 3), "u1")
            frame[::3, ::4] = [18, 241, 222]
            Creator.received_photo(c, c.pending, View(frame, None, None, None, 41, 1), "")
            self.assertFalse(list(folder.iterdir()))
            for i, target in enumerate(TARGETS):
                shot = frame.copy()
                shot[0, 0] = [i, 90, 72]
                if target in ("top", "rear"):
                    pose = HeadPose(
                        (120, 95, 110, 140),
                        180 if target == "rear" else 0,
                        -60 if target == "top" else 0,
                        0,
                    )
                    photo = ScalpPhoto(target, shot, pose, None, (0, 0))
                else:
                    photo = View(
                        shot,
                        None,
                        None,
                        None,
                        0 if target == "chin_up" else target,
                        1,
                        pitch=30 if target == "chin_up" else 0,
                    )
                Creator.received_photo(c, c.pending, photo, "")
                report = json.loads((folder / "scan.json").read_text("utf8"))
                self.assertEqual(report["complete"], i == 7)
                if i == 2:
                    with self.assertRaises(ValueError):
                        list(read_photos(folder))
                self.assertEqual(len(report["photos"]), i + 1)
                file = folder / report["photos"][-1]["file"]
                np.testing.assert_array_equal(
                    cv2.imdecode(np.fromfile(file, "u1"), cv2.IMREAD_COLOR), shot
                )
            self.assertNotEqual(self.scan(temp).archive.folder, folder)
            self.assertEqual(len(list(folder.glob("*.png"))), 8)
            self.assertEqual(report["photos"][2]["file"], "03-left-60.png")
            self.assertEqual(report["photos"][4]["file"], "05-right-60.png")
            self.assertFalse(list(folder.glob("*.part")))
            for i, (target, image) in enumerate(read_photos(folder)):
                self.assertEqual(target, TARGETS[i])
                np.testing.assert_array_equal(image, c.views[i].image)

    def test_earlier_profiles_replay_without_mixing_target_angles(self):
        for angle in (50, 55):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                names = [
                    "front",
                    "left-25",
                    f"left-{angle}",
                    "right-25",
                    f"right-{angle}",
                    "crown",
                    "chin-up",
                    "back",
                ]
                targets = [0, 25, angle, -25, -angle, "top", "chin_up", "rear"]
                shots = []
                for i, (name, target) in enumerate(zip(names, targets, strict=True), start=1):
                    filename = f"{i:02d}-{name}.png"
                    cv2.imencode(".png", np.zeros((2, 3, 3), "u1"))[1].tofile(folder / filename)
                    shots.append({"target": target, "file": filename, "height": 2, "width": 3})
                manifest = {"schema": 1, "complete": True, "photos": shots}
                path = folder / "scan.json"
                path.write_text(json.dumps(manifest), "utf8")
                self.assertEqual([t for t, _ in read_photos(folder)], targets)
                shots[4]["target"] = -60
                path.write_text(json.dumps(manifest), "utf8")
                with self.assertRaises(ValueError):
                    list(read_photos(folder))

    def test_disk_failure_stops_before_advancing(self):
        with tempfile.TemporaryDirectory() as temp:
            c = self.scan(temp)
            c.archive.folder = Path(temp) / "missing"
            Creator.received_photo(
                c, c.pending, View(np.zeros((32, 32, 3), "u1"), None, None, None, 0, 1), ""
            )
            c.timer.stop.assert_called_once()
            self.assertFalse(c.views)
            self.assertIn("Could not save photo", c.feedback.call_args.args[0])
