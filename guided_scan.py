"""Run a guided MX Brio scan, save a new local profile and measure live swaps."""

import argparse
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QTimer

from app import Window, create_app
from studio.assets import ROOT
from studio.avatar import Avatar, build
from studio.capture import cameras


def log(*args):
    print(*args, flush=True)


def save_scan(views, report, base=None):
    if base is None:
        avatar = build(views, report)
        name = "My Avatar"
    else:
        from studio.groom import update_hair

        report("Fitting the photographed crown and back")
        avatar = update_hair(base, views)
        name = "My Avatar - Hair"
    for n in range(1, 1000):
        path = ROOT / (f"{name}.npz" if n == 1 else f"{name} {n}.npz")
        try:
            with path.open("xb") as f:
                f.write(b"")
        except FileExistsError:
            continue
        avatar.save(path)
        saved = Avatar.load(path)
        if not all(
            np.array_equal(getattr(avatar, k), getattr(saved, k))
            for k in ("identity", "texture", "hair")
        ):
            raise ValueError("Profile verification failed")
        log(
            "SAVED",
            path.name,
            avatar.views,
            "views",
            round(avatar.yaw_span, 1),
            "degrees",
            round(avatar.error_px, 2),
            "px",
            len(avatar.hair),
            "hair splats",
        )
        return saved
    raise ValueError("Choose a new profile name")


class Guide:
    def __init__(self, w, profile=None, hair_only=False):
        self.w = w
        self.c = w.creator
        self.phase = -1
        self.profile = profile
        self.hair_only = hair_only
        self.base = None
        self.samples = []
        self.t = perf_counter()
        self.timer = QTimer(w)
        self.timer.timeout.connect(self.tick)
        self.timer.start(200)
        self.warm = 0
        self.last_message = ""
        self.c.setEnabled(False)
        self.c.title.setStyleSheet("color:#89efd3;font:600 15pt 'Segoe UI';")
        self.c.title.setText("Look at the camera")
        self.c.detail.setText(
            "Keep your head visible anywhere in the frame. The scan starts automatically."
        )
        self.w.presented.connect(self.sample)
        self.w.worker.status.connect(log)
        self.w.worker.failed.connect(log)
        self.w.landmark_toggle.setChecked(False)
        if profile:
            self.c.detail.setText("Opening your saved profile.")
            self.c.open_profile(profile)
        self.w.input.setEnabled(False)
        self.w.wire_toggle.setEnabled(False)

    def message(self, title, detail):
        self.c.title.setText(title)
        self.c.detail.setText(detail)
        if title != self.last_message:
            log(title)
            self.last_message = title

    def finish(self, title, detail):
        self.timer.stop()
        self.w.detail_scan = False
        self.w.presented.disconnect(self.sample)
        self.w.input.setEnabled(True)
        self.w.wire_toggle.setEnabled(True)
        self.c.setEnabled(True)
        self.c.title.setStyleSheet("")
        self.message(title, detail)

    def advance(self):
        self.phase += 1
        self.t = perf_counter()

    def tick(self):
        w = self.w
        if w.closing:
            self.timer.stop()
            return
        if not w.active:
            if self.phase >= 0:
                self.finish("Guide stopped", "Press Start to resume the camera.")
            return
        if self.phase < 0:
            self.advance()
            if self.profile and not self.hair_only:
                self.phase = 5
            log("CAMERA", w.input.currentText())
        elapsed = perf_counter() - self.t
        if self.phase == 0:
            if self.hair_only:
                if self.c.job is not None:
                    return
                if self.c.profile is None:
                    self.finish("Profile unavailable", "Open a saved avatar and select Scan hair.")
                    return
                self.base = self.c.profile
            if w.camera.frame is None or elapsed < 2:
                self.message(
                    "Face forward",
                    "For fine detail, aim for half the image height. Any position in the frame works."
                    if w.detail_scan
                    else "Keep your chin and hair in view anywhere in the frame. Relax your mouth.",
                )
                return
            self.c.setEnabled(True)
            self.c.begin()
            self.c.scan_video(hair_only=self.hair_only)
            if self.c.archive is not None:
                log("PHOTO FOLDER", self.c.archive.folder)
            self.phase = 4
            return
        if self.phase == 4:
            if not self.c.capturing:
                self.finish("Guide stopped", "Select Create avatar to start a new scan.")
                return
            if self.c.timer.isActive() or self.c.pending is not None:
                return
            if len(self.c.views) != len(self.c.targets):
                self.finish("Photo interrupted", self.c.detail.text())
                return
            views = self.c.views.copy()
            self.c.end(keep_audio=True)
            self.message("Building your avatar", "You can relax. Stay in view for the live test.")
            log("SCAN SIZE", views[0].image.shape)
            self.c.start_job(
                "Fitting the captured views",
                lambda report: save_scan(views, report, self.base),
                "Ready",
            )
            self.advance()
        elif self.phase == 5 and self.c.job is None:
            if self.c.profile is None or self.c.profile is self.base:
                self.finish("Scan failed", "Please repeat the scan.")
                return
            self.c.setEnabled(False)
            self.message(
                "Your avatar is ready",
                "Look ahead for a moment while the renderer warms up.",
            )
            self.advance()
        elif self.phase == 6 and elapsed > 90:
            self.finish("Avatar ready", "No stable face for timing. Press Start to animate.")
            w.toggle()
        elif self.phase == 7:
            action = (
                "Smile and blink"
                if elapsed < 6
                else "Turn slightly from side to side"
                if elapsed < 13
                else "Look ahead and speak naturally"
            )
            self.message(
                action,
                f"Testing live Gaussian splats    ·    {max(0, 20 - elapsed):.0f} seconds remaining",
            )

    def sample(self, f, now):
        if self.phase < 6 or not self.w.active or self.w.closing:
            return
        p = self.w.camera.prediction
        valid = (
            p is not None
            and f.stages_ms is not None
            and p.pose.identity is self.c.profile.identity
            and self.w.view.splats
            and self.w.view.cloud is not None
            and not self.w.view.wire
        )
        if self.phase == 6:
            self.warm = self.warm + 1 if valid else 0
            if self.warm < 90:
                return
            self.advance()
            log(
                "LIVE TEST",
                self.w.camera.frame.shape,
                self.w.view.cloud.cloud.vertices,
                "skin splats",
            )
        self.samples.append((f, now, valid))
        elapsed = now - self.samples[0][1]
        if elapsed < 20:
            return
        first = self.samples[0][0]
        frames = self.samples[1:]
        valid = [(a, t) for a, t, ok in frames if ok]
        captured = f.number - first.number
        rate = len(valid) / elapsed
        log(
            "RESULT",
            round(elapsed, 3),
            "s",
            round(captured / (f.captured - first.captured), 3),
            "camera fps",
            round(len(frames) / elapsed, 3),
            "view fps",
            round(rate, 3),
            "tracked splat fps",
            len(valid),
            len(frames),
            "skipped",
            captured - len(frames),
        )
        if valid:
            times = np.array([a.stages_ms for a, t in valid])
            log("TRACK ms median,p95", np.percentile(times.sum(1), [50, 95]))
            log(
                "SWAP ms median,p95",
                np.percentile([(t - a.captured) * 1000 for a, t in valid], [50, 95]),
            )
        self.finish(
            f"Avatar saved   ·   {rate:.2f} FPS",
            f"Live splats   ·   {len(valid)} of {len(frames)} frames tracked. Press Stop to release the camera.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--avatar", help="Skip the scan and test this existing profile")
    mode.add_argument(
        "--hair", metavar="PROFILE", help="Capture two hair views for this saved avatar"
    )
    mode.add_argument(
        "--detail", action="store_true", help="Suggest closer framing for fine facial detail"
    )
    args = parser.parse_args()
    cam = next((i for name, i in cameras() if "mx brio" in name.lower()), None)
    if cam is None:
        parser.error("Connect the MX Brio and try again.")
    app = create_app(multisampling=0)
    window = Window(SimpleNamespace(camera=cam, device="cuda", demo=False, detail=args.detail))
    assert window.input.currentData() == cam
    guide = Guide(window, args.avatar or args.hair, hair_only=bool(args.hair))
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())
