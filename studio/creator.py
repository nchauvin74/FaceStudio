"""Guided webcam capture and local avatar management."""

from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from .assets import MODELS, ROOT
from .avatar import Avatar, ScanIssue, View, build
from .fit_dialog import FitDialog, ReviewDialog
from .glb import export
from .photo_fit import Result, from_scan, refine
from .portrait import AgeShape
from .scalp import ScalpPhoto, ScanCamera
from .scan_angles import (
    ANNOUNCEMENTS,
    BACK_TOLERANCE,
    BACK_YAW,
    CHIN_PITCH,
    CROWN_PITCH,
    HAIR_TARGETS,
    PITCH_TOLERANCE,
    TARGETS,
    TOLERANCE,
    face_cue,
    in_range,
)
from .scan_archive import ScanArchive
from .texture import normals
from .video import DLSS_MODES, RENDER_MODES
from .voice import CUES, Voice


class Job(QThread):
    progress = Signal(str)

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.error = None
        self.result = None
        self.comparison = None

    def report(self, text):
        if self.isInterruptionRequested():
            raise InterruptedError("Refinement stopped.")
        self.progress.emit(text)

    def run(self):
        try:
            self.result = self.task(self.report)
            if isinstance(self.result, Result):
                self.comparison = self.result
                self.result = self.comparison.avatar
            if isinstance(self.result, Avatar):
                self.progress.emit("Preparing skin detail and age controls")
                _ = self.result.surface
                self.rest = rest_mesh(self.result)
                self.rest.age_shape = AgeShape(self.rest.vertices * np.float32([1, -1, -1]))
        except Exception as exc:  # noqa: BLE001 - propagate a failed offline job to the Qt UI
            self.error = str(exc) or type(exc).__name__
        finally:
            self.task = None


def button(name, action, tip=""):
    item = QPushButton(name)
    item.setCursor(Qt.PointingHandCursor)
    item.clicked.connect(action)
    item.setToolTip(tip)
    return item


def rest_mesh(avatar):
    with np.load(MODELS / "gnm_head.npz") as d:
        v = d["template_vertex_positions"] + np.einsum(
            "i,ivc->vc", avatar.identity, d["vertex_identity_basis"]
        )
        v *= np.float32([1, -1, -1])
        return SimpleNamespace(vertices=v, normals=normals(v, d["triangles"]))


class Creator(QFrame):
    def __init__(self, window):
        super().__init__()
        self.host = window
        self.setObjectName("panel")
        self.profile = self.rest = self.job = None
        self.views = []
        self.targets = TARGETS
        self.pose_camera = None
        self.archive = None
        self.retries = 0
        self.voice = Voice()
        self.capturing = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.sample)
        self.last_image = None
        self.pending = None
        self.last_size = ""
        self.host.worker.photo_ready.connect(self.received_photo)
        self.resuming = False
        self.selection = QComboBox()
        for key, title in [
            *RENDER_MODES.items(),
            ("live", "Live estimate"),
            ("rest", "Rest pose"),
        ]:
            self.selection.addItem(title, key)
        self.choose("live")
        self.selection.setAccessibleName("Render output")
        self.selection.setToolTip(
            "Both DLSS 5 modes use the unsigned community runtime. Native motion uses "
            "the avatar’s geometry and depth. Community estimates motion from video."
        )
        self.selection.currentIndexChanged.connect(self.activate)
        self.create = button("Create avatar", self.begin, "Use this camera or the sample clip")
        self.create.setEnabled(False)
        self.open = button("Open…", self.load, "Load a Face Studio avatar")
        self.save = button(
            "Save…", self.save_profile, "Save the current avatar and its texture locally"
        )
        self.glb = button(
            "Export GLB…", self.export_profile, "Blender-compatible rig, shape keys and texture"
        )
        self.refine = button(
            "Refine…",
            self.refine_profile,
            "Compare this avatar with its eight original scan photos",
        )
        self.normal = [self.selection, self.create, self.open, self.refine, self.save, self.glb]
        self.photo = button(
            "Add photo", self.add, "Take a maximum-resolution still and resume preview"
        )
        self.scan = button(
            "Guided scan", self.scan_video, "Save eight full-resolution PNGs locally in Scans"
        )
        self.hair_scan = button(
            "Scan hair",
            lambda: self.scan_video(hair_only=True),
            "Keep the current avatar and capture only the crown and back",
        )
        self.speaker = button("Voice", self.toggle_voice)
        self.speaker.setCheckable(True)
        self.speaker.setChecked(self.voice.enabled)
        self.speaker.setEnabled(self.voice.model is not None)
        self.speaker.setToolTip(
            f"Offline guidance · Gradium {self.voice.model}"
            if self.voice.model
            else "Run Setup Scan.cmd to install voice guidance"
        )
        self.make = button("Build avatar", self.make_avatar)
        self.make.setObjectName("primary")
        self.build_fit = button(
            "Build + refine…",
            lambda: self.refine_profile(captured=True),
            "Build the avatar, then compare both renderers with all eight photos",
        )
        self.cancel = button("Cancel", self.end)
        self.controls = [
            self.speaker,
            self.photo,
            self.scan,
            self.hair_scan,
            self.make,
            self.build_fit,
            self.cancel,
        ]
        self.title = QLabel("Avatar")
        self.title.setObjectName("section")
        self.detail = QLabel("Use a short scan or three photos to create a head.")
        self.detail.setObjectName("sub")
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(34)
        text = QVBoxLayout()
        text.setSpacing(1)
        text.addWidget(self.title)
        text.addWidget(self.detail)
        row = QHBoxLayout(self)
        row.setContentsMargins(17, 8, 14, 8)
        row.setSpacing(9)
        row.addLayout(text, 1)
        for w in self.normal + self.controls:
            row.addWidget(w)
        self.show_controls(False)

    def show_controls(self, capturing):
        self.capturing = capturing
        for w in self.normal:
            w.setVisible(not capturing)
        for w in self.controls:
            w.setVisible(capturing)
        for w in (self.selection, self.save, self.glb):
            w.setEnabled(self.profile is not None)
        self.refine.setVisible(not capturing and self.profile is not None)
        if getattr(self.host, "conversing", False):
            self.create.hide()
            self.refine.hide()
        self.refine.setEnabled(self.profile is not None and self.profile.views == len(TARGETS))
        self.build_fit.setVisible(capturing and not self.demo)
        self.build_fit.setEnabled(False)
        if self.profile is None:
            self.selection.hide()

    @property
    def scanning_hair(self):
        return (
            self.timer.isActive()
            and len(self.views) < len(self.targets)
            and self.targets[len(self.views)] in HAIR_TARGETS
        )

    @property
    def selected(self):
        return self.profile is not None and self.selection.currentData() != "live"

    def choose(self, key):
        self.selection.setCurrentIndex(self.selection.findData(key))

    @property
    def static(self):
        return self.selected and self.selection.currentData() == "rest"

    @property
    def postprocess(self):
        mode = self.selection.currentData()
        return mode if self.selected and mode in DLSS_MODES else None

    def activate(self):
        host = self.host
        host.worker.identity = self.profile.identity if self.selected else None
        host.lock.setEnabled(not self.selected)
        if self.selected:
            host.lock.setChecked(False)
        host.view.set_avatar(
            self.profile if self.selected else None,
            self.selected and self.selection.currentData() != "mesh",
            self.rest,
        )
        host.configure_video()
        host.hint.hide()
        host.was_tracking = None
        if (
            self.static
            or not host.active
            or host.camera.prediction is None
            or (self.selected and host.camera.prediction.pose.identity is not self.profile.identity)
        ):
            host.view.submit(self.rest if self.selected else None)

    def begin(self):
        if not self.host.active:
            self.host.toggle()
        self.previous = self.selection.currentData()
        self.choose("live")
        self.demo = self.host.input.currentData() == -1
        self.show_controls(True)
        self.targets = TARGETS
        self.hair_scan.setVisible(not self.demo and self.profile is not None)
        self.speaker.setVisible(not self.demo)
        self.scan.setText("Scan 8 s" if self.demo else "Guided scan")
        self.last_size = ""
        self.feedback(
            "Keep your head visible anywhere in the frame. Look ahead and relax your face."
        )

    def feedback(self, message):
        self.detail.setText(message)
        self.detail.setToolTip(message)
        yaw = [v.yaw for v in self.views if not isinstance(v, ScalpPhoto)]
        covered = sum(
            [
                any(y < -TOLERANCE for y in yaw),
                any(in_range(y, 0) for y in yaw),
                any(y > TOLERANCE for y in yaw),
            ]
        )
        self.title.setText(
            f"Capture   ·   {len(self.views)} photos"
            + (f"   ·   {covered}/3 face angles" if yaw else "")
            + self.last_size
        )
        free = not self.timer.isActive() and self.pending is None
        self.make.setEnabled(
            (len(yaw) >= 3 or (self.targets == HAIR_TARGETS and len(self.views) == 2)) and free
        )
        self.build_fit.setEnabled(free and self.complete_scan())
        free = free and not self.resuming
        self.photo.setEnabled(
            free and self.targets != HAIR_TARGETS and len(self.views) < (32 if self.demo else 12)
        )
        self.scan.setEnabled(free)
        self.hair_scan.setEnabled(free)

    def toggle_voice(self):
        self.voice.enabled = self.speaker.isChecked()
        self.voice.stop()

    def end(self, *, keep_audio=False):
        self.timer.stop()
        if not keep_audio:
            self.voice.stop()
        self.pose_camera = None
        self.host.worker.cancel_photo()
        self.pending = None
        self.resuming = False
        self.views.clear()
        self.last_image = None
        self.photo.setEnabled(True)
        self.scan.setEnabled(True)
        self.scan.setText("Guided scan")
        self.show_controls(False)
        self.choose(self.previous)
        self.describe()

    def describe(self, message=None):
        a = self.profile
        self.title.setText(
            "Avatar"
            if a is None
            else f"My avatar   ·   {a.views} views   ·   {a.yaw_span:.0f}° span"
        )
        info = "Use a short scan or three photos to create a head."
        if a is not None:
            info = f"Median landmark error {a.error_px:.1f} px"
            if a.yaw_span < 30:
                info += "   ·   Turn farther to each side for better coverage."
        self.detail.setText(message or info)
        self.detail.setToolTip(info)

    def take(self):
        cam = self.host.camera
        if cam.frame is None or cam.frame is self.last_image:
            return "Waiting for a new frame"
        try:
            view = View.take(cam.frame, cam.prediction)
        except ValueError as e:
            return str(e)
        self.views.append(view)
        self.last_image = cam.frame
        return None

    def add(self):
        if not self.demo:
            self.request_photo()
            return
        msg = self.take()
        if not msg:
            if len(self.views) >= 3:
                msg = "Build now or add more angles. Only the best views are kept."
            else:
                msg = "Turn slightly to one side and hold still for the next photo."
        self.feedback(msg)
        self.photo.setEnabled(len(self.views) < 32)

    def request_photo(self):
        if self.pending is not None or self.resuming:
            return
        auto = self.timer.isActive()
        target = self.targets[len(self.views)] if auto else None
        if target not in HAIR_TARGETS and self.host.camera.prediction is None:
            self.feedback("Keep your face visible anywhere in the frame before taking a photo.")
            return
        self.pending = self.host.worker.request_photo(
            more_poses=auto and len(self.views) + 1 < len(self.targets),
            hair_view=target if target in HAIR_TARGETS else None,
            chin_up=target == "chin_up",
        )
        if self.pending is None:
            self.feedback("Waiting for the camera to resume.")
            return
        self.last_image = self.host.camera.frame
        if auto:
            self.voice.say("hold", urgent=True)
        self.feedback(
            "Hold still while the camera takes a full-resolution photo. Preview will resume automatically."
        )

    def received_photo(self, request, view, message):
        if self.host.closing or request is not self.pending or not self.capturing:
            return
        self.pending = None
        self.resuming = True
        self.last_image = self.host.camera.frame
        self.held = 0
        self.rear_hint = None
        auto = self.timer.isActive()
        correction = None
        if auto and isinstance(view, View):
            target = self.targets[len(self.views)]
            if target == "chin_up":
                view.chin_up = True
            correction = face_cue(view.yaw, target, pitch=view.pitch)
            if correction != "hold":
                message = (
                    f"Photo at {view.pitch:.1f}° pitch and {view.yaw:.1f}° yaw. Face forward with your chin at +{CHIN_PITCH}° ±{PITCH_TOLERANCE}°."
                    if view.chin_up
                    else f"Photo at {view.yaw:.1f}° outside {target}° ±{TOLERANCE}°."
                )
                view = None
        if view is None:
            self.retries += 1
            if (
                self.timer.isActive()
                and self.retries <= 2
                and (message in CUES or correction is not None)
            ):
                self.voice.say(correction or message, urgent=True)
                hint = f"{message} {CUES[correction]}" if correction else CUES[message]
                self.feedback("Retake   ·   " + hint)
                return
            self.timer.stop()
            self.voice.say("stop", urgent=True)
            self.scan.setText("Rescan")
            self.feedback(CUES.get(message, message) + "  Restart the scan when ready.")
            return
        h, w = view.image.shape[:2]
        if auto and self.targets == TARGETS and self.archive is not None:
            try:
                self.archive.append(self.targets[len(self.views)], view)
            except (OSError, ValueError, cv2.error) as error:
                self.timer.stop()
                self.voice.say("stop", urgent=True)
                self.scan.setText("Rescan")
                self.feedback(f"Could not save photo {len(self.views) + 1} in Scans. {error}")
                return
        self.last_size = f"   ·   {w} × {h}"
        self.views.append(view)
        if auto and len(self.views) == len(self.targets):
            self.timer.stop()
            self.voice.say("done", urgent=True)
            self.scan.setText("Rescan")
            saved = f"Photos in Scans/{self.archive.folder.name}. " if self.archive else ""
            action = "Build avatar or Build + refine" if self.complete_scan() else "Build avatar"
            self.feedback(f"Scan complete. {saved}Select {action}.")
        else:
            if auto:
                self.announce()
            self.feedback("Photo captured. Live preview is restarting.")

    def preview_resumed(self):
        if self.resuming and self.capturing:
            self.resuming = False
            message = self.detail.text()
            if message.startswith("Photo captured.") and not self.timer.isActive():
                message = (
                    "Turn to the next angle or build your avatar."
                    if len(self.views) >= 3
                    else "Turn slightly to one side for the next photo."
                )
            self.feedback(message)

    def announce(self):
        self.retries = 0
        self.rear_hint = None
        target = self.targets[len(self.views)]
        key = ANNOUNCEMENTS.get(target, target)
        self.voice.say(key, urgent=True)
        self.pose_started = monotonic()

    def scan_video(self, *, hair_only=False):
        self.archive = None
        if not self.demo:
            try:
                self.pose_camera = ScanCamera()
                if not hair_only:
                    self.archive = ScanArchive()
            except (RuntimeError, OSError, cv2.error) as exc:
                self.feedback(str(exc))
                return
        self.targets = HAIR_TARGETS if hair_only else TARGETS
        self.views.clear()
        self.last_image = None
        self.last_size = ""
        self.held = 0
        self.photo.setEnabled(False)
        self.scan.setEnabled(False)
        self.hair_scan.setEnabled(False)
        self.make.setEnabled(False)
        self.build_fit.setEnabled(False)
        self.started = monotonic()
        if not self.demo:
            self.announce()
        self.timer.start(250)
        self.sample()

    def sample(self):
        if not self.demo:
            self.guide_photo()
            return
        elapsed = monotonic() - self.started
        if elapsed >= 8 or len(self.views) >= 32:
            self.timer.stop()
            self.scan.setText("Rescan 8 s")
            self.scan.setEnabled(True)
            self.photo.setEnabled(len(self.views) < 32)
            self.feedback(
                "Ready to build. Extra side views improve coverage."
                if len(self.views) >= 3
                else "Too few clear frames. Add photos or rescan in even light."
            )
            return
        self.scan.setText(f"{8 - elapsed:.1f} s")
        guide = (
            "Look straight ahead with relaxed lips."
            if elapsed < 1.8
            else "Slowly turn about 30° to your left."
            if elapsed < 3.8
            else "Face forward, then turn to your right."
            if elapsed < 6.8
            else "Look back at the camera."
        )
        self.feedback(self.take() or guide)

    def guide_photo(self):
        cam = self.host.camera
        if (
            self.pending is not None
            or self.resuming
            or cam.frame is None
            or self.last_image is cam.frame
        ):
            return
        self.last_image = cam.frame
        target = self.targets[len(self.views)]
        self.scan.setText(f"{len(self.views) + 1} / {len(self.targets)}")
        if target in HAIR_TARGETS:
            self.guide_scalp(cam.frame, target)
            return
        try:
            preview = View.take(cam.frame, cam.prediction, chin_up=target == "chin_up")
        except ScanIssue as exc:
            self.held = 0
            key, text = exc.cue, str(exc)
            if cam.prediction is None and self.pose_camera is not None:
                # A clipped head can lose facial landmarks altogether. Use
                # the independent full-frame head detector for guidance only.
                try:
                    pose = self.pose_camera.estimate(cam.frame)
                except ValueError as issue:
                    key = str(issue)
                else:
                    if abs(pose.yaw) > 90:
                        key = "left" if pose.yaw > 0 else "right"
                text = CUES[key]
            self.voice.say(key)
            self.feedback(text)
            return
        previous = self.views[-1].yaw if self.views and isinstance(self.views[-1], View) else None
        key = face_cue(preview.yaw, target, previous, pitch=preview.pitch)
        if key == "hold" and self.pose_camera is not None:
            key = self.pose_camera.face_edge(preview) or "hold"
        if key == "hold":
            self.held += 1
        else:
            self.held = 0
            self.voice.say(key)
        if target == "chin_up":
            label = (
                f"Chin up · pitch {preview.pitch:.1f}° · target +{CHIN_PITCH}° ±{PITCH_TOLERANCE}°"
            )
        else:
            side = "left" if target > 0 else "right" if target < 0 else "front"
            label = f"Yaw {preview.yaw:+.1f}° · target {target:+d}° ±{TOLERANCE}° ({side})"
        self.feedback(f"{label}   ·   {CUES[key]}")
        if self.held >= 3:
            self.request_photo()

    def guide_scalp(self, image, kind):
        label = (
            f"Crown · pitch {CROWN_PITCH}° ±{PITCH_TOLERANCE}°"
            if kind == "top"
            else f"Back · yaw {BACK_YAW}° ±{BACK_TOLERANCE}°"
        )
        try:
            pose = self.pose_camera.estimate(image)
        except ValueError as exc:
            self.held = 0
            self.rear_hint = None
            key = str(exc)
            if kind == "rear" and key == "hold":
                # An uncertain angle is not a confirmed shooting position.
                self.feedback(f"{label}   ·   Checking head angle…")
                return
            self.feedback(f"{label}   ·   {CUES[key]}")
            self.voice.say(key)
            return
        key = pose.cue(kind)
        elapsed = monotonic() - self.pose_started
        # Each sample already passed visibility and pose checks. Translation
        # during a turn is fine. The actual still has its own sharpness check.
        self.held = self.held + 1 if key == "hold" else 0
        if kind == "rear":
            # A single noisy estimate must not send the wearer the other way.
            # Two agreeing previews can interrupt a stale turn instruction.
            if key != "hold" and key == self.rear_hint:
                last = self.voice.last
                interrupt = key != last and (
                    key in ("rear_left", "rear_right", "level")
                    or (key == "body_right" and last in ("rear", "body_left", "rear_left"))
                    or (key == "body_left" and last in ("body_right", "rear_right"))
                )
                self.voice.say(key, urgent=interrupt)
            self.rear_hint = key
        elif key != "hold":
            key = kind if elapsed < 3 else key
            self.voice.say(key)
        self.feedback(
            f"{label}   ·   {pose.yaw:.0f}° yaw   {pose.pitch:.0f}° pitch   ·   {CUES[key]}"
        )
        if self.held >= 3 and elapsed >= 2:
            self.request_photo()

    def complete_scan(self):
        return (
            self.targets == TARGETS
            and self.archive is not None
            and len(self.archive.shots) == len(self.views) == len(TARGETS)
        )

    def refine_profile(self, *, captured=False):
        if captured and not self.complete_scan():
            return
        dialog = FitDialog(self, self.profile, captured=captured)
        if not dialog.exec():
            return
        views = self.views.copy() if captured else None
        folder, template = dialog.folder, dialog.template
        if captured:
            self.end(keep_audio=True)
        else:
            avatar = replace(self.profile, age=self.host.age.value())

        def process(progress):
            hair = Avatar.load(template) if template else None
            if views is not None:
                return refine(build(views, progress), views, progress, template=hair)
            return from_scan(avatar, folder, progress, template=hair)

        self.start_job("Preparing photo comparison", process, "Refined")

    def make_avatar(self):
        update = self.targets == HAIR_TARGETS
        if (
            len(self.views) < (2 if update else 3)
            or self.timer.isActive()
            or self.pending is not None
        ):
            return
        views = self.views.copy()
        self.end(keep_audio=True)
        if update:
            from .groom import update_hair

            profile = self.profile
            self.start_job(
                "Fitting the crown and back",
                lambda progress: update_hair(profile, views),
                "Hair updated   ·   Save a new copy to keep it.",
            )
            return
        self.start_job(
            "Fitting your avatar",
            lambda progress: build(views, progress),
            "Avatar ready   ·   Save to keep a local copy.",
        )

    def start_job(self, message, task, success):
        self.setEnabled(False)
        self.detail.setText(message)
        self.success = success
        self.job = Job(task)
        self.job.progress.connect(self.detail.setText)
        self.job.finished.connect(self.complete)
        self.job.start()

    def complete(self):
        job, self.job = self.job, None
        self.setEnabled(True)
        if self.host.closing:
            self.host.on_finished()
            return
        if job.error is not None:
            self.describe()
            QMessageBox.warning(self, "Avatar", job.error)
            return
        if job.result is not None:
            self.profile = job.result
            self.host.load_age(self.profile.age)
            self.rest = job.rest
            self.show_controls(False)
            self.selection.blockSignals(True)
            self.choose(getattr(self.host, "initial_render", "splats"))
            self.host.initial_render = "splats"
            self.selection.blockSignals(False)
            self.activate()
            self.host.view.reset()
        if job.comparison is not None:
            self.success = f"Error  ·  {job.comparison.summary}  ·  Save a new copy."
            ReviewDialog(self, job.comparison).open()
        self.describe(self.success)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open avatar", str(ROOT), "Face Studio (*.npz)")
        if path:
            self.open_profile(path)

    def open_profile(self, path):
        self.start_job(
            "Opening avatar", lambda _: Avatar.portrait(path), f"Opened {Path(path).name}"
        )

    def destination(self, title, ext):
        path, _ = QFileDialog.getSaveFileName(
            self, title, str(ROOT / f"Avatar.{ext}"), f"{title} (*.{ext})"
        )
        if path:
            return Path(path if path.lower().endswith("." + ext) else path + "." + ext)

    def save_profile(self):
        path = self.destination("Save avatar", "npz")
        if path:
            avatar = replace(self.profile, age=self.host.age.value())
            self.start_job("Saving avatar", lambda _: avatar.save(path), f"Saved {path.name}")

    def export_profile(self):
        path = self.destination("Export GLB", "glb")
        if path:
            avatar = replace(self.profile, age=self.host.age.value())
            self.start_job(
                "Packing the rig and texture",
                lambda _: export(avatar, path),
                f"Exported {path.name}",
            )
