"""Local GNM desktop viewer."""

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .capture import cameras
from .creator import Creator
from .dlss_assets import SIZE as DLSS_SIZE
from .metrics import FrameRate, FrameTiming
from .preview import CameraView
from .renderer import Viewport
from .talk import ConversationPanel
from .video import DLSS_MODES, VideoWorker
from .worker import Worker

STYLE = """
QWidget { background: #101216; color: #eef1f4; font: 10pt "Segoe UI"; }
QFrame#panel { background: #1b1f25; border: 1px solid #30373d; border-radius: 12px; }
QFrame#panel QLabel, QFrame#panel QCheckBox { background: transparent; }
QLabel#title { font: 700 17pt "Segoe UI"; }
QLabel#section { font: 600 12pt "Segoe UI"; }
QLabel#sub { color: #a4b0bd; font: 10pt "Segoe UI"; }
QLabel#status { color: #82ebca; font: 600 10pt "Segoe UI"; }
QLabel#stat { color: #cfdae0; font: 10pt "Consolas"; background: transparent; }
QLabel#chip { color: #86e6ce; font: 600 9pt "Segoe UI"; background: #1d3432; border-radius: 5px; padding: 5px 10px; }
QComboBox, QPushButton { background: #242a32; border: 1px solid #3b444e;
    padding: 7px 13px; border-radius: 7px; font: 600 10pt "Segoe UI"; }
QComboBox:hover, QPushButton:hover { background: #303640; }
QComboBox:disabled, QPushButton:disabled { color: #84909b; }
QComboBox QAbstractItemView { padding: 6px; selection-background-color: #305552; outline: 0; }
QPushButton#primary { background: #89efd3; color: #0b2824; border-color: #89efd3; }
QPushButton#primary:hover { background: #a9f9e2; }
QCheckBox { color: #d5dbe3; spacing: 7px; padding: 4px 1px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #67727d; border-radius: 4px; }
QCheckBox::indicator:checked { background: #86e6ce; border: 3px solid #365d57; width: 10px; height: 10px; }
QCheckBox::indicator:hover { border-color: #90f3dc; }
"""


def label(text, name="sub"):
    w = QLabel(text)
    w.setObjectName(name)
    return w


def check(text, checked, slot):
    w = QCheckBox(text)
    w.setChecked(checked)
    w.setCursor(Qt.PointingHandCursor)
    w.toggled.connect(slot)
    return w


def adjustment_row(grid, row, name, neutral, readout, low, high, reset, tip, slot):
    value = label(readout, "stat")
    slider = QSlider(Qt.Horizontal)
    slider.setRange(neutral - 100, neutral + 100)
    slider.setPageStep(10)
    slider.setValue(neutral)
    slider.setAccessibleName(name)
    slider.setToolTip(tip)
    slider.setStyleSheet("""
        QSlider::groove:horizontal {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0.494 #38434d,
                stop:0.498 #a4b0bd, stop:0.502 #a4b0bd, stop:0.506 #38434d);
            height: 4px; border-radius: 2px;
        }
        QSlider::handle:horizontal { background: #89efd3; width: 14px; margin: -5px 0; border-radius: 7px; }
        QSlider::handle:horizontal:disabled { background: #67727d; }
    """)
    slider.valueChanged.connect(slot)
    button = QPushButton(reset)
    button.setCursor(Qt.PointingHandCursor)
    button.setToolTip(f"Reset {name.lower()} to {neutral}%")
    button.setAccessibleName(button.toolTip())
    button.clicked.connect(lambda: slider.setValue(neutral))
    controls = (value, label(low), slider, label(high), button)
    for column, control in enumerate(controls):
        grid.addWidget(control, row, column)
    return slider, value, controls


def icon():
    image = QPixmap(64, 64)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#89efd3"), 3))
    a = [(32, 4), (7, 17), (12, 43), (32, 60), (52, 43), (57, 17), (32, 39)]
    for i, (x, y) in enumerate(a[:6]):
        p.drawLine(x, y, *a[(i + 1) % 6])
        p.drawLine(x, y, *a[6])
    p.end()
    return image


def panel(name, tag, widget, controls):
    box = QFrame()
    box.setObjectName("panel")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(1, 0, 1, 0)
    layout.setSpacing(0)
    top = QHBoxLayout()
    top.setContentsMargins(17, 14, 17, 14)
    top.addWidget(label(name, "section"))
    top.addStretch()
    top.addWidget(label(tag) if isinstance(tag, str) else tag)
    layout.addLayout(top)
    layout.addWidget(widget, 1)
    footer = QHBoxLayout()
    footer.setContentsMargins(17, 10, 17, 10)
    footer.setSpacing(16)
    for control in controls:
        if control is None:
            footer.addStretch()
        else:
            footer.addWidget(control)
    layout.addLayout(footer)
    return box


class Window(QMainWindow):
    presented = Signal(object, float)

    def __init__(self, args):
        super().__init__()
        self.setWindowTitle("Face Studio  ·  GNM v4")
        mark = icon()
        self.setWindowIcon(QIcon(mark))
        self.setStyleSheet(STYLE)
        self.setMinimumSize(1000, 580)
        self.resize(1260, 852)
        self.worker = Worker(args.device)
        self.conversing = False
        self.device_label = "Local processing"
        self.tracker_ready = False
        self.initial_render = getattr(args, "render", "splats")
        self.initial_age = getattr(args, "age", None)
        self.video = VideoWorker()
        self.video.status.connect(self.video_status)
        self.video.failed.connect(self.video_failure)
        self.video.finished.connect(self.on_finished)
        self.video_rate = FrameRate(40)
        self.strengths = dict.fromkeys(DLSS_MODES, 100)
        self.enhanced_frames = 0
        self.detail_scan = getattr(args, "detail", False)
        self.worker.status.connect(self.message)
        self.worker.ready.connect(self.loaded)
        self.worker.failed.connect(self.error)
        self.active = False
        self.closing = False
        self.last_stats = 0.0
        self.frames_shown = 0
        self.painted = FrameRate()
        self.received = FrameRate()
        self.view_fps = 0.0
        self.was_tracking = None
        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(17)
        top = QHBoxLayout()
        top.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(mark.scaled(36, 36, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        top.addWidget(logo)
        top.addWidget(label("Face Studio", "title"))
        top.addWidget(label("GNM v4", "chip"))
        top.addStretch()
        self.input = QComboBox()
        self.input.setMinimumWidth(220)
        self.input.setAccessibleName("Input mode")
        for name, index in cameras():
            self.input.addItem(name, index)
            if args.camera == index:
                self.input.setCurrentIndex(self.input.count() - 1)
        self.input.addItem("Sample video", -1)
        if args.demo:
            self.input.setCurrentIndex(self.input.count() - 1)
        self.input.addItem("Conversation", -2)
        if getattr(args, "conversation", False):
            self.input.setCurrentIndex(self.input.count() - 1)
        self.input.currentIndexChanged.connect(self.switch)
        self.button = QPushButton("Start")
        self.button.setObjectName("primary")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setEnabled(False)
        self.button.setMinimumWidth(108)
        self.button.clicked.connect(self.toggle)
        top.addWidget(self.input)
        top.addWidget(self.button)
        layout.addLayout(top)
        self.camera, self.view = CameraView(), Viewport()
        self.video.changed.connect(self.view.update, Qt.QueuedConnection)
        self.view.enhanced.connect(self.on_enhanced)
        self.view.frameSwapped.connect(self.on_swap)
        self.last_swap = None
        self.hint = QLabel("Keep your face visible anywhere in the frame", self.view)
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #d2e2e9; background: transparent;")
        self.hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hint.hide()
        self.landmark_toggle = check("Landmarks", True, self.overlay)
        self.mirror_toggle = check("Mirror", True, self.mirror)
        self.wire_toggle = check("Wireframe", False, self.wire)
        self.smoothing = check("Smooth", True, lambda x: setattr(self.worker, "smooth", x))
        self.lock = check("Lock shape", False, lambda x: setattr(self.worker, "lock", x))
        self.lock.setToolTip("Keep the current identity coefficients until tracking resets")
        self.creator = Creator(self)
        self.render_tag = label("GMR ViT-L  ·  17,821 vertices")
        self.mix = QSlider(Qt.Horizontal)
        self.mix.setAccessibleName("Post-processing strength")
        self.mix.setToolTip("Blend the processed portrait with the original Gaussian splats.")
        self.mix.setRange(0, 100)
        self.mix.setFixedWidth(112)
        self.mix.setValue(100)
        self.mix_value = label("Strength 100%")
        self.mix.valueChanged.connect(self.mix_changed)
        self.mix.hide()
        self.mix_value.hide()
        self.guides = QComboBox()
        self.guides.addItems(["Output", "Velocity", "Depth"])
        self.guides.setAccessibleName("Native motion buffer")
        self.guides.setToolTip(
            "Velocity hue shows direction toward the previous frame. Brighter means faster. "
            "In Depth, nearby surfaces are lighter."
        )
        self.guides.currentIndexChanged.connect(self.inspect_buffer)
        self.guides.hide()
        layout.addWidget(self.creator)
        self.resolution = label("—", "stat")
        reset = QPushButton("Reset view")
        reset.clicked.connect(self.view.reset)
        reset.setCursor(Qt.PointingHandCursor)
        panes = QHBoxLayout()
        panes.setSpacing(16)
        self.left = QStackedWidget()
        self.left.addWidget(
            panel(
                "Landmarks",
                "GLR Edge XXS  ·  729 points",
                self.camera,
                [self.landmark_toggle, self.mirror_toggle, None, self.resolution],
            )
        )
        self.talk = ConversationPanel(self)
        self.left.addWidget(self.talk)
        panes.addWidget(self.left, 1)
        head_panel = panel(
            "3D head",
            self.render_tag,
            self.view,
            [
                self.wire_toggle,
                self.smoothing,
                self.lock,
                self.guides,
                self.mix_value,
                self.mix,
                None,
                reset,
            ],
        )
        adjustments = QGridLayout()
        adjustments.setContentsMargins(17, 0, 17, 10)
        adjustments.setHorizontalSpacing(9)
        adjustments.setVerticalSpacing(5)
        adjustments.setColumnStretch(2, 1)
        self.age, self.age_value, self.age_controls = adjustment_row(
            adjustments,
            0,
            "Relative avatar age",
            0,
            "As scanned",
            "Younger",
            "Older",
            "Reset age",
            "Change facial shape, skin and hair. The middle restores the scanned appearance.",
            self.age_changed,
        )
        self.expression, self.expression_value, self.expression_controls = adjustment_row(
            adjustments,
            1,
            "Expression strength",
            100,
            "Expression 100%",
            "Subtle",
            "Exaggerated",
            "Natural",
            "0% relaxes the face. 100% follows the input. 200% exaggerates expressions. "
            "Head motion and gaze stay live.",
            self.expression_changed,
        )
        self.expression_value.setMinimumWidth(self.expression_value.sizeHint().width())
        head_panel.layout().addLayout(adjustments)
        for control in self.age_controls:
            control.hide()
        panes.addWidget(head_panel, 1)
        layout.addLayout(panes, 1)
        bottom = QHBoxLayout()
        self.state = label("Starting up", "status")
        self.metrics = label("", "stat")
        self.backend = label("Local processing")
        bottom.addWidget(self.state)
        bottom.addStretch()
        bottom.addWidget(self.metrics)
        bottom.addSpacing(18)
        bottom.addWidget(self.backend)
        layout.addLayout(bottom)
        self.worker.frame_ready.connect(self.refresh, Qt.QueuedConnection)
        self.worker.finished.connect(self.on_finished)
        if self.input.currentData() == -2:
            self.switch()
        else:
            self.worker.start()

    def load_age(self, saved):
        value = saved if self.initial_age is None else self.initial_age
        self.initial_age = None
        self.age.blockSignals(True)
        self.age.setValue(value)
        self.age.blockSignals(False)

    def age_changed(self, value):
        self.age_value.setText(f"Age {value:+d}%" if value else "As scanned")
        self.view.set_age(value)

    def expression_changed(self, value):
        self.expression_value.setText(f"Expression {value}%")
        self.worker.expression_gain = value / 100.0

    def mix_changed(self, value):
        if self.creator.postprocess:
            self.strengths[self.creator.postprocess] = value
        self.mix_value.setText(f"Strength {value}%")
        self.view.strength = value / 100.0
        self.view.update()

    def inspect_buffer(self, index):
        self.view.inspection = index
        self.mix.setEnabled(index == 0)
        self.mix_value.setEnabled(index == 0)
        self.view.update()

    def configure_video(self):
        if self.conversing:
            self.talk.bind(self.creator.profile)
        for control in self.age_controls:
            control.setVisible(self.creator.selected)
        for control in self.expression_controls:
            control.setEnabled(not self.creator.static)
        if self.creator.selected:
            self.age_changed(self.age.value())
        mode = self.creator.postprocess
        enabled = mode is not None
        if enabled:
            self.wire_toggle.setChecked(False)
            self.mix.setValue(self.strengths[mode])
        self.wire_toggle.setVisible(not enabled)
        self.lock.setVisible(not enabled and not self.conversing)
        self.guides.setVisible(mode == "dlss5-native")
        if mode != "dlss5-native":
            self.guides.setCurrentIndex(0)
        self.mix_value.setVisible(enabled)
        self.mix.setVisible(enabled)
        self.video_label = DLSS_MODES.get(mode, "")
        self.render_tag.setText(
            f"Preparing {self.video_label}…"
            if enabled
            else "Audio animation  ·  17,821 vertices"
            if self.conversing
            else "GMR ViT-L  ·  17,821 vertices"
        )
        self.video_rate = FrameRate(40)
        if (self.tracker_ready or self.conversing) and enabled:
            self.view.set_video(self.video)
            self.video.select(True, mode)
        else:
            self.view.set_video(None)
            self.video.select(False)

    def video_status(self, epoch, message):
        if epoch == self.video.epoch and self.creator.postprocess:
            self.render_tag.setText(message + "…")

    def video_failure(self, epoch, message):
        if self.closing or epoch != self.video.epoch:
            return
        label = self.video_label
        self.creator.choose("splats")
        self.creator.detail.setText(f"{label} unavailable. " + message[:105])
        self.creator.detail.setToolTip(message)

    def on_enhanced(self, elapsed):
        self.enhanced_frames += 1
        fps = self.video_rate.observe(time.perf_counter())
        desc = f"{self.video_label} {DLSS_SIZE}²"
        if self.conversing or (self.active and self.camera.prediction is not None):
            desc += f"  ·  {fps:.1f} updates/s  ·  {elapsed:.0f} ms"
        else:
            desc += "  ·  Rest pose"
        self.render_tag.setText(desc)

    def overlay(self, value):
        self.camera.overlay = value
        self.camera.update()

    def mirror(self, value):
        self.camera.mirror = self.view.mirror = value
        self.camera.update()
        self.view.update()

    def wire(self, value):
        self.view.wire = value
        self.view.update()

    def message(self, text):
        if self.conversing:
            return
        self.state.setText(text if len(text) < 65 else "Input unavailable")
        self.camera.message = text
        self.camera.update()

    def loaded(self, device):
        self.tracker_ready = True
        self.device_label = device + "  ·  Local"
        self.button.setEnabled(True)
        self.creator.create.setEnabled(True)
        if self.conversing:
            return
        self.backend.setText(self.device_label)
        if not self.closing:
            self.toggle()

    def clear(self, *, changing_mode=False):
        if self.creator.capturing:
            self.creator.end()
        self.painted = FrameRate()
        self.received = FrameRate()
        self.view_fps = 0.0
        self.hint.hide()
        self.camera.submit(None, None)
        self.view.submit(self.creator.rest if self.creator.selected else None)
        self.metrics.clear()
        self.resolution.setText("—")
        self.was_tracking = None
        if self.creator.postprocess or changing_mode:
            self.configure_video()

    def switch(self):
        conversation = self.input.currentData() == -2
        if conversation != self.conversing:
            self.active = False
            self.worker.select(None, False)
            if self.creator.capturing:
                self.creator.end()
            self.conversing = conversation
            self.left.setCurrentIndex(int(conversation))
            self.button.setVisible(not conversation)
            self.smoothing.setVisible(not conversation)
            self.creator.show_controls(False)
            for key in ("live", "rest"):
                combo = self.creator.selection
                combo.model().item(combo.findData(key)).setEnabled(not conversation)
            if conversation:
                self.backend.setText("Local voice  ·  Camera off")
                if self.creator.profile and (self.creator.static or not self.creator.selected):
                    self.creator.choose("splats")
                self.state.setText(
                    "Open a saved avatar" if not self.creator.selected else "Preparing conversation"
                )
                if not self.creator.profile:
                    self.creator.detail.setText(
                        "Open a saved Face Studio avatar to start a conversation."
                    )
                self.clear(changing_mode=True)
                return
            self.talk.bind(None)
            self.creator.describe()
            self.backend.setText(self.device_label)
            self.button.setText("Start")
            self.clear(changing_mode=True)
            if not self.tracker_ready:
                self.message("Loading tracker")
                if not self.worker.isRunning():
                    self.worker.start()
                return
            self.toggle()
            return
        if self.active:
            self.clear()
            source = self.input.currentData()
            self.message("Opening sample" if source == -1 else "Opening camera")
            self.worker.select(None if source == -1 else source, True)

    def toggle(self):
        self.active = not self.active
        self.button.setText("Stop" if self.active else "Start")
        if self.active:
            self.switch()
        else:
            self.worker.select(None, False)
            self.clear()
            self.message("Stopped")

    def error(self, msg):
        if self.conversing:
            return
        self.active = False
        self.button.setText("Start")
        self.clear()
        self.message(msg)

    def on_swap(self):
        # Count new tracked meshes only, never redraws from orbit/zoom.
        timing = self.view.drawn_timing
        if timing is not None and timing is not self.last_swap:
            self.last_swap = timing
            now = time.perf_counter()
            self.view_fps = self.painted.observe(now, timing.stages_ms is not None)
            self.presented.emit(timing, now)

    def refresh(self):
        output = self.worker.take()
        if output is None or not self.active:
            return
        frame, p, fps = output
        if (
            p is not None
            and self.creator.selected
            and p.pose.identity is not self.creator.profile.identity
        ):
            # An estimate from the old profile may still be in flight when switching.
            return
        rate = self.received.observe(frame.timestamp, number=frame.number)
        self.camera.submit(frame.image, p)
        if self.creator.resuming:
            self.creator.preview_resumed()
        if not self.creator.static:
            mesh = self.creator.rest if self.creator.selected and p is None else p
            self.view.submit(mesh, FrameTiming(frame.number, frame.timestamp, p.ms if p else None))
        self.frames_shown += 1
        now = time.perf_counter()
        if now - self.last_stats >= 0.25 or (p is not None) != self.was_tracking:
            self.hint.setGeometry(self.view.rect())
            scalp = self.creator.scanning_hair
            self.hint.setText(
                self.creator.detail.text()
                if self.creator.capturing and self.creator.timer.isActive()
                else "Keep your face visible anywhere in the frame"
            )
            self.hint.setVisible(p is None and not self.creator.selected)
            self.was_tracking = p is not None
            self.last_stats = now
            h, w = frame.image.shape[:2]
            self.resolution.setText(f"{w} × {h}   {rate:.1f} FPS")
            prefix = "Sample" if self.input.currentData() == -1 else "Live"
            self.state.setText(
                f"●  {prefix}   /   "
                + ("Hair scan" if scalp else "Tracking" if p else "Waiting for a face")
            )
            stats = ""
            if p:
                stats = (
                    f"Track {fps:.1f} FPS   Rest pose"
                    if self.creator.static
                    else f"Track {fps:.1f}   View {self.view_fps:.1f} FPS"
                )
                stats += f"   GLR {p.ms[0]:.1f} ms   GMR {p.ms[1]:.1f} ms   Head {p.ms[2]:.1f} ms"
            self.metrics.setText(stats)

    def closeEvent(self, event):
        self.talk.bind(None)
        if (
            self.worker.isRunning()
            or self.video.isRunning()
            or self.creator.job is not None
            or self.talk.retiring
        ):
            event.ignore()
            self.closing = True
            self.hide()
            if self.creator.job is not None:
                self.creator.job.requestInterruption()
            self.creator.timer.stop()
            self.creator.voice.stop()
            self.video.close()
            self.worker.close()
        else:
            event.accept()

    def on_finished(self):
        if (
            self.closing
            and not self.worker.isRunning()
            and not self.video.isRunning()
            and self.creator.job is None
            and self.talk.retiring is None
        ):
            self.close()
            from PySide6.QtWidgets import QApplication

            QApplication.quit()
