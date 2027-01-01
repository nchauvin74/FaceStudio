"""Conversation controls and the display clock. No camera frames enter this panel."""

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from .conversation import Session
from .metrics import FrameTiming
from .voice_match import LANGUAGES


class ConversationPanel(QFrame):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setObjectName("panel")
        self.session = self.avatar = self.animator = None
        self.retiring = None
        self.ready = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.setInterval(24)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        title = QLabel("Conversation")
        title.setObjectName("section")
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch()
        top.addWidget(QLabel("Language"))
        self.language = QComboBox()
        self.language.setAccessibleName("Spoken language")
        for key, (name, _) in LANGUAGES.items():
            self.language.addItem(name, key)
        self.language.setToolTip(
            "English is public. Other languages require access to Gradium Phonon 40M."
        )
        self.language.currentIndexChanged.connect(self.restart)
        top.addWidget(self.language)
        layout.addLayout(top)
        self.voice = QLabel()
        self.voice.setObjectName("sub")
        self.voice.setWordWrap(True)
        layout.addWidget(self.voice)
        self.chat = QPlainTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setMaximumBlockCount(120)
        self.chat.setPlaceholderText(
            "Speak after you see Listening, then pause for a reply.\nYou can also type below."
        )
        self.chat.setStyleSheet(
            "background: #13171d; border: 1px solid #30373d; border-radius: 8px; padding: 10px; font: 11pt 'Segoe UI';"
        )
        layout.addWidget(self.chat, 1)
        self.partial = QLabel()
        self.partial.setTextFormat(Qt.PlainText)
        self.partial.setWordWrap(True)
        self.partial.setObjectName("status")
        self.partial.setAccessibleName("TinyASR live transcript")
        layout.addWidget(self.partial)
        self.text = QLineEdit()
        self.text.setPlaceholderText("Type a message")
        self.text.setMaxLength(1600)
        self.text.setStyleSheet(
            "background: #13171d; padding: 8px; border: 1px solid #3b444e; border-radius: 7px;"
        )
        self.text.returnPressed.connect(self.send)
        self.submit = QPushButton("Send")
        self.submit.clicked.connect(self.send)
        entry = QHBoxLayout()
        entry.addWidget(self.text, 1)
        entry.addWidget(self.submit)
        layout.addLayout(entry)
        self.mic = QPushButton("Start listening")
        self.mic.setObjectName("primary")
        self.mic.setCheckable(True)
        self.mic.toggled.connect(self.listen)
        self.interrupt = QPushButton("Interrupt")
        self.interrupt.clicked.connect(self.cancel)
        self.interrupt.setShortcut("Esc")
        self.clear = QPushButton("New chat")
        self.clear.clicked.connect(self.restart)
        controls = QHBoxLayout()
        controls.addWidget(self.mic)
        controls.addWidget(self.interrupt)
        controls.addStretch()
        controls.addWidget(self.clear)
        layout.addLayout(controls)
        self.reset()

    def reset(self):
        self.partial.clear()
        self.partial.hide()
        self.mic.setChecked(False)
        self.chat.clear()
        self.text.clear()
        self.voice.setText("Open a saved avatar to begin.")
        self.voice.setToolTip("")
        self.animator = None
        self.ready = False
        self.clear.setText("New chat")
        self.clear.setEnabled(False)
        self.controls("")

    def controls(self, state):
        busy = state in ("Transcribing", "Thinking", "Speaking")
        self.interrupt.setEnabled(busy or state == "Hearing you")
        self.mic.setEnabled(self.ready)
        self.text.setEnabled(self.ready)
        self.submit.setEnabled(self.ready and not busy)

    def restart(self):
        self.bind(self.avatar, force=True)

    def bind(self, avatar, force=False):
        if self.avatar is avatar and not force:
            return
        if self.session:
            self.session.stop()
            self.retiring, self.session = self.session, None
        self.avatar = avatar
        self.reset()
        self.host.metrics.clear()
        self.host.state.setText("Preparing conversation" if avatar else "Open a saved avatar")
        if avatar:
            self.voice.setText("Choosing a Gradium Phonon voice…")
            self.host.view.submit(self.host.creator.rest)
        self.timer.start()

    def listen(self, enabled):
        self.mic.setText("Mute mic" if enabled else "Start listening")
        if self.session:
            if enabled:
                self.session.mic.set()
            else:
                self.session.mic.clear()
                if self.session.state in ("Hearing you", "Listening", "Transcribing"):
                    self.session.interrupt()

    def cancel(self):
        if self.session:
            self.session.interrupt()
            self.interrupt.setEnabled(False)

    def send(self):
        text = self.text.text().strip()
        if text and self.session and self.submit.isEnabled():
            self.session.send(text)
            self.text.clear()
            self.submit.setEnabled(False)

    def update_event(self, key, value):
        if key == "animator":
            import torch

            torch.set_num_threads(4)
            self.animator = value
            self.start = time.perf_counter()
            self.count = 0
        elif key == "voice":
            match, size = value
            count = (
                str(match.tested)
                if match.tested == match.total
                else f"{match.tested} of {match.total}"
            )
            if match.name:
                age = "Middle-aged" if match.age_group == "Middle-age" else match.age_group
                label = f"{match.name}   ·   {age} {match.gender} voice   ·   {count} tested"
                reference = f"{match.photos} reference photos" if match.photos else "saved mesh"
                self.voice.setToolTip(
                    f"{match.source} · {reference}. Age and gender labels describe the selected catalog voice."
                )
            else:
                label = "Default voice   ·   Catalog unavailable"
            self.voice.setText(f"Phonon {size}   ·   " + label)
            self.ready = True
            self.clear.setEnabled(True)
            self.controls("")
        elif key == "partial":
            self.partial.setText(value if len(value) <= 96 else "…" + value[-95:])
            self.partial.setVisible(bool(value))
        elif key == "status":
            self.host.state.setText("●  " + value)
            self.controls(value)
        elif key in ("error", "failed"):
            self.mic.setChecked(False)
            self.chat.appendPlainText(value)
            if key == "failed":
                self.voice.setText("Voice unavailable")
                self.host.state.setText("Setup paused")
                self.clear.setText("Retry")
                self.clear.setEnabled(True)
        elif key == "more":
            self.chat.moveCursor(self.chat.textCursor().MoveOperation.End)
            self.chat.insertPlainText(" " + value)
        else:
            self.chat.appendPlainText(("\nYou    " if key == "user" else "Avatar    ") + value)
        self.chat.ensureCursorVisible()

    def tick(self):
        if self.retiring:
            if self.retiring.is_alive():
                return
            self.retiring = None
        if self.avatar is None:
            self.timer.stop()
            if self.host.closing:
                self.host.on_finished()
            return
        if self.session is None:
            self.session = Session(self.avatar, self.language.currentData())
            self.session.start()
        session = self.session
        while not session.events.empty():
            self.update_event(*session.events.get())
        if self.animator is None:
            return
        now = time.perf_counter()
        player = session.player
        playback = player.pose(now) if player else None
        mesh = self.animator.frame(
            now - self.start, session.state, playback, self.host.expression.value() / 100
        )
        self.count += 1
        self.host.view.submit(
            mesh, FrameTiming(self.count, now, (0.0, 0.0, (time.perf_counter() - now) * 1000))
        )
        if self.count % 10 == 0:
            self.host.metrics.setText(f"View {self.host.view_fps:.1f} FPS")
