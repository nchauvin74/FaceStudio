"""Choose local references and review the eight matched views in Face Studio."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .assets import ROOT
from .scan_archive import matching_scan


class FitDialog(QDialog):
    def __init__(self, parent, profile, *, captured=False):
        super().__init__(parent)
        self.setWindowTitle("Refine from scan photos")
        self.folder = None if captured else matching_scan(profile)
        self.template = None
        layout = QGridLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        message = QLabel(
            "Clean projected lashes from the eyelids, then compare the mesh and Gaussian splats "
            "with all eight photos. Keep further changes that improve both renders. "
            "This runs locally and can take a few minutes."
        )
        message.setWordWrap(True)
        message.setMinimumWidth(440)
        layout.addWidget(message, 0, 0, 1, 3)
        layout.addWidget(QLabel("Scan"), 1, 0)
        self.scan_name = QLabel("Current eight photos" if captured else "Choose the original scan")
        layout.addWidget(self.scan_name, 1, 1)
        if not captured:
            browse = QPushButton("Browse…")
            browse.clicked.connect(self.choose_scan)
            layout.addWidget(browse, 1, 2)
        layout.addWidget(QLabel("Hair"), 2, 0)
        self.hair_name = QLabel("Keep this hairstyle")
        self.hair_name.setToolTip(
            "Optionally test hair from an earlier avatar against the new photos."
        )
        layout.addWidget(self.hair_name, 2, 1)
        self.hair_button = QPushButton("Try another…")
        self.hair_button.clicked.connect(self.choose_hair)
        layout.addWidget(self.hair_button, 2, 2)
        layout.setColumnStretch(1, 1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.start = QPushButton("Start refinement")
        self.start.setObjectName("primary")
        self.start.setDefault(True)
        self.start.clicked.connect(self.accept)
        self.start.setEnabled(captured)
        if self.folder:
            self.display_scan()
        layout.addWidget(cancel, 3, 0)
        layout.addWidget(self.start, 3, 1, 1, 2, Qt.AlignRight)

    def display_scan(self):
        self.scan_name.setText(self.folder.name)
        self.scan_name.setToolTip(str(self.folder))
        self.start.setEnabled(True)

    def choose_scan(self):
        path = QFileDialog.getExistingDirectory(
            self, "Folder containing scan.json", str(ROOT / "Scans")
        )
        if path:
            self.folder = Path(path)
            self.display_scan()

    def choose_hair(self):
        if self.template:
            self.template = None
            self.hair_name.setText("Keep this hairstyle")
            self.hair_button.setText("Try another…")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Hairstyle from an earlier profile", str(ROOT), "Face Studio (*.npz)"
        )
        if path:
            self.template = Path(path)
            self.hair_name.setText(self.template.name)
            self.hair_button.setText("Clear")


class ReviewDialog(QDialog):
    def __init__(self, parent, result):
        super().__init__(parent)
        self.setWindowTitle("Photo comparison")
        self.setAttribute(Qt.WA_DeleteOnClose)
        rgb = result.sheet
        self.sheet = QImage(
            rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888
        ).copy()
        self.size_px = self.sheet.width() // 5
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Mesh", "3DGS"])
        self.mode.setCurrentIndex(1)
        self.pose = QComboBox()
        self.pose.addItems(
            ["Front", "Left", "Left profile", "Right", "Right profile", "Crown", "Chin up", "Back"]
        )
        controls.addWidget(self.mode)
        controls.addWidget(self.pose)
        controls.addStretch()
        controls.addWidget(QLabel("Error  ·  " + result.summary + "  ·  Lower is better"))
        layout.addLayout(controls)
        if any(step["stage"] == "Eyelid cleanup" for step in result.history) and any(
            value > result.before[mode] for mode, value in result.after.items()
        ):
            note = QLabel(
                "Removing lash shadows from the eyelid texture can increase the error "
                "against open-eye photos. Check the eyelids during a blink before saving."
            )
            note.setWordWrap(True)
            layout.addWidget(note)
        self.preview = QLabel()
        layout.addWidget(self.preview)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.pose.currentIndexChanged.connect(self.refresh)
        self.refresh()
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("Use Save… in Face Studio to keep the result as a new avatar."))
        bottom.addStretch()
        save = QPushButton("Save comparison…")
        save.clicked.connect(self.save)
        bottom.addWidget(save)
        close = QPushButton("Done")
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        bottom.addWidget(close)
        layout.addLayout(bottom)

    def refresh(self):
        from PySide6.QtGui import QPainter

        size = self.size_px
        header = self.sheet.height() - 8 * size
        frame = QPixmap(3 * size, header + size)
        painter = QPainter(frame)
        for dst, src in enumerate(
            (0, 1 + 2 * self.mode.currentIndex(), 2 + 2 * self.mode.currentIndex())
        ):
            painter.drawImage(dst * size, 0, self.sheet, src * size, 0, size, header)
            painter.drawImage(
                dst * size,
                header,
                self.sheet,
                src * size,
                header + size * self.pose.currentIndex(),
                size,
                size,
            )
        painter.end()
        width = min(frame.width(), self.screen().availableGeometry().width() - 80)
        self.preview.setPixmap(frame.scaledToWidth(width, Qt.SmoothTransformation))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save comparison", str(ROOT / "Avatar comparison.png"), "PNG (*.png)"
        )
        if path and not self.sheet.save(path, "PNG"):
            QMessageBox.warning(self, "Comparison", "Could not write the image.")
