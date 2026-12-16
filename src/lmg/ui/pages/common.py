"""Helpers the workspaces share: data specs, checkpoint pickers, form widgets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QWidget,
)

from lmg.data import (  # noqa: F401 - re-exported for the pages
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    Forwarding,
    LogForward,
    class_names,
    custom_spec,
    dataset_images,
    load_split,
)
from lmg.ui.components import button

# -- widgets --------------------------------------------------------------------------


class PathField(QWidget):
    """A line edit with a Browse button (file, folder or save target)."""

    def __init__(self, placeholder: str = "", *, mode: str = "file",
                 filters: str = "All files (*)") -> None:
        super().__init__()
        self.mode, self.filters = mode, filters
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        row.addWidget(self.edit, 1)
        row.addWidget(button("Browse…", "", self.browse))

    def browse(self) -> None:
        start = self.text() or str(Path.home())
        if self.mode == "dir":
            chosen = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        elif self.mode == "save":
            chosen, _ = QFileDialog.getSaveFileName(self, "Save as", start, self.filters)
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, "Choose a file", start, self.filters)
        if chosen:
            self.edit.setText(chosen)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt naming
        self.edit.setText(text)


class CheckpointPicker(QWidget):
    """A combo of the studio's ``best.pt``/``last.pt`` files, plus Browse."""

    def __init__(self, state: Any) -> None:
        super().__init__()
        self.state = state
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setMinimumWidth(320)
        self.combo.lineEdit().setPlaceholderText("best.pt / last.pt of a run")
        row.addWidget(self.combo, 1)
        row.addWidget(button("Browse…", "", self.browse))

    def refresh(self) -> None:
        current = self.path()
        self.combo.blockSignals(True)
        self.combo.clear()
        for path in self.state.checkpoints():
            self.combo.addItem(f"{path.parent.name} / {path.name}", str(path))
        if current:
            self.set_path(current)
        self.combo.blockSignals(False)

    def browse(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Choose a checkpoint",
                                                str(self.state.runs_root), "PyTorch (*.pt)")
        if chosen:
            self.set_path(chosen)

    def set_path(self, path: str) -> None:
        index = self.combo.findData(path)
        if index < 0:
            self.combo.addItem(path, path)
            index = self.combo.count() - 1
        self.combo.setCurrentIndex(index)

    def path(self) -> str:
        data = self.combo.currentData()
        if data and self.combo.currentText() == self.combo.itemText(self.combo.currentIndex()):
            return str(data)
        return self.combo.currentText().strip()


class LogView(QPlainTextEdit):
    """A read-only monospace log that keeps the last lines."""

    def __init__(self, height: int = 140, max_lines: int = 2000) -> None:
        super().__init__()
        self.setObjectName("Doctor")
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_lines)
        self.setMinimumHeight(height)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

    def add(self, message: str) -> None:
        self.appendPlainText(message)


def display_line_width(image_size: tuple[int, int], view_size: tuple[int, int],
                       pixels: float = 3.0) -> int:
    """Box outline width, in image pixels, that shows ``pixels`` wide on screen.

    The playground draws on the full-resolution frame and then shrinks it to
    fit its view, so a width chosen for the image alone thins to a hairline
    once a large photo is scaled down. ``image_size`` and ``view_size`` are
    ``(width, height)``; the result is never below 2.
    """
    import math

    iw, ih = image_size
    vw, vh = max(1, view_size[0]), max(1, view_size[1])
    scale = max(iw / vw, ih / vh, 1.0)  # image pixels per screen pixel
    return max(2, math.ceil(pixels * scale))


class ImageView(QLabel):
    """Shows a pixmap scaled to fit, keeping its aspect ratio."""

    def __init__(self, placeholder: str = "", min_height: int = 260) -> None:
        super().__init__(placeholder)
        self.setObjectName("Preview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(min_height)
        self.setMinimumWidth(200)
        self._pixmap = None

    def show_pixmap(self, pixmap) -> None:
        self._pixmap = pixmap
        self._fit()

    def show_array(self, array) -> None:
        from lmg.ui.components import pixmap_from_array

        self.show_pixmap(pixmap_from_array(array))

    def clear_image(self, text: str = "") -> None:
        self._pixmap = None
        self.clear()
        self.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: D401 - Qt override
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        self.setPixmap(self._pixmap.scaled(
            self.width() - 4, self.height() - 4, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
