"""Helpers the workspaces share: data specs, checkpoint pickers, form widgets."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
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

from lmg.ui.components import button

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")


# -- data -----------------------------------------------------------------------------


def custom_spec(fmt: str, train: str, val: str = "", image_root: str = "",
                val_image_root: str = "") -> dict[str, Any]:
    """A LOFOP ``data:`` mapping for a local COCO, YOLO or VOC dataset."""
    spec: dict[str, Any] = {"format": fmt, "train_source": train}
    if val:
        spec["val_source"] = val
    if fmt == "coco":
        if image_root:
            spec["train_image_root"] = image_root
        if val and (val_image_root or image_root):
            spec["val_image_root"] = val_image_root or image_root
    return spec


def load_split(data: Any, split: str = "train"):
    """The ``lofop.data.Dataset`` of one split of a hub name or ``data:`` mapping."""
    from lofop.data import load_dataset

    if isinstance(data, str):
        from lofop.data import prepared_dataset

        prepared = prepared_dataset(data)
        if prepared is None:
            raise FileNotFoundError(f"{data} is not downloaded yet")
        data = prepared.data_spec()
    source = data.get(f"{split}_source") or data.get(split)
    if not source:
        raise KeyError(f"the dataset has no {split} split")
    root = data.get(f"{split}_image_root") or data.get("image_root")
    return load_dataset(data.get("format", "coco"), source,
                        **({"image_root": root} if root else {}))


def class_names(dataset) -> list[str]:
    """Category names in id order: the label order LOFOP trains with."""
    return [category.name for category in sorted(dataset.categories, key=lambda c: c.id)]


def dataset_images(dataset, limit: int) -> list[Path]:
    """Up to ``limit`` image paths of a dataset."""
    root = Path(dataset.image_root) if getattr(dataset, "image_root", None) else None
    paths = []
    for sample in dataset.samples[:limit]:
        path = Path(sample.image)
        paths.append(root / path if root is not None and not path.is_absolute() else path)
    return paths


class LogForward(logging.Handler):
    """Forward a logger's records to a ``progress(message)`` callback."""

    def __init__(self, progress: Callable[[str], None]) -> None:
        super().__init__(logging.INFO)
        self.progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):  # logging must never raise
            self.progress(record.getMessage())


class Forwarding:
    """``with Forwarding("lofop.data", progress):`` streams its log as progress."""

    def __init__(self, logger: str, progress: Callable[[str], None]) -> None:
        self.logger = logging.getLogger(logger)
        self.handler = LogForward(progress)
        self._level = self.logger.level

    def __enter__(self) -> Forwarding:
        self.logger.addHandler(self.handler)
        if self.logger.getEffectiveLevel() > logging.INFO:
            self.logger.setLevel(logging.INFO)
        return self

    def __exit__(self, *exc: object) -> None:
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self._level)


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
