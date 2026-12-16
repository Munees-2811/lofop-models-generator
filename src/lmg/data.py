"""Data helpers with no Qt in them: safe to import in worker processes."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
        from lofop.data.hub import prepared_dataset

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
        self._added = False

    def __enter__(self) -> Forwarding:
        # A worker process already forwards this logger (lmg.workers.process):
        # a second handler would deliver every record twice.
        if not any(isinstance(h, LogForward) for h in self.logger.handlers):
            self.logger.addHandler(self.handler)
            self._added = True
        if self.logger.getEffectiveLevel() > logging.INFO:
            self.logger.setLevel(logging.INFO)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._added:
            self.logger.removeHandler(self.handler)
            self._added = False
        self.logger.setLevel(self._level)
