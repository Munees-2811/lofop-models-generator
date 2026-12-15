"""Application-wide state shared by the workspaces."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from lmg import gpu
from lmg.telemetry import Telemetry
from lmg.workers.training import TrainingSession


def studio_home() -> Path:
    """Where runs, previews and exports go: ``$LMG_HOME`` or ``~/LOFOP-Studio``."""
    configured = os.environ.get("LMG_HOME")
    return Path(configured).expanduser() if configured else Path.home() / "LOFOP-Studio"


@dataclass
class DatasetChoice:
    """The dataset selected for training and validation.

    ``data`` is what LOFOP's ``train(data=...)`` / ``evaluate(...)`` take: a
    hub name or a ``{"format", "train_source", "val_source", "image_root"}``
    mapping.
    """

    label: str
    data: Any
    class_names: list[str] = field(default_factory=list)
    num_images: int = 0
    has_val: bool = True


class AppState(QObject):
    """GPU status, the chosen dataset, the training session and its telemetry."""

    gpu_changed = Signal(object)
    dataset_changed = Signal(object)
    run_changed = Signal(str)
    run_started = Signal()
    theme_changed = Signal(str)
    #: A page asks the checkpoint pickers to select this file (e.g. "Validate").
    checkpoint_focused = Signal(str)
    #: A page asks Train & Distill to fine-tune this checkpoint (e.g. on hard examples).
    fine_tune_requested = Signal(str)

    def __init__(self, *, poll_ms: int = 2000, probe: Any = None) -> None:
        super().__init__()
        self._probe = probe or gpu.probe
        self.gpu = self._probe()
        self.dataset: DatasetChoice | None = None
        self.session = TrainingSession(self)
        self.telemetry = Telemetry()
        self.run_dir: Path | None = None
        self.theme = "light"
        self.home = studio_home()
        self.session.batch.connect(lambda payload: self.telemetry.on_batch(payload))
        self.session.epoch.connect(self._on_epoch)
        self.session.evaluated.connect(lambda payload: self.telemetry.on_eval(payload))
        for signal in (self.session.stopped, self.session.finished, self.session.failed):
            signal.connect(lambda *_: self.save_telemetry())
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh_gpu)
        if poll_ms:
            self._timer.start(poll_ms)

    @property
    def runs_root(self) -> Path:
        return self.home / "runs"

    def refresh_gpu(self) -> None:
        self.gpu = self._probe()
        self.gpu_changed.emit(self.gpu)

    def set_dataset(self, choice: DatasetChoice) -> None:
        self.dataset = choice
        self.dataset_changed.emit(choice)

    def set_run(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_changed.emit(str(run_dir))

    def focus_checkpoint(self, path: str | Path) -> None:
        self.checkpoint_focused.emit(str(path))

    def request_fine_tune(self, path: str | Path) -> None:
        self.fine_tune_requested.emit(str(path))

    def begin_run(self, run_dir: str | Path, epochs: int, *, resume: bool) -> None:
        """Start (or continue, on resume) the telemetry of a run."""
        path = Path(run_dir) / "telemetry.json"
        self.telemetry = Telemetry.load(path) if resume and path.is_file() else Telemetry()
        self.telemetry.epochs = epochs
        self.set_run(run_dir)
        self.run_started.emit()

    def save_telemetry(self) -> None:
        if self.run_dir is not None:
            with contextlib.suppress(OSError):
                self.telemetry.save(self.run_dir / "telemetry.json")

    def _on_epoch(self, payload: dict) -> None:
        self.telemetry.on_epoch(payload)
        self.save_telemetry()

    def runs(self) -> list[Path]:
        """Run directories under :attr:`runs_root`, newest first."""
        if not self.runs_root.is_dir():
            return []
        found = [p for p in self.runs_root.iterdir() if (p / "session.json").is_file()]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def checkpoints(self) -> list[Path]:
        """``best.pt`` / ``last.pt`` of every run, newest run first."""
        paths = []
        for run in self.runs():
            for name in ("best.pt", "last.pt"):
                if (run / name).is_file():
                    paths.append(run / name)
        return paths

    def inference_device(self) -> str:
        """CUDA for inference when present (inference may use the CPU; training may not)."""
        return "cuda" if self.gpu.cuda else "cpu"
