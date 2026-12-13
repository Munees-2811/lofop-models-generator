"""Training telemetry: the series the Live Dashboard plots.

:class:`Telemetry` is fed with the payloads of LOFOP's training events
(``train.batch_end``, ``train.epoch_end``, ``eval.end``) and keeps plain
Python lists, so it is easy to test and to save next to a run. The x axis of
per-batch series is fractional epochs (``epoch + batch / batches``), so a
resumed run continues the same curves.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Loss terms LOFOP reports, in legend order (``distill`` comes from the teacher).
LOSS_TERMS = ("total", "box", "cls", "dfl", "quality", "distill")
#: Accuracy metrics from ``DetectionMetrics``, in legend order.
METRICS = ("map50_95", "map50", "precision", "recall", "f1")


@dataclass
class Telemetry:
    """Per-batch and per-epoch training series.

    Attributes:
        epochs: Planned epochs of the run (for the ETA).
        step_x: Fractional epoch of each recorded batch.
        losses: Per-batch value of each loss term (``None`` where absent).
        lr: Learning rate per batch.
        memory_mb: CUDA memory allocated per batch.
        throughput: Images per second per batch (smoothed).
        epoch_x: Completed epochs.
        epoch_loss: Mean training loss per epoch.
        metrics: Per-epoch evaluation metrics.
        last_metrics: The latest evaluation, whole (per-class AP, confusion).
    """

    epochs: int = 0
    step_x: list[float] = field(default_factory=list)
    losses: dict[str, list[float | None]] = field(
        default_factory=lambda: {term: [] for term in LOSS_TERMS})
    lr: list[float] = field(default_factory=list)
    memory_mb: list[float | None] = field(default_factory=list)
    throughput: list[float] = field(default_factory=list)
    epoch_x: list[int] = field(default_factory=list)
    epoch_loss: list[float] = field(default_factory=list)
    metrics: dict[str, list[float | None]] = field(
        default_factory=lambda: {name: [] for name in METRICS})
    last_metrics: dict[str, Any] | None = None
    _seconds_per_batch: float | None = None
    _position: tuple[int, int, int] = (0, 0, 1)  # epoch, batch, batches

    # -- event payloads -----------------------------------------------------------

    def on_batch(self, payload: dict[str, Any]) -> None:
        """Record one ``train.batch_end`` payload."""
        epoch, batch = int(payload["epoch"]), int(payload["batch"])
        batches = max(int(payload.get("batches", 1)), 1)
        self._position = (epoch, batch, batches)
        self.step_x.append(epoch + (batch + 1) / batches)
        values = payload.get("losses", {})
        for term in LOSS_TERMS:
            value = values.get(term)
            self.losses[term].append(None if value is None or not math.isfinite(value)
                                     else float(value))
        self.lr.append(float(payload.get("lr", 0.0)))
        self.memory_mb.append(payload.get("memory_mb"))
        seconds = float(payload.get("seconds") or 0.0)
        images = int(payload.get("images") or 0)
        if seconds > 0:
            rate = images / seconds
            previous = self.throughput[-1] if self.throughput else rate
            self.throughput.append(0.8 * previous + 0.2 * rate)
            self._seconds_per_batch = (seconds if self._seconds_per_batch is None
                                       else 0.9 * self._seconds_per_batch + 0.1 * seconds)
        else:
            self.throughput.append(self.throughput[-1] if self.throughput else 0.0)

    def on_epoch(self, payload: dict[str, Any]) -> None:
        """Record one ``train.epoch_end`` payload."""
        self.epoch_x.append(int(payload["epoch"]) + 1)
        self.epoch_loss.append(float(payload.get("loss") or 0.0))
        metrics = payload.get("metrics") or {}
        for name in METRICS:
            value = metrics.get(name)
            self.metrics[name].append(None if value is None else float(value))
        if metrics:
            self.last_metrics = dict(metrics)

    def on_eval(self, payload: dict[str, Any]) -> None:
        """Record an ``eval.end`` payload (a standalone validation)."""
        metrics = payload.get("metrics")
        if metrics:
            self.last_metrics = dict(metrics)

    # -- derived ----------------------------------------------------------------

    def eta_seconds(self) -> float | None:
        """Seconds left in the run, from the smoothed batch time."""
        if self._seconds_per_batch is None or not self.epochs:
            return None
        epoch, batch, batches = self._position
        remaining = (self.epochs - epoch - 1) * batches + (batches - batch - 1)
        return max(remaining, 0) * self._seconds_per_batch

    def progress(self) -> float:
        """Fraction of the run done, 0..1."""
        if not self.epochs:
            return 0.0
        epoch, batch, batches = self._position
        return min((epoch + (batch + 1) / batches) / self.epochs, 1.0)

    def best(self, metric: str = "map50_95") -> float | None:
        """The best value of an epoch metric so far."""
        values = [v for v in self.metrics.get(metric, []) if v is not None]
        return max(values) if values else None

    # -- persistence ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs, "step_x": self.step_x, "losses": self.losses,
            "lr": self.lr, "memory_mb": self.memory_mb, "throughput": self.throughput,
            "epoch_x": self.epoch_x, "epoch_loss": self.epoch_loss, "metrics": self.metrics,
            "last_metrics": _jsonable(self.last_metrics),
        }

    def save(self, path: str | Path) -> Path:
        """Write the series as JSON (next to the run's checkpoints)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Telemetry:
        """Read series written by :meth:`save` (to continue them after a resume)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        telemetry = cls(epochs=int(data.get("epochs", 0)))
        for name in ("step_x", "lr", "memory_mb", "throughput", "epoch_x", "epoch_loss"):
            setattr(telemetry, name, list(data.get(name, [])))
        for term in LOSS_TERMS:
            telemetry.losses[term] = list(data.get("losses", {}).get(term, []))
        for name in METRICS:
            telemetry.metrics[name] = list(data.get("metrics", {}).get(name, []))
        telemetry.last_metrics = data.get("last_metrics")
        return telemetry


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def format_duration(seconds: float | None) -> str:
    """``1h 05m`` / ``4m 12s`` / ``—``."""
    if seconds is None:
        return "—"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s"
