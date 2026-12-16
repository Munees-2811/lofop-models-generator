"""Live Dashboard: accuracy, losses, learning rate, VRAM and throughput as they happen."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QGridLayout, QHeaderView, QTableWidget

from lmg import tasks
from lmg.charts.live import LiveChart
from lmg.telemetry import format_duration
from lmg.ui.components import (
    Card,
    Page,
    StatStrip,
    TaskBar,
    align_table,
    button,
    hbox,
    label,
    table_item,
)
from lmg.ui.pages.common import CheckpointPicker
from lmg.workers.process import ProcessJob

METRIC_LABELS = {"map50_95": "mAP@50:95", "map50": "mAP@50", "precision": "Precision",
                 "recall": "Recall", "f1": "F1"}
LOSS_LABELS = {"total": "total", "box": "box", "cls": "cls", "dfl": "DFL",
               "quality": "quality", "distill": "distill"}
BENCH_COLUMNS = ("Model", "mAP@50", "mAP@50-95", "Params", "GFLOPs", "CUDA FPS", "CPU FPS",
                 "FP32 size", "INT8 size (est.)")
#: Shown for a metric that could not be measured (no val split, other classes).
NOT_MEASURED = "N/A"


# Kept importable from here, as in 0.1.
benchmark = tasks.benchmark


def bench_row(result: dict[str, Any]) -> list[str]:
    from pathlib import Path

    path = Path(result["name"])

    def score(key: str) -> str:
        value = result.get(key)
        return NOT_MEASURED if value is None else f"{value:.4f}"

    return [f"{path.parent.name}/{path.name}", score("map50"), score("map50_95"),
            f"{result['parameters'] / 1e6:.2f} M",
            f"{result['flops'] / 1e9:.2f}",
            f"{result['gpu_fps']:.1f}" if result.get("gpu_fps") else "no CUDA",
            f"{result['cpu_fps']:.1f}" if result.get("cpu_fps") else "—",
            f"{result['size_mb']:.1f} MB",
            f"{result['int8_mb']:.1f} MB" + (" (est.)" if result.get("int8_mb_estimated",
                                                                  True) else "")]


def protocol_text(result: dict[str, Any]) -> str:
    """The timing protocol a benchmark row was measured with, in one sentence."""
    p = result.get("protocol")
    if not p:
        return ""
    where = f"{p['cpu_threads']} CPU threads" + (f", CUDA on {p['cuda_device']}"
                                                if p.get("cuda_device") else "")
    return (f"FPS: batch {p['batch']}, {p['image_size']} px {p['input'].split(' at')[0]}, "
            f"{p['precision'].upper()}, {p['warmup']} warm-up then the {p['statistic']} of "
            f"{p['iterations']} runs, {where}; {p['timed']}.")


class DashboardPage(Page):
    def __init__(self, state) -> None:
        super().__init__("Live Dashboard", "Updates every batch; curves continue across "
                                           "pause and resume.")
        self.state = state
        self.stats = StatStrip([("Epoch", "—", ""), ("Best mAP@50:95", "—", ""),
                                ("Throughput", "—", "img/s"), ("CUDA VRAM", "—", ""),
                                ("ETA", "—", "")])
        self.body.addWidget(self.stats)
        self.run_label = label("No run yet. Start one in Train & Distill.", "Note")
        self.body.addWidget(self.run_label)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.metrics_chart = LiveChart("Validation metrics", "score", "epoch")
        self.loss_chart = LiveChart("Training losses", "loss", "epoch")
        self.lr_chart = LiveChart("Learning rate", "lr", "epoch")
        self.vram_chart = LiveChart("CUDA VRAM allocated", "MiB", "epoch")
        self.speed_chart = LiveChart("Throughput", "img/s", "epoch")
        self.epoch_loss_chart = LiveChart("Mean loss per epoch", "loss", "epoch")
        charts = (self.metrics_chart, self.loss_chart, self.lr_chart, self.vram_chart,
                  self.speed_chart, self.epoch_loss_chart)
        for index, chart in enumerate(charts):
            card = Card()
            card.body.addWidget(chart)
            chart.setMinimumHeight(250)
            grid.addWidget(card, index // 2, index % 2)
        self.charts = charts
        self.body.addLayout(grid)

        bench = Card("Benchmark", "accuracy, params, FLOPs, speed, size")
        self.picker = CheckpointPicker(state)
        self.bench_button = button("Measure", "Primary", self.run_benchmark)
        self.bench_note = label("", "Note", wrap=True)
        self.table = QTableWidget(0, len(BENCH_COLUMNS))
        self.table.setHorizontalHeaderLabels(BENCH_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        align_table(self.table)
        self.table.setMinimumHeight(140)
        bench.body.addLayout(hbox(self.picker, self.bench_button))
        bench.body.addWidget(self.bench_note)
        self.bench_bar = TaskBar()
        self.bench_bar.cancel_requested.connect(self.cancel_benchmark)
        bench.body.addWidget(self.bench_bar)
        bench.body.addWidget(self.table)
        self.body.addWidget(bench)
        self.job: ProcessJob | None = None
        self._bench_dataset = ""

        self._dirty = True
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._redraw_if_dirty)
        self.timer.start(500)
        session = state.session
        for signal in (session.batch, session.epoch, session.evaluated):
            signal.connect(self._mark)
        state.run_started.connect(self._run_started)
        state.theme_changed.connect(lambda _: self._mark())

    def refresh(self) -> None:
        self.picker.refresh()
        self._dirty = True
        self._redraw_if_dirty()

    def _mark(self, *_: object) -> None:
        self._dirty = True

    def _run_started(self) -> None:
        for chart in self.charts:
            chart.clear_series()
        self.run_label.setText(f"Run: {self.state.run_dir}")
        self._dirty = True

    def _redraw_if_dirty(self) -> None:
        if not self._dirty or not self.isVisible():
            return
        self._dirty = False
        self.redraw()

    def redraw(self) -> None:
        t = self.state.telemetry
        for name, title in METRIC_LABELS.items():
            if any(v is not None for v in t.metrics[name]):
                self.metrics_chart.set_series(title, t.epoch_x, t.metrics[name])
        for term, title in LOSS_LABELS.items():
            if any(v is not None for v in t.losses[term]):
                self.loss_chart.set_series(title, t.step_x, t.losses[term])
        if t.step_x:
            self.lr_chart.set_series("lr", t.step_x, t.lr)
            self.vram_chart.set_series("allocated", t.step_x, t.memory_mb)
            self.speed_chart.set_series("img/s", t.step_x, t.throughput)
        if t.epoch_x:
            self.epoch_loss_chart.set_series("mean loss", t.epoch_x, t.epoch_loss)
        epoch, _, _ = t._position
        if t.step_x:
            self.stats.set(0, f"{epoch + 1}/{t.epochs}", f"{t.progress() * 100:.0f}% done")
            self.stats.set(2, f"{t.throughput[-1]:.0f}" if t.throughput else "—")
            memory = next((m for m in reversed(t.memory_mb) if m is not None), None)
            total = self.state.gpu.total_mb
            self.stats.set(3, f"{memory / 1024:.1f} GB" if memory is not None else "—",
                           f"of {total / 1024:.1f} GB" if total else "")
            self.stats.set(4, format_duration(t.eta_seconds()))
        best = t.best()
        if best is not None:
            self.stats.set(1, f"{best:.4f}", f"mAP@50 {t.best('map50') or 0:.4f}")

    # -- benchmark ------------------------------------------------------------------

    def run_benchmark(self) -> None:
        path = self.picker.path()
        if not path or (self.job is not None and self.job.running):
            return
        if self.state.session.running:
            self.bench_note.setText("Training is using the GPU; measure after it pauses or "
                                    "finishes so the timings are fair.")
            return
        size = 640
        if self.state.session.config is not None:
            size = self.state.session.config.image_size
        choice = self.state.dataset
        data = choice.data if choice is not None and choice.has_val else None
        self._bench_dataset = choice.label if data is not None else ""
        self.bench_button.setEnabled(False)
        self.job = ProcessJob(tasks.benchmark, path, size, data=data,
                              class_names=list(choice.class_names) if data is not None else None,
                              device=self.state.inference_device(), parent=self)
        self.job.progress.connect(lambda message: self.bench_bar.set(None, str(message)))
        self.job.finished.connect(self._bench_done)
        self.job.failed.connect(self._bench_failed)
        self.job.cancelled.connect(self._bench_cancelled)
        self.bench_bar.start("starting the benchmark…")
        self.job.start()

    def cancel_benchmark(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _bench_cancelled(self) -> None:
        self.bench_button.setEnabled(True)
        self.bench_bar.finish("benchmark cancelled")

    def _bench_done(self, result: dict[str, Any]) -> None:
        self.bench_button.setEnabled(True)
        self.bench_bar.finish("")
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, text in enumerate(bench_row(result)):
            self.table.setItem(row, column, table_item(text))
        self.bench_note.setText(f"{self.accuracy_note(result)} INT8 size is estimated as one "
                                f"byte per parameter. {protocol_text(result)}")

    def accuracy_note(self, result: dict[str, Any]) -> str:
        """Where the mAP columns came from, or why they read N/A."""
        if result.get("map50") is not None:
            return f"mAP on the {self._bench_dataset} val split."
        why = result.get("accuracy_note") or "not measured"
        if not self._bench_dataset:
            return f"mAP {NOT_MEASURED}: {why}; select a dataset with a val split in Datasets."
        return f"mAP {NOT_MEASURED}: {why}."

    def _bench_failed(self, message: str) -> None:
        self.bench_button.setEnabled(True)
        self.bench_bar.fail(f"benchmark failed: {message}")
