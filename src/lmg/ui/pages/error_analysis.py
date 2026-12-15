"""Error Analysis: browse an evaluation's failures and export the hard examples.

Shown on Validate & Predict once an evaluation has finished. It reuses the
predictions and ground truth that evaluation already computed (no second
pass over the data): pick a failure mode, a class and an order, inspect each
finding with ground truth and predictions side by side, and export the
images behind the current filter as a dataset to fine-tune on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QListWidget, QListWidgetItem

from lmg import analysis
from lmg.ui.components import Card, Segmented, button, field, hbox, label
from lmg.ui.pages.common import ImageView
from lmg.workers.jobs import Job

#: Findings listed at once; the export always takes every match.
MAX_LISTED = 1000
EXPORT_FORMATS = {"COCO": "coco", "YOLO": "yolo"}


def _spin(low: float, high: float, value: float, step: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(2)
    box.setValue(value)
    return box


def describe(finding: analysis.Finding, record: analysis.ImageRecord,
             names: list[str]) -> str:
    """One list row: image, class(es), confidence and IoU."""
    def name(index: int) -> str:
        return names[index] if 0 <= index < len(names) else f"class {index}"

    what = (f"{name(finding.label)} predicted as {name(finding.other_label)}"
            if finding.kind == analysis.CONFUSION else name(finding.label))
    parts = [Path(record.image).name, what]
    if finding.score is not None:
        parts.append(f"conf {finding.score:.2f}")
    parts.append(f"IoU {finding.iou:.2f}")
    return " · ".join(parts)


class ErrorAnalysisPanel(Card):
    """Failure-mode filters, a side-by-side inspector and the hard-example export."""

    #: The user asked to fine-tune ``checkpoint`` on an exported folder.
    fine_tune_requested = Signal(str, object)

    def __init__(self, home: Path) -> None:
        super().__init__("Error analysis", "false positives, misses, confusions, near misses")
        self.home = Path(home)
        self.records: list[analysis.ImageRecord] = []
        self.names: list[str] = []
        self.dataset_label = ""
        self.data: Any = None
        self.checkpoint = ""
        self.result: analysis.Analysis | None = None
        self.shown: list[analysis.Finding] = []
        self.matches: list[analysis.Finding] = []
        self.export_job: Job | None = None
        self.exported: dict[str, Any] | None = None

        self.kind = Segmented(list(analysis.KINDS), analysis.FALSE_POSITIVE)
        self.kind.changed.connect(self._kind_changed)
        self.class_filter = QComboBox()
        self.class_filter.addItem("All classes", None)
        self.class_filter.currentIndexChanged.connect(lambda _: self.update_list())
        self.sort = QComboBox()
        for order in analysis.SORTS:
            self.sort.addItem(order, order)
        self.sort.currentIndexChanged.connect(lambda _: self.update_list())
        self.iou = _spin(0.05, 0.95, 0.5, 0.05)
        self.conf = _spin(0.01, 0.95, 0.25, 0.05)
        self.band = _spin(0.01, 0.5, 0.1, 0.05)
        for box in (self.iou, self.conf, self.band):
            box.valueChanged.connect(lambda _: self.recompute())
        self.counts = label("", "Note", wrap=True)
        self.findings = QListWidget()
        self.findings.setMinimumHeight(220)
        self.findings.currentRowChanged.connect(self.inspect)
        self.truth_view = ImageView("Ground truth", 320)
        self.pred_view = ImageView("Predictions", 320)
        self.legend = label(
            "<span style='color:#16a34a'>■</span> ground truth · "
            "<span style='color:#2563eb'>■</span> prediction · selected: "
            "<span style='color:#dc2626'>■</span> false positive · "
            "<span style='color:#d97706'>■</span> miss · "
            "<span style='color:#ea580c'>■</span> confusion · "
            "<span style='color:#9333ea'>■</span> low-confidence hit", "Faint", wrap=True)
        self.export_format = QComboBox()
        for name in EXPORT_FORMATS:
            self.export_format.addItem(name, EXPORT_FORMATS[name])
        self.export_button = button("Export hard examples", "Primary", self.export,
                                    tip="Copy the images of the current filter, with all "
                                        "their annotations, into a new dataset folder")
        self.fine_tune_button = button("Fine-tune on them", "Accept", self.fine_tune,
                                       tip="Select the exported folder as the dataset and "
                                           "fine-tune this checkpoint in Train & Distill")
        self.fine_tune_button.setVisible(False)
        self.export_note = label("", "Note", wrap=True)

        self.body.addLayout(hbox(self.kind, None))
        self.body.addLayout(hbox(field("Class", self.class_filter), field("Order", self.sort),
                                 field("IoU threshold", self.iou),
                                 field("Confidence threshold", self.conf),
                                 field("Near-threshold band", self.band), None))
        self.body.addWidget(self.counts)
        self.body.addWidget(self.findings)
        self.body.addLayout(hbox(self.truth_view, self.pred_view))
        self.body.addWidget(self.legend)
        self.body.addLayout(hbox(field("Format", self.export_format), None,
                                 self.export_button, self.fine_tune_button))
        self.body.addWidget(self.export_note)
        self.setVisible(False)

    # -- data -----------------------------------------------------------------------

    def load(self, records: list[analysis.ImageRecord] | None, names: list[str], *,
             dataset_label: str, data: Any, checkpoint: str) -> None:
        """Take a finished evaluation's records; hidden when there are none."""
        self.records = list(records or [])
        self.names = list(names)
        self.dataset_label, self.data, self.checkpoint = dataset_label, data, checkpoint
        self.exported = None
        self.fine_tune_button.setVisible(False)
        self.export_note.setText("")
        self.class_filter.blockSignals(True)
        self.class_filter.clear()
        self.class_filter.addItem("All classes", None)
        for index, name in enumerate(self.names):
            self.class_filter.addItem(name, index)
        self.class_filter.blockSignals(False)
        self.setVisible(bool(self.records))
        if self.records:
            self.recompute()

    def recompute(self) -> None:
        """Re-sort every finding after a threshold changed."""
        if not self.records:
            return
        self.result = analysis.analyze(self.records, iou=self.iou.value(),
                                       conf=self.conf.value(), low_band=self.band.value())
        counts = self.result.counts()
        self.counts.setText(" · ".join(f"{kind}: {count:,}" for kind, count in counts.items())
                            + f" · over {len(self.records):,} val images")
        self.update_list()

    def _kind_changed(self, kind: str) -> None:
        self.sort.blockSignals(True)
        self.sort.setCurrentIndex(self.sort.findData(analysis.DEFAULT_SORT[kind]))
        self.sort.blockSignals(False)
        self.update_list()

    def update_list(self) -> None:
        if self.result is None:
            return
        self.matches = self.result.select(self.kind.value, label=self.class_filter.currentData(),
                                          sort=self.sort.currentData())
        self.shown = self.matches[:MAX_LISTED]
        self.findings.blockSignals(True)
        self.findings.clear()
        for finding in self.shown:
            record = self.records[finding.image_index]
            self.findings.addItem(QListWidgetItem(describe(finding, record, self.names)))
        self.findings.blockSignals(False)
        images = len(analysis.image_order(self.matches))
        more = (f" (listing the first {MAX_LISTED:,})" if len(self.matches) > MAX_LISTED
                else "")
        self.export_button.setEnabled(bool(self.matches))
        self.export_button.setText(f"Export {images:,} hard example"
                                   f"{'' if images == 1 else 's'}")
        self.export_note.setText(f"{len(self.matches):,} findings on {images:,} images{more}."
                                 if self.exported is None else self.export_note.text())
        if self.shown:
            self.findings.setCurrentRow(0)
        else:
            self.truth_view.clear_image("Nothing matches this filter")
            self.pred_view.clear_image("")

    def inspect(self, row: int) -> None:
        """Draw the selected finding: ground truth left, predictions right."""
        if not 0 <= row < len(self.shown):
            return
        finding = self.shown[row]
        record = self.records[finding.image_index]
        try:
            self.truth_view.show_array(analysis.draw_record(record, finding, self.names,
                                                            conf=self.conf.value(), side="gt"))
            self.pred_view.show_array(analysis.draw_record(record, finding, self.names,
                                                           conf=self.conf.value()))
        except OSError as error:
            self.truth_view.clear_image(f"cannot open {record.image}: {error}")
            self.pred_view.clear_image("")

    # -- export ---------------------------------------------------------------------

    def export_dir(self) -> Path:
        name = f"{self.dataset_label or 'dataset'}-hard-examples"
        return analysis.unique_dir(self.home / "datasets", name)

    def export(self) -> None:
        if not self.matches or (self.export_job is not None and self.export_job.running):
            return
        indices = analysis.image_order(self.matches)
        out = self.export_dir()
        fmt = self.export_format.currentData()
        summary = {"source": self.dataset_label, "checkpoint": self.checkpoint,
                   "failure_mode": self.kind.value,
                   "class": self.class_filter.currentText(), "iou": self.iou.value(),
                   "conf": self.conf.value()}
        data = self.data

        def work(_progress):
            from lmg.data import load_split

            return analysis.export_hard_examples(load_split(data, "val"), indices, out,
                                                 fmt=fmt, summary=summary)

        self.export_button.setEnabled(False)
        self.export_note.setText(f"copying {len(indices):,} images to {out}…")
        job = Job(work, self)
        job.finished.connect(self._exported)
        job.failed.connect(self._export_failed)
        self.export_job = job
        job.start()

    def _exported(self, result: dict[str, Any]) -> None:
        self.exported = result
        self.export_button.setEnabled(True)
        self.fine_tune_button.setVisible(bool(self.checkpoint))
        self.export_note.setText(
            f"Exported {result['images']:,} images and {result['boxes']:,} boxes to "
            f"{result['path']}. Load it in Datasets, or fine-tune on it now.")

    def _export_failed(self, message: str) -> None:
        self.export_button.setEnabled(True)
        self.export_note.setText(f"export failed: {message}")

    def fine_tune(self) -> None:
        if self.exported is not None and self.checkpoint:
            self.fine_tune_requested.emit(self.checkpoint, self.exported)

    def shutdown(self) -> None:
        if self.export_job is not None:
            self.export_job.wait(60_000)
