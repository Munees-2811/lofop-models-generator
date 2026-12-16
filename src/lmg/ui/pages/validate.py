"""Validate & Predict: COCO evaluation with per-class AP and a confusion matrix,
then a playground for photos, folders, videos and the webcam."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHeaderView,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from lmg import catalog, tasks
from lmg.charts.live import BarChart, MatrixTable
from lmg.state import DatasetChoice
from lmg.ui.components import (
    Card,
    Page,
    Segmented,
    StatStrip,
    TaskBar,
    button,
    field,
    hbox,
    label,
    vbox,
)
from lmg.ui.pages.common import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    CheckpointPicker,
    ImageView,
    display_line_width,
)
from lmg.ui.pages.error_analysis import ErrorAnalysisPanel
from lmg.workers.process import ProcessJob

# Kept importable from here, as in 0.1.
evaluate = tasks.evaluate


class FrameSource:
    """Frames from a photo, a folder, a video file or a webcam, as RGB arrays."""

    def __init__(self, kind: str, target: Any) -> None:
        self.kind = kind
        self.paths: list[Path] = []
        self.capture = None
        self.index = 0
        if kind == "photo":
            self.paths = [Path(target)]
        elif kind == "folder":
            self.paths = sorted(p for p in Path(target).iterdir()
                                if p.suffix.lower() in IMAGE_SUFFIXES)
            if not self.paths:
                raise FileNotFoundError(f"no images in {target}")
        else:
            import cv2

            self.capture = cv2.VideoCapture(int(target) if kind == "webcam" else str(target))
            if not self.capture.isOpened():
                raise OSError(f"cannot open {'webcam ' if kind == 'webcam' else ''}{target}")

    @property
    def count(self) -> int:
        """Frames available to scrub through (0 for a live webcam)."""
        if self.capture is None:
            return len(self.paths)
        if self.kind == "webcam":
            return 0
        import cv2

        return int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def fps(self) -> float:
        if self.capture is None:
            return 2.0
        import cv2

        return float(self.capture.get(cv2.CAP_PROP_FPS) or 25.0)

    def read(self, index: int | None = None) -> np.ndarray | None:
        """The frame at ``index`` (or the next one), RGB; ``None`` at the end."""
        if self.capture is None:
            self.index = self.index if index is None else index
            if self.index >= len(self.paths):
                return None
            from PIL import Image

            frame = np.asarray(Image.open(self.paths[self.index]).convert("RGB"))
            return frame
        import cv2

        if index is not None and self.kind == "video":
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.index = index
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.index = (self.index + 1) if index is None else index
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @property
    def live(self) -> bool:
        """A camera stream (as opposed to a file that can be scrubbed)."""
        return self.kind == "webcam"

    def close(self) -> None:
        """Release the capture handle (for a webcam: the camera itself)."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class ValidatePage(Page):
    navigate = Signal(str)

    def __init__(self, state) -> None:
        super().__init__("Validate & Predict", "Evaluation and inference run on CUDA when "
                                               "present, else on the CPU (inference only).")
        self.state = state
        self.job: ProcessJob | None = None
        self.model: Any = None
        self.source: FrameSource | None = None
        self.frame: np.ndarray | None = None

        # evaluate
        evaluate_card = Card("Evaluate", "COCO protocol on the dataset's val split")
        self.eval_picker = CheckpointPicker(state)
        self.compare = QCheckBox("Compare with teacher")
        self.teacher = QComboBox()
        for name in catalog.teachers():
            self.teacher.addItem(name, name)
        self.teacher.setEnabled(False)
        self.compare.toggled.connect(self.teacher.setEnabled)
        self.eval_button = button("Evaluate", "Primary", self.run_evaluate)
        self.eval_note = label("", "Note", wrap=True)
        evaluate_card.body.addLayout(hbox(field("Checkpoint", self.eval_picker), 1))
        evaluate_card.body.addLayout(hbox(self.compare, self.teacher, None, self.eval_button))
        evaluate_card.body.addWidget(self.eval_note)
        self.eval_bar = TaskBar()
        self.eval_bar.cancel_requested.connect(self.cancel_evaluate)
        evaluate_card.body.addWidget(self.eval_bar)
        self.metrics = StatStrip([("mAP@50:95", "—", ""), ("mAP@50", "—", ""),
                                  ("Precision", "—", ""), ("Recall", "—", ""), ("F1", "—", "")])
        self.compare_table = QTableWidget(0, 3)
        self.compare_table.setHorizontalHeaderLabels(["Metric", "Student", "Teacher"])
        self.compare_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.compare_table.verticalHeader().setVisible(False)
        self.compare_table.setVisible(False)
        self.per_class = BarChart("AP@50 per class", height=700)
        self.confusion = MatrixTable()
        self.confusion.setMinimumHeight(320)
        self.results = QWidget()
        self.results.setLayout(vbox(self.metrics, self.compare_table,
                                    hbox(self.per_class, self.confusion), spacing=10))
        self.results.setVisible(False)
        self.no_results = label("No evaluation yet. Pick a checkpoint and press Evaluate to "
                                "see mAP, per-class AP and the confusion matrix.", "Faint",
                                wrap=True)
        evaluate_card.body.addWidget(self.no_results)
        evaluate_card.body.addWidget(self.results)
        self.body.addWidget(evaluate_card)

        # error analysis (after an evaluation)
        self.analysis = ErrorAnalysisPanel(state.home)
        self.analysis.fine_tune_requested.connect(self._fine_tune_on)
        self.body.addWidget(self.analysis)
        self._evaluating: tuple[str, Any] | None = None

        # predict
        predict = Card("Predict", "side by side: original and annotated")
        self.predict_picker = CheckpointPicker(state)
        self.load_button = button("Load model", "", self.load_model)
        self.source_kind = Segmented(["Photo", "Folder", "Video", "Webcam 0"], "Photo")
        self.open_button = button("Open…", "Primary", self.open_source)
        self.conf = QSlider(Qt.Orientation.Horizontal)
        self.conf.setRange(1, 95)
        self.conf.setValue(25)
        self.conf_label = label("conf 0.25", "MonoSmall")
        self.conf.valueChanged.connect(self._conf_changed)
        self.class_filter = QComboBox()
        self.class_filter.addItem("All classes", None)
        self.class_filter.currentIndexChanged.connect(lambda _: self.infer())
        self.play_button = button("Play", "", self.toggle_play, checkable=True)
        self.stop_button = button("Stop", "Danger", self.stop_source,
                                  tip="Stop the stream and release the camera or file")
        self.stop_button.setVisible(False)
        self.scrub = QSlider(Qt.Orientation.Horizontal)
        self.scrub.setRange(0, 0)
        self.scrub.sliderReleased.connect(lambda: self.seek(self.scrub.value()))
        self.scrub.valueChanged.connect(self._scrubbed)
        self.position = label("", "MonoSmall")
        self.original = ImageView("Original", 340)
        self.annotated = ImageView("Annotated", 340)
        self.predict_note = label("", "Note", wrap=True)
        predict.body.addLayout(hbox(field("Checkpoint", self.predict_picker), self.load_button))
        predict.body.addLayout(hbox(self.source_kind, self.open_button, None,
                                    field("Class", self.class_filter)))
        predict.body.addLayout(hbox(label("Confidence", "FieldLabel"), self.conf,
                                    self.conf_label))
        predict.body.addLayout(hbox(self.play_button, self.stop_button, self.scrub,
                                    self.position))
        predict.body.addLayout(hbox(self.original, self.annotated))
        predict.body.addWidget(self.predict_note)
        self.body.addWidget(predict)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        state.checkpoint_focused.connect(self._focus)

    def _focus(self, path: str) -> None:
        for picker in (self.eval_picker, self.predict_picker):
            picker.refresh()
            picker.set_path(path)

    def refresh(self) -> None:
        self.eval_picker.refresh()
        self.predict_picker.refresh()
        if self.state.dataset is None:
            self.eval_note.setText("Choose a dataset in Datasets to evaluate on.")
        else:
            self.eval_note.setText(f"Dataset: {self.state.dataset.label} · device "
                                   f"{self.state.inference_device()}")

    # -- evaluate -------------------------------------------------------------------

    def run_evaluate(self) -> None:
        path = self.eval_picker.path()
        choice = self.state.dataset
        if not path or choice is None or (self.job is not None and self.job.running):
            if choice is None:
                self.eval_note.setText("Choose a dataset in Datasets first.")
            return
        if not choice.has_val:
            self.eval_note.setText("The selected dataset has no val split.")
            return
        teacher = self.teacher.currentData() if self.compare.isChecked() else None
        device = self.state.inference_device()
        self.eval_button.setEnabled(False)
        self._evaluating = (path, choice)
        self.job = ProcessJob(tasks.evaluate, path, choice.data, device, teacher, parent=self)
        self.job.progress.connect(lambda message: self.eval_bar.set(None, str(message)))
        self.job.finished.connect(self._evaluated)
        self.job.failed.connect(self._eval_failed)
        self.job.cancelled.connect(self._eval_cancelled)
        self.eval_bar.start(f"starting the evaluation of {Path(path).name}…")
        self.job.start()

    def cancel_evaluate(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _evaluated(self, result: dict) -> None:
        self.eval_button.setEnabled(True)
        self.show_metrics(result["metrics"], result["names"], result.get("rows"))
        self.eval_bar.finish("")
        self.eval_note.setText("evaluation done")
        if self._evaluating is not None:
            path, choice = self._evaluating
            self.analysis.load(result.get("records"), result["names"],
                               dataset_label=choice.label, data=choice.data, checkpoint=path)
            if result.get("records") is None:
                self.eval_note.setText("evaluation done (error analysis needs a LOFOP model)")

    def _fine_tune_on(self, checkpoint: str, exported: dict) -> None:
        """Select an exported hard-example folder and fine-tune ``checkpoint`` on it."""
        self.state.set_dataset(DatasetChoice(
            label=Path(exported["path"]).name, data=exported["data"],
            class_names=list(exported["class_names"]), num_images=int(exported["images"]),
            has_val=False))
        self.state.request_fine_tune(checkpoint)
        self.navigate.emit("Train & Distill")

    def _eval_failed(self, message: str) -> None:
        self.eval_button.setEnabled(True)
        self.eval_bar.fail(f"evaluation failed: {message}")

    def _eval_cancelled(self) -> None:
        self.eval_button.setEnabled(True)
        self.eval_bar.finish("evaluation cancelled")

    def show_metrics(self, metrics: Any, names: list[str], rows=None) -> None:
        self.results.setVisible(True)
        self.no_results.setVisible(False)
        for index, name in enumerate(("map50_95", "map50", "precision", "recall", "f1")):
            self.metrics.set(index, f"{float(getattr(metrics, name, 0.0)):.4f}")

        def name_of(index: int) -> str:
            return names[index] if 0 <= index < len(names) else f"class {index}"

        per_class = sorted(((name_of(int(k)), float(v))
                            for k, v in (metrics.per_class_ap50 or {}).items()),
                           key=lambda item: item[1], reverse=True)
        self.per_class.set_items(per_class[:40])
        classes = list(getattr(metrics, "confusion_classes", []) or [])
        matrix = getattr(metrics, "confusion_matrix", []) or []
        if matrix:
            self.confusion.set_matrix([name_of(int(c)) for c in classes] + ["background"],
                                      matrix)
        self.compare_table.setVisible(bool(rows))
        self.compare_table.setFixedHeight(36 + 32 * len(rows or []))
        self.compare_table.setRowCount(0)
        for metric, student, teacher in rows or []:
            row = self.compare_table.rowCount()
            self.compare_table.insertRow(row)
            for column, text in enumerate((metric, f"{student:.4f}", f"{teacher:.4f}")):
                self.compare_table.setItem(row, column, QTableWidgetItem(text))

    # -- predict --------------------------------------------------------------------

    def load_model(self) -> None:
        path = self.predict_picker.path()
        if not path:
            self.predict_note.setText("Pick a checkpoint first.")
            return
        from lofop import LOFOP

        device = self.state.inference_device()
        try:
            self.model = LOFOP(path, device=device)
        except Exception as error:  # noqa: BLE001 - shown to the user
            self.predict_note.setText(f"could not load: {error}")
            return
        self.set_classes(list(self.model.class_names))
        self.predict_note.setText(f"{Path(path).name} loaded on {device}")
        self.infer()

    def set_classes(self, names: list[str]) -> None:
        self.class_filter.blockSignals(True)
        self.class_filter.clear()
        self.class_filter.addItem("All classes", None)
        for name in names:
            self.class_filter.addItem(name, name)
        self.class_filter.blockSignals(False)

    def open_source(self) -> None:
        kind = self.source_kind.value
        if kind == "Photo":
            target, _ = QFileDialog.getOpenFileName(
                self, "Open a photo", "", "Images (" + " ".join(
                    f"*{s}" for s in IMAGE_SUFFIXES) + ")")
        elif kind == "Folder":
            target = QFileDialog.getExistingDirectory(self, "Open a folder of images")
        elif kind == "Video":
            target, _ = QFileDialog.getOpenFileName(
                self, "Open a video", "", "Videos (" + " ".join(
                    f"*{s}" for s in VIDEO_SUFFIXES) + ")")
        else:
            target = "0"
        if target:
            self.open(kind.split()[0].lower(), target)

    def open(self, kind: str, target: Any) -> None:
        """Open a photo, folder, video or webcam and show its first frame."""
        self.stop_playback()
        if self.source is not None:
            self.source.close()
        try:
            self.source = FrameSource(kind, target)
        except Exception as error:  # noqa: BLE001 - shown to the user
            self.source = None
            self.stop_button.setVisible(False)
            self.predict_note.setText(str(error))
            return
        self.stop_button.setVisible(self.source.capture is not None)
        count = self.source.count
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, max(count - 1, 0))
        self.scrub.setValue(0)
        self.scrub.setEnabled(count > 1)
        self.scrub.blockSignals(False)
        self.play_button.setEnabled(kind != "photo")
        self.show_frame(self.source.read(0 if kind != "webcam" else None))
        if kind == "webcam":
            self.play_button.setChecked(True)
            self.toggle_play()

    def show_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self.stop_playback()
            return
        self.frame = frame
        self.original.show_array(frame)
        if self.source is not None:
            count = self.source.count
            self.position.setText(f"{self.source.index + 1}/{count}" if count else "live")
        self.infer()

    def infer(self) -> None:
        if self.frame is None:
            return
        if self.model is None:
            self.annotated.clear_image("Load a model to annotate")
            return
        start = time.perf_counter()
        classes = self.class_filter.currentData()
        try:
            result = self.model.predict(self.frame, conf=self.conf.value() / 100,
                                        classes=classes)[0]
            height, width = self.frame.shape[:2]
            view = (self.annotated.width() - 4, self.annotated.height() - 4)
            drawn = np.asarray(result.plot(
                line_width=display_line_width((width, height), view)))
        except Exception as error:  # noqa: BLE001 - shown to the user
            self.predict_note.setText(f"prediction failed: {error}")
            return
        self.annotated.show_array(drawn)
        self.predict_note.setText(
            f"{len(result)} detections · {(time.perf_counter() - start) * 1000:.0f} ms")

    def _conf_changed(self, value: int) -> None:
        self.conf_label.setText(f"conf {value / 100:.2f}")
        self.infer()

    def _scrubbed(self, value: int) -> None:
        if not self.scrub.isSliderDown() and not self.timer.isActive():
            self.seek(value)

    def seek(self, index: int) -> None:
        if self.source is not None and self.source.kind != "webcam":
            self.show_frame(self.source.read(index))

    def toggle_play(self) -> None:
        if self.play_button.isChecked() and self.source is not None:
            self.play_button.setText("Pause")
            self.timer.start(max(int(1000 / self.source.fps), 15))
        else:
            self.stop_playback()

    def stop_playback(self) -> None:
        self.timer.stop()
        self.play_button.setChecked(False)
        self.play_button.setText("Play")

    def stop_source(self) -> None:
        """Stop: end the inference loop, release the capture (the camera), reset the preview."""
        self.stop_playback()
        source, self.source = self.source, None
        if source is not None:
            source.close()
        self.frame = None
        self.original.clear_image("Original")
        self.annotated.clear_image("Annotated")
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, 0)
        self.scrub.setValue(0)
        self.scrub.setEnabled(False)
        self.scrub.blockSignals(False)
        self.position.setText("")
        self.play_button.setEnabled(False)
        self.stop_button.setVisible(False)
        if source is not None:
            self.predict_note.setText("camera released" if source.live else
                                      f"{source.kind} closed")

    def shutdown(self) -> None:
        """The window is closing: release any camera or file still open."""
        self.stop_source()
        self.analysis.shutdown()

    def _tick(self) -> None:
        if self.source is None:
            self.stop_playback()
            return
        frame = (self.source.read(self.source.index + 1) if self.source.capture is None
                 else self.source.read())
        if frame is None:
            self.stop_playback()
            return
        self.scrub.blockSignals(True)
        self.scrub.setValue(self.source.index)
        self.scrub.blockSignals(False)
        self.show_frame(frame)

    def hideEvent(self, event) -> None:  # noqa: D401 - Qt override
        # switching to another page releases a camera (its light goes off) and pauses a
        # file; minimising the window (a spontaneous hide) only pauses
        if self.source is not None and self.source.live and not event.spontaneous():
            self.stop_source()
        else:
            self.stop_playback()
        super().hideEvent(event)
