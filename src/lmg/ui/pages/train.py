"""Train & Distill: a CUDA-only training studio with an optional teacher.

Two ways to start: a **new model** from the variant's initial weights, or
**fine-tune** a model trained earlier (its ``best.pt``/``last.pt``) on the
chosen dataset, optionally with the backbone frozen.
"""

from __future__ import annotations

import datetime
import time
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLineEdit,
    QProgressBar,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from lmg import catalog, gpu, naming
from lmg.telemetry import format_duration
from lmg.ui.components import (
    Banner,
    Card,
    Page,
    Pill,
    Segmented,
    button,
    field,
    hbox,
    label,
    vbox,
)
from lmg.ui.pages.common import CheckpointPicker, LogView
from lmg.workers.jobs import Job
from lmg.workers.training import TrainingConfig, resumable

NEW_MODEL, FINE_TUNE = "New model", "Fine-tune a trained model"
#: Settings suggested when switching to fine-tuning (restored when switching back
#: if the user did not change them): a lower learning rate, fewer epochs.
FINE_TUNE_LR, FINE_TUNE_EPOCHS = 0.001, "30"

#: rfdetr variants the teacher menu never offers (not Apache-2.0).
BLOCKED_TEACHERS = ("rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-2xl")


#: The reason shown beside Start training when no dataset is chosen.
NO_DATASET_HINT = "Load or select a dataset in the Datasets tab to start training."


def default_run_name(variant: str, runs_root: Path, *, fine_tune_of: str = "",
                     today: datetime.date | None = None) -> str:
    """The next run name; the convention lives in :mod:`lmg.naming`."""
    return naming.run_name(variant, runs_root, fine_tune_of=fine_tune_of, today=today)


def _spin(low: int, high: int, value: int, step: int = 1) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setValue(value)
    return box


class TrainPage(Page):
    navigate = Signal(str)

    def __init__(self, state) -> None:
        super().__init__("Train & Distill", "Training runs on an NVIDIA GPU with CUDA only, "
                                            "FP16 mixed precision by default.")
        self.state = state
        self.session = state.session
        self._doctor: str | None = None

        self.gpu_banner = Banner("error", "Training needs an NVIDIA GPU with CUDA", "",
                                 details=" ")
        self.body.addWidget(self.gpu_banner)

        # dataset
        data = Card("Dataset")
        self.data_label = label("", "Small", wrap=True)
        self.data_label.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Preferred)
        data.body.addLayout(hbox(self.data_label,
                                 button("Choose…", "", lambda: self.navigate.emit("Datasets"))))
        self.body.addWidget(data)

        # start from: a new model, or fine-tune a trained one
        start = Card("Start from", "train a new model, or keep training one you trained before")
        self.mode = Segmented([NEW_MODEL, FINE_TUNE], NEW_MODEL)
        self.mode.changed.connect(self._mode_changed)
        start.body.addLayout(hbox(self.mode, None))
        self.fine_tune_panel = QWidget()
        # never squeezed below its preferred height (the combo would be clipped)
        self.fine_tune_panel.setSizePolicy(QSizePolicy.Policy.Preferred,
                                           QSizePolicy.Policy.Minimum)
        panel = vbox()
        self.fine_tune_panel.setLayout(panel)
        self.base_picker = CheckpointPicker(state)
        self.base_picker.combo.currentIndexChanged.connect(lambda _: self._inspect_base())
        self.base_picker.combo.lineEdit().editingFinished.connect(self._inspect_base)
        panel.addLayout(hbox(field("Trained model to fine-tune", self.base_picker), 1))
        self.base_pill = Pill("choose a checkpoint", "grey")
        self.base_info = label("", "Small", wrap=True)
        panel.addLayout(hbox(self.base_pill, self.base_info, 1))
        self.freeze = QCheckBox("Freeze the backbone (train neck and head only: faster, "
                                "less memory, good for small datasets)")
        panel.addWidget(self.freeze)
        panel.addWidget(label(
            "The variant and its trained weights come from the checkpoint. If the dataset's "
            "classes differ, a new head is built for them and every weight that still fits "
            "is kept. A fine-tune writes a new run; the original is never changed.",
            "Faint", wrap=True))
        start.body.addWidget(self.fine_tune_panel)
        self.fine_tune_panel.setVisible(False)
        self.body.addWidget(start)
        self._base: dict | None = None
        self._base_error = ""
        self._base_job: Job | None = None
        self._base_wanted = ""
        self._suggested: tuple[float, str] | None = None

        # student
        student = Card("Student", "the model you train")
        self.student = QComboBox()
        for item in catalog.students():
            self.student.addItem(f"{item.name}   ·  {item.task}", item.name)
        self.student.currentIndexChanged.connect(self._student_changed)
        self.image_size = _spin(320, 1536, 640, 32)
        self.batch = _spin(1, 512, 16)
        self.accum = _spin(1, 64, 1)
        self.effective = label("", "Note")
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(5)
        self.lr.setRange(1e-5, 1.0)
        self.lr.setSingleStep(0.001)
        self.lr.setValue(0.01)
        self.workers = _spin(0, 32, 4)
        self.amp = QCheckBox("CUDA AMP (FP16)")
        self.amp.setChecked(True)
        self.strong = QCheckBox("Strong augmentation (mosaic, mixup)")
        self.strong.setChecked(True)
        self.close_mosaic = _spin(0, 100, 10)
        self.patience = _spin(0, 1000, 0)
        self.patience.setSpecialValueText("off")
        for box in (self.batch, self.accum):
            box.valueChanged.connect(self._update_effective)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        cells = [("Variant", self.student), ("Image size", self.image_size),
                 ("Batch", self.batch), ("Grad accumulation steps", self.accum),
                 ("Learning rate", self.lr), ("Data workers", self.workers),
                 ("Mosaic off for the last N epochs", self.close_mosaic),
                 ("Early-stop patience (epochs)", self.patience)]
        for index, (name, widget) in enumerate(cells):
            grid.addLayout(field(name, widget), index // 4, index % 4)
        student.body.addLayout(grid)
        student.body.addLayout(hbox(self.amp, self.strong, None, self.effective))
        self.epoch_preset = Segmented([str(n) for n in catalog.EPOCH_PRESETS] + ["Custom"],
                                      "100")
        self.epochs = _spin(1, 10_000, 100)
        self.epochs.setEnabled(False)
        self.epoch_preset.changed.connect(self._preset_changed)
        student.body.addLayout(hbox(field("Epochs", self.epoch_preset),
                                    field(" ", self.epochs), None))
        self.body.addWidget(student)

        # teacher
        teacher = Card("Teacher distillation", "optional, Apache-2.0 parents only")
        self.use_teacher = QCheckBox("Distil from a teacher")
        self.teacher = QComboBox()
        allowed = catalog.teachers()
        for name in allowed:
            self.teacher.addItem(name, name)
            card = catalog.teacher_card(name)
            self.teacher.setItemData(self.teacher.count() - 1, card.describe(),
                                     Qt.ItemDataRole.ToolTipRole)
        self.teacher_source = label("", "Faint", wrap=True)
        self.teacher_source.setOpenExternalLinks(True)
        self.teacher.currentIndexChanged.connect(self._teacher_changed)
        self.teacher_conf = QDoubleSpinBox()
        self.teacher_conf.setRange(0.05, 0.95)
        self.teacher_conf.setSingleStep(0.05)
        self.teacher_conf.setValue(0.5)
        self.distill_box = QCheckBox("Box distillation (teacher boxes as extra targets)")
        self.distill_box.setChecked(True)
        self.distill_soft = QCheckBox("Soft-logit distillation")
        self.distill_soft.setChecked(True)
        self.distill_weight = QDoubleSpinBox()
        self.distill_weight.setRange(0.0, 10.0)
        self.distill_weight.setSingleStep(0.1)
        self.distill_weight.setValue(1.0)
        self.teacher_note = label("", "Note", wrap=True)
        teacher.body.addLayout(hbox(self.use_teacher, None))
        teacher.body.addLayout(hbox(field("Teacher", self.teacher),
                                    field("Teacher confidence", self.teacher_conf),
                                    field("Soft-logit weight", self.distill_weight), None))
        teacher.body.addLayout(hbox(self.distill_box, self.distill_soft, None))
        teacher.body.addWidget(self.teacher_note)
        teacher.body.addWidget(self.teacher_source)
        teacher.body.addWidget(label(
            "The teacher runs on CUDA in FP16 under no_grad. Not offered (not Apache-2.0): "
            + ", ".join(BLOCKED_TEACHERS) + ". Students are LOFOP-native (lofop-*, "
            "lf-detr-*). " + catalog.LICENCE_SCOPE, "Faint", wrap=True))
        self.use_teacher.toggled.connect(self._teacher_toggled)
        if not allowed:
            self.use_teacher.setEnabled(False)
            self.teacher_note.setText("No Apache-2.0 teacher adapter is available in this "
                                      "LOFOP install.")
        self.body.addWidget(teacher)

        # run
        run = Card("Run", right=self._status_pill())
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("run name (default: variant-DD-MM-YYYY)")
        self.run_name.setToolTip("Filled in as <variant>-DD-MM-YYYY (lofop-n -> n-16-12-2026; "
                                 "a fine-tune adds -ft-DD-MM-YYYY) and kept in step with the "
                                 "variant. A name you type must follow the same pattern and "
                                 "must not be an existing run; clear it to go back")
        self.run_name.setMinimumWidth(320)
        self._auto_name = ""  # the name last filled in automatically
        self.run_name.editingFinished.connect(self._fill_run_name)
        self.resume_combo = QComboBox()
        self.resume_combo.setMinimumWidth(260)
        self.start_button = button("Start training", "Primary", self.start)
        self.pause_button = button("Pause after this epoch", "", lambda: self.pause(False),
                                   tip="Finish the epoch, validate, save last.pt, stop")
        self.stop_button = button("Pause now", "Danger", lambda: self.pause(True),
                                  tip="Finish the current optimizer step, save last.pt, stop")
        self.resume_button = button("Resume", "Accept", self.resume)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress_label = label("", "Note")
        self.start_hint = label("", "Note", wrap=True)
        self.start_hint.setObjectName("StartHint")
        self.log = LogView(160)
        run.body.addLayout(hbox(field("Run name", self.run_name), None,
                                field("Resume a paused run", self.resume_combo)))
        run.body.addLayout(hbox(self.start_button, self.pause_button, self.stop_button, None,
                                self.resume_button))
        run.body.addWidget(self.start_hint)
        run.body.addLayout(hbox(self.progress, self.progress_label))
        self.done_banner = Banner("ok", "Training finished")
        self.fine_tune_button = button("Fine-tune this model", "Primary",
                                       self.fine_tune_finished,
                                       tip="Keep training best.pt, e.g. on a new dataset")
        self.validate_button = button("Validate", "", self.validate_finished,
                                      tip="Evaluate best.pt in Validate & Predict")
        self.done_banner.layout().addLayout(hbox(self.fine_tune_button,
                                                 self.validate_button, None))
        self.done_banner.setVisible(False)
        self._done_checkpoint = ""
        run.body.addWidget(self.done_banner)
        run.body.addWidget(self.log)
        self.body.addWidget(run)

        self.session.status.connect(self._status)
        self.session.batch.connect(self._batch)
        self.session.epoch.connect(self._epoch)
        self.session.checkpoint.connect(
            lambda p: self.log.add(f"saved {Path(p.get('path', '')).name} (epoch "
                                   f"{int(p.get('epoch', 0)) + 1})"))
        self.session.stopped.connect(self._stopped)
        self.session.finished.connect(self._finished)
        self.session.failed.connect(self._failed)
        state.fine_tune_requested.connect(self.fine_tune_checkpoint)
        state.gpu_changed.connect(lambda _: self._sync())
        state.dataset_changed.connect(lambda _: self._sync())
        self._last_batch_log = 0.0
        self._update_effective()
        self._teacher_toggled(False)
        self._teacher_changed()
        self._student_changed()
        self.refresh()

    def _status_pill(self) -> Pill:
        self.status_pill = Pill("idle", "grey")
        return self.status_pill

    # -- state ------------------------------------------------------------------

    def refresh(self) -> None:
        self.base_picker.refresh()
        self.resume_combo.clear()
        for run in self.state.runs():
            if resumable(run):
                self.resume_combo.addItem(run.name, str(run))
        self._sync()

    def _sync(self) -> None:
        status = self.state.gpu
        running = self.session.running
        self.gpu_banner.setVisible(not status.cuda)
        if not status.cuda:
            if self._doctor is None:
                self._doctor = gpu.doctor_report()
            self.gpu_banner.set(
                "Training needs an NVIDIA GPU with CUDA",
                f"{(status.reason or 'No CUDA device is visible to PyTorch').rstrip('.')}. "
                "Training never "
                "falls back to the CPU. Install a CUDA build of PyTorch and an NVIDIA "
                "driver, then use the GPU badge's Refresh.", self._doctor)
        choice = self.state.dataset
        self.data_label.setText(
            f"<b>{choice.label}</b> · {choice.num_images:,} train images · "
            f"{len(choice.class_names)} classes" + ("" if choice.has_val else " · no val split")
            if choice else "No dataset selected. Choose one in Datasets.")
        fine_tune = self.fine_tuning
        base_ok = not fine_tune or (self._base is not None and not self._base_error)
        ready = status.cuda and choice is not None and not running and base_ok
        self.start_button.setEnabled(ready)
        self.start_button.setText("Start fine-tuning" if fine_tune else "Start training")
        reason = self.start_blocker()
        self.start_button.setToolTip(reason)
        self.start_hint.setText(reason)
        self.start_hint.setVisible(bool(reason))
        self._fill_run_name()
        self.student.setEnabled(not fine_tune)
        self.mode.setEnabled(not running)
        self.freeze.setEnabled(not running)
        if fine_tune:
            self._describe_base()
        self.resume_button.setEnabled(status.cuda and not running
                                      and self.resume_combo.count() > 0)
        self.pause_button.setEnabled(running)
        self.stop_button.setEnabled(running)

    def start_blocker(self) -> str:
        """Why Start is disabled, in words the user can act on ("" when it is enabled)."""
        if not self.state.gpu.cuda:
            return ("Training needs an NVIDIA GPU with CUDA; see the banner above. Resume is "
                    "disabled for the same reason.")
        if self.session.running:
            return "A run is in progress: pause it before starting another."
        if self.state.dataset is None:
            return NO_DATASET_HINT
        if self.fine_tuning and (self._base is None or self._base_error):
            if self._base_job is not None:
                return "Reading the trained checkpoint…"
            return ("Choose a trained checkpoint (best.pt or last.pt) to fine-tune"
                    + (f": {self._base_error}" if self._base_error else "."))
        return ""

    # -- run name ---------------------------------------------------------------------

    def suggested_run_name(self) -> str:
        base = self._base if self.fine_tuning else None
        variant = base["variant"] if base else (self.student.currentData() or "")
        parent = Path(base["path"]).parent.name if base else ""
        return default_run_name(variant, self.state.runs_root, fine_tune_of=parent)

    @property
    def run_name_customized(self) -> bool:
        """Whether the user typed their own run name (an empty field is not)."""
        text = self.run_name.text().strip()
        return bool(text) and text != self._auto_name

    def _fill_run_name(self) -> None:
        """Keep the automatic name current (variant, mode, date, existing runs).

        A name the user typed is left alone; clearing the field hands it back.
        """
        if not hasattr(self, "run_name") or self.run_name_customized:
            return
        name = self.suggested_run_name()
        self._auto_name = name
        if name != self.run_name.text():
            self.run_name.setText(name)

    # -- fine-tuning ------------------------------------------------------------------

    @property
    def fine_tuning(self) -> bool:
        return self.mode.value == FINE_TUNE

    def _mode_changed(self, option: str) -> None:
        fine_tune = option == FINE_TUNE
        self.fine_tune_panel.setVisible(fine_tune)
        if fine_tune:
            # suggest gentler settings, remembering what to restore
            if self._suggested is None:
                self._suggested = (self.lr.value(), self.epoch_preset.value)
                self.lr.setValue(FINE_TUNE_LR)
                if self.epoch_preset.value != "Custom":
                    self.epoch_preset.set(FINE_TUNE_EPOCHS)
                    self._preset_changed(FINE_TUNE_EPOCHS)
            self.base_picker.refresh()
            self._base_wanted = ""  # always re-read: the file may have been retrained
            self._inspect_base()
        else:
            if self._suggested is not None:
                lr, preset = self._suggested
                if abs(self.lr.value() - FINE_TUNE_LR) < 1e-9:
                    self.lr.setValue(lr)
                if self.epoch_preset.value == FINE_TUNE_EPOCHS and preset != "Custom":
                    self.epoch_preset.set(preset)
                    self._preset_changed(preset)
            self._suggested = None
        self._sync()

    def _inspect_base(self) -> None:
        """Read the chosen checkpoint's record (variant, classes, size) off the UI thread."""
        if not self.fine_tuning:
            return
        path = self.base_picker.path()
        if path == self._base_wanted and (self._base is not None or self._base_error
                                          or self._base_job is not None):
            return
        self._base_wanted, self._base, self._base_error = path, None, ""
        if not path:
            self.base_pill.set("choose a checkpoint", "grey")
            self.base_info.setText("Train a model first, or Browse to a best.pt / last.pt.")
            self._sync()
            return
        if not Path(path).is_file():
            self._base_error = f"{path} does not exist"
            self._describe_base()
            self._sync()
            return
        self.base_pill.set("reading…", "info")
        self.base_info.setText(Path(path).name)
        from lmg import tasks

        job = Job(lambda _progress, p=path: tasks.checkpoint_info(p), self)
        job.finished.connect(lambda info, p=path: self._base_read(p, info, ""))
        job.failed.connect(lambda message, p=path: self._base_read(p, None, message))
        self._base_job = job
        job.start()
        self._sync()

    def _base_read(self, path: str, info: dict | None, error: str) -> None:
        self._base_job = None
        if path != self._base_wanted:  # the choice changed meanwhile
            self._inspect_base()
            return
        if info is not None and info.get("fused"):
            error = (f"{Path(path).name} was fused for inference and cannot be trained; "
                     "choose an unfused best.pt or last.pt")
        self._base, self._base_error = info, error.split(": ", 1)[-1] if error else ""
        if info is not None and not error:
            self.image_size.setValue(int(info["image_size"]))
            index = self.student.findData(info["variant"])
            if index >= 0:
                self.student.setCurrentIndex(index)
        self._sync()

    def _describe_base(self) -> None:
        if self._base_error:
            self.base_pill.set("cannot fine-tune", "fail")
            self.base_info.setText(self._base_error)
            return
        info = self._base
        if info is None:
            return
        parts = [f"<b>{info['variant']}</b>", f"{len(info['class_names'])} classes",
                 f"{info['image_size']} px"]
        if info.get("epoch"):
            parts.append(f"trained {info['epoch']} epochs")
        if info.get("metric") is not None:
            parts.append(f"best mAP50:95 {info['metric']:.4f}")
        text = " · ".join(parts)
        choice = self.state.dataset
        if choice is not None and choice.class_names:
            if list(choice.class_names) == list(info["class_names"]):
                text += "<br>Same classes as the dataset: the whole model keeps its training."
            else:
                text += (f"<br>The dataset has different classes ({len(choice.class_names)} "
                         f"vs {len(info['class_names'])}): a new classification head is "
                         "built; backbone, neck and box weights are kept.")
        self.base_pill.set("ready", "ok")
        self.base_info.setText(text)

    def shutdown(self) -> None:
        """Let a checkpoint read finish before the window goes away."""
        if self._base_job is not None:
            self._base_job.wait(30_000)

    def fine_tune_finished(self) -> None:
        """Switch to fine-tune mode with the run that just finished."""
        self.done_banner.setVisible(False)
        self.fine_tune_checkpoint(self._done_checkpoint)

    def fine_tune_checkpoint(self, path: str) -> None:
        """Switch to fine-tune mode with ``path`` as the model to fine-tune."""
        self.base_picker.refresh()
        if path:
            self.base_picker.set_path(path)
        self.mode.set(FINE_TUNE)
        self._mode_changed(FINE_TUNE)

    def validate_finished(self) -> None:
        if self._done_checkpoint:
            self.state.focus_checkpoint(self._done_checkpoint)
        self.navigate.emit("Validate & Predict")

    def _update_effective(self) -> None:
        self.effective.setText(f"effective batch {self.batch.value() * self.accum.value()}")

    def _preset_changed(self, option: str) -> None:
        custom = option == "Custom"
        self.epochs.setEnabled(custom)
        if not custom:
            self.epochs.setValue(int(option))

    def _student_changed(self, *_: object) -> None:
        self._fill_run_name()
        name = self.student.currentData()
        try:
            item = catalog.student(name)
        except KeyError:
            return
        self.distill_soft.setEnabled(item.dense)
        self.distill_box.setEnabled(item.task == "detect")
        notes = []
        if not item.dense:
            notes.append("soft-logit distillation needs a dense-head (lofop) student")
        if item.task != "detect":
            notes.append(f"box distillation adds detection targets only; {name} is a "
                         f"{item.task} model")
        self.teacher_note.setText("; ".join(notes).capitalize() + ("." if notes else ""))

    def _teacher_changed(self, *_: object) -> None:
        name = self.teacher.currentData()
        if not name:
            self.teacher_source.setText("")
            return
        card = catalog.teacher_card(name)
        self.teacher_source.setText(f"Licence: {card.license} · weights: {card.url}")

    def _teacher_toggled(self, on: bool) -> None:
        for widget in (self.teacher, self.teacher_conf, self.distill_weight):
            widget.setEnabled(on)
        if on:
            self._student_changed()

    # -- config -------------------------------------------------------------------

    def config(self) -> TrainingConfig:
        base = None
        if self.fine_tuning:
            if self._base is None or self._base_error:
                raise ValueError(self._base_error or "choose a trained checkpoint to fine-tune")
            base = self._base
        name = base["variant"] if base else self.student.currentData()
        item = catalog.student(name)
        self._fill_run_name()  # the date may have changed since it was filled in
        run_name = self.run_name.text().strip() or self.suggested_run_name()
        if not naming.is_run_name(run_name):
            raise ValueError(f"run name {run_name!r} does not follow <variant>-DD-MM-YYYY "
                             f"(for example {self.suggested_run_name()})")
        if (self.state.runs_root / run_name).exists():
            raise ValueError(f"run {run_name} already exists; a new run never overwrites one")
        choice = self.state.dataset
        teacher = self.teacher.currentData() if self.use_teacher.isChecked() else None
        if teacher is not None and not catalog.teacher_allowed(teacher)[0]:
            raise ValueError(catalog.teacher_allowed(teacher)[1])
        card = catalog.teacher_card(teacher) if teacher is not None else None
        return TrainingConfig(
            student=name, data=choice.data, class_names=list(choice.class_names),
            run_dir=str(self.state.runs_root / run_name), epochs=self.epochs.value(),
            image_size=self.image_size.value(), batch_size=self.batch.value(),
            grad_accum_steps=self.accum.value(), lr=self.lr.value(),
            amp=self.amp.isChecked(), workers=self.workers.value(),
            strong_augment=self.strong.isChecked(),
            close_mosaic_epochs=self.close_mosaic.value(),
            patience=self.patience.value() or None, teacher=teacher,
            teacher_license=card.license if card else None,
            teacher_source=card.url if card else None,
            teacher_conf=self.teacher_conf.value(),
            distill_box=self.distill_box.isChecked() and item.task == "detect",
            distill_soft=self.distill_soft.isChecked() and item.dense,
            distill_weight=self.distill_weight.value(),
            base_checkpoint=base["path"] if base else None,
            freeze_backbone=bool(base) and self.freeze.isChecked(),
        )

    # -- actions ------------------------------------------------------------------

    def _gate(self) -> bool:
        """Re-probe the GPU right before a job; refuse without CUDA."""
        self.state.refresh_gpu()
        if not self.state.gpu.cuda:
            self.log.add("refused: no CUDA GPU (training never runs on the CPU)")
            return False
        return True

    def start(self) -> None:
        if not self._gate() or self.state.dataset is None:
            return
        try:
            config = self.config()
            self.session.start(config)
        except gpu.CudaRequiredError as error:
            self.log.add(f"refused: {error}")
            self._sync()
            return
        except Exception as error:  # noqa: BLE001 - shown to the user
            self.log.add(f"could not start: {error}")
            return
        self.state.begin_run(config.run_dir, config.epochs, resume=False)
        self.done_banner.setVisible(False)
        if config.base_checkpoint:
            self.log.add(f"fine-tuning {Path(config.base_checkpoint).parent.name}/"
                         f"{Path(config.base_checkpoint).name} -> {config.run_dir}"
                         + (" (backbone frozen)" if config.freeze_backbone else ""))
        else:
            self.log.add(f"started {config.student} -> {config.run_dir}")
        self._running_ui()
        self.navigate.emit("Live Dashboard")

    def resume(self) -> None:
        run_dir = self.resume_combo.currentData()
        if not run_dir or not self._gate():
            return
        try:
            config = TrainingConfig.load(run_dir)
            self.session.start(config, resume=True)
        except Exception as error:  # noqa: BLE001 - shown to the user
            self.log.add(f"could not resume: {error}")
            self._sync()
            return
        self.state.begin_run(config.run_dir, config.epochs, resume=True)
        self.done_banner.setVisible(False)
        self.log.add(f"resuming {Path(run_dir).name} from last.pt")
        self._running_ui()

    def pause(self, immediate: bool) -> None:
        self.session.pause(immediate=immediate)
        self.status_pill.set("pausing…", "warn")
        self.log.add("pausing after this step…" if immediate else "pausing after this epoch…")
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(not immediate)

    def _running_ui(self) -> None:
        self.status_pill.set("training", "info")
        self.progress.setValue(int(self.state.telemetry.progress() * 1000))
        self._sync()

    # -- session signals -------------------------------------------------------------

    def _status(self, message: str) -> None:
        self.log.add(message)

    def _batch(self, payload: dict) -> None:
        telemetry = self.state.telemetry
        self.progress.setValue(int(telemetry.progress() * 1000))
        eta = format_duration(telemetry.eta_seconds())
        self.progress_label.setText(
            f"epoch {int(payload['epoch']) + 1}/{telemetry.epochs} · batch "
            f"{int(payload['batch']) + 1}/{payload.get('batches', '?')} · ETA {eta}")
        now = time.monotonic()
        if now - self._last_batch_log > 10:
            self._last_batch_log = now
            loss = payload.get("losses", {}).get("total")
            if loss is not None:
                self.log.add(f"epoch {int(payload['epoch']) + 1} batch "
                             f"{int(payload['batch']) + 1}: loss {loss:.4f}")

    def _epoch(self, payload: dict) -> None:
        metrics = payload.get("metrics") or {}
        text = f"epoch {int(payload['epoch']) + 1} done · loss {payload.get('loss', 0):.4f}"
        if metrics:
            text += (f" · mAP50:95 {metrics.get('map50_95', 0):.4f} · "
                     f"mAP50 {metrics.get('map50', 0):.4f}")
        self.log.add(text)

    def _stopped(self, payload: dict) -> None:
        self.log.add(f"paused at epoch {int(payload.get('epoch', 0)) + 1}, "
                     f"batch {payload.get('next_batch', 0)}; last.pt holds everything "
                     "needed to resume")

    def _finished(self, result: object) -> None:
        stopped = isinstance(result, dict) and result.get("stopped")
        self.status_pill.set("paused" if stopped else "finished", "warn" if stopped else "ok")
        if not stopped:
            self.progress.setValue(1000)
            self.log.add("training finished")
            self._show_done(result)
        self.refresh()

    def _show_done(self, result: object) -> None:
        run_dir = Path(result.get("run_dir", "")) if isinstance(result, dict) else None
        if run_dir is None and self.session.config is not None:
            run_dir = Path(self.session.config.run_dir)
        checkpoint = next((run_dir / name for name in ("best.pt", "last.pt")
                           if run_dir is not None and (run_dir / name).is_file()), None)
        if checkpoint is None:
            return
        self._done_checkpoint = str(checkpoint)
        metrics = result.get("metrics") if isinstance(result, dict) else None
        score = (f" · mAP50:95 {metrics['map50_95']:.4f}"
                 if isinstance(metrics, dict) and "map50_95" in metrics else "")
        self.done_banner.set("Training finished",
                             f"{run_dir.name}/{checkpoint.name}{score}. Fine-tune it on "
                             "another dataset or with new settings, or validate it.")
        self.done_banner.setVisible(True)

    def _failed(self, message: str) -> None:
        self.status_pill.set("failed", "fail")
        self.log.add(f"training failed: {message}")
        self.refresh()
