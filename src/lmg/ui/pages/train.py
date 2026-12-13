"""Train & Distill: a CUDA-only training studio with an optional teacher."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLineEdit,
    QProgressBar,
    QSpinBox,
)

from lmg import catalog, gpu
from lmg.telemetry import format_duration
from lmg.ui.components import Banner, Card, Page, Pill, Segmented, button, field, hbox, label
from lmg.ui.pages.common import LogView
from lmg.workers.training import TrainingConfig, resumable

#: rfdetr variants the teacher menu never offers (not Apache-2.0).
BLOCKED_TEACHERS = ("rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-2xl")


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
        data.body.addLayout(hbox(self.data_label, None,
                                 button("Choose…", "", lambda: self.navigate.emit("Datasets"))))
        self.body.addWidget(data)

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
        teacher.body.addWidget(label(
            "The teacher runs on CUDA in FP16 under no_grad. Not offered (not Apache-2.0): "
            + ", ".join(BLOCKED_TEACHERS) + ".", "Faint", wrap=True))
        self.use_teacher.toggled.connect(self._teacher_toggled)
        if not allowed:
            self.use_teacher.setEnabled(False)
            self.teacher_note.setText("No Apache-2.0 teacher adapter is available in this "
                                      "LOFOP install.")
        self.body.addWidget(teacher)

        # run
        run = Card("Run", right=self._status_pill())
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("run name (default: variant-date-time)")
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
        self.log = LogView(160)
        run.body.addLayout(hbox(field("Run name", self.run_name), None,
                                field("Resume a paused run", self.resume_combo)))
        run.body.addLayout(hbox(self.start_button, self.pause_button, self.stop_button, None,
                                self.resume_button))
        run.body.addLayout(hbox(self.progress, self.progress_label))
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
        state.gpu_changed.connect(lambda _: self._sync())
        state.dataset_changed.connect(lambda _: self._sync())
        self._last_batch_log = 0.0
        self._update_effective()
        self._teacher_toggled(False)
        self._student_changed()
        self.refresh()

    def _status_pill(self) -> Pill:
        self.status_pill = Pill("idle", "grey")
        return self.status_pill

    # -- state ------------------------------------------------------------------

    def refresh(self) -> None:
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
        ready = status.cuda and choice is not None and not running
        self.start_button.setEnabled(ready)
        self.start_button.setToolTip("" if status.cuda else "Disabled: no CUDA GPU")
        self.resume_button.setEnabled(status.cuda and not running
                                      and self.resume_combo.count() > 0)
        self.pause_button.setEnabled(running)
        self.stop_button.setEnabled(running)

    def _update_effective(self) -> None:
        self.effective.setText(f"effective batch {self.batch.value() * self.accum.value()}")

    def _preset_changed(self, option: str) -> None:
        custom = option == "Custom"
        self.epochs.setEnabled(custom)
        if not custom:
            self.epochs.setValue(int(option))

    def _student_changed(self, *_: object) -> None:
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

    def _teacher_toggled(self, on: bool) -> None:
        for widget in (self.teacher, self.teacher_conf, self.distill_weight):
            widget.setEnabled(on)
        if on:
            self._student_changed()

    # -- config -------------------------------------------------------------------

    def config(self) -> TrainingConfig:
        name = self.student.currentData()
        item = catalog.student(name)
        run_name = self.run_name.text() or f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        choice = self.state.dataset
        teacher = self.teacher.currentData() if self.use_teacher.isChecked() else None
        if teacher is not None and not catalog.teacher_allowed(teacher)[0]:
            raise ValueError(catalog.teacher_allowed(teacher)[1])
        return TrainingConfig(
            student=name, data=choice.data, class_names=list(choice.class_names),
            run_dir=str(self.state.runs_root / run_name), epochs=self.epochs.value(),
            image_size=self.image_size.value(), batch_size=self.batch.value(),
            grad_accum_steps=self.accum.value(), lr=self.lr.value(),
            amp=self.amp.isChecked(), workers=self.workers.value(),
            strong_augment=self.strong.isChecked(),
            close_mosaic_epochs=self.close_mosaic.value(),
            patience=self.patience.value() or None, teacher=teacher,
            teacher_conf=self.teacher_conf.value(),
            distill_box=self.distill_box.isChecked() and item.task == "detect",
            distill_soft=self.distill_soft.isChecked() and item.dense,
            distill_weight=self.distill_weight.value(),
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
        self.refresh()

    def _failed(self, message: str) -> None:
        self.status_pill.set("failed", "fail")
        self.log.add(f"training failed: {message}")
        self.refresh()
