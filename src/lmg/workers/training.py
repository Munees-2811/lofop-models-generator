"""The training session: LOFOP's ``train()`` on a worker thread, CUDA only.

:class:`TrainingSession` owns one run directory. :meth:`start` passes the CUDA
gate (:func:`lmg.gpu.require_cuda`; there is no CPU fallback), builds the
student with ``LOFOP(variant, device="cuda")`` and calls its ``train()`` on a
``QThread``. LOFOP's events (``train.batch_end``, ``train.epoch_end``,
``eval.end``, ``checkpoint.saved``, ``train.stopped``) are re-emitted as Qt
signals, which Qt delivers on the UI thread.

Pause is LOFOP's resumable stop: :meth:`pause` calls ``stop_training()``, the
trainer finishes the current epoch (or, "stop now", the current optimizer
step) and writes ``last.pt`` with the weights, optimizer, learning-rate
schedule, AMP scaler, EMA and position. :meth:`start` with ``resume=True``
continues from there via ``train(..., resume=True)``.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from lmg import gpu


@dataclass
class TrainingConfig:
    """Everything one run needs; saved as ``session.json`` in the run directory.

    ``data`` is what LOFOP's ``train(data=...)`` takes: a dataset-hub name
    (``"coco128"``) or a mapping with ``format``, ``train_source``,
    ``val_source`` and ``image_root``.
    """

    student: str = "lofop-n"
    data: Any = "coco128"
    class_names: list[str] = field(default_factory=list)
    run_dir: str = "runs/studio/run"
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 0.01
    amp: bool = True
    workers: int = 4
    strong_augment: bool = True
    close_mosaic_epochs: int = 10
    patience: int | None = None
    teacher: str | None = None
    #: The teacher's declared weight licence and source, as shown when it was chosen.
    teacher_license: str | None = None
    teacher_source: str | None = None
    teacher_conf: float = 0.5
    distill_box: bool = True
    distill_soft: bool = True
    distill_weight: float = 1.0
    #: Fine-tuning: start from this trained checkpoint (``best.pt``) instead of
    #: fresh weights. Its variant replaces ``student``.
    base_checkpoint: str | None = None
    #: Fine-tuning: keep the backbone's weights fixed and train neck and head.
    freeze_backbone: bool = False

    @property
    def fine_tune(self) -> bool:
        return bool(self.base_checkpoint)

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.grad_accum_steps

    def save(self) -> Path:
        path = Path(self.run_dir) / "session.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, run_dir: str | Path) -> TrainingConfig:
        data = json.loads((Path(run_dir) / "session.json").read_text(encoding="utf-8"))
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})

    def train_kwargs(self, resume: bool) -> dict[str, Any]:
        """The keyword arguments for ``Detector.train``."""
        return {
            "data": self.data, "epochs": self.epochs, "image_size": self.image_size,
            "batch_size": self.batch_size, "grad_accum_steps": self.grad_accum_steps,
            "lr": self.lr, "amp": self.amp, "workers": self.workers,
            "strong_augment": self.strong_augment,
            "close_mosaic_epochs": self.close_mosaic_epochs, "patience": self.patience,
            "checkpoint_dir": self.run_dir, "resume": resume,
        }


def resumable(run_dir: str | Path) -> bool:
    """Whether ``run_dir`` holds a run that can be resumed."""
    run = Path(run_dir)
    return (run / "last.pt").is_file() and (run / "session.json").is_file()


class _Runner(QObject):
    """Lives on the worker thread; runs one ``train()`` call."""

    batch = Signal(dict)
    epoch = Signal(dict)
    evaluated = Signal(dict)
    checkpoint = Signal(dict)
    stopped = Signal(dict)
    status = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, config: TrainingConfig, resume: bool, build_model: Any) -> None:
        super().__init__()
        self.config, self.resume, self.build_model = config, resume, build_model
        self.model: Any = None
        self.guide: Any = None
        self._stop_request: bool | None = None

    def request_stop(self, immediate: bool) -> None:
        self._stop_request = immediate
        if self.model is not None:
            self.model.stop_training(immediate=immediate)

    def run(self) -> None:
        try:
            self._run()
        except Exception as error:  # noqa: BLE001 - shown in the UI, never fatal
            traceback.print_exc()
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            if self.guide is not None:
                self.guide.detach()

    def _run(self) -> None:
        cfg = self.config
        self.status.emit("checking the GPU")
        gpu.require_cuda()
        backend = gpu.activate_native_cuda()
        if cfg.base_checkpoint:
            self.status.emit(f"loading {Path(cfg.base_checkpoint).name} to fine-tune on CUDA "
                             f"(ops: {backend})")
        else:
            self.status.emit(f"building {cfg.student} on CUDA (ops: {backend})")
        model = self.build_model(cfg)
        self.model = model
        for topic, signal in (("train.batch_end", self.batch), ("train.epoch_end", self.epoch),
                              ("eval.end", self.evaluated),
                              ("checkpoint.saved", self.checkpoint),
                              ("train.stopped", self.stopped)):
            model.add_callback(topic, lambda event, s=signal: s.emit(dict(event.payload)))
        kwargs = cfg.train_kwargs(self.resume)
        if cfg.teacher:
            from lmg.distill import TeacherGuide

            self.status.emit(f"loading teacher {cfg.teacher} on CUDA (FP16)")
            try:
                self.guide = TeacherGuide(
                    cfg.teacher, list(model.class_names), device="cuda", conf=cfg.teacher_conf,
                    box=cfg.distill_box, soft=cfg.distill_soft, soft_weight=cfg.distill_weight,
                )
            except ImportError as error:
                raise RuntimeError(teacher_import_help(cfg.teacher, error)) from error
            self.guide.attach(model.model)
            kwargs.update(target_hook=self.guide.target_hook, loss_hook=self.guide.loss_hook)
        if self._stop_request is not None:  # paused before training began
            self.finished.emit({"metrics": None, "stopped": True, "run_dir": cfg.run_dir})
            return
        self.status.emit("resuming" if self.resume else "training")
        metrics = model.train(**kwargs)
        trainer = model.trainer
        self.finished.emit({"metrics": metrics, "stopped": bool(trainer and trainer.stopped),
                            "run_dir": cfg.run_dir})


def teacher_import_help(teacher: str, error: BaseException) -> str:
    """A fix-it message for a teacher whose libraries cannot load."""
    import torch

    text = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    if "PyTorch" in str(error):
        return (f"the teacher {teacher} cannot load with PyTorch {torch.__version__}: {text} "
                "Upgrade PyTorch (CUDA build) in this environment, then restart the app: "
                "pip install --upgrade torch torchvision --index-url "
                "https://download.pytorch.org/whl/cu126  - or train without the teacher.")
    return (f"the teacher {teacher} cannot load: {text} "
            "Reinstall its libraries (pip install --upgrade lofop) or train without the teacher.")


def build_student(config: TrainingConfig) -> Any:
    """``LOFOP(student, device="cuda")`` sized for the dataset's classes.

    For fine-tuning (``base_checkpoint``) the trained model is loaded instead.
    When the dataset's classes differ from the checkpoint's, a model with a
    new head for the dataset's classes is built and every weight whose shape
    still fits (backbone, neck, most of the head) is copied over.
    """
    from lofop import LOFOP

    names = list(config.class_names)
    if config.base_checkpoint:
        model = fine_tune_model(config.base_checkpoint, names, config.image_size, "cuda")
    else:
        kwargs: dict[str, Any] = {"device": "cuda", "image_size": config.image_size}
        if names:
            kwargs["class_names"] = names
        model = LOFOP(config.student, **kwargs)
    if config.freeze_backbone:
        freeze_backbone(model)
    return model


def fine_tune_model(checkpoint: str | Path, class_names: list[str], image_size: int,
                    device: str) -> Any:
    """The trained model of ``checkpoint``, ready to train on ``class_names``."""
    from lofop import LOFOP

    base = LOFOP(str(checkpoint), device=device, image_size=image_size)
    if getattr(base, "fused", False):
        raise ValueError(f"{Path(checkpoint).name} was fused for inference and cannot be "
                         "trained; fine-tune its unfused best.pt or last.pt instead")
    if not class_names or list(base.class_names) == list(class_names):
        return base
    model = LOFOP(base.name, device=device, image_size=image_size, class_names=class_names)
    transfer_weights(base.model, model.model)
    return model


def transfer_weights(source: Any, target: Any) -> tuple[int, int]:
    """Copy every tensor whose name and shape match; returns ``(copied, total)``."""
    wanted = target.state_dict()
    fitting = {key: value for key, value in source.state_dict().items()
               if key in wanted and wanted[key].shape == value.shape}
    target.load_state_dict(fitting, strict=False)
    return len(fitting), len(wanted)


def freeze_backbone(model: Any) -> int:
    """Stop gradients in ``model.model.backbone``; returns the frozen tensor count."""
    backbone = getattr(model.model, "backbone", None)
    if backbone is None:
        raise ValueError(f"{getattr(model, 'name', 'this model')} has no separate backbone "
                         "to freeze")
    frozen = 0
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
        frozen += 1
    return frozen


class TrainingSession(QObject):
    """One run at a time, started, paused and resumed from the UI thread."""

    batch = Signal(dict)
    epoch = Signal(dict)
    evaluated = Signal(dict)
    checkpoint = Signal(dict)
    stopped = Signal(dict)
    status = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None, *, build_model: Any = build_student,
                 require_cuda: Any = None) -> None:
        super().__init__(parent)
        self.build_model = build_model
        self.require_cuda = require_cuda or gpu.require_cuda
        self.thread: QThread | None = None
        self.runner: _Runner | None = None
        self.config: TrainingConfig | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def start(self, config: TrainingConfig, *, resume: bool = False) -> None:
        """Start (or resume) a run. Raises :class:`lmg.gpu.CudaRequiredError` without CUDA."""
        if self.running:
            raise RuntimeError("a training run is already in progress")
        self.require_cuda()  # the UI-thread gate, before any thread starts
        if resume and not resumable(config.run_dir):
            raise FileNotFoundError(f"no resumable run in {config.run_dir}")
        config.save()
        self.config = config
        self.thread = QThread()
        self.runner = _Runner(config, resume, self.build_model)
        self.runner.moveToThread(self.thread)
        self.thread.started.connect(self.runner.run)
        for name in ("batch", "epoch", "evaluated", "checkpoint", "stopped", "status"):
            getattr(self.runner, name).connect(getattr(self, name))
        self.runner.finished.connect(self._done)
        self.runner.failed.connect(self._fail)
        self.thread.start()

    def pause(self, *, immediate: bool = False) -> None:
        """Stop resumably: after this epoch, or after this step with ``immediate``."""
        if self.runner is not None and self.running:
            self.runner.request_stop(immediate)

    def wait(self, ms: int = 120_000) -> bool:
        return self.thread.wait(ms) if self.thread is not None else True

    def _cleanup(self) -> None:
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        self.thread = None

    def _done(self, result: object) -> None:
        self._cleanup()
        self.finished.emit(result)

    def _fail(self, message: str) -> None:
        self._cleanup()
        self.failed.emit(message)
