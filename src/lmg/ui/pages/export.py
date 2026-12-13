"""Export & Publish: fuse, export to deployment formats, publish to the weights hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHeaderView,
    QLineEdit,
    QProgressBar,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
)

from lmg import catalog
from lmg.ui.components import Card, Page, button, field, hbox, label
from lmg.ui.pages.common import CheckpointPicker, Forwarding, LogView, dataset_images, load_split
from lmg.workers.jobs import Job

DEFAULT_REPO = "tedo001/LOFOPV1-WEIGHTS"


def calibration_inputs(data: Any, image_size: int, count: int = 64) -> list:
    """Letterboxed ``(1, 3, S, S)`` tensors from the dataset, for INT8 calibration."""
    from lofop.training.torch_data import letterbox_image
    from PIL import Image

    try:
        dataset = load_split(data, "val")
    except KeyError:
        dataset = load_split(data, "train")
    inputs = []
    for path in dataset_images(dataset, count):
        with Image.open(path) as image:
            tensor, _ = letterbox_image(image, image_size)
        inputs.append(tensor.unsqueeze(0))
    return inputs


def export_model(path: str, *, fmt: str, out: Path, fuse: bool, half: bool, int8: bool,
                 dynamic: bool, device: str, data: Any, progress) -> Path:
    """Load, optionally fuse, and export one checkpoint (worker thread)."""
    from lofop import LOFOP

    progress(f"loading {Path(path).name} on {device}")
    model = LOFOP(path, device=device)
    if fuse:
        progress("fusing conv + batch-norm (and re-parameterising) for inference")
        model.fuse()
    kwargs: dict[str, Any] = {"format": fmt}
    if fmt in ("tensorrt", "openvino"):
        kwargs["half"] = half
    if fmt == "tensorrt" and int8:
        if data is None:
            raise ValueError("INT8 needs calibration images: choose a dataset in Datasets")
        progress("collecting calibration images")
        kwargs.update(int8=True, calibration_inputs=calibration_inputs(data, model.image_size))
    if fmt in ("onnx", "openvino"):
        kwargs["dynamic"] = dynamic
    progress(f"exporting to {fmt}")
    with Forwarding("lofop", progress):
        written = model.export(out, **kwargs)
    progress(f"wrote {written}")
    return Path(written)


def publish(path: str, *, variant: str | None, image_size: int | None, out_dir: Path,
            repo: str, token: str, upload: bool, progress) -> dict[str, Any]:
    """Fused ``.pt`` + ``.onnx`` with SHA-256 sums, optionally uploaded (worker thread)."""
    from lofop.weights import build_release, update_manifest, upload_release

    release = build_release(path, out_dir, variant=variant or None,
                            image_size=image_size or None, fuse=True, progress=progress)
    manifest = update_manifest(release, out_dir / "weights.json", repo=repo)
    progress(f"checksums recorded in {manifest}")
    urls: list[str] = []
    if upload:
        urls = upload_release(release, repo, token=token or None, progress=progress)
    return {"release": release, "manifest": manifest, "urls": urls}


class ExportPage(Page):
    def __init__(self, state) -> None:
        super().__init__("Export & Publish", "Deployment formats, and checked releases for "
                                             "the LOFOP weights hub.")
        self.state = state
        self.job: Job | None = None

        export = Card("Export")
        self.picker = CheckpointPicker(state)
        self.fuse = QCheckBox("Fuse for inference (fuse())")
        self.fuse.setChecked(True)
        self.format = QComboBox()
        for name, title, _ in catalog.EXPORT_FORMATS:
            self.format.addItem(title, name)
        self.format.currentIndexChanged.connect(self._format_changed)
        self.half = QCheckBox("FP16")
        self.int8 = QCheckBox("INT8 (calibrated on the dataset)")
        self.dynamic = QCheckBox("Dynamic shapes")
        self.export_button = button("Export", "Primary", self.run_export)
        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 1)
        self.export_progress.setTextVisible(False)
        self.format_note = label("", "Note", wrap=True)
        export.body.addLayout(hbox(field("Checkpoint", self.picker), 1))
        export.body.addLayout(hbox(field("Format", self.format), self.fuse, self.half,
                                   self.int8, self.dynamic, None, self.export_button))
        export.body.addWidget(self.format_note)
        export.body.addWidget(self.export_progress)
        self.body.addWidget(export)

        hub = Card("Publish to the weights hub", "fused .pt + .onnx, SHA-256 checked")
        self.variant = QLineEdit()
        self.variant.setPlaceholderText("variant (read from the checkpoint when empty)")
        self.image_size = QSpinBox()
        self.image_size.setRange(0, 2048)
        self.image_size.setSingleStep(32)
        self.image_size.setSpecialValueText("from checkpoint")
        self.repo = QLineEdit(DEFAULT_REPO)
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("Hugging Face token (or $HF_TOKEN / hf auth login)")
        self.upload = QCheckBox("Upload after checking")
        self.upload.setChecked(True)
        self.publish_button = button("Build release", "Accept", self.run_publish)
        hub.body.addLayout(hbox(field("Variant", self.variant),
                                field("Image size", self.image_size),
                                field("Repository", self.repo)))
        hub.body.addLayout(hbox(field("Token", self.token), self.upload, None,
                                self.publish_button))
        hub.body.addWidget(label(
            "The release is rebuilt from the checkpoint, reloaded and compared with the "
            "model's own detections before any SHA-256 is recorded. The token is used for "
            "this upload only and never saved.", "Faint", wrap=True))
        self.files = QTableWidget(0, 2)
        self.files.setHorizontalHeaderLabels(["File", "SHA-256"])
        header = self.files.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.files.verticalHeader().setVisible(False)
        self.files.setMaximumHeight(140)
        hub.body.addWidget(self.files)
        self.body.addWidget(hub)

        log = Card("Activity")
        self.log = LogView(150)
        log.body.addWidget(self.log)
        self.body.addWidget(log)
        self._format_changed()

    def refresh(self) -> None:
        self.picker.refresh()

    def _format_changed(self, *_: object) -> None:
        fmt = self.format.currentData()
        self.half.setEnabled(fmt in ("tensorrt", "openvino"))
        self.int8.setEnabled(fmt == "tensorrt")
        self.dynamic.setEnabled(fmt in ("onnx", "openvino"))
        notes = {
            "tensorrt": "TensorRT builds an engine for this GPU (needs CUDA and tensorrt).",
            "openvino": "Needs the openvino package (pip install "
                        "'lofop-models-generator[export]').",
            "litert": "Needs ai-edge-torch (pip install 'lofop-models-generator[export]').",
        }
        self.format_note.setText(notes.get(fmt, ""))

    def _busy(self) -> bool:
        return self.job is not None and self.job.running

    def _start(self, fn, done, what: str) -> None:
        self.job = Job(fn, self)
        self.job.progress.connect(self.log.add)
        self.job.finished.connect(done)
        self.job.failed.connect(lambda message: self._failed(what, message))
        self.export_progress.setRange(0, 0)
        self.export_button.setEnabled(False)
        self.publish_button.setEnabled(False)
        self.log.add(f"{what}…")
        self.job.start()

    def _idle(self) -> None:
        self.export_progress.setRange(0, 1)
        self.export_progress.setValue(1)
        self.export_button.setEnabled(True)
        self.publish_button.setEnabled(True)

    def _failed(self, what: str, message: str) -> None:
        self._idle()
        self.export_progress.setValue(0)
        self.log.add(f"{what} failed: {message}")

    def run_export(self) -> None:
        path = self.picker.path()
        if not path or self._busy():
            return
        fmt = self.format.currentData()
        suffix = next(s for name, _, s in catalog.EXPORT_FORMATS if name == fmt)
        if fmt == "tensorrt" and not self.state.gpu.cuda:
            self.log.add("TensorRT export needs a CUDA GPU")
            return
        source = Path(path)
        tag = "-fused" if self.fuse.isChecked() else ""
        out = self.state.home / "exports" / f"{source.parent.name}-{source.stem}{tag}{suffix}"
        device = "cuda" if fmt == "tensorrt" else self.state.inference_device()
        data = self.state.dataset.data if self.state.dataset else None
        options = dict(fmt=fmt, out=out, fuse=self.fuse.isChecked(),
                       half=self.half.isChecked(), int8=self.int8.isChecked(),
                       dynamic=self.dynamic.isChecked(), device=device, data=data)

        def done(written: Path) -> None:
            self._idle()
            self.log.add(f"export done: {written}")

        self._start(lambda progress: export_model(path, progress=progress, **options), done,
                    f"exporting {source.name} to {fmt}")

    def run_publish(self) -> None:
        path = self.picker.path()
        if not path or self._busy():
            return
        source = Path(path)
        out_dir = self.state.home / "releases" / source.parent.name
        options = dict(variant=self.variant.text().strip() or None,
                       image_size=self.image_size.value() or None, out_dir=out_dir,
                       repo=self.repo.text().strip() or DEFAULT_REPO,
                       token=self.token.text().strip(), upload=self.upload.isChecked())

        def done(result: dict[str, Any]) -> None:
            self._idle()
            self.token.clear()
            self.show_release(result["release"])
            for url in result["urls"]:
                self.log.add(f"uploaded {url}")
            self.log.add(f"release ready in {out_dir}")

        self._start(lambda progress: publish(path, progress=progress, **options), done,
                    f"building a release from {source.name}")

    def show_release(self, release: Any) -> None:
        self.files.setRowCount(0)
        for name, digest in release.checksums.items():
            row = self.files.rowCount()
            self.files.insertRow(row)
            self.files.setItem(row, 0, QTableWidgetItem(name))
            self.files.setItem(row, 1, QTableWidgetItem(digest))
