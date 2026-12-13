"""Datasets: download hub datasets, load local folders, check their health, preview."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QListWidget, QListWidgetItem

from lmg import catalog
from lmg.charts.live import BarChart
from lmg.state import DatasetChoice
from lmg.ui.components import (
    Banner,
    Card,
    Page,
    Pill,
    Segmented,
    StatStrip,
    button,
    field,
    hbox,
    label,
)
from lmg.ui.pages.common import (
    Forwarding,
    ImageView,
    LogView,
    PathField,
    class_names,
    custom_spec,
    load_split,
)
from lmg.workers.jobs import Job

FORMATS = {"COCO": "coco", "YOLO": "yolo", "VOC": "voc"}


def check_dataset(data: Any, progress) -> dict[str, Any]:
    """Load every split, validate it and count it (runs on a worker thread)."""
    from lofop.data import compute_stats, validate_dataset

    result: dict[str, Any] = {"splits": {}}
    for split in ("train", "val"):
        try:
            dataset = load_split(data, split)
        except KeyError:
            continue
        progress(f"{split}: {len(dataset.samples)} images, validating…")
        report = validate_dataset(dataset)
        stats = compute_stats(dataset)
        result["splits"][split] = {"report": report, "stats": stats}
        result.setdefault("class_names", class_names(dataset))
    if "train" not in result["splits"]:
        raise ValueError("the dataset has no train split")
    return result


def download(name: str, progress) -> Any:
    """``lofop.data.download_dataset`` with its log streamed as progress."""
    from lofop.data import download_dataset

    with Forwarding("lofop.data", progress):
        return download_dataset(name)


class HubTile(Card):
    def __init__(self, name: str, title: str, size_gb: float) -> None:
        self.status = Pill("not downloaded", "grey")
        super().__init__(name, right=self.status)
        self.name = name
        self.body.addWidget(label(title, "Small", wrap=True))
        self.body.addWidget(label(f"{size_gb:g} GB download", "Faint"))
        self.download = button("Download", "Primary")
        self.use = button("Use", "Accept")
        self.body.addLayout(hbox(self.download, self.use, None))

    def set_prepared(self, prepared: bool) -> None:
        self.status.set("ready" if prepared else "not downloaded", "ok" if prepared else "grey")
        self.download.setText("Re-check" if prepared else "Download")
        self.use.setEnabled(prepared)


class DatasetsPage(Page):
    navigate = Signal(str)

    def __init__(self, state) -> None:
        super().__init__("Datasets", "Download a hub dataset or load your own, check its "
                                     "health, preview a training batch.")
        self.state = state
        self.job: Job | None = None
        self.pending: tuple[str, Any] | None = None

        # hub
        hub = Card("Dataset hub", "COCO-format on disk, resumable downloads")
        grid = QGridLayout()
        grid.setSpacing(10)
        self.tiles: dict[str, HubTile] = {}
        for index, (name, title, size) in enumerate(catalog.hub_datasets()):
            tile = HubTile(name, title, size)
            tile.download.clicked.connect(lambda _=False, n=name: self.download(n))
            tile.use.clicked.connect(lambda _=False, n=name: self.load(n, n))
            self.tiles[name] = tile
            grid.addWidget(tile, index // 4, index % 4)
        hub.body.addLayout(grid)
        self.body.addWidget(hub)

        # custom
        custom = Card("Your dataset", "COCO JSON, YOLO root or VOC root")
        self.format = Segmented(list(FORMATS), "COCO")
        self.format.changed.connect(self._format_changed)
        self.train_path = PathField("train: annotations JSON (COCO) or dataset root")
        self.val_path = PathField("val (optional)")
        self.image_root = PathField("image folder (COCO)", mode="dir")
        self.load_button = button("Load && check", "Primary", self.load_custom)
        custom.body.addLayout(hbox(field("Format", self.format), None))
        custom.body.addLayout(field("Train split", self.train_path))
        custom.body.addLayout(field("Val split", self.val_path))
        custom.body.addLayout(field("Image root", self.image_root))
        custom.body.addLayout(hbox(None, self.load_button))
        self.body.addWidget(custom)

        # health
        self.health = Card("Health", "load a dataset to check it")
        self.stats = StatStrip([("Images", "—", "train"), ("Boxes", "—", "train"),
                                ("Classes", "—", ""), ("Empty images", "—", ""),
                                ("Val images", "—", "")])
        self.verdict = Banner("info", "No dataset checked yet",
                              "Errors stop training; warnings are worth a look.")
        self.issues = QListWidget()
        self.issues.setMaximumHeight(150)
        self.issues.setVisible(False)
        self.distribution = BarChart("Boxes per class (train)", height=700)
        self.use_button = button("Use for training", "Accept", self.use_for_training)
        self.use_button.setEnabled(False)
        self.health.body.addWidget(self.stats)
        self.health.body.addWidget(self.verdict)
        self.health.body.addWidget(self.issues)
        self.health.body.addWidget(self.distribution)
        self.health.body.addLayout(hbox(None, self.use_button))
        self.body.addWidget(self.health)

        # preview + log
        preview = Card("Training batch preview", "augmented, with its targets")
        self.preview_strong = QCheckBox("Strong augmentation (mosaic)")
        self.preview_strong.setChecked(True)
        self.preview_button = button("Render preview", "", self.render_preview)
        self.preview_button.setEnabled(False)
        self.preview = ImageView("No preview yet", min_height=320)
        preview.body.addLayout(hbox(self.preview_strong, None, self.preview_button))
        preview.body.addWidget(self.preview)
        self.body.addWidget(preview)
        log = Card("Activity")
        self.log = LogView(120)
        log.body.addWidget(self.log)
        self.body.addWidget(log)
        self.checked: dict[str, Any] | None = None
        self.refresh()

    # -- hub ----------------------------------------------------------------------

    def refresh(self) -> None:
        try:
            from lofop.data import prepared_dataset
        except ImportError:
            return
        for name, tile in self.tiles.items():
            try:
                tile.set_prepared(prepared_dataset(name) is not None)
            except Exception:  # noqa: BLE001 - an unreadable record reads as "not ready"
                tile.set_prepared(False)

    def _busy(self) -> bool:
        if self.job is not None and self.job.running:
            self.log.add("another dataset job is still running")
            return True
        return False

    def _run(self, fn, done, what: str) -> None:
        self.job = Job(fn, self)
        self.job.progress.connect(self.log.add)
        self.job.finished.connect(done)
        self.job.failed.connect(lambda message: self._failed(what, message))
        self.log.add(f"{what}…")
        self.job.start()

    def _failed(self, what: str, message: str) -> None:
        self.log.add(f"{what} failed: {message}")
        self.verdict.setObjectName("ErrorBanner")
        self.verdict.style().polish(self.verdict)
        self.verdict.set(f"{what} failed", message)

    def download(self, name: str) -> None:
        if self._busy():
            return
        self.tiles[name].status.set("downloading…", "info")

        def done(prepared: Any) -> None:
            self.log.add(f"{name} is ready")
            self.refresh()
            self.load(name, name)

        self._run(lambda progress: download(name, progress), done, f"downloading {name}")

    # -- check --------------------------------------------------------------------

    def _format_changed(self, option: str) -> None:
        self.image_root.setEnabled(FORMATS[option] == "coco")

    def load_custom(self) -> None:
        train = self.train_path.text()
        if not train:
            self.log.add("choose the train split first")
            return
        fmt = FORMATS[self.format.value]
        spec = custom_spec(fmt, train, self.val_path.text(), self.image_root.text())
        self.load(Path(train).stem if fmt == "coco" else Path(train).name, spec)

    def load(self, title: str, data: Any) -> None:
        if self._busy():
            return
        self.pending = (title, data)
        self.use_button.setEnabled(False)
        self.preview_button.setEnabled(False)
        self._run(lambda progress: check_dataset(data, progress), self._checked,
                  f"checking {title}")

    def _checked(self, result: dict[str, Any]) -> None:
        self.checked = result
        title, _ = self.pending
        train = result["splits"]["train"]
        stats, report = train["stats"], train["report"]
        val = result["splits"].get("val")
        self.health.set_caption(title)
        self.stats.set(0, f"{stats.num_images:,}")
        self.stats.set(1, f"{stats.num_annotations:,}",
                       f"{stats.boxes_per_image_mean:.1f} per image")
        self.stats.set(2, str(stats.num_categories))
        self.stats.set(3, f"{stats.images_without_annotations:,}")
        self.stats.set(4, f"{val['stats'].num_images:,}" if val else "none",
                       "" if val else "train only: no validation metrics")
        self.issues.clear()
        errors = warnings = 0
        for split, entry in result["splits"].items():
            for issue in entry["report"].issues:
                severity = str(getattr(issue.severity, "value", issue.severity)).lower()
                errors += severity == "error"
                warnings += severity == "warning"
                item = QListWidgetItem(f"[{split}] {severity}: {issue.message}")
                self.issues.addItem(item)
        if errors:
            kind, head = "ErrorBanner", f"{errors} error(s), {warnings} warning(s)"
            text = "Fix the errors before training; LOFOP refuses invalid datasets."
        else:
            kind = "OkBanner" if not warnings else "InfoBanner"
            head = "Healthy" if not warnings else f"Usable, {warnings} warning(s)"
            text = report.summary().splitlines()[0] if report.summary() else ""
        self.verdict.setObjectName(kind)
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)
        self.verdict.set(head, text)
        per_class = sorted(stats.per_category.items(), key=lambda kv: kv[1], reverse=True)
        self.distribution.set_items([(name, float(count)) for name, count in per_class[:40]],
                                    scores=False)
        self.issues.setVisible(self.issues.count() > 0)
        self.use_button.setEnabled(not errors)
        self.preview_button.setEnabled(not errors)
        self.log.add(f"{title}: {stats.num_images} images, {errors} errors, "
                     f"{warnings} warnings")

    def use_for_training(self) -> None:
        if self.checked is None or self.pending is None:
            return
        title, data = self.pending
        stats = self.checked["splits"]["train"]["stats"]
        self.state.set_dataset(DatasetChoice(
            label=title, data=data, class_names=list(self.checked["class_names"]),
            num_images=stats.num_images, has_val="val" in self.checked["splits"]))
        self.log.add(f"{title} selected for training")
        self.navigate.emit("Train & Distill")

    # -- preview ------------------------------------------------------------------

    def render_preview(self) -> None:
        if self.pending is None or self._busy():
            return
        _, data = self.pending
        names = list(self.checked["class_names"]) if self.checked else []
        out = self.state.home / "previews" / "batch_preview.png"
        strong = self.preview_strong.isChecked()

        def work(progress) -> Path:
            from lofop import LOFOP

            # Rendering a batch runs no network: the CPU is fine and leaves the GPU free.
            model = LOFOP("lofop-n", device="cpu", class_names=names or None)
            return model.preview_batch(data=data, output_path=out, strong_augment=strong)

        def done(path: Path) -> None:
            from PySide6.QtGui import QPixmap

            self.preview.show_pixmap(QPixmap(str(path)))
            self.log.add(f"preview written to {path}")

        self._run(work, done, "rendering a batch preview")


__all__ = ["DatasetsPage", "check_dataset"]
