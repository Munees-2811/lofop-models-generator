"""Datasets: download hub datasets, load local folders, check their health, preview."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QListWidget, QListWidgetItem, QProgressBar

from lmg import catalog, tasks
from lmg.charts.live import BarChart
from lmg.state import DatasetChoice
from lmg.telemetry import format_duration
from lmg.ui.components import (
    Banner,
    Card,
    Page,
    Pill,
    Segmented,
    StatStrip,
    TaskBar,
    button,
    field,
    hbox,
    label,
)
from lmg.ui.pages.common import ImageView, LogView, PathField, custom_spec
from lmg.workers.process import ProcessJob

FORMATS = {"COCO": "coco", "YOLO": "yolo", "VOC": "voc"}

# Kept importable from here, as in 0.1.
check_dataset = tasks.check_dataset

_PHASES = {"starting": "connecting…", "extracting": "extracting", "preparing":
           "preparing annotations…", "done": "finishing…"}


class Rate:
    """Smoothed bytes per second from (time, bytes) samples."""

    def __init__(self) -> None:
        self.last: tuple[float, int] | None = None
        self.value: float | None = None

    def add(self, done: int, now: float | None = None) -> float | None:
        now = time.monotonic() if now is None else now
        if self.last is not None and now - self.last[0] >= 0.5:
            sample = max(done - self.last[1], 0) / (now - self.last[0])
            self.value = sample if self.value is None else 0.8 * self.value + 0.2 * sample
            self.last = (now, done)
        elif self.last is None:
            self.last = (now, done)
        return self.value


def describe_download(info: dict[str, Any], rate: float | None) -> tuple[float | None, str, str]:
    """``(fraction or None, pill text, detail text)`` for one progress report."""
    phase = info.get("phase", "download")
    done, total = int(info.get("done_bytes", 0)), max(int(info.get("all_bytes", 1)), 1)
    fraction = min(done / total, 1.0)
    where = f"file {info.get('index', 1)} of {info.get('files', 1)}"
    name = Path(str(info.get("file", ""))).name
    if phase == "extracting":
        return None, "extracting…", f"{where} · extracting {name}…"
    if phase != "download":
        return None, _PHASES.get(phase, phase), _PHASES.get(phase, phase)
    current = (f"{name} {tasks.human_bytes(info.get('received', 0))} / "
               f"{tasks.human_bytes(info.get('total', 0))}" if name else "")
    overall = f"{tasks.human_bytes(done)} of {tasks.human_bytes(total)}"
    speed = ""
    if rate:
        speed = f" · {tasks.human_bytes(rate)}/s · {format_duration((total - done) / rate)} left"
    return fraction, f"downloading {fraction * 100:.0f}%", f"{overall}{speed}\n{where} · {current}"


def download_size(name: str, size_gb: float) -> str:
    """The download size in the units the progress text uses (from the file list)."""
    try:
        from lofop.data import DATASETS

        total = sum(tasks.parse_size(item.size) for item in DATASETS[name].files)
    except Exception:  # noqa: BLE001 - fall back to the hub's own figure
        total = 0
    return tasks.human_bytes(total) if total else f"{size_gb:g} GB"


#: Up to this share of all boxes, flat (zero-area) boxes do not block training:
#: COCO 2017 itself has two. Training never matches a box without area.
FLAT_BOX_TOLERANCE = 0.001


def _severity(issue: Any) -> str:
    return str(getattr(issue.severity, "value", issue.severity)).lower()


def _is_flat_box(issue: Any) -> bool:
    return "degenerate" in str(issue.message)


def classify_issues(issues: list[Any], boxes: int) -> tuple[int, int, int]:
    """``(blocking errors, warnings, tolerated flat boxes)`` of validation issues.

    A few flat boxes (at most :data:`FLAT_BOX_TOLERANCE` of all boxes) count
    as warnings; every other error blocks training.
    """
    errors = [issue for issue in issues if _severity(issue) == "error"]
    warnings = sum(_severity(issue) == "warning" for issue in issues)
    flat = [issue for issue in errors if _is_flat_box(issue)]
    if flat and len(flat) <= max(1, boxes) * FLAT_BOX_TOLERANCE:
        return len(errors) - len(flat), warnings + len(flat), len(flat)
    return len(errors), warnings, 0


class HubTile(Card):
    def __init__(self, name: str, title: str, size_gb: float) -> None:
        self.status = Pill("not downloaded", "grey")
        super().__init__(name, right=self.status)
        self.name = name
        self.body.addWidget(label(title, "Small", wrap=True))
        self.size_label = label(f"{download_size(name, size_gb)} download", "Faint")
        self.body.addWidget(self.size_label)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.detail = label("", "Note", wrap=True)
        self.download = button("Download", "Primary")
        self.use = button("Use", "Accept")
        self.cancel = button("Cancel", "Danger")
        self.body.addWidget(self.bar)
        self.body.addWidget(self.detail)
        self.body.addLayout(hbox(self.download, self.use, self.cancel, None))
        self.body.addStretch(1)  # tiles in a row align to the top while one grows
        self.rate = Rate()
        self.prepared = False
        self._idle()

    def _idle(self) -> None:
        self.bar.setVisible(False)
        self.cancel.setVisible(False)
        self.download.setVisible(True)
        self.use.setVisible(True)

    def set_prepared(self, prepared: bool) -> None:
        self.prepared = prepared
        self.status.set("ready" if prepared else "not downloaded", "ok" if prepared else "grey")
        self.download.setText("Re-check" if prepared else "Download")
        self.use.setEnabled(prepared)

    def started(self) -> None:
        self.rate = Rate()
        self.status.set("starting…", "info")
        self.bar.setRange(0, 0)
        self.bar.setVisible(True)
        self.detail.setText("starting the download worker…")
        self.download.setVisible(False)
        self.use.setVisible(False)
        self.cancel.setVisible(True)
        self.cancel.setEnabled(True)

    def show_progress(self, info: dict[str, Any]) -> None:
        rate = self.rate.add(int(info.get("done_bytes", 0))) \
            if info.get("phase") == "download" else self.rate.value
        fraction, pill, detail = describe_download(info, rate)
        if fraction is None:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(fraction * 1000))
        self.status.set(pill, "info")
        self.detail.setText(detail)

    def stopped(self, text: str, *, resumable: bool) -> None:
        self._idle()
        self.set_prepared(self.prepared)
        if resumable and not self.prepared:
            self.status.set("paused", "warn")
            self.download.setText("Resume download")
        self.detail.setText(text)


class DatasetsPage(Page):
    navigate = Signal(str)

    def __init__(self, state) -> None:
        super().__init__("Datasets", "Download a hub dataset or load your own, check its "
                                     "health, preview a training batch.")
        self.state = state
        self.job: ProcessJob | None = None          # check or preview
        self.download_job: ProcessJob | None = None
        self.download_name: str | None = None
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
            tile.cancel.clicked.connect(self.cancel_download)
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
        self.check_bar = TaskBar()
        self.check_bar.cancel_requested.connect(self.cancel_job)
        self.stats = StatStrip([("Images", "—", "train"), ("Boxes", "—", "train"),
                                ("Classes", "—", ""), ("Empty images", "—", ""),
                                ("Val images", "—", "")])
        self.verdict = Banner("info", "No dataset checked yet",
                              "Errors stop training; warnings are worth a look.")
        self.issues = QListWidget()
        self.issues.setMaximumHeight(150)
        self.issues.setVisible(False)
        # every class, as tall as it needs: the page scrolls through it
        self.distribution = BarChart("Boxes per class (train)", height=None)
        self.distribution.setVisible(False)
        self.use_button = button("Use for training", "Accept", self.use_for_training)
        self.use_button.setEnabled(False)
        self.health.body.addWidget(self.check_bar)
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
        self.preview_bar = TaskBar()
        self.preview_bar.cancel_requested.connect(self.cancel_job)
        self.preview = ImageView("No preview yet", min_height=320)
        preview.body.addLayout(hbox(self.preview_strong, None, self.preview_button))
        preview.body.addWidget(self.preview_bar)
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
            from lofop.data.hub import prepared_dataset
        except ImportError:
            return
        for name, tile in self.tiles.items():
            if name == self.download_name:
                continue
            try:
                tile.set_prepared(prepared_dataset(name) is not None)
            except Exception:  # noqa: BLE001 - an unreadable record reads as "not ready"
                tile.set_prepared(False)
        self._sync_tiles()

    def _sync_tiles(self) -> None:
        downloading = self.download_job is not None and self.download_job.running
        for name, tile in self.tiles.items():
            if name != self.download_name:
                tile.download.setEnabled(not downloading)
                tile.download.setToolTip("Another download is running" if downloading else "")

    def download(self, name: str) -> None:
        if self.download_job is not None and self.download_job.running:
            self.log.add("one download at a time: wait or cancel the current one")
            return
        tile = self.tiles[name]
        self.download_name = name
        job = ProcessJob(tasks.download_dataset, name, parent=self)
        job.progress.connect(lambda info, t=tile: self._download_progress(t, info))
        job.finished.connect(lambda _: self._download_done(name))
        job.failed.connect(lambda message: self._download_stopped(name, f"failed: {message}"))
        job.cancelled.connect(lambda: self._download_stopped(
            name, "cancelled; the partial file is kept, so Resume continues from it"))
        self.download_job = job
        tile.started()
        self.log.add(f"downloading {name}…")
        job.start()
        self._sync_tiles()

    def _download_progress(self, tile: HubTile, info: Any) -> None:
        if isinstance(info, dict):
            tile.show_progress(info)
        else:
            self.log.add(str(info))

    def cancel_download(self) -> None:
        if self.download_job is not None:
            self.download_job.cancel()

    def _download_done(self, name: str) -> None:
        self.download_name = None
        self.tiles[name].stopped("downloaded and prepared", resumable=False)
        self.log.add(f"{name} is ready")
        self.refresh()
        self.load(name, name)

    def _download_stopped(self, name: str, why: str) -> None:
        self.download_name = None
        self.log.add(f"{name}: download {why}")
        self.refresh()
        self.tiles[name].stopped(f"Download {why}", resumable=True)

    # -- background jobs (check, preview) ---------------------------------------------

    def _busy(self) -> bool:
        if self.job is not None and self.job.running:
            self.log.add("wait for the current check or preview, or cancel it")
            return True
        return False

    def cancel_job(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _start(self, bar: TaskBar, what: str, fn, *args, done=None, **kwargs) -> None:
        job = ProcessJob(fn, *args, parent=self, **kwargs)
        job.progress.connect(lambda message: (self.log.add(str(message)),
                                              bar.set(None, str(message))))
        job.finished.connect(lambda result: (bar.finish(""), done(result)))
        job.failed.connect(lambda message: (bar.fail(f"{what} failed: {message}"),
                                            self._failed(what, message)))
        job.cancelled.connect(lambda: (bar.finish(f"{what} cancelled"),
                                       self.log.add(f"{what} cancelled")))
        self.job = job
        bar.start(f"{what}…")
        self.log.add(f"{what}…")
        job.start()

    def _failed(self, what: str, message: str) -> None:
        self.log.add(f"{what} failed: {message}")
        self.verdict.setObjectName("ErrorBanner")
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)
        self.verdict.set(f"{what} failed", message)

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
        self._start(self.check_bar, f"checking {title}", tasks.check_dataset, data,
                    done=self._checked)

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
        issues = [(split, issue) for split, entry in result["splits"].items()
                  for issue in entry["report"].issues]
        boxes = sum(entry["stats"].num_annotations for entry in result["splits"].values())
        errors, warnings, flat = classify_issues([issue for _, issue in issues], boxes)
        for split, issue in issues:
            severity = _severity(issue)
            if severity == "error" and _is_flat_box(issue) and flat:
                severity = "warning (ignored in training)"
            self.issues.addItem(QListWidgetItem(f"[{split}] {severity}: {issue.message}"))
        if errors:
            kind, head = "ErrorBanner", f"{errors} error(s), {warnings} warning(s)"
            text = ("Fix the errors before training: missing images, unknown classes or "
                    "broken annotations would make training fail or learn wrong labels.")
        else:
            kind = "OkBanner" if not warnings else "InfoBanner"
            head = "Healthy" if not warnings else f"Usable, {warnings} warning(s)"
            text = report.summary().splitlines()[0] if report.summary() else ""
            if flat:
                text = (f"{flat} box(es) with zero width or height (of {boxes:,}). They have "
                        "no area, so training never matches them: safe to train.")
        self.verdict.setObjectName(kind)
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)
        self.verdict.set(head, text)
        per_class = sorted(stats.per_category.items(), key=lambda kv: kv[1], reverse=True)
        self.distribution.set_items([(name, float(count)) for name, count in per_class],
                                    scores=False)
        self.distribution.setVisible(bool(per_class))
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

        def done(path: Path) -> None:
            from PySide6.QtGui import QPixmap

            self.preview.show_pixmap(QPixmap(str(path)))
            self.log.add(f"preview written to {path}")

        self._start(self.preview_bar, "rendering a batch preview", tasks.render_preview,
                    data, names, str(out), self.preview_strong.isChecked(), done=done)


__all__ = ["DatasetsPage", "check_dataset", "describe_download"]
