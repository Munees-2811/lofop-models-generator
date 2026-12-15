"""Error analysis and hard-example mining on an evaluation's predictions.

:func:`lmg.tasks.evaluate` keeps, for every validation image, its ground truth
and the model's predictions (in original image pixels) as an
:class:`ImageRecord`. :func:`analyze` sorts those into failure modes:

* **False positive (FP)**: a prediction at or above the confidence threshold
  that overlaps no ground-truth box of its class with IoU >= the IoU
  threshold, and no box of another class either (that is a confusion).
* **False negative (FN)**: a ground-truth box no prediction of its class
  found, and no prediction of another class claimed (that is a confusion).
* **Class confusion**: a prediction that overlaps a ground-truth box with
  IoU >= the threshold but carries another class.
* **Low-confidence hit**: a true positive whose confidence lies within
  ``low_band`` above the threshold, so a slightly higher threshold loses it.

Predictions are matched greedily by confidence, each ground-truth box at most
once, as in the COCO protocol at a single IoU. :func:`export_hard_examples`
copies the images behind a set of findings, with their original annotations,
into a COCO or YOLO dataset that Train & Distill can fine-tune on.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FALSE_POSITIVE = "False positives"
FALSE_NEGATIVE = "False negatives"
CONFUSION = "Class confusion"
LOW_CONFIDENCE = "Low-confidence hits"
KINDS = (FALSE_POSITIVE, FALSE_NEGATIVE, CONFUSION, LOW_CONFIDENCE)

HIGHEST_CONFIDENCE = "Highest confidence"
LOWEST_CONFIDENCE = "Lowest confidence"
LOWEST_IOU = "Lowest IoU"
HIGHEST_IOU = "Highest IoU"
SORTS = (HIGHEST_CONFIDENCE, LOWEST_CONFIDENCE, LOWEST_IOU, HIGHEST_IOU)
#: The order each failure mode is listed in by default: the most telling first.
DEFAULT_SORT = {FALSE_POSITIVE: HIGHEST_CONFIDENCE, FALSE_NEGATIVE: LOWEST_IOU,
                CONFUSION: HIGHEST_CONFIDENCE, LOW_CONFIDENCE: LOWEST_CONFIDENCE}

#: Predictions below this score are not kept for analysis (they never count at
#: any threshold the page offers), which keeps the result small.
SCORE_FLOOR = 0.05

#: Name of the record written next to an exported dataset.
EXPORT_RECORD = "hard_examples.json"


@dataclass
class ImageRecord:
    """One validation image: ground truth and predictions in original pixels.

    ``index`` is the sample's position in the val split, ``gt_boxes`` and
    ``pred_boxes`` are ``(N, 4)`` ``x1, y1, x2, y2`` arrays, labels are
    contiguous class indices (the model's class order).
    """

    index: int
    image: str
    width: int
    height: int
    gt_boxes: np.ndarray
    gt_labels: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_labels: np.ndarray

    def __post_init__(self) -> None:
        self.gt_boxes = np.asarray(self.gt_boxes, dtype=np.float32).reshape(-1, 4)
        self.gt_labels = np.asarray(self.gt_labels, dtype=np.int64).reshape(-1)
        self.pred_boxes = np.asarray(self.pred_boxes, dtype=np.float32).reshape(-1, 4)
        self.pred_scores = np.asarray(self.pred_scores, dtype=np.float32).reshape(-1)
        self.pred_labels = np.asarray(self.pred_labels, dtype=np.int64).reshape(-1)


@dataclass
class Finding:
    """One error (or near-miss) on one image.

    ``label`` is the class the finding is about: the predicted class for an
    FP, the true class for an FN, a confusion or a low-confidence hit.
    ``pred`` / ``gt`` index into the record's predictions / ground truth
    (-1 when absent). ``iou`` is the best overlap involved (0 when none) and
    ``score`` the prediction's confidence (``None`` for an FN).
    """

    kind: str
    image_index: int
    label: int
    pred: int = -1
    gt: int = -1
    score: float | None = None
    iou: float = 0.0
    other_label: int = -1  # the predicted class of a confusion

    def classes(self) -> tuple[int, ...]:
        return (self.label,) if self.other_label < 0 else (self.label, self.other_label)


@dataclass
class Analysis:
    """Every finding of an evaluation at one IoU and confidence threshold."""

    findings: list[Finding] = field(default_factory=list)
    iou: float = 0.5
    conf: float = 0.25
    low_band: float = 0.1

    def counts(self) -> dict[str, int]:
        return {kind: sum(f.kind == kind for f in self.findings) for kind in KINDS}

    def select(self, kind: str, *, label: int | None = None,
               sort: str | None = None) -> list[Finding]:
        """The findings of one kind, optionally of one class, in ``sort`` order."""
        chosen = [f for f in self.findings
                  if f.kind == kind and (label is None or label in f.classes())]
        return sort_findings(chosen, sort or DEFAULT_SORT[kind])


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``(N, 4)`` and ``(M, 4)`` ``xyxy`` boxes, as ``(N, M)``."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def analyze_image(record: ImageRecord, *, iou: float = 0.5, conf: float = 0.25,
                  low_band: float = 0.1) -> list[Finding]:
    """The findings of one image (see the module docstring for the rules)."""
    keep = np.flatnonzero(record.pred_scores >= conf)
    keep = keep[np.argsort(-record.pred_scores[keep], kind="stable")]
    overlaps = box_iou(record.pred_boxes, record.gt_boxes)
    same = record.pred_labels[:, None] == record.gt_labels[None, :]
    taken = np.zeros(len(record.gt_boxes), dtype=bool)   # matched by its own class
    confused = np.zeros(len(record.gt_boxes), dtype=bool)
    findings: list[Finding] = []
    unmatched: list[int] = []
    # 1. true positives, highest confidence first, each ground truth once
    for p in keep:
        candidates = np.where(same[p] & ~taken, overlaps[p], -1.0)
        g = int(np.argmax(candidates)) if len(candidates) else -1
        if g >= 0 and candidates[g] >= iou:
            taken[g] = True
            score = float(record.pred_scores[p])
            if score < conf + low_band:
                findings.append(Finding(LOW_CONFIDENCE, record.index, int(record.gt_labels[g]),
                                        pred=int(p), gt=g, score=score,
                                        iou=float(overlaps[p, g])))
        else:
            unmatched.append(int(p))
    # 2. the rest: on another class's object (confusion), or on nothing (FP)
    for p in unmatched:
        score = float(record.pred_scores[p])
        other = np.where(~same[p], overlaps[p], -1.0)
        g = int(np.argmax(other)) if len(other) else -1
        if g >= 0 and other[g] >= iou:
            confused[g] = True
            findings.append(Finding(CONFUSION, record.index, int(record.gt_labels[g]),
                                    pred=p, gt=g, score=score, iou=float(overlaps[p, g]),
                                    other_label=int(record.pred_labels[p])))
        else:
            own = overlaps[p][same[p]]
            findings.append(Finding(FALSE_POSITIVE, record.index, int(record.pred_labels[p]),
                                    pred=p, score=score,
                                    iou=float(own.max()) if own.size else 0.0))
    # 3. ground truth nobody found
    for g in np.flatnonzero(~taken & ~confused):
        column = overlaps[keep, g][same[keep, g]] if len(keep) else np.zeros(0)
        findings.append(Finding(FALSE_NEGATIVE, record.index, int(record.gt_labels[g]),
                                gt=int(g), iou=float(column.max()) if column.size else 0.0))
    return findings


def analyze(records: Iterable[ImageRecord], *, iou: float = 0.5, conf: float = 0.25,
            low_band: float = 0.1) -> Analysis:
    """Every finding of an evaluation."""
    findings: list[Finding] = []
    for record in records:
        findings.extend(analyze_image(record, iou=iou, conf=conf, low_band=low_band))
    return Analysis(findings, iou=iou, conf=conf, low_band=low_band)


def sort_findings(findings: Sequence[Finding], order: str) -> list[Finding]:
    """``findings`` in one of :data:`SORTS` (an FN's missing score counts as 0)."""
    def score(f: Finding) -> float:
        return f.score if f.score is not None else 0.0

    keys = {HIGHEST_CONFIDENCE: lambda f: -score(f), LOWEST_CONFIDENCE: score,
            LOWEST_IOU: lambda f: f.iou, HIGHEST_IOU: lambda f: -f.iou}
    if order not in keys:
        raise ValueError(f"unknown sort {order!r}; choose one of {', '.join(SORTS)}")
    return sorted(findings, key=keys[order])


def image_order(findings: Sequence[Finding]) -> list[int]:
    """The images behind ``findings``, each once, in the findings' order."""
    return list(dict.fromkeys(f.image_index for f in findings))


# -- drawing ------------------------------------------------------------------------

GT_COLOUR = (22, 163, 74)          # green: ground truth
TP_COLOUR = (37, 99, 235)          # blue: a correct prediction
KIND_COLOURS = {FALSE_POSITIVE: (220, 38, 38), FALSE_NEGATIVE: (217, 119, 6),
                CONFUSION: (234, 88, 12), LOW_CONFIDENCE: (147, 51, 234)}


def draw_record(record: ImageRecord, finding: Finding | None, names: Sequence[str], *,
                conf: float = 0.25, side: str = "pred") -> np.ndarray:
    """The image with ground truth (``side="gt"``) or predictions drawn on it.

    Ground truth is green; predictions at or above ``conf`` are blue, and the
    selected ``finding`` is drawn thicker in its failure mode's colour with a
    badge giving its confidence and IoU. Returns an ``HxWx3`` uint8 array.
    """
    from PIL import Image, ImageDraw

    with Image.open(record.image) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    scale = max(1, round(max(image.size) / 640))

    def name(label: int) -> str:
        return names[label] if 0 <= label < len(names) else f"class {label}"

    def box(xyxy, colour, width, text) -> None:
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        draw.rectangle((x1, y1, x2, y2), outline=colour, width=width)
        if text:
            left, top, right, bottom = draw.textbbox((x1, y1), text)
            height = bottom - top + 4
            y = y1 - height if y1 - height >= 0 else y1
            draw.rectangle((x1, y, x1 + right - left + 6, y + height), fill=colour)
            draw.text((x1 + 3, y + 1), text, fill=(255, 255, 255))

    if side == "gt":
        for g, xyxy in enumerate(record.gt_boxes):
            chosen = finding is not None and finding.gt == g
            colour = KIND_COLOURS[finding.kind] if chosen else GT_COLOUR
            box(xyxy, colour, 3 * scale if chosen else scale, name(int(record.gt_labels[g])))
        return np.asarray(image)
    for p in np.flatnonzero(record.pred_scores >= conf):
        if finding is not None and finding.pred == p:
            continue
        box(record.pred_boxes[p], TP_COLOUR, scale,
            f"{name(int(record.pred_labels[p]))} {record.pred_scores[p]:.2f}")
    if finding is not None:
        colour = KIND_COLOURS[finding.kind]
        if finding.pred >= 0:
            label = int(record.pred_labels[finding.pred])
            box(record.pred_boxes[finding.pred], colour, 3 * scale,
                f"{name(label)} conf {finding.score:.2f} IoU {finding.iou:.2f}")
        elif finding.gt >= 0:  # a miss: show where the object was, dashed by its colour
            box(record.gt_boxes[finding.gt], colour, 3 * scale,
                f"missed {name(finding.label)} best IoU {finding.iou:.2f}")
    return np.asarray(image)


# -- export -------------------------------------------------------------------------


def unique_dir(root: Path, name: str) -> Path:
    """``root / name``, or ``name-2``, ``name-3``, ... when that exists: never overwritten."""
    path, number = root / name, 2
    while path.exists():
        path, number = root / f"{name}-{number}", number + 1
    return path


def export_hard_examples(dataset: Any, indices: Sequence[int], out: Path, *,
                         fmt: str = "coco", summary: dict | None = None) -> dict[str, Any]:
    """Copy the samples ``indices`` of ``dataset`` with their original annotations.

    ``dataset`` is the val split's :class:`lofop.data.Dataset`; every
    annotation of each chosen image is kept, not only the failing box, so the
    exported images are fully labelled. ``fmt`` is ``"coco"`` (``images/`` +
    ``annotations.json``) or ``"yolo"`` (``images/``, ``labels/``,
    ``classes.txt``). Writes :data:`EXPORT_RECORD` and returns the
    ``data:`` spec to load the folder with, plus counts.
    """
    from copy import deepcopy

    from lofop.data import Dataset, save_dataset

    if fmt not in ("coco", "yolo"):
        raise ValueError(f"unsupported export format {fmt!r}; use 'coco' or 'yolo'")
    chosen = list(dict.fromkeys(int(i) for i in indices))
    if not chosen:
        raise ValueError("no images to export: the current filter matches nothing")
    out = Path(out)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    samples, used = [], set()
    for number, index in enumerate(chosen):
        sample = deepcopy(dataset.samples[index])
        source = Path(dataset.image_path(sample))
        file_name = source.name
        if source.stem in used:  # same name in two folders (YOLO labels go by stem)
            file_name = f"{number:05d}_{file_name}"
        used.add(Path(file_name).stem)
        shutil.copy2(source, images_dir / file_name)
        sample.image = f"images/{file_name}"
        sample.id = -1
        samples.append(sample)
    subset = Dataset(f"{dataset.name}-hard-examples", list(dataset.categories), samples,
                     image_root=out)
    if fmt == "coco":
        save_dataset(subset, "coco", out / "annotations.json")
        spec = {"format": "coco", "train_source": str(out / "annotations.json"),
                "train_image_root": str(out)}
    else:  # the images are already in place; the writer adds labels/ and classes.txt
        save_dataset(subset, "yolo", out)
        spec = {"format": "yolo", "train_source": str(out)}
    boxes = sum(len(s.annotations) for s in subset.samples)
    record = {"format": fmt, "images": len(samples), "boxes": boxes, "data": spec,
              "source_indices": chosen, **(summary or {})}
    (out / EXPORT_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"path": str(out), "data": spec, "images": len(samples), "boxes": boxes,
            "class_names": [c.name for c in sorted(dataset.categories, key=lambda c: c.id)]}
