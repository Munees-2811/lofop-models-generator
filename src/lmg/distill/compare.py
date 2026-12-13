"""Teacher-vs-student validation: both scored with LOFOP's COCO evaluator."""

from __future__ import annotations

from typing import Any


def evaluate_teacher(guide: Any, dataset: Any, image_size: int, *, limit: int | None = None):
    """Score the teacher on ``dataset`` in the student's classes.

    Runs the teacher on the same letterboxed images the student is validated
    on (:class:`lofop.training.DetectionTorchDataset`), maps its classes to
    the student's (:attr:`TeacherGuide.mapping`) and evaluates with
    :func:`lofop.training.evaluate_detections`, so the two sets of metrics
    are directly comparable.

    Returns:
        :class:`lofop.training.DetectionMetrics` of the teacher.
    """
    from lofop.training import DetectionTorchDataset, evaluate_detections

    data = DetectionTorchDataset(dataset, image_size=image_size)
    count = len(data) if limit is None else min(limit, len(data))
    previous = guide.conf
    guide.conf = 0.05  # AP needs the low-confidence tail, as LOFOP's own evaluation
    try:
        predictions, targets = [], []
        for index in range(count):
            image, target = data[index]
            found = guide.detect(image.unsqueeze(0))[0]
            predictions.append({key: value.cpu() for key, value in found.items()})
            targets.append({"boxes": target["boxes"], "labels": target["labels"]})
    finally:
        guide.conf = previous
    if not predictions:
        raise ValueError("the validation set is empty")
    return evaluate_detections(predictions, targets)


def comparison_rows(student: Any, teacher: Any) -> list[tuple[str, float, float]]:
    """``(metric, student, teacher)`` rows for the comparison table."""
    rows = []
    for name, label in (("map50_95", "mAP@50:95"), ("map50", "mAP@50"),
                        ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        rows.append((label, float(getattr(student, name)), float(getattr(teacher, name))))
    return rows

