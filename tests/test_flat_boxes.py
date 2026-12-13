"""A few flat (zero-area) boxes, as COCO 2017 has, do not block training."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmg.ui.pages.datasets import classify_issues


def issue(severity, message):
    return SimpleNamespace(severity=SimpleNamespace(value=severity), message=message)


FLAT = "box 2 (296.65, 388.33, 297.68, 388.33): degenerate (zero or negative extent)"


def test_two_flat_boxes_in_coco_are_tolerated():
    issues = [issue("error", FLAT), issue("error", FLAT)]
    assert classify_issues(issues, 860_001) == (0, 2, 2)


def test_many_flat_boxes_still_block():
    issues = [issue("error", FLAT)] * 50
    assert classify_issues(issues, 1_000) == (50, 0, 0)


def test_other_errors_always_block():
    issues = [issue("error", FLAT), issue("error", "image file missing: a.jpg"),
              issue("warning", "duplicate image entry")]
    assert classify_issues(issues, 860_001) == (1, 2, 1)


def test_training_with_a_flat_box_keeps_a_finite_loss(tmp_path, shapes_coco):
    """The claim the banner makes: a flat box never derails training."""
    pytest.importorskip("torch")
    from lofop import LOFOP

    data = json.loads(Path(shapes_coco["train_source"]).read_text())
    x, y, w, _ = data["annotations"][0]["bbox"]
    data["annotations"][0]["bbox"] = [x, y, w, 0.0]  # zero height
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps(data))
    spec = {**shapes_coco, "train_source": str(flat), "val_source": str(flat)}
    names = [c["name"] for c in sorted(data["categories"], key=lambda c: c["id"])]
    model = LOFOP("lofop-n", device="cpu", image_size=64, class_names=names)
    losses = []
    model.add_callback("train.batch_end",
                       lambda event: losses.append(event.payload["losses"]["total"]))
    model.train(data=spec, epochs=1, image_size=64, batch_size=16, amp=False, workers=0,
                strong_augment=False, close_mosaic_epochs=0,
                checkpoint_dir=str(tmp_path / "run"))
    assert losses and all(math.isfinite(loss) for loss in losses)
