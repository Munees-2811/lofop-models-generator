"""Issue #5: error analysis and hard-example export."""

import json

import numpy as np
import pytest

from conftest import FAKE_CUDA, make_state
from lmg import analysis
from lmg.analysis import (
    CONFUSION,
    FALSE_NEGATIVE,
    FALSE_POSITIVE,
    LOW_CONFIDENCE,
    ImageRecord,
)

pytest.importorskip("torch")


def record(index=0, gt=(), gt_labels=(), pred=(), scores=(), labels=(), image="x.png"):
    return ImageRecord(index=index, image=image, width=100, height=100, gt_boxes=list(gt),
                       gt_labels=list(gt_labels), pred_boxes=list(pred),
                       pred_scores=list(scores), pred_labels=list(labels))


A = (10, 10, 50, 50)
B = (60, 60, 90, 90)


def kinds(findings):
    return sorted(f.kind for f in findings)


def test_a_perfect_image_has_no_findings():
    rec = record(gt=[A, B], gt_labels=[0, 1], pred=[A, B], scores=[0.9, 0.8], labels=[0, 1])
    assert analysis.analyze_image(rec) == []


def test_each_failure_mode():
    rec = record(
        gt=[A, B], gt_labels=[0, 1],
        # A found as the right class; B found as the wrong class; a box on nothing
        pred=[A, B, (0, 70, 20, 99)], scores=[0.9, 0.8, 0.7], labels=[0, 0, 1])
    found = analysis.analyze_image(rec)
    assert kinds(found) == [CONFUSION, FALSE_POSITIVE]
    confusion = next(f for f in found if f.kind == CONFUSION)
    assert (confusion.label, confusion.other_label, confusion.gt) == (1, 0, 1)
    assert confusion.iou == pytest.approx(1.0) and confusion.score == pytest.approx(0.8)
    fp = next(f for f in found if f.kind == FALSE_POSITIVE)
    assert fp.label == 1 and fp.pred == 2 and fp.iou == 0.0


def test_a_miss_records_its_best_overlap():
    shifted = (30, 30, 70, 70)  # IoU with A is 400/2800, too low to count
    rec = record(gt=[A], gt_labels=[0], pred=[shifted], scores=[0.9], labels=[0])
    found = analysis.analyze_image(rec)
    assert kinds(found) == [FALSE_NEGATIVE, FALSE_POSITIVE]
    fn = next(f for f in found if f.kind == FALSE_NEGATIVE)
    assert fn.gt == 0 and fn.score is None
    assert fn.iou == pytest.approx(400 / 2800)


def test_confidence_threshold_and_low_confidence_hits():
    rec = record(gt=[A, B], gt_labels=[0, 0], pred=[A, B], scores=[0.3, 0.2], labels=[0, 0])
    found = analysis.analyze_image(rec, conf=0.25, low_band=0.1)
    # 0.30 is a hit just above the threshold; 0.20 is below it, so B is missed
    assert kinds(found) == [FALSE_NEGATIVE, LOW_CONFIDENCE]
    assert analysis.analyze_image(rec, conf=0.1, low_band=0.1) == []


def test_duplicates_count_once():
    rec = record(gt=[A], gt_labels=[0], pred=[A, A], scores=[0.9, 0.8], labels=[0, 0])
    found = analysis.analyze_image(rec)
    assert kinds(found) == [FALSE_POSITIVE]
    assert found[0].pred == 1 and found[0].iou == pytest.approx(1.0)


def test_select_filters_by_class_and_sorts():
    records = [record(0, pred=[A], scores=[0.4], labels=[0]),
               record(1, pred=[A], scores=[0.9], labels=[1]),
               record(2, pred=[A], scores=[0.6], labels=[0]),
               record(3, gt=[A], gt_labels=[0], pred=[(12, 12, 52, 52)], scores=[0.1],
                      labels=[0])]
    result = analysis.analyze(records)
    assert result.counts() == {FALSE_POSITIVE: 3, FALSE_NEGATIVE: 1, CONFUSION: 0,
                               LOW_CONFIDENCE: 0}
    fps = result.select(FALSE_POSITIVE)
    assert [f.score for f in fps] == pytest.approx([0.9, 0.6, 0.4])  # highest first
    assert [f.image_index for f in result.select(FALSE_POSITIVE, label=0)] == [2, 0]
    assert [f.score for f in result.select(FALSE_POSITIVE, sort=analysis.LOWEST_CONFIDENCE)] \
        == pytest.approx([0.4, 0.6, 0.9])
    assert analysis.image_order(fps + fps) == [1, 2, 0]
    with pytest.raises(ValueError):
        analysis.sort_findings(fps, "random")


def test_false_negatives_sort_by_lowest_iou():
    near, far = (12, 12, 52, 52), (40, 40, 80, 80)
    records = [record(0, gt=[A], gt_labels=[0], pred=[near], scores=[0.1], labels=[0]),
               record(1, gt=[A], gt_labels=[0], pred=[far], scores=[0.9], labels=[0])]
    misses = analysis.analyze(records, conf=0.5).select(FALSE_NEGATIVE)
    # the near box is under the threshold (IoU 0), the far one overlaps a little
    assert [f.image_index for f in misses] == [0, 1]
    assert misses[0].iou == 0.0 < misses[1].iou


def test_draw_record_marks_the_finding(tmp_path):
    from PIL import Image

    path = tmp_path / "img.png"
    Image.new("RGB", (100, 100), "white").save(path)
    rec = record(gt=[A], gt_labels=[0], pred=[B], scores=[0.9], labels=[0], image=str(path))
    fp = next(f for f in analysis.analyze_image(rec) if f.kind == FALSE_POSITIVE)
    pred = analysis.draw_record(rec, fp, ["cat"])
    truth = analysis.draw_record(rec, fp, ["cat"], side="gt")
    assert pred.shape == truth.shape == (100, 100, 3)
    assert tuple(pred[89, 75]) == analysis.KIND_COLOURS[FALSE_POSITIVE]  # B's bottom edge
    assert tuple(truth[50, 30]) == analysis.GT_COLOUR                    # A's bottom edge


# -- evaluation keeps the predictions ---------------------------------------------------


class EchoNet:
    """A network that predicts exactly the letterboxed ground truth it is fed."""

    score_threshold = 0.25

    def __init__(self, targets):
        self.queue = list(targets)

    def predict(self, images):
        out = []
        for _ in range(images.shape[0]):
            target = self.queue.pop(0)
            count = len(target["labels"])
            import torch

            out.append({"boxes": target["boxes"].float(), "labels": target["labels"],
                        "scores": torch.full((count,), 0.9)})
        return out


def test_records_map_predictions_back_to_original_pixels(shapes_coco):
    import torch
    from lofop.training import DetectionTorchDataset

    from lmg.data import load_split
    from lmg.tasks import evaluate_with_records

    dataset = load_split(shapes_coco, "val")
    size = 96  # the 64 px images are scaled up, so a wrong mapping would show
    targets = [DetectionTorchDataset(dataset, image_size=size)[i][1]
               for i in range(len(dataset.samples))]
    model = type("Model", (), {"image_size": size, "device": "cpu",
                               "dtype": torch.float32, "model": EchoNet(targets)})()
    metrics, records = evaluate_with_records(model, dataset)
    assert metrics.map50 == pytest.approx(1.0)
    assert len(records) == len(dataset.samples)
    for rec, sample in zip(records, dataset.samples, strict=True):
        truth = np.array([a.bbox for a in sample.annotations], dtype=np.float32)
        np.testing.assert_allclose(rec.gt_boxes, truth)
        np.testing.assert_allclose(rec.pred_boxes, truth, atol=1e-3)
        assert analysis.analyze_image(rec) == []


def test_evaluate_returns_records_with_the_same_metrics(tiny_checkpoint, shapes_coco):
    from lofop import LOFOP

    from lmg.tasks import evaluate

    result = evaluate(str(tiny_checkpoint), shapes_coco, "cpu", None, progress=print)
    reference = LOFOP(str(tiny_checkpoint), device="cpu").evaluate(shapes_coco)
    assert result["metrics"].map50 == reference.map50
    assert result["metrics"].map50_95 == reference.map50_95
    assert result["metrics"].per_class_ap50 == reference.per_class_ap50
    assert len(result["records"]) == 16
    assert all(r.pred_scores.min(initial=1.0) >= analysis.SCORE_FLOOR
               for r in result["records"])


# -- export ----------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["coco", "yolo"])
def test_export_writes_a_loadable_dataset(tmp_path, shapes_coco, fmt):
    from lmg.data import class_names, load_split

    dataset = load_split(shapes_coco, "val")
    out = analysis.unique_dir(tmp_path / "datasets", "shapes-hard-examples")
    result = analysis.export_hard_examples(dataset, [3, 1, 3], out, fmt=fmt,
                                           summary={"failure_mode": FALSE_POSITIVE})
    assert result["images"] == 2 and result["path"] == str(out)
    assert sorted(p.name for p in (out / "images").iterdir()) == sorted(
        dataset.image_path(dataset.samples[i]).name for i in (1, 3))
    reloaded = load_split(result["data"], "train")
    assert len(reloaded.samples) == 2
    assert class_names(reloaded) == class_names(dataset) == result["class_names"]
    by_name = {dataset.image_path(dataset.samples[i]).name: dataset.samples[i] for i in (1, 3)}
    for sample in reloaded.samples:
        original = by_name[reloaded.image_path(sample).name]
        assert len(sample.annotations) == len(original.annotations)
        np.testing.assert_allclose([a.bbox for a in sample.annotations],
                                   [a.bbox for a in original.annotations], atol=0.01)
        assert reloaded.image_path(sample).is_file()
    saved = json.loads((out / analysis.EXPORT_RECORD).read_text())
    assert saved["source_indices"] == [3, 1] and saved["failure_mode"] == FALSE_POSITIVE
    assert result["boxes"] == saved["boxes"] > 0
    # a second export never overwrites the first
    assert analysis.unique_dir(tmp_path / "datasets", "shapes-hard-examples").name \
        == "shapes-hard-examples-2"


def test_export_refuses_an_empty_selection(tmp_path, shapes_coco):
    from lmg.data import load_split

    with pytest.raises(ValueError, match="matches nothing"):
        analysis.export_hard_examples(load_split(shapes_coco, "val"), [], tmp_path / "x")


# -- the panel on Validate & Predict ----------------------------------------------------


def test_panel_filters_inspects_exports_and_hands_off_to_fine_tuning(
        qtbot, tiny_checkpoint, shapes_coco, shapes_names, studio_home):
    from lmg.state import DatasetChoice
    from lmg.ui.pages import train as train_page
    from lmg.ui.pages.validate import ValidatePage

    state = make_state(FAKE_CUDA)
    state.inference_device = lambda: "cpu"
    choice = DatasetChoice("shapes", shapes_coco, list(shapes_names), 16)
    state.set_dataset(choice)
    page = ValidatePage(state)
    train = train_page.TrainPage(state)
    qtbot.addWidget(page)
    qtbot.addWidget(train)
    panel = page.analysis
    assert panel.isHidden()

    page.eval_picker.set_path(str(tiny_checkpoint))
    page.run_evaluate()
    qtbot.waitUntil(lambda: not page.job.running, timeout=300_000)
    qtbot.waitUntil(lambda: not panel.isHidden(), timeout=10_000)
    assert len(panel.records) == 16
    counts = panel.result.counts()
    assert counts[FALSE_NEGATIVE] > 0  # an untrained model misses objects

    panel.kind.buttons[FALSE_NEGATIVE].click()
    assert panel.sort.currentData() == analysis.LOWEST_IOU
    assert panel.findings.count() == min(counts[FALSE_NEGATIVE], 1000)
    assert panel.truth_view._pixmap is not None and panel.pred_view._pixmap is not None
    first = panel.shown[0]
    panel.class_filter.setCurrentIndex(panel.class_filter.findData(first.label))
    assert all(f.label == first.label for f in panel.shown)

    panel.export_format.setCurrentIndex(panel.export_format.findData("coco"))
    panel.export_button.click()
    qtbot.waitUntil(lambda: panel.exported is not None, timeout=60_000)
    out = studio_home / "datasets" / "shapes-hard-examples"
    assert panel.exported["path"] == str(out) and (out / "annotations.json").is_file()
    assert panel.exported["images"] == len(analysis.image_order(panel.matches))
    assert not panel.fine_tune_button.isHidden()

    with qtbot.waitSignal(page.navigate) as navigated:
        panel.fine_tune_button.click()
    assert navigated.args == ["Train & Distill"]
    assert state.dataset.label == "shapes-hard-examples" and not state.dataset.has_val
    assert state.dataset.data == panel.exported["data"]
    assert train.mode.value == train_page.FINE_TUNE
    assert train.base_picker.path() == str(tiny_checkpoint)
    qtbot.waitUntil(lambda: train._base is not None or bool(train._base_error), timeout=30_000)
    train.shutdown()
    page.shutdown()
