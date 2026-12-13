"""Teacher distillation with a stand-in teacher (no downloads)."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lmg.distill import DistillError, TeacherGuide, class_mapping  # noqa: E402


class FakeTeacher:
    """Predicts fixed boxes, in its own class order."""

    class_names = ["dog", "Person", "car"]

    def __init__(self, boxes, labels, scores):
        self.result = SimpleNamespace(boxes=boxes, labels=labels, scores=scores)

    def predict(self, image, conf=0.5):
        assert isinstance(image, (np.ndarray,)) or hasattr(image, "size")
        keep = [i for i, s in enumerate(self.result.scores) if s >= conf]
        return [SimpleNamespace(boxes=[self.result.boxes[i] for i in keep],
                                labels=[self.result.labels[i] for i in keep],
                                scores=[self.result.scores[i] for i in keep])]


def test_class_mapping_matches_normalised_names():
    assert class_mapping(["dog", "Person", "traffic light"], ["person", "traffic_light"]) == {
        1: 0, 2: 1}


def test_no_shared_classes_is_an_error():
    with pytest.raises(DistillError):
        TeacherGuide(FakeTeacher([], [], []), ["zebra"], device="cpu")


def test_target_hook_adds_uncovered_teacher_boxes():
    teacher = FakeTeacher(
        boxes=[[0, 0, 10, 10], [20, 20, 40, 40], [5, 5, 15, 15], [1, 1, 2, 2]],
        labels=[1, 1, 0, 1], scores=[0.9, 0.8, 0.9, 0.1])
    guide = TeacherGuide(teacher, ["person", "car"], device="cpu", conf=0.5)
    images = torch.rand(1, 3, 64, 64)
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                "labels": torch.tensor([0])}]
    merged = guide.target_hook(images, targets)
    # the GT-covered person box and the dog (not a student class) are dropped,
    # the low-score box never passes conf: one new person box is added.
    assert merged[0]["boxes"].tolist() == [[0, 0, 10, 10], [20, 20, 40, 40]]
    assert merged[0]["labels"].tolist() == [0, 0]
    assert guide.pseudo_labels == 1


def test_target_hook_leaves_masks_and_box_off_alone():
    teacher = FakeTeacher([[20, 20, 40, 40]], [1], [0.9])
    guide = TeacherGuide(teacher, ["person"], device="cpu")
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64),
              "masks": torch.zeros(0, 64, 64)}
    assert guide.target_hook(torch.rand(1, 3, 64, 64), [target])[0] is target
    guide.box = False
    plain = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)}
    assert guide.target_hook(torch.rand(1, 3, 64, 64), [plain])[0] is plain


def test_soft_loss_on_a_dense_student():
    from lofop import LOFOP

    student = LOFOP("lofop-n", device="cpu", image_size=64, class_names=["person", "car"])
    net = student.model.train()
    teacher = FakeTeacher([[8, 8, 56, 56]], [1], [0.9])
    guide = TeacherGuide(teacher, ["person", "car"], device="cpu")
    guide.attach(net)
    images = torch.rand(2, 3, 64, 64)
    guide.target_hook(images, [{"boxes": torch.zeros(0, 4),
                                "labels": torch.zeros(0, dtype=torch.int64)}] * 2)
    net(images)
    losses = guide.loss_hook(net, images, [], {"total": torch.tensor(1.0)})
    assert "distill" in losses and torch.isfinite(losses["distill"])
    assert losses["total"] > 1.0
    losses["distill"].backward()
    assert any(p.grad is not None for p in net.parameters())
    guide.detach()
    assert guide._handle is None


class TinyRTDETR(torch.nn.Module):
    """A stand-in transformers RT-DETR: 12 queries, 3 classes, input-dependent outputs."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(model_type="rt_detr", use_focal_loss=True,
                                      id2label={0: "dog", 1: "person", 2: "car"},
                                      num_labels=3)
        self.pool = torch.nn.AdaptiveAvgPool2d(4)
        self.logits = torch.nn.Linear(48, 12 * 3)
        self.boxes = torch.nn.Linear(48, 12 * 4)

    def forward(self, pixel_values):
        features = self.pool(pixel_values).flatten(1)
        return SimpleNamespace(
            logits=self.logits(features).view(-1, 12, 3) * 3,
            pred_boxes=self.boxes(features).view(-1, 12, 4).sigmoid() * 0.5 + 0.25)


def test_batched_teacher_matches_one_image_at_a_time():
    """The GPU batch path finds the same boxes as the per-image ``predict`` path."""
    from lofop.models.adapters import RTDETRModel

    teacher = RTDETRModel("rtdetr-l", hf_model=TinyRTDETR(), device="cpu",
                          max_detections=20)
    guide = TeacherGuide(teacher, ["person", "car", "bicycle"], device="cpu", conf=0.3)
    assert guide.batched
    images = torch.rand(3, 3, 64, 64)
    images[1] *= 0.2
    fast = guide.detect(images)
    slow = guide._detect_each(images)
    assert sum(len(item["boxes"]) for item in fast) > 0
    for one, two in zip(fast, slow, strict=True):
        order_one, order_two = one["scores"].argsort(), two["scores"].argsort()
        assert torch.equal(one["labels"][order_one], two["labels"][order_two])
        assert torch.allclose(one["scores"][order_one], two["scores"][order_two], atol=1e-4)
        assert torch.allclose(one["boxes"][order_one], two["boxes"][order_two], atol=0.5)
        assert set(one["labels"].tolist()) <= {0, 1}  # dog is not a student class


def test_teachers_without_a_transformers_model_use_predict():
    guide = TeacherGuide(FakeTeacher([[0, 0, 10, 10]], [1], [0.9]), ["person"],
                         device="cpu")
    assert not guide.batched
    assert len(guide.detect(torch.rand(2, 3, 32, 32))[0]["boxes"]) == 1
