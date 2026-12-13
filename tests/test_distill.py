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
