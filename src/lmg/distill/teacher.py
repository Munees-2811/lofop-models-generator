"""Teacher-guided training: a frozen Apache-2.0 detector guides a LOFOP student.

The teacher (RT-DETR or an Apache-2.0 RF-DETR, through LOFOP's adapters) runs
on CUDA in FP16 under ``torch.no_grad()`` on every training batch, and plugs
into LOFOP's trainer through its two public hooks:

* **Box distillation** (``target_hook``): confident teacher detections that no
  ground-truth box already covers are added to the batch's targets, so the
  student also learns objects the annotators missed. Detection students only:
  segmentation and pose targets carry masks / keypoints a teacher box lacks.
* **Soft-logit distillation** (``loss_hook``): for dense LOFOP students, the
  student's class logits at locations inside each teacher box are pulled
  toward the teacher's confidence with a binary cross-entropy term, added to
  the loss as ``"distill"``. LF-DETR and slate-head students have no dense
  logits; they get box distillation only.

Classes are matched by name (case- and separator-insensitive), so the teacher's
COCO vocabulary guides only the student classes it shares.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812 - the PyTorch convention

from lmg.catalog import teacher_allowed


class DistillError(RuntimeError):
    """The teacher cannot guide this student."""


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def class_mapping(teacher_names: Sequence[str], student_names: Sequence[str]) -> dict[int, int]:
    """Teacher class index -> student class index, for classes with the same name."""
    student = {_key(name): index for index, name in enumerate(student_names)}
    return {index: student[_key(name)] for index, name in enumerate(teacher_names)
            if _key(name) in student}


def _iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU of xyxy boxes: (A, B)."""
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-6)


class TeacherGuide:
    """Distil a teacher detector into a LOFOP student during ``train()``.

    Args:
        teacher: A teacher name from :func:`lmg.catalog.teachers` (checked
            against LOFOP's licence guardrail), or an already-loaded model
            with ``predict`` and ``class_names`` (tests).
        student_classes: The student's class names.
        device: Where the teacher runs; training passes ``"cuda"``.
        conf: Teacher confidence above which a detection guides the student.
        box: Enable box distillation (pseudo-labels).
        soft: Enable soft-logit distillation (dense students).
        soft_weight: Weight of the ``"distill"`` loss term.
        overlap_iou: A teacher box overlapping a ground-truth box at least
            this much is not added as a pseudo-label.

    Use::

        guide = TeacherGuide("rtdetr-l", model.class_names)
        guide.attach(model.model)
        model.train(data=..., target_hook=guide.target_hook, loss_hook=guide.loss_hook)
    """

    def __init__(
        self,
        teacher: str | Any,
        student_classes: Sequence[str],
        *,
        device: str = "cuda",
        conf: float = 0.5,
        box: bool = True,
        soft: bool = True,
        soft_weight: float = 1.0,
        overlap_iou: float = 0.5,
    ) -> None:
        if isinstance(teacher, str):
            allowed, why = teacher_allowed(teacher)
            if not allowed:
                raise DistillError(why)
            from lofop import LOFOP

            model = LOFOP(teacher).to(device)
            if str(device).startswith("cuda"):
                model = model.half()
            teacher = model.eval()
        self.teacher = teacher
        self.name = getattr(teacher, "name", type(teacher).__name__)
        self.mapping = class_mapping(list(teacher.class_names), list(student_classes))
        if not self.mapping:
            raise DistillError(
                f"{self.name} shares no class names with the student "
                f"({', '.join(list(student_classes)[:5])}...); distillation needs "
                "at least one common class"
            )
        self.conf, self.box, self.soft = conf, box, soft
        self.soft_weight, self.overlap_iou = soft_weight, overlap_iou
        self._detections: list[dict[str, torch.Tensor]] = []
        self._head_outputs: Any = None
        self._handle: Any = None
        self.pseudo_labels = 0  # added so far, for the dashboard

    @property
    def shared_classes(self) -> int:
        return len(self.mapping)

    # -- wiring ---------------------------------------------------------------------

    def attach(self, student: torch.nn.Module) -> None:
        """Capture the student head's raw outputs for soft-logit distillation."""
        head = getattr(student, "head", None)
        if self.soft and head is not None and hasattr(head, "level_points"):
            self._handle = head.register_forward_hook(self._capture)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _capture(self, module: Any, inputs: Any, output: Any) -> None:
        self._head_outputs = output

    # -- the teacher ------------------------------------------------------------------

    @property
    def batched(self) -> bool:
        """Whether the whole batch runs through the teacher at once, on its device.

        True for RT-DETR teachers (a transformers model). Others are run one
        image at a time through ``predict``.
        """
        return all(hasattr(self.teacher, name) for name in
                   ("hf_model", "image_size", "_probabilities", "max_detections"))

    @torch.no_grad()
    def detect(self, images: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Teacher detections for a training batch, in student classes and pixels."""
        if self.batched:
            return self._detect_batch(images)
        return self._detect_each(images)

    def _class_table(self, classes: int, device: torch.device) -> torch.Tensor:
        """Teacher class index -> student class index, -1 where not shared."""
        table = getattr(self, "_table", None)
        if table is None or table.numel() != classes or table.device != device:
            table = torch.full((classes,), -1, dtype=torch.int64)
            for teacher_class, student_class in self.mapping.items():
                if teacher_class < classes:
                    table[teacher_class] = student_class
            table = table.to(device)
            self._table = table
        return table

    def _detect_batch(self, images: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """One forward pass for the batch: resize, normalize and decode on the GPU.

        Decodes as LOFOP's ``postprocess_query`` does: the best
        ``max_detections`` (query, class) pairs at or above ``conf``.
        """
        teacher = self.teacher
        model = teacher.hf_model
        parameter = next(model.parameters())
        height, width = images.shape[-2:]
        size = int(teacher.image_size)
        pixels = images.detach().to(parameter.device, torch.float32)
        if (height, width) != (size, size):  # the teacher takes a plain (stretch) resize
            pixels = F.interpolate(pixels, size=(size, size), mode="bilinear",
                                   align_corners=False)
        mean, std = getattr(teacher, "mean", None), getattr(teacher, "std", None)
        if mean is not None and std is not None:
            pixels = ((pixels - pixels.new_tensor(mean).view(1, 3, 1, 1))
                      / pixels.new_tensor(std).view(1, 3, 1, 1))
        output = model(pixel_values=pixels.to(parameter.dtype))
        probs = teacher._probabilities(output.logits).float()  # (B, Q, C)
        boxes = output.pred_boxes.float()  # (B, Q, 4) cxcywh in [0, 1]
        batch, queries, classes = probs.shape
        flat = probs.reshape(batch, -1)
        top = min(int(teacher.max_detections), flat.shape[1]) or flat.shape[1]
        scores, order = flat.topk(top, dim=1)
        query, label = order // classes, order % classes
        picked = boxes.gather(1, query.unsqueeze(-1).expand(-1, -1, 4))
        cx, cy, w, h = picked.unbind(-1)
        xyxy = torch.stack([(cx - w / 2) * width, (cy - h / 2) * height,
                            (cx + w / 2) * width, (cy + h / 2) * height], dim=-1)
        xyxy[..., 0::2] = xyxy[..., 0::2].clamp(0, width)
        xyxy[..., 1::2] = xyxy[..., 1::2].clamp(0, height)
        student = self._class_table(classes, probs.device)[label]
        keep = (scores >= self.conf) & (student >= 0)
        return [{
            "boxes": xyxy[index][keep[index]].to(images.device),
            "labels": student[index][keep[index]].to(images.device),
            "scores": scores[index][keep[index]].to(images.device),
        } for index in range(batch)]

    def _detect_each(self, images: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """One image at a time through the teacher's ``predict`` (any teacher)."""
        from lofop.training.torch_data import tensor_to_image

        out = []
        for image in images:
            result = self.teacher.predict(tensor_to_image(image.detach().float().cpu()),
                                          conf=self.conf)[0]
            boxes = torch.as_tensor(list(result.boxes), dtype=torch.float32).reshape(-1, 4)
            labels = [int(label) for label in result.labels]
            scores = [float(score) for score in result.scores]
            keep = [i for i, label in enumerate(labels) if label in self.mapping]
            out.append({
                "boxes": boxes[keep].to(images.device),
                "labels": torch.as_tensor([self.mapping[labels[i]] for i in keep],
                                          dtype=torch.int64, device=images.device),
                "scores": torch.as_tensor([scores[i] for i in keep], dtype=torch.float32,
                                          device=images.device),
            })
        return out

    # -- trainer hooks ------------------------------------------------------------------

    def target_hook(self, images: torch.Tensor, targets: list[dict]) -> list[dict]:
        """Add confident teacher boxes the ground truth does not already cover."""
        self._detections = self.detect(images)
        if not self.box:
            return targets
        merged = []
        for target, teacher in zip(targets, self._detections, strict=True):
            if "masks" in target or "keypoints" in target or teacher["boxes"].numel() == 0:
                merged.append(target)
                continue
            overlap = _iou(teacher["boxes"], target["boxes"].float())
            new = (overlap.max(dim=1).values < self.overlap_iou if overlap.shape[1]
                   else torch.ones(len(teacher["boxes"]), dtype=torch.bool,
                                   device=teacher["boxes"].device))
            if new.any():
                self.pseudo_labels += int(new.sum())
                target = dict(target)
                target["boxes"] = torch.cat([target["boxes"],
                                             teacher["boxes"][new].to(target["boxes"].dtype)])
                target["labels"] = torch.cat([target["labels"],
                                              teacher["labels"][new].to(target["labels"].dtype)])
            merged.append(target)
        return merged

    def loss_hook(self, model: torch.nn.Module, images: torch.Tensor, targets: list[dict],
                  losses: dict) -> dict:
        """Add the soft-logit term ``"distill"`` (dense students)."""
        outputs, self._head_outputs = self._head_outputs, None
        if not self.soft or outputs is None or not self._detections:
            return losses
        term = self.soft_loss(model, outputs, self._detections)
        if term is not None:
            losses["distill"] = self.soft_weight * term
            losses["total"] = losses["total"] + losses["distill"]
        return losses

    @staticmethod
    def soft_loss(model: torch.nn.Module, outputs: Any,
                  detections: list[dict[str, torch.Tensor]]) -> torch.Tensor | None:
        """BCE between student class logits inside teacher boxes and teacher scores.

        Only the central half of each teacher box is used, where a dense head's
        locations are responsible for the object.
        """
        cls_out = outputs[0]
        points, _ = model.head.level_points(cls_out)
        batch = cls_out[0].shape[0]
        classes = cls_out[0].shape[1]
        logits = torch.cat([level.permute(0, 2, 3, 1).reshape(batch, -1, classes)
                            for level in cls_out], dim=1).float()
        total, count = logits.new_zeros(()), 0
        for index, teacher in enumerate(detections):
            boxes = teacher["boxes"].float()
            if boxes.numel() == 0:
                continue
            centre = (boxes[:, :2] + boxes[:, 2:]) / 2
            half = (boxes[:, 2:] - boxes[:, :2]) / 4  # central 50% of each side
            low, high = centre - half, centre + half
            inside = ((points[None, :, 0] >= low[:, None, 0])
                      & (points[None, :, 0] <= high[:, None, 0])
                      & (points[None, :, 1] >= low[:, None, 1])
                      & (points[None, :, 1] <= high[:, None, 1]))  # (K, N)
            for k in range(boxes.shape[0]):
                where = inside[k].nonzero(as_tuple=True)[0]
                if where.numel() == 0:
                    continue
                label = int(teacher["labels"][k])
                student = logits[index, where, label]
                target = torch.full_like(student, float(teacher["scores"][k]))
                total = total + F.binary_cross_entropy_with_logits(student, target,
                                                                   reduction="sum")
                count += int(where.numel())
        return total / count if count else None
