"""What the selectors offer: student variants, teachers, datasets, export formats.

Every list comes from LOFOP itself (:func:`lofop.list_models`,
:data:`lofop.data.DATASETS`, the exporter registry), so the application never
offers a name LOFOP would refuse. Teachers additionally pass LOFOP's licence
guardrail (:func:`lofop.zoo.adapter_spec`): the non-Apache ``rfdetr[plus]``
models (``atto``, ``femto``, ``pico``, ``xl``, ``2xl``) can never be selected.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The teachers this application offers for distillation, in menu order.
TEACHER_CHOICES = ("rtdetr-l", "rtdetr-x", "rfdetr-medium", "rfdetr-large")

#: Export formats, as (registry name, label, file suffix).
EXPORT_FORMATS = (
    ("onnx", "ONNX", ".onnx"),
    ("tensorrt", "TensorRT engine (CUDA)", ".engine"),
    ("openvino", "OpenVINO IR", ".xml"),
    ("litert", "LiteRT / TFLite", ".tflite"),
    ("torchscript", "TorchScript", ".torchscript"),
)

#: Epoch presets on the training page.
EPOCH_PRESETS = (30, 100, 300)


@dataclass(frozen=True)
class Student:
    """A student variant: its name, family and task."""

    name: str
    family: str  # "lofop" or "lf-detr"
    task: str    # "detect", "segment" or "pose"

    @property
    def dense(self) -> bool:
        """Dense head (LOFOP-Detect family): soft-logit distillation applies."""
        return self.family == "lofop" and not self.name.startswith(("lofop-q", "lofop-mbq"))


def _task(name: str) -> str:
    if "seg" in name:
        return "segment"
    return "pose" if "pos" in name else "detect"


def students() -> list[Student]:
    """Trainable LOFOP and LF-DETR variants (current architectures only)."""
    from lofop import list_models

    models = list_models()
    return ([Student(n, "lofop", _task(n)) for n in models["lofop"]]
            + [Student(n, "lf-detr", _task(n)) for n in models["lf-detr"]])


def student(name: str) -> Student:
    """The :class:`Student` for ``name``."""
    for item in students():
        if item.name == name:
            return item
    raise KeyError(f"unknown student variant {name!r}")


def teacher_allowed(name: str) -> tuple[bool, str]:
    """Whether ``name`` may be a teacher, and why not.

    Asks LOFOP's own licence guardrail, then requires an Apache-2.0
    detection adapter.
    """
    from lofop.core.exceptions import ModelError
    from lofop.zoo import adapter_spec

    try:
        spec = adapter_spec(name)
    except ModelError as error:
        return False, str(error)
    if spec.license != "Apache-2.0":
        return False, f"{name} is licensed {spec.license}, not Apache-2.0"
    if spec.task != "detect":
        return False, f"{name} is a {spec.task} model; teachers must be detectors"
    return True, ""


def teachers() -> list[str]:
    """The teacher menu: :data:`TEACHER_CHOICES` that pass the guardrail."""
    return [name for name in TEACHER_CHOICES if teacher_allowed(name)[0]]


def hub_datasets() -> list[tuple[str, str, float]]:
    """Built-in datasets as (name, title, download size in GB)."""
    from lofop.data import DATASETS

    return [(name, DATASETS[name].title, DATASETS[name].size_gb) for name in DATASETS.names()]
