"""Students, teachers and the licence guardrail."""

import pytest

from lmg import catalog

BLOCKED = ("rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-2xl")


def test_students_cover_both_families():
    names = {s.name for s in catalog.students()}
    for name in ("lofop-n", "lofop-s", "lofop-m", "lofop-ex", "lofop-seg", "lofop-pos",
                 "lofop-mb-n", "lofop-mb-s", "lf-detr-n", "lf-detr-s", "lf-detr-ex",
                 "lf-detr-seg"):
        assert name in names, name


def test_student_kinds():
    assert catalog.student("lofop-n").dense
    assert not catalog.student("lf-detr-n").dense
    assert catalog.student("lofop-seg").task == "segment"
    assert catalog.student("lofop-pos").task == "pose"
    with pytest.raises(KeyError):
        catalog.student("nope")


def test_teacher_menu_is_apache_only():
    teachers = catalog.teachers()
    assert teachers == list(catalog.TEACHER_CHOICES)
    assert not set(teachers) & set(BLOCKED)


@pytest.mark.parametrize("name", BLOCKED)
def test_non_apache_rfdetr_weights_are_refused(name):
    allowed, why = catalog.teacher_allowed(name)
    assert not allowed and why


def test_refused_teacher_cannot_be_loaded():
    from lmg.distill import DistillError, TeacherGuide

    with pytest.raises(DistillError):
        TeacherGuide("rfdetr-xl", ["person"], device="cpu")


def test_hub_datasets():
    names = {name for name, _, _ in catalog.hub_datasets()}
    assert {"coco", "coco128", "voc", "objects365"} <= names
