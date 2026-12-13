"""Teacher-student distillation on top of LOFOP's training hooks."""

from lmg.distill.compare import comparison_rows, evaluate_teacher
from lmg.distill.teacher import DistillError, TeacherGuide, class_mapping

__all__ = ["DistillError", "TeacherGuide", "class_mapping", "comparison_rows", "evaluate_teacher"]
