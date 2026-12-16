"""Run names: the one convention the app, its worker and the experiments share.

A new run is ``<label>-DD-MM-YYYY``, where the label is the student variant
without its ``lofop-`` prefix (``lofop-n`` -> ``n-16-12-2026``; ``lf-detr-n``
-> ``lf-detr-n-16-12-2026``). A fine-tune of run ``R`` is
``R-ft-DD-MM-YYYY``. When that folder already exists the name gets ``-2``,
``-3``, ... so a new run never lands in an old one. Qt-free: safe in workers
and scripts.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path

DATE_FORMAT = "%d-%m-%Y"

_NAME = re.compile(r"^(?P<base>[a-z0-9][a-z0-9.-]*?)-(?P<day>\d{2}-\d{2}-\d{4})(?:-(?P<n>\d+))?$")


def run_label(variant: str) -> str:
    """The variant as run names spell it: ``lofop-n`` -> ``n``, ``lf-detr-n`` unchanged."""
    return variant[len("lofop-"):] if variant.startswith("lofop-") else variant


def run_name(variant: str, runs_root: str | Path, *, fine_tune_of: str = "",
             today: datetime.date | None = None) -> str:
    """The next free run name under ``runs_root`` (see the module docstring)."""
    day = (today or datetime.date.today()).strftime(DATE_FORMAT)
    base = f"{fine_tune_of}-ft-{day}" if fine_tune_of else f"{run_label(variant)}-{day}"
    name, number = base, 2
    while (Path(runs_root) / name).exists():
        name, number = f"{base}-{number}", number + 1
    return name


def is_run_name(name: str) -> bool:
    """Whether ``name`` follows the convention (a real date, numbering from 2)."""
    match = _NAME.match(name)
    if not match:
        return False
    try:
        datetime.datetime.strptime(match.group("day"), DATE_FORMAT)
    except ValueError:
        return False
    number = match.group("n")
    return number is None or int(number) >= 2
