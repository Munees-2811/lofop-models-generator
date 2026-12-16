"""Parameters, FP32 size and GFLOPs (160 px input) of the E2 student and teacher.

Run after ``e2_studio_workflow.py``; reads the best checkpoints it recorded in
``results/e2`` and writes ``results/e2_footprint.json``.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, footprint, save, torch_module  # noqa: E402


def main() -> None:
    from lofop import LOFOP
    from lofop.utils.benchmark import count_flops

    out = {}
    for key, stage in (("student", "student_seed0"), ("teacher", "teacher")):
        best = json.loads((RESULTS / "e2" / f"{stage}.json").read_text())["best"]
        module = torch_module(LOFOP(best, device="cpu"))
        row = footprint(module)
        row["gflops"] = count_flops(module, 160) / 1e9
        out[key] = row
    print(save("e2_footprint.json", out))


if __name__ == "__main__":
    main()
