"""E6: the Live Dashboard's Benchmark row for the E2 student (seed 0) and teacher.

Calls ``lmg.tasks.benchmark`` (the function the Benchmark card runs in its
worker process) on each checkpoint at its own input size (160 px), with the
shapes-hard test split as the dataset, so the paper's table and the Dashboard
screenshot show the same model measured the same way. The timing protocol is
recorded with every row.
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, WORK, machine, save  # noqa: E402
from shapes_hard import CLASSES  # noqa: E402

SHAPES = WORK / "shapes"
TEST = {"format": "coco", "train_source": str(SHAPES / "test.json"),
        "val_source": str(SHAPES / "test.json"), "image_root": str(SHAPES / "images")}


def main() -> None:
    from lmg.tasks import benchmark

    torch.set_num_threads(int(os.environ.get("E6_THREADS", "4")))
    out = {"machine": machine(), "dataset": "shapes-hard test split (200 images)", "rows": {}}
    for key, stage in (("student", "student_seed0"), ("teacher", "teacher")):
        best = json.loads((RESULTS / "e2" / f"{stage}.json").read_text())["best"]
        row = benchmark(best, None, progress=lambda m: None, data=TEST,
                        class_names=list(CLASSES), device="cpu")
        row["stage"] = stage
        out["rows"][key] = row
        print(key, {k: row[k] for k in ("parameters", "flops", "cpu_fps", "size_mb", "map50",
                                        "map50_95")}, flush=True)
    save("e6_dashboard_benchmark.json", out)


if __name__ == "__main__":
    main()
