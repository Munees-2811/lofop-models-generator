"""E5: LOFOP's C++ non-maximum suppression against torchvision.ops.nms and the
pure-Python reference, on the same boxes.

The studio's prediction path (LOFOP) suppresses boxes with ``lofop.ops.nms``,
which calls the C++ kernel through ctypes when it is built. This script times
the three implementations on identical inputs and checks that they keep the
same boxes. Inputs are clustered, as a detector's raw boxes are: random object
centres, each with jittered copies and random scores, in a 640-pixel image.

Every implementation receives the same float32 NumPy arrays; torchvision gets
zero-copy tensors made from them, and the conversion is inside the timed call.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import machine, save, timed  # noqa: E402

SIZES = tuple(int(n) for n in os.environ.get("E5_SIZES", "100,1000,5000").split(","))
THRESHOLDS = (0.5, 0.7)
RUNS = int(os.environ.get("E5_RUNS", "30"))


def clustered_boxes(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` xyxy boxes in clusters of about 10 around random objects, and their scores."""
    rng = np.random.default_rng(seed)
    objects = max(1, n // 10)
    centres = rng.uniform(40, 600, size=(objects, 2))
    sizes = rng.uniform(16, 160, size=(objects, 2))
    pick = rng.integers(0, objects, size=n)
    c = centres[pick] + rng.normal(0, 4, size=(n, 2))
    s = sizes[pick] * rng.uniform(0.85, 1.15, size=(n, 2))
    boxes = np.concatenate([c - s / 2, c + s / 2], axis=1).clip(0, 640).astype(np.float32)
    scores = rng.random(n).astype(np.float32)
    return boxes, scores


def main() -> None:
    import torchvision
    from lofop.ops import nms
    from lofop.ops.native import backend, load_native

    torch.set_num_threads(int(os.environ.get("E5_THREADS", "4")))
    if load_native() is None:
        raise SystemExit("LOFOP's C++ ops library is not built: "
                         "python -c 'from lofop.ops.native import build_native; build_native()'")

    implementations = {
        "lofop_cpp": lambda b, s, t: nms(b, s, iou_threshold=t, native=True),
        "torchvision": lambda b, s, t: torchvision.ops.nms(
            torch.from_numpy(b), torch.from_numpy(s), t).tolist(),
        "python": lambda b, s, t: nms(b, s, iou_threshold=t, native=False),
    }
    out = {"machine": machine(), "lofop_ops_backend": str(backend()),
           "torchvision": torchvision.__version__, "runs": RUNS,
           "input": "clustered xyxy float32 boxes in a 640 px image (seed = box count)",
           "statistic": "median wall time in ms (q1, q3 alongside); 3 warm-up calls",
           "cases": []}
    for n in SIZES:
        boxes, scores = clustered_boxes(n, seed=n)
        for threshold in THRESHOLDS:
            case = {"boxes": n, "iou_threshold": threshold, "kept": {}, "ms": {}}
            kept = {name: fn(boxes, scores, threshold) for name, fn in implementations.items()}
            reference = kept["torchvision"]
            for name, indices in kept.items():
                case["kept"][name] = len(indices)
            case["same_boxes_as_torchvision"] = {
                name: sorted(indices) == sorted(reference) for name, indices in kept.items()}
            case["same_order_as_torchvision"] = {
                name: list(indices) == list(reference) for name, indices in kept.items()}
            for name, fn in implementations.items():
                runs = RUNS if name != "python" or n <= 1000 else max(3, RUNS // 10)
                stats = timed(lambda _x, fn=fn: fn(boxes, scores, threshold), [None],
                              warmup=3, runs=runs)
                stats.pop("samples_ms")
                case["ms"][name] = {**stats, "runs": runs}
            case["speedup_cpp_vs_python"] = (case["ms"]["python"]["median_ms"]
                                             / case["ms"]["lofop_cpp"]["median_ms"])
            case["cpp_vs_torchvision"] = (case["ms"]["lofop_cpp"]["median_ms"]
                                          / case["ms"]["torchvision"]["median_ms"])
            out["cases"].append(case)
            print(n, threshold, {k: round(v["median_ms"], 3) for k, v in case["ms"].items()},
                  case["same_boxes_as_torchvision"], flush=True)
            save("e5_nms.json", out)


if __name__ == "__main__":
    main()
