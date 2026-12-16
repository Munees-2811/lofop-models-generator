"""GPU columns of the paper's benchmark table: CUDA FPS with the Dashboard's protocol.

Runs where a CUDA GPU is present (the Colab notebook
``colab/reproduce_gpu_colab.ipynb`` runs it on a T4). For each model it calls
``lofop.utils.benchmark_model``, the function behind the Dashboard's Benchmark
card: batch 1, random input at the model's size, 3 warm-up runs, median of 10,
network forward only, FP32. It writes ``results/gpu_benchmark.json``.

Speed depends on the architecture and input size, not on the weights, so the
two shapes-hard rows time freshly built ``lofop-n`` and ``lofop-s`` models with
the trained models' four classes at 160 px; the trained checkpoints are not
needed. The COCO rows load the same pretrained adapters as ``e1_coco_zoo.py``.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import machine, save, torch_module  # noqa: E402
from shapes_hard import CLASSES  # noqa: E402

COCO_MODELS = os.environ.get("GPU_MODELS",
                             "rtdetr-r18,rtdetr-v2-s,dfine-n,dfine-s,rfdetr-nano").split(",")


def main() -> None:
    from lofop import LOFOP
    from lofop.utils import benchmark_model

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: run this on a GPU machine (e.g. the Colab notebook)")
    out = {"machine": machine(), "gpu": torch.cuda.get_device_name(0),
           "protocol": "batch 1, random input, 3 warm-up runs, median of 10, forward only, FP32",
           "rows": {}}
    models = [(name, LOFOP(name, device="cpu"), None) for name in COCO_MODELS]
    models += [(f"{variant} (shapes-hard, untrained weights)",
                LOFOP(variant, device="cpu", image_size=160, class_names=list(CLASSES)), 160)
               for variant in ("lofop-n", "lofop-s")]
    for name, model, size in models:
        size = size or int(getattr(model, "image_size", 640))
        report = benchmark_model(torch_module(model), name, image_size=size)
        out["rows"][name] = {"image_size": size, "gpu_fps": report.gpu_fps,
                             "cpu_fps": report.cpu_fps, "parameters": report.parameters,
                             "gflops": report.flops / 1e9}
        print(name, out["rows"][name], flush=True)
        save("gpu_benchmark.json", out)


if __name__ == "__main__":
    main()
