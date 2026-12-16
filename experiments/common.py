"""Shared helpers for the paper experiments (timing, sizes, module access)."""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: Result files; override with SX_RESULTS (``reproduce.py --quick`` writes elsewhere).
RESULTS = Path(os.environ.get("SX_RESULTS", HERE / "results"))
#: Datasets, checkpoints and exports; override with SX_WORK.
WORK = Path(os.environ.get("SX_WORK", HERE / "work"))


def torch_module(model):
    """The torch.nn.Module behind a LOFOP model or adapter."""
    for attr in ("model", "hf_model"):
        module = getattr(model, attr, None)
        if module is not None and hasattr(module, "parameters"):
            return module
    rf = getattr(model, "rf_model", None)
    if rf is not None:
        inner = getattr(rf, "model", None)
        inner = getattr(inner, "model", inner)
        if hasattr(inner, "parameters"):
            return inner
    raise AttributeError(f"no torch module on {type(model).__name__}")


def footprint(module) -> dict:
    params = sum(p.numel() for p in module.parameters())
    tensors = list(module.parameters()) + list(module.buffers())
    fp32_bytes = sum(t.numel() * 4 for t in tensors if t.is_floating_point())
    return {"params": params, "fp32_mb": fp32_bytes / 1e6, "int8_est_mb": params / 1e6}


def timed(fn, inputs, *, warmup: int = 3, runs: int = 30) -> dict:
    """Median and inter-quartile range of ``fn(x)`` in milliseconds."""
    for i in range(warmup):
        fn(inputs[i % len(inputs)])
    samples = []
    for i in range(runs):
        start = time.perf_counter()
        fn(inputs[i % len(inputs)])
        samples.append((time.perf_counter() - start) * 1000)
    q = statistics.quantiles(samples, n=4)
    return {"median_ms": statistics.median(samples), "q1_ms": q[0], "q3_ms": q[2],
            "samples_ms": samples}


def machine() -> dict:
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "cpu": platform.processor() or "",
            "cuda": torch.cuda.is_available()}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return info


def save(name: str, payload) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    return path
