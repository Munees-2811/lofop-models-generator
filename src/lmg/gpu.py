"""The CUDA guard: what GPU is here, and whether training may start.

Training in this application runs on NVIDIA CUDA only. :func:`probe` reports
the GPU (name, VRAM, compute capability, LOFOP's native ops tier) without
ever raising; :func:`require_cuda` is the gate every training job passes
through, and it never falls back to the CPU. :func:`activate_native_cuda`
compiles LOFOP's CUDA kernels with ``nvcc`` when they are missing, and
:func:`doctor_report` is the ``lofop doctor`` text shown in the error banner.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


class CudaRequiredError(RuntimeError):
    """Training was asked for on a machine without a usable CUDA GPU."""


@dataclass(frozen=True)
class GpuStatus:
    """A snapshot of the CUDA environment.

    Attributes:
        cuda: A CUDA device is usable by PyTorch.
        name: The GPU's name (device 0), when ``cuda``.
        total_mb: Total VRAM in MiB.
        allocated_mb: VRAM PyTorch currently holds for tensors, in MiB.
        reserved_mb: VRAM held by PyTorch's caching allocator, in MiB.
        capability: Compute capability, e.g. ``"8.6"``.
        torch_version: The installed PyTorch.
        cuda_version: The CUDA runtime PyTorch was built with (``None`` for
            CPU-only builds).
        ops_backend: LOFOP's fastest native ops tier: ``"cuda"``,
            ``"native"`` (C++) or ``"python"``.
        reason: Why training is unavailable, when ``cuda`` is false.
    """

    cuda: bool
    name: str | None = None
    total_mb: float | None = None
    allocated_mb: float | None = None
    reserved_mb: float | None = None
    capability: str | None = None
    torch_version: str | None = None
    cuda_version: str | None = None
    ops_backend: str = "python"
    reason: str | None = None

    @property
    def badge(self) -> str:
        """One line for the header badge."""
        if not self.cuda:
            return "NO CUDA GPU · training disabled"
        vram = ""
        if self.total_mb:
            vram = f" · {(self.allocated_mb or 0) / 1024:.1f}/{self.total_mb / 1024:.1f} GB"
        return f"{self.name}{vram} · ops {self.ops_backend}"


def _ops_backend() -> str:
    try:
        from lofop.ops.native import backend

        return backend()
    except Exception:  # noqa: BLE001 - a broken native build must not hide the GPU
        return "python"


def probe() -> GpuStatus:
    """Describe the CUDA environment; never raises."""
    try:
        import torch
    except ImportError:
        return GpuStatus(False, reason="PyTorch is not installed", ops_backend=_ops_backend())
    version = torch.__version__
    built_cuda = torch.version.cuda
    if built_cuda is None:
        return GpuStatus(False, torch_version=version, ops_backend=_ops_backend(),
                         reason=f"PyTorch {version} is a CPU-only build; install a CUDA "
                                "build from https://pytorch.org/get-started/locally/")
    if not torch.cuda.is_available():
        return GpuStatus(False, torch_version=version, cuda_version=built_cuda,
                         ops_backend=_ops_backend(),
                         reason="PyTorch was built with CUDA, but no NVIDIA GPU is visible "
                                "(check the driver with nvidia-smi)")
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return GpuStatus(
        True,
        name=torch.cuda.get_device_name(index),
        total_mb=props.total_memory / 2**20,
        allocated_mb=torch.cuda.memory_allocated(index) / 2**20,
        reserved_mb=torch.cuda.memory_reserved(index) / 2**20,
        capability=f"{props.major}.{props.minor}",
        torch_version=version,
        cuda_version=built_cuda,
        ops_backend=_ops_backend(),
    )


def require_cuda() -> GpuStatus:
    """The training gate: the CUDA status, or :class:`CudaRequiredError`.

    There is deliberately no CPU fallback.
    """
    status = probe()
    if not status.cuda:
        raise CudaRequiredError(
            f"Training needs an NVIDIA CUDA GPU: {status.reason}. "
            "LOFOP Models Generator does not train on the CPU."
        )
    return status


def nvcc_path() -> str | None:
    """The ``nvcc`` compiler, from PATH or ``$CUDA_HOME`` / ``$CUDA_PATH``."""
    found = shutil.which("nvcc")
    if found:
        return found
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(variable)
        if home:
            for name in ("nvcc", "nvcc.exe"):
                candidate = Path(home) / "bin" / name
                if candidate.is_file():
                    return str(candidate)
    return None


def activate_native_cuda() -> str:
    """Build LOFOP's CUDA ops tier if ``nvcc`` is available and it is missing.

    Returns:
        The active ops backend after the attempt (``"cuda"`` on success).
        A failed build is not an error: training still runs on CUDA through
        PyTorch, with LOFOP's C++ or Python ops for the post-processing.
    """
    current = _ops_backend()
    if current == "cuda" or nvcc_path() is None or not probe().cuda:
        return current
    try:
        from lofop.ops import native

        native.build_native(cuda=True)
        native._reset_cache()
    except Exception:  # noqa: BLE001 - reported through the returned backend
        return _ops_backend()
    return _ops_backend()


def doctor_report() -> str:
    """The text ``lofop doctor`` prints, captured."""
    from lofop.cli import main

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.suppress(SystemExit):
        main(["doctor"])
    return buffer.getvalue().strip()
