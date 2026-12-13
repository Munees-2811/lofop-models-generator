"""The CUDA gate: training never runs without a CUDA GPU."""

import pytest

from lmg import gpu


def test_probe_never_raises_and_explains_missing_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    status = gpu.probe()
    assert status.cuda is False
    assert status.reason
    assert "training disabled" in status.badge


def test_require_cuda_refuses_without_a_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(gpu.CudaRequiredError):
        gpu.require_cuda()


def test_badge_shows_name_vram_and_ops():
    from conftest import FAKE_CUDA

    badge = FAKE_CUDA.badge
    assert "Test GPU" in badge and "1.0/8.0 GB" in badge and "ops cuda" in badge


def test_native_cuda_build_needs_nvcc(monkeypatch):
    import lofop.ops.native as native

    called = []
    monkeypatch.setattr(gpu, "nvcc_path", lambda: None)
    monkeypatch.setattr(native, "build_native", lambda **kw: called.append(kw))
    gpu.activate_native_cuda()
    assert called == []


def test_native_cuda_build_runs_with_nvcc_and_cuda(monkeypatch):
    import lofop.ops.native as native

    from conftest import FAKE_CUDA

    called = []
    monkeypatch.setattr(gpu, "nvcc_path", lambda: "/usr/local/cuda/bin/nvcc")
    monkeypatch.setattr(gpu, "probe", lambda: FAKE_CUDA)
    monkeypatch.setattr(gpu, "_ops_backend", lambda: "native")
    monkeypatch.setattr(native, "build_native", lambda **kw: called.append(kw))
    gpu.activate_native_cuda()
    assert called == [{"cuda": True}]


def test_doctor_report_is_captured():
    report = gpu.doctor_report()
    assert "lofop" in report.lower()
