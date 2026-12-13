"""The training session: CUDA gate, real (tiny) training, pause and resume.

The test machine needs no GPU: the CUDA checks are replaced and the student
is built on the CPU, so the worker thread, LOFOP's events, pause and
resume all run for real.
"""

import pytest

pytest.importorskip("torch")

from lmg import gpu  # noqa: E402
from lmg.workers.training import TrainingConfig, TrainingSession, resumable  # noqa: E402


def cpu_student(config):
    from lofop import LOFOP

    return LOFOP(config.student, device="cpu", image_size=config.image_size,
                 class_names=list(config.class_names))


def refuse():
    raise gpu.CudaRequiredError("no CUDA GPU")


@pytest.fixture
def config(tmp_path, shapes_coco, shapes_names):
    return TrainingConfig(student="lofop-n", data=shapes_coco, class_names=shapes_names,
                          run_dir=str(tmp_path / "run"), epochs=2, image_size=64,
                          batch_size=4, amp=False, workers=0, strong_augment=False,
                          close_mosaic_epochs=0)


@pytest.fixture
def cpu_gate(monkeypatch):
    """Let the worker past the CUDA gate on this GPU-less machine."""
    from conftest import FAKE_CUDA

    monkeypatch.setattr(gpu, "require_cuda", lambda: FAKE_CUDA)
    monkeypatch.setattr(gpu, "activate_native_cuda", lambda: "python")


def test_start_refuses_without_cuda(qtbot, config):
    session = TrainingSession(require_cuda=refuse)
    with pytest.raises(gpu.CudaRequiredError):
        session.start(config)
    assert not session.running and session.thread is None


def test_worker_rechecks_cuda(qtbot, config, monkeypatch):
    """Even past the UI gate, the worker refuses to train without CUDA."""
    monkeypatch.setattr(gpu, "require_cuda", refuse)
    session = TrainingSession(require_cuda=lambda: None, build_model=cpu_student)
    with qtbot.waitSignal(session.failed, timeout=60_000) as blocker:
        session.start(config)
    assert "CudaRequiredError" in blocker.args[0]


def test_config_round_trip(config):
    config.teacher = "rtdetr-l"
    config.save()
    assert TrainingConfig.load(config.run_dir) == config
    assert config.effective_batch == 4
    kwargs = config.train_kwargs(resume=True)
    assert kwargs["resume"] is True and kwargs["checkpoint_dir"] == config.run_dir


def test_pause_now_then_resume(qtbot, config, cpu_gate):
    session = TrainingSession(require_cuda=lambda: None, build_model=cpu_student)
    batches, stopped = [], []
    session.batch.connect(batches.append)
    session.stopped.connect(stopped.append)
    session.batch.connect(lambda payload: len(batches) == 2 and session.pause(immediate=True))
    with qtbot.waitSignal(session.finished, timeout=300_000) as blocker:
        session.start(config)
    assert blocker.args[0]["stopped"] is True
    # The request crosses threads, so the worker may finish a step or two more.
    next_batch = stopped[0]["next_batch"]
    assert 2 <= next_batch < 4
    assert resumable(config.run_dir)
    with pytest.raises(FileNotFoundError):
        TrainingSession(require_cuda=lambda: None).start(
            TrainingConfig(run_dir=config.run_dir + "-missing"), resume=True)

    resumed = []
    session.batch.connect(lambda payload: resumed.append((payload["epoch"], payload["batch"])))
    with qtbot.waitSignal(session.finished, timeout=300_000) as blocker:
        session.start(TrainingConfig.load(config.run_dir), resume=True)
    assert blocker.args[0]["stopped"] is False
    assert resumed[0] == (0, next_batch)  # continues at the next step, not from scratch
    assert resumed[-1] == (1, 3)
    assert not session.running


def test_pause_after_epoch(qtbot, config, cpu_gate):
    session = TrainingSession(require_cuda=lambda: None, build_model=cpu_student)
    epochs = []
    session.epoch.connect(epochs.append)
    session.batch.connect(lambda payload: session.pause())
    with qtbot.waitSignal(session.finished, timeout=300_000) as blocker:
        session.start(config)
    assert blocker.args[0]["stopped"] is True
    assert [int(e["epoch"]) for e in epochs] == [0]
    assert epochs[0]["metrics"] is not None  # the epoch validated before pausing


def test_teacher_import_errors_explain_the_fix():
    from lmg.workers.training import teacher_import_help

    message = teacher_import_help("rtdetr-l", ImportError(
        "\nAutoModelForObjectDetection requires PyTorch >= 2.6, but PyTorch was not found."))
    assert "Upgrade PyTorch" in message and "cu126" in message and "without the teacher" in message
    assert "requires PyTorch >= 2.6" in message
    other = teacher_import_help("rtdetr-l", ImportError("No module named 'timm'"))
    assert "pip install --upgrade lofop" in other
