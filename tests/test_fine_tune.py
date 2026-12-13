"""Fine-tuning a trained model: weight transfer, frozen backbone, the Train page."""

import json
import shutil

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from conftest import FAKE_CUDA, make_state  # noqa: E402
from lmg import gpu, tasks  # noqa: E402
from lmg.state import DatasetChoice  # noqa: E402
from lmg.ui.pages import train as train_page  # noqa: E402
from lmg.workers.training import (  # noqa: E402
    TrainingConfig,
    TrainingSession,
    fine_tune_model,
    freeze_backbone,
    transfer_weights,
)


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.values(), b.values(), strict=True))


# -- the worker side --------------------------------------------------------------------


def test_fine_tune_keeps_everything_with_the_same_classes(tiny_checkpoint, shapes_names):
    from lofop import LOFOP

    base = LOFOP(str(tiny_checkpoint), device="cpu")
    model = fine_tune_model(tiny_checkpoint, shapes_names, 64, "cpu")
    assert list(model.class_names) == list(shapes_names)
    assert _same(model.model.state_dict(), base.model.state_dict())


def test_fine_tune_on_new_classes_keeps_the_backbone(tiny_checkpoint):
    from lofop import LOFOP

    base = LOFOP(str(tiny_checkpoint), device="cpu")
    fruit = ["apple", "pear", "plum", "fig", "kiwi", "lime", "date"]
    model = fine_tune_model(tiny_checkpoint, fruit, 64, "cpu")
    assert len(model.class_names) == 7
    assert model.name == base.name
    assert _same(model.model.backbone.state_dict(), base.model.backbone.state_dict())
    copied, total = transfer_weights(base.model, model.model)
    assert 0 < copied < total  # the class-specific head layers are new


def test_freeze_backbone(tiny_checkpoint, shapes_names):
    model = fine_tune_model(tiny_checkpoint, shapes_names, 64, "cpu")
    assert freeze_backbone(model) > 0
    assert not any(p.requires_grad for p in model.model.backbone.parameters())
    assert any(p.requires_grad for p in model.model.neck.parameters())


def test_old_session_files_still_load(tmp_path):
    """Runs saved before fine-tuning existed resume as plain runs."""
    run = tmp_path / "old"
    run.mkdir()
    (run / "session.json").write_text(json.dumps({"student": "lofop-n", "epochs": 3}))
    config = TrainingConfig.load(run)
    assert config.base_checkpoint is None and config.freeze_backbone is False
    assert not config.fine_tune


def test_fine_tune_run_trains_with_a_frozen_backbone(qtbot, tmp_path, monkeypatch,
                                                    tiny_checkpoint, shapes_coco,
                                                    shapes_names):
    monkeypatch.setattr(gpu, "require_cuda", lambda: FAKE_CUDA)
    monkeypatch.setattr(gpu, "activate_native_cuda", lambda: "python")
    seen = {}

    def cpu_fine_tune(config):
        model = fine_tune_model(config.base_checkpoint, config.class_names,
                                config.image_size, "cpu")
        if config.freeze_backbone:
            freeze_backbone(model)
        seen["before"] = {k: v.clone() for k, v in model.model.backbone.named_parameters()}
        seen["model"] = model
        return model

    config = TrainingConfig(student="lofop-n", data=shapes_coco, class_names=shapes_names,
                            run_dir=str(tmp_path / "ft"), epochs=1, image_size=64,
                            batch_size=4, amp=False, workers=0, strong_augment=False,
                            close_mosaic_epochs=0, lr=0.001,
                            base_checkpoint=str(tiny_checkpoint), freeze_backbone=True)
    session = TrainingSession(require_cuda=lambda: None, build_model=cpu_fine_tune)
    statuses = []
    session.status.connect(statuses.append)
    with qtbot.waitSignal(session.finished, timeout=180_000) as blocker:
        session.start(config)
    assert blocker.args[0]["stopped"] is False
    assert any("fine-tune" in message for message in statuses)
    after = dict(seen["model"].model.backbone.named_parameters())
    assert all(torch.equal(seen["before"][k], after[k]) for k in seen["before"])
    assert (tmp_path / "ft" / "best.pt").is_file() or (tmp_path / "ft" / "last.pt").is_file()
    saved = TrainingConfig.load(tmp_path / "ft")
    assert saved.base_checkpoint == str(tiny_checkpoint) and saved.freeze_backbone


# -- the Train page ---------------------------------------------------------------------


@pytest.fixture
def page(qtbot, studio_home, tiny_checkpoint, shapes_names):
    run = studio_home / "runs" / "shapes-base"
    run.mkdir(parents=True)
    shutil.copy(tiny_checkpoint, run / "best.pt")
    (run / "session.json").write_text(json.dumps({"student": "lofop-n"}))
    state = make_state(FAKE_CUDA)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, list(shapes_names), 16))
    widget = train_page.TrainPage(state)
    qtbot.addWidget(widget)
    widget.base_path = str(run / "best.pt")
    return widget


def _enter_fine_tune(qtbot, page):
    page.mode.buttons[train_page.FINE_TUNE].click()
    qtbot.waitUntil(lambda: page._base is not None or bool(page._base_error), timeout=30_000)


def test_new_model_is_the_default(page):
    assert page.mode.value == train_page.NEW_MODEL
    assert not page.fine_tune_panel.isVisibleTo(page)
    assert page.start_button.text() == "Start training"
    assert page.config().base_checkpoint is None


def test_fine_tune_mode_reads_the_checkpoint(qtbot, page, studio_home):
    _enter_fine_tune(qtbot, page)
    assert page.fine_tune_panel.isVisibleTo(page)
    assert page._base_error == ""
    assert page.base_picker.path() == page.base_path
    assert page.base_pill.text() == "ready"
    assert "lofop-n" in page.base_info.text() and "Same classes" in page.base_info.text()
    assert page.start_button.text() == "Start fine-tuning" and page.start_button.isEnabled()
    assert not page.student.isEnabled()
    assert page.lr.value() == pytest.approx(train_page.FINE_TUNE_LR)
    assert page.epochs.value() == int(train_page.FINE_TUNE_EPOCHS)
    page.freeze.setChecked(True)
    config = page.config()
    assert config.base_checkpoint == page.base_path and config.freeze_backbone
    assert config.student == "lofop-n" and config.image_size == 320  # spin box minimum
    assert "shapes-base-ft-" in config.run_dir


def test_leaving_fine_tune_restores_the_settings(qtbot, page):
    _enter_fine_tune(qtbot, page)
    page.mode.buttons[train_page.NEW_MODEL].click()
    assert page.lr.value() == pytest.approx(0.01) and page.epochs.value() == 100
    assert page.student.isEnabled()
    config = page.config()
    assert config.base_checkpoint is None and not config.freeze_backbone


def test_settings_the_user_changed_are_kept(qtbot, page):
    _enter_fine_tune(qtbot, page)
    page.lr.setValue(0.003)
    page.mode.buttons[train_page.NEW_MODEL].click()
    assert page.lr.value() == pytest.approx(0.003)


def test_other_classes_are_explained(qtbot, page):
    page.state.set_dataset(DatasetChoice("fruit", {"format": "coco"}, ["apple", "pear"], 9))
    _enter_fine_tune(qtbot, page)
    assert "different classes (2 vs" in page.base_info.text()
    assert page.start_button.isEnabled()


def test_fused_checkpoints_are_refused(qtbot, page, monkeypatch):
    real = tasks.checkpoint_info
    monkeypatch.setattr(tasks, "checkpoint_info", lambda path: {**real(path), "fused": True})
    _enter_fine_tune(qtbot, page)
    assert page.base_pill.text() == "cannot fine-tune"
    assert "fused" in page.base_info.text()
    assert not page.start_button.isEnabled()
    with pytest.raises(ValueError, match="fused"):
        page.config()


def test_unreadable_checkpoint_is_reported(qtbot, page, tmp_path):
    bad = tmp_path / "broken.pt"
    bad.write_bytes(b"not a checkpoint")
    _enter_fine_tune(qtbot, page)
    page.base_picker.set_path(str(bad))
    qtbot.waitUntil(lambda: bool(page._base_error), timeout=30_000)
    assert page.base_pill.text() == "cannot fine-tune"
    assert not page.start_button.isEnabled()


def test_no_checkpoint_disables_start(qtbot, studio_home, shapes_names):
    state = make_state(FAKE_CUDA)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, list(shapes_names), 16))
    widget = train_page.TrainPage(state)
    qtbot.addWidget(widget)
    widget.mode.buttons[train_page.FINE_TUNE].click()
    assert widget.base_pill.text() == "choose a checkpoint"
    assert not widget.start_button.isEnabled()


def test_finished_run_offers_fine_tune_and_validate(qtbot, page):
    run = page.base_path.rsplit("/", 1)[0]
    page._finished({"metrics": {"map50_95": 0.25}, "stopped": False, "run_dir": run})
    assert page.done_banner.isVisibleTo(page)
    assert "0.2500" in page.done_banner.text.text()
    focused, pages = [], []
    page.state.checkpoint_focused.connect(focused.append)
    page.navigate.connect(pages.append)
    page.validate_button.click()
    assert focused == [page.base_path] and pages == ["Validate & Predict"]
    page.fine_tune_button.click()
    qtbot.waitUntil(lambda: page._base is not None, timeout=30_000)
    assert page.mode.value == train_page.FINE_TUNE
    assert page.base_picker.path() == page.base_path
    assert not page.done_banner.isVisibleTo(page)


def test_paused_run_shows_no_finished_banner(page):
    run = page.base_path.rsplit("/", 1)[0]
    page._finished({"metrics": None, "stopped": True, "run_dir": run})
    assert not page.done_banner.isVisibleTo(page)


def test_validate_page_selects_the_focused_checkpoint(qtbot, page):
    from lmg.ui.pages.validate import ValidatePage

    validate = ValidatePage(page.state)
    qtbot.addWidget(validate)
    page.state.focus_checkpoint(page.base_path)
    assert validate.eval_picker.path() == page.base_path
    assert validate.predict_picker.path() == page.base_path
