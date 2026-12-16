"""Issue #1: why Start training is disabled, and the auto-dated run name."""

import datetime
from pathlib import Path

import pytest

from conftest import FAKE_CUDA, NO_CUDA, make_state
from lmg import naming
from lmg.state import DatasetChoice
from lmg.ui.pages import train as train_page


def _page(qtbot, status=FAKE_CUDA):
    state = make_state(status)
    page = train_page.TrainPage(state)
    qtbot.addWidget(page)
    return state, page


def test_default_run_name_format_and_numbering(tmp_path):
    day = datetime.date(2026, 12, 15)
    assert train_page.default_run_name("lofop-n", tmp_path, today=day) == "n-15-12-2026"
    assert train_page.default_run_name("lf-detr-n", tmp_path, today=day) == "lf-detr-n-15-12-2026"
    (tmp_path / "n-15-12-2026").mkdir()
    assert train_page.default_run_name("lofop-n", tmp_path, today=day) == "n-15-12-2026-2"
    (tmp_path / "n-15-12-2026-2").mkdir()
    assert train_page.default_run_name("lofop-n", tmp_path, today=day) == "n-15-12-2026-3"
    assert (train_page.default_run_name("lofop-n", tmp_path, fine_tune_of="n-13-12-2026",
                                        today=day) == "n-13-12-2026-ft-15-12-2026")


def test_start_hint_names_the_missing_dataset(qtbot):
    state, page = _page(qtbot)
    assert not page.start_button.isEnabled()
    assert page.start_blocker() == train_page.NO_DATASET_HINT
    assert page.start_hint.text() == train_page.NO_DATASET_HINT
    assert not page.start_hint.isHidden()
    assert page.start_button.toolTip() == train_page.NO_DATASET_HINT
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    assert page.start_button.isEnabled()
    assert page.start_blocker() == "" and page.start_hint.isHidden()


def test_start_hint_without_cuda(qtbot):
    state, page = _page(qtbot, NO_CUDA)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    assert not page.start_button.isEnabled()
    assert "CUDA" in page.start_hint.text()


def test_resume_does_not_need_a_dataset(qtbot, studio_home):
    import json

    run = studio_home / "runs" / "n-13-12-2026"
    run.mkdir(parents=True)
    (run / "session.json").write_text(json.dumps({"student": "lofop-n"}))
    (run / "last.pt").write_bytes(b"x")
    state, page = _page(qtbot)
    page.resume_combo.clear()
    page.resume_combo.addItem(run.name, str(run))
    page._sync()
    assert not page.start_button.isEnabled()
    assert page.resume_button.isEnabled()


def test_run_name_follows_the_variant_until_customized(qtbot):
    state, page = _page(qtbot)
    today = datetime.date.today().strftime("%d-%m-%Y")
    page.student.setCurrentIndex(page.student.findData("lofop-n"))
    assert page.run_name.text() == f"n-{today}"
    page.student.setCurrentIndex(page.student.findData("lf-detr-n"))
    assert page.run_name.text() == f"lf-detr-n-{today}"
    page.run_name.setText("my-experiment")
    page.student.setCurrentIndex(page.student.findData("lofop-n"))
    assert page.run_name.text() == "my-experiment"
    page.run_name.setText("")
    page.run_name.editingFinished.emit()
    assert page.run_name.text() == f"n-{today}"


def test_run_name_skips_existing_runs(qtbot, studio_home):
    today = datetime.date.today().strftime("%d-%m-%Y")
    (studio_home / "runs" / f"n-{today}").mkdir(parents=True)
    state, page = _page(qtbot)
    page.student.setCurrentIndex(page.student.findData("lofop-n"))
    assert page.run_name.text() == f"n-{today}-2"
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    assert page.config().run_dir.endswith(f"n-{today}-2")


def test_run_name_validator():
    for good in ("n-15-12-2026", "lf-detr-n-15-12-2026", "n-15-12-2026-2",
                 "n-13-12-2026-ft-15-12-2026", "n-13-12-2026-ft-15-12-2026-3"):
        assert naming.is_run_name(good), good
    for bad in ("my-experiment", "student-lofop-n-s0", "n-31-02-2026", "n-15-12-2026-1",
                "N-15-12-2026", "n-2026-12-15", ""):
        assert not naming.is_run_name(bad), bad


def test_every_default_name_passes_the_validator(tmp_path):
    day = datetime.date(2026, 2, 28)
    for variant in ("lofop-n", "lofop-s-seg", "lofop-mbq-n", "lf-detr-n-q100", "lofop-n-v21"):
        name = naming.run_name(variant, tmp_path, today=day)
        assert naming.is_run_name(name), name
        assert naming.is_run_name(naming.run_name(variant, tmp_path, fine_tune_of=name,
                                                  today=day))


def test_start_refuses_names_off_the_convention_and_existing_runs(qtbot):
    state, page = _page(qtbot)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    page.run_name.setText("my-experiment")
    with pytest.raises(ValueError, match="DD-MM-YYYY"):
        page.config()
    page.run_name.setText("")
    assert naming.is_run_name(Path(page.config().run_dir).name)
    (state.runs_root / "n-01-01-2026").mkdir(parents=True)
    page.run_name.setText("n-01-01-2026")  # typed: an older run's name
    with pytest.raises(ValueError, match="already exists"):
        page.config()
