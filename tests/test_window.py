"""The main window, the CUDA banner and the Start button."""

import pytest

from conftest import FAKE_CUDA, NO_CUDA, make_state
from lmg.state import DatasetChoice
from lmg.ui.window import WORKSPACES, MainWindow


@pytest.fixture
def window(qtbot):
    def build(status=NO_CUDA):
        win = MainWindow(make_state(status))
        qtbot.addWidget(win)
        win.show()
        return win
    return build


def test_five_workspaces_and_navigation(window):
    win = window()
    assert [name for name, _ in WORKSPACES] == [
        "Datasets", "Train & Distill", "Live Dashboard", "Validate & Predict",
        "Export & Publish"]
    for name, _ in WORKSPACES:
        win.show_page(name)
        assert win.stack.currentWidget() is win.pages[name]
        assert win.nav[name].isChecked()


def test_no_cuda_disables_training_and_shows_doctor(window):
    win = window(NO_CUDA)
    page = win.pages["Train & Distill"]
    win.state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    win.show_page("Train & Distill")
    assert "NO CUDA" in win.badge.text() and win.badge.property("state") == "fail"
    assert not page.start_button.isEnabled()
    assert not page.resume_button.isEnabled()
    assert not page.gpu_banner.isHidden()
    assert "lofop" in page.gpu_banner.details.toPlainText().lower()
    page.start()  # a click that slips through is refused too
    assert not win.state.session.running
    assert "refused" in page.log.toPlainText()


def test_cuda_enables_training(window):
    win = window(FAKE_CUDA)
    page = win.pages["Train & Distill"]
    win.show_page("Train & Distill")
    assert page.gpu_banner.isHidden()
    assert not page.start_button.isEnabled()  # no dataset yet
    win.state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    assert page.start_button.isEnabled()
    assert "Test GPU" in win.badge.text() and win.badge.property("state") == "ok"


def test_start_without_a_real_gpu_is_refused_by_the_session(window):
    """The UI believes there is a GPU; the session's own gate still refuses."""
    win = window(FAKE_CUDA)
    page = win.pages["Train & Distill"]
    win.state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    win.state.session.require_cuda = lambda: (_ for _ in ()).throw(
        __import__("lmg.gpu", fromlist=["x"]).CudaRequiredError("no CUDA"))
    page.start()
    assert not win.state.session.running
    assert "refused" in page.log.toPlainText()


def test_training_defaults(window):
    win = window(FAKE_CUDA)
    page = win.pages["Train & Distill"]
    assert page.amp.isChecked()
    assert page.epochs.value() == 100 and not page.epochs.isEnabled()
    page.epoch_preset.buttons["300"].click()
    assert page.epochs.value() == 300
    page.epoch_preset.buttons["Custom"].click()
    assert page.epochs.isEnabled()
    page.batch.setValue(8)
    page.accum.setValue(4)
    assert "32" in page.effective.text()
    teachers = [page.teacher.itemData(i) for i in range(page.teacher.count())]
    assert teachers == ["rtdetr-l", "rtdetr-x", "rfdetr-medium", "rfdetr-large"]


def test_config_from_the_form(window, studio_home):
    win = window(FAKE_CUDA)
    page = win.pages["Train & Distill"]
    win.state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a", "b"], 4))
    page.student.setCurrentIndex(page.student.findData("lf-detr-n"))
    page.use_teacher.setChecked(True)
    page.run_name.setText("lf-detr-n-01-01-2026")  # a typed name follows the convention
    config = page.config()
    assert config.student == "lf-detr-n" and config.teacher == "rtdetr-l"
    assert config.distill_soft is False  # LF-DETR has no dense head
    assert config.distill_box is True
    assert config.amp is True and config.class_names == ["a", "b"]
    assert config.run_dir == str(studio_home / "runs" / "lf-detr-n-01-01-2026")


def test_theme_toggle(window):
    win = window()
    win.toggle_theme()
    assert win.state.theme == "dark"
    win.toggle_theme()
    assert win.state.theme == "light"
