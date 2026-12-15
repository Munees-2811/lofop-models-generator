"""Issue #4: Stop ends the live loop and releases the camera."""

import numpy as np
import pytest

from conftest import FAKE_CUDA, make_state

cv2 = pytest.importorskip("cv2")


class FakeCapture:
    """A webcam that hands out grey frames and records release()."""

    opened: list["FakeCapture"] = []

    def __init__(self, target) -> None:
        self.target = target
        self.released = False
        self.reads = 0
        FakeCapture.opened.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - cv2 naming
        return not self.released

    def read(self):
        self.reads += 1
        return (not self.released), np.full((48, 64, 3), 128, np.uint8)

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def set(self, prop, value) -> bool:
        return True

    def release(self) -> None:
        self.released = True


@pytest.fixture
def page(qtbot, monkeypatch):
    from lmg.ui.pages.validate import ValidatePage

    FakeCapture.opened.clear()
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    widget = ValidatePage(make_state(FAKE_CUDA))
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def test_webcam_plays_and_stop_releases_it(qtbot, page):
    assert page.stop_button.isHidden()
    page.open("webcam", "0")
    camera = FakeCapture.opened[-1]
    assert camera.target == 0
    assert page.timer.isActive() and page.play_button.text() == "Pause"
    assert not page.stop_button.isHidden()
    qtbot.waitUntil(lambda: camera.reads > 2, timeout=5_000)

    page.stop_button.click()
    assert camera.released
    assert not page.timer.isActive()
    assert page.source is None and page.frame is None
    assert page.stop_button.isHidden() and not page.play_button.isEnabled()
    assert page.original.text() == "Original" and page.position.text() == ""
    assert page.predict_note.text() == "camera released"
    reads = camera.reads
    qtbot.wait(150)
    assert camera.reads == reads  # the loop is really over


def test_pause_keeps_the_camera_and_stop_still_releases(page):
    page.open("webcam", "0")
    camera = FakeCapture.opened[-1]
    page.play_button.click()  # Pause
    assert not page.timer.isActive() and not camera.released
    page.stop_source()
    assert camera.released


def test_switching_pages_releases_the_camera(page):
    page.open("webcam", "0")
    camera = FakeCapture.opened[-1]
    page.hide()
    assert camera.released and page.source is None


def test_closing_the_window_releases_the_camera(page):
    page.open("webcam", "0")
    camera = FakeCapture.opened[-1]
    page.shutdown()
    assert camera.released


def test_opening_another_source_releases_the_previous_camera(page, tmp_path):
    from PIL import Image

    page.open("webcam", "0")
    camera = FakeCapture.opened[-1]
    photo = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(photo)
    page.open("photo", str(photo))
    assert camera.released
    assert page.stop_button.isHidden()  # a photo has nothing to stop
