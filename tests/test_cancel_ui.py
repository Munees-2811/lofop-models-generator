"""Cancel buttons and progress in the workspaces (worker functions replaced by stand-ins)."""

import jobs_helpers
from conftest import FAKE_CUDA, make_state
from lmg import tasks
from lmg.state import DatasetChoice


def test_hub_tiles_follow_prepared_datasets(qtbot, monkeypatch):
    import lofop.data.hub as hub

    from lmg.ui.pages.datasets import DatasetsPage

    monkeypatch.setattr(hub, "prepared_dataset",
                        lambda name, root=None: object() if name == "coco128" else None)
    page = DatasetsPage(make_state())
    qtbot.addWidget(page)
    assert page.tiles["coco128"].use.isEnabled()
    assert page.tiles["coco128"].status.text() == "ready"
    assert not page.tiles["coco"].use.isEnabled()


def test_download_progress_cancel_and_resume(qtbot, monkeypatch):
    from lmg.ui.pages.datasets import DatasetsPage

    monkeypatch.setattr(tasks, "download_dataset", jobs_helpers.fake_download)
    page = DatasetsPage(make_state())
    qtbot.addWidget(page)
    page.show()
    tile = page.tiles["coco"]
    page.download("coco")
    assert tile.cancel.isVisible() and not tile.download.isVisible()
    assert not page.tiles["voc"].download.isEnabled()  # one download at a time
    qtbot.waitUntil(lambda: "downloading" in tile.status.text(), timeout=60_000)
    qtbot.waitUntil(lambda: "MB of 10.0 MB" in tile.detail.text(), timeout=10_000)
    assert tile.bar.maximum() == 1000 and tile.bar.value() > 0
    tile.cancel.click()
    assert not page.download_job.running
    assert tile.status.text() == "paused"
    assert tile.download.text() == "Resume download" and tile.download.isVisible()
    assert "Resume continues" in tile.detail.text()
    assert page.tiles["voc"].download.isEnabled()


def test_check_can_be_cancelled(qtbot, monkeypatch):
    from lmg.ui.pages.datasets import DatasetsPage

    monkeypatch.setattr(tasks, "check_dataset", jobs_helpers.slow)
    page = DatasetsPage(make_state())
    qtbot.addWidget(page)
    page.show()
    page.load("mine", {"format": "coco", "train_source": "x.json"})
    assert page.check_bar.isVisible() and page.check_bar.cancel.isVisible()
    page.check_bar.cancel.click()
    assert not page.job.running
    assert "cancelled" in page.check_bar.text.text()
    assert not page.use_button.isEnabled()


def test_evaluation_can_be_cancelled(qtbot, monkeypatch, studio_home):
    from lmg.ui.pages.validate import ValidatePage

    monkeypatch.setattr(tasks, "evaluate", jobs_helpers.slow)
    state = make_state(FAKE_CUDA)
    state.set_dataset(DatasetChoice("shapes", {"format": "coco"}, ["a"], 4))
    page = ValidatePage(state)
    qtbot.addWidget(page)
    page.show()
    assert page.no_results.isVisible() and not page.results.isVisible()
    page.eval_picker.set_path(str(studio_home / "run" / "best.pt"))
    page.run_evaluate()
    assert not page.eval_button.isEnabled() and page.eval_bar.cancel.isVisible()
    qtbot.waitUntil(lambda: "tick" in page.eval_bar.text.text(), timeout=60_000)
    page.eval_bar.cancel.click()
    assert page.eval_button.isEnabled()
    assert page.eval_bar.text.text() == "evaluation cancelled"
    assert not page.results.isVisible()


def test_benchmark_can_be_cancelled(qtbot, monkeypatch):
    from lmg.ui.pages.dashboard import DashboardPage

    monkeypatch.setattr(tasks, "benchmark", jobs_helpers.slow)
    page = DashboardPage(make_state(FAKE_CUDA))
    qtbot.addWidget(page)
    page.picker.set_path("x.pt")
    page.run_benchmark()
    assert not page.bench_button.isEnabled()
    page.bench_bar.cancel.click()
    assert page.bench_button.isEnabled() and page.table.rowCount() == 0


def test_export_and_publish_can_be_cancelled(qtbot, monkeypatch):
    from lmg.ui.pages.export import ExportPage

    monkeypatch.setattr(tasks, "export_model", jobs_helpers.slow)
    monkeypatch.setattr(tasks, "publish", jobs_helpers.slow)
    page = ExportPage(make_state())
    qtbot.addWidget(page)
    page.show()
    page.picker.set_path("run/best.pt")
    page.run_export()
    assert not page.export_button.isEnabled() and not page.publish_button.isEnabled()
    page.task_bar.cancel.click()
    assert page.export_button.isEnabled() and "cancelled" in page.task_bar.text.text()
    page.token.setText("secret")
    page.run_publish()
    page.task_bar.cancel.click()
    assert page.publish_button.isEnabled()
    assert not page.open_folder.isVisible()


def test_closing_the_window_stops_workers(qtbot, monkeypatch):
    from lmg.ui.window import MainWindow
    from lmg.workers.process import ProcessJob

    window = MainWindow(make_state())
    qtbot.addWidget(window)
    job = ProcessJob(jobs_helpers.slow).start()
    window.close()
    assert job.state == "cancelled" and not job.process.is_alive()
