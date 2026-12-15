"""Issue #2: the mouse wheel scrolls the Datasets and Live Dashboard pages."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea

from conftest import FAKE_CUDA, make_state
from lmg.charts.live import BarChart, LiveChart
from lmg.ui.components import Page


def page_scrollbar(page):
    return page.findChild(QScrollArea, "PageScroll").verticalScrollBar()


def wheel_over(qtbot, page, widget, *, ctrl=False):
    """Turn the wheel one notch down over the visible part of ``widget``.

    Goes through the window system (``QTest.wheelEvent``), so Qt hands an
    ignored event on to the parents exactly as a real mouse would.
    """
    area = page.findChild(QScrollArea, "PageScroll")
    area.ensureWidgetVisible(widget, 0, 0)
    qtbot.wait(10)
    top_left = widget.mapTo(page, QPoint(0, 0))
    visible = QRect(top_left, widget.size()).intersected(page.rect())
    assert not visible.isEmpty()
    modifiers = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    QTest.wheelEvent(page.windowHandle(), QPointF(visible.center()), QPoint(0, -120),
                     QPoint(), modifiers)
    qtbot.wait(10)


def show(qtbot, page, size=(900, 600)):
    qtbot.addWidget(page)
    page.resize(*size)
    page.show()
    qtbot.waitExposed(page)


@pytest.mark.parametrize("chart", [lambda: LiveChart("loss"), lambda: BarChart("AP")])
def test_wheel_over_a_chart_scrolls_the_page(qtbot, chart):
    page = Page("charts")
    widgets = [chart() for _ in range(4)]
    for widget in widgets:
        widget.setMinimumHeight(400)
        widget.setFixedHeight(400)
        page.body.addWidget(widget)
    show(qtbot, page)
    bar = page_scrollbar(page)
    assert bar.maximum() > 0
    bar.setValue(0)
    wheel_over(qtbot, page, widgets[0])
    assert bar.value() > 0


def test_ctrl_wheel_zooms_a_live_chart_instead(qtbot):
    page = Page("charts")
    chart = LiveChart("loss")
    chart.set_series("total", [1, 2, 3, 4], [4.0, 3.0, 2.0, 1.0])
    chart.setFixedHeight(400)
    page.body.addWidget(chart)
    page.body.addWidget(LiveChart("filler"))
    page.body.itemAt(1).widget().setFixedHeight(600)
    show(qtbot, page)
    bar = page_scrollbar(page)
    bar.setValue(0)
    before = chart.getPlotItem().getViewBox().viewRange()
    wheel_over(qtbot, page, chart, ctrl=True)
    assert bar.value() == 0
    assert chart.getPlotItem().getViewBox().viewRange() != before


def test_bar_chart_grows_with_its_rows():
    chart = BarChart("classes", height=None)
    items = [(f"class {i}", float(i + 1)) for i in range(80)]
    chart.set_items(items, scores=False)
    assert chart.height() == BarChart.FRAME_HEIGHT + 80 * BarChart.ROW_HEIGHT
    capped = BarChart("classes", height=700)
    capped.set_items(items, scores=False)
    assert capped.height() == 700


def test_datasets_page_shows_every_class_and_scrolls(qtbot):
    from lmg.ui.pages.datasets import DatasetsPage

    page = DatasetsPage(make_state(FAKE_CUDA))
    show(qtbot, page, (1100, 700))
    names = [f"class{i}" for i in range(80)]
    stats = SimpleNamespace(num_images=128, num_annotations=929, boxes_per_image_mean=7.3,
                            num_categories=80, images_without_annotations=2,
                            per_category={name: 80 - i for i, name in enumerate(names)})
    report = SimpleNamespace(issues=[], summary=lambda: "")
    page.pending = ("coco128", "coco128")
    page._checked({"splits": {"train": {"stats": stats, "report": report}},
                   "class_names": names})
    chart = page.distribution
    labels = chart.getPlotItem().getAxis("left")._tickLevels[0]
    assert len(labels) == 80
    assert chart.height() >= 80 * BarChart.ROW_HEIGHT
    bar = page_scrollbar(page)
    bar.setValue(0)
    wheel_over(qtbot, page, chart)
    assert bar.value() > 0


def test_dashboard_scrolls_over_its_charts(qtbot):
    from lmg.ui.pages.dashboard import DashboardPage

    page = DashboardPage(make_state(FAKE_CUDA))
    show(qtbot, page)
    bar = page_scrollbar(page)
    assert bar.maximum() > 0
    for chart in page.charts[:3]:
        bar.setValue(0)
        wheel_over(qtbot, page, chart)
        assert bar.value() > 0, chart.title
