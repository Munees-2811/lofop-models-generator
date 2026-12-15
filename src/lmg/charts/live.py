"""Live charts (pyqtgraph) and tables styled like MEDSCAN's charts.

Every widget here follows the current theme (:func:`lmg.ui.theme.current`)
and re-colours itself in :meth:`restyle` when the theme changes. ``None``
values are drawn as gaps (pyqtgraph's ``connect="finite"``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QHeaderView,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
)

from lmg.ui import theme

pg.setConfigOptions(antialias=True, foreground=theme.G[500])


def _array(values: Sequence[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


class PageScrollMixin:
    """Let the mouse wheel scroll the page a chart sits on.

    A pyqtgraph view takes every wheel event to zoom, so a page made mostly of
    charts could not be scrolled with the wheel. Here the wheel scrolls the
    page; charts that allow it zoom with Ctrl+wheel.
    """

    #: Ctrl+wheel zooms the chart (otherwise the wheel only ever scrolls).
    wheel_zoom = False

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.wheel_zoom and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
            return
        event.ignore()  # Qt hands an ignored wheel event on to the parent widgets


class LiveChart(PageScrollMixin, pg.PlotWidget):
    """Lines that grow as training reports; one per named series.

    The wheel scrolls the page; Ctrl+wheel zooms the chart.
    """

    wheel_zoom = True

    def __init__(self, title: str = "", y_label: str = "", x_label: str = "epoch",
                 height: int = 220, log_y: bool = False, percent: bool = False) -> None:
        super().__init__()
        self.setMinimumHeight(height)
        self.setMenuEnabled(False)
        self.title, self.y_label, self.x_label = title, y_label, x_label
        self.percent = percent
        self.curves: dict[str, pg.PlotDataItem] = {}
        self.colours: dict[str, str] = {}
        item = self.getPlotItem()
        item.showGrid(x=True, y=True, alpha=0.25)
        item.setLogMode(y=log_y)
        self.legend = item.addLegend(offset=(-8, 8), labelTextSize="8pt")
        if percent:
            item.setYRange(0, 1, padding=0.02)
        self.restyle()

    def restyle(self) -> None:
        palette = theme.current()
        self.setBackground(palette.chart_background)
        item = self.getPlotItem()
        font = QFont("JetBrains Mono", 8)
        for side in ("left", "bottom"):
            axis = item.getAxis(side)
            axis.setPen(pg.mkPen(palette.chart_grid))
            axis.setTextPen(pg.mkPen(palette.chart_axis))
            axis.setStyle(tickFont=font)
            axis.enableAutoSIPrefix(False)
        item.setTitle(f"<span style='color:{palette.text_soft}; font-size:9pt; "
                      f"font-weight:600'>{self.title}</span>")
        item.setLabel("left", self.y_label, color=palette.chart_axis, size="8pt")
        item.setLabel("bottom", self.x_label, color=palette.chart_axis, size="8pt")
        self.legend.setLabelTextColor(palette.text_soft)
        background = QColor(palette.chart_background)
        background.setAlpha(215)
        self.legend.setBrush(QBrush(background))

    def set_series(self, name: str, x: Sequence[float], y: Sequence[float | None],
                   colour: str | None = None, dash: bool = False, width: float = 1.8) -> None:
        if name not in self.curves:
            colour = colour or theme.SERIES[len(self.curves) % len(theme.SERIES)]
            self.colours[name] = colour
            pen = pg.mkPen(colour, width=width,
                           style=Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine)
            self.curves[name] = self.plot([], [], name=name, pen=pen, connect="finite")
        ys = _array(y)
        xs = np.asarray(list(x)[: len(ys)], dtype=float)
        self.curves[name].setData(xs, ys[: len(xs)], connect="finite")

    def has_data(self) -> bool:
        return any(curve.xData is not None and len(curve.xData) for curve in self.curves.values())

    def clear_series(self) -> None:
        for curve in self.curves.values():
            curve.setData([], [])


class BarChart(PageScrollMixin, pg.PlotWidget):
    """Horizontal bars, e.g. per-class AP@50.

    The chart is as tall as its bars need (:data:`ROW_HEIGHT` per bar, so
    labels never overlap) up to ``height``; ``height=None`` never caps it, and
    the page scrolls through a long chart instead.
    """

    #: Pixels per bar: room for one axis label in the 8 pt font.
    ROW_HEIGHT = 22
    #: Title and bottom axis.
    FRAME_HEIGHT = 70

    def __init__(self, title: str = "", height: int | None = 260) -> None:
        super().__init__()
        self.title = title
        self.max_height = height
        self.setFixedHeight(120)
        self.setMenuEnabled(False)
        self.getPlotItem().getViewBox().setMouseEnabled(x=False, y=False)
        self.bars: pg.BarGraphItem | None = None
        self.getPlotItem().hideButtons()
        self.restyle()

    def restyle(self) -> None:
        palette = theme.current()
        self.setBackground(palette.chart_background)
        item = self.getPlotItem()
        for side in ("left", "bottom"):
            axis = item.getAxis(side)
            axis.setPen(pg.mkPen(palette.chart_grid))
            axis.setTextPen(pg.mkPen(palette.chart_axis))
            axis.setStyle(tickFont=QFont("JetBrains Mono", 8))
            axis.enableAutoSIPrefix(False)
        item.setTitle(f"<span style='color:{palette.text_soft}; font-size:9pt; "
                      f"font-weight:600'>{self.title}</span>")

    def set_items(self, items: Sequence[tuple[str, float]], *, scores: bool = True) -> None:
        """Draw ``(name, value)`` bars, top to bottom.

        ``scores`` values are in [0, 1] and coloured by level (red below 0.25,
        amber below 0.5); otherwise they are counts, scaled to the largest.
        """
        item = self.getPlotItem()
        if self.bars is not None:
            item.removeItem(self.bars)
            self.bars = None
        if not items:
            return
        items = list(items)[::-1]  # first item on top
        names = [name for name, _ in items]
        values = [float(value) for _, value in items]
        ys = np.arange(len(items))
        if scores:
            colours = [QColor(theme.RED if v < 0.25 else theme.AMBER if v < 0.5
                              else theme.NAVY_LIGHT) for v in values]
        else:
            colours = [QColor(theme.NAVY_LIGHT)] * len(values)
        self.bars = pg.BarGraphItem(x0=0, y=ys, height=0.6, width=values,
                                    brushes=[QBrush(c) for c in colours], pen=None)
        item.addItem(self.bars)
        item.getAxis("left").setTicks([list(zip(ys, names, strict=True))])
        item.setXRange(0, 1 if scores else max(max(values), 1.0), padding=0.02)
        self.setFixedHeight(self.height_for(len(items)))
        item.setYRange(-0.6, len(items) - 0.4, padding=0)


    def height_for(self, count: int) -> int:
        """The chart height for ``count`` bars."""
        wanted = self.FRAME_HEIGHT + self.ROW_HEIGHT * count
        return int(wanted if self.max_height is None else min(self.max_height, wanted))


class _HeatDelegate(QStyledItemDelegate):
    """Paints each cell's heat colour itself: a stylesheet ``::item`` rule would hide it."""

    def paint(self, painter, option, index) -> None:
        colour = index.data(Qt.ItemDataRole.BackgroundRole)
        if colour is not None:
            painter.fillRect(option.rect, colour)
        super().paint(painter, option, index)


class MatrixTable(QTableWidget):
    """A confusion matrix as a heat-mapped table (rows: truth, columns: predicted)."""

    def __init__(self) -> None:
        super().__init__(0, 0)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.setMinimumHeight(260)
        self.setItemDelegate(_HeatDelegate(self))

    def set_matrix(self, names: Sequence[str], matrix: Sequence[Sequence[int]]) -> None:
        size = len(names)
        self.setRowCount(size)
        self.setColumnCount(size)
        self.setHorizontalHeaderLabels(list(names))
        self.setVerticalHeaderLabels(list(names))
        peak = max([max(row) for row in matrix if len(row)] + [1])
        accent = QColor(theme.NAVY_LIGHT)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                cell = QTableWidgetItem(str(int(value)))
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                share = float(value) / peak
                if value:
                    colour = QColor(accent)
                    colour.setAlphaF(0.12 + 0.78 * share)
                    cell.setBackground(colour)
                    if share > 0.55:
                        cell.setForeground(QColor("#FFFFFF"))
                self.setItem(i, j, cell)
