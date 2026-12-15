"""Shared widgets in MEDSCAN's style: cards, pills, stat strips, banners, pages."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lmg.ui import theme

# -- basics ---------------------------------------------------------------------------


def label(text: str = "", name: str = "", wrap: bool = False,
          selectable: bool = False) -> QLabel:
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    if selectable:
        widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


def button(text: str, name: str = "", slot: Callable | None = None, checkable: bool = False,
           tip: str = "") -> QPushButton:
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    widget.setCheckable(checkable)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip:
        widget.setToolTip(tip)
    if slot:
        widget.clicked.connect(slot)
    return widget


def _add(layout, item) -> None:
    if item is None:
        layout.addStretch(1)
    elif isinstance(item, int):
        layout.addSpacing(item)
    elif isinstance(item, (QHBoxLayout, QVBoxLayout, QGridLayout)):
        layout.addLayout(item)
    else:
        layout.addWidget(item)


def hbox(*items, spacing: int = 8, margins=(0, 0, 0, 0)) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(spacing)
    layout.setContentsMargins(*margins)
    for item in items:
        _add(layout, item)
    return layout


def vbox(*items, spacing: int = 8, margins=(0, 0, 0, 0)) -> QVBoxLayout:
    layout = QVBoxLayout()
    layout.setSpacing(spacing)
    layout.setContentsMargins(*margins)
    for item in items:
        _add(layout, item)
    return layout


def field(name: str, widget: QWidget) -> QVBoxLayout:
    """A small caption above an input."""
    return vbox(label(name, "FieldLabel"), widget, spacing=3)


def clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:
            clear(item.layout())


def pixmap_from_array(array) -> QPixmap:
    """An HxWx3 uint8 RGB array (or PIL image) as a QPixmap."""
    import numpy as np

    rgb = np.ascontiguousarray(np.asarray(array)[..., :3], dtype=np.uint8)
    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


#: Header and cell text alignment of every data table: left, vertically centred.
TABLE_ALIGNMENT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def align_table(table) -> None:
    """Left-align a table's header like its cells.

    Qt centres header text by default while cells are left-aligned, so in a
    stretched table every header looked shifted right of its column's values.
    The theme gives header sections and cells the same horizontal padding.
    """
    table.horizontalHeader().setDefaultAlignment(TABLE_ALIGNMENT)


def table_item(text: str):
    """A read-only, left-aligned table cell."""
    from PySide6.QtWidgets import QTableWidgetItem

    item = QTableWidgetItem(text)
    item.setTextAlignment(TABLE_ALIGNMENT)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


# -- pieces ---------------------------------------------------------------------------


class Pill(QLabel):
    """A tinted status pill: ok, warn, fail, info, grey, teal, navy."""

    def __init__(self, text: str = "", tone: str = "grey") -> None:
        super().__init__(text)
        self.setObjectName("Pill")
        self.tone = tone
        self.set(text, tone)

    def set(self, text: str, tone: str | None = None) -> None:
        self.tone = tone or self.tone
        bg, fg, border = theme.current().tones.get(self.tone, theme.current().tones["grey"])
        self.setText(text)
        self.setStyleSheet(f"background:{bg}; color:{fg}; border:1px solid {border};")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)


class Card(QFrame):
    """A white card with an optional title row (title, caption, a right widget)."""

    def __init__(self, title: str = "", caption: str = "", right: QWidget | None = None,
                 padding: int = 14) -> None:
        super().__init__()
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.caption_label: QLabel | None = None
        if title:
            head = QFrame()
            head.setObjectName("CardHead")
            row = QHBoxLayout(head)
            row.setContentsMargins(padding, 10, padding, 10)
            row.addWidget(label(title, "CardTitle"))
            row.addStretch(1)
            if caption:
                self.caption_label = label(caption, "CardCaption")
                row.addWidget(self.caption_label)
            if right is not None:
                row.addWidget(right)
            outer.addWidget(head)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(padding, padding, padding, padding)
        self.body.setSpacing(8)
        outer.addLayout(self.body)

    def set_caption(self, text: str) -> None:
        if self.caption_label is not None:
            self.caption_label.setText(text)


class StatStrip(QFrame):
    """A row of big numbers: (label, value, note) per cell."""

    def __init__(self, cells: Sequence[tuple[str, str, str]]) -> None:
        super().__init__()
        self.setObjectName("Card")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.values: list[QLabel] = []
        self.notes: list[QLabel] = []
        for index, (name, value, note) in enumerate(cells):
            cell = QFrame()
            cell.setObjectName("StatCell")
            cell.setProperty("first", "true" if index == 0 else "false")
            column = QVBoxLayout(cell)
            column.setContentsMargins(16, 12, 16, 12)
            column.setSpacing(2)
            column.addWidget(label(name, "StatLabel"))
            value_label, note_label = label(value, "StatValue"), label(note, "StatNote")
            column.addWidget(value_label)
            column.addWidget(note_label)
            self.values.append(value_label)
            self.notes.append(note_label)
            row.addWidget(cell, 1)

    def set(self, index: int, value: str, note: str | None = None,
            colour: str | None = None) -> None:
        self.values[index].setText(value)
        self.values[index].setStyleSheet(f"color:{colour};" if colour else "")
        if note is not None:
            self.notes[index].setText(note)


class Segmented(QWidget):
    """Exclusive toggle buttons (MEDSCAN's segmented control)."""

    changed = Signal(str)

    def __init__(self, options: Sequence[str], current: str = "") -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for option in options:
            item = button(option, "Seg", checkable=True)
            self.group.addButton(item)
            self.buttons[option] = item
            row.addWidget(item)
            item.clicked.connect(lambda _=False, o=option: self.changed.emit(o))
        self.set(current or options[0])

    def set(self, option: str) -> None:
        if option in self.buttons:
            self.buttons[option].setChecked(True)

    @property
    def value(self) -> str:
        return next((o for o, b in self.buttons.items() if b.isChecked()), "")


class Banner(QFrame):
    """A tinted message panel: ``error``, ``info`` or ``ok``, with optional details."""

    NAMES = {"error": "ErrorBanner", "info": "InfoBanner", "ok": "OkBanner"}

    def __init__(self, kind: str = "info", title: str = "", text: str = "",
                 details: str = "") -> None:
        super().__init__()
        self.setObjectName(self.NAMES[kind])
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 10, 14, 10)
        column.setSpacing(4)
        self.title = label(title, "BannerTitle", wrap=True)
        self.text = label(text, "Small", wrap=True, selectable=True)
        column.addWidget(self.title)
        column.addWidget(self.text)
        self.details = QPlainTextEdit()
        self.details.setObjectName("Doctor")
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(170)
        self.details.setVisible(bool(details))
        self.details.setPlainText(details)
        self.toggle = button("Show lofop doctor", "Link",
                             lambda: self._toggle_details())
        self.toggle.setVisible(bool(details))
        column.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        column.addWidget(self.details)
        self.details.setVisible(False)

    def _toggle_details(self) -> None:
        shown = not self.details.isVisible()
        self.details.setVisible(shown)
        self.toggle.setText("Hide lofop doctor" if shown else "Show lofop doctor")

    def set(self, title: str, text: str = "", details: str | None = None) -> None:
        self.title.setText(title)
        self.text.setText(text)
        if details is not None:
            self.details.setPlainText(details)
            self.toggle.setVisible(bool(details))


class Page(QWidget):
    """A title row with actions, then a scrolling body."""

    def __init__(self, title: str, caption: str = "", scroll: bool = True) -> None:
        super().__init__()
        self.setObjectName("Page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 0)
        outer.setSpacing(10)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addLayout(vbox(label(title, "PageTitle"), label(caption, "PageCaption"),
                            spacing=0))
        head.addStretch(1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(6)
        head.addLayout(self.actions)
        outer.addLayout(head)
        body = QWidget()
        body.setObjectName("PageBody")
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 0, 0, 16)
        self.body.setSpacing(12)
        if scroll:
            area = QScrollArea()
            area.setObjectName("PageScroll")
            area.setWidgetResizable(True)
            # the scroll area sizes its content from the minimum size unless the
            # content refuses to shrink: keep every card at its preferred height
            body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
            area.setWidget(body)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            outer.addWidget(area, 1)
        else:
            outer.addWidget(body, 1)

    def add_action(self, widget: QWidget) -> QWidget:
        self.actions.addWidget(widget)
        return widget

    def refresh(self) -> None:  # pages override
        pass


class TaskBar(QFrame):
    """Status, progress and a Cancel button for one background job.

    Hidden while idle. ``start(text)`` shows it with a busy bar; ``set``
    moves the bar to a fraction (or back to busy with ``None``); ``finish``
    and ``fail`` leave a one-line outcome and hide the bar.
    """

    cancel_requested = Signal()

    def __init__(self, cancel_text: str = "Cancel") -> None:
        super().__init__()
        self.setObjectName("TaskBar")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.text = label("", "Note", wrap=True)
        self.text.setMinimumWidth(220)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setRange(0, 0)
        self.percent = label("", "MonoSmall")
        self.cancel = button(cancel_text, "Danger", self.cancel_requested.emit)
        row.addWidget(self.text, 2)
        row.addWidget(self.bar, 3)
        row.addWidget(self.percent)
        row.addWidget(self.cancel)
        self.setVisible(False)

    @property
    def busy(self) -> bool:
        return self.cancel.isVisible() and not self.isHidden()

    def start(self, text: str) -> None:
        self.setVisible(True)
        self.bar.setVisible(True)
        self.cancel.setVisible(True)
        self.cancel.setEnabled(True)
        self.set(None, text)

    def set(self, fraction: float | None, text: str | None = None) -> None:
        if text is not None:
            self.text.setText(text)
        if fraction is None:
            self.bar.setRange(0, 0)
            self.percent.setText("")
        else:
            fraction = min(max(float(fraction), 0.0), 1.0)
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(fraction * 1000))
            self.percent.setText(f"{fraction * 100:.1f}%")

    def finish(self, text: str) -> None:
        self._outcome(text)

    def fail(self, text: str) -> None:
        self._outcome(text)

    def _outcome(self, text: str) -> None:
        self.text.setText(text)
        self.bar.setVisible(False)
        self.percent.setText("")
        self.cancel.setVisible(False)
        self.setVisible(bool(text))
