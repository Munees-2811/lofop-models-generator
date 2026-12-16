"""The main window: title row with the GPU badge, sidebar, workspaces."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lmg import __version__, gpu
from lmg.charts.live import BarChart, LiveChart
from lmg.state import AppState
from lmg.ui import theme
from lmg.ui.components import Pill, button, label

WORKSPACES = (
    ("Datasets", "DATA"),
    ("Train & Distill", "BUILD"),
    ("Live Dashboard", "BUILD"),
    ("Validate & Predict", "CHECK"),
    ("Export & Publish", "SHIP"),
)


def logo_pixmap(size: int = 28) -> QPixmap:
    """A rounded square with a detection box and its corner marks - drawn, not a bitmap."""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#FFFFFF"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
    p.setBrush(QColor(theme.NAVY))
    inset = size * 0.22
    p.drawRect(QRectF(inset, inset, size - 2 * inset, size - 2 * inset))
    p.setBrush(QColor("#FFFFFF"))
    inner = size * 0.34
    p.drawRect(QRectF(inner, inner, size - 2 * inner, size - 2 * inner))
    p.setBrush(QColor(theme.RED))
    dot = size * 0.14
    p.drawEllipse(QRectF(size / 2 - dot / 2, size / 2 - dot / 2, dot, dot))
    p.end()
    return pixmap


class MainWindow(QMainWindow):
    def __init__(self, state: AppState | None = None) -> None:
        super().__init__()
        self.state = state or AppState()
        self.setWindowTitle(f"LOFOP Models Generator v{__version__}")
        self.resize(1480, 940)
        root = QWidget()
        column = QVBoxLayout(root)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self._header())
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._sidebar())
        self.stack = QStackedWidget()
        self.stack.setObjectName("Stack")
        row.addWidget(self.stack, 1)
        column.addLayout(row, 1)
        self.setCentralWidget(root)

        self.pages: dict[str, QWidget] = {}
        for name, _ in WORKSPACES:
            page = self._make_page(name)
            self.pages[name] = page
            self.stack.addWidget(page)
        self.state.gpu_changed.connect(self._update_badge)
        self._update_badge(self.state.gpu)
        self.show_page(WORKSPACES[0][0])

    # -- chrome ---------------------------------------------------------------------

    def _header(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Header")
        frame.setFixedHeight(52)
        row = QHBoxLayout(frame)
        row.setContentsMargins(16, 0, 16, 0)
        row.setSpacing(10)
        logo = label()
        logo.setPixmap(logo_pixmap(28))
        row.addWidget(logo)
        row.addWidget(label("LOFOP", "Wordmark"))
        tag = label("MODELS GENERATOR", "WorkspaceTag")
        tag.setFixedHeight(20)
        row.addWidget(tag, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        row.addWidget(label(f"v{__version__}", "ProjectCode"))
        self.badge = QToolButton()
        self.badge.setObjectName("GpuBadge")
        self.badge.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.badge)
        menu.addAction("Refresh GPU status", self.state.refresh_gpu)
        menu.addAction("Build native CUDA ops (nvcc)", self._build_cuda_ops)
        menu.addAction("Show lofop doctor", self._show_doctor)
        self.badge.setMenu(menu)
        row.addWidget(self.badge)
        self.theme_button = QToolButton()
        self.theme_button.setObjectName("HeaderIcon")
        self.theme_button.setToolTip("Switch light / dark theme")
        self.theme_button.setText("◐")
        self.theme_button.clicked.connect(self.toggle_theme)
        row.addWidget(self.theme_button)
        return frame

    def _sidebar(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Sidebar")
        frame.setFixedWidth(220)
        column = QVBoxLayout(frame)
        column.setContentsMargins(0, 6, 0, 0)
        column.setSpacing(0)
        self.nav_group = QButtonGroup(self)
        self.nav: dict[str, object] = {}
        section = None
        for name, group in WORKSPACES:
            if group != section:
                column.addWidget(label(group, "SideSection"))
                section = group
            item = button(name.replace("&", "&&"), "Nav", checkable=True)
            item.clicked.connect(lambda _=False, n=name: self.show_page(n))
            self.nav_group.addButton(item)
            self.nav[name] = item
            column.addWidget(item)
        column.addStretch(1)
        self.side_foot = label("", "SideFoot", wrap=True)
        column.addWidget(self.side_foot)
        return frame

    def _make_page(self, name: str) -> QWidget:
        from lmg.ui.pages import dashboard, datasets, export, train, validate

        factory = {
            "Datasets": datasets.DatasetsPage, "Train & Distill": train.TrainPage,
            "Live Dashboard": dashboard.DashboardPage,
            "Validate & Predict": validate.ValidatePage,
            "Export & Publish": export.ExportPage,
        }[name]
        page = factory(self.state)
        if hasattr(page, "navigate"):
            page.navigate.connect(self.show_page)
        return page

    # -- actions ----------------------------------------------------------------------

    def show_page(self, name: str) -> None:
        if name not in self.pages:
            return
        self.nav[name].setChecked(True)
        page = self.pages[name]
        self.stack.setCurrentWidget(page)
        if hasattr(page, "refresh"):
            page.refresh()

    def _update_badge(self, status: gpu.GpuStatus) -> None:
        self.badge.setText(("● " if status.cuda else "▲ ") + status.badge)
        self.badge.setProperty("state", "ok" if status.cuda else "fail")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        tip = (f"{status.name} · compute {status.capability} · CUDA {status.cuda_version} · "
               f"torch {status.torch_version}" if status.cuda else status.reason or "")
        self.badge.setToolTip(tip)
        self.side_foot.setText(
            f"device  {'cuda' if status.cuda else 'none (training off)'}\n"
            f"ops     {status.ops_backend}\n"
            f"torch   {status.torch_version or '—'}"
        )

    def _build_cuda_ops(self) -> None:
        if gpu.nvcc_path() is None:
            QMessageBox.information(self, "Native CUDA ops",
                                    "nvcc was not found on PATH or in CUDA_HOME. Training "
                                    "still runs on CUDA through PyTorch; install the CUDA "
                                    "toolkit to build LOFOP's native CUDA kernels.")
            return
        backend = gpu.activate_native_cuda()
        self.state.refresh_gpu()
        QMessageBox.information(self, "Native CUDA ops", f"Active ops backend: {backend}")

    def _show_doctor(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("lofop doctor")
        box.setText("<b>lofop doctor</b>")
        box.setDetailedText(gpu.doctor_report())
        box.exec()

    def toggle_theme(self) -> None:
        self.set_theme("dark" if self.state.theme == "light" else "light")

    def set_theme(self, name: str) -> None:
        app = QApplication.instance()
        theme.apply(app, name)
        self.state.theme = name
        # Inline-styled pieces pick up the new palette by hand.
        for pill in self.findChildren(Pill):
            pill.set(pill.text())
        for chart in self.findChildren(LiveChart) + self.findChildren(BarChart):
            chart.restyle()
        self.state.theme_changed.emit(name)

    def closeEvent(self, event) -> None:  # noqa: D401 - Qt override
        if self.state.session.running:
            answer = QMessageBox.question(
                self, "Training in progress",
                "A training run is in progress. Pause it (saving last.pt after this step) "
                "and quit?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.state.session.pause(immediate=True)
            self.state.session.wait(600_000)
        from lmg.workers.process import ProcessJob

        ProcessJob.cancel_all()  # downloads resume next time; nothing else is lost
        for page in self.pages.values():  # short in-thread jobs (checkpoint reads)
            if hasattr(page, "shutdown"):
                page.shutdown()
        super().closeEvent(event)


__all__ = ["MainWindow", "WORKSPACES", "logo_pixmap"]
