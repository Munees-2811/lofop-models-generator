"""The look, carried over from MEDSCAN's design language.

A near-black title row and a dark sidebar beside a warm page (#F0EFEB) in the
light theme; navy #1E3A5F for anything pressable; Tailwind greys; tinted
status pills (blue, green, amber, red, teal); Inter for text and JetBrains
Mono for anything a machine wrote (numbers, paths, logs). The dark theme keeps
the same chrome and accent and inverts the page and card surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"

NAVY = "#1E3A5F"
NAVY_DARK = "#16305A"
NAVY_LIGHT = "#3B6EA8"
HEADER = "#18181B"
SIDEBAR = "#222226"
AMBER = "#CD881A"
RED = "#DC2626"
GREEN = "#16A34A"
TEAL = "#0F766E"
FONT = '"Inter", "Segoe UI", "DejaVu Sans", Arial, sans-serif'
MONO = '"JetBrains Mono", "Consolas", "DejaVu Sans Mono", monospace'
G = {50: "#F9FAFB", 100: "#F3F4F6", 200: "#E5E7EB", 300: "#D1D5DB", 400: "#9CA3AF",
     500: "#6B7280", 600: "#4B5563", 700: "#374151", 800: "#1F2937", 900: "#111827"}
#: Series colours for charts (MEDSCAN's, checked for contrast on both surfaces).
SERIES = ("#3B6EA8", "#0F766E", "#CD881A", "#DC2626", "#7C3AED", "#2563EB", "#64748B", "#DB2777")


@dataclass(frozen=True)
class Palette:
    """The colours that differ between the light and the dark theme."""

    name: str
    page: str
    card: str
    card_border: str
    divider: str
    text: str
    text_soft: str
    text_faint: str
    input: str
    input_border: str
    hover: str
    selected: str
    selected_text: str
    tones: dict[str, tuple[str, str, str]]
    chart_background: str
    chart_axis: str
    chart_grid: str


LIGHT = Palette(
    "light", page="#F0EFEB", card="#FFFFFF", card_border=G[200], divider=G[100],
    text=G[900], text_soft=G[600], text_faint=G[400], input="#FFFFFF", input_border=G[300],
    hover=G[50], selected="#EFF6FF", selected_text=NAVY,
    tones={"ok": ("#F0FDF4", "#15803D", "#BBF7D0"), "warn": ("#FFFBEB", "#B45309", "#FDE68A"),
           "fail": ("#FEF2F2", "#B91C1C", "#FECACA"), "info": ("#EFF6FF", "#1D4ED8", "#BFDBFE"),
           "grey": (G[100], G[600], G[100]), "teal": ("#F0FDFA", TEAL, "#99F6E4"),
           "navy": (NAVY, "#FFFFFF", NAVY)},
    chart_background="#FFFFFF", chart_axis=G[500], chart_grid=G[200],
)

DARK = Palette(
    "dark", page="#121214", card="#1B1B1F", card_border="#2C2C33", divider="#26262C",
    text="#ECECEF", text_soft="#A1A1AA", text_faint="#71717A", input="#232329",
    input_border="#3A3A42", hover="#24242A", selected="#1E2A3D", selected_text="#93C5FD",
    tones={"ok": ("#0F2A1A", "#4ADE80", "#14532D"), "warn": ("#2B2111", "#FBBF24", "#78350F"),
           "fail": ("#2D1414", "#F87171", "#7F1D1D"), "info": ("#14213A", "#93C5FD", "#1E3A8A"),
           "grey": ("#26262C", "#A1A1AA", "#26262C"), "teal": ("#0B2624", "#5EEAD4", "#134E4A"),
           "navy": (NAVY_LIGHT, "#FFFFFF", NAVY_LIGHT)},
    chart_background="#1B1B1F", chart_axis="#A1A1AA", chart_grid="#2C2C33",
)

PALETTES = {"light": LIGHT, "dark": DARK}
_current = LIGHT


def current() -> Palette:
    return _current


def stylesheet(p: Palette) -> str:
    check = (ASSETS / "check.svg").as_posix()
    return f"""
QWidget {{ font-family: {FONT}; font-size: 13px; color: {p.text}; }}
QMainWindow, QWidget#Page, QScrollArea#PageScroll, QWidget#PageBody, QStackedWidget#Stack {{
    background: {p.page}; }}
QDialog, QMessageBox {{ background: {p.card}; }}
QToolTip {{ background: {G[900]}; color: #FFFFFF; border: none; padding: 4px 8px; font-size: 12px; }}

/* title row */
QFrame#Header {{ background: {HEADER}; }}
QFrame#Header QLabel {{ color: #FFFFFF; background: transparent; }}
QLabel#Wordmark {{ font-size: 15px; font-weight: 700; letter-spacing: 4px; }}
QLabel#WorkspaceTag {{ font-size: 9px; font-weight: 500; letter-spacing: 1.5px;
    color: rgba(255,255,255,0.6); border: 1px solid rgba(255,255,255,0.3); padding: 2px 8px; }}
QFrame#Header QLabel#ProjectCode {{ font-family: {MONO}; font-size: 12px; color: {G[400]}; }}
QToolButton#GpuBadge {{ font-family: {MONO}; font-size: 12px; color: #E4E4E7;
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.14);
    border-radius: 14px; padding: 3px 12px; }}
QToolButton#GpuBadge[state="fail"] {{ color: #FCA5A5; border-color: rgba(248,113,113,0.6);
    background: rgba(220,38,38,0.18); }}
QToolButton#GpuBadge:hover {{ background: rgba(255,255,255,0.12); }}
QToolButton#HeaderIcon {{ background: transparent; border: none; color: #FFFFFF;
    font-size: 15px; padding: 2px 6px; }}

/* sidebar */
QFrame#Sidebar {{ background: {SIDEBAR}; border-right: 1px solid rgba(255,255,255,0.08); }}
QFrame#Sidebar QLabel {{ background: transparent; }}
QLabel#SideSection {{ font-family: {MONO}; font-size: 10px; letter-spacing: 1.5px;
    color: {G[500]}; padding: 14px 16px 6px 16px; }}
QPushButton#Nav {{ color: {G[400]}; font-size: 13px; text-align: left; background: transparent;
    border: none; border-left: 3px solid transparent; border-radius: 0;
    padding: 10px 14px 10px 15px; }}
QPushButton#Nav:hover {{ color: {G[200]}; background: rgba(255,255,255,0.04); }}
QPushButton#Nav:checked {{ color: #FFFFFF; font-weight: 600; border-left: 3px solid #FFFFFF;
    background: rgba(255,255,255,0.07); }}
QLabel#NavBadge {{ background: {NAVY}; color: #FFFFFF; border-radius: 2px; font-family: {MONO};
    font-size: 10px; font-weight: 500; padding: 1px 5px; }}
QLabel#SideFoot {{ font-family: {MONO}; font-size: 10px; color: {G[500]}; padding: 10px 16px; }}

/* banners */
QFrame#ErrorBanner {{ background: {p.tones['fail'][0]}; border: 1px solid {p.tones['fail'][2]};
    border-left: 4px solid {RED}; border-radius: 6px; }}
QFrame#InfoBanner {{ background: {p.tones['info'][0]}; border: 1px solid {p.tones['info'][2]};
    border-left: 4px solid {NAVY_LIGHT}; border-radius: 6px; }}
QFrame#OkBanner {{ background: {p.tones['ok'][0]}; border: 1px solid {p.tones['ok'][2]};
    border-left: 4px solid {GREEN}; border-radius: 6px; }}
QFrame#ErrorBanner QLabel, QFrame#InfoBanner QLabel, QFrame#OkBanner QLabel {{
    background: transparent; }}
QLabel#BannerTitle {{ font-size: 13px; font-weight: 600; }}
QPlainTextEdit#Doctor {{ font-family: {MONO}; font-size: 11px; background: {p.card};
    border: 1px solid {p.card_border}; }}

/* pages */
QLabel#PageTitle {{ font-size: 20px; font-weight: 600; }}
QLabel#PageCaption {{ font-family: {MONO}; font-size: 11px; color: {p.text_faint}; }}
QLabel#Note {{ font-size: 12px; color: {p.text_soft}; }}
QLabel#Mono {{ font-family: {MONO}; font-size: 12px; color: {p.text_soft}; }}
QLabel#MonoSmall {{ font-family: {MONO}; font-size: 11px; color: {p.text_faint}; }}
QLabel#Faint {{ font-size: 11px; color: {p.text_faint}; }}
QLabel#Small {{ font-size: 12px; color: {p.text_soft}; }}
QLabel#FieldLabel {{ font-size: 12px; color: {p.text_soft}; }}
QLabel#SectionLabel {{ font-family: {MONO}; font-size: 11px; letter-spacing: 1px;
    color: {p.text_soft}; font-weight: 600; }}
QFrame#Card {{ background: {p.card}; border: 1px solid {p.card_border}; border-radius: 4px; }}
QFrame#Card QLabel, QFrame#Card QCheckBox {{ background: transparent; }}
QFrame#CardHead {{ border: none; border-bottom: 1px solid {p.divider}; background: transparent; }}
QLabel#CardTitle {{ font-size: 14px; font-weight: 600; }}
QLabel#CardCaption {{ font-size: 11px; color: {p.text_faint}; }}
QFrame#StatCell[first="false"] {{ border-left: 1px solid {p.card_border}; }}
QLabel#StatLabel {{ font-size: 11px; color: {p.text_soft}; }}
QLabel#StatValue {{ font-size: 26px; font-weight: 700; font-family: {MONO}; }}
QLabel#StatNote {{ font-size: 11px; color: {p.text_faint}; }}
QLabel#Pill {{ border-radius: 4px; padding: 2px 8px; font-size: 11px; font-weight: 500; }}
QLabel#Preview {{ background: #0B0B0D; border: 1px solid {p.card_border}; border-radius: 4px;
    color: {G[500]}; }}

QPushButton {{ background: {p.input}; border: 1px solid {p.input_border}; border-radius: 4px;
    padding: 5px 12px; font-size: 12px; color: {p.text}; }}
QPushButton:hover {{ background: {p.hover}; }}
QPushButton:disabled {{ color: {p.text_faint}; background: {p.hover}; border-color: {p.card_border}; }}
QPushButton#Primary {{ background: {NAVY}; border-color: {NAVY}; color: #FFFFFF; font-weight: 500; }}
QPushButton#Primary:hover {{ background: {NAVY_DARK}; }}
QPushButton#Primary:disabled {{ background: {G[400] if p.name == 'light' else '#3A3A42'};
    border-color: transparent; color: {G[200] if p.name == 'light' else '#71717A'}; }}
QPushButton#Danger {{ background: {RED}; border-color: {RED}; color: #FFFFFF; font-weight: 500; }}
QPushButton#Danger:hover {{ background: #B91C1C; }}
QPushButton#Danger:disabled {{ background: {p.hover}; border-color: {p.card_border};
    color: {p.text_faint}; }}
QPushButton#Accept {{ color: {p.tones['ok'][1]}; border-color: {p.tones['ok'][2]};
    background: {p.tones['ok'][0]}; font-weight: 500; }}
QPushButton#Accept:disabled {{ color: {p.text_faint}; background: {p.hover};
    border-color: {p.card_border}; }}
QPushButton#Seg {{ padding: 6px 12px; }}
QPushButton#Seg:checked {{ background: {NAVY}; border-color: {NAVY}; color: #FFFFFF; }}
QPushButton#Link {{ border: none; background: transparent; color: {NAVY_LIGHT}; padding: 0;
    font-size: 12px; }}
QPushButton#Link:hover {{ text-decoration: underline; }}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {p.input}; border: 1px solid {p.input_border}; border-radius: 4px;
    padding: 5px 8px; font-size: 12px; color: {p.text}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {NAVY_LIGHT}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ width: 0; border: none; }}
QAbstractSpinBox:disabled, QLineEdit:disabled, QComboBox:disabled {{ color: {p.text_faint}; }}
QComboBox QAbstractItemView {{ background: {p.card}; border: 1px solid {p.card_border};
    selection-background-color: {p.selected}; selection-color: {p.selected_text}; }}
QCheckBox {{ spacing: 8px; font-size: 12px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {p.input_border};
    border-radius: 3px; background: {p.input}; }}
QCheckBox::indicator:checked {{ background: {NAVY}; border-color: {NAVY}; image: url({check}); }}
QCheckBox:disabled {{ color: {p.text_faint}; }}
QSlider::groove:horizontal {{ height: 4px; background: {p.card_border}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {NAVY_LIGHT}; width: 14px; margin: -5px 0;
    border-radius: 7px; }}
QProgressBar {{ border: 1px solid {p.card_border}; border-radius: 3px; background: {p.hover};
    height: 8px; text-align: center; font-size: 10px; color: {p.text}; }}
QProgressBar::chunk {{ background: {NAVY_LIGHT}; border-radius: 3px; }}

QTableWidget {{ background: {p.card}; border: none; font-size: 12px; gridline-color: transparent;
    selection-background-color: {p.selected}; selection-color: {p.text};
    alternate-background-color: {p.hover}; }}
QTableWidget::item {{ border-bottom: 1px solid {p.divider}; padding: 4px 8px; }}
QHeaderView::section {{ background: {p.card}; color: {p.text_soft}; font-size: 12px;
    font-weight: 500; border: none; border-bottom: 1px solid {p.card_border}; padding: 8px; }}
QTableCornerButton::section {{ background: {p.card}; border: none; }}
QListWidget {{ background: {p.card}; border: none; font-size: 12px; }}
QListWidget::item {{ padding: 8px 10px; border-bottom: 1px solid {p.divider}; }}
QListWidget::item:selected {{ background: {p.selected}; color: {p.selected_text}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 8px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {p.input_border}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ height: 8px; background: transparent; }}
QScrollBar::handle:horizontal {{ background: {p.input_border}; border-radius: 4px; }}
QMenu {{ background: {p.card}; border: 1px solid {p.card_border}; border-radius: 6px; padding: 4px; }}
QMenu::item {{ padding: 8px 28px 8px 14px; border-radius: 4px; font-size: 13px; }}
QMenu::item:selected {{ background: {p.selected}; color: {p.selected_text}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {p.text_soft}; padding: 6px 14px;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom: 2px solid {NAVY_LIGHT}; font-weight: 600; }}
"""


FONT_FILES = ("Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf", "Inter-Bold.ttf",
              "JetBrainsMono-Regular.ttf", "JetBrainsMono-Medium.ttf",
              "JetBrainsMono-SemiBold.ttf", "JetBrainsMono-Bold.ttf")
_fonts_loaded = False


def load_fonts() -> None:
    """Register the bundled Inter and JetBrains Mono (SIL OFL 1.1), once."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    from PySide6.QtGui import QFontDatabase

    for name in FONT_FILES:
        path = ASSETS / "fonts" / name
        if path.is_file():
            QFontDatabase.addApplicationFont(str(path))
    _fonts_loaded = True


def apply(app, name: str = "light") -> Palette:
    """Style ``app`` with the named theme; returns its palette."""
    global _current
    from PySide6.QtGui import QFont

    load_fonts()
    app.setStyle("Fusion")
    font = QFont("Inter", 10)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)
    _current = PALETTES.get(name, LIGHT)
    app.setStyleSheet(stylesheet(_current))
    return _current
