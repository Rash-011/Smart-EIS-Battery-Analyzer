"""Dark and light dashboard themes: colour tokens, Qt palette and style sheet.

All colours are defined here once; widgets and plots read them through current().
"""
from __future__ import annotations

from typing import Dict

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

THEMES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg": "#0b1220", "sidebar": "#0a101d", "surface": "#111b2d", "surface2": "#17243a",
        "border": "#23324b", "text": "#e2e8f0", "muted": "#8b9bb4",
        "accent": "#38bdf8", "accent_text": "#04121f",
        "good": "#22c55e", "ageing": "#f59e0b", "replace": "#ef4444", "unknown": "#64748b",
        "plot_bg": "#111b2d", "point": "#38bdf8", "latest": "#facc15", "fit": "#f97316",
        "track": "#23324b",
    },
    "light": {
        "bg": "#eef2f7", "sidebar": "#0f172a", "surface": "#ffffff", "surface2": "#f6f8fb",
        "border": "#dfe5ee", "text": "#0f172a", "muted": "#64748b",
        "accent": "#0284c7", "accent_text": "#ffffff",
        "good": "#16a34a", "ageing": "#d97706", "replace": "#dc2626", "unknown": "#94a3b8",
        "plot_bg": "#ffffff", "point": "#0284c7", "latest": "#ca8a04", "fit": "#f97316",
        "track": "#e5eaf1",
    },
}
DEFAULT_THEME = "dark"

_current = DEFAULT_THEME


def current() -> Dict[str, str]:
    return THEMES[_current]


def current_name() -> str:
    return _current


def level_color(level: str) -> str:
    """Colour of a health level from eis.health ("good", "ageing", "replace", "unknown")."""
    return current().get(level, current()["unknown"])


def apply(app: QApplication, name: str) -> None:
    """Switch the whole application to a theme."""
    global _current
    if name not in THEMES:
        name = DEFAULT_THEME
    _current = name
    t = THEMES[name]
    app.setStyle("Fusion")                      # same look on every Windows version
    pal = QPalette()
    for role, key in ((QPalette.ColorRole.Window, "bg"), (QPalette.ColorRole.Base, "surface"),
                      (QPalette.ColorRole.AlternateBase, "surface2"),
                      (QPalette.ColorRole.Button, "surface2"),
                      (QPalette.ColorRole.Text, "text"), (QPalette.ColorRole.WindowText, "text"),
                      (QPalette.ColorRole.ButtonText, "text"),
                      (QPalette.ColorRole.ToolTipBase, "surface2"),
                      (QPalette.ColorRole.ToolTipText, "text"),
                      (QPalette.ColorRole.Highlight, "accent"),
                      (QPalette.ColorRole.HighlightedText, "accent_text"),
                      (QPalette.ColorRole.PlaceholderText, "muted")):
        pal.setColor(role, QColor(t[key]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(t["muted"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(t["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(style_sheet(t))


def style_sheet(t: Dict[str, str]) -> str:
    return f"""
    QWidget {{ font-size: 10pt; }}
    QMainWindow, QWidget#page, QScrollArea, QWidget#pageContent {{ background: {t['bg']}; }}
    QScrollArea {{ border: none; }}

    QFrame#sidebar {{ background: {t['sidebar']}; }}
    QFrame#sidebar QLabel {{ color: #cbd5e1; }}
    QLabel#brand {{ color: #ffffff; font-size: 15pt; font-weight: 700; }}
    QLabel#brandSub {{ color: #7f8ea3; font-size: 8.5pt; }}
    QFrame#sidebar QPushButton {{ color: #cbd5e1; background: transparent; border: none;
        border-radius: 9px; padding: 10px 14px; text-align: left; font-size: 10.5pt; }}
    QFrame#sidebar QPushButton:hover {{ background: rgba(255, 255, 255, 0.07); }}
    QFrame#sidebar QPushButton:checked {{ background: {t['accent']}; color: {t['accent_text']};
        font-weight: 600; }}

    QLabel#pageTitle {{ font-size: 18pt; font-weight: 700; color: {t['text']}; }}
    QLabel#pageSubtitle, QLabel#muted {{ color: {t['muted']}; }}

    QFrame#card {{ background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: 14px; }}
    QFrame#card QLabel {{ background: transparent; }}
    QLabel#cardTitle {{ color: {t['muted']}; font-size: 8.5pt; font-weight: 700; }}
    QLabel#metricValue {{ font-size: 25pt; font-weight: 700; }}
    QLabel#metricNote {{ color: {t['muted']}; font-size: 8.5pt; }}
    QLabel#kvKey {{ color: {t['muted']}; }}
    QLabel#kvValue {{ font-weight: 600; }}

    QPushButton {{ background: {t['surface2']}; color: {t['text']}; border: 1px solid {t['border']};
        border-radius: 9px; padding: 7px 14px; }}
    QPushButton:hover {{ border-color: {t['accent']}; }}
    QPushButton:disabled {{ color: {t['muted']}; background: {t['surface']}; border-color: {t['border']}; }}
    QPushButton#primary {{ background: {t['accent']}; color: {t['accent_text']}; border: none;
        font-weight: 700; padding: 8px 20px; }}
    QPushButton#primary:disabled {{ background: {t['border']}; color: {t['muted']}; }}
    QPushButton#danger {{ color: {t['replace']}; }}
    QPushButton#danger:hover {{ border-color: {t['replace']}; }}
    QPushButton#segment {{ border-radius: 0; padding: 7px 16px; }}
    QPushButton#segmentLeft {{ border-top-right-radius: 0; border-bottom-right-radius: 0;
        padding: 7px 16px; }}
    QPushButton#segmentRight {{ border-top-left-radius: 0; border-bottom-left-radius: 0;
        border-left: none; padding: 7px 16px; }}
    QPushButton#segmentLeft:checked, QPushButton#segmentRight:checked {{
        background: {t['accent']}; color: {t['accent_text']}; border-color: {t['accent']};
        font-weight: 600; }}

    QComboBox, QLineEdit {{ background: {t['surface2']}; color: {t['text']};
        border: 1px solid {t['border']}; border-radius: 9px; padding: 6px 10px; min-height: 20px; }}
    QComboBox:hover, QLineEdit:focus {{ border-color: {t['accent']}; }}
    QComboBox:disabled {{ color: {t['muted']}; }}
    QComboBox::drop-down {{ border: none; width: 24px; }}
    QComboBox QAbstractItemView {{ background: {t['surface']}; color: {t['text']};
        border: 1px solid {t['border']}; selection-background-color: {t['accent']};
        selection-color: {t['accent_text']}; outline: 0; }}

    QTableWidget {{ background: {t['surface']}; alternate-background-color: {t['surface2']};
        color: {t['text']}; border: none; gridline-color: {t['border']};
        selection-background-color: {t['accent']}; selection-color: {t['accent_text']}; }}
    QHeaderView::section {{ background: {t['surface2']}; color: {t['muted']}; border: none;
        border-bottom: 1px solid {t['border']}; padding: 6px; font-weight: 600; }}
    QTableCornerButton::section {{ background: {t['surface2']}; border: none; }}

    QStatusBar {{ background: {t['surface']}; color: {t['muted']};
        border-top: 1px solid {t['border']}; }}
    QStatusBar QLabel {{ color: {t['muted']}; }}
    QProgressBar {{ background: {t['surface2']}; border: 1px solid {t['border']};
        border-radius: 7px; text-align: center; color: {t['text']}; min-height: 14px; }}
    QProgressBar::chunk {{ background: {t['accent']}; border-radius: 6px; }}

    QLabel#errorBanner {{ background: rgba(239, 68, 68, 0.12); color: {t['replace']};
        border: 1px solid {t['replace']}; border-radius: 10px; padding: 8px 12px; }}
    QLabel#warningBanner {{ background: rgba(245, 158, 11, 0.12); color: {t['ageing']};
        border: 1px solid {t['ageing']}; border-radius: 10px; padding: 8px 12px; }}

    QToolTip {{ background: {t['surface2']}; color: {t['text']}; border: 1px solid {t['border']}; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {t['border']}; border-radius: 5px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; }}
    QScrollBar::handle:horizontal {{ background: {t['border']}; border-radius: 5px; }}
    """
