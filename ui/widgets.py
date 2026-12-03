"""Dashboard building blocks: cards, ring gauges, metric tiles, badges, key-value lists."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy,
                               QVBoxLayout, QWidget)

from . import theme


class Card(QFrame):
    """Rounded panel with an optional small upper-case title."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(16, 14, 16, 14)
        self.layout_.setSpacing(8)
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("cardTitle")
        self.title_label.setVisible(bool(title))
        self.layout_.addWidget(self.title_label)

    def add(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self.layout_.addWidget(widget, stretch)
        return widget


class Badge(QLabel):
    """Small coloured pill, e.g. 'Good', 'Approximate', 'Reliable'."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._color = theme.current()["unknown"]
        self.set_state(text, self._color)

    def set_state(self, text: str, color: str) -> None:
        self._color = color
        self.setText(text)
        self.setVisible(bool(text))
        c = QColor(color)
        self.setStyleSheet(
            f"QLabel {{ color: {color}; background: rgba({c.red()}, {c.green()}, {c.blue()}, 0.14);"
            f" border: 1px solid rgba({c.red()}, {c.green()}, {c.blue()}, 0.55);"
            " border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; font-weight: 700; }")


class RingGauge(QWidget):
    """Circular progress ring with the value written in the middle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fraction: Optional[float] = None       # 0..1, None = empty
        self.text = "—"
        self.unit = ""
        self.color = theme.current()["accent"]
        self.setMinimumSize(112, 112)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(116, 116)

    def set_value(self, fraction: Optional[float], text: str, unit: str, color: str) -> None:
        self.fraction = None if fraction is None else max(0.0, min(1.0, fraction))
        self.text, self.unit, self.color = text, unit, color
        self.update()

    def paintEvent(self, event) -> None:
        t = theme.current()
        side = min(self.width(), self.height()) - 12
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(t["track"]), 10)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, 0, 360 * 16)
        if self.fraction:
            pen.setColor(QColor(self.color))
            p.setPen(pen)
            p.drawArc(rect, 90 * 16, int(-self.fraction * 360 * 16))   # clockwise from the top
        p.setPen(QColor(t["text"]))
        font = QFont(self.font())
        font.setPointSizeF(17 if len(self.text) <= 5 else 14)
        font.setBold(True)
        p.setFont(font)
        p.drawText(rect.adjusted(0, -8, 0, -8), Qt.AlignmentFlag.AlignCenter, self.text)
        font.setPointSizeF(8.5)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(t["muted"]))
        p.drawText(rect.adjusted(0, 26, 0, 26), Qt.AlignmentFlag.AlignCenter, self.unit)
        p.end()


class MetricCard(Card):
    """KPI tile: title, ring gauge (or a big number), typical error and a status badge."""

    def __init__(self, title: str, unit: str, ring: bool = True, parent=None):
        super().__init__(title, parent)
        self.unit = unit
        row = QHBoxLayout()
        row.setSpacing(14)
        self.ring = RingGauge() if ring else None
        if self.ring:
            row.addWidget(self.ring)
        text = QVBoxLayout()
        text.setSpacing(4)
        self.value_label = QLabel("—")
        self.value_label.setObjectName("metricValue")
        self.note_label = QLabel("Run a measurement")
        self.note_label.setObjectName("metricNote")
        self.note_label.setWordWrap(True)
        self.badge = Badge()
        text.addStretch(1)
        if not self.ring:
            text.addWidget(self.value_label)
        text.addWidget(self.note_label)
        text.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignLeft)
        text.addStretch(1)
        row.addLayout(text, 1)
        self.layout_.addLayout(row)
        self.set_empty("Run a measurement")

    def set_empty(self, note: str) -> None:
        self.value_label.setText("—")
        self.value_label.setStyleSheet(f"color: {theme.current()['muted']};")
        if self.ring:
            self.ring.set_value(None, "—", self.unit, theme.current()["unknown"])
        self.note_label.setText(note)
        self.badge.set_state("", theme.current()["unknown"])

    def set_metric(self, value: float, text: str, fraction: Optional[float], color: str,
                   note: str, badge: Tuple[str, str] = ("", "")) -> None:
        self.value_label.setText(f"{text} {self.unit}" if not self.ring else text)
        self.value_label.setStyleSheet(f"color: {color};")
        if self.ring:
            self.ring.set_value(fraction, text, self.unit, color)
        self.note_label.setText(note)
        if badge[0]:
            self.badge.set_state(*badge)
        else:
            self.badge.set_state("", color)


class KeyValueList(QWidget):
    """Two-column list of muted keys and bold values; values can be updated by key."""

    def __init__(self, keys, parent=None):
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(5)
        self.values: Dict[str, QLabel] = {}
        for row, key in enumerate(keys):
            k = QLabel(key)
            k.setObjectName("kvKey")
            v = QLabel("—")
            v.setObjectName("kvValue")
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.setWordWrap(True)
            grid.addWidget(k, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(v, row, 1)
            self.values[key] = v
        grid.setColumnStretch(1, 1)

    def set(self, key: str, text: str, tooltip: str = "") -> None:
        self.values[key].setText(text)
        self.values[key].setToolTip(tooltip)

    def clear(self) -> None:
        for v in self.values.values():
            v.setText("—")
            v.setToolTip("")
