"""History page: every saved measurement, the SOH trend of one battery, and actions
(open in the dashboard, PDF report, delete)."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from eis.health import SOH_END_OF_LIFE, SOH_GOOD
from eis.storage import EISDatabase, MeasurementSummary, to_local_time

from . import theme
from .widgets import Card

COLUMNS = ["#", "Date / time", "Battery", "Points", "Circuit", "Fit %", "SOH %", "SOC %",
           "RUL", "Status"]
ALL_BATTERIES = "All batteries"
LIST_LIMIT = 1000


def confirm(parent, title: str, text: str) -> bool:
    """Yes/No question (a separate function so the tests can answer it)."""
    answer = QMessageBox.question(parent, title, text,
                                  QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                  QMessageBox.StandardButton.No)
    return answer == QMessageBox.StandardButton.Yes


def _predicted(row: MeasurementSummary, key: str, spec: str) -> str:
    value = getattr(row, key)
    if value is None:
        return "—"
    return ("~" if key in row.approximate else "") + format(value, spec)


class HistoryPage(QWidget):
    open_requested = Signal(int)      # measurement id
    report_requested = Signal(int)
    deleted = Signal(int)

    def __init__(self, database: EISDatabase, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.db = database
        self.rows: List[MeasurementSummary] = []

        title = QLabel("History")
        title.setObjectName("pageTitle")
        self.subtitle = QLabel("Saved measurements")
        self.subtitle.setObjectName("pageSubtitle")
        self.refresh_button = QPushButton("↻  Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(self.subtitle)
        head.addLayout(titles)
        head.addStretch(1)
        head.addWidget(self.refresh_button)

        # --- table card
        table_card = Card("Measurements")
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Battery:"))
        self.battery_filter = QComboBox()
        self.battery_filter.setMinimumWidth(220)
        self.battery_filter.currentIndexChanged.connect(self._on_filter)
        bar.addWidget(self.battery_filter)
        bar.addStretch(1)
        self.open_button = QPushButton("Open in dashboard")
        self.open_button.setObjectName("primary")
        self.report_button = QPushButton("⬇  PDF report")
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("danger")
        for b in (self.open_button, self.report_button, self.delete_button):
            bar.addWidget(b)
        self.open_button.clicked.connect(lambda: self._emit(self.open_requested))
        self.report_button.clicked.connect(lambda: self._emit(self.report_requested))
        self.delete_button.clicked.connect(self.delete_selected)
        table_card.layout_.addLayout(bar)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self._emit(self.open_requested))
        table_card.add(self.table, 1)
        self.legend = QLabel("~ = approximate: the battery did not look like the model's "
                             "training data")
        self.legend.setObjectName("muted")
        table_card.add(self.legend)

        # --- SOH trend card
        trend_card = Card("State-of-health trend")
        self.trend_hint = QLabel("Choose a battery above to see how its health changes over time.")
        self.trend_hint.setObjectName("muted")
        self.trend = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.trend.setLabel("left", "SOH (%)")
        self.trend.setMenuEnabled(False)
        self.trend.setMinimumHeight(200)
        trend_card.add(self.trend_hint)
        trend_card.add(self.trend, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        layout.addLayout(head)
        layout.addWidget(table_card, 3)
        layout.addWidget(trend_card, 2)
        self.apply_theme()
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        current = self.battery_filter.currentText() or ALL_BATTERIES
        self.battery_filter.blockSignals(True)
        self.battery_filter.clear()
        self.battery_filter.addItem(ALL_BATTERIES, None)
        for b in self.db.list_batteries():
            self.battery_filter.addItem(b.name, b.id)
        i = self.battery_filter.findText(current)
        self.battery_filter.setCurrentIndex(max(i, 0))
        self.battery_filter.blockSignals(False)
        self._load_rows()

    def _on_filter(self) -> None:
        self._load_rows()

    def _load_rows(self) -> None:
        battery_id = self.battery_filter.currentData()
        self.rows = self.db.list_measurements(battery_id=battery_id, limit=LIST_LIMIT)
        total = self.db.count_measurements(battery_id)
        self.subtitle.setText(f"{total} saved measurement(s)" +
                              (f" - showing the newest {len(self.rows)}" if total > len(self.rows)
                               else ""))
        self.table.setRowCount(len(self.rows))
        for r, row in enumerate(self.rows):
            values = [str(row.id), to_local_time(row.measured_at), row.battery_name or "—",
                      str(row.n_points), row.model or "—",
                      "—" if row.rel_error_pct is None else f"{row.rel_error_pct:.2f}",
                      _predicted(row, "soh_percent", ".1f"), _predicted(row, "soc_percent", ".1f"),
                      _predicted(row, "rul_cycles", ".0f"), row.status]
            for c, text in enumerate(values):
                item = QTableWidgetItem(text)
                if c in (0, 3, 5, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, row.id)
                self.table.setItem(r, c, item)
        self.legend.setVisible(any(row.approximate for row in self.rows))
        self._update_buttons()
        self._draw_trend()

    def _draw_trend(self) -> None:
        self.trend.clear()
        t = theme.current()
        battery_chosen = self.battery_filter.currentData() is not None
        points = [r for r in self.rows if r.soh_percent is not None]
        self.trend_hint.setText(
            "Choose a battery above to see how its health changes over time."
            if not battery_chosen else
            ("No SOH predictions for this battery yet." if not points else
             f"{len(points)} measurement(s). Dashed lines: {SOH_GOOD:.0f} % (good) and "
             f"{SOH_END_OF_LIFE:.0f} % (end of life). Hollow points were approximate."))
        if not battery_chosen or not points:
            return
        points.sort(key=lambda r: r.measured_at)
        x = [datetime.fromisoformat(r.measured_at).timestamp() for r in points]
        y = [r.soh_percent for r in points]
        for level, color in ((SOH_GOOD, t["good"]), (SOH_END_OF_LIFE, t["replace"])):
            self.trend.addItem(pg.InfiniteLine(pos=level, angle=0,
                                               pen=pg.mkPen(color, width=1.2,
                                                            style=Qt.PenStyle.DashLine)))
        self.trend.plot(x, y, pen=pg.mkPen(t["point"], width=2))
        brushes = [t["plot_bg"] if "soh_percent" in r.approximate else t["point"] for r in points]
        self.trend.addItem(pg.ScatterPlotItem(x=x, y=y, size=9, brush=brushes,
                                              pen=pg.mkPen(t["point"], width=1.5)))

    # ------------------------------------------------------------------ actions
    def selected_id(self) -> Optional[int]:
        items = self.table.selectedItems()
        if not items:
            return None
        return self.table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)

    def select_id(self, measurement_id: int) -> None:
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == measurement_id:
                self.table.selectRow(r)
                return

    def _update_buttons(self) -> None:
        has = self.selected_id() is not None
        for b in (self.open_button, self.report_button, self.delete_button):
            b.setEnabled(has)

    def _emit(self, signal) -> None:
        mid = self.selected_id()
        if mid is not None:
            signal.emit(mid)

    def delete_selected(self) -> None:
        mid = self.selected_id()
        if mid is None:
            return
        if not confirm(self, "Delete measurement",
                       f"Delete measurement #{mid} with its analysis and predictions?\n"
                       "This cannot be undone."):
            return
        self.db.delete_measurement(mid)
        self.deleted.emit(mid)
        self.refresh()

    def apply_theme(self) -> None:
        t = theme.current()
        self.trend.setBackground(t["plot_bg"])
        for name in ("left", "bottom"):
            axis = self.trend.getAxis(name)
            axis.setPen(pg.mkPen(t["border"]))
            axis.setTextPen(pg.mkPen(t["muted"]))
        self.trend.showGrid(x=True, y=True, alpha=0.18)
        self._draw_trend()
