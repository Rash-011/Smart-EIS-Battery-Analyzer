"""Main window of the EIS Analyzer: sidebar + Dashboard page + History page.

Dashboard: choose a source (simulator or ESP32 on a COM port), start / stop a sweep and
watch the plots fill in live. After the sweep the worker thread analyses the spectrum,
predicts SOH / SOC / RUL and saves everything; the dashboard then shows the result cards,
the fitted circuit and a "Download PDF report" button.
History: every saved measurement, the SOH trend of a battery, open / report / delete.

Threading: the sweep and all backend work run in a MeasurementWorker inside a QThread
(ui/worker.py). This window only reacts to the worker's signals, so it never freezes.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import QSettings, QStandardPaths, QThread, Qt, QUrl, Slot
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QComboBox,
                               QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from eis import __version__
from eis.acquisition import MeasurementResult
from eis.analysis import fit_curve_from_dict
from eis.health import SOH_END_OF_LIFE, soh_status
from eis.impedance import ImpedancePoint
from eis.prediction import PredictionService
from eis.report import ReportError, create_report
from eis.samples import load_spectrum_csv
from eis.storage import EISDatabase, to_local_time

from . import gc_guard, theme
from .history_page import HistoryPage
from .plots import BodePlot, NyquistPlot
from .widgets import Badge, Card, KeyValueList, MetricCard
from .worker import (MeasurementOutcome, MeasurementWorker, SourceConfig, list_samples,
                     list_serial_ports)

log = logging.getLogger(__name__)

POINT_OPTIONS = [(5, "5 points  (ESP32 sweep, 1 kHz → 1 Hz)"), (25, "25 points  (1 kHz → 0.1 Hz)")]
TABLE_COLUMNS = ["Frequency (Hz)", "Z_real (mΩ)", "Z_imag (mΩ)", "|Z| (mΩ)", "Phase (°)"]
CIRCUIT_LABEL = "Randles circuit (synthetic test battery)"
STOP_WAIT_MS = 5000          # on close: how long to wait for a running sweep to stop
CHART_HEIGHT = 400           # px, Nyquist / Bode cards


def sample_label(path: Path) -> str:
    """Readable name of a sample file, e.g.
    'LG M50 21700 NMC811, 5 Ah - cell C02  (known: SOH 95 %, SOC 70 %)'."""
    try:
        s = load_spectrum_csv(path)
    except (OSError, ValueError):
        return path.stem
    name = s.info.get("battery", path.stem)
    if s.info.get("cell"):
        name += f" - cell {s.info['cell']}"
    known = []
    for key, label, unit in (("soh_percent", "SOH", " %"), ("soc_percent", "SOC", " %"),
                             ("rul_cycles", "RUL", " cycles")):
        value = s.number(key)
        if value is not None:
            known.append(f"{label} {value:.0f}{unit}")
    return f"{name}  (known: {', '.join(known)})" if known else name


# Small wrappers around dialogs / the OS, so the tests can replace them.
def ask_save_path(parent, default: str) -> str:
    path, _ = QFileDialog.getSaveFileName(parent, "Save battery report", default,
                                          "PDF files (*.pdf)")
    return path


def open_file(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def _safe_filename(text: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", text).strip() or "battery"


class MainWindow(QMainWindow):
    def __init__(self, sim_delay_s: float = 0.4, sim_noise: float = 0.01,
                 database: Optional[EISDatabase] = None,
                 predictor: Optional[PredictionService] = None,
                 settings: Optional[QSettings] = None):
        super().__init__()
        self.sim_delay_s = sim_delay_s
        self.sim_noise = sim_noise
        self.db = database or EISDatabase()
        self.predictor = predictor if predictor is not None else PredictionService()
        self.settings = settings or QSettings("EISAnalyzer", "EIS Analyzer")
        self._thread: Optional[QThread] = None
        self._worker: Optional[MeasurementWorker] = None
        self._retired: Optional[tuple] = None      # finished (thread, worker), see below
        self._running = False
        self.points: List[ImpedancePoint] = []
        self.last_result: Optional[MeasurementResult] = None
        self.last_outcome: Optional[MeasurementOutcome] = None
        self.last_status: Optional[str] = None        # "complete" / "cancelled" / "failed"
        self.current_measurement_id: Optional[int] = None
        self._shown: Optional[tuple] = None           # what the result cards show (for re-theming)

        gc_guard.install()          # garbage collection only in the UI thread (see gc_guard.py)
        theme.apply(QApplication.instance(), str(self.settings.value("theme", theme.DEFAULT_THEME)))
        self.setWindowTitle(f"EIS Battery Analyzer {__version__}")
        self.resize(1440, 920)
        self.setMinimumSize(1100, 720)
        self._build_ui()
        self.refresh_ports()
        self._refresh_battery_names()
        self._set_running(False)
        self._clear_results("Run a measurement")
        if not self.predictor.available:
            self._show_warning("No ML models found - SOH / SOC / RUL cannot be predicted. "
                               + "; ".join(self.predictor.load_errors[:2]))
        self.status.showMessage("Ready - choose a source and press Start (F5).")

    # ================================================================== layout
    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_dashboard())
        self.history = HistoryPage(self.db)
        self.history.open_requested.connect(self.open_measurement)
        self.history.report_requested.connect(self.export_report)
        self.history.deleted.connect(self._on_deleted)
        self.pages.addWidget(self.history)
        root.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self.status = self.statusBar()
        self.progress = QProgressBar()
        self.progress.setFixedWidth(200)
        self.progress.setFormat("%v / %m points")
        self.progress.hide()
        self.status.addPermanentWidget(self.progress)

        QShortcut(QKeySequence(Qt.Key.Key_F5), self, activated=self.start_measurement)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.stop_measurement)
        QShortcut(QKeySequence.StandardKey.Quit, self, activated=self.close)

    def _build_sidebar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("sidebar")
        bar.setFixedWidth(214)
        lay = QVBoxLayout(bar)
        lay.setContentsMargins(14, 22, 14, 16)
        lay.setSpacing(6)
        brand = QLabel("⚡ EIS Analyzer")
        brand.setObjectName("brand")
        sub = QLabel("Li-ion battery diagnostics")
        sub.setObjectName("brandSub")
        lay.addWidget(brand)
        lay.addWidget(sub)
        lay.addSpacing(22)
        self.nav_dashboard = QPushButton("▣   Dashboard")
        self.nav_history = QPushButton("☰   History")
        self.nav_group = QButtonGroup(self)
        for i, b in enumerate((self.nav_dashboard, self.nav_history)):
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.nav_group.addButton(b, i)
            lay.addWidget(b)
        self.nav_dashboard.setChecked(True)
        self.nav_group.idClicked.connect(self.show_page)
        lay.addStretch(1)
        self.theme_button = QPushButton()
        self.theme_button.clicked.connect(self.toggle_theme)
        about = QPushButton("ⓘ   About")
        about.clicked.connect(self._show_about)
        lay.addWidget(self.theme_button)
        lay.addWidget(about)
        version = QLabel(f"Version {__version__}")
        version.setObjectName("brandSub")
        lay.addSpacing(6)
        lay.addWidget(version)
        self._update_theme_button()
        return bar

    def _build_dashboard(self) -> QScrollArea:
        content = QWidget()
        content.setObjectName("pageContent")
        lay = QVBoxLayout(content)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        # --- header
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("Dashboard")
        title.setObjectName("pageTitle")
        self.dash_subtitle = QLabel("No measurement yet")
        self.dash_subtitle.setObjectName("pageSubtitle")
        titles.addWidget(title)
        titles.addWidget(self.dash_subtitle)
        head.addLayout(titles)
        head.addStretch(1)
        self.pdf_button = QPushButton("⬇   Download PDF report")
        self.pdf_button.setToolTip("Save a PDF battery health report of the measurement shown")
        self.pdf_button.clicked.connect(lambda: self.export_report())
        head.addWidget(self.pdf_button)
        lay.addLayout(head)

        lay.addWidget(self._build_controls())

        self.error_label = QLabel()
        self.error_label.setObjectName("errorBanner")
        self.warning_label = QLabel()
        self.warning_label.setObjectName("warningBanner")
        for banner in (self.error_label, self.warning_label):
            banner.setWordWrap(True)
            banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            banner.hide()
            lay.addWidget(banner)

        # --- KPI row
        kpis = QHBoxLayout()
        kpis.setSpacing(14)
        self.soh_card = MetricCard("State of health", "%")
        self.soc_card = MetricCard("State of charge", "%")
        self.rul_card = MetricCard("Remaining useful life", "cycles", ring=False)
        self.battery_card = self._build_battery_card()
        for card, stretch in ((self.soh_card, 1), (self.soc_card, 1), (self.rul_card, 1),
                              (self.battery_card, 1)):
            card.setMinimumHeight(168)
            kpis.addWidget(card, stretch)
        lay.addLayout(kpis)

        # --- charts
        charts = QHBoxLayout()
        charts.setSpacing(14)
        self.nyquist = NyquistPlot()
        self.bode = BodePlot()
        nyq_card, bode_card = Card("Nyquist plot"), Card("Bode plot")
        nyq_card.add(self.nyquist, 1)
        bode_card.add(self.bode, 1)
        for card in (nyq_card, bode_card):
            card.setFixedHeight(CHART_HEIGHT)
            charts.addWidget(card, 1)
        lay.addLayout(charts)
        self.chart_legend = QLabel()
        lay.addWidget(self.chart_legend)
        self._update_legend()

        # --- analysis + points
        bottom = QHBoxLayout()
        bottom.setSpacing(14)
        analysis_card = Card("Equivalent-circuit analysis")
        self.analysis_info = KeyValueList(["Circuit", "Rs (ohmic)", "Rct (charge transfer)",
                                           "Time constant", "Fit error", "Notes"])
        analysis_card.add(self.analysis_info)
        analysis_card.layout_.addStretch(1)
        points_card = Card("Measured points")
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(190)
        points_card.add(self.table, 1)
        bottom.addWidget(analysis_card, 2)
        bottom.addWidget(points_card, 3)
        lay.addLayout(bottom)
        lay.addStretch(1)

        # long texts (sample names) must not make the page wider than the window
        for combo in (self.spectrum_combo, self.points_combo, self.port_combo, self.battery_name):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_controls(self) -> Card:
        card = Card()
        row1 = QHBoxLayout()
        row1.setSpacing(10)
        source = QLabel("Source")
        source.setObjectName("kvKey")
        row1.addWidget(source)
        self.sim_radio = QPushButton("Simulator")
        self.sim_radio.setObjectName("segmentLeft")
        self.serial_radio = QPushButton("ESP32 · USB")
        self.serial_radio.setObjectName("segmentRight")
        self.source_group = QButtonGroup(self)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        for b in (self.sim_radio, self.serial_radio):
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.source_group.addButton(b)
            seg.addWidget(b)
        self.sim_radio.setChecked(True)
        self.source_group.buttonToggled.connect(lambda *_: self._update_controls())
        row1.addLayout(seg)

        self.source_stack = QStackedWidget()
        sim_page = QWidget()
        sim_row = QHBoxLayout(sim_page)
        sim_row.setContentsMargins(0, 0, 0, 0)
        self.spectrum_combo = QComboBox()
        self.spectrum_combo.addItem(CIRCUIT_LABEL, None)
        for path in list_samples():
            self.spectrum_combo.addItem("Real spectrum: " + sample_label(path), str(path))
        self.spectrum_combo.setToolTip("The simulator can replay REAL battery measurements "
                                       "from the samples/ folder")
        self.spectrum_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.points_combo = QComboBox()
        for n, label in POINT_OPTIONS:
            self.points_combo.addItem(label, n)
        sim_row.addWidget(self.spectrum_combo, 3)
        sim_row.addWidget(self.points_combo, 2)
        serial_page = QWidget()
        serial_row = QHBoxLayout(serial_page)
        serial_row.setContentsMargins(0, 0, 0, 0)
        self.port_combo = QComboBox()
        self.port_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.refresh_button = QPushButton("↻  Refresh")
        self.refresh_button.setToolTip("Search for COM ports again")
        self.refresh_button.clicked.connect(self.refresh_ports)
        serial_row.addWidget(self.port_combo, 1)
        serial_row.addWidget(self.refresh_button)
        self.source_stack.addWidget(sim_page)
        self.source_stack.addWidget(serial_page)
        row1.addWidget(self.source_stack, 1)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        name = QLabel("Battery")
        name.setObjectName("kvKey")
        row2.addWidget(name)
        self.battery_name = QComboBox()
        self.battery_name.setEditable(True)
        self.battery_name.lineEdit().setPlaceholderText(
            "Battery name (optional) - measurements of the same battery form its health history")
        self.battery_name.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row2.addWidget(self.battery_name, 1)
        self.start_button = QPushButton("▶   Start")
        self.start_button.setObjectName("primary")
        self.start_button.setToolTip("Start a sweep (F5)")
        self.start_button.setMinimumWidth(130)
        self.start_button.clicked.connect(self.start_measurement)
        self.stop_button = QPushButton("■   Stop")
        self.stop_button.setToolTip("Stop the sweep (Esc) - sends STOP_EIS to the device")
        self.stop_button.setMinimumWidth(110)
        self.stop_button.clicked.connect(self.stop_measurement)
        row2.addWidget(self.start_button)
        row2.addWidget(self.stop_button)
        card.layout_.addLayout(row1)
        card.layout_.addLayout(row2)
        return card

    def _build_battery_card(self) -> Card:
        card = Card("Battery")
        self.profile_label = QLabel("—")
        self.profile_label.setStyleSheet("font-size: 12pt; font-weight: 700;")
        self.profile_label.setWordWrap(True)
        self.reliability_badge = Badge()
        card.add(self.profile_label)
        card.layout_.addWidget(self.reliability_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.battery_info = KeyValueList(["Voltage", "Temperature", "Sweep"])
        card.add(self.battery_info)
        card.layout_.addStretch(1)
        self.voltage_label = self.battery_info.values["Voltage"]
        self.temperature_label = self.battery_info.values["Temperature"]
        return card

    # ================================================================== state
    @property
    def is_running(self) -> bool:
        return self._running

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.sim_radio.setEnabled(not running)
        self.serial_radio.setEnabled(not running)
        self.battery_name.setEnabled(not running)
        self.pdf_button.setEnabled(not running and self.current_measurement_id is not None)
        self._update_controls()

    def _update_controls(self) -> None:
        sim = self.sim_radio.isChecked()
        idle = not self._running
        self.source_stack.setCurrentIndex(0 if sim else 1)
        self.spectrum_combo.setEnabled(sim and idle)
        self.points_combo.setEnabled(sim and idle)
        has_ports = self.port_combo.currentData() is not None
        self.port_combo.setEnabled(not sim and idle and has_ports)
        self.refresh_button.setEnabled(not sim and idle)

    @Slot()
    def refresh_ports(self) -> None:
        current = self.port_combo.currentData()
        self.port_combo.clear()
        ports = list_serial_ports()
        for device, description in ports:
            label = device if description in ("", device, "n/a") else f"{device} - {description}"
            self.port_combo.addItem(label, device)
        if not ports:
            self.port_combo.addItem("No COM port found - connect the ESP32 and refresh", None)
        elif current is not None:
            i = self.port_combo.findData(current)
            if i >= 0:
                self.port_combo.setCurrentIndex(i)
        self._update_controls()

    def _refresh_battery_names(self) -> None:
        text = self.battery_name.currentText()
        self.battery_name.clear()
        self.battery_name.addItems([b.name for b in self.db.list_batteries()])
        self.battery_name.setCurrentText(text)

    def current_config(self) -> SourceConfig:
        if self.sim_radio.isChecked():
            return SourceConfig(kind="simulator", spectrum_file=self.spectrum_combo.currentData(),
                                n_points=self.points_combo.currentData(),
                                noise=self.sim_noise, delay_s=self.sim_delay_s)
        return SourceConfig(kind="serial", port=self.port_combo.currentData() or "")

    @Slot(int)
    def show_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        (self.nav_dashboard if index == 0 else self.nav_history).setChecked(True)
        if index == 1:
            self.history.refresh()

    # ================================================================== measurement
    @Slot()
    def start_measurement(self) -> None:
        if self._running:
            return
        self._hide_messages()
        config = self.current_config()
        if not config.is_simulator and not config.port:
            self._show_error("No COM port selected. Connect the ESP32 with USB, press "
                             "Refresh and choose its port.")
            return
        self.show_page(0)
        self._release_retired()
        self.points = []
        self.last_result = self.last_outcome = None
        self.last_status = None
        self.current_measurement_id = None
        self.nyquist.clear_points()
        self.bode.clear_points()
        self.table.setRowCount(0)
        self._clear_results("Measuring ...")
        self.dash_subtitle.setText(f"Measuring with the {config.describe()} ...")
        expected = config.expected_points()
        self.progress.setRange(0, expected or 0)      # (0, 0) = "busy" animation
        self.progress.setValue(0)
        self.progress.show()

        # No Qt parent and no deleteLater(): Python alone owns the thread and the worker
        # (see _on_thread_finished).
        self._thread = QThread()
        self._worker = MeasurementWorker(config, predictor=self.predictor, database=self.db,
                                         battery_name=self.battery_name.currentText())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        # QueuedConnection: the handlers ALWAYS run in the UI thread (widgets may only be
        # touched there). Qt would usually pick this by itself, but PySide6 can get it
        # wrong (e.g. for a slot overridden in a subclass), so it is stated explicitly.
        queued = Qt.ConnectionType.QueuedConnection
        self._worker.point.connect(self._on_point, queued)
        self._worker.stage.connect(self._on_stage, queued)
        self._worker.finished.connect(self._on_finished, queued)
        self._worker.cancelled.connect(self._on_cancelled, queued)
        self._worker.failed.connect(self._on_failed, queued)
        # Direct connection: quit() runs in the worker thread at once, so the thread
        # also ends while the UI thread is blocked (closeEvent waits for it).
        self._worker.done.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._thread.finished.connect(self._on_thread_finished, queued)

        self._set_running(True)
        self.status.showMessage(f"Measuring with {config.describe()} ...")
        self._thread.start()

    @Slot()
    def stop_measurement(self) -> None:
        if self._worker is not None and self._running:
            self._worker.request_stop()      # thread-safe flag; checked between points
            self.stop_button.setEnabled(False)
            self.status.showMessage("Stopping ...")

    @Slot(object)
    def _on_point(self, p: ImpedancePoint) -> None:
        self.points.append(p)
        self.nyquist.add_point(p)
        self.bode.add_point(p)
        self._append_row(p)
        if self.progress.maximum() > 0:
            self.progress.setValue(min(len(self.points), self.progress.maximum()))
        self.status.showMessage(f"Measuring ... point {len(self.points)}: {p.frequency_hz:g} Hz")

    @Slot(str)
    def _on_stage(self, text: str) -> None:
        self.status.showMessage(text)
        for card in (self.soh_card, self.soc_card, self.rul_card):
            card.note_label.setText(text)

    @Slot(object)
    def _on_finished(self, outcome: MeasurementOutcome) -> None:
        result = outcome.result
        self.last_outcome, self.last_result, self.last_status = outcome, result, "complete"
        self.current_measurement_id = outcome.measurement_id
        info = {"id": outcome.measurement_id, "battery": self.battery_name.currentText().strip(),
                "measured_at": outcome.measured_at, "voltage": result.battery_voltage_v,
                "temperature": result.temperature_c}
        self._show_results(result.points,
                           outcome.analysis.to_dict() if outcome.analysis else None,
                           outcome.report.to_dict() if outcome.report else None, info)
        problems = []
        if outcome.analysis_error:
            problems.append(f"Analysis: {outcome.analysis_error.strip()}")
        if outcome.save_error:
            problems.append(f"The measurement was NOT saved: {outcome.save_error}")
        if problems:
            self._show_warning("\n".join(problems))
        if outcome.measurement_id is not None:
            self._refresh_battery_names()
            self.history.refresh()
        self.status.showMessage(self._summary_text(outcome))

    @Slot(object)
    def _on_cancelled(self, partial: MeasurementResult) -> None:
        self.last_result, self.last_status = partial, "cancelled"
        self._clear_results("Stopped - not analysed")
        self.dash_subtitle.setText(f"Stopped after {len(partial.points)} point(s) - not saved")
        self.status.showMessage(f"Stopped by user after {len(partial.points)} point(s) "
                                "(STOP_EIS sent).")

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.last_status = "failed"
        self._clear_results("Measurement failed")
        self.dash_subtitle.setText("Measurement failed")
        self._show_error(message)
        self.status.showMessage("Measurement failed - see the message above.")

    @Slot()
    def _on_thread_finished(self) -> None:
        # The sweep thread has ended. Its QThread and worker are NOT deleted here:
        # deleting them inside a slot of the thread's own signal, or letting both Qt
        # (deleteLater) and Python delete them, crashes PySide at random moments
        # (Python's garbage collector then touches an already deleted object).
        # They are kept until the next sweep starts and then released by Python alone.
        self._retired = (self._thread, self._worker)
        self._worker = None
        self._thread = None
        self.nyquist.hide_latest()
        self.bode.hide_latest()
        if not self.points:                              # failed before any point
            self.progress.hide()
        elif self.progress.maximum() == 0:               # end the "busy" animation
            self.progress.setRange(0, len(self.points))
            self.progress.setValue(len(self.points))
        self._set_running(False)

    # ================================================================== results
    def open_measurement(self, measurement_id: int) -> None:
        """Show a saved measurement (from the History page) on the dashboard."""
        if self._running:
            return
        m = self.db.get_measurement(measurement_id)
        if m is None:
            self._show_error(f"Measurement #{measurement_id} no longer exists.")
            return
        self._hide_messages()
        self.current_measurement_id = m.id
        self.points = list(m.points)
        self.nyquist.set_points(m.points)
        self.bode.set_points(m.points)
        self.nyquist.hide_latest()
        self.bode.hide_latest()
        self.progress.hide()
        prediction = m.predictions[0]["details"] if m.predictions else None
        self._show_results(m.points, m.analysis, prediction,
                           {"id": m.id, "battery": m.battery_name or "", "measured_at": m.measured_at,
                            "voltage": m.battery_voltage_v, "temperature": m.temperature_c})
        self.pdf_button.setEnabled(True)
        self.show_page(0)
        self.status.showMessage(f"Opened measurement #{m.id}.")

    def _show_results(self, points, analysis: Optional[dict], prediction: Optional[dict],
                      info: Dict[str, Any]) -> None:
        self._shown = (points, analysis, prediction, info)
        self.table.setRowCount(0)
        for p in points:
            self._append_row(p)
        # fitted curve
        fit = (analysis or {}).get("fit")
        f = np.array([p.frequency_hz for p in points]) if points else np.array([])
        ff = zf = None
        if fit and f.size:
            ff = np.logspace(np.log10(f.min()), np.log10(f.max()), 200)
            zf = fit_curve_from_dict(fit, ff)
        self.nyquist.set_fit(zf)
        self.bode.set_fit(ff if zf is not None else None, zf)
        self._fill_analysis(analysis)
        self._fill_predictions(prediction)
        # battery card
        self.voltage_label.setText("—" if info.get("voltage") is None else f"{info['voltage']:.2f} V")
        self.temperature_label.setText("—" if info.get("temperature") is None
                                       else f"{info['temperature']:.1f} °C")
        if f.size:
            self.battery_info.set("Sweep", f"{f.size} points, {f.max():g} → {f.min():g} Hz")
        parts = [f"Measurement #{info['id']}" if info.get("id") else "Not saved"]
        if info.get("battery"):
            parts.append(info["battery"])
        if info.get("measured_at"):
            parts.append(to_local_time(info["measured_at"]))
        self.dash_subtitle.setText("  ·  ".join(parts))

    def _fill_analysis(self, analysis: Optional[dict]) -> None:
        a = self.analysis_info
        a.clear()
        if not analysis:
            a.set("Circuit", "Not analysed")
            return
        fit = analysis.get("fit")
        feats = analysis.get("features") or {}
        if fit:
            a.set("Circuit", f"{fit['model']}", fit.get("description", ""))
            params = fit.get("params") or {}
            if "Rs" in params:
                a.set("Rs (ohmic)", f"{params['Rs'] * 1e3:.3f} mΩ")
            if "Rct" in params:
                a.set("Rct (charge transfer)", f"{params['Rct'] * 1e3:.3f} mΩ")
            if fit.get("tau_s"):
                a.set("Time constant", f"{fit['tau_s'] * 1e3:.3g} ms")
            a.set("Fit error", f"{fit['rel_error_pct']:.2f} %")
        else:
            a.set("Circuit", "No circuit could be fitted")
            if feats.get("rs_estimate_ohm") is not None:
                a.set("Rs (ohmic)", f"{feats['rs_estimate_ohm'] * 1e3:.3f} mΩ (estimate)")
        notes = list(analysis.get("warnings") or []) + list(analysis.get("notes") or [])
        if notes:
            warn = len(analysis.get("warnings") or [])
            a.set("Notes", f"{len(notes)} note(s)" + (f", {warn} warning(s)" if warn else "")
                  + " - hover to read", "\n".join(notes))

    def _fill_predictions(self, prediction: Optional[dict]) -> None:
        t = theme.current()
        preds = (prediction or {}).get("predictions") or {}
        unavailable = (prediction or {}).get("unavailable") or {}
        for key, card in (("soh_percent", self.soh_card), ("soc_percent", self.soc_card),
                          ("rul_cycles", self.rul_card)):
            d = preds.get(key)
            if d is None:
                why = unavailable.get(key) or ("No prediction" if prediction else "No ML models")
                card.set_empty(why[0].upper() + why[1:])
                continue
            value, err, reliable = d["value"], d.get("expected_error"), d.get("reliable", True)
            if key == "soh_percent":
                status = soh_status(value)
                color = theme.level_color(status.level)
                badge = (status.label, color)
                text, frac = f"{value:.1f}", value / 100
                note = f"±{err:.1f} % typical error" if err is not None else ""
            elif key == "soc_percent":
                color, badge = t["accent"], ("", "")
                text, frac = f"{value:.0f}", value / 100
                note = f"±{err:.1f} % typical error" if err is not None else ""
            else:
                color, badge = t["accent"], ("", "")
                text, frac = f"{value:.0f}", None
                note = (f"cycles to {SOH_END_OF_LIFE:.0f} % capacity"
                        + (f"\n±{err:.0f} cycles typical error" if err is not None else ""))
            if not reliable:
                color, badge = t["unknown"], ("Approximate", t["ageing"])
            card.set_metric(value, text, frac, color, note, badge)
        # battery card
        if prediction and prediction.get("profile_name"):
            how = "auto-detected" if prediction.get("auto_selected", True) else "chosen"
            self.profile_label.setText(prediction["profile_name"])
            self.profile_label.setToolTip(f"Battery type of the ML models ({how})")
            if not preds:
                self.reliability_badge.set_state("No prediction", t["unknown"])
            elif prediction.get("reliable", True):
                self.reliability_badge.set_state("✓ Matches training data", t["good"])
            else:
                self.reliability_badge.set_state("⚠ Approximate - unfamiliar battery", t["ageing"])
        else:
            self.profile_label.setText("Unknown battery type")
            self.reliability_badge.set_state("No prediction", t["unknown"])

    def _clear_results(self, note: str) -> None:
        self._shown = None
        for card in (self.soh_card, self.soc_card, self.rul_card):
            card.set_empty(note)
        self.profile_label.setText("—")
        self.reliability_badge.set_state("", theme.current()["unknown"])
        self.battery_info.clear()
        self.analysis_info.clear()
        self.nyquist.set_fit(None)
        self.bode.set_fit(None, None)
        self.pdf_button.setEnabled(False)

    def _append_row(self, p: ImpedancePoint) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [f"{p.frequency_hz:g}", f"{p.z_real * 1e3:.3f}", f"{p.z_imag * 1e3:.3f}",
                  f"{p.magnitude * 1e3:.3f}", f"{p.phase_deg:.2f}"]
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, col, item)
        self.table.scrollToBottom()

    @staticmethod
    def _summary_text(outcome: MeasurementOutcome) -> str:
        parts = [f"Measurement #{outcome.measurement_id} saved" if outcome.measurement_id
                 else "Measurement complete (not saved)",
                 f"{len(outcome.result.points)} points"]
        if outcome.result.skipped_lines:
            parts.append(f"{outcome.result.skipped_lines} invalid line(s) skipped")
        report = outcome.report
        if report is not None:
            for p in report.predictions.values():
                if p.unit == "cycles":
                    parts.append(f"{_short(p.target)} {p.value:.0f} cycles")
                else:
                    parts.append(f"{_short(p.target)} {p.value:.1f} %")
        return "  ·  ".join(parts)

    # ================================================================== PDF report
    def export_report(self, measurement_id: Optional[int] = None) -> Optional[str]:
        mid = measurement_id if measurement_id is not None else self.current_measurement_id
        if mid is None:
            return None
        m = self.db.get_measurement(mid)
        if m is None:
            self._show_error(f"Measurement #{mid} no longer exists.")
            return None
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        date = to_local_time(m.measured_at)[:10]
        default = Path(folder or ".") / _safe_filename(
            f"Battery report - {m.battery_name or 'measurement'} #{m.id} {date}.pdf")
        path = ask_save_path(self, str(default))
        if not path:
            return None
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            create_report(self.db, mid, path)
        except (ReportError, OSError) as exc:
            self._show_error(f"Could not create the PDF report: {exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self.status.showMessage(f"PDF report saved: {path}")
        open_file(path)
        return path

    # ================================================================== misc
    def _on_deleted(self, measurement_id: int) -> None:
        if measurement_id == self.current_measurement_id:
            self.current_measurement_id = None
            self.pdf_button.setEnabled(False)
            self.dash_subtitle.setText(f"Measurement #{measurement_id} was deleted")
        self._refresh_battery_names()

    def toggle_theme(self) -> None:
        self.set_theme("light" if theme.current_name() == "dark" else "dark")

    def set_theme(self, name: str) -> None:
        theme.apply(QApplication.instance(), name)
        self.settings.setValue("theme", theme.current_name())
        self.nyquist.apply_theme()
        self.bode.apply_theme()
        self.history.apply_theme()
        self._update_theme_button()
        self._update_legend()
        if self._shown is not None:                     # recolour the result cards
            self._show_results(*self._shown)
        else:
            for card in (self.soh_card, self.soc_card, self.rul_card):
                card.set_empty(card.note_label.text())

    def _update_legend(self) -> None:
        t = theme.current()
        self.chart_legend.setText(
            f"<span style='color:{t['point']}'>●</span> measured &nbsp;&nbsp;&nbsp;"
            f"<span style='color:{t['latest']}'>●</span> latest point (while measuring) "
            f"&nbsp;&nbsp;&nbsp;<span style='color:{t['fit']}'>━</span> fitted equivalent circuit")
        self.chart_legend.setStyleSheet(f"color: {t['muted']};")

    def _update_theme_button(self) -> None:
        dark = theme.current_name() == "dark"
        self.theme_button.setText("☀   Light theme" if dark else "☾   Dark theme")

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def _show_warning(self, message: str) -> None:
        self.warning_label.setText(message)
        self.warning_label.show()

    def _hide_messages(self) -> None:
        for banner in (self.error_label, self.warning_label):
            banner.clear()
            banner.hide()

    def _show_about(self) -> None:
        QMessageBox.about(self, "About EIS Battery Analyzer",
                          f"<b>EIS Battery Analyzer {__version__}</b><br>"
                          "Electrochemical impedance spectroscopy of Li-ion batteries:<br>"
                          "ESP32 measurement, equivalent-circuit analysis and ML "
                          "predictions of SOH, SOC and RUL, with PDF health reports.<br><br>"
                          f"Database: {self.db.path}")

    def _release_retired(self) -> None:
        """Free the thread and worker of the previous sweep (it ended long ago; wait()
        only guarantees that the thread has fully exited before it is deleted)."""
        if self._retired is not None:
            thread, _worker = self._retired
            thread.wait()
            self._retired = None

    def closeEvent(self, event) -> None:
        """Stop a running sweep before the window closes (otherwise Qt aborts with
        'QThread destroyed while thread is still running')."""
        if self._thread is not None and self._thread.isRunning():
            self._worker.request_stop()
            if not self._thread.wait(STOP_WAIT_MS):
                log.warning("The measurement thread did not stop in time")
        event.accept()


def _short(target: str) -> str:
    return {"soh_percent": "SOH", "soc_percent": "SOC", "rul_cycles": "RUL"}.get(target, target)

