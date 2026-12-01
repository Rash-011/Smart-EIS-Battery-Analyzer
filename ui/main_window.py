"""Main window of the EIS Analyzer.

Step 5: choose a source (simulator or ESP32 on a COM port), start / stop a sweep and
watch the Nyquist and Bode plots and the points table fill in live.
(Step 6 adds the analysis, SOH / SOC / RUL predictions, saving and the history.)

Threading: the sweep runs in a MeasurementWorker inside a QThread (ui/worker.py).
This window only reacts to the worker's signals, so it never freezes.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QThread, Qt, Slot
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QGridLayout,
                               QGroupBox, QHeaderView, QLabel, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QRadioButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout,
                               QWidget)

from eis import __version__
from eis.acquisition import MeasurementResult
from eis.impedance import ImpedancePoint
from eis.samples import load_spectrum_csv

from .plots import BodePlot, NyquistPlot
from .worker import MeasurementWorker, SourceConfig, list_samples, list_serial_ports

log = logging.getLogger(__name__)

POINT_OPTIONS = [(5, "5  (ESP32 sweep, 1 kHz → 1 Hz)"), (25, "25  (1 kHz → 0.1 Hz)")]
TABLE_COLUMNS = ["Frequency (Hz)", "Z_real (mΩ)", "Z_imag (mΩ)", "|Z| (mΩ)", "Phase (°)"]
CIRCUIT_LABEL = "Randles circuit (synthetic test battery)"
STOP_WAIT_MS = 5000          # on close: how long to wait for a running sweep to stop

ERROR_STYLE = ("background-color: #fdecea; color: #611a15; border: 1px solid #f1aeb5;"
               "border-radius: 4px; padding: 6px;")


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


class MainWindow(QMainWindow):
    def __init__(self, sim_delay_s: float = 0.4, sim_noise: float = 0.01):
        super().__init__()
        self.sim_delay_s = sim_delay_s
        self.sim_noise = sim_noise
        self._thread: Optional[QThread] = None
        self._worker: Optional[MeasurementWorker] = None
        self._running = False
        self.points: List[ImpedancePoint] = []
        self.last_result: Optional[MeasurementResult] = None
        self.last_status: Optional[str] = None       # "complete" / "cancelled" / "failed"

        self.setWindowTitle(f"EIS Battery Analyzer {__version__}")
        self.resize(1250, 820)
        self.setMinimumSize(900, 600)
        self._build_menu()
        self._build_ui()
        self.refresh_ports()
        self._set_running(False)
        self.status.showMessage("Ready - choose a source and press Start (F5).")

    # ------------------------------------------------------------------ layout
    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        quit_action = QAction("&Quit", self, shortcut=QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(self._show_about)
        help_menu.addAction(about)

    def _build_ui(self) -> None:
        # --- measurement source
        box = QGroupBox("Measurement source")
        grid = QGridLayout(box)
        self.sim_radio = QRadioButton("Simulator")
        self.serial_radio = QRadioButton("ESP32 (USB serial)")
        self.sim_radio.setChecked(True)
        self.source_group = QButtonGroup(self)
        self.source_group.addButton(self.sim_radio)
        self.source_group.addButton(self.serial_radio)
        self.source_group.buttonToggled.connect(lambda *_: self._update_controls())

        self.battery_combo = QComboBox()
        self.battery_combo.addItem(CIRCUIT_LABEL, None)
        for path in list_samples():
            self.battery_combo.addItem("Real spectrum: " + sample_label(path), str(path))
        self.battery_combo.setToolTip("The simulator can replay REAL battery measurements "
                                      "from the samples/ folder")
        self.points_combo = QComboBox()
        for n, label in POINT_OPTIONS:
            self.points_combo.addItem(label, n)

        self.port_combo = QComboBox()
        self.refresh_button = QToolButton(text="↻ Refresh")
        self.refresh_button.setToolTip("Search for COM ports again")
        self.refresh_button.clicked.connect(self.refresh_ports)

        self.start_button = QPushButton("▶  Start")
        self.start_button.setToolTip("Start a sweep (F5)")
        self.start_button.setDefault(True)
        self.start_button.setMinimumWidth(110)
        self.start_button.clicked.connect(self.start_measurement)
        self.stop_button = QPushButton("■  Stop")
        self.stop_button.setToolTip("Stop the sweep (Esc) - sends STOP_EIS to the device")
        self.stop_button.setMinimumWidth(110)
        self.stop_button.clicked.connect(self.stop_measurement)

        grid.addWidget(self.sim_radio, 0, 0)
        grid.addWidget(QLabel("Battery:"), 0, 1)
        grid.addWidget(self.battery_combo, 0, 2)
        grid.addWidget(QLabel("Points:"), 0, 3)
        grid.addWidget(self.points_combo, 0, 4)
        grid.addWidget(self.serial_radio, 1, 0)
        grid.addWidget(QLabel("Port:"), 1, 1)
        grid.addWidget(self.port_combo, 1, 2)
        grid.addWidget(self.refresh_button, 1, 3, 1, 2, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self.start_button, 0, 5)
        grid.addWidget(self.stop_button, 1, 5)
        grid.setColumnStretch(2, 1)

        QShortcut(QKeySequence(Qt.Key.Key_F5), self, activated=self.start_measurement)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.stop_measurement)

        # --- error banner (not a pop-up: it never blocks the window)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(ERROR_STYLE)
        self.error_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error_label.hide()

        # --- plots and points table
        self.nyquist = NyquistPlot()
        self.bode = BodePlot()
        plots = QSplitter(Qt.Orientation.Horizontal)
        plots.addWidget(self.nyquist)
        plots.addWidget(self.bode)
        plots.setSizes([600, 600])

        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)

        main_split = QSplitter(Qt.Orientation.Vertical)
        main_split.addWidget(plots)
        main_split.addWidget(self.table)
        main_split.setSizes([560, 200])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(box)
        layout.addWidget(self.error_label)
        layout.addWidget(main_split, stretch=1)
        self.setCentralWidget(central)

        # --- status bar
        self.status = self.statusBar()
        self.progress = QProgressBar()
        self.progress.setFixedWidth(190)
        self.progress.setFormat("%v / %m points")
        self.progress.hide()
        self.voltage_label = QLabel("Battery: – V")
        self.temperature_label = QLabel("Temperature: – °C")
        for widget in (self.progress, self.voltage_label, self.temperature_label):
            self.status.addPermanentWidget(widget)

    # ------------------------------------------------------------------ state
    @property
    def is_running(self) -> bool:
        return self._running

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.sim_radio.setEnabled(not running)
        self.serial_radio.setEnabled(not running)
        self._update_controls()

    def _update_controls(self) -> None:
        sim = self.sim_radio.isChecked()
        idle = not self._running
        self.battery_combo.setEnabled(sim and idle)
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

    def current_config(self) -> SourceConfig:
        if self.sim_radio.isChecked():
            return SourceConfig(kind="simulator", spectrum_file=self.battery_combo.currentData(),
                                n_points=self.points_combo.currentData(),
                                noise=self.sim_noise, delay_s=self.sim_delay_s)
        return SourceConfig(kind="serial", port=self.port_combo.currentData() or "")

    # ------------------------------------------------------------------ measurement
    @Slot()
    def start_measurement(self) -> None:
        if self._running:
            return
        self._hide_error()
        config = self.current_config()
        if not config.is_simulator and not config.port:
            self._show_error("No COM port selected. Connect the ESP32 with USB, press "
                             "Refresh and choose its port.")
            return

        self.points = []
        self.last_result = None
        self.last_status = None
        self.nyquist.clear_points()
        self.bode.clear_points()
        self.table.setRowCount(0)
        self.voltage_label.setText("Battery: – V")
        self.temperature_label.setText("Temperature: – °C")
        expected = config.expected_points()
        self.progress.setRange(0, expected or 0)      # (0, 0) = "busy" animation
        self.progress.setValue(0)
        self.progress.show()

        self._thread = QThread(self)
        self._worker = MeasurementWorker(config)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.point.connect(self._on_point)
        self._worker.finished.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        # Direct connection: quit() runs in the worker thread at once, so the thread
        # also ends while the UI thread is blocked (closeEvent waits for it).
        self._worker.done.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._thread.finished.connect(self._on_thread_finished)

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
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [f"{p.frequency_hz:g}", f"{p.z_real * 1e3:.3f}", f"{p.z_imag * 1e3:.3f}",
                  f"{p.magnitude * 1e3:.3f}", f"{p.phase_deg:.2f}"]
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, col, item)
        self.table.scrollToBottom()
        if self.progress.maximum() > 0:
            self.progress.setValue(min(len(self.points), self.progress.maximum()))
        self.status.showMessage(f"Measuring ... point {len(self.points)}: {p.frequency_hz:g} Hz")

    @Slot(object)
    def _on_finished(self, result: MeasurementResult) -> None:
        self.last_result, self.last_status = result, "complete"
        if len(result.points) != len(self.points):     # keep plots identical to the result
            self._show_points(result.points)
        self._show_conditions(result)
        skipped = f", {result.skipped_lines} invalid line(s) skipped" if result.skipped_lines else ""
        self.status.showMessage(f"Measurement {result.measurement_id} complete: "
                                f"{len(result.points)} points{skipped}.")

    @Slot(object)
    def _on_cancelled(self, partial: MeasurementResult) -> None:
        self.last_result, self.last_status = partial, "cancelled"
        self._show_conditions(partial)
        self.status.showMessage(f"Stopped by user after {len(partial.points)} point(s) "
                                "(STOP_EIS sent).")

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.last_status = "failed"
        self._show_error(message)
        self.status.showMessage("Measurement failed - see the message above.")

    @Slot()
    def _on_thread_finished(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        if not self.points:                              # failed before any point
            self.progress.hide()
        elif self.progress.maximum() == 0:               # end the "busy" animation
            self.progress.setRange(0, len(self.points))
            self.progress.setValue(len(self.points))
        self._set_running(False)

    # ------------------------------------------------------------------ helpers
    def _show_points(self, points: List[ImpedancePoint]) -> None:
        self.points = []
        self.nyquist.clear_points()
        self.bode.clear_points()
        self.table.setRowCount(0)
        for p in points:
            self._on_point(p)

    def _show_conditions(self, result: MeasurementResult) -> None:
        if result.battery_voltage_v is not None:
            self.voltage_label.setText(f"Battery: {result.battery_voltage_v:.2f} V")
        if result.temperature_c is not None:
            self.temperature_label.setText(f"Temperature: {result.temperature_c:.1f} °C")

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def _hide_error(self) -> None:
        self.error_label.clear()
        self.error_label.hide()

    def _show_about(self) -> None:
        QMessageBox.about(self, "About EIS Battery Analyzer",
                          f"<b>EIS Battery Analyzer {__version__}</b><br>"
                          "Electrochemical impedance spectroscopy of Li-ion batteries:<br>"
                          "ESP32 measurement, equivalent-circuit analysis and ML "
                          "predictions of SOH, SOC and RUL.")

    def closeEvent(self, event) -> None:
        """Stop a running sweep before the window closes (otherwise Qt aborts with
        'QThread destroyed while thread is still running')."""
        if self._thread is not None and self._thread.isRunning():
            self._worker.request_stop()
            if not self._thread.wait(STOP_WAIT_MS):
                log.warning("The measurement thread did not stop in time")
        event.accept()
