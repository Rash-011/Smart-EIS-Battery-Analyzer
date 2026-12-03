"""Run one EIS measurement in a background thread and report to the UI with Qt signals.

A sweep takes seconds (a real 1 Hz point alone takes >= 1 s). If it ran in the UI
thread, the window would freeze until the sweep ended. So the backend's
run_measurement() (Step 1) runs here, in a QThread, and this worker only EMITS
SIGNALS - it never touches a widget. Qt delivers the signals to the UI thread.

After a complete sweep the worker also runs the rest of the backend - circuit analysis
(Step 2), SOH / SOC / RUL prediction (Step 4) and saving (Step 3) - so the UI thread
never waits for any of it.

    worker.point      every impedance point, as soon as it arrives (live graphs)
    worker.stage      text of the current step ("Analysing ...", "Predicting ...")
    worker.finished   a MeasurementOutcome: result + analysis + prediction + saved id
    worker.cancelled  the points received before the user pressed Stop (not saved)
    worker.failed     a message for the user (port busy, timeout, ESP32 error ...)
    worker.done       always emitted last (the UI uses it to clean up the thread)
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import QObject, Signal, Slot

from eis.acquisition import (MeasurementCancelled, MeasurementError, MeasurementResult,
                             run_measurement)
from eis.analysis import AnalysisError, AnalysisResult, analyze_measurement
from eis.features import ESP32_FREQUENCIES
from eis.prediction import PredictionReport, save_report
from eis.samples import load_spectrum_csv
from eis.sources import RealSerialSource, SimulatedESP32
from eis.storage import utc_now

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "samples"
SERIAL_TIMEOUT_S = 120.0          # a real sweep down to 1 Hz with averaging can be slow


@dataclass
class SourceConfig:
    """Where the measurement comes from (filled in from the UI controls)."""
    kind: str = "simulator"               # "simulator" or "serial"
    port: str = ""                        # serial: e.g. "COM3"
    baudrate: int = 115200
    spectrum_file: Optional[str] = None   # simulator: replay this real spectrum (samples/*.csv)
    n_points: int = 5                     # simulator: 5 = ESP32 sweep, more = 1 kHz -> 0.1 Hz
    noise: float = 0.01                   # simulator: relative noise of |Z|
    delay_s: float = 0.4                  # simulator: pause between points

    @property
    def is_simulator(self) -> bool:
        return self.kind == "simulator"

    def expected_points(self) -> Optional[int]:
        """Number of points the sweep will send, if known in advance."""
        return self.n_points if self.is_simulator else None

    def timeout_s(self) -> float:
        if self.is_simulator:
            return max(30.0, self.n_points * self.delay_s * 3 + 10)
        return SERIAL_TIMEOUT_S

    def source_label(self) -> str:
        """Short text saved with the measurement (like main.py: 'simulator' or 'COM3')."""
        if self.is_simulator:
            return "simulator" + (f" ({Path(self.spectrum_file).stem})"
                                  if self.spectrum_file else "")
        return self.port

    def describe(self) -> str:
        if self.is_simulator:
            what = Path(self.spectrum_file).stem if self.spectrum_file else "circuit"
            return f"simulator ({what}, {self.n_points} points)"
        return f"{self.port} @ {self.baudrate} baud"


def sim_frequencies(n_points: int) -> List[float]:
    """5 -> the ESP32 sweep; otherwise n log-spaced frequencies 1000 Hz -> 0.1 Hz."""
    if n_points == len(ESP32_FREQUENCIES):
        return list(ESP32_FREQUENCIES)
    if n_points < 2:
        raise ValueError("the simulator needs at least 2 points")
    return [round(1000 * 10 ** (-4 * i / (n_points - 1)), 4) for i in range(n_points)]


def make_source(config: SourceConfig):
    """Create the data source for a config. ValueError if the config is not usable."""
    if config.is_simulator:
        kwargs = dict(frequencies=sim_frequencies(config.n_points), noise=config.noise,
                      delay_s=config.delay_s)
        if config.spectrum_file:
            sample = load_spectrum_csv(config.spectrum_file)
            kwargs.update(spectrum=(sample.frequency_hz, sample.z),
                          temperature_c=sample.number("temperature_c"))
        return SimulatedESP32(**kwargs)
    if config.kind != "serial":
        raise ValueError(f"unknown source kind {config.kind!r}")
    if not config.port:
        raise ValueError("Choose a COM port first (connect the ESP32 and press Refresh).")
    return RealSerialSource(config.port, config.baudrate)


def port_error_message(port: str, exc: BaseException, opened: bool) -> str:
    """Plain advice for a serial-port problem (pyserial's own texts are cryptic)."""
    details = str(exc) or type(exc).__name__
    if opened:
        return (f"Lost the connection to {port} during the measurement - was the USB cable "
                f"unplugged or the ESP32 reset?\n(Details: {details})")
    low = details.lower()
    if isinstance(exc, PermissionError) or "access is denied" in low or "permission" in low \
            or "busy" in low:
        hint = (f"{port} is being used by another program. Close the Arduino Serial Monitor "
                "(or any other serial terminal) and try again.")
    elif isinstance(exc, FileNotFoundError) or "cannot find" in low or "no such file" in low \
            or "not found" in low:
        hint = (f"{port} was not found. Is the ESP32 plugged in? Press Refresh and choose its "
                "port again.")
    else:
        hint = ("Is the ESP32 plugged in, and is the port closed in other programs "
                "(e.g. the Arduino Serial Monitor)?")
    return f"Could not open {port}. {hint}\n(Details: {details})"


def list_serial_ports() -> List[Tuple[str, str]]:
    """(port, description) of every serial port, e.g. ("COM3", "USB-SERIAL CH340")."""
    try:
        from serial.tools import list_ports
    except ImportError:                     # pyserial missing: simulator still works
        return []
    ports = sorted(list_ports.comports(), key=lambda p: p.device)
    return [(p.device, p.description or p.device) for p in ports]


def list_samples() -> List[Path]:
    """Real battery spectra that the simulator can replay."""
    return sorted(SAMPLES_DIR.glob("*.csv"))


@dataclass
class MeasurementOutcome:
    """Everything the backend produced for one complete sweep."""
    result: MeasurementResult
    analysis: Optional[AnalysisResult] = None
    analysis_error: Optional[str] = None
    report: Optional[PredictionReport] = None
    measurement_id: Optional[int] = None     # None = not saved
    save_error: Optional[str] = None
    measured_at: str = ""


class MeasurementWorker(QObject):
    point = Signal(object)        # ImpedancePoint
    stage = Signal(str)           # "Analysing ...", "Predicting ...", "Saving ..."
    finished = Signal(object)     # MeasurementOutcome
    cancelled = Signal(object)    # MeasurementResult with the points received before Stop
    failed = Signal(str)          # message for the user
    done = Signal()               # always last

    def __init__(self, config: SourceConfig, predictor=None, database=None,
                 battery_name: str = "", profile: str = "auto"):
        """predictor: PredictionService (None = no predictions);
        database: EISDatabase (None = do not save)."""
        super().__init__()
        self.config = config
        self.predictor = predictor
        self.database = database
        self.battery_name = battery_name.strip()
        self.profile = profile
        self._stop = threading.Event()

    def request_stop(self) -> None:
        """Ask the sweep to stop. Safe to call from any thread (the Stop button)."""
        self._stop.set()

    @Slot()
    def run(self) -> None:
        opened = False                      # was the port opened before an error?
        started_at = utc_now()
        try:
            source = make_source(self.config)
            with source:
                opened = True
                result = run_measurement(source, timeout_s=self.config.timeout_s(),
                                         on_point=self.point.emit,
                                         should_stop=self._stop.is_set)
        except MeasurementCancelled as exc:
            self.cancelled.emit(exc.partial)
        except MeasurementError as exc:
            self.failed.emit(f"Measurement failed: {exc}")
        except ValueError as exc:           # bad settings, unreadable sample file
            self.failed.emit(str(exc))
        except OSError as exc:              # serial.SerialException is an OSError
            self.failed.emit(port_error_message(self.config.port or "the device", exc, opened))
        except Exception as exc:            # never let the thread die silently
            log.exception("Unexpected error during the measurement")
            self.failed.emit(f"Unexpected error: {type(exc).__name__}: {exc}")
        else:
            self.finished.emit(self._process(result, started_at))
        finally:
            self.done.emit()

    def _process(self, result: MeasurementResult, started_at: str) -> MeasurementOutcome:
        """Analysis -> prediction -> saving. A failing step never loses the measurement."""
        out = MeasurementOutcome(result, measured_at=started_at)
        self.stage.emit("Analysing the spectrum ...")
        try:
            out.analysis = analyze_measurement(result)
        except AnalysisError as exc:
            out.analysis_error = str(exc)
        if self.predictor is not None:
            self.stage.emit("Predicting SOH / SOC / RUL ...")
            try:
                out.report = self.predictor.predict_measurement(result, profile=self.profile)
            except Exception as exc:        # a broken model must not lose the measurement
                log.exception("Prediction failed")
                out.analysis_error = (out.analysis_error or "") + f" Prediction failed: {exc}"
        if self.database is not None:
            self.stage.emit("Saving ...")
            try:
                battery_id = (self.database.get_or_create_battery(self.battery_name)
                              if self.battery_name else None)
                out.measurement_id = self.database.save_measurement(
                    result, out.analysis, battery_id=battery_id,
                    source=self.config.source_label(), measured_at=started_at)
                if out.report is not None:
                    save_report(self.database, out.measurement_id, out.report)
            except Exception as exc:        # disk full, database locked ...
                log.exception("Saving failed")
                out.save_error = str(exc)
        return out
