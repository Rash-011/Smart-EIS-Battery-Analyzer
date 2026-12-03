"""Step 5 tests: the PySide6 window, the measurement worker thread and the live plots.
(Step 6 dashboard features: tests/test_dashboard.py)

Needs:  pip install pytest-qt   (the tests are skipped without it)
They run without showing windows (QT_QPA_PLATFORM=offscreen, see conftest.py).
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QSettings, Qt  # noqa: E402

from eis.features import ESP32_FREQUENCIES, interpolate  # noqa: E402
from eis.samples import load_spectrum_csv  # noqa: E402
from ui import main_window as mw  # noqa: E402
from ui.worker import (MeasurementWorker, SourceConfig, list_samples, make_source,  # noqa: E402
                       port_error_message, sim_frequencies)

ROOT = Path(__file__).resolve().parents[1]
WAIT_MS = 15000


@pytest.fixture
def make_window(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(mw, "list_serial_ports", lambda: [("COM7", "USB-SERIAL CH340")])
    opened = []
    monkeypatch.setattr(mw, "open_file", opened.append)          # never start a PDF viewer

    def make(**kw):
        kw.setdefault("sim_delay_s", 0.0)
        # settings in a temporary file: tests never change the user's real settings
        kw.setdefault("settings", QSettings(str(tmp_path / "settings.ini"),
                                            QSettings.Format.IniFormat))
        w = mw.MainWindow(**kw)
        w.opened_files = opened
        qtbot.addWidget(w)
        w.show()
        return w
    return make


def wait_idle(qtbot, w):
    """Wait until the sweep has ended AND the worker thread has been cleaned up."""
    qtbot.waitUntil(lambda: not w.is_running and w._thread is None, timeout=WAIT_MS)


def start_long_sweep(w):
    """Start a sweep that cannot finish before the test presses Stop, even on a slow PC
    (25 points x 0.3 s = 7.5 s; a 5-point sweep can be over before the first point is drawn)."""
    w.points_combo.setCurrentIndex(w.points_combo.findData(25))
    w.start_measurement()


def select_sample(w, name):
    for i in range(w.spectrum_combo.count()):
        if name in (w.spectrum_combo.itemData(i) or ""):
            w.spectrum_combo.setCurrentIndex(i)
            return
    raise AssertionError(f"sample {name} not in the list")


# ------------------------------------------------------------------ worker (no window)

def test_sim_frequencies():
    assert sim_frequencies(5) == list(ESP32_FREQUENCIES)
    f = sim_frequencies(25)
    assert len(f) == 25 and f[0] == 1000 and f[-1] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        sim_frequencies(1)


def test_make_source():
    sample = str(ROOT / "samples" / "coin_35C02_cycle26_soh91.csv")
    sim = make_source(SourceConfig(spectrum_file=sample, n_points=25))
    assert len(sim.frequencies) == 25 and sim.temperature_c == 35.0
    with pytest.raises(ValueError, match="COM port"):
        make_source(SourceConfig(kind="serial", port=""))
    with pytest.raises(ValueError):
        make_source(SourceConfig(kind="bluetooth"))


def test_worker_emits_points_then_result_then_done():
    worker = MeasurementWorker(SourceConfig(delay_s=0.0))
    events = []
    worker.point.connect(lambda p: events.append(("point", p.frequency_hz)))
    worker.finished.connect(lambda o: events.append(("finished", len(o.result.points))))
    worker.failed.connect(lambda m: events.append(("failed", m)))
    worker.done.connect(lambda: events.append(("done",)))
    worker.run()                           # same thread: signals are delivered directly
    assert events == [("point", f) for f in ESP32_FREQUENCIES] + [("finished", 5), ("done",)]


def test_worker_reports_a_port_that_cannot_be_opened():
    worker = MeasurementWorker(SourceConfig(kind="serial", port="COM_DOES_NOT_EXIST"))
    messages, done = [], []
    worker.failed.connect(messages.append)
    worker.done.connect(lambda: done.append(True))
    worker.run()
    assert done and len(messages) == 1
    assert messages[0].startswith("Could not open COM_DOES_NOT_EXIST. ")
    assert "was not found" in messages[0]


@pytest.mark.parametrize("exc, expected", [
    # pyserial's messages on Windows for a busy and a missing port
    (OSError("could not open port 'COM3': PermissionError(13, 'Access is denied.', None, 5)"),
     "used by another program"),
    (OSError("could not open port 'COM3': FileNotFoundError(2, 'The system cannot find "
             "the file specified.', None, 2)"), "was not found"),
    (OSError("something else"), "Serial Monitor"),
])
def test_port_error_messages(exc, expected):
    assert expected in port_error_message("COM3", exc, opened=False)


def test_cable_unplugged_during_the_sweep(monkeypatch):
    class UnpluggedSource:                  # opens fine, then fails while reading
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def write_line(self, text):
            pass

        def read_line(self):
            raise OSError("ClearCommError failed (PermissionError(13, 'Access is denied.'))")

    monkeypatch.setattr("ui.worker.make_source", lambda config: UnpluggedSource())
    worker = MeasurementWorker(SourceConfig(kind="serial", port="COM3"))
    messages = []
    worker.failed.connect(messages.append)
    worker.run()
    assert messages and messages[0].startswith("Lost the connection to COM3")


# ------------------------------------------------------------------ window

def test_initial_state(make_window):
    w = make_window()
    assert w.start_button.isEnabled() and not w.stop_button.isEnabled()
    assert w.sim_radio.isChecked() and w.spectrum_combo.isVisible()
    assert not w.port_combo.isVisible()                      # simulator selected
    assert w.port_combo.currentData() == "COM7"
    assert w.spectrum_combo.count() == 1 + len(list_samples())
    assert w.table.rowCount() == 0 and not w.error_label.isVisible()
    assert not w.pdf_button.isEnabled()                      # nothing to report yet
    assert w.soh_card.value_label.text() == "—"


def test_serial_controls_follow_the_radio_buttons(make_window):
    w = make_window()
    w.serial_radio.setChecked(True)
    assert not w.sim_radio.isChecked()                       # one source at a time
    assert w.port_combo.isVisible() and w.port_combo.isEnabled() and w.refresh_button.isEnabled()
    assert not w.spectrum_combo.isVisible() and not w.points_combo.isVisible()


def test_simulated_sweep_fills_plots_and_table_live(make_window, qtbot):
    w = make_window()
    with qtbot.waitSignal(w.status.messageChanged, timeout=WAIT_MS):
        qtbot.mouseClick(w.start_button, Qt.MouseButton.LeftButton)
    wait_idle(qtbot, w)
    assert w.last_status == "complete" and len(w.last_result.points) == 5
    assert w.table.rowCount() == 5 and w.table.item(0, 0).text() == "1000"
    x, y = w.nyquist.curve.getData()
    assert len(x) == 5 and len(w.bode.points) == 5
    assert "Measurement #1 saved" in w.status.currentMessage()
    assert w.voltage_label.text() == "3.70 V"
    assert w.progress.value() == w.progress.maximum() == 5
    assert w.start_button.isEnabled() and not w.stop_button.isEnabled()


def test_real_sample_is_replayed_and_plotted_in_milliohm(make_window, qtbot):
    w = make_window(sim_noise=0.0)
    select_sample(w, "dib_C02_soh95_soc70")
    w.start_measurement()
    wait_idle(qtbot, w)
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    expected = interpolate(s.frequency_hz, s.z, ESP32_FREQUENCIES)
    x, y = w.nyquist.curve.getData()
    assert np.allclose(x, expected.real * 1e3) and np.allclose(y, -expected.imag * 1e3)
    assert w.table.item(0, 1).text() == f"{expected[0].real * 1e3:.3f}"
    assert w.temperature_label.text() == "25.0 °C"


def test_25_point_sweep(make_window, qtbot):
    w = make_window()
    w.points_combo.setCurrentIndex(w.points_combo.findData(25))
    w.start_measurement()
    wait_idle(qtbot, w)
    assert w.table.rowCount() == 25 and w.table.item(24, 0).text() == "0.1"


def test_stop_button_stops_the_sweep(make_window, qtbot):
    w = make_window(sim_delay_s=0.3)
    start_long_sweep(w)
    assert w.is_running and w.stop_button.isEnabled() and not w.start_button.isEnabled()
    qtbot.waitUntil(lambda: w.table.rowCount() >= 1, timeout=WAIT_MS)
    qtbot.mouseClick(w.stop_button, Qt.MouseButton.LeftButton)
    wait_idle(qtbot, w)
    assert w.last_status == "cancelled" and w.table.rowCount() < 25
    assert "Stopped by user" in w.status.currentMessage()
    assert w.start_button.isEnabled()


def test_escape_key_stops_and_f5_starts(make_window, qtbot):
    w = make_window(sim_delay_s=0.3)
    w.activateWindow()                     # shortcuts work in the active window
    qtbot.waitUntil(w.isActiveWindow, timeout=WAIT_MS)
    w.points_combo.setCurrentIndex(w.points_combo.findData(25))     # long sweep (slow PCs)
    qtbot.keyClick(w, Qt.Key.Key_F5)
    assert w.is_running
    qtbot.waitUntil(lambda: w.table.rowCount() >= 1, timeout=WAIT_MS)
    qtbot.keyClick(w, Qt.Key.Key_Escape)
    wait_idle(qtbot, w)
    assert w.last_status == "cancelled"


def test_port_that_cannot_be_opened_shows_a_message_not_a_crash(make_window, qtbot, monkeypatch):
    monkeypatch.setattr(mw, "list_serial_ports", lambda: [("COM_DOES_NOT_EXIST", "")])
    w = make_window()
    w.refresh_ports()
    w.serial_radio.setChecked(True)
    w.start_measurement()
    wait_idle(qtbot, w)
    assert w.last_status == "failed" and w.error_label.isVisible()
    assert "Could not open COM_DOES_NOT_EXIST" in w.error_label.text()
    assert not w.progress.isVisible()                 # no "0 / 1 points" after a failure
    w.sim_radio.setChecked(True)                      # the next sweep clears the message
    w.start_measurement()
    wait_idle(qtbot, w)
    assert not w.error_label.isVisible() and w.last_status == "complete"


def test_no_port_found(make_window, monkeypatch):
    monkeypatch.setattr(mw, "list_serial_ports", lambda: [])
    w = make_window()
    w.refresh_ports()
    w.serial_radio.setChecked(True)
    assert w.port_combo.currentData() is None and not w.port_combo.isEnabled()
    w.start_measurement()
    assert not w.is_running and "No COM port" in w.error_label.text()


def test_refresh_keeps_the_chosen_port(make_window, monkeypatch):
    w = make_window()
    monkeypatch.setattr(mw, "list_serial_ports", lambda: [("COM3", "x"), ("COM7", "y")])
    w.refresh_ports()
    w.port_combo.setCurrentIndex(w.port_combo.findData("COM7"))
    w.refresh_ports()
    assert w.port_combo.currentData() == "COM7"


def test_closing_during_a_sweep_stops_the_thread(make_window, qtbot):
    w = make_window(sim_delay_s=0.3)
    start_long_sweep(w)
    qtbot.waitUntil(lambda: w.table.rowCount() >= 1, timeout=WAIT_MS)
    thread = w._thread
    w.close()
    assert thread.isFinished()               # no "QThread destroyed while running" crash


def test_frequency_axis_labels_only_decades():
    from ui.plots import FrequencyAxis
    axis = FrequencyAxis("bottom")
    values = [0.0, 0.30103, 0.47712, 1.0, 2.0, 3.0]           # log10 of 1, 2, 3, 10, 100, 1000
    assert axis.logTickStrings(values, 1, 1) == ["1", "", "", "10", "100", "1000"]
    assert axis.logTickStrings([-1.0], 1, 1) == ["0.1"]
    assert axis.logTickStrings([0.30103, 0.47712], 1, 1) == ["2", "3"]   # inside one decade


def test_new_sweep_clears_the_previous_one(make_window, qtbot):
    w = make_window()
    for _ in range(2):
        w.start_measurement()
        wait_idle(qtbot, w)
    assert w.table.rowCount() == 5 and len(w.nyquist.points) == 5 and len(w.bode.points) == 5


def test_garbage_collection_runs_only_in_the_ui_thread(make_window):
    """Automatic GC could start in the worker thread and crash PySide (see ui/gc_guard.py):
    it must be off, with the UI thread collecting on a timer instead."""
    import gc

    from ui import gc_guard
    make_window()
    guard = gc_guard.install()
    assert guard is gc_guard.install()                   # one guard per application
    assert not gc.isenabled() and guard.timer.isActive()

    class Node:
        pass
    for _ in range(guard.threshold[0] + 100):            # create collectable reference cycles
        n = Node()
        n.me = n
    assert gc.get_count()[0] > guard.threshold[0]
    guard.check()                                        # what the timer does every second
    assert gc.get_count()[0] < guard.threshold[0]
