"""Step 6 tests: SOH / SOC / RUL on the dashboard, saving, the History page, the PDF report
and the theme switch. Runs without showing windows (see conftest.py)."""
import pytest

pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QSettings  # noqa: E402

from eis.prediction import PredictionService  # noqa: E402
from eis.storage import EISDatabase  # noqa: E402
from ui import history_page, theme  # noqa: E402
from ui import main_window as mw  # noqa: E402

WAIT_MS = 20000


@pytest.fixture
def make_window(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(mw, "list_serial_ports", lambda: [("COM7", "USB-SERIAL CH340")])
    opened = []
    monkeypatch.setattr(mw, "open_file", opened.append)          # never start a PDF viewer

    def make(**kw):
        kw.setdefault("sim_delay_s", 0.0)
        kw.setdefault("sim_noise", 0.0)
        kw.setdefault("settings", QSettings(str(tmp_path / "settings.ini"),
                                            QSettings.Format.IniFormat))
        w = mw.MainWindow(**kw)
        w.opened_files = opened
        qtbot.addWidget(w)
        w.show()
        return w
    return make


def measure(qtbot, w, sample=None, battery="", points=5):
    w.spectrum_combo.setCurrentIndex(0)
    if sample:
        for i in range(w.spectrum_combo.count()):
            if sample in (w.spectrum_combo.itemData(i) or ""):
                w.spectrum_combo.setCurrentIndex(i)
    w.points_combo.setCurrentIndex(w.points_combo.findData(points))
    w.battery_name.setCurrentText(battery)
    w.start_measurement()
    qtbot.waitUntil(lambda: not w.is_running and w._thread is None, timeout=WAIT_MS)


def test_real_21700_battery_shows_soh_and_soc_cards(make_window, qtbot):
    w = make_window()
    measure(qtbot, w, "dib_C02_soh95_soc70", battery="Pack A")
    report = w.last_outcome.report
    assert abs(report.soh.value - 95.05) < 3                  # known SOH of this real cell
    assert w.soh_card.ring.text == f"{report.soh.value:.1f}"
    assert w.soh_card.badge.text() == "Good"
    assert "typical error" in w.soh_card.note_label.text()
    assert w.soc_card.ring.text == f"{report.soc.value:.0f}"
    assert w.rul_card.value_label.text() == "—"               # no RUL model for 21700 cells
    assert "No model" in w.rul_card.note_label.text()
    assert "21700" in w.profile_label.text()
    assert "Matches" in w.reliability_badge.text()
    assert w.analysis_info.values["Circuit"].text() != "—"
    assert len(w.nyquist.fit_curve.getData()[0]) > 0            # fitted curve drawn
    assert w.pdf_button.isEnabled()
    assert "Pack A" in w.dash_subtitle.text()


def test_coin_cell_shows_rul_and_unknown_battery_is_approximate(make_window, qtbot):
    w = make_window()
    measure(qtbot, w, "coin_35C02_cycle26_soh91")
    assert w.rul_card.value_label.text().endswith("cycles")
    assert abs(w.last_outcome.report.rul.value - 128) < 40
    assert w.soc_card.value_label.text() == "—"
    measure(qtbot, w)                                          # circuit: not a real battery type
    assert w.soh_card.badge.text() == "Approximate"
    assert "Approximate" in w.reliability_badge.text()


def test_measurement_and_prediction_are_saved(make_window, qtbot):
    w = make_window()
    measure(qtbot, w, "dib_C02_soh95_soc70", battery="Pack A")
    m = EISDatabase().get_measurement(w.current_measurement_id)
    assert m.battery_name == "Pack A" and len(m.points) == 5 and m.analysis
    assert m.source == "simulator (dib_C02_soh95_soc70)"
    assert m.predictions[0]["soh_percent"] == pytest.approx(w.last_outcome.report.soh.value)
    assert w.battery_name.findText("Pack A") >= 0                # offered next time


def test_cancelled_sweep_is_not_saved(make_window, qtbot):
    w = make_window(sim_delay_s=0.3)
    w.points_combo.setCurrentIndex(w.points_combo.findData(25))   # cannot finish before Stop
    w.start_measurement()
    qtbot.waitUntil(lambda: w.table.rowCount() >= 1, timeout=WAIT_MS)
    w.stop_measurement()
    qtbot.waitUntil(lambda: not w.is_running and w._thread is None, timeout=WAIT_MS)
    assert EISDatabase().count_measurements() == 0
    assert not w.pdf_button.isEnabled() and "Stopped" in w.soh_card.note_label.text()


def test_pdf_report_from_the_dashboard(make_window, qtbot, monkeypatch, tmp_path):
    w = make_window()
    measure(qtbot, w, "coin_35C02_cycle26_soh91", battery="Coin 1")
    asked = []

    def fake_dialog(parent, default):
        asked.append(default)
        return str(tmp_path / "my report")                    # typed without ".pdf"
    monkeypatch.setattr(mw, "ask_save_path", fake_dialog)
    path = w.export_report()
    assert path == str(tmp_path / "my report.pdf")
    data = (tmp_path / "my report.pdf").read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 20_000
    assert "Coin 1" in asked[0] and asked[0].endswith(".pdf")
    assert w.opened_files == [path]                            # opened after saving


def test_pdf_dialog_cancelled(make_window, qtbot, monkeypatch):
    w = make_window()
    measure(qtbot, w)
    monkeypatch.setattr(mw, "ask_save_path", lambda parent, default: "")
    assert w.export_report() is None and w.opened_files == []


def test_history_lists_opens_reports_and_deletes(make_window, qtbot, monkeypatch, tmp_path):
    w = make_window()
    measure(qtbot, w, "coin_35C02_cycle26_soh91", battery="Coin 1")
    measure(qtbot, w, "coin_35C02_cycle126_soh82", battery="Coin 1")
    measure(qtbot, w, "dib_C02_soh95_soc70", battery="Pack A")
    w.show_page(1)
    h = w.history
    assert w.pages.currentIndex() == 1 and h.table.rowCount() == 3
    h.battery_filter.setCurrentIndex(h.battery_filter.findText("Coin 1"))
    assert h.table.rowCount() == 2
    assert len(h.trend.getPlotItem().listDataItems()) >= 1     # SOH trend drawn
    h.select_id(1)
    h.open_button.click()                                     # open #1 in the dashboard
    assert w.pages.currentIndex() == 0 and w.current_measurement_id == 1
    assert "Measurement #1" in w.dash_subtitle.text() and w.table.rowCount() == 5
    assert w.rul_card.value_label.text().endswith("cycles")
    monkeypatch.setattr(mw, "ask_save_path", lambda parent, default: str(tmp_path / "h.pdf"))
    w.show_page(1)
    h.select_id(2)
    h.report_button.click()
    assert (tmp_path / "h.pdf").exists()
    monkeypatch.setattr(history_page, "confirm", lambda *a: True)
    h.select_id(1)
    h.delete_button.click()
    assert EISDatabase().get_measurement(1) is None and h.table.rowCount() == 1
    assert w.current_measurement_id is None and not w.pdf_button.isEnabled()


def test_delete_can_be_cancelled(make_window, qtbot, monkeypatch):
    w = make_window()
    measure(qtbot, w)
    w.show_page(1)
    w.history.select_id(1)
    monkeypatch.setattr(history_page, "confirm", lambda *a: False)
    w.history.delete_button.click()
    assert EISDatabase().get_measurement(1) is not None


def test_theme_switch_is_remembered(make_window):
    w = make_window()
    start = theme.current_name()
    w.toggle_theme()
    assert theme.current_name() != start
    assert w.settings.value("theme") == theme.current_name()
    make_window(settings=w.settings)                           # a new window uses it again
    assert theme.current_name() == w.settings.value("theme")
    w.set_theme("dark")


def test_missing_models_show_a_warning_but_measuring_works(make_window, qtbot, tmp_path):
    w = make_window(predictor=PredictionService(tmp_path / "no_models"))
    assert w.warning_label.isVisible() and "No ML models" in w.warning_label.text()
    measure(qtbot, w)
    assert w.last_status == "complete" and w.current_measurement_id == 1
    assert w.soh_card.value_label.text() == "—"
