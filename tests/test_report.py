"""Step 6 tests: health interpretation (eis/health.py), saved fit curves and the PDF report."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eis.acquisition import MeasurementResult, run_measurement
from eis.analysis import analyze_measurement, fit_curve_from_dict
from eis.health import soh_status, summary_sentences
from eis.prediction import PredictionService, save_report
from eis.report import ReportError, build_report, create_report
from eis.samples import load_spectrum_csv
from eis.sources import SimulatedESP32
from eis.storage import EISDatabase

ROOT = Path(__file__).resolve().parents[1]


def measure_sample(name, noise=0.0):
    s = load_spectrum_csv(ROOT / "samples" / f"{name}.csv")
    with SimulatedESP32(spectrum=(s.frequency_hz, s.z), noise=noise, delay_s=0,
                        temperature_c=s.number("temperature_c")) as sim:
        return run_measurement(sim, timeout_s=10)


def save(db, result, battery=None, predict=True):
    analysis = analyze_measurement(result)
    bid = db.get_or_create_battery(battery) if battery else None
    mid = db.save_measurement(result, analysis, battery_id=bid)
    if predict:
        save_report(db, mid, PredictionService(ROOT / "models").predict_measurement(result))
    return mid


def pdf_pages(path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", Path(path).read_bytes()))


# ------------------------------------------------------------------ health

@pytest.mark.parametrize("soh, level", [(99, "good"), (90, "good"), (89.9, "ageing"),
                                        (80, "ageing"), (79.9, "replace"), (None, "unknown")])
def test_soh_levels(soh, level):
    assert soh_status(soh).level == level


def test_summary_sentences():
    report = {"reliable": False,
              "predictions": {"soh_percent": {"value": 84.2, "unit": "%", "expected_error": 1.2},
                              "rul_cycles": {"value": 37, "unit": "cycles", "expected_error": 21}},
              "unavailable": {"soc_percent": "no model for this battery type"}}
    text = " ".join(summary_sentences(report))
    assert "84.2 %" in text and "ageing" in text and "±1.2 %" in text
    assert "37 charge/discharge cycles" in text and "±21 cycles" in text
    assert "State of charge cannot be predicted" in text
    assert "approximate" in text
    assert summary_sentences(None) == ["No prediction is available for this measurement."]


# ------------------------------------------------------------------ saved fit curve

def test_fit_curve_from_a_saved_fit_matches_the_analysis():
    result = measure_sample("dib_C02_soh95_soc70")
    analysis = analyze_measurement(result)
    f = np.logspace(3, 0, 20)
    saved = analysis.to_dict()["fit"]                          # what the database keeps
    assert np.allclose(fit_curve_from_dict(saved, f), analysis.fit.evaluate(f))
    assert fit_curve_from_dict(None, f) is None
    assert fit_curve_from_dict({"model": "no_such_model", "params": {"Rs": 1}}, f) is None
    assert fit_curve_from_dict({"model": "randles", "params": {"Rs": 1}}, f) is None   # too few


# ------------------------------------------------------------------ PDF

def test_report_with_prediction_and_history(tmp_path):
    db = EISDatabase(tmp_path / "r.db")
    save(db, measure_sample("coin_35C02_cycle26_soh91"), battery="Coin 1")
    mid = save(db, measure_sample("coin_35C02_cycle126_soh82"), battery="Coin 1")
    out = create_report(db, mid, tmp_path / "sub" / "report.pdf")   # folder is created
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert pdf_pages(out) == 2
    assert len(data) > 50_000                                  # contains the chart images
    assert b"DejaVu" in data                                   # Unicode font embedded


def test_report_without_prediction_or_analysis(tmp_path):
    db = EISDatabase(tmp_path / "r.db")
    result = measure_sample("dib_C02_soh95_soc70")
    mid = db.save_measurement(result)                           # no analysis, no prediction
    out = create_report(db, mid, tmp_path / "plain.pdf")
    assert out.read_bytes().startswith(b"%PDF") and pdf_pages(out) >= 1


def test_report_errors(tmp_path):
    db = EISDatabase(tmp_path / "r.db")
    with pytest.raises(ReportError, match="not found"):
        create_report(db, 42, tmp_path / "x.pdf")
    mid = db.save_measurement(MeasurementResult("M1", []))
    with pytest.raises(ReportError, match="no data points"):
        build_report(db.get_measurement(mid), tmp_path / "x.pdf")


def test_history_cli_report(tmp_path):
    db_path = tmp_path / "cli.db"
    db = EISDatabase(db_path)
    mid = save(db, measure_sample("dib_C02_soh95_soc70"), battery="Pack A")
    env = dict(os.environ, EIS_DB_PATH=str(db_path), PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "history.py", "report", str(mid),
                          str(tmp_path / "cli.pdf")], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "cli.pdf").read_bytes().startswith(b"%PDF")
    missing = subprocess.run([sys.executable, "history.py", "report", "999"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", env=env,
                             timeout=120)
    assert missing.returncode == 1 and "not found" in missing.stdout
