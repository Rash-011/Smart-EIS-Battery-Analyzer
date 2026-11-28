"""Step 2 tests: build spectra from circuits with KNOWN values and check that the
analysis gets those values back."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eis.acquisition import run_measurement
from eis.analysis import (AnalysisError, EISSpectrum, analyze_measurement,
                          extract_features, fit_circuit)
from eis.circuits import MODELS
from eis.impedance import ImpedancePoint
from eis.models import parse_message
from eis.sources import SimulatedESP32

RS, RCT, CDL = 0.025, 0.080, 0.0199          # simulator defaults
TRUE_PEAK_HZ = 1 / (2 * math.pi * RCT * CDL)  # ~100 Hz
ROOT = Path(__file__).resolve().parents[1]


def make_points(model, params, freqs, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    z = MODELS[model].impedance(params, freqs)
    z = z * (1 + noise * rng.standard_normal(len(z)))
    return [ImpedancePoint(float(f), float(v.real), float(v.imag), float(abs(v)),
                           math.degrees(np.angle(v))) for f, v in zip(freqs, z)]


def simulated(**kw):
    kw.setdefault("delay_s", 0)
    with SimulatedESP32(**kw) as esp:
        return run_measurement(esp, timeout_s=5)


# ------------------------------------------------------------ spectrum

def test_spectrum_sorted_high_to_low_and_nyquist_sign():
    pts = make_points("randles", [RS, RCT, CDL], [1, 1000, 10, 100])
    spec, warn = EISSpectrum.from_points(pts)
    assert spec.frequency_hz.tolist() == [1000, 100, 10, 1]
    assert warn == []
    ny = spec.nyquist()
    assert all(y > 0 for y in ny["y"])            # -Z_imag > 0 for a battery
    bode = spec.bode()
    assert bode["magnitude_ohm"][0] < bode["magnitude_ohm"][-1]


def test_invalid_points_dropped_and_duplicates_averaged():
    pts = make_points("randles", [RS, RCT, CDL], [1000, 100, 10, 1])
    pts.append(ImpedancePoint(100, pts[1].z_real + 0.002, pts[1].z_imag, 0, 0))
    pts.append(ImpedancePoint(5, float("nan"), 0.0, 0, 0))
    pts.append(ImpedancePoint(50, 0.0, 0.0, 0, 0))
    spec, warn = EISSpectrum.from_points(pts)
    assert len(spec) == 4
    i100 = spec.frequency_hz.tolist().index(100)
    assert spec.z_real[i100] == pytest.approx(pts[1].z_real + 0.001)
    assert sum("Dropped" in w for w in warn) == 2
    assert any("Averaged" in w for w in warn)


def test_no_valid_points_raises():
    with pytest.raises(AnalysisError):
        EISSpectrum.from_points([ImpedancePoint(10, float("nan"), 0, 0, 0)])


def test_nan_from_esp32_is_rejected_by_validation():
    line = ('{"type":"eis_point","measurement_id":"M1","frequency_hz":10,'
            '"v_real":NaN,"v_imag":0,"i_real":0.1,"i_imag":0}')
    with pytest.raises(ValueError):
        parse_message(line)


# ------------------------------------------------------------ features

def test_features_on_5_point_sweep():
    spec, _ = EISSpectrum.from_points(simulated(noise=0).points)
    f, notes = extract_features(spec)
    assert f["rs_estimate_ohm"] == pytest.approx(RS, rel=0.05)
    assert f["rct_estimate_ohm"] == pytest.approx(RCT, rel=0.05)
    assert f["peak_frequency_hz"] == pytest.approx(TRUE_PEAK_HZ, rel=0.15)
    assert f["tau_estimate_s"] == pytest.approx(1 / (2 * math.pi * f["peak_frequency_hz"]))
    assert all(isinstance(v, float) for v in f.values())


def test_features_on_dense_sweep_are_accurate():
    pts = make_points("randles", [RS, RCT, CDL], np.logspace(4, -1, 41))
    f, _ = extract_features(EISSpectrum.from_points(pts)[0])
    assert f["rs_estimate_ohm"] == pytest.approx(RS, rel=0.02)
    assert f["rct_estimate_ohm"] == pytest.approx(RCT, rel=0.02)
    assert f["peak_frequency_hz"] == pytest.approx(TRUE_PEAK_HZ, rel=0.02)


def test_rs_from_inductive_crossing():
    pts = make_points("randles_l", [RS, RCT, CDL, 2e-7], np.logspace(4, 0, 21))
    spec, _ = EISSpectrum.from_points(pts)
    assert spec.z_imag[0] > 0                     # inductive at 10 kHz
    f, notes = extract_features(spec)
    assert f["rs_estimate_ohm"] == pytest.approx(RS, rel=0.03)
    assert any("crossing" in n for n in notes)


def test_half_semicircle_gives_note():
    pts = make_points("randles", [RS, RCT, CDL], np.logspace(4, 2.5, 8))
    _, notes = extract_features(EISSpectrum.from_points(pts)[0])
    assert any("not complete" in n for n in notes)


def test_too_few_points_for_features():
    pts = make_points("randles", [RS, RCT, CDL], [1000, 100])
    with pytest.raises(AnalysisError):
        extract_features(EISSpectrum.from_points(pts)[0])


def test_purely_inductive_data_raises():
    pts = [ImpedancePoint(f, 0.03, 0.01, 0, 0) for f in (1000, 100, 10)]
    with pytest.raises(AnalysisError):
        analyze_measurement(pts)


# ------------------------------------------------------------ fitting: known values back

@pytest.mark.parametrize("model,params", [
    ("randles", [RS, RCT, CDL]),
    ("randles_cpe", [RS, RCT, CDL, 0.85]),
    ("randles_cpe_w", [RS, RCT, CDL, 0.85, 0.01]),
    ("randles_l", [RS, RCT, CDL, 2e-7]),
    ("randles_cpe_l", [RS, RCT, CDL, 0.9, 3e-7]),
    ("randles_cpe_w_l", [RS, RCT, CDL, 0.85, 0.01, 2e-7]),
])
def test_fit_recovers_exact_parameters(model, params):
    pts = make_points(model, params, np.logspace(4, -2, 37))
    res = fit_circuit(EISSpectrum.from_points(pts)[0], model)
    assert res.success
    assert list(res.params.values()) == pytest.approx(params, rel=1e-4)
    assert res.rel_error_pct < 1e-3
    assert res.warnings == []


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_fit_with_noise_on_5_point_esp32_sweep(seed):
    a = analyze_measurement(simulated(noise=0.01, seed=seed), model="randles")
    p = a.fit.params
    assert p["Rs"] == pytest.approx(RS, rel=0.05)
    assert p["Rct"] == pytest.approx(RCT, rel=0.05)
    assert p["Cdl"] == pytest.approx(CDL, rel=0.05)
    assert a.fit.rel_error_pct < 2.0
    for name, value in p.items():                  # error bars are sensible
        assert 0 < a.fit.std_errors[name] < 0.2 * value


def test_fit_with_noise_cpe_and_warburg():
    a = analyze_measurement(simulated(noise=0.01, seed=7, cpe_n=0.85, sigma=0.01,
                                      frequencies=np.logspace(3, -2, 30)))
    assert a.fit.model == "randles_cpe_w"
    p = a.fit.params
    assert p["Rs"] == pytest.approx(RS, rel=0.08)
    assert p["Rct"] == pytest.approx(RCT, rel=0.05)
    assert p["n"] == pytest.approx(0.85, abs=0.03)
    assert p["sigma"] == pytest.approx(0.01, rel=0.05)


def test_fit_tau_matches_circuit():
    a = analyze_measurement(simulated(noise=0), model="randles")
    assert a.fit.tau_s == pytest.approx(RCT * CDL, rel=1e-4)


def test_model_needs_enough_points():
    pts = make_points("randles_cpe_w", [RS, RCT, CDL, 0.85, 0.01], [1000, 100, 1])
    spec, _ = EISSpectrum.from_points(pts)
    with pytest.raises(AnalysisError):
        fit_circuit(spec, "randles_cpe_w_l")      # 6 parameters, only 6 numbers


def test_unknown_model_name():
    spec, _ = EISSpectrum.from_points(simulated(noise=0).points)
    with pytest.raises(ValueError):
        fit_circuit(spec, "banana")


def test_poor_fit_is_flagged():
    # Warburg data fitted with the plain semicircle model
    pts = make_points("randles_cpe_w", [RS, RCT, CDL, 0.7, 0.05], np.logspace(3, -2, 30))
    res = fit_circuit(EISSpectrum.from_points(pts)[0], "randles")
    assert res.rel_error_pct > 5
    assert any("Poor fit" in w for w in res.warnings)


# ------------------------------------------------------------ automatic model choice

@pytest.mark.parametrize("model,params,expected", [
    ("randles", [RS, RCT, CDL], {"randles", "randles_cpe"}),
    ("randles_cpe", [RS, RCT, CDL, 0.8], {"randles_cpe"}),
    ("randles_cpe_w", [RS, RCT, CDL, 0.85, 0.01], {"randles_cpe_w"}),
    ("randles_cpe_l", [RS, RCT, CDL, 0.85, 3e-7], {"randles_cpe_l"}),
])
def test_auto_picks_the_right_model(model, params, expected):
    pts = make_points(model, params, np.logspace(4, -2, 31), noise=0.005, seed=3)
    a = analyze_measurement(pts, model="auto")
    assert a.fit.model in expected
    assert len(a.candidate_fits) == len(MODELS)


def test_auto_on_simple_data_does_not_pick_overcomplex_model():
    for seed in range(1, 11):
        a = analyze_measurement(simulated(noise=0.01, seed=seed))
        assert a.fit.model in ("randles", "randles_cpe", "randles_l")


# ------------------------------------------------------------ result object

def test_result_outputs_for_ui_db_and_ml():
    r = simulated(noise=0.01, seed=1)
    a = analyze_measurement(r)
    assert a.measurement_id == "M001"
    assert a.battery_voltage_v == 3.7 and a.temperature_c == 28.5
    assert len(a.nyquist()["x"]) == len(a.bode()["frequency_hz"]) == 5
    curve = a.fit_curve(50)
    assert len(curve["z_real"]) == 50

    d = a.to_dict()
    json.dumps(d, allow_nan=False)                 # valid JSON for the database step
    assert d["fit"]["model"] == a.fit.model
    assert len(d["points"]) == 5

    ml = a.ml_features()
    assert {"rs_estimate_ohm", "rct_estimate_ohm", "fit_rs_ohm", "fit_rct_ohm",
            "fit_tau_s", "temperature_c"} <= set(ml)
    assert all(isinstance(v, float) and math.isfinite(v) for v in ml.values())


def test_ml_feature_keys_do_not_depend_on_model():
    keys = {frozenset(analyze_measurement(simulated(seed=1), model=m).ml_features())
            for m in MODELS}
    assert len(keys) == 1


def test_analysis_of_plain_point_list_without_fit():
    pts = make_points("randles", [RS, RCT, CDL], [1000, 100, 10])
    a = analyze_measurement(pts, model="randles_cpe_w_l")   # too many params -> skipped
    assert a.fit is None
    assert any("fit skipped" in w for w in a.warnings)
    ml = a.ml_features()
    assert math.isnan(ml["fit_rs_ohm"]) and math.isnan(ml["temperature_c"])
    json.dumps(a.to_dict(), allow_nan=False)


# ------------------------------------------------------------ command line

def test_cli_runs_analysis_and_saves_files(tmp_path):
    png, js = tmp_path / "eis.png", tmp_path / "r.json"
    out = subprocess.run(
        [sys.executable, "main.py", "--simulate", "--sim-points", "12",
         "--plot", str(png), "--json", str(js)],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "Equivalent circuit fit" in out.stdout
    assert json.loads(js.read_text())["fit"]["params"]["Rct"] == pytest.approx(RCT, rel=0.1)
    if png.exists() or "matplotlib" not in out.stderr:
        assert png.stat().st_size > 10_000
