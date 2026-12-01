"""Step 4 tests: model bundles, battery profile selection, predictions, CLI + database."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eis.acquisition import run_measurement
from eis.circuits import MODELS
from eis.prediction import ModelBundle, ModelError, PredictionService, default_models_dir
from eis.samples import load_spectrum_csv, save_spectrum_csv
from eis.sources import SimulatedESP32
from eis.storage import EISDatabase

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SAMPLES = sorted((ROOT / "samples").glob("*.csv"))

pytestmark = pytest.mark.skipif(not MODELS_DIR.is_dir(), reason="models/ not present")


@pytest.fixture(scope="module")
def service():
    return PredictionService(MODELS_DIR)


def test_default_models_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("EIS_MODELS_DIR", raising=False)
    assert default_models_dir() == MODELS_DIR
    monkeypatch.setenv("EIS_MODELS_DIR", str(tmp_path))
    assert default_models_dir() == tmp_path


def test_all_models_load_with_complete_cards(service):
    assert service.load_errors == []
    assert len(service.bundles) == 6
    for b in service.bundles:
        card = b.card
        assert card["battery_profile"]["id"] and card["battery_profile"]["name"]
        assert card["validation"]["method"] == "leave-one-cell-out"
        assert not card["needs_temperature"]          # works without a temperature sensor
        assert set(card["feature_names"]) == set(card["training_data"]["feature_ranges"])
        assert set(card["feature_names"]) == set(card["training_data"]["feature_median"])
        assert hasattr(b.model, "predict")


def test_profiles(service):
    p = service.profiles()
    assert set(p) == {"lgm50_21700_nmc811", "coin_lco_45mah", "liion_16mohm"}
    assert sorted(p["lgm50_21700_nmc811"]["targets"]) == ["soc_percent", "soh_percent"]
    assert sorted(p["coin_lco_45mah"]["targets"]) == ["rul_cycles", "soh_percent"]


@pytest.mark.parametrize("path", SAMPLES, ids=[p.name for p in SAMPLES])
def test_real_samples_pick_their_battery_type_and_predict_close(service, path):
    s = load_spectrum_csv(path)
    report = service.predict(s.frequency_hz, s.z)
    assert report.profile_id == s.info["profile"]
    assert report.auto_selected and report.reliable, report.warnings
    # these spectra were part of the training data -> predictions must be close
    assert abs(report.soh.value - s.number("soh_percent")) < 3
    if s.number("soc_percent") is not None:
        assert abs(report.soc.value - s.number("soc_percent")) < 12
    if s.number("rul_cycles") is not None:
        assert abs(report.rul.value - s.number("rul_cycles")) < 40
    for p in report.predictions.values():
        assert p.expected_error is not None and p.expected_error > 0


def test_esp32_five_points_are_enough(service):
    """The app only gets the 5 ESP32 frequencies - predictions must work from those."""
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    sim = SimulatedESP32(spectrum=(s.frequency_hz, s.z), noise=0.0, delay_s=0, seed=1)
    with sim:
        result = run_measurement(sim, timeout_s=10)
    assert len(result.points) == 5
    report = service.predict_measurement(result)
    full = service.predict(s.frequency_hz, s.z)
    assert report.profile_id == "lgm50_21700_nmc811"
    assert report.soh.value == pytest.approx(full.soh.value, abs=0.5)


def test_hardware_noise_requirement(service):
    """Hardware requirement: |Z| noise <= 0.2 % (0.05 mOhm on a 25 mOhm cell) keeps the SOH
    scatter below 1 %. With 1 % noise the scatter is 2-3 % SOH (measured: README)."""
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    values = []
    for seed in range(20):
        sim = SimulatedESP32(spectrum=(s.frequency_hz, s.z), noise=0.002, delay_s=0, seed=seed)
        with sim:
            values.append(service.predict_measurement(run_measurement(sim, timeout_s=10)).soh.value)
    assert np.std(values) < 1.0
    assert abs(np.mean(values) - s.number("soh_percent")) < 3


def test_unknown_battery_is_flagged_approximate(service):
    f = np.array([1000, 500, 100, 10, 1.0])
    z = MODELS["randles"].impedance([0.0008, 0.0005, 2.0], f)     # 0.8 mOhm: huge LFP cell
    report = service.predict(f, z)
    assert report.profile_id is not None
    assert not report.reliable
    assert any("approximate" in w for w in report.warnings)


def test_explicit_profile_is_used_and_checked(service):
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    report = service.predict(s.frequency_hz, s.z, profile="coin_lco_45mah")
    assert report.profile_id == "coin_lco_45mah" and not report.auto_selected
    assert not report.reliable                 # a 21700 cell is not a coin cell
    assert "rul_cycles" in report.predictions and "soc_percent" not in report.predictions
    with pytest.raises(ValueError, match="unknown battery profile"):
        service.predict(s.frequency_hz, s.z, profile="nope")


def test_spectrum_that_does_not_cover_esp32_range(service):
    f = np.array([1000, 500, 200, 100.0])          # stops at 100 Hz: no 10 Hz / 1 Hz
    z = MODELS["randles"].impedance([0.025, 0.08, 0.02], f)
    report = service.predict(f, z)
    assert report.predictions == {}
    assert report.warnings and "could not compute" in report.warnings[-1]
    assert "must cover 1 - 1000 Hz, it has 100 - 1000 Hz" in report.warnings[-1]


@pytest.mark.parametrize("f, z, why", [
    ([], [], "0 point(s)"),
    ([100.0], [0.03 - 0.01j], "1 point(s)"),
    ([1000, 100, 1], [0.03, float("nan"), 0.04], "finite numbers"),
    ([1000, 100, 0], [0.03, 0.035, 0.04], "> 0 Hz"),
    ([1000, 100, 1], [0.03, 0.04], "3 frequencies but 2"),
])
def test_bad_spectrum_gives_warning_not_crash(service, f, z, why):
    report = service.predict(f, z)
    assert report.predictions == {} and report.profile_id is None
    assert any(why in w for w in report.warnings)


def test_report_is_json_safe(service):
    s = load_spectrum_csv(SAMPLES[0])
    d = service.predict(s.frequency_hz, s.z).to_dict()
    back = json.loads(json.dumps(d, allow_nan=False))
    assert back["predictions"]["soh_percent"]["unit"] == "%"


def test_missing_or_broken_models_do_not_crash(tmp_path):
    empty = PredictionService(tmp_path / "nothing")
    assert not empty.available and empty.load_errors
    report = empty.predict([1000, 1], [0.03 - 0.01j, 0.05 - 0.02j])
    assert report.predictions == {} and any("no ML models" in w for w in report.warnings)

    shutil.copytree(MODELS_DIR / "soh_dib", tmp_path / "good")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "model_card.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "nomodel").mkdir()
    shutil.copy(MODELS_DIR / "soh_dib" / "model_card.json", tmp_path / "nomodel")
    svc = PredictionService(tmp_path)
    assert [b.name for b in svc.bundles] == ["soh_dib"]
    assert len(svc.load_errors) == 2
    with pytest.raises(ModelError):
        ModelBundle.load(tmp_path / "bad")


def test_version_mismatch_is_reported(tmp_path):
    shutil.copytree(MODELS_DIR / "soh_dib", tmp_path / "soh_dib")
    card_path = tmp_path / "soh_dib" / "model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["libraries"]["scikit-learn"] = "0.0.1"
    card_path.write_text(json.dumps(card), encoding="utf-8")
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    report = PredictionService(tmp_path).predict(s.frequency_hz, s.z)
    assert report.soh is not None
    assert any("scikit-learn 0.0.1" in w for w in report.warnings)


def test_spectrum_csv_roundtrip_and_errors(tmp_path):
    f, z = np.array([1000.0, 1.0]), np.array([0.03 - 0.001j, 0.05 - 0.02j])
    save_spectrum_csv(tmp_path / "a.csv", f, z, {"soh_percent": 90})
    s = load_spectrum_csv(tmp_path / "a.csv")
    assert np.allclose(s.z, z) and s.number("soh_percent") == 90 and s.number("x") is None
    (tmp_path / "b.csv").write_text("f,re\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_spectrum_csv(tmp_path / "b.csv")


def test_simulator_replays_spectrum_exactly():
    s = load_spectrum_csv(SAMPLES[0])
    sim = SimulatedESP32(frequencies=[s.frequency_hz[10]], spectrum=(s.frequency_hz, s.z))
    assert sim.impedance(s.frequency_hz[10]) == pytest.approx(s.z[10])
    with pytest.raises(ValueError):
        SimulatedESP32(frequencies=[1e6], spectrum=(s.frequency_hz, s.z))


# ------------------------------------------------------------ command line

def run(*args, db_path):
    env = dict(os.environ, EIS_DB_PATH=str(db_path), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=180)


def test_cli_predicts_saves_and_history_shows(tmp_path):
    dbp = tmp_path / "p.db"
    # --sim-noise 0: the default 1 % noise moves SOH by +/- 2 % (see test_noise_...)
    out = run("main.py", "--simulate", "--sim-spectrum", "samples/dib_C02_soh95_soc70.csv",
              "--sim-noise", "0", "--json", str(tmp_path / "r.json"), db_path=dbp)
    assert out.returncode == 0, out.stderr
    assert "=== ML predictions ===" in out.stdout and "LG M50" in out.stdout
    assert "[known: 95.0 %]" in out.stdout or "[known: 95.1 %]" in out.stdout
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["predictions"]["profile_id"] == "lgm50_21700_nmc811"

    m = EISDatabase(dbp).get_measurement(1)
    pred = m.predictions[0]
    assert pred["model_name"] == "lgm50_21700_nmc811"
    assert abs(pred["soh_percent"] - 95.05) < 3 and pred["rul_cycles"] is None
    assert pred["details"]["predictions"]["soh_percent"]["reliable"] is True

    show = run("history.py", "show", "1", db_path=dbp)
    assert show.returncode == 0 and "battery type: 21700" in show.stdout

    # the history list shows the predictions; '~' marks approximate ones
    assert run("main.py", "--simulate", db_path=dbp).returncode == 0    # circuit: not a real battery
    lst = run("history.py", db_path=dbp)
    assert lst.returncode == 0 and "SOH %" in lst.stdout and "RUL" in lst.stdout
    rows = {line.split()[0]: line for line in lst.stdout.splitlines() if line[:4].strip().isdigit()}
    assert f"{pred['soh_percent']:.1f}" in rows["1"] and "~" not in rows["1"]
    assert "~" in rows["2"] and "~ = approximate" in lst.stdout


def test_cli_profile_options(tmp_path):
    dbp = tmp_path / "p.db"
    lst = run("main.py", "--list-profiles", db_path=dbp)
    assert lst.returncode == 0 and "coin_lco_45mah" in lst.stdout
    bad = run("main.py", "--simulate", "--profile", "nope", db_path=dbp)
    assert bad.returncode == 2 and "unknown --profile" in bad.stderr
    nop = run("main.py", "--simulate", "--no-predict", "--no-save", db_path=dbp)
    assert nop.returncode == 0 and "ML predictions" not in nop.stdout
    forced = run("main.py", "--simulate", "--no-save", "--profile", "coin_lco_45mah", db_path=dbp)
    assert forced.returncode == 0 and "APPROXIMATE" in forced.stdout


def test_model_that_cannot_load_is_reported_not_hidden(tmp_path):
    """E.g. scikit-learn not installed yet, or a corrupt model file: no crash, clear reason."""
    shutil.copytree(MODELS_DIR / "soh_dib", tmp_path / "soh_dib")
    (tmp_path / "soh_dib" / "model.joblib").write_bytes(b"not a model")
    s = load_spectrum_csv(ROOT / "samples" / "dib_C02_soh95_soc70.csv")
    report = PredictionService(tmp_path).predict(s.frequency_hz, s.z)
    assert report.predictions == {}
    assert report.unavailable["soh_percent"].startswith("model could not be used")
    assert sum("cannot load" in w for w in report.warnings) == 1
