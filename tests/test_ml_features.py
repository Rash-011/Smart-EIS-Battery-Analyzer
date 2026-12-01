"""Tests for the ML feature code (ml_training/features.py). No datasets needed."""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_training"))

import features as F  # noqa: E402
from eis.acquisition import run_measurement  # noqa: E402
from eis.analysis import analyze_measurement  # noqa: E402
from eis.circuits import MODELS  # noqa: E402
from eis.sources import SimulatedESP32  # noqa: E402


def spectrum(freqs):
    f = np.asarray(freqs, float)
    return f, MODELS["randles_cpe_w"].impedance([0.025, 0.08, 0.02, 0.85, 0.01], f)


def test_models_use_the_frequencies_the_esp32_sends():
    # simulator default sweep
    assert tuple(SimulatedESP32().frequencies) == F.ESP32_FREQUENCIES
    # firmware sweep: const float FREQS[] = {1000, 500, 100, 10, 1};
    ino = (ROOT / "esp32_firmware" / "eis_sim_sender" / "eis_sim_sender.ino").read_text()
    firmware = tuple(float(x) for x in re.search(r"FREQS\[\]\s*=\s*\{([^}]*)\}", ino).group(1).split(","))
    assert firmware == F.ESP32_FREQUENCIES


def test_interpolation_is_exact_at_measured_points():
    f, z = spectrum(np.logspace(4, -2, 61))
    zi = F.interpolate(f, z, f[::7])
    assert np.allclose(zi, z[::7])


def test_interpolation_between_points_is_close():
    f, z = spectrum(np.logspace(4, -2, 61))
    target = [700.0, 33.0, 2.2]
    _, exact = spectrum(target)
    assert np.allclose(F.interpolate(f, z, target), exact, rtol=0.02)


def test_interpolation_outside_range_is_refused():
    f, z = spectrum(np.logspace(3, 0, 20))           # 1 kHz -> 1 Hz
    with pytest.raises(ValueError):
        F.interpolate(f, z, [0.1])
    F.interpolate(f, z, [0.999])                     # tiny tolerance is fine


def test_feature_names_are_stable_and_ordered():
    f, z = spectrum(np.logspace(4, -2, 61))
    a = F.make_features(f, z, "esp32_5", temperature_c=25)
    assert list(a) == ["re_1000Hz", "negim_1000Hz", "re_500Hz", "negim_500Hz", "re_100Hz",
                       "negim_100Hz", "re_10Hz", "negim_10Hz", "re_1Hz", "negim_1Hz", "temperature_c"]
    assert a["negim_100Hz"] > 0                      # capacitive -> positive -Z_imag
    assert len(F.make_features(f, z, "wide_20")) == 40


def test_analysis_features_match_the_app():
    """Training features must be exactly what the app computes for a real sweep."""
    with SimulatedESP32(delay_s=0, noise=0.01, seed=4) as esp:
        result = run_measurement(esp, timeout_s=5)
    app = analyze_measurement(result).ml_features()
    f = np.array([p.frequency_hz for p in result.points])
    z = np.array([complex(p.z_real, p.z_imag) for p in result.points])
    train = F.make_features(f, z, "esp32_5_analysis")
    assert set(train) <= set(app)
    for k, v in train.items():
        assert v == pytest.approx(app[k], rel=1e-9, abs=1e-15), k


def test_build_matrix_marks_bad_rows():
    class R:  # minimal stand-in for a dataset record
        def __init__(self, f, z):
            self.frequency_hz, self.z, self.temperature_c = f, z, None

    good = R(*spectrum(np.logspace(4, -2, 61)))
    short = R(*spectrum(np.logspace(4, 2, 10)))      # does not reach 1 Hz
    X, names, ok = F.build_matrix([good, short], "esp32_5")
    assert ok.tolist() == [True, False]
    assert X.shape == (2, 10) and all(math.isfinite(v) for v in X[0])
