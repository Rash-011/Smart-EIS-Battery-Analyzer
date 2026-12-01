"""Turn an impedance spectrum into the numbers (features) the ML models use.

ONE copy of this code is used by the training scripts, the Colab notebooks and the app,
so a model always gets exactly the same kind of numbers it was trained on.

Feature sets
    esp32_5            Z_real and -Z_imag at the 5 ESP32 frequencies (1000/500/100/10/1 Hz)
    esp32_5_analysis   the Step 2 analysis (Rs, Rct, tau, fit ...) of those 5 points
    wide_20            Z at 20 frequencies 5 kHz -> 0.1 Hz ("what if the hardware measured more")
    full               every measured frequency (comparison only - not usable on the ESP32)
Temperature is added as a feature when it is known.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

from .analysis import AnalysisError, analyze_measurement
from .impedance import ImpedancePoint

ESP32_FREQUENCIES = (1000.0, 500.0, 100.0, 10.0, 1.0)
WIDE_FREQUENCIES = tuple(float(f) for f in np.round(np.logspace(np.log10(5000), -1, 20), 4))

# Analysis features that are constant for a fixed frequency list (useless for ML) or
# that come from other sensors (added separately).
_SKIP_ANALYSIS_KEYS = {"n_points", "f_max_hz", "f_min_hz", "battery_voltage_v", "temperature_c"}


def interpolate(frequency_hz: np.ndarray, z: np.ndarray, targets: Sequence[float]) -> np.ndarray:
    """Impedance at `targets`, by linear interpolation of Z_real and Z_imag versus
    log10(f). Raises ValueError if a target is outside the measured range."""
    lf = np.log10(np.asarray(frequency_hz, float))
    order = np.argsort(lf)
    lf, zz = lf[order], np.asarray(z)[order]
    lt = np.log10(np.asarray(targets, float))
    tol = 0.01  # decades: 0.1 Hz still counts as covered by a sweep ending at 0.10007 Hz
    if lt.min() < lf[0] - tol or lt.max() > lf[-1] + tol:
        raise ValueError(f"the spectrum must cover {10 ** lt.min():g} - {10 ** lt.max():g} Hz, "
                         f"it has {10 ** lf[0]:g} - {10 ** lf[-1]:g} Hz")
    lt = np.clip(lt, lf[0], lf[-1])
    return np.interp(lt, lf, zz.real) + 1j * np.interp(lt, lf, zz.imag)


def spectrum_features(z: np.ndarray, freqs: Sequence[float]) -> Dict[str, float]:
    out = {}
    for f, v in zip(freqs, z):
        out[f"re_{f:g}Hz"] = float(v.real)
        out[f"negim_{f:g}Hz"] = float(-v.imag)
    return out


def analysis_features(frequency_hz: Sequence[float], z: np.ndarray) -> Dict[str, float]:
    """Exactly what the app computes in Step 2 (`AnalysisResult.ml_features()`)."""
    pts = [ImpedancePoint(float(f), float(v.real), float(v.imag), float(abs(v)),
                          math.degrees(math.atan2(v.imag, v.real)))
           for f, v in zip(frequency_hz, z)]
    try:
        feats = analyze_measurement(pts).ml_features()
    except AnalysisError:
        return {}
    return {k: v for k, v in feats.items() if k not in _SKIP_ANALYSIS_KEYS}


def make_features(frequency_hz: np.ndarray, z: np.ndarray, feature_set: str,
                  temperature_c: Optional[float] = None) -> Dict[str, float]:
    if feature_set == "esp32_5":
        feats = spectrum_features(interpolate(frequency_hz, z, ESP32_FREQUENCIES), ESP32_FREQUENCIES)
    elif feature_set == "esp32_5_analysis":
        zz = interpolate(frequency_hz, z, ESP32_FREQUENCIES)
        feats = analysis_features(ESP32_FREQUENCIES, zz)
    elif feature_set == "wide_20":
        feats = spectrum_features(interpolate(frequency_hz, z, WIDE_FREQUENCIES), WIDE_FREQUENCIES)
    elif feature_set == "full":
        order = np.argsort(frequency_hz)[::-1]
        feats = spectrum_features(np.asarray(z)[order], np.asarray(frequency_hz)[order])
    else:
        raise ValueError(f"unknown feature set {feature_set!r}")
    if temperature_c is not None:
        feats["temperature_c"] = float(temperature_c)
    return feats


FEATURE_SETS = ("esp32_5", "esp32_5_analysis", "wide_20", "full")
