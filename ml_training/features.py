"""Training helpers on top of the shared feature code in eis/features.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "eis" importable
from eis.features import (ESP32_FREQUENCIES, FEATURE_SETS, WIDE_FREQUENCIES,  # noqa: E402
                          analysis_features, interpolate, make_features, spectrum_features)

__all__ = ["ESP32_FREQUENCIES", "FEATURE_SETS", "WIDE_FREQUENCIES", "analysis_features",
           "interpolate", "make_features", "spectrum_features", "build_matrix"]


def build_matrix(records, feature_set: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Features for many spectra -> (X, feature_names, ok_mask).
    Rows whose features could not be computed are marked False in ok_mask."""
    rows = []
    for r in records:
        try:
            rows.append(make_features(r.frequency_hz, r.z, feature_set, r.temperature_c))
        except ValueError:
            rows.append({})
    names: List[str] = []
    for row in rows:                       # union of keys, in first-seen order
        for k in row:
            if k not in names:
                names.append(k)
    X = np.array([[row.get(k, np.nan) for k in names] for row in rows], dtype=float)
    ok = np.all(np.isfinite(X), axis=1) & np.array([bool(r) for r in rows])
    return X, names, ok
