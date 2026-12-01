"""Read / write one impedance spectrum as a small CSV file.

Used for the real-battery examples in samples/ - the simulator can "replay" them
(python main.py --simulate --sim-spectrum samples/<file>.csv), so the whole
pipeline including the ML predictions can be tested without hardware.

File format (lines starting with # are information about the spectrum):
    # soh_percent: 95.05
    # soc_percent: 50
    frequency_hz,z_real_ohm,z_imag_ohm
    10000,0.0251,0.0032
    ...
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

COLUMNS = ["frequency_hz", "z_real_ohm", "z_imag_ohm"]


@dataclass
class SampleSpectrum:
    frequency_hz: np.ndarray
    z: np.ndarray                       # complex, Z_imag negative when capacitive
    info: Dict[str, str] = field(default_factory=dict)

    def number(self, key: str) -> Optional[float]:
        """A numeric info value (e.g. 'soh_percent'), or None."""
        try:
            return float(self.info[key])
        except (KeyError, ValueError):
            return None


def load_spectrum_csv(path) -> SampleSpectrum:
    path = Path(path)
    info: Dict[str, str] = {}
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        data_lines = []
        for line in fh:
            if line.startswith("#"):
                key, sep, value = line[1:].partition(":")
                if sep:
                    info[key.strip()] = value.strip()
            elif line.strip():
                data_lines.append(line)
    reader = csv.DictReader(data_lines)
    if reader.fieldnames is None or any(c not in reader.fieldnames for c in COLUMNS):
        raise ValueError(f"{path}: needs the columns {', '.join(COLUMNS)}")
    for r in reader:
        rows.append([float(r[c]) for c in COLUMNS])
    if len(rows) < 2:
        raise ValueError(f"{path}: needs at least 2 frequencies")
    a = np.array(rows)
    if not np.all(np.isfinite(a)) or np.any(a[:, 0] <= 0):
        raise ValueError(f"{path}: frequencies must be > 0 and all values finite")
    return SampleSpectrum(a[:, 0], a[:, 1] + 1j * a[:, 2], info)


def save_spectrum_csv(path, frequency_hz: Sequence[float], z: Sequence[complex],
                      info: Optional[Dict[str, object]] = None) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        for key, value in (info or {}).items():
            fh.write(f"# {key}: {value}\n")
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for f, zz in zip(frequency_hz, z):
            w.writerow([f"{f:.6g}", f"{complex(zz).real:.8g}", f"{complex(zz).imag:.8g}"])
