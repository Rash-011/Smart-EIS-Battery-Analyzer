"""Z = V / I using complex numbers."""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from .models import EISPoint

_MIN_CURRENT = 1e-12


@dataclass(frozen=True)
class ImpedancePoint:
    frequency_hz: float
    z_real: float
    z_imag: float
    magnitude: float
    phase_deg: float


def calculate_impedance(point: EISPoint) -> ImpedancePoint:
    voltage = complex(point.v_real, point.v_imag)
    current = complex(point.i_real, point.i_imag)

    if abs(current) < _MIN_CURRENT:
        raise ValueError(f"current is ~0 at {point.frequency_hz} Hz, cannot divide")

    z = voltage / current
    return ImpedancePoint(
        frequency_hz=point.frequency_hz,
        z_real=z.real,
        z_imag=z.imag,
        magnitude=abs(z),
        phase_deg=math.degrees(cmath.phase(z)),
    )
