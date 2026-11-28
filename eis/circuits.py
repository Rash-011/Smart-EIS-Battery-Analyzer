"""Equivalent circuit models used to fit battery EIS spectra.

Every model is a function  Z(params, omega) -> complex impedance.

    randles        Rs + (Rct || Cdl)                 ideal semicircle
    randles_cpe    Rs + (Rct || Q)                   depressed semicircle (real cells)
    randles_cpe_w  Rs + (Q || (Rct + W))             semicircle + 45 deg diffusion tail
    *_l            the same + series inductance L    cables / cell winding: -Z_imag < 0
                                                    at high frequency

Rs   ohmic / electrolyte resistance (ohm)
Rct  charge-transfer resistance (ohm)
Cdl  double-layer capacitance (F)
Q, n constant-phase element: Z_Q = 1 / (Q (j w)^n), 0 < n <= 1 (n = 1 is a capacitor)
W    Warburg diffusion: Z_W = sigma (1 - j) / sqrt(w)
L    series inductance (H): Z_L = j w L

Parameter order is fixed: Rs, Rct, Cdl/Q, [n], [sigma], [L]  (L is always last).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np

# Allowed parameter ranges (raw units). Wide on purpose: they only stop the
# optimiser from wandering into nonsense such as negative resistances.
_R = (1e-9, 1e6)      # ohm
_C = (1e-12, 1e4)     # F  (or F*s^(n-1) for Q)
_N = (0.3, 1.0)       # CPE exponent
_SIGMA = (1e-9, 1e6)  # ohm*s^-0.5
_L = (1e-12, 1e-2)    # H


@dataclass(frozen=True)
class CircuitModel:
    name: str
    description: str
    param_names: Tuple[str, ...]
    units: Tuple[str, ...]
    log_scaled: Tuple[bool, ...]          # True -> fitted as log10(value), must be > 0
    bounds: Tuple[Tuple[float, float], ...]
    func: Callable[[np.ndarray, np.ndarray], np.ndarray]
    tau: Callable[[Sequence[float]], float]  # characteristic time constant (s)

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    def impedance(self, params: Sequence[float], frequency_hz) -> np.ndarray:
        omega = 2 * np.pi * np.asarray(frequency_hz, dtype=float)
        return self.func(np.asarray(params, dtype=float), omega)


def _randles(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    rs, rct, cdl = p
    return rs + rct / (1 + 1j * w * rct * cdl)


def _randles_cpe(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    rs, rct, q, n = p
    return rs + rct / (1 + rct * q * (1j * w) ** n)


def _randles_cpe_w(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    rs, rct, q, n, sigma = p
    zw = sigma * (1 - 1j) / np.sqrt(w)
    return rs + 1 / (q * (1j * w) ** n + 1 / (rct + zw))


_BASE_MODELS: Dict[str, CircuitModel] = {
    "randles": CircuitModel(
        name="randles",
        description="Rs + (Rct || Cdl)",
        param_names=("Rs", "Rct", "Cdl"),
        units=("ohm", "ohm", "F"),
        log_scaled=(True, True, True),
        bounds=(_R, _R, _C),
        func=_randles,
        tau=lambda p: p[1] * p[2],
    ),
    "randles_cpe": CircuitModel(
        name="randles_cpe",
        description="Rs + (Rct || CPE)",
        param_names=("Rs", "Rct", "Q", "n"),
        units=("ohm", "ohm", "F*s^(n-1)", ""),
        log_scaled=(True, True, True, False),
        bounds=(_R, _R, _C, _N),
        func=_randles_cpe,
        tau=lambda p: (p[1] * p[2]) ** (1 / p[3]),
    ),
    "randles_cpe_w": CircuitModel(
        name="randles_cpe_w",
        description="Rs + (CPE || (Rct + Warburg))",
        param_names=("Rs", "Rct", "Q", "n", "sigma"),
        units=("ohm", "ohm", "F*s^(n-1)", "", "ohm*s^-0.5"),
        log_scaled=(True, True, True, False, True),
        bounds=(_R, _R, _C, _N, _SIGMA),
        func=_randles_cpe_w,
        tau=lambda p: (p[1] * p[2]) ** (1 / p[3]),
    ),
}


def _with_inductance(m: CircuitModel) -> CircuitModel:
    """Same circuit plus a series inductance L (added as the last parameter)."""
    base = m.func

    def func(p: np.ndarray, w: np.ndarray) -> np.ndarray:
        return base(p[:-1], w) + 1j * w * p[-1]

    return CircuitModel(
        name=m.name + "_l",
        description=m.description + " + L",
        param_names=m.param_names + ("L",),
        units=m.units + ("H",),
        log_scaled=m.log_scaled + (True,),
        bounds=m.bounds + (_L,),
        func=func,
        tau=m.tau,  # tau only uses Rct, C/Q and n, which keep their positions
    )


MODELS: Dict[str, CircuitModel] = dict(_BASE_MODELS)
MODELS.update({m.name + "_l": _with_inductance(m) for m in _BASE_MODELS.values()})
