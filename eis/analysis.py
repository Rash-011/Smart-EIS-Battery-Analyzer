"""Step 2: EIS analysis.

    points (from acquisition)
        -> EISSpectrum          cleaned, sorted high -> low frequency
        -> Nyquist / Bode data  ready for plotting (Step 5 UI)
        -> features             model-free estimates (Rs, Rct, peak frequency, tau ...)
        -> circuit fit          least-squares fit of an equivalent circuit
        -> AnalysisResult       everything above + ml_features() for Step 4 + to_dict() for Step 3

Sign convention: batteries are capacitive, so Z_imag < 0. Nyquist plots use
y = -Z_imag so the semicircle is drawn above the x-axis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .circuits import MODELS, CircuitModel
from .impedance import ImpedancePoint

POOR_FIT_PCT = 5.0  # relative fit error above this -> warning


class AnalysisError(ValueError):
    """Not enough (valid) data to analyse."""


# ---------------------------------------------------------------- spectrum

@dataclass(frozen=True)
class EISSpectrum:
    frequency_hz: np.ndarray  # strictly decreasing
    z: np.ndarray             # complex impedance, same order

    @classmethod
    def from_points(cls, points: Sequence[ImpedancePoint]) -> Tuple["EISSpectrum", List[str]]:
        """Build a clean spectrum. Returns (spectrum, warnings).

        - drops points with non-finite or zero impedance / non-positive frequency
        - averages points measured twice at the same frequency
        - sorts from high to low frequency
        """
        warnings: List[str] = []
        f_list, z_list = [], []
        for p in points:
            z = complex(p.z_real, p.z_imag)
            if not (math.isfinite(p.frequency_hz) and p.frequency_hz > 0
                    and math.isfinite(z.real) and math.isfinite(z.imag) and abs(z) > 0):
                warnings.append(f"Dropped invalid point at {p.frequency_hz} Hz")
                continue
            f_list.append(float(p.frequency_hz))
            z_list.append(z)

        if not f_list:
            raise AnalysisError("No valid impedance points to analyse")

        f = np.asarray(f_list)
        z = np.asarray(z_list, dtype=complex)
        uniq, inverse, counts = np.unique(f, return_inverse=True, return_counts=True)
        if np.any(counts > 1):
            dup = ", ".join(f"{v:g}" for v in uniq[counts > 1])
            warnings.append(f"Averaged repeated measurements at {dup} Hz")
        z_avg = np.zeros(len(uniq), dtype=complex)
        np.add.at(z_avg, inverse, z)
        z_avg /= counts

        order = np.argsort(uniq)[::-1]  # high -> low frequency
        return cls(uniq[order], z_avg[order]), warnings

    def __len__(self) -> int:
        return len(self.frequency_hz)

    @property
    def z_real(self) -> np.ndarray:
        return self.z.real

    @property
    def z_imag(self) -> np.ndarray:
        return self.z.imag

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.z)

    @property
    def phase_deg(self) -> np.ndarray:
        return np.degrees(np.angle(self.z))

    @property
    def omega(self) -> np.ndarray:
        return 2 * np.pi * self.frequency_hz

    def nyquist(self) -> Dict[str, List[float]]:
        """x = Z_real, y = -Z_imag (ohm)."""
        return {"x": self.z_real.tolist(), "y": (-self.z_imag).tolist()}

    def bode(self) -> Dict[str, List[float]]:
        return {
            "frequency_hz": self.frequency_hz.tolist(),
            "magnitude_ohm": self.magnitude.tolist(),
            "phase_deg": self.phase_deg.tolist(),
        }


# ---------------------------------------------------------------- features

def extract_features(spec: EISSpectrum) -> Tuple[Dict[str, float], List[str]]:
    """Model-free features straight from the data. Returns (features, notes).

    rs_estimate_ohm   where the curve crosses the real axis at high frequency
                      (or Z_real at the highest frequency if it never crosses)
    peak_*            top of the semicircle (max -Z_imag)
    rct_estimate_ohm  width of the semicircle: Z_real at its low-frequency end - Rs
    tau_estimate_s    1 / (2 pi f_peak)
    """
    if len(spec) < 3:
        raise AnalysisError(f"Need at least 3 frequency points for features, got {len(spec)}")

    notes: List[str] = []
    f, zr, nz = spec.frequency_hz, spec.z_real, -spec.z_imag  # nz > 0 = capacitive
    n = len(spec)

    # --- peak of the semicircle (only capacitive points count)
    cap = nz > 0
    if not np.any(cap):
        raise AnalysisError("No capacitive points (-Z_imag > 0): cannot find a semicircle")
    i_peak = int(np.argmax(np.where(cap, nz, -np.inf)))
    peak_f = float(f[i_peak])
    peak_nz = float(nz[i_peak])
    if 0 < i_peak < n - 1 and np.all(nz[i_peak - 1:i_peak + 2] > 0):
        # Parabola through log(-Z_imag) vs log(f): close to the true semicircle shape,
        # so it finds the peak between measured frequencies quite well.
        peak_f, log_peak = _parabolic_peak(np.log10(f[i_peak - 1:i_peak + 2]),
                                           np.log(nz[i_peak - 1:i_peak + 2]))
        peak_nz = float(np.exp(log_peak))
    else:
        notes.append("Semicircle peak is at the edge of the frequency range; "
                     "peak frequency is approximate")

    # --- Rs: high-frequency crossing of the real axis (inductive -> capacitive)
    rs = None
    for i in range(i_peak):
        if nz[i] <= 0 < nz[i + 1]:
            t = (0 - nz[i]) / (nz[i + 1] - nz[i])
            rs = float(zr[i] + t * (zr[i + 1] - zr[i]))
            notes.append("Rs from the high-frequency real-axis crossing")
            break
    if rs is None:
        rs = float(zr[0])
        notes.append("No real-axis crossing at high frequency: Rs estimate is Z_real at "
                     f"{f[0]:g} Hz (may be slightly high)")

    # --- Rct: end of the semicircle = first local minimum of -Z_imag after the peak
    i_end = n - 1
    for j in range(i_peak + 1, n - 1):
        if nz[j] < nz[j + 1]:
            i_end = j
            break
    if i_end > i_peak:
        rct = float(zr[i_end] - rs)
    else:  # peak is the lowest frequency: only half a semicircle measured
        rct = float(2 * (zr[i_peak] - rs))
        notes.append("Semicircle not complete (needs lower frequencies): Rct estimate is rough")

    features = {
        "n_points": float(n),
        "f_max_hz": float(f[0]),
        "f_min_hz": float(f[-1]),
        "rs_estimate_ohm": rs,
        "rct_estimate_ohm": rct,
        "peak_frequency_hz": float(peak_f),
        "peak_neg_zimag_ohm": float(peak_nz),
        "tau_estimate_s": float(1 / (2 * np.pi * peak_f)),
        "z_real_low_freq_ohm": float(zr[-1]),
        "mean_impedance_ohm": float(np.mean(spec.magnitude)),
        "max_impedance_ohm": float(np.max(spec.magnitude)),
        "min_impedance_ohm": float(np.min(spec.magnitude)),
        "min_phase_deg": float(np.min(spec.phase_deg)),
    }
    return features, notes


def _parabolic_peak(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Vertex of the parabola through 3 points (x = log10 f). Returns (f_peak, y_peak).
    The peak is kept inside the 3 points and never below the middle (measured) value."""
    x0, x1, x2 = x
    y0, y1, y2 = y
    denom = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    if denom == 0:
        return float(10 ** x1), float(y1)
    xv = x1 - 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / denom
    xv = float(np.clip(xv, min(x0, x2), max(x0, x2)))
    a = np.polyfit(x, y, 2)
    yv = float(np.polyval(a, xv))
    return float(10 ** xv), max(yv, float(y1))


# ---------------------------------------------------------------- fitting

@dataclass
class FitResult:
    model: str
    description: str
    params: Dict[str, float]
    std_errors: Dict[str, float]
    units: Dict[str, str]
    rel_error_pct: float     # RMS of |Z_fit - Z| / |Z|, in %
    aicc: float              # for comparing models (lower is better)
    tau_s: float
    success: bool
    message: str
    warnings: List[str] = field(default_factory=list)

    def evaluate(self, frequency_hz) -> np.ndarray:
        return MODELS[self.model].impedance(list(self.params.values()), frequency_hz)

    def to_dict(self) -> dict:
        return _clean({
            "model": self.model, "description": self.description,
            "params": self.params, "std_errors": self.std_errors, "units": self.units,
            "rel_error_pct": self.rel_error_pct, "aicc": self.aicc, "tau_s": self.tau_s,
            "success": self.success, "message": self.message, "warnings": self.warnings,
        })


def fit_circuit(spec: EISSpectrum, model: str = "randles",
                features: Optional[Dict[str, float]] = None) -> FitResult:
    """Fit one equivalent circuit to the spectrum (modulus-weighted least squares)."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from: {', '.join(MODELS)}")
    m = MODELS[model]
    n_data = 2 * len(spec)  # real + imaginary part of every point
    if len(spec) < 3 or n_data <= m.n_params:
        raise AnalysisError(f"Model {model} has {m.n_params} parameters; "
                            f"{len(spec)} points are not enough to fit it")
    if features is None:
        features, _ = extract_features(spec)

    log_mask = np.array(m.log_scaled)
    lo = np.array([b[0] for b in m.bounds], dtype=float)
    hi = np.array([b[1] for b in m.bounds], dtype=float)
    lo_t = np.where(log_mask, np.log10(lo), lo)
    hi_t = np.where(log_mask, np.log10(hi), hi)

    def to_raw(x: np.ndarray) -> np.ndarray:
        return np.where(log_mask, 10.0 ** x, x)

    def to_t(p: np.ndarray) -> np.ndarray:
        return np.clip(np.where(log_mask, np.log10(p), p), lo_t, hi_t)

    z, w = spec.z, spec.omega
    weight = np.maximum(np.abs(z), 1e-15)

    def residuals(x: np.ndarray) -> np.ndarray:
        r = (m.func(to_raw(x), w) - z) / weight
        return np.concatenate([r.real, r.imag])

    # Several starting points: the capacitance is the hardest parameter to guess.
    p0 = _initial_guess(m, spec, features)
    best = None
    for c_scale in (1.0, 10.0, 0.1):
        start = p0.copy()
        start[2] *= c_scale
        try:
            res = least_squares(residuals, to_t(start), bounds=(lo_t, hi_t),
                                x_scale="jac", max_nfev=2000)
        except (ValueError, FloatingPointError):
            continue
        if np.all(np.isfinite(res.fun)) and (best is None or res.cost < best.cost):
            best = res
    if best is None:
        raise AnalysisError(f"Fit of {model} failed (numerical problem)")

    p = to_raw(best.x)
    ssr = 2 * best.cost
    dof = n_data - m.n_params

    # Standard errors from the Jacobian (in fitted coordinates), converted to raw units.
    std = np.full(m.n_params, np.nan)
    if dof > 0:
        cov = np.linalg.pinv(best.jac.T @ best.jac) * (ssr / dof)
        sd_t = np.sqrt(np.clip(np.diag(cov), 0, None))
        std = np.where(log_mask, p * np.log(10) * sd_t, sd_t)

    k, nd = m.n_params, n_data
    aicc = nd * math.log(max(ssr, 1e-30) / nd) + 2 * k
    aicc = aicc + 2 * k * (k + 1) / (nd - k - 1) if nd - k - 1 > 0 else math.inf

    rel_err = float(100 * math.sqrt(ssr / len(spec)))
    warnings: List[str] = []
    if rel_err > POOR_FIT_PCT:
        warnings.append(f"Poor fit for {model}: {rel_err:.1f} % error")
    for name, val, sd, is_log, (b_lo, b_hi) in zip(m.param_names, p, std, log_mask, m.bounds):
        if is_log and (val <= b_lo * 1.01 or val >= b_hi / 1.01):
            warnings.append(f"{name} hit its limit ({val:.3g}); model may not suit the data")
        elif np.isfinite(sd) and val > 0 and sd / val > 0.5:
            warnings.append(f"{name} is poorly determined (+/- {100 * sd / val:.0f} %)")

    return FitResult(
        model=model,
        description=m.description,
        params={n: float(v) for n, v in zip(m.param_names, p)},
        std_errors={n: float(s) for n, s in zip(m.param_names, std)},
        units=dict(zip(m.param_names, m.units)),
        rel_error_pct=rel_err,
        aicc=float(aicc),
        tau_s=float(m.tau(p)),
        success=bool(best.success),
        message=str(best.message),
        warnings=warnings,
    )


def _initial_guess(m: CircuitModel, spec: EISSpectrum, feat: Dict[str, float]) -> np.ndarray:
    """Starting values from the model-free features."""
    scale = float(np.max(spec.magnitude))
    rs = max(feat["rs_estimate_ohm"], 1e-3 * scale)
    rct = max(feat["rct_estimate_ohm"], 1e-2 * scale)
    c = 1 / (2 * np.pi * feat["peak_frequency_hz"] * rct)
    guess = {"Rs": rs, "Rct": rct, "Cdl": c, "Q": c, "n": 0.9}
    if "sigma" in m.param_names:
        w_low = 2 * np.pi * spec.frequency_hz[-1]
        guess["sigma"] = max(-spec.z_imag[-1], 1e-3 * scale) * math.sqrt(w_low) / 2
    if "L" in m.param_names:
        w_high = 2 * np.pi * spec.frequency_hz[0]
        guess["L"] = max(spec.z_imag[0], 1e-3 * scale) / w_high
    return np.array([guess[n] for n in m.param_names], dtype=float)


def fit_best(spec: EISSpectrum, features: Optional[Dict[str, float]] = None,
             models: Sequence[str] = tuple(MODELS)) -> Tuple[FitResult, Dict[str, FitResult]]:
    """Fit every model the data can support and keep the one with the lowest AICc
    (AICc rewards a small error but penalises extra parameters)."""
    fits: Dict[str, FitResult] = {}
    for name in models:
        k = MODELS[name].n_params
        if 2 * len(spec) - k - 1 <= 0:
            continue  # not enough points for this many parameters
        try:
            fits[name] = fit_circuit(spec, name, features)
        except AnalysisError:
            continue
    if not fits:
        raise AnalysisError("No circuit model could be fitted to this data")
    best = min(fits.values(), key=lambda r: r.aicc)
    return best, fits


# ---------------------------------------------------------------- full analysis

@dataclass
class AnalysisResult:
    measurement_id: Optional[str]
    spectrum: EISSpectrum
    features: Dict[str, float]
    fit: Optional[FitResult]
    candidate_fits: Dict[str, FitResult]
    notes: List[str]
    warnings: List[str]
    battery_voltage_v: Optional[float] = None
    temperature_c: Optional[float] = None

    def nyquist(self) -> Dict[str, List[float]]:
        return self.spectrum.nyquist()

    def bode(self) -> Dict[str, List[float]]:
        return self.spectrum.bode()

    def fit_curve(self, n: int = 200) -> Optional[Dict[str, List[float]]]:
        """Smooth fitted curve over the measured range (for plotting)."""
        if self.fit is None:
            return None
        f = np.logspace(np.log10(self.spectrum.frequency_hz[0]),
                        np.log10(self.spectrum.frequency_hz[-1]), n)
        z = self.fit.evaluate(f)
        return {"frequency_hz": f.tolist(), "z_real": z.real.tolist(), "z_imag": z.imag.tolist(),
                "magnitude_ohm": np.abs(z).tolist(),
                "phase_deg": np.degrees(np.angle(z)).tolist()}

    def ml_features(self) -> Dict[str, float]:
        """Flat, fixed set of numbers for the ML model (Step 4).
        The keys are the same whichever circuit model was chosen; missing values are NaN."""
        nan = float("nan")
        out = dict(self.features)
        fit = self.fit
        out["fit_rs_ohm"] = fit.params["Rs"] if fit else nan
        out["fit_rct_ohm"] = fit.params["Rct"] if fit else nan
        out["fit_tau_s"] = fit.tau_s if fit else nan
        out["fit_rel_error_pct"] = fit.rel_error_pct if fit else nan
        out["battery_voltage_v"] = nan if self.battery_voltage_v is None else float(self.battery_voltage_v)
        out["temperature_c"] = nan if self.temperature_c is None else float(self.temperature_c)
        return out

    def to_dict(self) -> dict:
        """JSON-ready dictionary (NaN -> None). Used for saving (Step 3)."""
        s = self.spectrum
        return _clean({
            "measurement_id": self.measurement_id,
            "battery_voltage_v": self.battery_voltage_v,
            "temperature_c": self.temperature_c,
            "points": [
                {"frequency_hz": f, "z_real": zr, "z_imag": zi, "magnitude_ohm": mg, "phase_deg": ph}
                for f, zr, zi, mg, ph in zip(s.frequency_hz.tolist(), s.z_real.tolist(),
                                             s.z_imag.tolist(), s.magnitude.tolist(),
                                             s.phase_deg.tolist())
            ],
            "features": self.features,
            "fit": self.fit.to_dict() if self.fit else None,
            "candidate_fits": {k: v.to_dict() for k, v in self.candidate_fits.items()},
            "notes": self.notes,
            "warnings": self.warnings,
        })


def analyze_measurement(measurement, model: str = "auto") -> AnalysisResult:
    """Analyse a MeasurementResult (Step 1) or a plain list of ImpedancePoint.

    model = "auto" (pick the best by AICc), or one of the names in eis.circuits.MODELS:
            randles, randles_cpe, randles_cpe_w, randles_l, randles_cpe_l, randles_cpe_w_l
    """
    if isinstance(measurement, (list, tuple)):
        points, mid, batt, temp = measurement, None, None, None
    else:
        points = measurement.points
        mid = measurement.measurement_id
        batt = measurement.battery_voltage_v
        temp = measurement.temperature_c

    spec, warnings = EISSpectrum.from_points(points)
    features, notes = extract_features(spec)

    fit: Optional[FitResult] = None
    candidates: Dict[str, FitResult] = {}
    try:
        if model == "auto":
            fit, candidates = fit_best(spec, features)
            if len(candidates) > 1:
                notes.append(f"Model {fit.model} chosen by AICc from: {', '.join(candidates)}")
        else:
            fit = fit_circuit(spec, model, features)
            candidates = {model: fit}
    except AnalysisError as exc:
        warnings.append(f"Circuit fit skipped: {exc}")
    if fit is not None:
        warnings.extend(fit.warnings)

    return AnalysisResult(mid, spec, features, fit, candidates, notes, warnings, batt, temp)


def _clean(obj):
    """Make an object JSON-safe: NaN/inf -> None, numpy numbers -> float."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


json_safe = _clean  # public name, used by the database (Step 3)


def fit_curve_from_dict(fit: Optional[dict], frequency_hz) -> Optional[np.ndarray]:
    """Impedance of a SAVED fit (FitResult.to_dict(), e.g. from the database) at the given
    frequencies - used to redraw the fitted curve of an old measurement. None if unusable."""
    if not fit or fit.get("model") not in MODELS or not fit.get("params"):
        return None
    try:
        z = MODELS[fit["model"]].impedance(list(fit["params"].values()),
                                           np.asarray(frequency_hz, dtype=float))
    except (TypeError, ValueError):
        return None
    return z if np.all(np.isfinite(z)) else None
