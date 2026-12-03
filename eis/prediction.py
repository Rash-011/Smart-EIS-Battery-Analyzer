"""Step 4: predict SOH / SOC / RUL from a measured spectrum with the trained ML models.

The models live in   models/<name>/model.joblib       (trained scikit-learn model)
                     models/<name>/model_card.json    (how to use it safely)
and are made by ml_training/export_model.py or the Colab notebooks in colab/.

How a prediction is made
    1. The spectrum is turned into features with eis/features.py - the SAME code the
       models were trained with.
    2. Battery profile: every model was trained on ONE kind of battery (coin cell,
       21700 ...). The profile whose training data looks most like this measurement is
       chosen (or the one the user asked for).
    3. Each model of that profile predicts its target (SOH, SOC or RUL).
    4. Reliability: if a feature is far outside what the model saw in training, the
       value is marked "approximate" - the battery is probably a different type.

    service = PredictionService()                    # loads ./models (or EIS_MODELS_DIR)
    report = service.predict_measurement(result)     # result = MeasurementResult (Step 1)
    report.soh.value, report.soh.expected_error, report.soh.reliable
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .features import make_features

MODELS_ENV = "EIS_MODELS_DIR"
TARGETS = ("soh_percent", "soc_percent", "rul_cycles")
RANGE_MARGIN = 0.10            # 10 % beyond the training range still counts as "inside"
VALUE_LIMITS = {"soh_percent": (0.0, 150.0), "soc_percent": (0.0, 100.0),
                "rul_cycles": (0.0, math.inf)}
_REQUIRED_CARD_KEYS = ("name", "version", "target", "feature_set", "feature_names",
                       "training_data")


class ModelError(Exception):
    """A model bundle is missing, broken or cannot be used."""


def default_models_dir() -> Path:
    """EIS_MODELS_DIR if set; inside the installed app (Step 7) the bundled models;
    otherwise the models/ folder of the project."""
    if os.environ.get(MODELS_ENV):
        return Path(os.environ[MODELS_ENV])
    if getattr(sys, "frozen", False):                 # PyInstaller build
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "models"
    return Path(__file__).resolve().parents[1] / "models"


def _check_spectrum(frequency_hz, z):
    """At least 2 points, frequencies > 0, every value finite."""
    f = np.asarray(frequency_hz, dtype=float).ravel()
    zz = np.asarray(z, dtype=complex).ravel()
    if f.size != zz.size:
        raise ValueError(f"{f.size} frequencies but {zz.size} impedance values")
    if f.size < 2:
        raise ValueError(f"the spectrum has {f.size} point(s), at least 2 are needed")
    if not (np.all(np.isfinite(f)) and np.all(f > 0)):
        raise ValueError("frequencies must be finite and > 0 Hz")
    if not np.all(np.isfinite(zz)):
        raise ValueError("impedance values must be finite numbers")
    return f, zz


# ------------------------------------------------------------------ one model

class ModelBundle:
    """One trained model + its model card. The model file is loaded on first use."""

    def __init__(self, path: Path, card: Dict[str, Any]):
        self.path = Path(path)
        self.card = card
        self._model = None
        self._lock = threading.Lock()
        self.load_warnings: List[str] = []

    @classmethod
    def load(cls, path) -> "ModelBundle":
        path = Path(path)
        card_file = path / "model_card.json"
        try:
            with open(card_file, encoding="utf-8") as fh:
                card = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ModelError(f"{card_file}: cannot read model card ({exc})") from exc
        missing = [k for k in _REQUIRED_CARD_KEYS if k not in card]
        if missing:
            raise ModelError(f"{card_file}: missing {', '.join(missing)}")
        if "feature_ranges" not in card["training_data"]:
            raise ModelError(f"{card_file}: training_data has no feature_ranges")
        if not (path / "model.joblib").is_file():
            raise ModelError(f"{path / 'model.joblib'} not found")
        return cls(path, card)

    # -- card information
    @property
    def name(self) -> str:
        return self.card["name"]

    @property
    def target(self) -> str:
        return self.card["target"]

    @property
    def profile(self) -> Dict[str, Any]:
        """Which battery type the model was trained on."""
        p = dict(self.card.get("battery_profile") or {})
        dataset = self.card["training_data"].get("dataset", self.name)
        p.setdefault("id", dataset)
        p.setdefault("name", self.card["training_data"].get("description", dataset))
        return p

    @property
    def profile_id(self) -> str:
        return self.profile["id"]

    @property
    def expected_error(self) -> Optional[float]:
        """Typical error (MAE) on batteries the model never saw (leave-one-cell-out)."""
        mae = (self.card.get("validation") or {}).get("mae")
        return float(mae) if mae is not None else None

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = self._load_model()
            return self._model

    def _load_model(self):
        try:
            import joblib
            import sklearn
        except ImportError as exc:
            raise ModelError("scikit-learn and joblib are needed for predictions "
                             "(pip install -r requirements.txt)") from exc
        trained_with = (self.card.get("libraries") or {}).get("scikit-learn")
        if trained_with and trained_with != sklearn.__version__:
            self.load_warnings.append(
                f"model '{self.name}' was trained with scikit-learn {trained_with}, "
                f"this computer has {sklearn.__version__} - install the same version")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # version mismatch is reported above
                return joblib.load(self.path / "model.joblib")
        except Exception as exc:                      # corrupt file, incompatible version
            raise ModelError(f"cannot load {self.path / 'model.joblib'}: {exc}") from exc

    # -- using it
    def features(self, frequency_hz: Sequence[float], z: Sequence[complex],
                 temperature_c: Optional[float] = None) -> np.ndarray:
        """Feature vector in the order the model expects. ValueError if not possible."""
        feats = make_features(np.asarray(frequency_hz, float), np.asarray(z, complex),
                              self.card["feature_set"], temperature_c)
        return self.vector(feats)

    def vector(self, feats: Dict[str, float]) -> np.ndarray:
        """Pick this model's features (in its order) from a make_features() dictionary."""
        names = self.card["feature_names"]
        missing = [n for n in names if n not in feats]
        if missing:
            why = ("temperature not measured" if missing == ["temperature_c"]
                   else "the circuit analysis failed")
            raise ValueError(f"cannot compute {', '.join(missing)} ({why})")
        x = np.array([feats[n] for n in names], dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("features are not finite numbers")
        return x

    def out_of_range(self, x: np.ndarray) -> List[str]:
        """Features outside the training range (+ margin): a sign of another battery type."""
        ranges = self.card["training_data"]["feature_ranges"]
        outside = []
        for name, v in zip(self.card["feature_names"], x):
            lo, hi = ranges[name]
            margin = RANGE_MARGIN * (hi - lo)
            if not lo - margin <= v <= hi + margin:
                outside.append(name)
        return outside

    def distance(self, x: np.ndarray) -> float:
        """How different this measurement is from the training data (0 = typical).
        Median over the features of |x - median| / spread. Used to pick a profile."""
        td = self.card["training_data"]
        med, iqr, ranges = td.get("feature_median"), td.get("feature_iqr"), td["feature_ranges"]
        d = []
        for name, v in zip(self.card["feature_names"], x):
            lo, hi = ranges[name]
            centre = med[name] if med else (lo + hi) / 2
            spread = (iqr[name] if iqr else 0.0) or (hi - lo) or abs(centre) or 1.0
            d.append(abs(v - centre) / spread)
        return float(np.median(d))

    def predict_value(self, x: np.ndarray) -> float:
        model = self.model
        try:
            value = float(model.predict(x.reshape(1, -1))[0])
        except Exception as exc:              # e.g. model and card disagree on the features
            raise ModelError(f"model '{self.name}' could not predict: {exc}") from exc
        if not math.isfinite(value):
            raise ModelError(f"model '{self.name}' returned {value}")
        lo, hi = VALUE_LIMITS.get(self.target, (-math.inf, math.inf))
        return min(max(value, lo), hi)


# ------------------------------------------------------------------ results

TARGET_LABELS = {"soh_percent": "State of health", "soc_percent": "State of charge",
                 "rul_cycles": "Remaining useful life"}


@dataclass
class Prediction:
    target: str                  # soh_percent / soc_percent / rul_cycles
    label: str                   # "State of health"
    value: float
    unit: str                    # "%" or "cycles"
    model: str                   # model bundle name
    model_version: str
    expected_error: Optional[float]   # typical error on unseen batteries (same unit)
    out_of_range: List[str] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        return not self.out_of_range

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "label": self.label, "value": self.value,
                "unit": self.unit, "model": self.model, "model_version": self.model_version,
                "expected_error": self.expected_error, "reliable": self.reliable,
                "out_of_range": list(self.out_of_range)}


@dataclass
class PredictionReport:
    profile_id: Optional[str] = None       # battery profile used
    profile_name: Optional[str] = None
    auto_selected: bool = True
    profile_distances: Dict[str, float] = field(default_factory=dict)  # lower = more similar
    predictions: Dict[str, Prediction] = field(default_factory=dict)   # by target
    unavailable: Dict[str, str] = field(default_factory=dict)   # target -> why there is no value
    warnings: List[str] = field(default_factory=list)

    @property
    def soh(self) -> Optional[Prediction]:
        return self.predictions.get("soh_percent")

    @property
    def soc(self) -> Optional[Prediction]:
        return self.predictions.get("soc_percent")

    @property
    def rul(self) -> Optional[Prediction]:
        return self.predictions.get("rul_cycles")

    @property
    def reliable(self) -> bool:
        return bool(self.predictions) and all(p.reliable for p in self.predictions.values())

    @property
    def model_version(self) -> str:
        return ",".join(sorted({p.model_version for p in self.predictions.values()})) or "-"

    def to_dict(self) -> Dict[str, Any]:
        return {"profile_id": self.profile_id, "profile_name": self.profile_name,
                "auto_selected": self.auto_selected, "reliable": self.reliable,
                "profile_distances": dict(self.profile_distances),
                "predictions": {k: p.to_dict() for k, p in self.predictions.items()},
                "unavailable": dict(self.unavailable), "warnings": list(self.warnings)}


# ------------------------------------------------------------------ service

class PredictionService:
    """Loads every model in a folder and predicts with the best-matching battery profile."""

    def __init__(self, models_dir=None):
        self.models_dir = Path(models_dir) if models_dir else default_models_dir()
        self.bundles: List[ModelBundle] = []
        self.load_errors: List[str] = []
        if self.models_dir.is_dir():
            for card in sorted(self.models_dir.glob("*/model_card.json")):
                try:
                    self.bundles.append(ModelBundle.load(card.parent))
                except ModelError as exc:
                    self.load_errors.append(str(exc))
        else:
            self.load_errors.append(f"model folder not found: {self.models_dir}")

    @property
    def available(self) -> bool:
        return bool(self.bundles)

    def profiles(self) -> Dict[str, Dict[str, Any]]:
        """profile id -> profile info (+ which targets it can predict)."""
        out: Dict[str, Dict[str, Any]] = {}
        for b in self.bundles:
            p = out.setdefault(b.profile_id, dict(b.profile, targets=[]))
            p["targets"].append(b.target)
        return out

    def predict_measurement(self, result, profile: str = "auto") -> PredictionReport:
        """result: a MeasurementResult from run_measurement (Step 1)."""
        pts = result.points
        return self.predict([p.frequency_hz for p in pts],
                            [complex(p.z_real, p.z_imag) for p in pts],
                            temperature_c=result.temperature_c, profile=profile)

    def predict(self, frequency_hz: Sequence[float], z: Sequence[complex],
                temperature_c: Optional[float] = None, profile: str = "auto") -> PredictionReport:
        """Never raises for a bad spectrum (problems become report.warnings);
        raises ValueError only for an unknown profile name (a programming error)."""
        report = PredictionReport(auto_selected=(profile == "auto"))
        report.warnings += self.load_errors
        if not self.bundles:
            report.warnings.append("no ML models available - predictions skipped")
            return report
        known = self.profiles()
        if profile != "auto" and profile not in known:
            raise ValueError(f"unknown battery profile '{profile}' "
                             f"(choose auto or one of: {', '.join(known)})")
        try:
            frequency_hz, z = _check_spectrum(frequency_hz, z)
        except ValueError as exc:
            report.warnings.append(f"cannot predict: {exc}")
            return report

        # 1. features for every model (models of one profile may use different feature sets).
        #    Each feature set is computed once: "esp32_5_analysis" runs the circuit fit.
        usable: Dict[str, List[tuple]] = {}
        failures: Dict[str, List[str]] = {}
        computed: Dict[str, Any] = {}           # feature set -> features dict or the error
        for b in self.bundles:
            fs = b.card["feature_set"]
            if fs not in computed:
                try:
                    computed[fs] = make_features(frequency_hz, z, fs, temperature_c)
                except ValueError as exc:
                    computed[fs] = exc
            try:
                if isinstance(computed[fs], Exception):
                    raise computed[fs]
                x = b.vector(computed[fs])
            except ValueError as exc:
                reasons = failures.setdefault(b.profile_id, [])
                if str(exc) not in reasons:
                    reasons.append(str(exc))
                continue
            usable.setdefault(b.profile_id, []).append((b, x))
        for pid, items in usable.items():
            report.profile_distances[pid] = float(np.mean([b.distance(x) for b, x in items]))

        # 2. choose the battery profile
        if profile == "auto":
            if not report.profile_distances:
                reasons = list(dict.fromkeys(sum(failures.values(), [])))
                report.warnings.append("could not compute model features from this spectrum: "
                                       + "; ".join(reasons))
                return report
            chosen = min(report.profile_distances, key=report.profile_distances.get)
        else:
            chosen = profile
            report.warnings += failures.get(chosen, [])
        report.profile_id, report.profile_name = chosen, known[chosen]["name"]
        if profile == "auto":
            report.warnings += failures.get(chosen, [])

        # 3. predict every target of that profile (best validated model per target)
        best: Dict[str, tuple] = {}
        for b, x in usable.get(chosen, []):
            current = best.get(b.target)
            err = b.expected_error if b.expected_error is not None else math.inf
            if current is None or err < (current[0].expected_error or math.inf):
                best[b.target] = (b, x)
        for target in TARGETS:
            if target not in best:
                report.unavailable[target] = "no model for this battery type"
                continue
            b, x = best[target]
            try:
                value = b.predict_value(x)
            except ModelError as exc:
                report.unavailable[target] = "model could not be used (see warning)"
                if str(exc) not in report.warnings:
                    report.warnings.append(str(exc))
                continue
            report.warnings += [w for w in b.load_warnings if w not in report.warnings]
            report.predictions[target] = Prediction(
                target=target, label=TARGET_LABELS.get(target, target), value=value,
                unit=b.card.get("unit", ""), model=b.name, model_version=b.card["version"],
                expected_error=b.expected_error, out_of_range=b.out_of_range(x))

        # 4. reliability messages
        outside = sorted({n for p in report.predictions.values() for n in p.out_of_range})
        if outside:
            report.warnings.append(
                f"this battery does not look like the '{report.profile_name}' training data "
                f"({len(outside)} feature(s) outside the trained range: {', '.join(outside[:4])}"
                f"{' ...' if len(outside) > 4 else ''}) - values are approximate")
        missing = [TARGET_LABELS[t] for t, why in report.unavailable.items() if why.startswith("no model")]
        if missing and report.predictions:
            report.warnings.append(f"no model for {', '.join(missing)} with this battery type")
        return report


def save_report(database, measurement_id: int, report: PredictionReport) -> Optional[int]:
    """Store a prediction report with its measurement (EISDatabase). None if it is empty."""
    if not report.predictions:
        return None
    return database.save_prediction(
        measurement_id, model_name=report.profile_id or "-", model_version=report.model_version,
        soh_percent=report.soh.value if report.soh else None,
        soc_percent=report.soc.value if report.soc else None,
        rul_cycles=report.rul.value if report.rul else None,
        details=report.to_dict())
