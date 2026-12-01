"""Train the final model on ALL cells and save it as a model bundle for the app.

    python ml_training/export_model.py --task soh_eight_cells --feature-set esp32_5 --model extra_trees

Creates  models/<task>/model.joblib       the trained scikit-learn model
         models/<task>/model_card.json    everything the app needs to use it safely:
                                          feature names (in order), frequencies, units,
                                          training ranges, validation accuracy, versions
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone

import evaluate as E
import features as F

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

TARGET_INFO = {
    "soh_percent": ("State of health", "%"),
    "soc_percent": ("State of charge", "%"),
    "rul_cycles": ("Remaining useful life", "cycles"),
}
# Battery profile = "which kind of battery the training data came from".
# The app picks the profile whose training data looks most like a new measurement,
# and tells the user which battery type the prediction is based on.
PROFILES = {
    "cambridge": dict(
        id="coin_lco_45mah",
        name="Coin cell, LiCoO2, 45 mAh",
        description="Zhang et al. 2020 (Nat. Commun. 11, 1706): Eunicell LR2032 LiCoO2/graphite "
                    "coin cells, 45 mAh, cycled at 25/35/45 C, EIS at full charge (state V)",
        chemistry="LiCoO2/graphite", form_factor="coin (LR2032)", nominal_capacity_ah=0.045,
        source="https://doi.org/10.5281/zenodo.3633835"),
    "eight_cells": dict(
        id="liion_16mohm",
        name="Li-ion cell, ~16 mOhm (8-cell dataset)",
        description="8 Li-ion cells (|Z| ~ 16 mOhm), EIS at SOC 0-100 %, aged to ~80 % SOH, "
                    "temperature not recorded",
        chemistry="not stated", form_factor="not stated", nominal_capacity_ah=None,
        source="Lithium-ion cells EIS dataset with fitting and degradation (Mendeley Data)"),
    "dib": dict(
        id="lgm50_21700_nmc811",
        name="21700 cylindrical NMC811, 5 Ah (LG M50)",
        description="Rashid et al. 2023 (Data in Brief 48, 109157): LGM50 21700 NMC811 cells, 5 Ah, "
                    "SOH 80-100 %, SOC 5-95 %, EIS at 15/25/35 C",
        chemistry="NMC811", form_factor="cylindrical 21700", nominal_capacity_ah=5.0,
        source="https://doi.org/10.17632/mn9fb7xdx6.3"),
}
DATASET_INFO = {k: v["description"] for k, v in PROFILES.items()}
FREQUENCIES = {"esp32_5": F.ESP32_FREQUENCIES, "esp32_5_analysis": F.ESP32_FREQUENCIES,
               "wide_20": F.WIDE_FREQUENCIES}


def _all_results():
    rows = []
    for path in sorted(E.REPORTS.glob("results*.csv")):
        with open(path, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def validation_scores(task: str, feature_set: str, model: str) -> dict:
    for r in _all_results():
        if (r["task"], r["feature_set"], r["model"]) == (task, feature_set, model):
            return {k: float(r[k]) for k in ("mae", "rmse", "r2", "max_abs_err")} | {
                "method": "leave-one-cell-out", "worst_cell": r["worst_cell"],
                "worst_cell_mae": float(r["worst_cell_mae"])}
    return {}


def best_choice(task: str):
    """Lowest validation MAE among models that only need ESP32 frequencies."""
    cand = [r for r in _all_results() if r["task"] == task and r["feature_set"].startswith("esp32")
            and r["model"] != "baseline_mean"]
    if not cand:
        raise SystemExit(f"No results for {task}: run evaluate.py first")
    b = min(cand, key=lambda r: float(r["mae"]))
    return b["feature_set"], b["model"]


def export(task: str, feature_set: str, model_name: str, version: str) -> Path:
    if feature_set == "full":
        raise SystemExit("'full' uses the lab's own frequencies - the ESP32 cannot measure those.")
    X, y, groups, names, recs = E.task_data(task, feature_set)
    model = clone(E.models_for(task)[model_name])
    Xtr, ytr = X, y
    if model_name == "gpr" and len(y) > E.GPR_MAX_TRAIN:
        idx = np.linspace(0, len(y) - 1, E.GPR_MAX_TRAIN).astype(int)
        Xtr, ytr = X[idx], y[idx]
    model.fit(Xtr, ytr)

    spec = E.TASKS[task]
    label, unit = TARGET_INFO[spec["target"]]
    card = {
        "name": task,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": spec["target"],
        "target_label": label,
        "unit": unit,
        "feature_set": feature_set,
        "feature_names": names,
        "frequencies_hz": list(FREQUENCIES[feature_set]),
        "needs_temperature": "temperature_c" in names,
        "model_type": model_name,
        "battery_profile": PROFILES[spec["dataset"]],
        "training_data": {
            "dataset": spec["dataset"],
            "description": DATASET_INFO.get(spec["dataset"], spec["dataset"]),
            "cells": sorted(set(groups.tolist())),
            "n_samples": int(len(y)),
            "target_range": [float(y.min()), float(y.max())],
            # The app warns when a new measurement is far outside these ranges
            # (e.g. a different battery type) - the prediction is then unreliable.
            "feature_ranges": {n: [float(X[:, i].min()), float(X[:, i].max())]
                               for i, n in enumerate(names)},
            # median and spread of every feature: used to measure how similar a new
            # measurement is to this training data (battery profile matching)
            "feature_median": {n: float(np.median(X[:, i])) for i, n in enumerate(names)},
            "feature_iqr": {n: float(np.subtract(*np.percentile(X[:, i], [75, 25])))
                            for i, n in enumerate(names)},
        },
        "validation": validation_scores(task, feature_set, model_name),
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                      "numpy": np.__version__, "joblib": joblib.__version__},
    }
    out = MODELS_DIR / task
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    with open(out / "model_card.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(E.TASKS), action="append")
    ap.add_argument("--feature-set", choices=[f for f in F.FEATURE_SETS if f != "full"])
    ap.add_argument("--model", choices=[m for m in E.make_models() if m != "baseline_mean"])
    ap.add_argument("--best", action="store_true",
                    help="pick the feature set + model with the lowest validation MAE")
    ap.add_argument("--version", default="1.0.0")
    args = ap.parse_args()
    for task in args.task:
        if args.best:
            fs, mn = best_choice(task)
        elif args.feature_set and args.model:
            fs, mn = args.feature_set, args.model
        else:
            raise SystemExit("Give --feature-set and --model, or --best")
        out = export(task, fs, mn, args.version)
        size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
        print(f"{task}: {fs} + {mn} -> {out}  ({size:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
