"""Compare feature sets x models with HONEST validation: leave-one-cell-out.

For every cell: train on all the OTHER cells, predict this one. A model is only
useful if it works on a battery it has never seen, so measurements of the same
cell are never split between training and testing.

    python ml_training/evaluate.py                    # all tasks
    python ml_training/evaluate.py --task soh_cambridge --feature-set esp32_5

Results: ml_training/reports/results.csv (+ out-of-fold predictions for plots).
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import datasets as D
import features as F

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
GPR_MAX_TRAIN = 800   # GPR cost grows with n^3: train it on an evenly spaced subset


# ----------------------------------------------------------------- tasks

TASKS: Dict[str, dict] = {
    # name: dataset, label, which spectra to use
    "soh_cambridge": dict(dataset="cambridge", target="soh_percent", et_leaf=4,
                          keep=lambda r: r.soh_percent is not None and r.soh_percent >= 50),
    "rul_cambridge": dict(dataset="cambridge", target="rul_cycles", et_leaf=4,
                          keep=lambda r: r.rul_cycles is not None),
    "soh_eight_cells": dict(dataset="eight_cells", target="soh_percent",
                            keep=lambda r: r.soh_percent is not None),
    "soc_eight_cells": dict(dataset="eight_cells", target="soc_percent",
                            keep=lambda r: r.soc_percent is not None),
    "soh_dib": dict(dataset="dib", target="soh_percent",
                    keep=lambda r: r.soh_percent is not None),
    "soc_dib": dict(dataset="dib", target="soc_percent",
                    keep=lambda r: r.soc_percent is not None),
}
# et_leaf: min_samples_leaf of the extra_trees model. Cambridge has 5-7x more spectra,
# so its trees would grow huge (15 MB file); 4 samples per leaf gives the same accuracy
# at ~5 MB. All other tasks use 2.
#
# Temperature is NOT used as a feature (USE_TEMPERATURE = False): tested with
# leave-one-cell-out it changed SOH error by < 0.1 % and SOC error by 0.7 %, and the
# ESP32 then does not need a temperature sensor for the predictions to work.
USE_TEMPERATURE = False


# ----------------------------------------------------------------- models

def make_models(et_leaf: int = 2) -> Dict[str, object]:
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5,
                                                         length_scale_bounds=(1e-2, 1e3))
              + WhiteKernel(1e-2, (1e-6, 1e1)))
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "gpr": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, random_state=0)),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=et_leaf,
                                           random_state=0, n_jobs=-1),
        "hist_gb": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                 random_state=0),
    }


# ----------------------------------------------------------------- data

def task_data(task: str, feature_set: str):
    """(X, y, groups, feature_names, records) for one task, using a feature cache."""
    spec = TASKS[task]
    records = D.load(spec["dataset"])
    cache = D.CACHE_DIR / f"features_{spec['dataset']}_{feature_set}.npz"
    c = np.load(cache, allow_pickle=False) if cache.exists() else None
    if c is not None and len(c["X"]) == len(records):
        X_all, names, ok_all = c["X"], list(c["names"]), c["ok"]
    else:                                    # no cache, or made before the records changed
        X_all, names, ok_all = F.build_matrix(records, feature_set)
        np.savez(cache, X=X_all, names=np.array(names), ok=ok_all)
    if not USE_TEMPERATURE and "temperature_c" in names:
        i = names.index("temperature_c")
        X_all, names = np.delete(X_all, i, axis=1), names[:i] + names[i + 1:]
    keep = np.array([spec["keep"](r) for r in records]) & ok_all
    recs = [r for r, k in zip(records, keep) if k]
    y = np.array([getattr(r, spec["target"]) for r in recs], dtype=float)
    groups = np.array([r.cell for r in recs])
    return X_all[keep], y, groups, names, recs


def models_for(task: str) -> Dict[str, object]:
    return make_models(TASKS[task].get("et_leaf", 2))


def leave_one_cell_out(model, X, y, groups) -> np.ndarray:
    """Out-of-fold predictions: each cell predicted by a model that never saw it."""
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        Xtr, ytr = X[~test], y[~test]
        is_gpr = "gaussianprocessregressor" in getattr(model, "named_steps", {})
        if is_gpr and len(ytr) > GPR_MAX_TRAIN:
            idx = np.linspace(0, len(ytr) - 1, GPR_MAX_TRAIN).astype(int)
            Xtr, ytr = Xtr[idx], ytr[idx]
        m = clone(model).fit(Xtr, ytr)
        pred[test] = m.predict(X[test])
    return pred


def metrics(y, pred) -> Dict[str, float]:
    err = pred - y
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "max_abs_err": float(np.max(np.abs(err)))}


def run(tasks: List[str], feature_sets: List[str], model_names: List[str]) -> List[dict]:
    REPORTS.mkdir(exist_ok=True)
    rows = []
    for task in tasks:
        models = models_for(task)
        for fs in feature_sets:
            X, y, groups, names, recs = task_data(task, fs)
            if X.shape[1] == 0 or len(y) == 0:
                continue
            for mn in model_names:
                t = time.perf_counter()
                pred = leave_one_cell_out(models[mn], X, y, groups)
                m = metrics(y, pred)
                per_cell = {g: float(np.mean(np.abs(pred[groups == g] - y[groups == g])))
                            for g in np.unique(groups)}
                row = dict(task=task, feature_set=fs, model=mn, n_samples=len(y),
                           n_cells=len(np.unique(groups)), n_features=X.shape[1], **m,
                           worst_cell=max(per_cell, key=per_cell.get),
                           worst_cell_mae=max(per_cell.values()),
                           seconds=round(time.perf_counter() - t, 1))
                rows.append(row)
                np.savez(REPORTS / f"oof_{task}_{fs}_{mn}.npz", y=y, pred=pred, groups=groups)
                print(f"{task:16} {fs:17} {mn:13} MAE {m['mae']:7.2f}  RMSE {m['rmse']:7.2f}  "
                      f"R2 {m['r2']:6.3f}  worst {row['worst_cell']} ({row['worst_cell_mae']:.1f})  "
                      f"[{row['seconds']}s]", flush=True)
    return rows


def save(rows: List[dict], path: Path) -> None:
    old = []
    if path.exists():
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh)
                   if (r["task"], r["feature_set"], r["model"]) not in
                   {(n["task"], n["feature_set"], n["model"]) for n in rows}]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in old + rows:
            w.writerow({k: r.get(k) for k in rows[0].keys()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), action="append")
    ap.add_argument("--feature-set", choices=list(F.FEATURE_SETS), action="append")
    ap.add_argument("--model", choices=list(make_models()), action="append")
    ap.add_argument("--out", default="results.csv", help="results file inside reports/")
    args = ap.parse_args()
    rows = run(args.task or list(TASKS), args.feature_set or list(F.FEATURE_SETS),
               args.model or list(make_models()))
    if rows:
        save(rows, REPORTS / args.out)
        print(f"\nSaved {len(rows)} result(s) to {REPORTS / args.out}")


if __name__ == "__main__":
    main()
