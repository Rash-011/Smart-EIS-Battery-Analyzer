"""Does a model trained on one battery type work on a DIFFERENT battery type?

    python ml_training/cross_dataset.py

Trains SOH/SOC models on one dataset and tests them on another (ESP32 frequencies).
This shows why the final model must be trained on the battery type the device measures,
and why the app checks `feature_ranges` from the model card.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone

import evaluate as E

PAIRS = [  # (train task, test task)
    ("soh_dib", "soh_eight_cells"),
    ("soh_eight_cells", "soh_dib"),
    ("soc_dib", "soc_eight_cells"),
    ("soc_eight_cells", "soc_dib"),
]


def main() -> None:
    model = E.make_models()["extra_trees"]
    print(f"{'train on':18} {'test on':18} {'MAE':>7} {'baseline':>9}  inputs outside training range")
    for train_task, test_task in PAIRS:
        Xa, ya, _, na, _ = E.task_data(train_task, "esp32_5")
        Xb, yb, _, nb, _ = E.task_data(test_task, "esp32_5")
        common = [n for n in na if n in nb]                 # e.g. no temperature in eight_cells
        ia, ib = [na.index(n) for n in common], [nb.index(n) for n in common]
        m = clone(model).fit(Xa[:, ia], ya)
        mae = float(np.mean(np.abs(m.predict(Xb[:, ib]) - yb)))
        base = float(np.mean(np.abs(ya.mean() - yb)))
        lo, hi = Xa[:, ia].min(0), Xa[:, ia].max(0)
        outside = float(np.mean(np.any((Xb[:, ib] < lo) | (Xb[:, ib] > hi), axis=1)))
        print(f"{train_task:18} {test_task:18} {mae:7.2f} {base:9.2f}  {100 * outside:5.0f} % of spectra")


if __name__ == "__main__":
    main()
