"""Summarise reports/results.csv: best model per task and feature set + plots.

    python ml_training/report.py
Writes reports/summary.md and reports/<task>_parity.png (predicted vs true, per cell).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
UNITS = {"soh": "%", "soc": "%", "rul": "cycles"}


def load_rows():
    rows = []
    for path in sorted(REPORTS.glob("results*.csv")):   # results.csv, results_dib.csv, ...
        with open(path, newline="") as fh:
            rows += list(csv.DictReader(fh))
    for r in rows:
        for k in ("mae", "rmse", "r2", "max_abs_err", "worst_cell_mae"):
            r[k] = float(r[k])
    return rows


def summary(rows) -> str:
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    lines = ["# Model comparison (leave-one-cell-out)", ""]
    for task, rs in by_task.items():
        unit = UNITS[task.split("_")[0]]
        lines += [f"## {task}  ({rs[0]['n_cells']} cells, {rs[0]['n_samples']} spectra)", "",
                  f"| Feature set | Best model | MAE ({unit}) | RMSE | R² | Worst cell (MAE) | Baseline MAE |",
                  "|---|---|---|---|---|---|---|"]
        base = {r["feature_set"]: r["mae"] for r in rs if r["model"] == "baseline_mean"}
        for fs in dict.fromkeys(r["feature_set"] for r in rs):
            cand = [r for r in rs if r["feature_set"] == fs and r["model"] != "baseline_mean"]
            if not cand:
                continue
            b = min(cand, key=lambda r: r["mae"])
            lines.append(f"| {fs} | {b['model']} | {b['mae']:.2f} | {b['rmse']:.2f} | {b['r2']:.3f} | "
                         f"{b['worst_cell']} ({b['worst_cell_mae']:.1f}) | {base.get(fs, float('nan')):.2f} |")
        lines.append("")
    return "\n".join(lines)


def parity_plots(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(dict.fromkeys(r["task"] for r in rows))
    ncol = min(3, len(tasks))
    nrow = -(-len(tasks) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow), squeeze=False)
    for ax in axes.ravel()[len(tasks):]:
        ax.set_visible(False)
    for ax, task in zip(axes.ravel(), tasks):
        cand = [r for r in rows if r["task"] == task and r["feature_set"].startswith("esp32")
                and r["model"] != "baseline_mean"]
        best = min(cand, key=lambda r: r["mae"])
        d = np.load(REPORTS / f"oof_{task}_{best['feature_set']}_{best['model']}.npz")
        y, p, g = d["y"], d["pred"], d["groups"]
        for cell in np.unique(g):
            m = g == cell
            ax.scatter(y[m], p[m], s=6, alpha=0.6, label=cell)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        unit = UNITS[task.split("_")[0]]
        ax.set_title(f"{task}\n{best['feature_set']} + {best['model']}: MAE {best['mae']:.1f} {unit}",
                     fontsize=10)
        ax.set_xlabel(f"true ({unit})")
        ax.set_ylabel(f"predicted ({unit})")
        ax.grid(alpha=0.3)
        if len(np.unique(g)) <= 12:
            ax.legend(fontsize=6, markerscale=2, ncol=2)
    fig.suptitle("Predictions for cells the model never saw (ESP32 frequencies only)")
    fig.tight_layout()
    fig.savefig(REPORTS / "parity_esp32.png", dpi=110)
    plt.close(fig)


def main() -> None:
    rows = load_rows()
    text = summary(rows)
    (REPORTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    parity_plots(rows)
    print(f"\nPlots: {REPORTS / 'parity_esp32.png'}")


if __name__ == "__main__":
    main()
