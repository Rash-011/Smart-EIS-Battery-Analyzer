"""Build colab/EIS_Colab.zip - everything the Colab notebooks need, in ONE small file.

    python ml_training/prepare_colab.py

The zip contains
    data/eis_ml_data.npz   all spectra of the 3 datasets + their labels + the features
                           (already computed, so the notebooks start in seconds)
    data/meta.json         dataset / battery profile descriptions, ESP32 frequencies
    eis/                   the app's own code (feature + prediction code), so Colab
                           computes features exactly like the app
    ml_training/datasets.py  raw dataset readers (used by 00_prepare_dataset.ipynb)
    samples/               real example spectra with known SOH / SOC / RUL

Only numpy arrays and JSON are used (no pickle), so it loads with any numpy version.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import datasets as D  # noqa: E402
import features as F  # noqa: E402

DATASETS = ("cambridge", "eight_cells", "dib")
EIS_FILES = ("__init__.py", "analysis.py", "circuits.py", "features.py", "impedance.py",
             "models.py", "prediction.py", "samples.py")


def _features(name: str, records, feature_set: str, use_cache: bool):
    cache = D.CACHE_DIR / f"features_{name}_{feature_set}.npz"
    if use_cache and cache.exists():
        c = np.load(cache, allow_pickle=False)
        if len(c["X"]) == len(records):
            return c["X"], list(c["names"]), c["ok"]
    X, names, ok = F.build_matrix(records, feature_set)
    if use_cache:
        D.CACHE_DIR.mkdir(exist_ok=True)
        np.savez(cache, X=X, names=np.array(names), ok=ok)
    return X, names, ok


def build_dataset_file(out_dir, data_dir: Optional[str] = None, use_cache: bool = True,
                       verbose: bool = True) -> Path:
    """Read the raw datasets, compute all feature sets, write data/eis_ml_data.npz + meta.json."""
    import export_model                         # battery profile descriptions
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    cols = {k: [] for k in ("dataset", "cell", "temperature_c", "cycle", "soh_percent",
                            "soc_percent", "rul_cycles", "n_points")}
    freq, zr, zi = [], [], []
    for name in DATASETS:
        records = D.load(name, data_dir or D.DEFAULT_DATA_DIR, use_cache=use_cache)
        if verbose:
            print(f"{name}: {len(records)} spectra")
        for r in records:
            cols["dataset"].append(r.dataset)
            cols["cell"].append(r.cell)
            for k in ("temperature_c", "soh_percent", "soc_percent", "rul_cycles"):
                v = getattr(r, k)
                cols[k].append(np.nan if v is None else float(v))
            cols["cycle"].append(-1 if r.cycle is None else int(r.cycle))
            cols["n_points"].append(len(r.frequency_hz))
            freq.append(r.frequency_hz)
            zr.append(r.z.real)
            zi.append(r.z.imag)
        for fs in F.FEATURE_SETS:
            X, names, ok = _features(name, records, fs, use_cache)
            arrays[f"X__{name}__{fs}"] = X
            arrays[f"names__{name}__{fs}"] = np.array(names)
            arrays[f"ok__{name}__{fs}"] = ok
            if verbose:
                print(f"   {fs:17} {X.shape[1]:3d} features, {int(ok.sum())} usable rows")
    for k, v in cols.items():
        arrays[k] = np.array(v)
    arrays["frequency_hz"] = np.concatenate(freq)
    arrays["z_real"] = np.concatenate(zr)
    arrays["z_imag"] = np.concatenate(zi)
    np.savez_compressed(out_dir / "eis_ml_data.npz", **arrays)

    meta = {
        "esp32_frequencies_hz": list(F.ESP32_FREQUENCIES),
        "wide_frequencies_hz": list(F.WIDE_FREQUENCIES),
        "feature_sets": list(F.FEATURE_SETS),
        "profiles": export_model.PROFILES,
        "labels": {
            "soh_percent": "discharge capacity / initial capacity x 100",
            "soc_percent": "state of charge when the EIS was measured",
            "rul_cycles": f"cycles until capacity first drops below {D.EOL_FRACTION:.0%} "
                          "of initial (cambridge only)",
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir / "eis_ml_data.npz"


def build_package(zip_path: Path, data_dir: Optional[str] = None) -> Path:
    build = ROOT / "build" / "colab_data"
    build_dataset_file(build, data_dir)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("eis_ml_data.npz", "meta.json"):
            zf.write(build / f, f"data/{f}")
        for f in EIS_FILES:
            zf.write(ROOT / "eis" / f, f"eis/{f}")
        zf.write(HERE / "datasets.py", "ml_training/datasets.py")
        for f in sorted((ROOT / "samples").glob("*.csv")):
            zf.write(f, f"samples/{f.name}")
    return zip_path


if __name__ == "__main__":
    out = build_package(ROOT / "colab" / "EIS_Colab.zip")
    print(f"\nCreated {out}  ({out.stat().st_size / 1e6:.1f} MB) - upload it to Colab / Google Drive")
