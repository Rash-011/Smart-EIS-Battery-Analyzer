"""Load the public EIS datasets into ONE common format.

Every spectrum becomes a `Spectrum` record:
    dataset, cell, temperature_c, cycle   - where it came from
    frequency_hz, z                       - the measured impedance (z = Z_real + j Z_imag,
                                            Z_imag NEGATIVE for capacitive behaviour)
    soh_percent, soc_percent, rul_cycles  - labels (None when the dataset does not have it)

Dataset A  "cambridge"  Zhang et al., Nature Communications 11, 1706 (2020)
           12 coin cells (45 mAh nominal) at 25/35/45 C, cycled until heavily aged.
           EIS at "state V" of every cycle, 60 frequencies 20 kHz -> 0.02 Hz.
           SOH = discharge capacity of that cycle / initial capacity.
           RUL = cycles left until capacity first drops below 80 % of initial.
Dataset B  "eight_cells"  "Lithium-ion cells EIS dataset with fitting and degradation"
           8 larger cells (|Z| ~ 16 mOhm), aged to ~80 % SOH, EIS at SOC 0/25/50/75/100 %,
           51 frequencies 10 kHz -> 0.1 Hz. SOH and SOC labels are in the files.
Dataset C  "dib"  Data in Brief EIS dataset (DIB_Data): 24 cells (~4.9 Ah) at SOH 80-100 %,
           SOC 5/20/50/70/95 % and 15/25/35 C, 61 frequencies 10 kHz -> 0.01 Hz.
           File name = Cell<id>_<group>SOH_<T>degC_<SOC>SOC_<real SOH x100>.xls
"""
from __future__ import annotations

import collections
import glob
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

DEFAULT_DATA_DIR = os.environ.get("EIS_DATASETS", r"C:\Users\rasik\Downloads\EIS Datasets")
CACHE_DIR = Path(__file__).resolve().parent / "cache"
EOL_FRACTION = 0.80  # end of life = 80 % of initial capacity (common definition)


@dataclass
class Spectrum:
    dataset: str
    cell: str
    temperature_c: Optional[float]
    cycle: Optional[int]
    frequency_hz: np.ndarray
    z: np.ndarray
    soh_percent: Optional[float] = None
    soc_percent: Optional[float] = None
    rul_cycles: Optional[float] = None


# ----------------------------------------------------------------- dataset A

def _capacity_per_cycle(path: str) -> Dict[int, float]:
    """Discharge capacity (mAh) of each cycle.

    The capacity files have either 4 columns (time, cycle, ox/red, capacity) or
    6 columns (time, cycle, ox/red, Ewe, I, capacity) - and one header is missing a
    tab - so columns are taken by POSITION: cycle = 2nd, ox/red = 3rd, capacity = last.
    ox/red = 0 is discharge; the capacity counter restarts each half cycle, so the
    maximum during discharge is that cycle's discharge capacity."""
    d = np.loadtxt(path, skiprows=1)
    cyc, ox, cap = d[:, 1].astype(int), d[:, 2], d[:, -1]
    out = {}
    for k in np.unique(cyc):
        m = (cyc == k) & (ox == 0)
        if m.any():
            out[int(k)] = float(cap[m].max())
    return out


def load_cambridge(data_dir: str = DEFAULT_DATA_DIR, state: str = "V") -> List[Spectrum]:
    records: List[Spectrum] = []
    for eis_path in sorted(glob.glob(os.path.join(data_dir, "EIS data", f"EIS_state_{state}_*.txt"))):
        cell = Path(eis_path).stem.split("_")[-1]                   # e.g. "25C01"
        temp = float(cell[:2])                                       # 25 / 35 / 45 C
        cap_path = os.path.join(data_dir, "Capacity data", f"Data_Capacity_{cell}.txt")
        if not os.path.exists(cap_path):
            continue
        caps = _capacity_per_cycle(cap_path)
        # Initial capacity: best of cycles 1-3 (cycle 0 is a formation / partial cycle).
        c0 = max(caps[k] for k in (1, 2, 3) if k in caps)
        eol = next((k for k in sorted(caps) if k >= 1 and caps[k] < EOL_FRACTION * c0), None)

        e = np.loadtxt(eis_path, skiprows=1)  # time, cycle, freq, Re, -Im, |Z|, phase
        for cyc in np.unique(e[:, 1]).astype(int):
            if cyc not in caps:
                continue                       # EIS without a matching capacity value
            s = e[e[:, 1] == cyc]
            soh = 100.0 * caps[cyc] / c0
            rul = float(eol - cyc) if (eol is not None and cyc <= eol) else None
            records.append(Spectrum(
                dataset="cambridge", cell=cell, temperature_c=temp, cycle=int(cyc),
                frequency_hz=s[:, 2].copy(), z=s[:, 3] - 1j * s[:, 4],   # file has -Im(Z)
                soh_percent=soh, rul_cycles=rul))
    return records


# ----------------------------------------------------------------- dataset B

def load_eight_cells(data_dir: str = DEFAULT_DATA_DIR) -> List[Spectrum]:
    import openpyxl

    folder = os.path.join(data_dir, "Lithium-ion cells EIS dataset with fitting and deg",
                          "ExperimentalDATA")
    records: List[Spectrum] = []
    for path in sorted(glob.glob(os.path.join(folder, "EISexpCell*.xlsx"))):
        cell = "B" + re.search(r"Cell(\d+)", path).group(1)
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
        header = [str(h).strip() if h is not None else "" for h in next(ws.iter_rows(max_row=1, values_only=True))]
        col = {h: i for i, h in enumerate(header)}
        groups = collections.OrderedDict()
        for r in ws.iter_rows(min_row=2, values_only=True):
            if r[0] is None:
                continue
            key = (r[col["Aging cycle"]], r[col["SOH(%)"]], r[col["SOC(%)"]])
            groups.setdefault(key, []).append(r)
        for (cycle, soh, soc), rows in groups.items():
            f = np.array([r[col["Frequency(Hz)"]] for r in rows], dtype=float)
            zr = np.array([r[col["Zreal(Ohm)"]] for r in rows], dtype=float)
            zi = np.array([r[col["Zimg(Ohm)"]] for r in rows], dtype=float)
            records.append(Spectrum(
                dataset="eight_cells", cell=cell, temperature_c=None, cycle=int(cycle),
                frequency_hz=f, z=zr + 1j * zi,   # Zimg is already signed (+ = inductive)
                soh_percent=float(soh), soc_percent=float(soc)))
    return records


# ----------------------------------------------------------------- dataset C

_DIB_NAME = re.compile(r"Cell(\d+)_(\d+)SOH_(\d+)degC_(\d+)SOC_(\d+)\.xls$", re.I)


def load_dib(data_dir: str = DEFAULT_DATA_DIR) -> List[Spectrum]:
    import xlrd  # old binary .xls format

    # os.walk instead of glob: the files are in a folder called ".csvfiles", and glob
    # silently skips folders whose name starts with a dot.
    paths = []
    for folder, _dirs, files in os.walk(os.path.join(data_dir, "DIB_Data")):
        if os.path.basename(folder) == "EIS_Test":
            paths += [os.path.join(folder, f) for f in files if f.lower().endswith(".xls")]
    records: List[Spectrum] = []
    seen = set()
    for path in sorted(paths):
        m = _DIB_NAME.search(os.path.basename(path))
        if not m or m.group(0) in seen:     # same file may exist in .csvfiles and elsewhere
            continue
        seen.add(m.group(0))
        if not m:
            continue
        cell, _group, temp, soc, real_soh = m.groups()
        sheet = xlrd.open_workbook(path).sheet_by_index(0)
        rows = [sheet.row_values(i)[:3] for i in range(sheet.nrows)]
        rows = [r for r in rows if all(isinstance(v, float) for v in r)]  # skip any header
        d = np.array(rows, dtype=float)                 # frequency, Z_real, Z_imag (signed)
        records.append(Spectrum(
            dataset="dib", cell=f"C{int(cell):02d}", temperature_c=float(temp), cycle=None,
            frequency_hz=d[:, 0], z=d[:, 1] + 1j * d[:, 2],
            soh_percent=int(real_soh) / 100.0, soc_percent=float(soc)))
    return records


# ----------------------------------------------------------------- cache

LOADERS = {"cambridge": load_cambridge, "eight_cells": load_eight_cells, "dib": load_dib}


def drop_conflicting_duplicates(records: List[Spectrum]) -> List[Spectrum]:
    """Remove spectra that appear more than once with DIFFERENT labels.

    The dib dataset contains 6 such copy errors: for cells C02-C06 at 25 C the "5 % SOC"
    file is identical to the "50 % SOC" file, and C02 / C31 at 35 C share one spectrum
    although their SOH differs (95 % vs 100 %). Which label is right cannot be known,
    so every copy is removed - otherwise the model is trained on contradictions."""
    groups: Dict[bytes, List[int]] = collections.defaultdict(list)
    for i, r in enumerate(records):
        groups[np.asarray(r.frequency_hz, float).tobytes() + np.asarray(r.z, complex).tobytes()].append(i)
    bad = set()
    for idx in groups.values():
        labels = {(records[i].cell, records[i].soh_percent, records[i].soc_percent,
                   records[i].rul_cycles) for i in idx}
        if len(idx) > 1 and len(labels) > 1:
            bad.update(idx)
    return [r for i, r in enumerate(records) if i not in bad]


def load(name: str, data_dir: str = DEFAULT_DATA_DIR, use_cache: bool = True) -> List[Spectrum]:
    """Load a dataset by name. Parsing the raw text files is slow (~1 min), so the
    result is cached in ml_training/cache/ (delete the folder to re-read the files)."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{name}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as fh:
            return drop_conflicting_duplicates(pickle.load(fh))
    records = LOADERS[name](data_dir)
    if not records:
        raise FileNotFoundError(f"No data found for {name!r} in {data_dir}")
    with open(cache, "wb") as fh:
        pickle.dump(records, fh)
    return drop_conflicting_duplicates(records)
