# Google Colab notebooks – EIS battery ML models

Training code of the EIS Analyzer's machine-learning models (SOH, SOC, RUL), as Google Colab notebooks.
They train **the same models** as `ml_training/` and produce model bundles the desktop app loads directly.

| Notebook | What it does | Run time in Colab |
|---|---|---|
| `00_prepare_dataset.ipynb` | *(optional)* raw lab datasets → `data/eis_ml_data.npz` (shows every preparation step) | ~10 min, needs the raw datasets in Google Drive |
| `01_SOH_model.ipynb` | State of Health models for 3 battery types | ~4 min |
| `02_SOC_model.ipynb` | State of Charge models for 2 battery types | ~3 min |
| `03_RUL_model.ipynb` | Remaining Useful Life model (LiCoO₂ coin cells) | ~2 min |

The notebooks are saved **with their outputs** (tables and plots from a complete run), so they can be read without
running them.

## How to run (English)
1. Open <https://colab.research.google.com> → *File → Upload notebook* → choose a notebook
   (or *File → Open notebook → GitHub* if the project is on GitHub).
2. *Runtime → Run all*.
3. When the notebook asks for a file, choose **`EIS_Colab.zip`**
   (or copy it to Google Drive as `MyDrive/EIS/EIS_Colab.zip` and set `USE_DRIVE = True` in step 2 of the notebook).
4. At the end a zip with the trained models is downloaded (`soh_models.zip`, `soc_models.zip`, `rul_models.zip`).

Each notebook: data overview and plots → features → leave-one-cell-out comparison of 5 model types → effect of more
frequencies → best model per battery type (parity plots, per-cell error) → shuffled-label sanity check → final
training on all cells and export → feature importance → check with the app's own prediction code → download.

## `EIS_Colab.zip`
About 5 MB: all spectra + labels + pre-computed features of the 3 public datasets, plus the app's `eis` package
(feature and prediction code) and example spectra. It is made on the computer with
```
python ml_training/prepare_colab.py
```
It is **not** stored in git (it is data). Share it with the notebooks, e.g. through Google Drive.

## Datasets (all real lab measurements)
| Name | Battery | Source | License |
|---|---|---|---|
| `dib` | 24 × LG M50 21700 NMC811, 5 Ah | Rashid et al. 2023, *Data in Brief* 48, 109157, doi:10.17632/mn9fb7xdx6.3 | CC BY 4.0 |
| `cambridge` | 12 × Eunicell LR2032 LiCoO₂ coin cells, 45 mAh | Zhang et al. 2020, *Nat. Commun.* 11, 1706, doi:10.5281/zenodo.3633835 | CC BY 4.0 |
| `eight_cells` | 8 Li-ion cells, ~16 mΩ | "Lithium-ion cells EIS dataset with fitting and degradation", Mendeley Data | see dataset page |

---

## සිංහලෙන්
* Instructor ට දෙන්න ඕනේ: මේ `.ipynb` files 4 + `EIS_Colab.zip` (Google Drive link එකක් හරහා).
* Notebooks වල outputs (tables, graphs) දැනටමත් save වෙලා තියෙනවා – run නොකර බලන්නත් පුළුවන්.
* Colab එකේ run කළොත් අන්තිමට models zip එකක් download වෙනවා. ඒක project එකේ `models/` folder එකට
  unzip කරලා (එකම නම් තියෙන folders replace) `python -m pytest` run කරන්න.
* Colab එකේ scikit-learn version එක app එකේ version එකටම (1.9.1) install වෙනවා – නැත්නම් model එක app එකේ load නොවෙන්න පුළුවන්.
* Datasets අලුතින් එකතු කළොත්: `ml_training/datasets.py` එකට loader එකක් → `python ml_training/prepare_colab.py` → අලුත් zip එක.
