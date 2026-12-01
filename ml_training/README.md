# ML training workspace (Step 4)

මෙතැන තියෙන්නේ app එකෙන් **වෙනම** ML models train කරන workspace එක.
App එකට යන්නේ අවසානයේ හැදෙන **model bundle** එක විතරයි (`models/<task>/`).

```
ml_training/
├── datasets.py          dataset A + B → එකම format එකකට (Spectrum records)
├── features.py          training helpers; features ගන්නේ app එකේ eis/features.py එකෙන්
├── evaluate.py          feature sets × models → leave-one-cell-out validation
├── report.py            results → reports/summary.md + reports/parity_esp32.png
├── export_model.py      හොඳම model එක → models/<task>/model.joblib + model_card.json
├── cross_dataset.py     එක battery වර්ගයකින් train කරලා තව වර්ගයකට test
├── prepare_colab.py     colab/EIS_Colab.zip හදනවා (Colab notebooks වලට data + code)
├── requirements-train.txt
├── cache/               parse කරපු data (git එකට යන්නේ නැහැ)
└── reports/             results.csv, summary.md, plots
```

## Setup
```
.venv\Scripts\python.exe -m pip install -r ml_training\requirements-train.txt
```
Datasets folder එක default ලෙස `C:\Users\rasik\Downloads\EIS Datasets`. වෙනස් නම්:
```
set EIS_DATASETS=D:\path\to\EIS Datasets
```

## Run
```
cd ml_training
..\.venv\Scripts\python.exe evaluate.py          # සියලු tasks (පළමු පාර ~15 min; පස්සේ cache නිසා ඉක්මන්)
..\.venv\Scripts\python.exe report.py            # summary + plots
..\.venv\Scripts\python.exe export_model.py --best --task soh_dib --task soc_dib --task soh_eight_cells --task soc_eight_cells --task soh_cambridge --task rul_cambridge
..\.venv\Scripts\python.exe cross_dataset.py
..\.venv\Scripts\python.exe prepare_colab.py     # colab/EIS_Colab.zip (Colab notebooks වලට)
```

## Datasets
| Name | Cells | Spectra | Labels | Frequencies |
|---|---|---|---|---|
| `cambridge` (Zhang et al. 2020, Nat. Commun.) | 12 coin cells (45 mAh), 25/35/45 °C | 2,590 (state V) | SOH, RUL | 20 kHz → 0.02 Hz, 60 pts |
| `eight_cells` | 8 cells (~16 mΩ) | 500 | SOH, SOC | 10 kHz → 0.1 Hz, 51 pts |
| `dib` (Rashid et al. 2023, Data in Brief) | 24 LG M50 21700 NMC811 cells (5 Ah, ~25 mΩ), 15/25/35 °C | 348 (360 − 12 copy errors) | SOH, SOC | 10 kHz → 0.01 Hz, 61 pts |

- **SOH** (cambridge) = cycle එකේ discharge capacity / ආරම්භක capacity (cycles 1–3 උපරිමය).
- **RUL** (cambridge) = capacity එක 80% ට අඩු වෙන්න ඉතුරු cycles. 80% දක්වා නොගිය cells (25C04, 25C08) RUL එකට නැහැ.
- SOH < 50% spectra SOH model එකට ගන්නේ නැහැ (device එකකට අදාළ නැති, cell එක "මැරුණු" කලාපය).
- `dib`: zip එක extract කරලා තියෙන්න ඕනේ. SOH = file name එකේ අන්තිම අංකය / 100 (`_9505` → 95.05 %).
- **Dataset එකේ copy errors:** `dib` එකේ එකම spectrum එක labels දෙකකින් 6 පාරක් තියෙනවා
  (C02–C06, 25 °C: "SOC 5 %" file = "SOC 50 %" file; C02 / C31, 35 °C: SOH 95 % සහ 100 %).
  කුමන label එක හරිද කියන්න බැරි නිසා ඒ spectra 12 ම `drop_conflicting_duplicates()` එකෙන් අයින් කරනවා
  (SOC error ±5.85 % → ±5.53 %).
- `JPS2021` paper figure data පමණයි, training වලට ප්‍රමාණවත් නැහැ.

## Feature sets
| Name | තේරුම |
|---|---|
| `esp32_5` | ESP32 frequencies 5 (1000/500/100/10/1 Hz) වල Z_real, −Z_imag |
| `esp32_5_analysis` | ඒ points 5 ට app එකේ Step 2 analysis (Rs, Rct, tau, fit) |
| `wide_20` | 5 kHz → 0.1 Hz frequencies 20ක් ("hardware එක තව frequencies measure කළොත්") |
| `full` | Lab එකේ සියලු frequencies – සසඳන්න විතරයි, app එකට export කරන්න බැහැ |

**Temperature feature එකක් ලෙස භාවිතා කරන්නේ නැහැ** (`evaluate.USE_TEMPERATURE = False`): leave-one-cell-out test එකේ
SOH error එක < 0.1 % යි, SOC 0.7 % යි වෙනස් වුණේ – ඒ නිසා ESP32 එකට temperature sensor එකක් අනිවාර්ය නැහැ.
Cambridge tasks වල `extra_trees` එකට `min_samples_leaf=4` (`et_leaf`): data 5–7 ගුණයක් වැඩි නිසා model file එක 15 MB → 7 MB, accuracy එකම.

## වැදගත් නීති
1. **Validation = leave-one-cell-out.** එක cell එකක measurements train/test දෙකටම බෙදන්නේ නැහැ –
   නැත්නම් score එක බොරුවට හොඳ වෙනවා.
2. **Features app එකේම code එකෙන්.** `eis/features.py` – training, Colab, app තුනටම එකම file එක. Training/app features එකම වෙන්නේ එහෙමයි
   (`tests/test_prediction.py` real samples වලින් check කරනවා).
3. **Battery type එක වැදගත්.** Coin cell data වලින් train කළ model එකක් 18650 එකකට වැඩ කරන්නේ නැහැ
   (impedance 30 ගුණයක් වෙනස්). `model_card.json` එකේ `feature_ranges` එකෙන් app එක මේක අල්ලගන්නවා.

## ප්‍රතිඵල (leave-one-cell-out, ESP32 frequencies 5 පමණයි)
| Task | හොඳම | Error (MAE) | සාමාන්‍ය අගය කිව්වොත් | R² |
|---|---|---|---|---|
| SOH – dib | esp32_5_analysis + extra_trees | **±1.2 %** | ±6.7 % | 0.95 |
| SOC – dib | esp32_5_analysis + extra_trees | **±5.5 %** | ±28.3 % | 0.91 |
| SOH – eight_cells | esp32_5 + extra_trees | **±1.7 %** | ±5.3 % | 0.84 |
| SOC – eight_cells | esp32_5 + extra_trees | **±9.2 %** | ±30.0 % | 0.85 |
| SOH – cambridge | esp32_5_analysis + extra_trees | **±3.6 %** | ±6.9 % | 0.61 |
| RUL – cambridge | esp32_5_analysis + extra_trees | **±21 cycles** | ±43 cycles | 0.70 |

සම්පූර්ණ වගුව: `reports/summary.md`, plots: `reports/parity_esp32.png`.

**නිගමන:**
- SOH වලට ESP32 frequencies 5 ප්‍රමාණවත් (lab frequencies 60 ම දුන්නත් හොඳ වෙන්නේ නැහැ).
- SOC වලට අඩු frequencies (0.1 Hz / 0.01 Hz) උදව් වෙනවා: dib SOC ±5.5 % → ±2.4 % (lab range එක සම්පූර්ණයෙන්).
- **Measurement noise:** 25 mΩ cell එකක |Z| noise 1 % → SOH ±2–3 %; ≤ 0.2 % → ±0.5–0.8 %. Hardware එක ඒ මට්ටමට හදන්න ඕනේ.
- **Battery වර්ගය වෙනස් නම් model එක වැඩ කරන්නේ නැහැ** (`cross_dataset.py`: baseline එකට වඩා හොඳ නැහැ).
  App එක `model_card.json` එකේ `feature_ranges` එකෙන් මේක අල්ලගන්නවා.
- Leakage test: labels shuffle කළාම error එක baseline මට්ටමට යනවා → validation එක අවංකයි.
- එක EIS measurement එකකින් හදිසියේ fail වෙන cell එකක් (උදා: 25C07) කලින් හඳුනාගන්න බැහැ.
