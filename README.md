# EIS Analyzer (Step 1 – 6)

ESP32 → USB Serial (JSON) → Python → Impedance (Z = V / I) → EIS analysis → ML predictions (SOH / SOC / RUL) → SQLite database → PySide6 dashboard + PDF battery report

## Folder structure
```
eis_milestone1/
├── app.py                   # Step 5: desktop app  (python app.py)
├── ui/                      # Step 5–6: PySide6 UI
│   ├── main_window.py       #   sidebar + Dashboard page (cards, live plots, PDF button)
│   ├── history_page.py      #   History page (list, SOH trend, open / PDF / delete)
│   ├── worker.py            #   measure → analyse → predict → save, in a background thread
│   ├── plots.py             #   live Nyquist + Bode plots + fitted curve (pyqtgraph)
│   ├── widgets.py           #   cards, ring gauges, badges
│   └── theme.py             #   dark / light theme
├── main.py                  # measure + analyse + save (CLI)
├── history.py               # Step 3: saved measurements බලන්න / export / delete
├── ml_training/             # Step 4: datasets → features → models (app එකෙන් වෙනම)
├── models/                  # Step 4: trained model bundles (model.joblib + model_card.json)
├── colab/                   # Step 4: Google Colab training notebooks (instructor සඳහා)
├── samples/                 # Step 4: real battery spectra (දන්නා SOH/SOC/RUL) – simulator demo
├── requirements.txt
├── eis/
│   ├── models.py            # Pydantic message validation
│   ├── impedance.py         # Z = V / I  (complex numbers)
│   ├── sources.py           # RealSerialSource + SimulatedESP32 (same interface)
│   ├── acquisition.py       # run_measurement(): START_EIS -> collect -> eis_done
│   ├── circuits.py          # Step 2: equivalent circuit models (Randles, CPE, Warburg, L)
│   ├── analysis.py          # Step 2: spectrum, features, circuit fitting, AnalysisResult
│   ├── plotting.py          # Step 2: Nyquist + Bode PNG (matplotlib)
│   ├── storage.py           # Step 3: SQLite database (EISDatabase)
│   ├── features.py          # Step 4: spectrum → ML features (training + app + Colab එකම code)
│   ├── prediction.py        # Step 4: PredictionService – models load කරලා SOH/SOC/RUL
│   ├── health.py            # Step 6: SOH → Good / Ageing / Replace + සරල පැහැදිලි කිරීම
│   ├── report.py            # Step 6: PDF battery health report (reportlab + matplotlib)
│   └── samples.py           # Step 4: spectrum CSV files read/write
├── tests/test_milestone1.py # Step 1 tests
├── tests/test_analysis.py   # Step 2 tests
├── tests/test_storage.py    # Step 3 tests
├── tests/test_ml_features.py, tests/test_prediction.py   # Step 4 tests
├── tests/test_ui.py         # Step 5 tests (pytest-qt)
├── tests/test_dashboard.py, tests/test_report.py   # Step 6 tests
├── tests/conftest.py        # tests වලට වෙනම temporary database එකක්
└── esp32_firmware/eis_sim_sender/eis_sim_sender.ino
```

## 1. Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. ESP32 නැතිව test කරන්න (Simulator)
```
python main.py --simulate
python main.py --simulate --bad-line     # garbage line එකක් skip වෙනවද බලන්න
```

## 3. Unit tests
```
pip install -r requirements-dev.txt      # pytest + pytest-qt
python -m pytest -q
```
UI tests windows open කරන්නේ නැතුව memory එකේ run වෙනවා (`QT_QPA_PLATFORM=offscreen`, `tests/conftest.py`).

## Step 2 – EIS analysis
Measurement එක ඉවර වුණාම `main.py` ස්වයංක්‍රීයව analysis එක print කරනවා.
```
python main.py --simulate                                  # 5 points (ESP32 frequencies)
python main.py --simulate --sim-points 25 --plot eis.png   # 25 points + Nyquist/Bode image
python main.py --simulate --sim-points 25 --show            # image එක save කරලා open කරනවා
python main.py --simulate --sim-points 30 --sim-cpe-n 0.85 --sim-warburg 0.01 --plot eis.png
python main.py --simulate --model randles_cpe --json result.json
```

| Option | තේරුම |
|---|---|
| `--model auto` (default) | සියලු circuit models fit කරලා AICc අනුව හොඳම එක තෝරනවා |
| `--model randles` ... | එක model එකක් පමණක් fit කරන්න (`--help` බලන්න) |
| `--plot FILE.png` | Nyquist + Bode graph එක save කරනවා |
| `--show` | Graph එක save කරලා (default `eis.png`) Photos app එකේ open කරනවා |
| `--json FILE.json` | සම්පූර්ණ analysis එක JSON එකක් ලෙස (Step 3 database එකට මේ format එකම) |
| `--sim-points N` | Simulator: 1000 Hz → 0.1 Hz දක්වා frequencies N ගණනක් |
| `--sim-cpe-n`, `--sim-warburg`, `--sim-noise` | Simulator battery එකේ හැසිරීම වෙනස් කරන්න |

**Analysis එකේ කොටස්:**
1. **Spectrum** – invalid points අයින් කරනවා, එකම frequency එක දෙපාරක් ආවොත් average කරනවා, high → low frequency අනුව sort කරනවා.
2. **Nyquist / Bode data** – `analysis.nyquist()`, `analysis.bode()` (Step 5 UI graphs වලට).
3. **Features (model-free)** – Rs, Rct, peak frequency, tau, |Z| stats, min phase.
4. **Circuit fitting** – `scipy.optimize.least_squares`, modulus-weighted, parameter ± error සමඟ.

| Model | Circuit | කවදාද |
|---|---|---|
| `randles` | Rs + (Rct ‖ Cdl) | සරල semicircle |
| `randles_cpe` | Rs + (Rct ‖ CPE) | "depressed" semicircle (සැබෑ cells) |
| `randles_cpe_w` | Rs + (CPE ‖ (Rct + W)) | Low frequency diffusion tail (45°) |
| `*_l` | ඉහත + series L | High frequency එකේ inductive (cables) |

**Step 3 / 4 සඳහා:** `analysis.to_dict()` → database එකට save කරන format එක,
`analysis.ml_features()` → ML model එකට දෙන features (keys model එක අනුව වෙනස් වෙන්නේ නැහැ).

**සීමාවන්:** Rct නිවැරදිව ලැබෙන්න semicircle එක measure කරන frequency range එක ඇතුළේ තියෙන්න ඕනේ,
ඒ වගේම noise එකට වඩා විශාල වෙන්න ඕනේ. Features කියන්නේ ඉක්මන් estimates; නිවැරදි values ලැබෙන්නේ fit එකෙන්.

## 4. Real ESP32 එකත් එක්ක
1. Arduino IDE වලින් `esp32_firmware/eis_sim_sender/eis_sim_sender.ino` ESP32 එකට upload කරන්න.
2. Serial Monitor / Arduino IDE close කරන්න (COM port එක එකවර එක program එකකට විතරයි).
3. Device Manager එකෙන් COM port එක බලන්න (උදා: COM3).
4. `python main.py --port COM3`

## Protocol
| දිශාව | Message |
|---|---|
| PC → ESP32 | `START_EIS\n` |
| PC → ESP32 | `STOP_EIS\n` (sweep එක අතරමග නවත්තන්න) |
| ESP32 → PC | `{"type":"eis_point", ...}\n` (frequency එකකට එකක්) |
| ESP32 → PC | `{"type":"eis_done","measurement_id":"M001","total_points":5}\n` |
| ESP32 → PC | `{"type":"error","message":"..."}\n` (අවශ්‍ය නම්) |

`eis_done` කියන්නේ document එකේ නොතිබුණු පොඩි එකතු කිරීමක්. Sweep එක ඉවරයි කියලා Backend එකට දැනගන්න ඒක ඕනේ.

## Stop / cancel (Step 1 එකතු කිරීම)
- Terminal එකේ sweep එක අතරතුර `Ctrl+C` → Backend එක `STOP_EIS` යවලා නවතිනවා.
- Code එකෙන්: `run_measurement(..., should_stop=lambda: flag)` → `True` වුණාම
  `MeasurementCancelled` raise වෙනවා (`exc.partial` එකේ ඒ වෙනකම් ලැබුණු points තියෙනවා).
  UI එකේ Stop button එක සම්බන්ධ වෙන්නේ මෙතැනට.
- අලුත් measurement එකක් පටන් ගන්න කලින් පරණ sweep එකේ ඉතුරු lines අයින් කරනවා.
- Firmware එකත් `STOP_EIS` handle කරන නිසා `.ino` එක ආයෙත් upload කරන්න ඕනේ.

## Step 3 – Database (SQLite)
Measurement එකක් ඉවර වුණාම **ස්වයංක්‍රීයව save වෙනවා** (points + analysis).

**Database file එක කොහෙද?** `%LOCALAPPDATA%\EISAnalyzer\eis_database.db`
(උදා: `C:\Users\rasik\AppData\Local\EISAnalyzer\eis_database.db`). `python history.py info` එකෙන් බලන්න.
Install කරපු program එකකට Program Files ඇතුළේ ලියන්න බැරි නිසා data තියන්නේ මෙතැන.

```
python main.py --simulate --battery "Cell A" --note "after 100 cycles"
python main.py --simulate --no-save              # save කරන්නේ නැහැ
python main.py --simulate --db test.db           # වෙනත් database file එකක්

python history.py                                # අන්තිම measurements 20
python history.py show 1                         # #1 එකේ points + analysis
python history.py show 1 --show                  # #1 එකේ graph එක open කරනවා
python history.py export 1 m1.csv                # #1 එකේ points → CSV (Excel)
python history.py export-all all.csv             # සියල්ල එක CSV එකක (ML training table)
python history.py label 1 --soh 93 --cycle 120   # දන්නා SOH/SOC/RUL (ML training සඳහා)
python history.py label 1 --clear
python history.py delete 1
python history.py batteries
python history.py info
```

| Table | තියෙන්නේ |
|---|---|
| `batteries` | Battery නම, chemistry, capacity |
| `measurements` | වෙලාව, battery, voltage, temperature, status, notes, දන්නා SOH/SOC/RUL (`ref_*`) |
| `eis_points` | Frequency, Z_real, Z_imag, \|Z\|, phase (ආපු පිළිවෙලටම) |
| `analysis_results` | Step 2 features, circuit fit, ML features (JSON) |
| `predictions` | Step 4 SOH/SOC/RUL + model version (දැනට හිස්) |

- Measurement එකක් delete කළාම එහි points, analysis, predictions ත් delete වෙනවා.
- Save කිරීම **all-or-nothing**: අතරමග error එකක් ආවොත් භාගයක් save වෙන්නේ නැහැ.
- `schema_version`: app එකේ අලුත් version එකකදී database එක data නැති නොවී upgrade වෙනවා.
- `export-all` CSV එකේ `feat_*` = ML inputs, `ref_*` = ML training answers (Step 4).
- Tests කවදාවත් ඔයාගේ ඇත්ත database එකට ලියන්නේ නැහැ (`tests/conftest.py`).

## Step 4 – ML predictions (SOH / SOC / RUL)
`models/` folder එක තියෙනවා නම් හැම measurement එකකටම predictions **automatically** හැදිලා database එකට save වෙනවා.
```
pip install -r requirements.txt                    # scikit-learn 1.9.1 + joblib අලුතෙන්
python main.py --list-profiles                     # models දන්නා battery වර්ග
python main.py --simulate --sim-spectrum samples/dib_C02_soh95_soc70.csv
                                                   # ඇත්ත 21700 battery spectrum එකක් replay -> [known: ...] එක්ක සසඳන්න
python main.py --simulate --sim-spectrum samples/coin_35C02_cycle26_soh91.csv     # coin cell -> SOH + RUL
python main.py --simulate                          # circuit simulator -> "APPROXIMATE" (training data වලට නොගැලපේ)
python main.py --simulate --profile lgm50_21700_nmc811   # battery වර්ගය ඔයාම තෝරන්න
python main.py --simulate --no-predict
python history.py                                  # list: SOH / SOC / RUL columns (~ = APPROXIMATE)
python history.py show 1                           # saved prediction + battery type
```

**වැඩ කරන විදිහ** (`eis/prediction.py`):
1. Spectrum → features (`eis/features.py` – training එකේ පාවිච්චි කළ **එකම** code එක).
2. **Battery profile:** හැම model එකක්ම train කළේ එක battery වර්ගයකින්. Measurement එකට වඩාත්ම සමාන
   training data තියෙන profile එක auto-select වෙනවා (හෝ `--profile`).
3. ඒ profile එකේ models වලින් SOH / SOC / RUL + "typical error" (leave-one-cell-out MAE).
4. Features training range එකෙන් එළියේ නම් → **APPROXIMATE** (වෙනත් battery වර්ගයක් වෙන්න පුළුවන්).

| Battery profile | Predicts | Typical error (5 ESP32 frequencies, unseen cells) |
|---|---|---|
| `lgm50_21700_nmc811` – 21700 NMC811, 5 Ah | SOH, SOC | SOH ±1.2 %, SOC ±5.5 % |
| `liion_16mohm` – Li-ion ~16 mΩ (8 cells) | SOH, SOC | SOH ±1.7 %, SOC ±9.2 % |
| `coin_lco_45mah` – LiCoO₂ coin cell, 45 mAh | SOH, RUL | SOH ±3.6 %, RUL ±21 cycles |

Auto-select එක battery වර්ගය හරියටම තෝරනවා: 21700 100 %, coin 100 %, 8-cell 94 % (වැරදුණු 6 % ම "APPROXIMATE" ලෙස පෙන්නනවා).

**Hardware requirement (වැදගත්):** SOH prediction එක measurement noise එකට ගොඩක් sensitive.
25 mΩ cell එකක: |Z| noise 1 % → SOH ±2–3 % වෙනස් වෙනවා; noise ≤ 0.2 % (≈ 0.05 mΩ) → SOH ±0.5–0.8 %.
Real ESP32 එකේ 4-wire (Kelvin) connection + sweeps කිහිපයක average එක අවශ්‍යයි (`tests/test_prediction.py::test_hardware_noise_requirement`).
Simulator එකේ default noise 1 % (`--sim-noise 0.002` වලින් හොඳ hardware එකක් simulate කරන්න).

**Models train කිරීම:** [`ml_training/README.md`](ml_training/README.md) (computer එකේ) හෝ
[`colab/README.md`](colab/README.md) (Google Colab notebooks). දෙකම එකම `models/<task>/` bundles හදනවා.

## Step 5 – Desktop UI (PySide6)
```
pip install -r requirements.txt          # PySide6-Essentials + pyqtgraph අලුතෙන්
python app.py
```
- **Source:** *Simulator* (Randles circuit එක, නැත්නම් `samples/` වල ඇත්ත battery spectrum එකක්; points 5 හෝ 25)
  හෝ *ESP32 (USB serial)* – COM port එක තෝරන්න (**↻ Refresh** = ports ආයෙත් හොයනවා).
- **▶ Start (F5)** → points එකින් එක එද්දී Nyquist, Bode (|Z|, phase) සහ table එක live update වෙනවා (අන්තිම point එක තැඹිලි).
- **■ Stop (Esc)** → ESP32 එකට `STOP_EIS` යවනවා; එතෙක් ආපු points තියාගන්නවා.
- Errors (port busy / හම්බෙන්නේ නැහැ / timeout) window එකේ උඩ රතු message එකක් ලෙස – app එක crash වෙන්නේ නැහැ.
- Measurement එක **වෙනම thread එකක** (`ui/worker.py`, QThread) run වෙන නිසා window එක කවදාවත් freeze වෙන්නේ නැහැ.
  Worker එක widgets අල්ලන්නේ නැහැ – Qt signals (`point`, `finished`, `cancelled`, `failed`, `done`) විතරක් යවනවා.
- Impedance ඔක්කොම **mΩ** වලින් (Nyquist axes දෙකම එකම unit එක – semicircle එක හරි හැඩෙන් පේනවා).

## Step 6 – Dashboard + PDF battery report
```
pip install -r requirements.txt          # reportlab අලුතෙන් (PDF)
python app.py
```
**Dashboard page**
- **State of health** ring – ≥ 90 % *Good* (කොළ), 80–90 % *Ageing* (තැඹිලි), < 80 % *Replace* (රතු) + typical error.
- **State of charge** ring, **Remaining useful life** (cycles to 80 %) – ඒ battery වර්ගයට model එකක් නැත්නම් "No model".
- **Battery** card – model එක හඳුනාගත්ත battery වර්ගය, *✓ Matches training data* හෝ *⚠ Approximate*, voltage, temperature.
- Nyquist + Bode – measured points (නිල්), fitted equivalent circuit (තැඹිලි); යටින් circuit analysis සහ points table.
- **Battery** නම දැම්මොත් එකම battery එකේ measurements එකතු වෙලා health history එකක් හැදෙනවා.
- සම්පූර්ණ වුණ හැම measurement එකක්ම analysis + prediction එක්ක **automatically save** වෙනවා (Stop කළ ඒවා save වෙන්නේ නැහැ).
- **⬇ Download PDF report** → *Battery Health Report* (පිටු 2): SOH/SOC/RUL summary සහ සරල අදහස, battery විස්තර,
  Nyquist/Bode graphs, circuit analysis, ඒ battery එකේ SOH history graph එක, measured data, method + disclaimer.
  Default ලෙස *Documents* folder එකට save වෙලා open වෙනවා.

**History page** – save වුණ measurements, battery එකෙන් filter කිරීම, **SOH trend** graph,
*Open in dashboard* (double-click), *PDF report*, *Delete*.

Sidebar එකේ **☀ / ☾** – light / dark theme (ඊළඟ පාරත් මතක තියාගන්නවා).

Command line එකෙනුත් PDF: `python history.py report 3 report.pdf`

## Validation fix (Step 2)
ESP32 එකෙන් `NaN` / `Infinity` values ආවොත් දැන් validation එකේදීම reject වෙනවා (කලින් ඒවා pass වුණා).

## ඊළඟ step
Step 7 – Real ESP32 hardware + Windows installer (.exe).
