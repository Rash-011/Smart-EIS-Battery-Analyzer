# EIS Analyzer – Backend (Step 1 + 2 + 3)

ESP32 → USB Serial (JSON) → Python → Impedance (Z = V / I) → EIS analysis → SQLite database

## Folder structure
```
eis_milestone1/
├── main.py                  # measure + analyse + save (CLI)
├── history.py               # Step 3: saved measurements බලන්න / export / delete
├── requirements.txt
├── eis/
│   ├── models.py            # Pydantic message validation
│   ├── impedance.py         # Z = V / I  (complex numbers)
│   ├── sources.py           # RealSerialSource + SimulatedESP32 (same interface)
│   ├── acquisition.py       # run_measurement(): START_EIS -> collect -> eis_done
│   ├── circuits.py          # Step 2: equivalent circuit models (Randles, CPE, Warburg, L)
│   ├── analysis.py          # Step 2: spectrum, features, circuit fitting, AnalysisResult
│   ├── plotting.py          # Step 2: Nyquist + Bode PNG (matplotlib)
│   └── storage.py           # Step 3: SQLite database (EISDatabase)
├── tests/test_milestone1.py # Step 1 tests
├── tests/test_analysis.py   # Step 2 tests
├── tests/test_storage.py    # Step 3 tests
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
pip install pytest
python -m pytest -q
```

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

## Validation fix (Step 2)
ESP32 එකෙන් `NaN` / `Infinity` values ආවොත් දැන් validation එකේදීම reject වෙනවා (කලින් ඒවා pass වුණා).

## ඊළඟ step
Step 4 – ML prediction service: features → SOH / SOC / RUL, predictions database එකට save කිරීම.
