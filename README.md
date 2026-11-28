# EIS Backend – Milestone 1

ESP32 → USB Serial (JSON) → Python → Impedance (Z = V / I) → print

## Folder structure
```
eis_milestone1/
├── main.py                  # entry point (CLI)
├── requirements.txt
├── eis/
│   ├── models.py            # Pydantic message validation
│   ├── impedance.py         # Z = V / I  (complex numbers)
│   ├── sources.py           # RealSerialSource + SimulatedESP32 (same interface)
│   └── acquisition.py       # run_measurement(): START_EIS -> collect -> eis_done
├── tests/test_milestone1.py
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

## ඊළඟ milestone
`run_measurement(..., on_point=...)` callback එකේ `signals.new_eis_point.emit(point)` දාලා,
එය QThread එකක ධාවනය කරලා PySide6 live Nyquist graph එකට සම්බන්ධ කරමු.
