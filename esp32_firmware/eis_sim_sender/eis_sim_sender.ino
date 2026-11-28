// ESP32 test sketch: answers "START_EIS" with a simulated EIS sweep (Randles circuit).
// Lets you test the whole USB-serial -> Python path BEFORE the real measurement
// circuit exists. Replace the "simulated" block in runSweep() with real ADC /
// calibrated measurements later; the JSON format must stay the same.
//
// Board: ESP32 Dev Module | Serial Monitor/Python baud: 115200 | line ending: newline

#include <complex>

const float FREQS[] = {1000, 500, 100, 10, 1};
const int N_POINTS = sizeof(FREQS) / sizeof(FREQS[0]);

// --- simulated battery (Randles) ---
const float RS = 0.025f, RCT = 0.080f, CDL = 0.0199f;
const float I_AMP = 0.1f;

int sweepCounter = 0;

void sendStatus(const char* msg) {
  Serial.print("{\"type\":\"status\",\"message\":\"");
  Serial.print(msg);
  Serial.println("\"}");
}

// Returns true if the PC sent STOP_EIS while a sweep is running.
bool stopRequested() {
  if (!Serial.available()) return false;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  return cmd == "STOP_EIS";
}

void runSweep() {
  sweepCounter++;
  char mid[8];
  snprintf(mid, sizeof(mid), "M%03d", sweepCounter);

  for (int i = 0; i < N_POINTS; i++) {
    if (stopRequested()) {          // PC pressed Stop -> abort, no eis_done
      sendStatus("stopped");
      return;
    }
    // ---- simulated measurement (replace with real V / I measurement) ----
    float w = 2.0f * PI * FREQS[i];
    std::complex<float> z = RS + RCT / (std::complex<float>(1.0f, w * RCT * CDL));
    std::complex<float> current(I_AMP, 0.0f);
    std::complex<float> voltage = z * current;
    float batteryV = 3.7f, tempC = 28.5f;
    // ---------------------------------------------------------------------

    char buf[320];
    snprintf(buf, sizeof(buf),
      "{\"type\":\"eis_point\",\"measurement_id\":\"%s\",\"frequency_hz\":%.1f,"
      "\"v_real\":%.8f,\"v_imag\":%.8f,\"i_real\":%.8f,\"i_imag\":%.8f,"
      "\"battery_voltage_v\":%.2f,\"temperature_c\":%.1f}",
      mid, FREQS[i], voltage.real(), voltage.imag(), current.real(), current.imag(),
      batteryV, tempC);
    Serial.println(buf);   // println adds the newline the backend relies on
    delay(200);
  }

  char done[96];
  snprintf(done, sizeof(done),
    "{\"type\":\"eis_done\",\"measurement_id\":\"%s\",\"total_points\":%d}", mid, N_POINTS);
  Serial.println(done);
}

void setup() {
  Serial.begin(115200);
  delay(500);
  sendStatus("ready");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "START_EIS") runSweep();
    else if (cmd == "STOP_EIS") sendStatus("idle");   // nothing running
    else sendStatus("unknown command");
  }
}
