"""Data sources with the SAME interface, so the rest of the code does not care
whether data comes from a real ESP32 or from a simulator.

    write_line(text)  -> send a command to the device
    read_line()       -> next text line, or None on timeout
    clear_input()     -> throw away lines that were received but not read yet
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import deque
from typing import Deque, Optional, Sequence, Tuple

import numpy as np


class RealSerialSource:
    """ESP32 connected through a COM port (PySerial)."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = None

    def __enter__(self) -> "RealSerialSource":
        import serial  # imported here so simulate mode works without a port

        # serial_for_url accepts 'COM3' and also test URLs such as 'loop://'
        self._ser = serial.serial_for_url(self.port, baudrate=self.baudrate, timeout=self.timeout)
        self._ser.reset_input_buffer()  # drop boot-log garbage
        return self

    def __exit__(self, *exc) -> None:
        if self._ser is not None:
            self._ser.close()

    def write_line(self, text: str) -> None:
        self._ser.write((text + "\n").encode("utf-8"))
        self._ser.flush()

    def clear_input(self) -> None:
        self._ser.reset_input_buffer()

    def read_line(self) -> Optional[str]:
        raw = self._ser.readline()
        if not raw:
            return None
        return raw.decode("utf-8", errors="replace").strip()


class SimulatedESP32:
    """Pretends to be the ESP32. Impedance follows a Randles circuit:
         Z(w) = Rs + 1 / ( Cdl*(j*w)^n + 1/(Rct + Zw) ),   Zw = sigma*(1-j)/sqrt(w)
    With the defaults (n = 1, sigma = 0) this is the plain Randles circuit
         Z(w) = Rs + Rct / (1 + j*w*Rct*Cdl)
    cpe_n < 1 gives a depressed semicircle (Cdl then acts as the CPE "Q");
    sigma > 0 adds a Warburg diffusion tail at low frequency.
    spectrum=(frequencies, z) replays a REAL measured battery instead of the circuit
    (values between measured frequencies are interpolated) - see samples/.
    V is produced as V = Z * I so the backend can recover Z = V / I.
    """

    def __init__(
        self,
        frequencies: Sequence[float] = (1000, 500, 100, 10, 1),
        rs: float = 0.025,
        rct: float = 0.080,
        cdl: float = 0.0199,        # -> peak at ~100 Hz, tau ~ 1.6 ms
        cpe_n: float = 1.0,         # 1.0 = ideal capacitor
        sigma: float = 0.0,         # Warburg coefficient, 0 = no diffusion tail
        i_amp: float = 0.1,
        noise: float = 0.01,        # 1 % relative noise
        delay_s: float = 0.15,      # pause between points, like a real sweep
        inject_bad_line: bool = False,
        seed: Optional[int] = None,
        spectrum: Optional[Tuple[Sequence[float], Sequence[complex]]] = None,
        battery_voltage_v: float = 3.7,
        temperature_c: Optional[float] = 28.5,
    ):
        self.frequencies = list(frequencies)
        self.battery_voltage_v, self.temperature_c = battery_voltage_v, temperature_c
        self._spectrum = None
        if spectrum is not None:
            from .features import interpolate        # same interpolation as the ML features
            f, z = (np.asarray(a) for a in spectrum)
            self._spectrum = (np.asarray(f, float), np.asarray(z, complex), interpolate)
            interpolate(*self._spectrum[:2], self.frequencies)  # ValueError if not covered
        self.rs, self.rct, self.cdl, self.i_amp = rs, rct, cdl, i_amp
        self.cpe_n, self.sigma = cpe_n, sigma
        self.noise = noise
        self.delay_s = delay_s
        self.inject_bad_line = inject_bad_line
        self._rng = random.Random(seed)
        self._queue: Deque[str] = deque()
        self._counter = 0

    def __enter__(self) -> "SimulatedESP32":
        self._queue.append(json.dumps({"type": "status", "message": "ready"}))
        return self

    def __exit__(self, *exc) -> None:
        pass

    def write_line(self, text: str) -> None:
        cmd = text.strip()
        if cmd == "START_EIS":
            self._queue.extend(self._build_sweep())
        elif cmd == "STOP_EIS":  # abort: forget the points that were not sent yet
            self._queue.clear()
            self._queue.append(json.dumps({"type": "status", "message": "stopped"}))

    def clear_input(self) -> None:
        self._queue.clear()

    def read_line(self) -> Optional[str]:
        if self._queue:
            time.sleep(self.delay_s)
            return self._queue.popleft()
        time.sleep(0.05)
        return None

    def impedance(self, frequency_hz: float) -> complex:
        """True (noise-free) impedance of the simulated battery."""
        if self._spectrum is not None:
            f, z, interpolate = self._spectrum
            return complex(interpolate(f, z, [frequency_hz])[0])
        w = 2 * math.pi * frequency_hz
        zw = self.sigma * (1 - 1j) / math.sqrt(w)
        return self.rs + 1 / (self.cdl * (1j * w) ** self.cpe_n + 1 / (self.rct + zw))

    def _build_sweep(self) -> list:
        self._counter += 1
        mid = f"M{self._counter:03d}"
        lines = []
        for i, f in enumerate(self.frequencies):
            z = self.impedance(f)
            z *= 1 + self._rng.gauss(0, self.noise)
            current = complex(self.i_amp, 0)
            voltage = z * current
            lines.append(json.dumps({
                "type": "eis_point",
                "measurement_id": mid,
                "frequency_hz": f,
                "v_real": voltage.real, "v_imag": voltage.imag,
                "i_real": current.real, "i_imag": current.imag,
                "battery_voltage_v": self.battery_voltage_v,
                "temperature_c": self.temperature_c,
            }))
            if self.inject_bad_line and i == 1:
                lines.append("ets Jun  8 2016 00:22:57 <garbage>")
        lines.append(json.dumps(
            {"type": "eis_done", "measurement_id": mid, "total_points": len(self.frequencies)}
        ))
        return lines
