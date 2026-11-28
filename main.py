"""Milestone 1: ESP32 (or simulator) -> JSON -> Impedance -> print.

    python main.py --simulate                 # no hardware needed
    python main.py --simulate --bad-line      # also test garbage handling
    python main.py --port COM3                # real ESP32

Press Ctrl+C during a sweep to stop it (sends STOP_EIS to the device).
"""
from __future__ import annotations

import argparse
import logging
import sys

from eis.acquisition import MeasurementCancelled, MeasurementError, run_measurement
from eis.impedance import ImpedancePoint
from eis.sources import RealSerialSource, SimulatedESP32

HEADER = f"{'Freq(Hz)':>10} {'Z_real(ohm)':>13} {'Z_imag(ohm)':>13} {'|Z|(ohm)':>11} {'Phase(deg)':>11}"


def print_point(p: ImpedancePoint) -> None:
    print(f"{p.frequency_hz:>10g} {p.z_real:>13.6f} {p.z_imag:>13.6f} "
          f"{p.magnitude:>11.6f} {p.phase_deg:>11.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", default="COM3", help="serial port (default COM3)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--simulate", action="store_true", help="use simulated ESP32")
    ap.add_argument("--bad-line", action="store_true", help="simulator injects a garbage line")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for eis_done")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s: %(message)s")

    if args.simulate:
        source = SimulatedESP32(inject_bad_line=args.bad_line)
        print("Using SIMULATED ESP32")
    else:
        source = RealSerialSource(args.port, args.baud)
        print(f"Opening {args.port} @ {args.baud} baud")

    try:
        with source:
            print("Sending START_EIS ...  (Ctrl+C to stop)\n")
            print(HEADER)
            print("-" * len(HEADER))
            try:
                result = run_measurement(source, timeout_s=args.timeout, on_point=print_point)
            except KeyboardInterrupt:
                # Ctrl+C: tell the ESP32 to abort instead of just dying.
                source.write_line("STOP_EIS")
                print("\nStopped by user (STOP_EIS sent).", file=sys.stderr)
                return 130
    except MeasurementCancelled as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 130
    except MeasurementError as exc:
        print(f"\nMeasurement failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # e.g. port busy / not found
        print(f"\nCould not talk to the device: {exc}", file=sys.stderr)
        return 2

    print(f"\nMeasurement {result.measurement_id} complete: {len(result.points)} points, "
          f"{result.skipped_lines} skipped line(s), "
          f"battery {result.battery_voltage_v} V, temperature {result.temperature_c} C")
    return 0


if __name__ == "__main__":
    sys.exit(main())
