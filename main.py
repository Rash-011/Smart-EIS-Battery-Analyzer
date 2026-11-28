"""ESP32 (or simulator) -> JSON -> Impedance -> EIS analysis -> print.

    python main.py --simulate                 # no hardware needed
    python main.py --simulate --bad-line      # also test garbage handling
    python main.py --port COM3                # real ESP32

Step 2 (analysis) options:
    python main.py --simulate --sim-points 25 --show       # save eis.png and open it
    python main.py --simulate --sim-points 25 --plot eis.png
    python main.py --simulate --sim-points 30 --sim-cpe-n 0.85 --sim-warburg 0.01
    python main.py --simulate --model randles_cpe --json result.json

Press Ctrl+C during a sweep to stop it (sends STOP_EIS to the device).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys

from eis.acquisition import MeasurementCancelled, MeasurementError, run_measurement
from eis.analysis import AnalysisError, AnalysisResult, analyze_measurement
from eis.circuits import MODELS
from eis.impedance import ImpedancePoint
from eis.sources import RealSerialSource, SimulatedESP32

HEADER = f"{'Freq(Hz)':>10} {'Z_real(ohm)':>13} {'Z_imag(ohm)':>13} {'|Z|(ohm)':>11} {'Phase(deg)':>11}"


def print_point(p: ImpedancePoint) -> None:
    print(f"{p.frequency_hz:>10g} {p.z_real:>13.6f} {p.z_imag:>13.6f} "
          f"{p.magnitude:>11.6f} {p.phase_deg:>11.3f}")


FEATURE_LABELS = [
    ("rs_estimate_ohm", "Rs estimate", "ohm"),
    ("rct_estimate_ohm", "Rct estimate", "ohm"),
    ("peak_frequency_hz", "Peak frequency", "Hz"),
    ("peak_neg_zimag_ohm", "Peak -Z_imag", "ohm"),
    ("tau_estimate_s", "Tau estimate", "s"),
    ("z_real_low_freq_ohm", "Z_real @ lowest f", "ohm"),
    ("mean_impedance_ohm", "Mean |Z|", "ohm"),
    ("max_impedance_ohm", "Max |Z|", "ohm"),
    ("min_phase_deg", "Min phase", "deg"),
]


def print_analysis(a: AnalysisResult) -> None:
    print("\n=== EIS analysis ===")
    print("Features (model-free estimates):")
    for key, label, unit in FEATURE_LABELS:
        print(f"  {label:<20} {a.features[key]:>12.6g} {unit}")

    if a.fit is None:
        print("\nCircuit fit: not done")
    else:
        f = a.fit
        print(f"\nEquivalent circuit fit: {f.model}   [{f.description}]")
        for name, value in f.params.items():
            sd = f.std_errors[name]
            sd_txt = f"+/- {sd:.3g}" if math.isfinite(sd) else ""
            print(f"  {name:<6} = {value:>12.6g} {sd_txt:<14} {f.units[name]}")
        print(f"  fit error = {f.rel_error_pct:.2f} %    tau = {f.tau_s * 1000:.4g} ms")
        if len(a.candidate_fits) > 1:
            ranking = sorted(a.candidate_fits.values(), key=lambda r: r.aicc)
            print("  models tried (best first): " + ", ".join(
                f"{r.model} ({r.rel_error_pct:.2f} %)" for r in ranking))

    for note in a.notes:
        print(f"  note: {note}")
    for warn in a.warnings:
        print(f"  WARNING: {warn}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", default="COM3", help="serial port (default COM3)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--simulate", action="store_true", help="use simulated ESP32")
    ap.add_argument("--bad-line", action="store_true", help="simulator injects a garbage line")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for eis_done")
    ap.add_argument("--model", default="auto", choices=["auto", *MODELS],
                    help="equivalent circuit to fit (default: auto = best by AICc)")
    ap.add_argument("--plot", metavar="FILE.png", help="save Nyquist + Bode plot")
    ap.add_argument("--show", action="store_true",
                    help="open the plot after saving it (uses eis.png if --plot is not given)")
    ap.add_argument("--json", metavar="FILE.json", help="save the full analysis as JSON")
    ap.add_argument("--no-analysis", action="store_true", help="only print the raw points")
    sim = ap.add_argument_group("simulator options")
    sim.add_argument("--sim-points", type=int, metavar="N",
                     help="N log-spaced frequencies 1000 Hz -> 0.1 Hz (default: 5 points 1000 -> 1 Hz)")
    sim.add_argument("--sim-cpe-n", type=float, default=1.0, metavar="N",
                     help="CPE exponent of the simulated battery (1.0 = ideal capacitor)")
    sim.add_argument("--sim-warburg", type=float, default=0.0, metavar="SIGMA",
                     help="Warburg coefficient (adds a diffusion tail, e.g. 0.01)")
    sim.add_argument("--sim-noise", type=float, default=0.01, metavar="FRAC",
                     help="relative noise (default 0.01 = 1 %%)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s: %(message)s")

    if args.simulate:
        sim_kwargs = dict(inject_bad_line=args.bad_line, cpe_n=args.sim_cpe_n,
                          sigma=args.sim_warburg, noise=args.sim_noise)
        if args.sim_points:
            if args.sim_points < 2:
                ap.error("--sim-points must be at least 2")
            n = args.sim_points
            sim_kwargs["frequencies"] = [round(1000 * 10 ** (-4 * i / (n - 1)), 4) for i in range(n)]
        source = SimulatedESP32(**sim_kwargs)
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

    if args.no_analysis:
        return 0
    try:
        analysis = analyze_measurement(result, model=args.model)
    except AnalysisError as exc:
        print(f"\nAnalysis not possible: {exc}", file=sys.stderr)
        return 3
    print_analysis(analysis)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(analysis.to_dict(), fh, indent=2)
        print(f"\nSaved analysis to {args.json}")
    plot_path = args.plot or ("eis.png" if args.show else None)
    if plot_path:
        try:
            from eis.plotting import save_plot
            save_plot(analysis, plot_path)
            print(f"Saved plot to {os.path.abspath(plot_path)}")
        except ImportError:
            print("Plot skipped: install matplotlib (pip install matplotlib)", file=sys.stderr)
            return 0
        if args.show:
            open_file(plot_path)
    return 0


def open_file(path: str) -> None:
    """Open a file with the computer's default program (e.g. Photos on Windows)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError as exc:
        print(f"Could not open {path} automatically ({exc}); open it yourself.",
              file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
