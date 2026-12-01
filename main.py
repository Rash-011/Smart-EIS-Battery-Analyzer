"""ESP32 (or simulator) -> JSON -> Impedance -> EIS analysis -> print -> save.

    python main.py --simulate                 # no hardware needed
    python main.py --simulate --bad-line      # also test garbage handling
    python main.py --port COM3                # real ESP32

Step 2 (analysis) options:
    python main.py --simulate --sim-points 25 --show       # save eis.png and open it
    python main.py --simulate --sim-points 25 --plot eis.png
    python main.py --simulate --sim-points 30 --sim-cpe-n 0.85 --sim-warburg 0.01
    python main.py --simulate --model randles_cpe --json result.json

Step 3 (database) options - every measurement is saved automatically:
    python main.py --simulate --battery "Cell A" --note "after 100 cycles"
    python main.py --simulate --no-save
    python history.py                          # list saved measurements

Step 4 (ML predictions: SOH / SOC / RUL) - done automatically when models/ exists:
    python main.py --simulate --sim-spectrum samples/dib_C02_soh95_soc70.csv
                                  # replay a REAL battery spectrum, compare with its known SOH/SOC
    python main.py --simulate --profile lgm50_21700_nmc811    # force a battery type
    python main.py --simulate --no-predict

Press Ctrl+C during a sweep to stop it (sends STOP_EIS to the device).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sqlite3
import sys
from typing import Optional

from eis.acquisition import MeasurementCancelled, MeasurementError, run_measurement
from eis.analysis import AnalysisError, AnalysisResult, analyze_measurement
from eis.circuits import MODELS
from eis.plotting import open_file
from eis.storage import DatabaseError, EISDatabase, utc_now
from eis.impedance import ImpedancePoint
from eis.prediction import PredictionReport, PredictionService
from eis.samples import SampleSpectrum, load_spectrum_csv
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


def _fmt_value(value: float, unit: str) -> str:
    return f"{value:.0f} {unit}" if unit == "cycles" else f"{value:.1f} {unit}"


KNOWN_KEYS = {"soh_percent": "soh_percent", "soc_percent": "soc_percent", "rul_cycles": "rul_cycles"}


def print_predictions(report: PredictionReport, sample: Optional[SampleSpectrum] = None) -> None:
    print("\n=== ML predictions ===")
    if report.profile_id is None:
        print("  (no prediction)")
    else:
        how = "auto-selected" if report.auto_selected else "chosen by you"
        print(f"Battery type: {report.profile_name}   [{how}]")
        for target, label in (("soh_percent", "State of health"), ("soc_percent", "State of charge"),
                              ("rul_cycles", "Remaining useful life")):
            p = report.predictions.get(target)
            if p is None:
                why = report.unavailable.get(target, "no model for this battery type")
                print(f"  {label:<23} {'-':>10}   {why}")
                continue
            err = f"typical error +/- {_fmt_value(p.expected_error, p.unit)}" \
                if p.expected_error is not None else ""
            line = f"  {label:<23} {_fmt_value(p.value, p.unit):>10}   {err}"
            if not p.reliable:
                line += "   (APPROXIMATE)"
            known = sample.number(KNOWN_KEYS[target]) if sample else None
            if known is not None:
                line += f"   [known: {_fmt_value(known, p.unit)}]"
            print(line)
    for w in report.warnings:
        if not w.startswith("no model for"):          # already shown in the table above
            print(f"  WARNING: {w}")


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
    db = ap.add_argument_group("database options")
    db.add_argument("--db", metavar="FILE.db",
                    help="database file (default: %%LOCALAPPDATA%%\\EISAnalyzer\\eis_database.db)")
    db.add_argument("--no-save", action="store_true", help="do not save this measurement")
    db.add_argument("--battery", metavar="NAME", help="battery name (created if new)")
    db.add_argument("--note", metavar="TEXT", help="note to save with the measurement")
    ml = ap.add_argument_group("prediction options (Step 4)")
    ml.add_argument("--no-predict", action="store_true", help="do not run the ML models")
    ml.add_argument("--profile", default="auto", metavar="ID",
                    help="battery type for the models: auto (default = most similar "
                         "training data) or a profile id (run with --list-profiles)")
    ml.add_argument("--list-profiles", action="store_true",
                    help="show the battery types the installed models know, then exit")
    ml.add_argument("--models", metavar="DIR",
                    help="model folder (default: models/ or %%EIS_MODELS_DIR%%)")
    sim = ap.add_argument_group("simulator options")
    sim.add_argument("--sim-points", type=int, metavar="N",
                     help="N log-spaced frequencies 1000 Hz -> 0.1 Hz (default: 5 points 1000 -> 1 Hz)")
    sim.add_argument("--sim-cpe-n", type=float, default=1.0, metavar="N",
                     help="CPE exponent of the simulated battery (1.0 = ideal capacitor)")
    sim.add_argument("--sim-warburg", type=float, default=0.0, metavar="SIGMA",
                     help="Warburg coefficient (adds a diffusion tail, e.g. 0.01)")
    sim.add_argument("--sim-noise", type=float, default=0.01, metavar="FRAC",
                     help="relative noise (default 0.01 = 1 %%)")
    sim.add_argument("--sim-spectrum", metavar="FILE.csv",
                     help="replay a REAL battery spectrum (see samples/) instead of the circuit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):  # never crash on unprintable characters
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s: %(message)s")

    # Load the model cards BEFORE measuring, so a wrong --profile is reported at once.
    service = None
    if not args.no_predict or args.list_profiles:
        service = PredictionService(args.models)
        profiles = service.profiles()
        if args.list_profiles:
            print(f"Models in {service.models_dir}:")
            for pid, p in profiles.items():
                targets = ", ".join(t.split("_")[0].upper() for t in p["targets"])
                print(f"  {pid:<22} {p['name']}   ({targets})")
            for err in service.load_errors:
                print(f"  WARNING: {err}")
            return 0 if profiles else 1
        if args.profile != "auto" and args.profile not in profiles:
            ap.error(f"unknown --profile '{args.profile}'. Choose auto or one of: "
                     f"{', '.join(profiles) or '(no models found)'}")

    sample = None
    if args.sim_spectrum:
        if not args.simulate:
            ap.error("--sim-spectrum needs --simulate")
        try:
            sample = load_spectrum_csv(args.sim_spectrum)
        except (OSError, ValueError) as exc:
            ap.error(f"cannot read {args.sim_spectrum}: {exc}")

    if args.simulate:
        sim_kwargs = dict(inject_bad_line=args.bad_line, cpe_n=args.sim_cpe_n,
                          sigma=args.sim_warburg, noise=args.sim_noise)
        if args.sim_points:
            if args.sim_points < 2:
                ap.error("--sim-points must be at least 2")
            n = args.sim_points
            sim_kwargs["frequencies"] = [round(1000 * 10 ** (-4 * i / (n - 1)), 4) for i in range(n)]
        if sample is not None:
            sim_kwargs.update(spectrum=(sample.frequency_hz, sample.z),
                              temperature_c=sample.number("temperature_c"))
        try:
            source = SimulatedESP32(**sim_kwargs)
        except ValueError as exc:
            ap.error(f"--sim-spectrum does not cover the simulated frequencies: {exc}")
        print("Using SIMULATED ESP32")
        if sample is not None:
            print(f"Replaying a real spectrum: {sample.info.get('battery', args.sim_spectrum)}, "
                  f"cell {sample.info.get('cell', '?')}")
    else:
        source = RealSerialSource(args.port, args.baud)
        print(f"Opening {args.port} @ {args.baud} baud")

    try:
        with source:
            print("Sending START_EIS ...  (Ctrl+C to stop)\n")
            print(HEADER)
            print("-" * len(HEADER))
            started_at = utc_now()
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

    exit_code = 0
    analysis = None
    if not args.no_analysis:
        try:
            analysis = analyze_measurement(result, model=args.model)
            print_analysis(analysis)
        except AnalysisError as exc:
            print(f"\nAnalysis not possible: {exc}", file=sys.stderr)
            exit_code = 3

    report = None
    if service is not None:
        report = service.predict_measurement(result, profile=args.profile)
        print_predictions(report, sample)

    # Save first, so the measurement is kept even if plotting fails later.
    if not args.no_save:
        try:
            database = EISDatabase(args.db)
            battery_id = database.get_or_create_battery(args.battery) if args.battery else None
            source_label = "simulator" if args.simulate else args.port
            mid = database.save_measurement(result, analysis, battery_id=battery_id,
                                            source=source_label, notes=args.note,
                                            measured_at=started_at)
            if report is not None and report.predictions:
                database.save_prediction(
                    mid, model_name=report.profile_id, model_version=report.model_version,
                    soh_percent=report.soh.value if report.soh else None,
                    soc_percent=report.soc.value if report.soc else None,
                    rul_cycles=report.rul.value if report.rul else None,
                    details=report.to_dict())
            print(f"\nSaved as measurement #{mid} in {database.path}")
        except (DatabaseError, sqlite3.Error, OSError, ValueError) as exc:
            print(f"\nCould not save to the database: {exc}", file=sys.stderr)
            exit_code = exit_code or 4

    if args.json:
        data = analysis.to_dict() if analysis is not None else {}
        if report is not None:
            data["predictions"] = report.to_dict()
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        print(f"Saved analysis to {args.json}")

    if analysis is None:
        return exit_code

    plot_path = args.plot or ("eis.png" if args.show else None)
    if plot_path:
        try:
            from eis.plotting import save_plot
            save_plot(analysis, plot_path)
            print(f"Saved plot to {os.path.abspath(plot_path)}")
            if args.show:
                open_file(plot_path)
        except ImportError:
            print("Plot skipped: install matplotlib (pip install matplotlib)", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
