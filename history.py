"""Look at the measurements saved in the database (Step 3).

    python history.py                         # last 20 measurements
    python history.py list --battery "Cell A" --limit 50
    python history.py show 3                  # points + saved analysis of measurement #3
    python history.py show 3 --show           # ... and open its Nyquist/Bode plot
    python history.py export 3 m3.csv         # points of #3 -> CSV (Excel)
    python history.py export-all all.csv      # one row per measurement (ML training table)
    python history.py report 3 report.pdf     # PDF battery health report of #3
    python history.py label 3 --soh 92.5      # store a KNOWN SOH/SOC/RUL for ML training
    python history.py label 3 --clear         # remove the known values again
    python history.py delete 3
    python history.py batteries
    python history.py info                    # where is the database?

Add --db FILE.db to use another database file.
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys

from eis.storage import DatabaseError, EISDatabase, StoredMeasurement, to_local_time


def use_safe_output() -> None:
    """Never crash on characters the Windows console code page cannot show
    (Sinhala notes, Ohm signs ...): print '?' for them instead."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def milli(value):
    return None if value is None else value * 1000


def fmt(value, spec: str = ".4g", empty: str = "-") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return empty
    return format(value, spec)


def predicted(row, key: str, spec: str) -> str:
    """Latest predicted value; '~' in front when it was marked APPROXIMATE."""
    value = getattr(row, key)
    if value is None:
        return "-"
    return ("~" if key in row.approximate else "") + format(value, spec)


def cmd_list(db: EISDatabase, args) -> int:
    battery_id = None
    if args.battery:
        b = db.get_battery(args.battery)
        if b is None:
            print(f"No battery called {args.battery!r}")
            return 1
        battery_id = b.id
    rows = db.list_measurements(battery_id=battery_id, limit=args.limit)
    total = db.count_measurements(battery_id)
    if not rows:
        print("No measurements saved yet. Run:  python main.py --simulate")
        return 0
    head = (f"{'#':>4}  {'Date / time':<19}  {'Battery':<10} {'Pts':>3}  "
            f"{'Model':<15} {'Err %':>6} {'Rs mOhm':>8} {'Rct mOhm':>8} {'Temp C':>6}  "
            f"{'SOH %':>6} {'SOC %':>6} {'RUL':>5}  Status")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r.id:>4}  {to_local_time(r.measured_at):<19}  {(r.battery_name or '-')[:10]:<10} "
              f"{r.n_points:>3}  "
              f"{(r.model or '-')[:15]:<15} {fmt(r.rel_error_pct, '.2f'):>6} "
              f"{fmt(milli(r.fit_rs_ohm), '.2f'):>8} "
              f"{fmt(milli(r.fit_rct_ohm), '.2f'):>8} "
              f"{fmt(r.temperature_c, '.1f'):>6}  "
              f"{predicted(r, 'soh_percent', '.1f'):>6} {predicted(r, 'soc_percent', '.1f'):>6} "
              f"{predicted(r, 'rul_cycles', '.0f'):>5}  {r.status}")
    if any(r.approximate for r in rows):
        print("\n~ = approximate: the battery does not look like the model's training data")
    print(f"\nShowing {len(rows)} of {total} measurement(s).  Details:  python history.py show <#>")
    return 0


def print_measurement(m: StoredMeasurement) -> None:
    print(f"Measurement #{m.id}  (device id {m.device_measurement_id or '-'})")
    print(f"  Time         : {to_local_time(m.measured_at)}")
    print(f"  Battery      : {m.battery_name or '-'}")
    print(f"  Source       : {m.source or '-'}      Status: {m.status}")
    print(f"  Voltage      : {fmt(m.battery_voltage_v)} V      Temperature: {fmt(m.temperature_c)} C")
    print(f"  Points       : {len(m.points)}  ({m.skipped_lines} skipped line(s))")
    if m.notes:
        print(f"  Notes        : {m.notes}")
    ref = {k: v for k, v in m.reference.items() if v is not None}
    if ref:
        print("  Reference    : " + ", ".join(f"{k} = {v}" for k, v in ref.items()))

    print(f"\n{'Freq(Hz)':>10} {'Z_real(ohm)':>13} {'Z_imag(ohm)':>13} {'|Z|(ohm)':>11} {'Phase(deg)':>11}")
    for p in m.points:
        print(f"{p.frequency_hz:>10g} {p.z_real:>13.6f} {p.z_imag:>13.6f} "
              f"{p.magnitude:>11.6f} {p.phase_deg:>11.3f}")

    a = m.analysis
    if a is None:
        print("\nNo analysis saved.")
    else:
        print(f"\nSaved analysis (app {a['app_version']}, {to_local_time(a['created_at'])}):")
        f = a["features"]
        print(f"  Rs estimate {fmt(f.get('rs_estimate_ohm'))} ohm, Rct estimate "
              f"{fmt(f.get('rct_estimate_ohm'))} ohm, peak {fmt(f.get('peak_frequency_hz'))} Hz")
        fit = a["fit"]
        if fit:
            print(f"  Fit: {fit['model']}  [{fit['description']}]   error {fmt(fit['rel_error_pct'], '.2f')} %")
            for name, value in fit["params"].items():
                sd = fit["std_errors"].get(name)
                print(f"    {name:<6} = {fmt(value, '.6g'):>12} +/- {fmt(sd, '.3g'):<10} {fit['units'][name]}")
        for w in a["warnings"]:
            print(f"  WARNING: {w}")

    for p in m.predictions:
        print(f"\nPrediction ({p['model_name']} {p['model_version']}): SOH {fmt(p['soh_percent'])} %, "
              f"SOC {fmt(p['soc_percent'])} %, RUL {fmt(p['rul_cycles'])} cycles")
        details = p.get("details") or {}
        if details.get("profile_name"):
            print(f"  battery type: {details['profile_name']}")
        approx = [d.get("label", k) for k, d in (details.get("predictions") or {}).items()
                  if not d.get("reliable", True)]
        if approx:
            print(f"  APPROXIMATE (battery outside the training data): {', '.join(approx)}")


def cmd_show(db: EISDatabase, args) -> int:
    m = db.get_measurement(args.id)
    if m is None:
        print(f"Measurement #{args.id} not found")
        return 1
    print_measurement(m)
    if args.plot or args.show:
        from eis.analysis import AnalysisError, analyze_measurement
        from eis.plotting import open_file, save_plot
        path = args.plot or f"measurement_{m.id}.png"
        try:
            analysis = analyze_measurement(m.to_measurement_result(),
                                           model=(m.analysis or {}).get("model") or "auto")
            save_plot(analysis, path)
        except AnalysisError as exc:
            print(f"\nCannot plot: {exc}")
            return 1
        except ImportError:
            print("\nPlot skipped: install matplotlib")
            return 1
        print(f"\nSaved plot to {path}")
        if args.show:
            open_file(path)
    return 0


def cmd_export(db: EISDatabase, args) -> int:
    try:
        db.export_measurement_csv(args.id, args.file)
    except KeyError:
        print(f"Measurement #{args.id} not found")
        return 1
    print(f"Exported measurement #{args.id} to {args.file}")
    return 0


def cmd_report(db: EISDatabase, args) -> int:
    from eis.report import ReportError, create_report
    path = args.file or f"battery_report_{args.id}.pdf"
    try:
        create_report(db, args.id, path)
    except ReportError as exc:
        print(exc)
        return 1
    print(f"Saved PDF report of measurement #{args.id} to {os.path.abspath(path)}")
    if args.open:
        from eis.plotting import open_file
        open_file(path)
    return 0


def cmd_export_all(db: EISDatabase, args) -> int:
    battery_id = None
    if args.battery:
        b = db.get_battery(args.battery)
        if b is None:
            print(f"No battery called {args.battery!r}")
            return 1
        battery_id = b.id
    n = db.export_summary_csv(args.file, battery_id)
    print(f"Exported {n} measurement(s) to {args.file}")
    return 0


def cmd_label(db: EISDatabase, args) -> int:
    try:
        if args.clear:
            db.clear_reference_values(args.id)
            print(f"Removed reference values of measurement #{args.id}")
            return 0
        if all(v is None for v in (args.soh, args.soc, args.rul, args.cycle)):
            print("Give at least one of --soh, --soc, --rul, --cycle (or --clear)")
            return 1
        db.set_reference_values(args.id, soh_percent=args.soh, soc_percent=args.soc,
                                rul_cycles=args.rul, cycle_count=args.cycle)
    except KeyError:
        print(f"Measurement #{args.id} not found")
        return 1
    except ValueError as exc:
        print(f"Not saved: {exc}")
        return 1
    print(f"Saved reference values for measurement #{args.id}")
    return 0


def cmd_delete(db: EISDatabase, args) -> int:
    m = db.get_measurement(args.id)
    if m is None:
        print(f"Measurement #{args.id} not found")
        return 1
    if not args.yes:
        answer = input(f"Delete measurement #{m.id} ({to_local_time(m.measured_at)}, "
                       f"{len(m.points)} points)? This cannot be undone. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Not deleted.")
            return 0
    db.delete_measurement(args.id)
    print(f"Deleted measurement #{args.id}")
    return 0


def cmd_batteries(db: EISDatabase, args) -> int:
    batteries = db.list_batteries()
    if not batteries:
        print('No batteries yet. Add one with:  python main.py --simulate --battery "Cell A"')
        return 0
    for b in batteries:
        n = db.count_measurements(b.id)
        extra = ", ".join(x for x in (b.chemistry, b.nominal_capacity_ah and f"{b.nominal_capacity_ah} Ah")
                          if x)
        print(f"{b.id:>3}  {b.name:<20} {n:>4} measurement(s)  {extra}")
    return 0


def cmd_info(db: EISDatabase, args) -> int:
    print(f"Database file : {db.path.resolve()}")
    print(f"Schema version: {db.schema_version}")
    print(f"Measurements  : {db.count_measurements()}")
    print(f"Batteries     : {len(db.list_batteries())}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--db", metavar="FILE.db", help="database file (default: the app's database)")
    sub = ap.add_subparsers(dest="command")

    p = sub.add_parser("list", help="list saved measurements (newest first)")
    p.add_argument("--battery", metavar="NAME")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="show one measurement")
    p.add_argument("id", type=int)
    p.add_argument("--plot", metavar="FILE.png", help="save its Nyquist/Bode plot")
    p.add_argument("--show", action="store_true", help="save the plot and open it")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("export", help="export the points of one measurement to CSV")
    p.add_argument("id", type=int)
    p.add_argument("file")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("report", help="PDF battery health report of one measurement")
    p.add_argument("id", type=int)
    p.add_argument("file", nargs="?", help="PDF file (default battery_report_<id>.pdf)")
    p.add_argument("--open", action="store_true", help="open the PDF afterwards")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("export-all", help="export all measurements + features to one CSV")
    p.add_argument("file")
    p.add_argument("--battery", metavar="NAME")
    p.set_defaults(func=cmd_export_all)

    p = sub.add_parser("label", help="store known SOH/SOC/RUL (for ML training)")
    p.add_argument("id", type=int)
    p.add_argument("--soh", type=float, help="known state of health, %%")
    p.add_argument("--soc", type=float, help="known state of charge, %%")
    p.add_argument("--rul", type=float, help="known remaining useful life, cycles")
    p.add_argument("--cycle", type=int, help="cycle count of the battery")
    p.add_argument("--clear", action="store_true", help="remove all reference values")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("delete", help="delete one measurement")
    p.add_argument("id", type=int)
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("batteries", help="list batteries")
    p.set_defaults(func=cmd_batteries)

    p = sub.add_parser("info", help="show where the database is")
    p.set_defaults(func=cmd_info)

    use_safe_output()
    args = ap.parse_args(argv)
    if args.command is None:  # plain "python history.py" -> same as "list"
        args.func, args.battery, args.limit = cmd_list, None, 20

    try:
        db = EISDatabase(args.db)
        return args.func(db, args)
    except (DatabaseError, sqlite3.Error) as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        return 4
    except BrokenPipeError:  # output piped into e.g. "more" that was closed early
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    sys.exit(main())
