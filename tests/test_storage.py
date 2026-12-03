"""Step 3 tests: save -> close -> open again -> everything is still there, unchanged."""
import csv
import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from eis import __version__
from eis.acquisition import MeasurementResult, run_measurement
from eis.analysis import analyze_measurement
from eis.impedance import ImpedancePoint
from eis.sources import SimulatedESP32
from eis.storage import (SCHEMA_VERSION, DatabaseError, EISDatabase, default_db_path,
                         to_local_time, to_utc_iso)

ROOT = Path(__file__).resolve().parents[1]


def measure(seed=1, **kw):
    kw.setdefault("delay_s", 0)
    with SimulatedESP32(seed=seed, **kw) as esp:
        return run_measurement(esp, timeout_s=5)


@pytest.fixture
def db(tmp_path):
    return EISDatabase(tmp_path / "data" / "eis.db")


def table_counts(path):
    conn = sqlite3.connect(path)
    try:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("batteries", "measurements", "eis_points", "analysis_results",
                          "predictions")}
    finally:
        conn.close()


# ------------------------------------------------------------ creating / opening

def test_creates_folder_file_and_schema(db):
    assert db.path.exists()
    assert db.schema_version == SCHEMA_VERSION == 1
    conn = sqlite3.connect(db.path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()
    assert table_counts(db.path) == dict.fromkeys(table_counts(db.path), 0)


def test_reopening_keeps_data(db):
    mid = db.save_measurement(measure(), analyze_measurement(measure()))
    again = EISDatabase(db.path)                    # like restarting the app
    assert again.get_measurement(mid) is not None
    assert again.count_measurements() == 1


def test_newer_database_is_refused(tmp_path):
    path = tmp_path / "future.db"
    EISDatabase(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(DatabaseError, match="newer version"):
        EISDatabase(path)


def test_not_a_database_file_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(DatabaseError):
        EISDatabase(bad)


def test_opening_same_new_database_from_many_threads(tmp_path):
    """8 threads open the same NEW database at once - repeated, because the race (the WAL
    switch failing with 'database is locked') only showed up now and then."""
    for attempt in range(25):
        path, errors = tmp_path / f"race{attempt}.db", []

        def open_db():
            try:
                EISDatabase(path)
            except Exception as exc:  # noqa: BLE001 - collect anything
                errors.append(exc)

        threads = [threading.Thread(target=open_db) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], f"attempt {attempt}"
        assert EISDatabase(path).schema_version == SCHEMA_VERSION
        with sqlite3.connect(path) as conn:                   # WAL really switched on
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_default_path(monkeypatch, tmp_path):
    monkeypatch.setenv("EIS_DB_PATH", str(tmp_path / "x.db"))
    assert default_db_path() == tmp_path / "x.db"
    monkeypatch.delenv("EIS_DB_PATH")
    p = default_db_path()
    assert p.name == "eis_database.db" and p.parent.name == "EISAnalyzer"


# ------------------------------------------------------------ save + load round trip

def test_round_trip_points_and_analysis_exactly(db):
    r = measure(seed=3)
    a = analyze_measurement(r)
    mid = db.save_measurement(r, a, source="simulator", notes="first test")

    m = EISDatabase(db.path).get_measurement(mid)
    assert m.device_measurement_id == "M001"
    assert m.source == "simulator" and m.status == "complete" and m.notes == "first test"
    assert m.battery_voltage_v == 3.7 and m.temperature_c == 28.5
    assert m.skipped_lines == 0
    assert m.points == r.points                     # exact same floats, same order
    assert m.analysis["model"] == a.fit.model
    assert m.analysis["fit"]["params"] == a.fit.params
    assert m.analysis["features"] == a.features
    assert m.analysis["app_version"] == __version__
    for k, v in a.ml_features().items():
        assert m.analysis["ml_features"][k] == pytest.approx(v)


def test_points_keep_arrival_order(db):
    pts = [ImpedancePoint(f, 0.03 + i * 0.01, -0.01, 0.03, -10.0)
           for i, f in enumerate([10, 1000, 1, 100])]
    mid = db.save_measurement(MeasurementResult("X", pts))
    assert [p.frequency_hz for p in db.get_measurement(mid).points] == [10, 1000, 1, 100]


def test_reanalysis_from_database_gives_same_result(db):
    r = measure(seed=5, frequencies=[1000 * 10 ** (-i / 5) for i in range(21)])
    a = analyze_measurement(r)
    mid = db.save_measurement(r, a)
    again = analyze_measurement(db.get_measurement(mid).to_measurement_result())
    assert again.fit.model == a.fit.model
    assert list(again.fit.params.values()) == pytest.approx(list(a.fit.params.values()), rel=1e-9)


def test_save_without_analysis(db):
    mid = db.save_measurement(measure())
    m = db.get_measurement(mid)
    assert m.analysis is None and len(m.points) == 5
    assert db.list_measurements()[0].model is None


def test_analysis_without_fit_stores_nulls(db):
    pts = measure().points[:3]
    a = analyze_measurement(pts, model="randles_cpe_w_l")   # too many params -> no fit
    assert a.fit is None
    mid = db.save_measurement(MeasurementResult("M9", pts), a)
    m = db.get_measurement(mid)
    assert m.analysis["fit"] is None and m.analysis["model"] is None
    assert m.analysis["ml_features"]["fit_rs_ohm"] is None    # NaN -> null in JSON
    assert any("fit skipped" in w for w in m.analysis["warnings"])


def test_missing_voltage_and_temperature(db):
    r = MeasurementResult("M1", measure().points, None, None)
    m = db.get_measurement(db.save_measurement(r))
    assert m.battery_voltage_v is None and m.temperature_c is None


def test_cancelled_measurement_with_no_points(db):
    mid = db.save_measurement(MeasurementResult("", []), status="cancelled")
    m = db.get_measurement(mid)
    assert m.status == "cancelled" and m.points == []
    with pytest.raises(ValueError):
        db.save_measurement(MeasurementResult("", []), status="weird")


def test_save_is_all_or_nothing(db):
    """If anything fails half-way, no half-saved measurement is left behind."""
    r = measure()
    bad = MeasurementResult("M1", r.points + [ImpedancePoint(5, None, 0, 0, 0)])  # NULL z_real
    with pytest.raises(sqlite3.IntegrityError):
        db.save_measurement(bad)
    assert table_counts(db.path)["measurements"] == 0
    assert table_counts(db.path)["eis_points"] == 0


def test_unicode_text(db):
    bid = db.add_battery("සෙල් A", notes="පළමු battery එක")
    mid = db.save_measurement(measure(), battery_id=bid, notes="චක්‍ර 100 කට පසු")
    m = EISDatabase(db.path).get_measurement(mid)
    assert m.battery_name == "සෙල් A" and m.notes == "චක්‍ර 100 කට පසු"


def test_get_missing_measurement(db):
    assert db.get_measurement(12345) is None


# ------------------------------------------------------------ re-analysis, predictions, labels

def test_newest_analysis_is_used(db):
    r = measure()
    mid = db.save_measurement(r, analyze_measurement(r, model="randles"))
    db.save_analysis(mid, analyze_measurement(r, model="randles_cpe"))
    assert db.get_measurement(mid).analysis["model"] == "randles_cpe"
    assert db.list_measurements()[0].model == "randles_cpe"
    assert table_counts(db.path)["analysis_results"] == 2     # history is kept
    with pytest.raises(KeyError):
        db.save_analysis(999, analyze_measurement(r))


def test_predictions(db):
    mid = db.save_measurement(measure())
    db.save_prediction(mid, model_name="demo", model_version="0.1", soh_percent=92.5,
                       soc_percent=78.2, rul_cycles=450, details={"note": "test"})
    db.save_prediction(mid, model_name="demo", model_version="0.2", soh_percent=91.0)
    m = db.get_measurement(mid)
    assert [p["model_version"] for p in m.predictions] == ["0.2", "0.1"]   # newest first
    assert m.predictions[1]["details"] == {"note": "test"}
    s = db.list_measurements()[0]
    assert s.soh_percent == 91.0 and s.soc_percent is None
    with pytest.raises(KeyError):
        db.save_prediction(999, model_name="x", model_version="1")


def test_list_shows_which_predictions_are_approximate(db):
    a, b, c = (db.save_measurement(measure(seed=i)) for i in range(3))
    db.save_prediction(a, model_name="p", model_version="1", soh_percent=97.6, rul_cycles=194,
                       details={"predictions": {"soh_percent": {"reliable": False},
                                                "rul_cycles": {"reliable": False}}})
    db.save_prediction(b, model_name="p", model_version="1", soh_percent=94.8, soc_percent=68,
                       details={"predictions": {"soh_percent": {"reliable": True},
                                                "soc_percent": {"reliable": True}}})
    db.save_prediction(c, model_name="p", model_version="1", soh_percent=90,
                       details=["not", "the", "usual", "format"])     # must not break the list
    rows = {s.id: s for s in db.list_measurements()}
    assert rows[a].approximate == ("soh_percent", "rul_cycles")
    assert rows[b].approximate == () and rows[b].soc_percent == 68
    assert rows[c].approximate == () and rows[c].soh_percent == 90


def test_reference_values(db):
    mid = db.save_measurement(measure())
    db.set_reference_values(mid, soh_percent=93.0, cycle_count=120)
    db.set_reference_values(mid, soc_percent=50)               # others unchanged
    assert db.get_measurement(mid).reference == {
        "soh_percent": 93.0, "soc_percent": 50.0, "rul_cycles": None, "cycle_count": 120}
    for bad in (dict(soh_percent=-5), dict(soc_percent=101), dict(soh_percent=float("nan")),
                dict(rul_cycles=-1), dict(cycle_count=-3)):
        with pytest.raises(ValueError):
            db.set_reference_values(mid, **bad)
    db.clear_reference_values(mid)
    assert set(db.get_measurement(mid).reference.values()) == {None}
    with pytest.raises(KeyError):
        db.set_reference_values(999, soh_percent=90)


def test_update_notes(db):
    mid = db.save_measurement(measure(), notes="old")
    db.update_notes(mid, "new")
    assert db.get_measurement(mid).notes == "new"


# ------------------------------------------------------------ batteries + history list

def test_batteries(db):
    a = db.add_battery("Cell A", chemistry="NMC", nominal_capacity_ah=2.5, nominal_voltage_v=3.6)
    assert db.get_or_create_battery("cell a") == a             # case-insensitive
    assert db.get_or_create_battery("  Cell A ") == a
    with pytest.raises(ValueError):
        db.add_battery("CELL A")
    with pytest.raises(ValueError):
        db.add_battery("   ")
    b = db.get_or_create_battery("Cell B")
    assert [x.name for x in db.list_batteries()] == ["Cell A", "Cell B"]
    assert db.get_battery("Cell A").chemistry == "NMC"
    assert b != a


def test_deleting_battery_keeps_its_measurements(db):
    bid = db.add_battery("Old cell")
    mid = db.save_measurement(measure(), battery_id=bid)
    assert db.delete_battery(bid) is True
    m = db.get_measurement(mid)
    assert m is not None and m.battery_id is None and m.battery_name is None


def test_list_newest_first_filter_and_paging(db):
    a, b = db.add_battery("A"), db.add_battery("B")
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
    ids = [db.save_measurement(measure(seed=i), battery_id=(a if i % 2 else b),
                               measured_at=t0 + timedelta(hours=i)) for i in range(6)]
    assert [s.id for s in db.list_measurements()] == ids[::-1]
    assert [s.id for s in db.list_measurements(battery_id=a)] == [ids[5], ids[3], ids[1]]
    assert [s.id for s in db.list_measurements(limit=2, offset=1)] == [ids[4], ids[3]]
    assert db.count_measurements() == 6 and db.count_measurements(a) == 3
    assert db.list_measurements()[0].battery_name == "A"


def test_times_with_different_time_zones_sort_correctly(db):
    colombo = timezone(timedelta(hours=5, minutes=30))
    early = db.save_measurement(measure(), measured_at=datetime(2026, 11, 28, 18, 0, tzinfo=colombo))
    late = db.save_measurement(measure(), measured_at="2026-11-28T13:00:00+00:00")  # 18:30 Colombo
    assert [s.id for s in db.list_measurements()] == [late, early]
    assert db.get_measurement(early).measured_at == "2026-11-28T12:30:00+00:00"
    assert to_utc_iso("2026-11-28T18:30:00+05:30") == "2026-11-28T13:00:00+00:00"
    assert to_local_time("not a time") == "not a time"


# ------------------------------------------------------------ delete

def test_delete_removes_everything_of_that_measurement_only(db):
    bid = db.add_battery("A")
    keep = db.save_measurement(measure(seed=1), analyze_measurement(measure(seed=1)), battery_id=bid)
    gone = db.save_measurement(measure(seed=2), analyze_measurement(measure(seed=2)), battery_id=bid)
    db.save_prediction(gone, model_name="m", model_version="1", soh_percent=90)
    assert db.delete_measurement(gone) is True
    assert db.delete_measurement(gone) is False
    assert db.get_measurement(gone) is None
    counts = table_counts(db.path)
    assert counts == {"batteries": 1, "measurements": 1, "eis_points": 5,
                      "analysis_results": 1, "predictions": 0}
    assert db.get_measurement(keep) is not None


# ------------------------------------------------------------ threads (UI + worker in Step 5)

def test_saving_from_several_threads(db):
    errors = []

    def worker(seed):
        try:
            for i in range(5):
                r = measure(seed=seed * 10 + i)
                db.save_measurement(r, analyze_measurement(r, model="randles"))
                db.list_measurements(limit=5)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert db.count_measurements() == 20
    assert table_counts(db.path)["eis_points"] == 100


# ------------------------------------------------------------ CSV export

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def test_export_measurement_csv(db, tmp_path):
    r = measure()
    mid = db.save_measurement(r)
    db.export_measurement_csv(mid, tmp_path / "m.csv")
    rows = read_csv(tmp_path / "m.csv")
    assert len(rows) == 5
    assert float(rows[0]["frequency_hz"]) == 1000
    assert float(rows[0]["z_real_ohm"]) == r.points[0].z_real
    with pytest.raises(KeyError):
        db.export_measurement_csv(999, tmp_path / "x.csv")


def test_export_summary_csv_is_a_training_table(db, tmp_path):
    bid = db.add_battery("Cell A")
    for seed, soh in ((1, 95.0), (2, 90.0)):
        r = measure(seed=seed)
        mid = db.save_measurement(r, analyze_measurement(r), battery_id=bid)
        db.set_reference_values(mid, soh_percent=soh)
    db.save_measurement(measure(seed=3))                      # no analysis, no battery
    n = db.export_summary_csv(tmp_path / "all.csv")
    rows = read_csv(tmp_path / "all.csv")
    assert n == len(rows) == 3
    header = list(rows[0].keys())
    assert len(header) == len(set(header))                    # no duplicate columns
    assert {"ref_soh_percent", "feat_rs_estimate_ohm", "feat_fit_rct_ohm",
            "feat_temperature_c"} <= set(header)
    assert [r["ref_soh_percent"] for r in rows] == ["95.0", "90.0", ""]
    assert rows[2]["feat_fit_rct_ohm"] == ""                  # no analysis -> empty
    assert db.export_summary_csv(tmp_path / "a.csv", battery_id=bid) == 2


def test_export_summary_csv_empty_database(db, tmp_path):
    assert db.export_summary_csv(tmp_path / "e.csv") == 0
    with open(tmp_path / "e.csv", encoding="utf-8-sig") as fh:
        assert fh.readline().startswith("id,measured_at")


# ------------------------------------------------------------ command line

def run(*args, db_path, stdin=None):
    env = dict(os.environ, EIS_DB_PATH=str(db_path), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=120, input=stdin)


def test_cli_main_saves_and_history_reads(tmp_path):
    dbp = tmp_path / "cli.db"
    out = run("main.py", "--simulate", "--battery", "Cell A", "--note", "සටහන", db_path=dbp)
    assert out.returncode == 0, out.stderr
    assert "Saved as measurement #1" in out.stdout
    assert run("main.py", "--simulate", "--no-analysis", db_path=dbp).returncode == 0
    assert run("main.py", "--simulate", "--no-save", db_path=dbp).returncode == 0

    lst = run("history.py", db_path=dbp)
    assert lst.returncode == 0, lst.stderr
    assert "Showing 2 of 2" in lst.stdout and "Cell A" in lst.stdout

    show = run("history.py", "show", "1", db_path=dbp)
    assert show.returncode == 0 and "Equivalent" not in show.stderr
    assert "සටහන" in show.stdout and "Fit:" in show.stdout and "Rct" in show.stdout
    assert "No analysis saved" in run("history.py", "show", "2", db_path=dbp).stdout

    assert run("history.py", "label", "1", "--soh", "93", db_path=dbp).returncode == 0
    assert "soh_percent = 93.0" in run("history.py", "show", "1", db_path=dbp).stdout
    assert run("history.py", "label", "1", "--soc", "150", db_path=dbp).returncode == 1

    assert run("history.py", "export", "1", str(tmp_path / "m1.csv"), db_path=dbp).returncode == 0
    assert len(read_csv(tmp_path / "m1.csv")) == 5
    assert run("history.py", "export-all", str(tmp_path / "all.csv"), db_path=dbp).returncode == 0
    assert len(read_csv(tmp_path / "all.csv")) == 2

    assert "Cell A" in run("history.py", "batteries", db_path=dbp).stdout
    assert "Measurements  : 2" in run("history.py", "info", db_path=dbp).stdout

    keep = run("history.py", "delete", "2", db_path=dbp, stdin="n\n")
    assert "Not deleted" in keep.stdout
    assert run("history.py", "delete", "2", "--yes", db_path=dbp).returncode == 0
    assert run("history.py", "show", "2", db_path=dbp).returncode == 1
    assert "Showing 1 of 1" in run("history.py", db_path=dbp).stdout


def test_cli_history_plot(tmp_path):
    dbp = tmp_path / "cli.db"
    assert run("main.py", "--simulate", "--sim-points", "10", db_path=dbp).returncode == 0
    png = tmp_path / "m1.png"
    out = run("history.py", "show", "1", "--plot", str(png), db_path=dbp)
    assert out.returncode == 0, out.stderr
    assert png.stat().st_size > 10_000


def test_cli_explicit_db_option(tmp_path):
    other = tmp_path / "other.db"
    out = run("main.py", "--simulate", "--db", str(other), db_path=tmp_path / "default.db")
    assert out.returncode == 0 and other.exists()
    assert not (tmp_path / "default.db").exists()
    assert "Showing 1 of 1" in run("history.py", "--db", str(other), db_path=tmp_path / "d2.db").stdout


def test_cli_empty_history(tmp_path):
    out = run("history.py", db_path=tmp_path / "empty.db")
    assert out.returncode == 0 and "No measurements saved yet" in out.stdout


def test_tests_never_use_the_real_database():
    assert "test_eis.db" in os.environ["EIS_DB_PATH"]
    assert default_db_path().name == "test_eis.db"


def test_analysis_json_is_valid(db):
    r = measure()
    mid = db.save_measurement(r, analyze_measurement(r))
    conn = sqlite3.connect(db.path)
    for col in ("features_json", "fit_json", "candidate_fits_json", "ml_features_json"):
        text = conn.execute(f"SELECT {col} FROM analysis_results WHERE measurement_id = ?",
                            (mid,)).fetchone()[0]
        json.loads(text)
        assert "NaN" not in text and "Infinity" not in text
    conn.close()
    assert not math.isnan(db.list_measurements()[0].fit_rs_ohm)
