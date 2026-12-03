"""Step 3: permanent storage in a SQLite database file.

Tables
    batteries          one row per physical battery (name, chemistry, capacity ...)
    measurements       one row per EIS sweep (time, battery, voltage, temperature, status)
                       + optional reference values (known SOH/SOC/RUL) for ML training
    eis_points         the impedance points of each sweep, in the order they arrived
    analysis_results   Step 2 output (features, circuit fit, ML features) as JSON
                       + a few columns (model, Rs, Rct ...) for fast lists / sorting
    predictions        Step 4 output (SOH / SOC / RUL + which model made them)

Deleting a measurement also deletes its points, analyses and predictions (CASCADE).

Every method opens its own short connection, so the same EISDatabase object can be
used from the UI thread and from the background measurement thread (Step 5).
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from . import __version__
from .acquisition import MeasurementResult
from .analysis import AnalysisResult, json_safe
from .impedance import ImpedancePoint

APP_DIR_NAME = "EISAnalyzer"
DB_FILE_NAME = "eis_database.db"
LOCK_WAIT_S = 10.0           # how long to wait for another connection's lock


class DatabaseError(RuntimeError):
    pass


# ----------------------------------------------------------------- location

def default_db_path() -> Path:
    """Where the database lives when no path is given.

    1. EIS_DB_PATH environment variable, if set
    2. Windows: %LOCALAPPDATA%\\EISAnalyzer\\eis_database.db
       (an installed program may not write inside its own Program Files folder)
    3. macOS / Linux: ~/.local/share/EISAnalyzer/eis_database.db
    """
    env = os.environ.get("EIS_DB_PATH")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_DIR_NAME / DB_FILE_NAME


# ----------------------------------------------------------------- schema

# MIGRATIONS[i] upgrades a database from version i to version i + 1.
# Never edit a migration that has been released: add a new one instead, so
# databases on users' computers can be upgraded without losing data.
MIGRATIONS: List[str] = [
    """
    CREATE TABLE batteries (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        name                TEXT NOT NULL UNIQUE COLLATE NOCASE,
        chemistry           TEXT,
        nominal_capacity_ah REAL,
        nominal_voltage_v   REAL,
        notes               TEXT,
        created_at          TEXT NOT NULL
    );

    CREATE TABLE measurements (
        id                    INTEGER PRIMARY KEY AUTOINCREMENT,
        device_measurement_id TEXT,              -- "M001" from the ESP32 (not unique)
        battery_id            INTEGER REFERENCES batteries(id) ON DELETE SET NULL,
        measured_at           TEXT NOT NULL,     -- ISO 8601, UTC
        source                TEXT,              -- "simulator", "COM3", ...
        status                TEXT NOT NULL DEFAULT 'complete',  -- complete / cancelled
        battery_voltage_v     REAL,
        temperature_c         REAL,
        n_points              INTEGER NOT NULL,
        skipped_lines         INTEGER NOT NULL DEFAULT 0,
        notes                 TEXT,
        ref_soh_percent       REAL,              -- known values, for ML training (Step 4)
        ref_soc_percent       REAL,
        ref_rul_cycles        REAL,
        cycle_count           INTEGER
    );
    CREATE INDEX idx_measurements_time ON measurements(measured_at);
    CREATE INDEX idx_measurements_battery ON measurements(battery_id);

    CREATE TABLE eis_points (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
        seq            INTEGER NOT NULL,         -- order in which the point arrived
        frequency_hz   REAL NOT NULL,
        z_real         REAL NOT NULL,
        z_imag         REAL NOT NULL,
        magnitude_ohm  REAL NOT NULL,
        phase_deg      REAL NOT NULL
    );
    CREATE INDEX idx_points_measurement ON eis_points(measurement_id, seq);

    CREATE TABLE analysis_results (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        measurement_id    INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
        created_at        TEXT NOT NULL,
        app_version       TEXT NOT NULL,
        model             TEXT,                  -- chosen circuit (NULL if no fit)
        rel_error_pct     REAL,
        fit_rs_ohm        REAL,
        fit_rct_ohm       REAL,
        fit_tau_s         REAL,
        features_json     TEXT NOT NULL,
        fit_json          TEXT,
        candidate_fits_json TEXT NOT NULL,
        ml_features_json  TEXT NOT NULL,
        notes_json        TEXT NOT NULL,
        warnings_json     TEXT NOT NULL
    );
    CREATE INDEX idx_analysis_measurement ON analysis_results(measurement_id);

    CREATE TABLE predictions (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
        created_at     TEXT NOT NULL,
        soh_percent    REAL,
        soc_percent    REAL,
        rul_cycles     REAL,
        model_name     TEXT NOT NULL,
        model_version  TEXT NOT NULL,
        details_json   TEXT
    );
    CREATE INDEX idx_predictions_measurement ON predictions(measurement_id);
    """,
]
SCHEMA_VERSION = len(MIGRATIONS)


# ----------------------------------------------------------------- result objects

@dataclass
class Battery:
    id: int
    name: str
    chemistry: Optional[str]
    nominal_capacity_ah: Optional[float]
    nominal_voltage_v: Optional[float]
    notes: Optional[str]
    created_at: str


@dataclass
class MeasurementSummary:
    """One row of the history list (no points, no JSON) - fast to load."""
    id: int
    device_measurement_id: Optional[str]
    measured_at: str
    battery_name: Optional[str]
    source: Optional[str]
    status: str
    n_points: int
    battery_voltage_v: Optional[float]
    temperature_c: Optional[float]
    model: Optional[str]
    rel_error_pct: Optional[float]
    fit_rs_ohm: Optional[float]
    fit_rct_ohm: Optional[float]
    soh_percent: Optional[float]
    soc_percent: Optional[float]
    rul_cycles: Optional[float]
    # latest predictions marked APPROXIMATE (battery outside the model's training data),
    # e.g. ("soh_percent", "rul_cycles")
    approximate: Tuple[str, ...] = ()


@dataclass
class StoredMeasurement:
    """Everything saved for one measurement."""
    id: int
    device_measurement_id: Optional[str]
    measured_at: str
    battery_id: Optional[int]
    battery_name: Optional[str]
    source: Optional[str]
    status: str
    battery_voltage_v: Optional[float]
    temperature_c: Optional[float]
    skipped_lines: int
    notes: Optional[str]
    reference: Dict[str, Optional[float]]
    points: List[ImpedancePoint]
    analysis: Optional[Dict[str, Any]]           # latest analysis (see _analysis_from_row)
    predictions: List[Dict[str, Any]] = field(default_factory=list)

    def to_measurement_result(self) -> MeasurementResult:
        """Rebuild the Step 1 object, e.g. to run the analysis again."""
        return MeasurementResult(self.device_measurement_id or str(self.id), list(self.points),
                                 self.battery_voltage_v, self.temperature_c, self.skipped_lines)


# ----------------------------------------------------------------- database

def _split_sql(script: str) -> List[str]:
    """Split an SQL script into single statements (sqlite3 runs one at a time)."""
    statements, current = [], ""
    for line in script.splitlines(keepends=True):
        current += line
        if sqlite3.complete_statement(current):
            if current.strip():
                statements.append(current.strip())
            current = ""
    if current.strip():
        raise ValueError(f"Incomplete SQL statement: {current.strip()[:60]}")
    return statements


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_utc_iso(value: Union[str, datetime]) -> str:
    """Any ISO time / datetime -> UTC ISO text, so times always sort correctly.
    A time without a time zone is taken as this computer's local time."""
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.tzinfo is None:
        dt = dt.astimezone()  # attach local time zone
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def to_local_time(iso: str) -> str:
    """'2026-11-28T13:05:00+00:00' -> '2026-11-28 18:35:00' in this computer's time zone."""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return iso


def _dumps(obj: Any) -> str:
    return json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False)


def _num(x: Optional[float]) -> Optional[float]:
    """NaN / inf -> None so SQLite stores NULL."""
    if x is None:
        return None
    x = float(x)
    return x if x == x and x not in (float("inf"), float("-inf")) else None


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch the database to WAL mode (readers then never block the writer).

    WAL mode is stored in the database file, so it only has to be switched on once.
    The switch needs a short exclusive lock, and SQLite does NOT wait for it (the busy
    timeout does not apply): if another connection is busy at that moment it fails at
    once with "database is locked". So: skip it when WAL is already on, otherwise retry
    for a while. WAL only makes the app faster - if it still cannot be switched on, the
    database works without it and the next start tries again."""
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
                return
            conn.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            if time.monotonic() > deadline:
                return
            time.sleep(0.05)


class EISDatabase:
    def __init__(self, path: Union[str, Path, None] = None):
        self.path = Path(path) if path is not None else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._migrate()
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(f"Cannot open database {self.path}: {exc}") from exc

    # -- connection handling
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=LOCK_WAIT_S)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")  # needed for ON DELETE CASCADE
            with conn:  # commit if the block succeeds, roll back if it raises
                yield conn
        finally:
            conn.close()

    def _migrate(self) -> None:
        """Create the tables, or upgrade an older database, inside ONE locked transaction.
        BEGIN IMMEDIATE takes the write lock first, so if two parts of the app open a new
        database at the same moment, the second one waits and then sees it is up to date."""
        conn = sqlite3.connect(self.path, timeout=LOCK_WAIT_S, isolation_level=None)  # manual transactions
        try:
            _enable_wal(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise DatabaseError(
                        f"{self.path} was made by a newer version of the app (schema {version}, "
                        f"this app knows {SCHEMA_VERSION}). Please update the app.")
                for v in range(version, SCHEMA_VERSION):
                    for statement in _split_sql(MIGRATIONS[v]):
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {v + 1}")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    @property
    def schema_version(self) -> int:
        with self._connect() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    # -- batteries
    def add_battery(self, name: str, chemistry: Optional[str] = None,
                    nominal_capacity_ah: Optional[float] = None,
                    nominal_voltage_v: Optional[float] = None, notes: Optional[str] = None) -> int:
        name = name.strip()
        if not name:
            raise ValueError("Battery name cannot be empty")
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO batteries (name, chemistry, nominal_capacity_ah, nominal_voltage_v,"
                    " notes, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (name, chemistry, _num(nominal_capacity_ah), _num(nominal_voltage_v), notes,
                     utc_now()))
                return int(cur.lastrowid)
        except sqlite3.IntegrityError:
            raise ValueError(f"A battery called {name!r} already exists") from None

    def get_battery(self, name: str) -> Optional[Battery]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM batteries WHERE name = ?", (name.strip(),)).fetchone()
        return Battery(**dict(row)) if row else None

    def get_or_create_battery(self, name: str) -> int:
        existing = self.get_battery(name)
        if existing:
            return existing.id
        try:
            return self.add_battery(name)
        except ValueError:  # created by another thread in the meantime
            return self.get_battery(name).id

    def delete_battery(self, battery_id: int) -> bool:
        """Delete a battery. Its measurements are KEPT (their battery becomes empty)."""
        with self._connect() as conn:
            return conn.execute("DELETE FROM batteries WHERE id = ?", (battery_id,)).rowcount > 0

    def list_batteries(self) -> List[Battery]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM batteries ORDER BY name").fetchall()
        return [Battery(**dict(r)) for r in rows]

    # -- saving
    def save_measurement(self, result: MeasurementResult,
                         analysis: Optional[AnalysisResult] = None, *,
                         battery_id: Optional[int] = None, source: Optional[str] = None,
                         status: str = "complete", notes: Optional[str] = None,
                         measured_at: Union[str, datetime, None] = None) -> int:
        """Save one sweep (+ its analysis, if given) in ONE transaction:
        either everything is saved or nothing is. Returns the new measurement id.
        measured_at: when the sweep started (default: now)."""
        if status not in ("complete", "cancelled"):
            raise ValueError("status must be 'complete' or 'cancelled'")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO measurements (device_measurement_id, battery_id, measured_at, source,"
                " status, battery_voltage_v, temperature_c, n_points, skipped_lines, notes)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (result.measurement_id, battery_id,
                 to_utc_iso(measured_at) if measured_at else utc_now(), source, status,
                 _num(result.battery_voltage_v), _num(result.temperature_c), len(result.points),
                 result.skipped_lines, notes))
            mid = int(cur.lastrowid)
            conn.executemany(
                "INSERT INTO eis_points (measurement_id, seq, frequency_hz, z_real, z_imag,"
                " magnitude_ohm, phase_deg) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(mid, i, p.frequency_hz, p.z_real, p.z_imag, p.magnitude, p.phase_deg)
                 for i, p in enumerate(result.points)])
            if analysis is not None:
                self._insert_analysis(conn, mid, analysis)
        return mid

    def save_analysis(self, measurement_id: int, analysis: AnalysisResult) -> int:
        """Add a (new) analysis to an existing measurement, e.g. after re-analysing it
        with a newer version of the code. The newest analysis is the one that is shown."""
        with self._connect() as conn:
            self._require_measurement(conn, measurement_id)
            return self._insert_analysis(conn, measurement_id, analysis)

    def _insert_analysis(self, conn: sqlite3.Connection, mid: int, a: AnalysisResult) -> int:
        d = a.to_dict()
        fit = a.fit
        cur = conn.execute(
            "INSERT INTO analysis_results (measurement_id, created_at, app_version, model,"
            " rel_error_pct, fit_rs_ohm, fit_rct_ohm, fit_tau_s, features_json, fit_json,"
            " candidate_fits_json, ml_features_json, notes_json, warnings_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (mid, utc_now(), __version__,
             fit.model if fit else None,
             _num(fit.rel_error_pct) if fit else None,
             _num(fit.params["Rs"]) if fit else None,
             _num(fit.params["Rct"]) if fit else None,
             _num(fit.tau_s) if fit else None,
             _dumps(d["features"]), _dumps(d["fit"]) if fit else None,
             _dumps(d["candidate_fits"]), _dumps(a.ml_features()),
             _dumps(d["notes"]), _dumps(d["warnings"])))
        return int(cur.lastrowid)

    def save_prediction(self, measurement_id: int, *, model_name: str, model_version: str,
                        soh_percent: Optional[float] = None, soc_percent: Optional[float] = None,
                        rul_cycles: Optional[float] = None,
                        details: Optional[Dict[str, Any]] = None) -> int:
        with self._connect() as conn:
            self._require_measurement(conn, measurement_id)
            cur = conn.execute(
                "INSERT INTO predictions (measurement_id, created_at, soh_percent, soc_percent,"
                " rul_cycles, model_name, model_version, details_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (measurement_id, utc_now(), _num(soh_percent), _num(soc_percent),
                 _num(rul_cycles), model_name, model_version,
                 _dumps(details) if details is not None else None))
            return int(cur.lastrowid)

    _REFERENCE_LIMITS = {  # column: (label, lowest, highest)
        "ref_soh_percent": ("SOH (%)", 0.0, 200.0),
        "ref_soc_percent": ("SOC (%)", 0.0, 100.0),
        "ref_rul_cycles": ("RUL (cycles)", 0.0, 1e6),
        "cycle_count": ("Cycle count", 0, 10_000_000),
    }

    def set_reference_values(self, measurement_id: int, *, soh_percent: Optional[float] = None,
                             soc_percent: Optional[float] = None,
                             rul_cycles: Optional[float] = None,
                             cycle_count: Optional[int] = None) -> None:
        """Store KNOWN values (e.g. SOH from a capacity test). These become the
        training labels for the ML models in Step 4. Only the given values change;
        use clear_reference_values() to remove them."""
        given = {"ref_soh_percent": soh_percent, "ref_soc_percent": soc_percent,
                 "ref_rul_cycles": rul_cycles, "cycle_count": cycle_count}
        updates: Dict[str, Union[float, int]] = {}
        for column, value in given.items():
            if value is None:
                continue
            value = int(value) if column == "cycle_count" else _num(value)
            label, lo, hi = self._REFERENCE_LIMITS[column]
            if value is None or not lo <= value <= hi:
                raise ValueError(f"{label} must be between {lo:g} and {hi:g}, got {given[column]}")
            updates[column] = value
        if not updates:
            return
        sets = ", ".join(f"{k} = ?" for k in updates)  # fixed column names, not user input
        with self._connect() as conn:
            self._require_measurement(conn, measurement_id)
            conn.execute(f"UPDATE measurements SET {sets} WHERE id = ?",
                         (*updates.values(), measurement_id))

    def clear_reference_values(self, measurement_id: int) -> None:
        with self._connect() as conn:
            self._require_measurement(conn, measurement_id)
            conn.execute("UPDATE measurements SET ref_soh_percent = NULL, ref_soc_percent = NULL,"
                         " ref_rul_cycles = NULL, cycle_count = NULL WHERE id = ?",
                         (measurement_id,))

    def update_notes(self, measurement_id: int, notes: Optional[str]) -> None:
        with self._connect() as conn:
            self._require_measurement(conn, measurement_id)
            conn.execute("UPDATE measurements SET notes = ? WHERE id = ?", (notes, measurement_id))

    @staticmethod
    def _require_measurement(conn: sqlite3.Connection, measurement_id: int) -> None:
        if conn.execute("SELECT 1 FROM measurements WHERE id = ?",
                        (measurement_id,)).fetchone() is None:
            raise KeyError(f"Measurement {measurement_id} does not exist")

    # -- reading
    _SUMMARY_SQL = """
        SELECT m.id, m.device_measurement_id, m.measured_at, b.name AS battery_name, m.source,
               m.status, m.n_points, m.battery_voltage_v, m.temperature_c,
               a.model, a.rel_error_pct, a.fit_rs_ohm, a.fit_rct_ohm,
               p.soh_percent, p.soc_percent, p.rul_cycles,
               p.details_json AS prediction_details_json
        FROM measurements m
        LEFT JOIN batteries b ON b.id = m.battery_id
        LEFT JOIN analysis_results a ON a.id =
            (SELECT MAX(id) FROM analysis_results WHERE measurement_id = m.id)
        LEFT JOIN predictions p ON p.id =
            (SELECT MAX(id) FROM predictions WHERE measurement_id = m.id)
    """

    def list_measurements(self, battery_id: Optional[int] = None, limit: int = 100,
                          offset: int = 0) -> List[MeasurementSummary]:
        """Newest first. Uses the latest analysis / prediction of each measurement."""
        sql, args = self._SUMMARY_SQL, []
        if battery_id is not None:
            sql += " WHERE m.battery_id = ?"
            args.append(battery_id)
        sql += " ORDER BY m.measured_at DESC, m.id DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [_summary_from_row(r) for r in rows]

    def count_measurements(self, battery_id: Optional[int] = None) -> int:
        with self._connect() as conn:
            if battery_id is None:
                return conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
            return conn.execute("SELECT COUNT(*) FROM measurements WHERE battery_id = ?",
                                (battery_id,)).fetchone()[0]

    def get_measurement(self, measurement_id: int) -> Optional[StoredMeasurement]:
        with self._connect() as conn:
            m = conn.execute(
                "SELECT m.*, b.name AS battery_name FROM measurements m"
                " LEFT JOIN batteries b ON b.id = m.battery_id WHERE m.id = ?",
                (measurement_id,)).fetchone()
            if m is None:
                return None
            pts = conn.execute(
                "SELECT frequency_hz, z_real, z_imag, magnitude_ohm, phase_deg FROM eis_points"
                " WHERE measurement_id = ? ORDER BY seq", (measurement_id,)).fetchall()
            a = conn.execute(
                "SELECT * FROM analysis_results WHERE measurement_id = ? ORDER BY id DESC LIMIT 1",
                (measurement_id,)).fetchone()
            preds = conn.execute(
                "SELECT * FROM predictions WHERE measurement_id = ? ORDER BY id DESC",
                (measurement_id,)).fetchall()
        return StoredMeasurement(
            id=m["id"], device_measurement_id=m["device_measurement_id"],
            measured_at=m["measured_at"], battery_id=m["battery_id"],
            battery_name=m["battery_name"], source=m["source"], status=m["status"],
            battery_voltage_v=m["battery_voltage_v"], temperature_c=m["temperature_c"],
            skipped_lines=m["skipped_lines"], notes=m["notes"],
            reference={"soh_percent": m["ref_soh_percent"], "soc_percent": m["ref_soc_percent"],
                       "rul_cycles": m["ref_rul_cycles"], "cycle_count": m["cycle_count"]},
            points=[ImpedancePoint(*tuple(p)) for p in pts],
            analysis=_analysis_from_row(a) if a else None,
            predictions=[_prediction_from_row(p) for p in preds],
        )

    # -- deleting
    def delete_measurement(self, measurement_id: int) -> bool:
        """Delete a measurement with its points, analyses and predictions.
        Returns False if it did not exist."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM measurements WHERE id = ?", (measurement_id,))
            return cur.rowcount > 0

    # -- export
    def export_measurement_csv(self, measurement_id: int, path: Union[str, Path]) -> None:
        """Points of one measurement -> CSV (opens in Excel)."""
        m = self.get_measurement(measurement_id)
        if m is None:
            raise KeyError(f"Measurement {measurement_id} does not exist")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["frequency_hz", "z_real_ohm", "z_imag_ohm", "magnitude_ohm", "phase_deg"])
            for p in m.points:
                w.writerow([p.frequency_hz, p.z_real, p.z_imag, p.magnitude, p.phase_deg])

    def export_summary_csv(self, path: Union[str, Path],
                           battery_id: Optional[int] = None) -> int:
        """One row per measurement: info + reference values (ref_*) + all ML features
        (feat_*). This is the training table for Step 4: feat_* columns are the inputs,
        ref_* columns are the answers. Returns the number of rows."""
        base_keys = ["id", "measured_at", "battery_name", "device_measurement_id", "status",
                     "battery_voltage_v", "temperature_c", "n_points", "ref_soh_percent",
                     "ref_soc_percent", "ref_rul_cycles", "cycle_count", "model", "rel_error_pct"]
        sql = ("SELECT m.id, m.measured_at, b.name AS battery_name, m.device_measurement_id,"
               " m.status, m.battery_voltage_v, m.temperature_c, m.n_points,"
               " m.ref_soh_percent, m.ref_soc_percent, m.ref_rul_cycles, m.cycle_count,"
               " a.model, a.rel_error_pct, a.ml_features_json"
               " FROM measurements m LEFT JOIN batteries b ON b.id = m.battery_id"
               " LEFT JOIN analysis_results a ON a.id ="
               " (SELECT MAX(id) FROM analysis_results WHERE measurement_id = m.id)")
        args: list = []
        if battery_id is not None:
            sql += " WHERE m.battery_id = ?"
            args.append(battery_id)
        sql += " ORDER BY m.measured_at, m.id"
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, args).fetchall()]

        feature_keys: List[str] = []
        for r in rows:
            feats = json.loads(r.pop("ml_features_json") or "{}")
            for k in feats:
                if k not in feature_keys:
                    feature_keys.append(k)
            r["_features"] = feats
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(base_keys + [f"feat_{k}" for k in feature_keys])
            for r in rows:
                w.writerow([r[k] for k in base_keys] +
                           [r["_features"].get(k) for k in feature_keys])
        return len(rows)


def _analysis_from_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "app_version": row["app_version"],
        "model": row["model"],
        "rel_error_pct": row["rel_error_pct"],
        "features": json.loads(row["features_json"]),
        "fit": json.loads(row["fit_json"]) if row["fit_json"] else None,
        "candidate_fits": json.loads(row["candidate_fits_json"]),
        "ml_features": json.loads(row["ml_features_json"]),
        "notes": json.loads(row["notes_json"]),
        "warnings": json.loads(row["warnings_json"]),
    }


def _summary_from_row(row: sqlite3.Row) -> MeasurementSummary:
    d = dict(row)
    details = d.pop("prediction_details_json", None)
    approximate: Tuple[str, ...] = ()
    if details:
        try:
            preds = json.loads(details).get("predictions") or {}
            approximate = tuple(k for k, v in preds.items()
                                if isinstance(v, dict) and v.get("reliable") is False)
        except (ValueError, AttributeError):        # details written by something else
            pass
    return MeasurementSummary(**d, approximate=approximate)


def _prediction_from_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["details"] = json.loads(d.pop("details_json")) if d.get("details_json") else None
    return d
