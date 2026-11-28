"""Run ONE EIS measurement: send START_EIS, collect points until eis_done.

The measurement can be cancelled from outside (e.g. the UI Stop button) through
the `should_stop` callback; the backend then tells the ESP32 to abort (STOP_EIS).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .impedance import ImpedancePoint, calculate_impedance
from .models import EISDone, EISPoint, ESPError, StatusMessage, parse_message

log = logging.getLogger(__name__)


class MeasurementError(RuntimeError):
    pass


class MeasurementCancelled(MeasurementError):
    """Raised when `should_stop()` returned True. Carries the points received so far."""

    def __init__(self, message: str, partial: "MeasurementResult"):
        super().__init__(message)
        self.partial = partial


@dataclass
class MeasurementResult:
    measurement_id: str
    points: List[ImpedancePoint] = field(default_factory=list)
    battery_voltage_v: Optional[float] = None
    temperature_c: Optional[float] = None
    skipped_lines: int = 0


def run_measurement(
    source,
    command: str = "START_EIS",
    timeout_s: float = 30.0,
    on_point: Optional[Callable[[ImpedancePoint], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    stop_command: str = "STOP_EIS",
) -> MeasurementResult:
    """`on_point` is called for every processed point. In the PySide6 milestone this
    is exactly where `signals.new_eis_point.emit(point)` goes.

    `should_stop` is polled between lines (at least once per source read timeout).
    When it returns True, `stop_command` is sent to the device and
    MeasurementCancelled is raised.
    """
    # Drop anything left over from an earlier (e.g. cancelled) sweep so old points
    # cannot be mistaken for this measurement.
    clear = getattr(source, "clear_input", None)
    if clear is not None:
        clear()
    source.write_line(command)
    deadline = time.monotonic() + timeout_s

    measurement_id: Optional[str] = None
    points: List[ImpedancePoint] = []
    battery_v = temp_c = None
    skipped = 0

    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            source.write_line(stop_command)
            partial = MeasurementResult(measurement_id or "", points, battery_v, temp_c, skipped)
            raise MeasurementCancelled(
                f"Measurement stopped by user after {len(points)} point(s)", partial
            )
        line = source.read_line()
        if not line:
            continue

        try:
            msg = parse_message(line)
        except ValueError:  # bad JSON / unknown type / missing field
            skipped += 1
            log.warning("Skipping invalid line: %r", line[:80])
            continue

        if isinstance(msg, StatusMessage):
            log.info("ESP32 status: %s", msg.message)

        elif isinstance(msg, ESPError):
            raise MeasurementError(f"ESP32 reported error: {msg.message}")

        elif isinstance(msg, EISPoint):
            if measurement_id is None:
                measurement_id = msg.measurement_id
            elif msg.measurement_id != measurement_id:
                skipped += 1
                log.warning("Ignoring point from other measurement %s", msg.measurement_id)
                continue
            try:
                point = calculate_impedance(msg)
            except ValueError as exc:
                skipped += 1
                log.warning("Skipping point: %s", exc)
                continue
            points.append(point)
            battery_v = msg.battery_voltage_v if msg.battery_voltage_v is not None else battery_v
            temp_c = msg.temperature_c if msg.temperature_c is not None else temp_c
            if on_point:
                on_point(point)

        elif isinstance(msg, EISDone):
            if measurement_id is None or msg.measurement_id != measurement_id:
                raise MeasurementError("eis_done received but no matching points")
            if msg.total_points != len(points):
                log.warning("ESP32 sent %d points, backend accepted %d",
                            msg.total_points, len(points))
            return MeasurementResult(measurement_id, points, battery_v, temp_c, skipped)

    raise MeasurementError(
        f"Timeout after {timeout_s}s (received {len(points)} points, no eis_done)"
    )
