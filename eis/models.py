"""Message formats that the ESP32 sends over USB serial (one JSON object per line).

Protocol (Milestone 1):
  PC  -> ESP32 : START_EIS\\n
  ESP -> PC    : {"type":"status", ...}      (optional, informational)
  ESP -> PC    : {"type":"eis_point", ...}   (one per frequency)
  ESP -> PC    : {"type":"eis_done", ...}    (sent once, after the last point)
  ESP -> PC    : {"type":"error", ...}       (if the measurement fails)
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, TypeAdapter


class EISPoint(BaseModel):
    type: Literal["eis_point"]
    measurement_id: str
    frequency_hz: float = Field(gt=0)
    v_real: float
    v_imag: float
    i_real: float
    i_imag: float
    battery_voltage_v: Optional[float] = None
    temperature_c: Optional[float] = None


class EISDone(BaseModel):
    type: Literal["eis_done"]
    measurement_id: str
    total_points: int


class StatusMessage(BaseModel):
    type: Literal["status"]
    message: str = ""


class ESPError(BaseModel):
    type: Literal["error"]
    message: str = "unknown error"


Message = Annotated[
    Union[EISPoint, EISDone, StatusMessage, ESPError],
    Field(discriminator="type"),
]
_adapter = TypeAdapter(Message)


def parse_message(line: str) -> Message:
    """Parse + validate one line. Raises pydantic.ValidationError (a ValueError)
    if the line is not valid JSON or does not match any known message."""
    return _adapter.validate_json(line)
