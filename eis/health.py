"""Plain-language interpretation of SOH / SOC / RUL - shared by the UI and the PDF report,
so both always say the same thing.

SOH levels (capacity now / capacity when new):
    >= 90 %   good       normal use
    80-90 %   ageing     noticeably less capacity; keep monitoring
    <  80 %   replace    end of life by the usual definition (80 % of the original capacity)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

SOH_GOOD = 90.0
SOH_END_OF_LIFE = 80.0


@dataclass(frozen=True)
class Status:
    level: str        # "good" / "ageing" / "replace" / "unknown"
    label: str        # short text for a badge
    advice: str       # one sentence for the user


def soh_status(soh: Optional[float]) -> Status:
    if soh is None:
        return Status("unknown", "No SOH", "No state-of-health model for this battery type.")
    if soh >= SOH_GOOD:
        return Status("good", "Good", "The battery is in good condition.")
    if soh >= SOH_END_OF_LIFE:
        return Status("ageing", "Ageing",
                      "The battery has lost noticeable capacity; keep monitoring it.")
    return Status("replace", "Replace",
                  f"Below {SOH_END_OF_LIFE:.0f} % - end of life by the usual definition; "
                  "plan to replace the battery.")


def summary_sentences(prediction: Optional[Dict[str, Any]]) -> List[str]:
    """Sentences explaining a saved prediction report (PredictionReport.to_dict())."""
    if not prediction or not prediction.get("predictions"):
        return ["No prediction is available for this measurement."]
    preds = prediction["predictions"]
    out = []
    soh = preds.get("soh_percent")
    if soh:
        st = soh_status(soh["value"])
        out.append(f"State of health {soh['value']:.1f} %{_err(soh)}: {st.label.lower()}. "
                   f"The battery holds about {soh['value']:.0f} % of its original capacity. "
                   f"{st.advice}")
    soc = preds.get("soc_percent")
    if soc:
        out.append(f"State of charge {soc['value']:.0f} %{_err(soc)} at the time of the "
                   "measurement.")
    rul = preds.get("rul_cycles")
    if rul:
        out.append(f"About {rul['value']:.0f} charge/discharge cycles{_err(rul)} remain until "
                   f"the capacity falls below {SOH_END_OF_LIFE:.0f} %.")
    missing = [d for d in (prediction.get("unavailable") or {}).values()
               if d.startswith("no model")]
    if missing:
        names = [_LABELS[k] for k, d in prediction["unavailable"].items()
                 if d.startswith("no model") and k in _LABELS]
        out.append(f"{' and '.join(names)} cannot be predicted for this battery type "
                   "(no training data).")
    if not prediction.get("reliable", True):
        out.append("WARNING: this battery does not look like the batteries the model was "
                   "trained on - the values are approximate only.")
    return out


_LABELS = {"soh_percent": "State of health", "soc_percent": "State of charge",
           "rul_cycles": "Remaining useful life"}


def _err(p: Dict[str, Any]) -> str:
    e = p.get("expected_error")
    if e is None:
        return ""
    return f" (typical error ±{e:.0f} cycles)" if p.get("unit") == "cycles" else f" (±{e:.1f} %)"
