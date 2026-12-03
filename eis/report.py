"""PDF battery health report for one saved measurement.

    create_report(db, measurement_id, "report.pdf")      # from the database
    build_report(stored_measurement, "report.pdf")       # from a StoredMeasurement

Contents: health summary (SOH / SOC / RUL with typical errors and a plain-language
verdict), battery and measurement details, Nyquist + Bode plots with the fitted curve,
equivalent-circuit results, the SOH history of the same battery, the measured data and
how the values were obtained.

Charts are drawn with matplotlib, the PDF is laid out with reportlab. The DejaVu fonts
that come with matplotlib are embedded, so symbols such as Ω, ° and ± print correctly.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .analysis import fit_curve_from_dict
from .health import SOH_END_OF_LIFE, SOH_GOOD, soh_status, summary_sentences
from .storage import EISDatabase, MeasurementSummary, StoredMeasurement, to_local_time

# colours (also used for the charts)
INK = "#0f172a"
MUTED = "#64748b"
ACCENT = "#0284c7"
FIT = "#f97316"
LINE = "#e2e8f0"
PANEL = "#f1f5f9"
LEVEL_COLORS = {"good": "#16a34a", "ageing": "#d97706", "replace": "#dc2626",
                "unknown": "#64748b"}
LEVEL_BACKGROUNDS = {"good": "#f0fdf4", "ageing": "#fffbeb", "replace": "#fef2f2",
                     "unknown": "#f8fafc"}


class ReportError(Exception):
    pass


@dataclass
class _Fonts:
    regular: str = "Helvetica"
    bold: str = "Helvetica-Bold"


_FONTS: Optional[_Fonts] = None


def _fonts() -> _Fonts:
    """Register DejaVu Sans (shipped with matplotlib) once; fall back to Helvetica."""
    global _FONTS
    if _FONTS is None:
        _FONTS = _Fonts()
        try:
            import matplotlib
            from reportlab.lib.fonts import addMapping
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            pdfmetrics.registerFont(TTFont("DejaVu", str(folder / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(folder / "DejaVuSans-Bold.ttf")))
            for bold, italic, name in ((0, 0, "DejaVu"), (1, 0, "DejaVu-Bold"),
                                       (0, 1, "DejaVu"), (1, 1, "DejaVu-Bold")):
                addMapping("DejaVu", bold, italic, name)
            _FONTS = _Fonts("DejaVu", "DejaVu-Bold")
        except Exception:                     # missing font files: still make a report
            pass
    return _FONTS


# ------------------------------------------------------------------ public API

def create_report(db: EISDatabase, measurement_id: int, path) -> Path:
    """Load a measurement (and its battery's history) from the database and write the PDF."""
    m = db.get_measurement(measurement_id)
    if m is None:
        raise ReportError(f"Measurement #{measurement_id} not found")
    history = db.list_measurements(battery_id=m.battery_id, limit=500) if m.battery_id else []
    return build_report(m, path, history=history)


def build_report(m: StoredMeasurement, path, *,
                 history: Sequence[MeasurementSummary] = (),
                 model_cards: Optional[Dict[str, dict]] = None) -> Path:
    if not m.points:
        raise ReportError(f"Measurement #{m.id} has no data points")
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    fonts = _fonts()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prediction = m.predictions[0]["details"] if m.predictions else None
    if model_cards is None:
        model_cards = _load_model_cards()

    # --- styles
    def style(name, size=9.5, leading=None, color=INK, bold=False, **kw):
        return ParagraphStyle(name, fontName=fonts.bold if bold else fonts.regular,
                              fontSize=size, leading=leading or size * 1.35,
                              textColor=colors.HexColor(color), **kw)
    s_title = style("title", 20, bold=True)
    s_sub = style("sub", 10, color=MUTED)
    s_h2 = style("h2", 12.5, bold=True, spaceBefore=10, spaceAfter=5)
    s_body = style("body", 9.5)
    s_small = style("small", 8, color=MUTED)
    s_cell = style("cell", 8.5)
    s_cell_b = style("cellb", 8.5, bold=True)
    s_kpi_label = style("kpil", 7.5, color=MUTED, bold=True, alignment=TA_CENTER)
    s_kpi_note = style("kpin", 8, color=MUTED, alignment=TA_CENTER)

    def p(text, st=s_body):
        return Paragraph(text, st)

    page_w = A4[0] - 36 * mm
    story: List[Any] = []

    # --- title
    battery = m.battery_name or "Unnamed battery"
    story += [p("Battery Health Report", s_title), Spacer(1, 2),
              p(f"{_esc(battery)} &nbsp;·&nbsp; measurement #{m.id} &nbsp;·&nbsp; "
                f"{to_local_time(m.measured_at)}", s_sub), Spacer(1, 10)]

    # --- KPI tiles
    story.append(_kpi_table(prediction, page_w, p, style, s_kpi_label, s_kpi_note, colors))
    story.append(Spacer(1, 8))

    # --- verdict
    verdict = Table([[p(_esc(t)) ] for t in summary_sentences(prediction)], colWidths=[page_w])
    verdict.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PANEL)),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, -1), (-1, -1), 7)]))
    story += [verdict]

    # --- details
    story.append(p("Battery and measurement", s_h2))
    f = np.array([pt.frequency_hz for pt in m.points])
    rows = [
        ("Battery", battery),
        ("Battery type (model profile)", _profile_text(prediction)),
        ("Prediction reliability", _reliability_text(prediction)),
        ("Measured at", to_local_time(m.measured_at)),
        ("Source", m.source or "-"),
        ("Battery voltage", _num(m.battery_voltage_v, "{:.2f} V")),
        ("Temperature", _num(m.temperature_c, "{:.1f} °C")),
        ("Frequencies", f"{len(f)} points, {f.max():g} Hz → {f.min():g} Hz"),
        ("Status", m.status + (f", {m.skipped_lines} invalid line(s) skipped"
                               if m.skipped_lines else "")),
    ]
    if m.notes:
        rows.append(("Notes", m.notes))
    story.append(_kv_table(rows, page_w, p, s_cell, s_cell_b, colors))

    # --- charts
    fit = (m.analysis or {}).get("fit")
    story.append(p("Impedance spectrum", s_h2))
    story.append(Image(io.BytesIO(_spectrum_png(m.points, fit)), width=page_w,
                       height=page_w * 0.46))
    story.append(p("Measured points (blue) and the fitted equivalent circuit (orange). "
                   "Left: Nyquist plot, right: Bode plots. Impedance in mΩ.", s_small))

    # --- analysis
    story += _analysis_section(m.analysis, page_w, p, s_h2, s_cell, s_cell_b, s_small, colors,
                               KeepTogether, Table, TableStyle)

    # --- SOH history of this battery
    trend = [h for h in history if h.soh_percent is not None]
    if len(trend) >= 2:
        story.append(KeepTogether([
            p(f"State-of-health history of {_esc(battery)}", s_h2),
            Image(io.BytesIO(_history_png(trend, m.id)), width=page_w, height=page_w * 0.26),
            p(f"Every saved measurement of this battery. Dashed lines: {SOH_GOOD:.0f} % (good) "
              f"and {SOH_END_OF_LIFE:.0f} % (end of life). '~' values were approximate.",
              s_small)]))

    # --- measured data
    data = [["Frequency (Hz)", "Z_real (mΩ)", "Z_imag (mΩ)", "|Z| (mΩ)", "Phase (°)"]]
    for pt in m.points:
        data.append([f"{pt.frequency_hz:g}", f"{pt.z_real * 1e3:.3f}", f"{pt.z_imag * 1e3:.3f}",
                     f"{pt.magnitude * 1e3:.3f}", f"{pt.phase_deg:.2f}"])
    t = Table(data, colWidths=[page_w / 5] * 5, repeatRows=1)
    t.setStyle(_grid_style(colors, fonts, header=True, align_right=True))
    story += [p("Measured data", s_h2), t]

    # --- method
    story.append(p("How the values were obtained", s_h2))
    for text in _method_text(prediction, model_cards):
        story.append(p(text, s_small))
        story.append(Spacer(1, 2))

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(ACCENT))
        canvas.rect(0, A4[1] - 6 * mm, A4[0], 6 * mm, stroke=0, fill=1)
        canvas.setFont(fonts.regular, 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(18 * mm, 10 * mm, f"EIS Battery Analyzer {__version__}  ·  generated "
                                            f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title=f"Battery Health Report - {battery}",
                            author=f"EIS Battery Analyzer {__version__}",
                            subject=f"Measurement #{m.id}")
    try:
        doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    except PermissionError as exc:
        raise ReportError(f"Cannot write {path} - is it open in a PDF viewer?") from exc
    return path


# ------------------------------------------------------------------ building blocks

def _kpi_table(prediction, page_w, p, style, s_label, s_note, colors):
    preds = (prediction or {}).get("predictions") or {}
    unavailable = (prediction or {}).get("unavailable") or {}
    from reportlab.lib.enums import TA_CENTER
    cells, backgrounds = [], []
    for key, title in (("soh_percent", "STATE OF HEALTH"), ("soc_percent", "STATE OF CHARGE"),
                       ("rul_cycles", "REMAINING USEFUL LIFE")):
        d = preds.get(key)
        if d is None:
            level = "unknown"
            value_text = "—"
            note = "no model for this battery type" if key in unavailable else "not available"
            badge = ""
        else:
            level = soh_status(d["value"]).level if key == "soh_percent" else "unknown"
            unit = " cycles" if d.get("unit") == "cycles" else " %"
            value_text = (f"{d['value']:.0f}" if unit == " cycles" else f"{d['value']:.1f}") + unit
            err = d.get("expected_error")
            note = "" if err is None else (f"typical error ±{err:.0f} cycles" if unit == " cycles"
                                           else f"typical error ±{err:.1f} %")
            badge = soh_status(d["value"]).label.upper() if key == "soh_percent" else ""
            if not d.get("reliable", True):
                badge = (badge + " · " if badge else "") + "APPROXIMATE"
        color = LEVEL_COLORS[level] if key == "soh_percent" else (ACCENT if d else MUTED)
        s_value = style(f"kv{key}", 22, bold=True, color=color, alignment=TA_CENTER)
        s_badge = style(f"kb{key}", 7.5, bold=True, color=color, alignment=TA_CENTER)
        cells.append([p(title, s_label), p(value_text, s_value), p(note, s_note),
                      p(badge or "&nbsp;", s_badge)])
        backgrounds.append(LEVEL_BACKGROUNDS[level] if key == "soh_percent" else PANEL)
    from reportlab.platypus import Table, TableStyle
    t = Table([cells], colWidths=[page_w / 3] * 3)
    cmds = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LINEAFTER", (0, 0), (1, 0), 3, colors.white)]
    for i, bg in enumerate(backgrounds):
        cmds.append(("BACKGROUND", (i, 0), (i, 0), colors.HexColor(bg)))
    t.setStyle(TableStyle(cmds))
    return t


def _kv_table(rows, page_w, p, s_cell, s_cell_b, colors):
    from reportlab.platypus import Table, TableStyle
    t = Table([[p(_esc(k), s_cell_b), p(_esc(str(v)), s_cell)] for k, v in rows],
              colWidths=[page_w * 0.32, page_w * 0.68])
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _grid_style(colors, fonts, header=True, align_right=False):
    from reportlab.platypus import TableStyle
    cmds = [("FONTNAME", (0, 0), (-1, -1), fonts.regular), ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if align_right:
        cmds.append(("ALIGN", (0, 0), (-1, -1), "RIGHT"))
    if header:
        cmds += [("FONTNAME", (0, 0), (-1, 0), fonts.bold),
                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PANEL)),
                 ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK))]
    return TableStyle(cmds)


def _analysis_section(analysis, page_w, p, s_h2, s_cell, s_cell_b, s_small, colors,
                      KeepTogether, Table, TableStyle):
    head = p("Equivalent-circuit analysis", s_h2)
    if not analysis:
        return [head, p("The spectrum could not be analysed.", s_cell)]
    out = []
    fonts = _fonts()
    fit = analysis.get("fit")
    feats = analysis.get("features") or {}
    if fit:
        out.append(p(f"<b>Model:</b> {_esc(fit['model'])} &nbsp;—&nbsp; {_esc(fit['description'])}"
                     f" &nbsp;&nbsp; <b>fit error:</b> {fit['rel_error_pct']:.2f} %"
                     + (f" &nbsp;&nbsp; <b>time constant:</b> {fit['tau_s'] * 1e3:.3g} ms"
                        if fit.get("tau_s") else ""), s_cell))
        out.append(Spacer_(4))
        rows = [["Parameter", "Value", "± std. error", "Unit"]]
        for name, value in fit["params"].items():
            sd = (fit.get("std_errors") or {}).get(name)
            rows.append([name, f"{value:.5g}", "-" if sd is None else f"{sd:.3g}",
                         (fit.get("units") or {}).get(name, "")])
        t = Table(rows, colWidths=[page_w * 0.2, page_w * 0.3, page_w * 0.3, page_w * 0.2])
        t.setStyle(_grid_style(colors, fonts))
        out.append(t)
    else:
        out.append(p("No equivalent circuit could be fitted.", s_cell))
    nice = [("rs_estimate_ohm", "Ohmic resistance Rs (estimate)", 1e3, "mΩ"),
            ("rct_estimate_ohm", "Charge-transfer resistance Rct (estimate)", 1e3, "mΩ"),
            ("peak_frequency_hz", "Semicircle peak frequency", 1, "Hz"),
            ("tau_estimate_s", "Time constant (estimate)", 1e3, "ms"),
            ("min_phase_deg", "Minimum phase", 1, "°")]
    rows = [[label, f"{feats[key] * scale:.4g} {unit}"] for key, label, scale, unit in nice
            if feats.get(key) is not None]
    if rows:
        t = Table(rows, colWidths=[page_w * 0.5, page_w * 0.5])
        t.setStyle(_grid_style(colors, fonts, header=False))
        out += [Spacer_(6), t]
    notes = list(analysis.get("warnings") or []) + list(analysis.get("notes") or [])
    if notes:
        out.append(Spacer_(4))
        out.append(p("Notes: " + "; ".join(_esc(n) for n in notes[:6]), s_small))
    return [KeepTogether([head] + out)]


def Spacer_(h):
    from reportlab.platypus import Spacer
    return Spacer(1, h)


def _method_text(prediction, cards: Dict[str, dict]) -> List[str]:
    out = ["<b>Measurement and analysis.</b> The impedance Z = V / I was measured with a small "
           "AC current at each frequency (electrochemical impedance spectroscopy, EIS); the "
           "battery should rest for 30-60 minutes first and be connected with 4 wires. Several "
           "equivalent circuits (Randles, CPE, Warburg, inductance) were fitted by non-linear "
           "least squares and the best one was chosen with the AICc criterion."]
    preds = (prediction or {}).get("predictions") or {}
    if preds:
        by_data: Dict[str, List[str]] = {}
        for d in preds.values():
            card = cards.get(d.get("model"), {})
            desc = (card.get("battery_profile") or {}).get("description") or \
                (card.get("training_data") or {}).get("description", "")
            by_data.setdefault(desc, []).append(f"{d['model']} v{d['model_version']}")
        trained = "; ".join(f"{', '.join(models)}" + (f" - trained on {desc}" if desc else "")
                            for desc, models in by_data.items())
        out.append("<b>Predictions.</b> Machine-learning models (Extra Trees) estimate the values "
                   "from features of the spectrum. The 'typical error' is the mean absolute error "
                   "on batteries the model never saw (leave-one-cell-out validation). A model is "
                   "only valid for the battery type it was trained on; values are marked "
                   f"APPROXIMATE when the battery lies outside that training data. Models: "
                   f"{_esc(trained)}.")
    out.append("<b>Note.</b> These results support decisions but are not a certified capacity "
               "test. Confirm with a full charge/discharge capacity test before safety-critical "
               "decisions.")
    return out


def _load_model_cards() -> Dict[str, dict]:
    try:
        from .prediction import default_models_dir
        cards = {}
        for f in Path(default_models_dir()).glob("*/model_card.json"):
            card = json.loads(f.read_text(encoding="utf-8"))
            cards[card.get("name", f.parent.name)] = card
        return cards
    except Exception:
        return {}


def _profile_text(prediction) -> str:
    if not prediction or not prediction.get("profile_name"):
        return "-"
    how = "auto-selected" if prediction.get("auto_selected", True) else "chosen by the user"
    return f"{prediction['profile_name']} ({how})"


def _reliability_text(prediction) -> str:
    if not prediction or not prediction.get("predictions"):
        return "-"
    if prediction.get("reliable", True):
        return "Reliable - the battery matches the model's training data"
    return "APPROXIMATE - the battery does not look like the model's training data"


def _num(value, fmt) -> str:
    return "-" if value is None else fmt.format(value)


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ------------------------------------------------------------------ charts (matplotlib)

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buf.getvalue()


def _spectrum_png(points, fit) -> bytes:
    plt = _mpl()
    f = np.array([p.frequency_hz for p in points])
    z = np.array([complex(p.z_real, p.z_imag) for p in points]) * 1e3
    order = np.argsort(f)
    fig = plt.figure(figsize=(7.4, 3.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], hspace=0.12, wspace=0.28)
    ax_n = fig.add_subplot(gs[:, 0])
    ax_m = fig.add_subplot(gs[0, 1])
    ax_p = fig.add_subplot(gs[1, 1], sharex=ax_m)
    zf = None
    if fit:
        ff = np.logspace(np.log10(f.min()), np.log10(f.max()), 200)
        zf_ = fit_curve_from_dict(fit, ff)
        if zf_ is not None:
            zf = (ff, zf_ * 1e3)
    if zf is not None:
        ax_n.plot(zf[1].real, -zf[1].imag, color=FIT, lw=1.6, label=f"fit ({fit['model']})")
        ax_m.semilogx(zf[0], np.abs(zf[1]), color=FIT, lw=1.4)
        ax_p.semilogx(zf[0], np.degrees(np.angle(zf[1])), color=FIT, lw=1.4)
    ax_n.plot(z.real, -z.imag, "o", color=ACCENT, ms=4.5, label="measured")
    if len(f) <= 10:
        span = max(np.ptp(z.real), np.ptp(z.imag), 1e-12)
        last = None
        for fi, zi in sorted(zip(f, z), key=lambda t: -t[0]):
            if last is None or abs(zi - last) > 0.10 * span:
                ax_n.annotate(f"{fi:g} Hz", (zi.real, -zi.imag), fontsize=6, color=MUTED,
                              xytext=(4, 3), textcoords="offset points")
                last = zi
    ax_n.set_aspect("equal", adjustable="datalim")
    ax_n.set(xlabel="Z_real (mΩ)", ylabel="−Z_imag (mΩ)", title="Nyquist")
    ax_n.legend(fontsize=6.5, frameon=False, loc="best")
    ax_m.semilogx(f[order], np.abs(z[order]), "o-", color=ACCENT, ms=3.5, lw=1)
    ax_p.semilogx(f[order], np.degrees(np.angle(z[order])), "o-", color=ACCENT, ms=3.5, lw=1)
    ax_m.set(ylabel="|Z| (mΩ)", title="Bode")
    ax_p.set(xlabel="Frequency (Hz)", ylabel="Phase (°)")
    plt.setp(ax_m.get_xticklabels(), visible=False)
    return _png(fig)


def _history_png(trend: Sequence[MeasurementSummary], current_id: int) -> bytes:
    plt = _mpl()
    rows = sorted(trend, key=lambda h: h.measured_at)
    t = [datetime.fromisoformat(h.measured_at).astimezone() for h in rows]
    soh = [h.soh_percent for h in rows]
    fig, ax = plt.subplots(figsize=(7.4, 1.9))
    ax.axhspan(0, SOH_END_OF_LIFE, color=LEVEL_BACKGROUNDS["replace"], zorder=0)
    ax.axhline(SOH_GOOD, color=LEVEL_COLORS["good"], ls="--", lw=0.8)
    ax.axhline(SOH_END_OF_LIFE, color=LEVEL_COLORS["replace"], ls="--", lw=0.8)
    ax.plot(t, soh, "-", color=ACCENT, lw=1.2)
    for ti, h in zip(t, rows):
        approx = "soh_percent" in h.approximate
        ax.plot([ti], [h.soh_percent], "o", ms=6 if h.id == current_id else 4,
                mfc="white" if approx else (FIT if h.id == current_id else ACCENT),
                mec=FIT if h.id == current_id else ACCENT)
    lo = min(min(soh), SOH_END_OF_LIFE) - 3
    ax.set_ylim(lo, max(max(soh), 100) + 2)
    if (t[-1] - t[0]).total_seconds() < 600:          # measurements minutes apart: widen the axis
        from datetime import timedelta
        ax.set_xlim(t[0] - timedelta(minutes=5), t[-1] + timedelta(minutes=5))
    ax.set_ylabel("SOH (%)")
    import matplotlib.dates as mdates
    local = datetime.now().astimezone().tzinfo           # show this computer's local time
    locator = mdates.AutoDateLocator(maxticks=7, tz=local)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=local))
    return _png(fig)
