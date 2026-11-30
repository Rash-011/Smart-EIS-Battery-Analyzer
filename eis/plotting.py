"""Save a Nyquist + Bode figure of an analysis result as a PNG (needs matplotlib).

This is only a quick check for Step 2; the live graphs come in the Step 5 UI.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .analysis import AnalysisResult


def open_file(path: str) -> None:
    """Open a file with the computer's default program (e.g. Photos on Windows)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except OSError as exc:
        print(f"Could not open {path} automatically ({exc}); open it yourself.",
              file=sys.stderr)


def save_plot(analysis: AnalysisResult, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")  # no window needed, just write the file
    import matplotlib.pyplot as plt

    s = analysis.spectrum
    curve = analysis.fit_curve()
    fit_label = f"fit: {analysis.fit.model}" if analysis.fit else None

    fig, (ax_n, ax_m, ax_p) = plt.subplots(1, 3, figsize=(15, 4.6))
    title = f"EIS measurement {analysis.measurement_id or ''}".strip()
    fig.suptitle(title, fontsize=13)

    # Nyquist
    ax_n.plot(s.z_real * 1000, -s.z_imag * 1000, "o", color="#1f6feb", label="measured")
    if curve:
        ax_n.plot([x * 1000 for x in curve["z_real"]], [-y * 1000 for y in curve["z_imag"]],
                  "-", color="#d1495b", label=fit_label)
    ax_n.set_xlabel("Z_real (mΩ)")
    ax_n.set_ylabel("-Z_imag (mΩ)")
    ax_n.set_title("Nyquist")
    ax_n.set_aspect("equal", adjustable="datalim")
    ax_n.axhline(0, color="#999", lw=0.8)
    ax_n.grid(alpha=0.3)
    ax_n.legend()

    # Bode magnitude
    ax_m.semilogx(s.frequency_hz, s.magnitude * 1000, "o", color="#1f6feb", label="measured")
    if curve:
        ax_m.semilogx(curve["frequency_hz"], [m * 1000 for m in curve["magnitude_ohm"]],
                      "-", color="#d1495b", label=fit_label)
    ax_m.set_xlabel("Frequency (Hz)")
    ax_m.set_ylabel("|Z| (mΩ)")
    ax_m.set_title("Bode – magnitude")
    ax_m.grid(alpha=0.3, which="both")
    ax_m.legend()

    # Bode phase
    ax_p.semilogx(s.frequency_hz, s.phase_deg, "o", color="#1f6feb", label="measured")
    if curve:
        ax_p.semilogx(curve["frequency_hz"], curve["phase_deg"], "-", color="#d1495b",
                      label=fit_label)
    ax_p.set_xlabel("Frequency (Hz)")
    ax_p.set_ylabel("Phase (deg)")
    ax_p.set_title("Bode – phase")
    ax_p.grid(alpha=0.3, which="both")
    ax_p.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
