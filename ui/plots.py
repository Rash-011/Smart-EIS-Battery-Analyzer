"""Live EIS plots (pyqtgraph - fast enough to redraw on every new point).

    NyquistPlot   -Z_imag versus Z_real (equal axis scales, the EIS convention)
    BodePlot      |Z| and phase versus frequency (log frequency axis), x axes linked

Both show the measured points, the latest point while a sweep runs, and the fitted
equivalent circuit after the analysis. Colours come from ui.theme.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from eis.impedance import ImpedancePoint

from . import theme

EMPTY_LOG_RANGE = (-1, 3)        # empty Bode plots show 0.1 Hz - 1 kHz (log10 units)
MILLI = 1e3                      # all impedances are shown in mOhm (like the points table);
                                 # one fixed unit on both Nyquist axes keeps them comparable
MAX_FREQUENCY_LABELS = 10        # label every point in the Nyquist plot up to this many


class FrequencyAxis(pg.AxisItem):
    """Log frequency axis labelled 0.1, 1, 10, 100, 1000 (pyqtgraph would also label
    every minor tick as 2·10¹, 3·10¹ ... which overlap)."""

    def logTickStrings(self, values, scale, spacing):
        decades = [abs(v - round(v)) < 1e-6 for v in values]
        if any(decades):
            return [f"{10 ** round(v):g}" if d else "" for v, d in zip(values, decades)]
        return [f"{10 ** v:.3g}" for v in values]          # zoomed inside one decade


class _ThemedPlot:
    """Mixin: create the curves of one plot and restyle them when the theme changes."""

    def _make_items(self, plot: pg.PlotWidget):
        plot.showGrid(x=True, y=True, alpha=0.18)
        plot.setMenuEnabled(False)
        fit = plot.plot([], [])
        points = plot.plot([], [])
        latest = plot.plot([], [], pen=None)       # PlotDataItem: follows the log mode
        return fit, points, latest

    @staticmethod
    def _style_plot(plot: pg.PlotWidget, items) -> None:
        t = theme.current()
        plot.setBackground(t["plot_bg"])
        for name in ("left", "bottom"):
            axis = plot.getAxis(name)
            axis.setPen(pg.mkPen(t["border"]))
            axis.setTextPen(pg.mkPen(t["muted"]))
        fit, points, latest = items
        fit.setPen(pg.mkPen(t["fit"], width=2.2))
        points.setPen(pg.mkPen(t["point"], width=1.6))
        points.setSymbol("o")
        points.setSymbolSize(8)
        points.setSymbolBrush(t["point"])
        points.setSymbolPen(None)
        latest.setSymbol("o")
        latest.setSymbolSize(14)
        latest.setSymbolBrush(t["latest"])
        latest.setSymbolPen(None)


class NyquistPlot(pg.PlotWidget, _ThemedPlot):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLabel("bottom", "Z_real (mΩ)")
        self.setLabel("left", "−Z_imag (mΩ)")
        self.setAspectLocked(True)        # equal scales: a semicircle looks like a semicircle
        self.getPlotItem().setDefaultPadding(0.1)    # room for the frequency labels
        self.fit_curve, self.curve, self.latest = self._make_items(self)
        self._labels: List[pg.TextItem] = []
        self.points: List[ImpedancePoint] = []
        self.show_latest = False          # only while a sweep is running
        self.apply_theme()

    def apply_theme(self) -> None:
        self._style_plot(self, (self.fit_curve, self.curve, self.latest))
        self._redraw()

    def clear_points(self) -> None:
        self.points = []
        self.show_latest = False
        self.fit_curve.setData([], [])
        self._redraw()

    def add_point(self, p: ImpedancePoint) -> None:
        self.points.append(p)
        self.show_latest = True
        self._redraw()

    def set_points(self, points: Sequence[ImpedancePoint]) -> None:
        self.points = list(points)
        self.show_latest = False
        self._redraw()

    def hide_latest(self) -> None:
        self.show_latest = False
        self.latest.setData([], [])

    def set_fit(self, z: Optional[np.ndarray]) -> None:
        """Fitted impedance (complex array, ohm) or None to remove it."""
        if z is None:
            self.fit_curve.setData([], [])
        else:
            self.fit_curve.setData(z.real * MILLI, -z.imag * MILLI)

    def _redraw(self) -> None:
        x = [p.z_real * MILLI for p in self.points]
        y = [-p.z_imag * MILLI for p in self.points]
        self.curve.setData(x, y)
        self.latest.setData(x[-1:] if self.show_latest else [], y[-1:] if self.show_latest else [])
        for label in self._labels:
            self.removeItem(label)
        self._labels = []
        if 0 < len(self.points) <= MAX_FREQUENCY_LABELS:
            color = theme.current()["muted"]
            for p, xi, yi in zip(self.points, x, y):
                label = pg.TextItem(f"{p.frequency_hz:g} Hz", color=color, anchor=(-0.1, 1.1))
                label.setPos(xi, yi)
                self.addItem(label)
                self._labels.append(label)


class BodePlot(QWidget, _ThemedPlot):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.magnitude = pg.PlotWidget(axisItems={"bottom": FrequencyAxis("bottom")})
        self.magnitude.setLabel("left", "|Z| (mΩ)")
        self.phase = pg.PlotWidget(axisItems={"bottom": FrequencyAxis("bottom")})
        self.phase.setLabel("left", "Phase (°)")
        self.phase.setLabel("bottom", "Frequency (Hz)")
        for plot in (self.magnitude, self.phase):
            plot.setLogMode(x=True, y=False)
        self.phase.setXLink(self.magnitude)          # zooming one zooms the other
        self.magnitude_items = self._make_items(self.magnitude)
        self.phase_items = self._make_items(self.phase)
        self.magnitude_fit, self.magnitude_curve, self.magnitude_latest = self.magnitude_items
        self.phase_fit, self.phase_curve, self.phase_latest = self.phase_items
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.magnitude)
        layout.addWidget(self.phase)
        self.points: List[ImpedancePoint] = []
        self.show_latest = False
        self.apply_theme()
        self.clear_points()

    def apply_theme(self) -> None:
        self._style_plot(self.magnitude, self.magnitude_items)
        self._style_plot(self.phase, self.phase_items)
        if not self.show_latest:
            self.hide_latest()

    def clear_points(self) -> None:
        self.points = []
        self.show_latest = False
        for item in self.magnitude_items + self.phase_items:
            item.setData([], [])
        self.magnitude.setXRange(*EMPTY_LOG_RANGE, padding=0.05)   # (turns auto-range off)

    def add_point(self, p: ImpedancePoint) -> None:
        self.points.append(p)
        self.show_latest = True
        self._redraw()

    def set_points(self, points: Sequence[ImpedancePoint]) -> None:
        self.points = list(points)
        self.show_latest = False
        self._redraw()

    def hide_latest(self) -> None:
        self.show_latest = False
        self.magnitude_latest.setData([], [])
        self.phase_latest.setData([], [])

    def set_fit(self, f: Optional[np.ndarray], z: Optional[np.ndarray]) -> None:
        if f is None or z is None:
            self.magnitude_fit.setData([], [])
            self.phase_fit.setData([], [])
            return
        self.magnitude_fit.setData(f, np.abs(z) * MILLI)
        self.phase_fit.setData(f, np.degrees(np.angle(z)))

    def _redraw(self) -> None:
        pts = sorted(self.points, key=lambda p: p.frequency_hz)    # lines left -> right
        f = [p.frequency_hz for p in pts]
        self.magnitude_curve.setData(f, [p.magnitude * MILLI for p in pts])
        self.phase_curve.setData(f, [p.phase_deg for p in pts])
        if self.points:
            for plot in (self.magnitude, self.phase):
                plot.enableAutoRange()          # zoom to the data again
        if self.points and self.show_latest:
            last = self.points[-1]
            self.magnitude_latest.setData([last.frequency_hz], [last.magnitude * MILLI])
            self.phase_latest.setData([last.frequency_hz], [last.phase_deg])
        else:
            self.hide_latest()
