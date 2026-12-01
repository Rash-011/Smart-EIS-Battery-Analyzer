"""Live EIS plots (pyqtgraph - fast enough to redraw on every new point).

    NyquistPlot   -Z_imag versus Z_real (equal axis scales, the EIS convention)
    BodePlot      |Z| and phase versus frequency (log frequency axis), x axes linked
"""
from __future__ import annotations

from typing import List, Sequence

import pyqtgraph as pg
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QVBoxLayout, QWidget

from eis.impedance import ImpedancePoint

EMPTY_LOG_RANGE = (-1, 3)        # empty Bode plots show 0.1 Hz - 1 kHz (log10 units)
POINT_COLOR = "#1f77b4"          # blue: readable on light and dark backgrounds
LATEST_COLOR = "#ff7f0e"         # orange: the point that arrived last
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


def _style(plot: pg.PlotWidget) -> None:
    """Use the application's colours, so the plots follow a light or dark theme."""
    pal = plot.palette()
    plot.setBackground(pal.color(QPalette.ColorRole.Base))
    text = pal.color(QPalette.ColorRole.Text)
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(text))
        axis.setTextPen(pg.mkPen(text))
    plot.getPlotItem().titleLabel.setAttr("color", text.name())
    plot.showGrid(x=True, y=True, alpha=0.25)


def _point_curve(plot: pg.PlotWidget):
    return plot.plot([], [], pen=pg.mkPen(POINT_COLOR, width=2), symbol="o", symbolSize=8,
                     symbolBrush=POINT_COLOR, symbolPen=None)


def _latest_marker(plot: pg.PlotWidget):
    # a PlotDataItem (not a bare ScatterPlotItem) so it follows the plot's log mode
    return plot.plot([], [], pen=None, symbol="o", symbolSize=13,
                     symbolBrush=LATEST_COLOR, symbolPen=None)


class NyquistPlot(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Nyquist")
        self.setLabel("bottom", "Z_real (mΩ)")
        self.setLabel("left", "−Z_imag (mΩ)")
        _style(self)
        self.setAspectLocked(True)        # equal scales: a semicircle looks like a semicircle
        self.curve = _point_curve(self)
        self.latest = _latest_marker(self)
        self._labels: List[pg.TextItem] = []
        self.points: List[ImpedancePoint] = []

    def clear_points(self) -> None:
        self.points = []
        self.curve.setData([], [])
        self.latest.setData([], [])
        for label in self._labels:
            self.removeItem(label)
        self._labels = []

    def add_point(self, p: ImpedancePoint) -> None:
        self.points.append(p)
        self._redraw()

    def set_points(self, points: Sequence[ImpedancePoint]) -> None:
        self.clear_points()
        self.points = list(points)
        self._redraw()

    def _redraw(self) -> None:
        x = [p.z_real * MILLI for p in self.points]
        y = [-p.z_imag * MILLI for p in self.points]
        self.curve.setData(x, y)
        if self.points:
            self.latest.setData([x[-1]], [y[-1]])
        for label in self._labels:
            self.removeItem(label)
        self._labels = []
        if len(self.points) <= MAX_FREQUENCY_LABELS:
            color = self.palette().color(QPalette.ColorRole.Text)
            for p, xi, yi in zip(self.points, x, y):
                label = pg.TextItem(f"{p.frequency_hz:g} Hz", color=color, anchor=(-0.1, 1.1))
                label.setPos(xi, yi)
                self.addItem(label)
                self._labels.append(label)


class BodePlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.magnitude = pg.PlotWidget(title="Bode: |Z|",
                                       axisItems={"bottom": FrequencyAxis("bottom")})
        self.magnitude.setLabel("left", "|Z| (mΩ)")
        self.phase = pg.PlotWidget(title="Bode: phase",
                                   axisItems={"bottom": FrequencyAxis("bottom")})
        self.phase.setLabel("left", "Phase (°)")
        self.phase.setLabel("bottom", "Frequency (Hz)")
        for plot in (self.magnitude, self.phase):
            _style(plot)
            plot.setLogMode(x=True, y=False)
        self.phase.setXLink(self.magnitude)          # zooming one zooms the other
        self.magnitude_curve = _point_curve(self.magnitude)
        self.phase_curve = _point_curve(self.phase)
        self.magnitude_latest = _latest_marker(self.magnitude)
        self.phase_latest = _latest_marker(self.phase)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.magnitude)
        layout.addWidget(self.phase)
        self.points: List[ImpedancePoint] = []
        self.clear_points()

    def clear_points(self) -> None:
        self.points = []
        for item in (self.magnitude_curve, self.phase_curve, self.magnitude_latest,
                     self.phase_latest):
            item.setData([], [])
        self.magnitude.setXRange(*EMPTY_LOG_RANGE, padding=0.05)   # (turns auto-range off)

    def add_point(self, p: ImpedancePoint) -> None:
        self.points.append(p)
        self._redraw()

    def set_points(self, points: Sequence[ImpedancePoint]) -> None:
        self.points = list(points)
        self._redraw()

    def _redraw(self) -> None:
        pts = sorted(self.points, key=lambda p: p.frequency_hz)    # lines left -> right
        f = [p.frequency_hz for p in pts]
        self.magnitude_curve.setData(f, [p.magnitude * MILLI for p in pts])
        self.phase_curve.setData(f, [p.phase_deg for p in pts])
        if self.points:
            for plot in (self.magnitude, self.phase):
                plot.enableAutoRange()          # zoom to the data again
            last = self.points[-1]
            self.magnitude_latest.setData([last.frequency_hz], [last.magnitude * MILLI])
            self.phase_latest.setData([last.frequency_hz], [last.phase_deg])
        else:
            self.magnitude_latest.setData([], [])
            self.phase_latest.setData([], [])
