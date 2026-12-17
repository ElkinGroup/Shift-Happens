"""The drawing surface of the NMR viewer: MestReNova's mouse and key gestures, contour geometry and the numeric helpers.

Nothing here knows the session. ``NMRCanvas`` holds the main plot and, for a 2D map, the two plots that carry 1D
traces on its axes; ``NMRViewBox`` turns the mouse into zooming, panning, clicks and dragged regions.
"""
from __future__ import annotations

import math
import os
import threading
from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLineF, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPixmap, QPolygonF, QRegion, QTransform
from PySide6.QtWidgets import QGraphicsItem, QLayout, QWidgetItem
from shiboken6 import isValid

from ...spectral_screen import noise_rows, noise_sd
from ..fonts import figure_font
from ..theme import COLORS, GAP, GAP_SMALL, marker, marker_pixmap
from .viewer_tools import TOOL_KEYS

INK, MUTED, FAINT = COLORS["grey_800"], COLORS["grey_600"], COLORS["grey_400"]
CHEMIST = COLORS["teal"]      # what the chemist marked: a picked peak, a measured distance, the phase pivot
SELECTED = COLORS["brand_deep"]   # what is selected, by the theme's rule: the selected peak's ring, band and lines
# One colour per timepoint, in the timepoints' order; each trace is also named at its baseline. None is a compound's
# marker colour (``theme.MARKER_COLOURS``), and the first three, which most experiments stop at, are the palette's
# furthest from the markers and from each other. No grey after the first: the slate marker's line is a grey.
TRACE_COLORS = (INK, COLORS["magenta"], COLORS["green"], COLORS["blue"], COLORS["purple"])

TOOLS = ("zoom", "pan", "select", "pick", "integrate", "measure")
SIDE = 84          # pixels a 1D trace takes on an axis of a 2D map
AXIS_HEIGHT, AXIS_WIDTH = 38, 48


def lighter(color, share=.55):
    """``color`` mixed with white, for the negative contours of a map."""
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(v + (255 - v) * share):02x}" for v in (red, green, blue))


class WrapLayout(QLayout):
    """Widgets side by side in rows that wrap where the width ends, each centred on its row's height: a narrow viewer
    has more rows of buttons and no word is cut."""

    def __init__(self, parent=None, gap=GAP):
        super().__init__(parent)
        self.items, self.gap = [], gap
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self.items.append(item)

    def insertWidget(self, index, widget):
        """Put ``widget`` at ``index`` in the row instead of at its end."""
        self.addChildWidget(widget)
        self.items.insert(index, QWidgetItem(widget))
        self.invalidate()

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, True)

    def sizeHint(self):
        """All in one row: the width a row beside other widgets asks for while there is room."""
        hints = [item.sizeHint() for item in self.items if not item.isEmpty()]
        return QSize(sum(hint.width() for hint in hints) + self.gap * max(0, len(hints) - 1),
                     max((hint.height() for hint in hints), default=0))

    def minimumSize(self):
        """The widest widget: narrower than that a word would be cut."""
        hints = [item.sizeHint() for item in self.items if not item.isEmpty()]
        return QSize(max((hint.width() for hint in hints), default=0), max((hint.height() for hint in hints), default=0))

    def _place(self, rect, apply):
        """Lay the widgets that are not hidden out in ``rect`` (when ``apply``); returns the height they take."""
        rows, x = [[]], 0
        for item in self.items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            hint.setWidth(min(hint.width(), rect.width()))   # never wider than the row: such a widget shortens itself
            if rows[-1] and x + hint.width() > rect.width():
                rows.append([])
                x = 0
            rows[-1].append((item, x, hint))
            x += hint.width() + self.gap
        y = rect.y()
        for row in rows:
            height = max((hint.height() for _, _, hint in row), default=0)
            for item, x, hint in row if apply else ():
                item.setGeometry(QRect(rect.x() + x, y + (height - hint.height()) // 2, hint.width(), hint.height()))
            y += height + self.gap
        return max(0, y - self.gap - rect.y())


class NMRViewBox(pg.ViewBox):
    """Drag to zoom, wheel for intensity, pan, fit and a history of views; clicks and other drags are reported.

    The history holds display ranges only; it never touches the spectral arrays.
    """

    navigation_changed = Signal()
    remembered = Signal(object, object)                       # the view before and the new one, for the viewer's undo
    tool_changed = Signal()
    clicked = Signal(float, float, bool)                      # view x and y; True for the right button
    dragged = Signal(str, float, float, float, float, bool)   # tool, start x and y, end x and y, finished
    wheeled = Signal(float, bool)                             # above 1 means taller; True with Shift held
    fitted = Signal()

    def __init__(self):
        super().__init__(enableMenu=False)
        self.tool = "zoom"
        self.zoom_mode = 0
        self.pan_axis = None
        self.space_pan = False
        self.dimension = 1
        self.history = []
        self.history_index = -1
        self.full_range = None
        self._drag_tool = "zoom"
        self.edge_at = None   # the viewer's: (view x, view y) -> the integral end under that place, or None
        self.edge = None      # the integral end being dragged
        self.update_cursor()

    def reset_navigation(self, dimension, full_range):
        """Start a new history for a spectrum whose whole extent is ``full_range``."""
        self.dimension = dimension
        self.zoom_mode = 0 if dimension == 1 else 2
        self.full_range = [list(axis) for axis in full_range]
        self.history, self.history_index = [], -1
        self.remember()

    def remember(self):
        current = [list(r) for r in self.viewRange()]
        if self.history_index >= 0 and np.allclose(self.history[self.history_index], current):
            return
        if self.history_index >= 0:
            self.remembered.emit(self.history[self.history_index], current)
        self.history = (self.history[:self.history_index + 1] + [current])[-100:]
        self.history_index = len(self.history) - 1
        self.navigation_changed.emit()

    def back(self):
        self._history_move(-1)

    def forward(self):
        self._history_move(1)

    def _history_move(self, direction):
        index = self.history_index + direction
        if 0 <= index < len(self.history):
            self.history_index = index
            self.setRange(xRange=self.history[index][0], yRange=self.history[index][1], padding=0)
            self.navigation_changed.emit()

    def fit(self):
        if self.full_range is not None:
            self.setRange(xRange=self.full_range[0], yRange=self.full_range[1], padding=0)
            self.fitted.emit()
            self.remember()

    def set_tool(self, tool):
        """Choose what a drag does. Choosing "zoom" again moves on to vertical, then box, then horizontal zoom."""
        if tool == "zoom" and self.tool == "zoom":
            self.zoom_mode = (self.zoom_mode + 1) % 3
        elif tool == "pan" and self.tool == "pan":
            self.pan_axis = {None: 0, 0: 1, 1: None}[self.pan_axis]
        else:
            self.tool, self.pan_axis = tool, None
        self.update_cursor()

    def home_tool(self):
        """Back to the tool a spectrum opens with: a drag zooms to the ppm it spans (on a map, to the box)."""
        self.tool, self.pan_axis, self.space_pan = "zoom", None, False
        self.zoom_mode = 0 if self.dimension == 1 else 2
        self.update_cursor()

    def update_cursor(self):
        panning = self.tool == "pan" or self.space_pan
        self.setCursor(Qt.CursorShape.OpenHandCursor if panning else Qt.CursorShape.CrossCursor)
        self.tool_changed.emit()

    def mouseDragEvent(self, event, axis=None):
        button = event.button()
        if button not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            event.ignore()
            return
        event.accept()
        right = button == Qt.MouseButton.RightButton   # a right-button drag picks peaks whatever the tool
        if not right and (self.tool == "pan" or self.space_pan or axis is not None or button == Qt.MouseButton.MiddleButton):
            active = axis if axis is not None else self.pan_axis
            start, end = self.mapToView(event.lastPos()), self.mapToView(event.pos())
            self.translateBy(x=start.x() - end.x() if active != 1 else 0, y=start.y() - end.y() if active != 0 else 0)
            if event.isFinish():
                self.remember()
            return
        start, end = event.buttonDownPos(button), event.pos()
        first, last = self.mapToView(start), self.mapToView(end)
        if event.isStart():   # a press on an integral's end moves it; Shift turns a zooming drag into a selection
            plain = not right and not event.modifiers()
            self.edge = self.edge_at(first.x(), first.y()) if self.edge_at and plain else None
            shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            self._drag_tool = ("pick" if right else "edge" if self.edge else
                               "select" if self.tool == "zoom" and shift else self.tool)
        tool = self._drag_tool
        if tool not in ("measure", "edge"):
            band = self.zoom_mode if tool == "zoom" else (0 if self.dimension == 1 else 2)
            if event.isFinish():
                self.rbScaleBox.hide()
            else:
                rect = self.boundingRect()
                if band == 0:
                    start, end = QPointF(start.x(), rect.top()), QPointF(end.x(), rect.bottom())
                elif band == 1:
                    start, end = QPointF(rect.left(), start.y()), QPointF(rect.right(), end.y())
                self.updateScaleBox(start, end)
        if tool == "zoom":
            if event.isFinish():
                self.zoom_region(first, last)
        else:
            self.dragged.emit(tool, first.x(), first.y(), last.x(), last.y(), event.isFinish())

    def zoom_region(self, start, end):
        ranges = self.viewRange()
        x = sorted((start.x(), end.x())) if self.zoom_mode in (0, 2) else ranges[0]
        y = sorted((start.y(), end.y())) if self.zoom_mode in (1, 2) else ranges[1]
        if x[1] > x[0] and y[1] > y[0]:
            self.setRange(xRange=x, yRange=y, padding=0)
            self.remember()

    def mouseClickEvent(self, event):
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            event.ignore()
            return
        event.accept()
        if event.double() and event.button() == Qt.MouseButton.LeftButton:
            self.fit()
            return
        point = self.mapToView(event.pos())
        self.clicked.emit(point.x(), point.y(), event.button() == Qt.MouseButton.RightButton)

    def wheelEvent(self, event, axis=None):
        event.accept()
        factor = 1.2 ** float(np.clip(event.delta() / 120, -20, 20))
        if axis is None and not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.wheeled.emit(factor, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            return
        center, ranges = self.mapToView(event.pos()), self.viewRange()
        zoomed = [[c + (v - c) / factor for v in r] for c, r in zip((center.x(), center.y()), ranges)]
        both = self.dimension == 2 and axis is None
        self.setRange(xRange=zoomed[0] if both or axis in (None, 0) else ranges[0],
                      yRange=zoomed[1] if both or axis == 1 else ranges[1], padding=0)
        self.remember()


SIDES = ("left", "right", "top", "bottom")
STILL_MS = 100       # the view has stood still this long: the axes' finer ticks come back
FINE_TICKS = 2       # pyqtgraph's levels of ticks drawn when still (0: the main ones only)


class _Measured:
    """A painter for ``AxisItem.generateDrawSpecs`` that measures each label's text once (the method uses only these
    two calls of its painter)."""

    def __init__(self, painter, sizes):
        self.painter, self.sizes = painter, sizes

    def setFont(self, font):
        self.painter.setFont(font)

    def boundingRect(self, rect, flags, text):
        key = (self.painter.font().key(), rect.width(), rect.height(), int(flags), text)
        if key not in self.sizes:
            if len(self.sizes) > 4096:
                self.sizes.clear()
            self.sizes[key] = self.painter.boundingRect(rect, flags, text)
        return QRectF(self.sizes[key])   # a copy: pyqtgraph changes the rectangles it is given


class ShiftAxis(pg.AxisItem):
    """pyqtgraph's axis with its ticks and labels worked out the same way, drawn more cheaply: each label's text is
    measured once and drawn once into a picture that is then copied, and the ticks go to the painter directly instead
    of through a recorded ``QPicture`` played back. The axis was the largest single part of a frame of a pan or zoom
    on a slow computer."""

    def __init__(self, orientation):
        super().__init__(orientation)
        self._sizes, self._specs = {}, None

    def generateDrawSpecs(self, p):
        return super().generateDrawSpecs(_Measured(p, self._sizes))

    def paint(self, p, *_):
        if self.picture is None:   # pyqtgraph clears it whenever the range, the size or the style changes
            p.save()
            self._specs = self.generateDrawSpecs(p)
            p.restore()
            self.picture = self._specs   # anything but None: the specs hold until pyqtgraph clears it again
        if self._specs is None:
            return
        axis, ticks, texts = self._specs
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing, False)
        p.setPen(axis[0])
        p.drawLine(axis[1], axis[2])
        by_pen = {}
        for pen, start, end in ticks:
            by_pen.setdefault(id(pen), (pen, []))[1].append(QLineF(start, end))
        for pen, lines in by_pen.values():
            p.setPen(pen)
            p.drawLines(lines)
        p.setClipRect(self.boundingRect().toAlignedRect())
        font, colour, ratio = self.style["tickFont"] or p.font(), self.textPen().color().name(QColor.NameFormat.HexArgb),             p.device().devicePixelRatioF()
        for rect, flags, text in texts:
            p.drawPixmap(rect.topLeft(), _label(text, int(flags), rect.width(), rect.height(), font.toString(), colour, ratio))
        p.restore()


@lru_cache(maxsize=4096)
def _label(text, flags, width, height, font, colour, ratio):
    """One tick label as ``AxisItem.drawPicture`` writes it into its rectangle, drawn once into a picture."""
    picture = QPixmap(max(1, math.ceil(width * ratio)), max(1, math.ceil(height * ratio)))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    written = QFont()
    written.fromString(font)
    painter.setFont(written)
    painter.setPen(QColor(colour))
    painter.drawText(QRectF(0, 0, width, height), flags, text)
    painter.end()
    return picture


class NMRCanvas(pg.GraphicsLayoutWidget):
    """The main plot and, around a 2D map, a plot above and a plot to the left for the 1D traces on its axes."""

    key_pressed = Signal(str)   # "up", "down", "delete": keys the viewer answers
    settled = Signal()          # the view stood still after moving: what moved with it is placed exactly again

    def __init__(self):
        super().__init__()
        self.setBackground("#ffffff")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.ci.setContentsMargins(GAP, GAP, GAP, GAP_SMALL)
        self.ci.setSpacing(0)
        self.view = NMRViewBox()
        self.plot, self.top, self.side = (pg.PlotItem(viewBox=view, axisItems={name: ShiftAxis(name) for name in SIDES})
                                          for view in (self.view, None, None))
        font = figure_font(12)   # what is drawn in a plot is a figure: Arial, whatever the window's font
        for item in (self.plot, self.top, self.side):
            item.hideButtons()
            item.setMenuEnabled(False)
            for name in ("left", "right", "top", "bottom"):
                axis = item.getAxis(name)
                axis.setPen(pg.mkPen(INK))
                axis.setTextPen(pg.mkPen(INK))
                axis.setTickFont(font)
                axis.label.setFont(font)
                # A shift in ppm never takes an SI prefix; pyqtgraph's check set the label's HTML anew on every axis
                # at every change of the view, about a fifth of a pan frame.
                axis.enableAutoSIPrefix(False)
                item.hideAxis(name)
        for item, name in ((self.top, "right"), (self.side, "bottom")):   # a blank axis of the main plot's size lines the trace up with the map
            item.setMouseEnabled(x=False, y=False)
            item.getViewBox().disableAutoRange()
            item.showAxis(name)
            item.getAxis(name).setStyle(showValues=False, tickLength=0)
            item.getAxis(name).setPen(pg.mkPen(None))
        for item in (self.plot, self.top, self.side):
            item.getAxis("bottom").setHeight(AXIS_HEIGHT)
            item.getAxis("right").setWidth(AXIS_WIDTH)
        self.plot.showAxis("bottom")
        self.view.invertX(True)
        self.top.invertX(True)
        self.side.invertX(True)   # the trace on the left rises away from the map
        self.side.invertY(True)
        # pyqtgraph's addItem gives each curve the plot's own downsampling and clipping, so they are set here, not on
        # the curve: a 524,288-point spectrum was stroked whole on every frame of a zoom or pan (about 50 ms).
        # The same for the 1D trace above a map, which follows every pan (its points run along x; the trace on the left
        # runs along y, which pyqtgraph does not thin).
        for item in (self.plot, self.top):
            item.setDownsampling(auto=True, mode="peak")
            item.setClipToView(True)
        self.view.sigRangeChanged.connect(self._follow)
        # While the view moves the axes carry their main ticks only:
        # the finer ones were most of an axis's drawing, the largest part of a frame on a slow computer. They come
        # back once the view has stood still for STILL_MS.
        self.view.sigRangeChanged.connect(self._moving)
        self._still = QTimer(self, singleShot=True, interval=STILL_MS)
        self._still.timeout.connect(self._stood_still)
        self._preview = None   # (picture of the viewport, data -> pixels then) while the view zooms
        self._pictured = []    # the traces' curves (``keep_as_pictures``)
        self._sizes, self._zooming = None, False   # the view's extent at its last move; whether this motion zooms
        self._top_trace = None    # (axis, values, floor) for window-adaptive 2D top projection scaling
        self._side_trace = None   # (axis, values, floor) for window-adaptive 2D left projection scaling
        self.view.disableAutoRange()
        self.ci.addItem(self.top, 0, 1)
        self.ci.addItem(self.side, 1, 0)
        self.ci.addItem(self.plot, 1, 1)
        self.dimension = 0
        self.set_dimension(1)

    def set_dimension(self, dimension):
        """Lay the canvas out for a 1D spectrum (one plot) or a 2D map (two more plots for the traces on its axes).

        The two extra plots stay in the layout; for a 1D spectrum they are hidden and their row and column have no size.
        """
        if dimension == self.dimension:
            return
        self.dimension = dimension
        self.view.invertY(dimension == 2)
        self.plot.showAxis("right", dimension == 2)
        for item in (self.top, self.side):
            item.setVisible(dimension == 2)
        self.ci.layout.setRowFixedHeight(0, SIDE if dimension == 2 else 0)
        self.ci.layout.setColumnFixedWidth(0, SIDE if dimension == 2 else 0)
        self._follow()

    def set_side_traces(self, top_xy, side_xy):
        """Remember the 1D margin traces on a 2D map so ``_follow`` can auto-scale their height to the visible window."""
        def _prep(axis, values):
            arr = np.asarray(values, dtype=float)
            if not arr.size:
                return None
            vmax = float(np.nanmax(np.abs(arr))) or 1.0
            floor = max(float(np.nanmedian(np.abs(arr))) * 8.0, vmax * 0.02, 1e-9)
            return (np.asarray(axis, dtype=float), arr, floor)

        self._top_trace = _prep(*top_xy) if top_xy else None
        self._side_trace = _prep(*side_xy) if side_xy else None

    def _follow(self, *_):
        # pyqtgraph's axis links assume an axis that is not reversed, so the ranges are copied instead.
        self.view.updateMatrix()
        if self.dimension != 2:   # the plots on a map's axes are hidden
            return
        (x0, x1), (y0, y1) = self.view.viewRange()
        self.top.setXRange(x0, x1, padding=0)
        self.side.setYRange(y0, y1, padding=0)
        if self._top_trace is not None:
            tx, ty, floor = self._top_trace
            lo, hi = min(x0, x1), max(x0, x1)
            mask = (tx >= lo) & (tx <= hi)
            peak = float(np.nanmax(ty[mask])) if mask.any() else floor
            peak = max(peak, floor)
            self.top.setYRange(-0.04 * peak, 1.05 * peak, padding=0)
        if self._side_trace is not None:
            sx, sy, floor = self._side_trace
            lo, hi = min(y0, y1), max(y0, y1)
            mask = (sx >= lo) & (sx <= hi)
            peak = float(np.nanmax(sy[mask])) if mask.any() else floor
            peak = max(peak, floor)
            self.side.setXRange(-0.04 * peak, 1.05 * peak, padding=0)
        # pyqtgraph places what a view box holds only when it paints, and the move that causes then asks for a second
        # paint of the frame: placed now, the frame is painted once.
        for item in (self.top, self.side):
            item.getViewBox().updateMatrix()

    def keep_as_pictures(self, curves):
        """The traces' curves, kept as pictures while the view stands still: a click that changes only the marks (a
        selected peak, a pick, Clear all) repaints the plot under them, and stroking a crowded trace or a map's contours
        anew was most of that. While the view moves they are stroked each frame (a picture would be drawn and then
        thrown away at every step)."""
        self._pictured = list(curves)
        self._picture_mode()

    def _picture_mode(self):
        mode = QGraphicsItem.CacheMode.NoCache if self._still.isActive() else QGraphicsItem.CacheMode.DeviceCoordinateCache
        for item in self._pictured:
            (item.curve if isinstance(item, pg.PlotDataItem) else item).setCacheMode(mode)

    def pen(self, still):
        """The pen a wide curve (one that carries ``still_pen``) is stroked with now: one pixel while the view moves.
        A compound's coloured stretches at 1.8 px were about half of each wheel frame (a published Wittig crude:
        11-14 ms a frame as drawn, 5 ms at one pixel)."""
        return pg.mkPen(still.color(), width=1, style=still.style()) if self._still.isActive() else still

    def _pens(self):
        for item in self.plot.items:
            still = getattr(item, "still_pen", None)
            if still is not None:
                item.setPen(self.pen(still))

    def moved(self):
        """Something moved the traces without moving the view (the wheel's height): drawn as during a pan."""
        self._moving()

    def _moving(self, *_):
        starting = not self._still.isActive()
        self._still.start()
        if starting:
            self._ticks(0)
            self._picture_mode()
            self._pens()
        sizes = [high - low for low, high in self.view.viewRange()]
        if self._sizes is not None and any(abs(a - b) > 1e-9 * abs(b) for a, b in zip(sizes, self._sizes)):
            self._zooming = True   # previews only for a zoom: a pan drew no faster from a moved picture
        self._sizes = sizes

    def moving(self):
        """Whether the view moved less than STILL_MS ago (the axes then carry their main ticks only)."""
        return self._still.isActive()

    def previewing(self):
        """Whether frames show the picture of the view taken when it started moving, moved with it (``paintEvent``)."""
        return self._preview is not None

    def _stood_still(self):
        self._preview, self._zooming = None, False
        self._ticks(FINE_TICKS)
        self._picture_mode()
        self._pens()
        self.settled.emit()
        self.viewport().update()

    # ---- previews while the view moves -----------------------------
    # The first frame of a zoom is drawn in full and kept as a picture. The frames after it show that picture moved and
    # stretched to where the spectrum now is, each part of the window as its content moves: the plot both ways, the
    # axis under it across, the axis beside a map up and down. Only what the picture does not cover (the strip a zoom out
    # brings in) is drawn from the plot. Once the view has stood still for STILL_MS everything is drawn exactly again.
    # A pan is drawn in full: drawing the strip it brings in each frame cost as much as drawing the plot.

    def _placing(self):
        """Data of the main plot -> pixels of the viewport."""
        self.view.updateMatrix()
        return self.view.childGroup.sceneTransform() * self.viewportTransform()

    def _plot_rect(self):
        return self.mapFromScene(self.view.sceneBoundingRect()).boundingRect()

    def paintEvent(self, event):
        if not (self._still.isActive() and self._zooming):
            self._preview = None
            return super().paintEvent(event)
        if self._preview is None:   # the first frame of the motion: drawn in full, and kept
            ratio = self.viewport().devicePixelRatioF()
            picture = QPixmap(round(self.viewport().width() * ratio), round(self.viewport().height() * ratio))
            picture.setDevicePixelRatio(ratio)
            painter = QPainter(picture)
            self.render(painter, QRectF(self.viewport().rect()), self.viewport().rect())
            painter.end()
            self._preview = (picture, self._placing())
        picture, then = self._preview
        moved = then.inverted()[0] * self._placing()   # pixels of the picture -> pixels now
        plot, whole = self._plot_rect(), self.viewport().rect()
        left, top, right, bottom = plot.left(), plot.top(), plot.right() + 1, plot.bottom() + 1
        across = QTransform(moved.m11(), 0., 0., 1., moved.dx(), 0.)
        down = QTransform(1., 0., 0., moved.m22(), 0., moved.dy())
        still = QTransform()
        regions = [(plot, moved), (QRect(left, bottom, plot.width(), whole.height() - bottom), across),
                   (QRect(left, 0, plot.width(), top), across), (QRect(right, top, whole.width() - right, plot.height()), down),
                   (QRect(0, top, left, plot.height()), down), (QRect(0, 0, left, top), still),
                   (QRect(right, 0, whole.width() - right, top), still), (QRect(0, bottom, left, whole.height() - bottom), still),
                   (QRect(right, bottom, whole.width() - right, whole.height() - bottom), still)]
        ratio = picture.devicePixelRatio()
        painter = QPainter(self.viewport())
        painter.setClipRegion(event.region())
        for rect, placing in regions:
            if rect.isEmpty():
                continue
            covered = placing.mapRect(QRectF(rect)) & QRectF(rect)   # where this part of the picture lands, in its part
            if not covered.isEmpty():
                source = placing.inverted()[0].mapRect(covered)
                painter.drawPixmap(covered, picture, QRectF(source.x() * ratio, source.y() * ratio,
                                                            source.width() * ratio, source.height() * ratio))
            if covered.toAlignedRect() == rect:
                continue
            for strip in QRegion(rect) - QRegion(covered.toAlignedRect()):   # brought in by the motion
                if placing is moved:   # the plot's new strip is drawn from it; an axis's waits for the view to stop
                    self.render(painter, QRectF(strip), strip)
                else:
                    painter.fillRect(strip, self.backgroundBrush())
        painter.end()

    def _ticks(self, level):
        for item in (self.plot, self.top, self.side):
            for name in ("bottom", "right"):
                axis = item.getAxis(name)
                if axis.style["maxTickLevel"] != level:
                    axis.setStyle(maxTickLevel=level)

    def mousePressEvent(self, event):
        if self._still.isActive():   # a click means what is under it now: the marks are placed exactly first
            self._still.stop()
            self._stood_still()
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        view, key = self.view, event.key()
        shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        reported = {Qt.Key.Key_Up: "up", Qt.Key.Key_Down: "down", Qt.Key.Key_Delete: "delete"}
        if key == Qt.Key.Key_Space:
            view.space_pan = True
            view.update_cursor()
        elif key in TOOL_KEYS:
            view.set_tool(TOOL_KEYS[key])
        elif key == Qt.Key.Key_Escape:
            view.rbScaleBox.hide()
            view.home_tool()
            self.key_pressed.emit("escape")
        elif key == Qt.Key.Key_F:
            view.fit()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and shift:
            (view.back if key == Qt.Key.Key_Left else view.forward)()
        elif key in reported:
            self.key_pressed.emit(reported[key])
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.view.space_pan = False
            self.view.update_cursor()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        # pyqtgraph's close() clears the scene and then takes the viewport away, which sends this once more
        # when the view box is already deleted.
        if isValid(self.view):
            self.view.space_pan = False
            self.view.update_cursor()
        super().focusOutEvent(event)


@lru_cache(maxsize=None)
def marker_line(index):
    """``theme.marker(index).line``, worked out once: the shade is searched for step by step, and a repaint of a
    crowded spectrum asked for it thousands of times."""
    return marker(index).line


@lru_cache(maxsize=512)
def glyph_picture(index, number, size, ratio):
    """A compound's marker with its number, drawn once by the theme and then copied: drawing the paths anew on every
    repaint took about a third of a repaint on a real experiment's crowded spectra."""
    return marker_pixmap(index, number, size, ratio)


@lru_cache(maxsize=None)
def _font(pixels, bold, italic):
    font = figure_font(pixels, bold)
    font.setItalic(italic)
    return font


def word_font(word):
    """The font one label of ``Marks`` is written in: the figure font, 12 pixels unless the label says otherwise."""
    return _font(word.get("size", 12), bool(word.get("bold")), bool(word.get("italic")))


@lru_cache(maxsize=2048)
def word_picture(text, size, bold, italic, color, paper, vertical, anchor, ratio):
    """One label of ``Marks`` drawn once and then copied: (pixmap, where its top left corner stands from the label's
    place). Writing each label anew took most of a repaint of a crowded spectrum."""
    font = _font(size, bold, italic)
    metrics = QFontMetricsF(font)
    width, height = metrics.horizontalAdvance(text), metrics.height()
    left, top = -anchor[0] * width - 2, -anchor[1] * height   # the white ground reaches 2 px beyond the words
    wide = width + 4
    across, down = (height, wide) if vertical else (wide, height)
    picture = QPixmap(max(1, math.ceil(across * ratio)), max(1, math.ceil(down * ratio)))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    if vertical:   # read from the bottom up
        painter.translate(0, wide)
        painter.rotate(-90)
    if paper:
        painter.fillRect(QRectF(0, 0, wide, height), QColor(255, 255, 255, 215))
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(QPointF(2, metrics.ascent()), text)
    painter.end()
    return picture, QPointF(top, -(left + wide)) if vertical else QPointF(left, top)


def word_length(word):
    """How long one label of ``Marks`` is on screen, in pixels."""
    return QFontMetricsF(word_font(word)).horizontalAdvance(word["text"])


class Marks(pg.GraphicsObject):
    """Words, compound markers and small symbols on a plot, painted by one item: each stands at a place of the
    spectrum and keeps its size on screen. (A text item for every label costs a millisecond each, every time the
    view moves.)

    ``words``: dicts with ``x, y, text, color`` and optionally ``size`` (pixels, 12 unless given), ``vertical`` (read
    from the bottom up), ``bold``, ``italic``, ``paper`` (a white ground, to read across a trace), ``anchor`` (the
    part of the text that sits on the place: (0, .5) is the middle of its start, the default), ``shift`` (pixels
    right and down) and ``opacity``.
    ``spots``: dicts with ``x, y, size`` in pixels and either ``marker`` (a compound's number in the theme, drawn by
    ``theme.marker_pixmap`` with ``number`` inside and, with ``ring``, a ring round it) or ``symbol`` ("circle",
    "square", "t" a triangle pointing down, "+") with ``color``, ``width`` of the outline and ``fill`` (a colour, or
    None for hollow). Both take ``opacity`` and ``shift`` (pixels right and down).
    """

    def __init__(self, words=(), spots=(), lines=(), boxes=()):
        super().__init__()
        self.show_marks(words, spots, lines, boxes)

    def show_marks(self, words=(), spots=(), lines=(), boxes=()):
        """Draw these instead: one item kept across redraws (adding an item to a plot costs about a millisecond, and
        every curve item is measured again on every frame of a pan).

        ``lines``: (points, pen), separate straight lines from each point to the next of a pair, at places of the
        spectrum. ``boxes``: (x0, x1, y0, y1, brush), filled rectangles at places of the spectrum."""
        self.words, self.spots, self.lines, self.boxes = list(words), list(spots), list(lines), list(boxes)
        self.update()

    def boundingRect(self):
        return self.viewRect() or QRectF()

    def viewTransformChanged(self):
        """The view moved: the bounds are the view's new rectangle. pyqtgraph keeps the rectangle it worked out first
        until told (``super``); kept, marks made while their view still had its first range (0 to 1) were never painted."""
        self.prepareGeometryChange()
        super().viewTransformChanged()

    def paint(self, painter, *_):
        # Without the item's transform the painter draws in the window's own pixels. A sharper display's ratio is
        # not part of that transform (Qt applies it underneath), so nothing here may scale by it.
        placed = painter.transform()
        painter.resetTransform()
        for x0, x1, y0, y1, brush in self.boxes:
            painter.fillRect(placed.mapRect(QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized()), brush)
        for points, pen in self.lines:   # unsmoothed, as the plot's own curves are drawn
            ends = np.asarray(points, dtype=float).reshape(-1, 4)
            across = ends[:, 0::2] * placed.m11() + ends[:, 1::2] * placed.m21() + placed.dx()
            down = ends[:, 0::2] * placed.m12() + ends[:, 1::2] * placed.m22() + placed.dy()
            painter.setPen(pen)
            painter.drawLines([QLineF(a, b, c, d) for (a, c), (b, d) in zip(across.tolist(), down.tolist())])
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        ratio = painter.device().devicePixelRatioF()
        for spot in self.spots:
            point = placed.map(QPointF(spot["x"], spot["y"])) + QPointF(*spot.get("shift", (0, 0)))
            half = spot["size"] / 2
            painter.setOpacity(spot.get("opacity", 1.))
            if "marker" in spot:
                if spot.get("ring"):
                    painter.setPen(pg.mkPen(marker_line(spot["marker"]), width=1.5))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(point, half + 3.5, half + 3.5)
                glyph = glyph_picture(spot["marker"], spot.get("number", ""), spot["size"], ratio)
                side = glyph.width() / ratio
                painter.drawPixmap(point - QPointF(side / 2, side / 2), glyph)
                continue
            painter.setPen(pg.mkPen(spot["color"], width=spot.get("width", 1.5)))
            painter.setBrush(pg.mkBrush(spot["fill"]) if spot.get("fill") else Qt.BrushStyle.NoBrush)
            if spot["symbol"] == "+":
                painter.drawLine(point - QPointF(half, 0), point + QPointF(half, 0))
                painter.drawLine(point - QPointF(0, half), point + QPointF(0, half))
            elif spot["symbol"] == "t":
                painter.drawPolygon(QPolygonF([point + QPointF(-half, -half), point + QPointF(half, -half), point + QPointF(0, half)]))
            elif spot["symbol"] == "square":
                painter.drawRect(QRectF(point.x() - half, point.y() - half, 2 * half, 2 * half))
            else:
                painter.drawEllipse(point, half, half)
        for word in self.words:
            picture, corner = word_picture(word["text"], word.get("size", 12), bool(word.get("bold")), bool(word.get("italic")),
                                           word["color"], bool(word.get("paper")), bool(word.get("vertical")),
                                           tuple(word.get("anchor", (0, .5))), ratio)
            painter.setOpacity(word.get("opacity", 1.))
            painter.drawPixmap(placed.map(QPointF(word["x"], word["y"])) + QPointF(*word.get("shift", (0, 0))) + corner, picture)
        painter.setOpacity(1.)


def orient(shown):
    """A spectrum from ``Session.spectrum`` with rising ppm axes and, for a map of 1H against another nucleus, 1H across.

    Returns ``{dimension, x, y, data, isotopes, frequencies}``; ``y`` is None for a 1D spectrum, ``data[row, column]``
    belongs to ``(y[row], x[column])`` and the two lists follow the axes as drawn. A 1D spectrum also says whether
    it was ``flipped`` (stored with falling ppm), for whoever holds another array in the stored order.
    """
    record = shown["experiment"]
    isotopes = list(record["isotopes"])
    frequencies = [axis.get("frequency_mhz") for axis in record["axes"]]
    x, data = np.asarray(shown["axes"][0], dtype=float), np.asarray(shown["data"], dtype=float)
    if record["dimension"] == 1:
        flipped = bool(x[0] > x[-1])
        if flipped:
            x, data = x[::-1], data[::-1]
        return {"dimension": 1, "x": x, "y": None, "data": data, "isotopes": isotopes, "frequencies": frequencies,
                "flipped": flipped}
    y = np.asarray(shown["axes"][1], dtype=float)
    if "1H" in isotopes and isotopes[0] != "1H":
        x, y, data, isotopes, frequencies = y, x, data.T, isotopes[::-1], frequencies[::-1]
    if x[0] > x[-1]:
        x, data = x[::-1], data[:, ::-1]
    if y[0] > y[-1]:
        y, data = y[::-1], data[::-1]
    return {"dimension": 2, "x": x, "y": y, "data": data, "isotopes": isotopes, "frequencies": frequencies}


def noise_level(data):
    """The standard deviation of the noise of a 1D trace (``spectral_screen.noise_sd``) or of a map (the median over
    its rows)."""
    data = np.asarray(data, dtype=float)
    return noise_sd(data) if data.ndim == 1 else float(np.median(noise_rows(data)))


def nearest_peak(data, index, reach, floor):
    """The top of the peak at ``index`` of a 1D spectrum, or None when nothing within ``reach`` points rises above ``floor``.

    Height is the distance from zero, so the tip of a negative peak counts. From the tallest point within reach the
    search climbs on, at most four times as far: a click on the flank of a peak means its top, not a taller
    neighbour's.
    """
    height = np.abs(data)
    low, high = max(0, index - reach), min(len(data), index + reach + 1)
    top = low + int(np.argmax(height[low:high]))
    if height[top] < floor:
        return None
    for step in (1, -1):
        for _ in range(4 * reach):
            if not 0 <= top + step < len(data) or height[top + step] <= height[top]:
                break
            top += step
    return top


def nearest_peak_2d(data, row, column, reach, floor):
    """The tallest point of a map within ``reach`` (rows, columns) of a place, as (row, column), or None below ``floor``."""
    rows = slice(max(0, row - reach[0]), row + reach[0] + 1)
    columns = slice(max(0, column - reach[1]), column + reach[1] + 1)
    window = np.abs(data[rows, columns])
    r, c = np.unravel_index(int(np.argmax(window)), window.shape)
    return (rows.start + int(r), columns.start + int(c)) if window[r, c] >= floor else None


def peaks_between(x, data, low, high, noise):
    """Indices of the peak tops between two shifts: those that stand out by six times the noise and 2 % of the tallest."""
    from scipy.signal import find_peaks
    first, last = np.searchsorted(x, [low, high])
    part = np.abs(data[first:last])
    if part.size < 3:
        return []
    found, _ = find_peaks(part, prominence=max(6 * noise, .02 * float(part.max())))
    return [first + int(i) for i in found]


def integral(x, data, low, high):
    """The area under a 1D spectrum between two shifts (trapezoids on the measured points)."""
    first, last = np.searchsorted(x, [low, high])
    return float(np.trapezoid(data[first:last], x[first:last])) if last - first > 1 else 0.


SEARCH_WINDOWS = {"1H": .05, "19F": .5, "13C": .5, "31P": .5}   # ppm either side of a shift the chemist asks about
# A searched peak stands four times the noise above the local baseline, the noise measured where the search looks: a
# lower bar than the app's picking (five or six times the noise, point by point).
SEARCH_FACTOR = 4.


def robust_spread(values):
    """The standard deviation of the noise in ``values`` from their median absolute deviation: peaks among them, up to
    nearly half the points, barely move it."""
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def search_peak(x, data, ppm, window, line_ppm):
    """Look for a peak near ``ppm`` of a 1D spectrum at a lower threshold than the app's own picking.

    The spectrum is smoothed over about one line width (``line_ppm``, a Gaussian of that full width at half height):
    a real line spans many points and survives, a point of noise does not. The noise is then measured on the smoothed
    spectrum itself, as the robust spread over a region three windows wide: a processed spectrum's neighbouring
    points are not independent (zero filling, apodization), so a spread worked out from point-to-point differences
    comes out several times too small and every ripple of the baseline looked like a peak.
    Returns ``(index, signal_to_noise)`` of the positive peak top nearest to ``ppm`` that stands ``SEARCH_FACTOR``
    times that noise above the region's median and as far above the dips beside it (its prominence), or ``(None, the
    largest ratio in the window)``.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    first, last = np.searchsorted(x, [ppm - window, ppm + window])
    wide = slice(*np.searchsorted(x, [ppm - 3 * window, ppm + 3 * window]))
    if last - first < 3:
        return None, 0.
    sigma = max(.5, line_ppm / float(x[1] - x[0]) / 2.355)   # in points
    raw = data[wide] - np.median(data[wide])
    smooth = gaussian_filter1d(raw, sigma)
    noise = robust_spread(smooth)
    if noise <= 0:
        return None, 0.
    inside = slice(first - wide.start, last - wide.start)
    tops, _ = find_peaks(smooth[inside], height=SEARCH_FACTOR * noise, prominence=SEARCH_FACTOR * noise)
    if not len(tops):
        return None, float(max(0., smooth[inside].max()) / noise)
    nearest = int(tops[np.argmin(np.abs(x[first + tops] - ppm))])
    ratio = float(smooth[inside][nearest] / noise)
    near = slice(max(0, first - wide.start + nearest - int(sigma) - 1), first - wide.start + nearest + int(sigma) + 2)
    return wide.start + near.start + int(np.argmax(raw[near])), ratio   # the raw top under the smoothed one


def search_peak_2d(x, y, data, ppm, ppm2, windows):
    """``search_peak`` on a map: the tallest point (either sign) within ``windows`` (across, down) of a place, as
    ((row, column), signal to noise) when it stands ``SEARCH_FACTOR`` times the noise above the median height of a
    box three times as large, the noise the robust spread of that box; else (None, its ratio)."""
    columns = slice(*np.searchsorted(x, [ppm - windows[0], ppm + windows[0]]))
    rows = slice(*np.searchsorted(y, [ppm2 - windows[1], ppm2 + windows[1]]))
    around = data[slice(*np.searchsorted(y, [ppm2 - 3 * windows[1], ppm2 + 3 * windows[1]])),
                  slice(*np.searchsorted(x, [ppm - 3 * windows[0], ppm + 3 * windows[0]]))]
    box = data[rows, columns]
    noise = robust_spread(around) if around.size else 0.
    if not box.size or noise <= 0:
        return None, 0.
    box = np.abs(box - np.median(around))
    r, c = np.unravel_index(int(np.argmax(box)), box.shape)
    ratio = float(box[r, c] / noise)
    return ((rows.start + int(r), columns.start + int(c)) if ratio >= SEARCH_FACTOR else None), ratio


def integral_curve(x, data, low, high):
    """The running integral across a region, as drawn above it: (shifts, area so far), starting at zero."""
    first, last = np.searchsorted(x, [low, high])
    if last - first < 2:
        return np.empty(0), np.empty(0)
    part, axis = data[first:last], x[first:last]
    steps = (part[1:] + part[:-1]) / 2 * np.diff(axis)
    return axis, np.concatenate([[0.], np.cumsum(steps)])


def thinned(x, y, inside, step):
    """The stretches of a 1D trace where ``inside`` is True, as a curve with a point of NaN height between stretches.

    With ``step`` > 1 each run of ``step`` points within a stretch becomes its lowest and highest point, as pyqtgraph's
    peak downsampling thins the trace itself: the same picture with far fewer points to stroke.
    """
    index = np.flatnonzero(inside)
    if not index.size:
        return np.empty(0), np.empty(0)
    starts = np.r_[True, np.diff(index) > 1]
    if step > 1:
        first = np.flatnonzero(starts | np.r_[True, np.diff(index // step) != 0])
        along = np.repeat(x[index[first]], 2)
        height = np.column_stack([np.minimum.reduceat(y[index], first), np.maximum.reduceat(y[index], first)]).ravel()
        starts = np.repeat(starts[first], 2) & np.tile([True, False], first.size)
    else:
        along, height = x[index], y[index]
    gaps = np.flatnonzero(starts)[1:]
    return np.insert(along, gaps, along[gaps]), np.insert(height, gaps, np.nan)


def spread(positions, spacing):
    """Places for labels that belong at ``positions`` and need ``spacing`` between them, in the order given.

    A label with room stays where it belongs; crowded neighbours are fanned out evenly about their middle.
    """
    order = np.argsort(positions)
    groups = []   # [mean of the wanted positions, number of labels]
    for value in np.asarray(positions, dtype=float)[order]:
        groups.append([value, 1])
        while len(groups) > 1 and groups[-1][0] - groups[-2][0] < spacing * (groups[-1][1] + groups[-2][1]) / 2:
            mean, count = groups.pop()
            groups[-1] = [(groups[-1][0] * groups[-1][1] + mean * count) / (groups[-1][1] + count), groups[-1][1] + count]
    placed = np.empty(len(order))
    placed[order] = np.concatenate([mean + (np.arange(count) - (count - 1) / 2) * spacing for mean, count in groups]
                                   or [np.empty(0)])
    return placed


def contour_floor(data):
    """The lowest contour level a map opens with: eight times its noise, at least 1 % of its tallest point."""
    noise = float(np.median(np.abs(data - np.median(data))) / .67448975)
    return max(8 * noise, .01 * float(np.max(np.abs(data))))


CONTOUR_SPACING = 1.8               # a map's contour levels rise by this factor, as NMR software draws them
LEVEL_STEP = CONTOUR_SPACING ** (1 / 3)   # one step of the wheel on a map: three steps are one spacing, so every
                                   # level drawn is on one ladder (floor x LEVEL_STEP ** i) and is worked out once
CONTOUR_LEVELS = 12


class Contourer:
    """A map's contour generator, made once and kept: making one copies the whole map while holding Python's lock
    (about 0.1 s for an 8k x 2k HSQC), which froze the window for that long after every turn of the wheel on a map.
    It cuts the map into chunks worked on by several threads: one level of an 8k x 2k HSQC took 45 ms on one thread,
    a set of eight levels 0.7 s, 0.19 s on 8 threads and 32 chunks (laptop, contourpy 1.4).
    ``lines`` may be called from any thread, one call at a time."""

    def __init__(self, x, y, data):
        import contourpy
        self.generator = contourpy.contour_generator(x=x, y=y, z=data, name="threaded", line_type="Separate",
                                                     thread_count=min(8, os.cpu_count() or 1), total_chunk_count=32)
        self.maximum = float(np.max(np.abs(data)))
        self._lock = threading.Lock()

    def lines(self, level):
        with self._lock:
            return self.generator.lines(level)


def ladder(index, floor, maximum):
    """The rungs of the contour ladder drawn when the wheel stands at ``index``: every third from it, below the map's
    tallest point."""
    return [index + 3 * k for k in range(CONTOUR_LEVELS) if floor * LEVEL_STEP ** (index + 3 * k) < maximum]


def level_lines(contourer, floor, indices):
    """The contour lines of each rung ``indices`` of the ladder: ``{index: {1: points, -1: points}}``, the lines of
    each sign in one array, separated by a row of NaN."""
    gap = np.full((1, 2), np.nan)
    found = {}
    for index in indices:
        level = floor * LEVEL_STEP ** index
        found[index] = {}
        for sign in (1, -1):
            pieces = [piece for line in contourer.lines(sign * level) if len(line) for piece in (line, gap)]
            found[index][sign] = np.concatenate(pieces) if pieces else np.empty((0, 2))
    return found


def joined(levels):
    """Several rungs' lines as one array of each sign, for one curve each."""
    return {sign: np.concatenate([lines[sign] for lines in levels]) if levels else np.empty((0, 2)) for sign in (1, -1)}


def prepare_contours(x, y, data, floor, contourer=None):
    """Contour lines of a map for drawing: ``{1: points, -1: points}``, levels rising from ``floor`` by
    ``CONTOUR_SPACING``, so weak cross-peaks show beside strong ones. ``contourer``: a ``Contourer`` of these arrays."""
    contourer = contourer or Contourer(x, y, data)
    return joined(list(level_lines(contourer, floor, ladder(0, floor, contourer.maximum)).values()))
