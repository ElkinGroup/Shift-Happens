"""The mouse and key gestures every LC-MS plot shares: the tools of the NMR viewer's row, with the same keys.

A left drag is the tool's: Zoom (Z; Z again zooms the height, then a box) zooms to the dragged span, Pan (P; again,
across only, then up only) moves the view, Select (S, or Shift + drag with Zoom) selects a horizontal range
(``range_selected``), and Pick peaks (K), Integrate (I) and Measure (M) are the viewer's (``dragged``). A right-button
drag picks peaks whatever the tool; a plot whose ``tools`` leave a tool out zooms instead. The wheel scales intensity
about the baseline and Ctrl (⌘ on a Mac, which Qt reads as Ctrl) + wheel zooms the horizontal axis about the pointer;
on a chromatogram (``follows``) the two change places, and its height follows the time shown (``follow``). Space +
drag or a middle-button drag pans; a double-click or F fits; Shift + Left and Shift + Right step through earlier views;
Esc returns to horizontal zoom; Delete is the viewer's (``deleted``), as are a click (``clicked``) and a right click
(``context``). Only display ranges change here.
"""
from __future__ import annotations

import types
from contextlib import contextmanager

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtWidgets import QGraphicsItem
from shiboken6 import isValid

from .nmr_plot import FINE_TICKS, STILL_MS, ShiftAxis
from .viewer_tools import TOOL_KEYS

AXES = ("left", "bottom")   # the only axes shown: pyqtgraph shows every axis it is handed
CACHE, NO_CACHE = QGraphicsItem.CacheMode.DeviceCoordinateCache, QGraphicsItem.CacheMode.NoCache
THINNING = 2.   # points pyqtgraph keeps per pixel of a trace (its default: five), as the NMR viewer's traces
MOVING_THINNING = 1.   # while the view moves: the highest and lowest point of each pixel's column, nothing in between


class GestureViewBox(pg.ViewBox):
    """A view box with the shared gestures. ``dimension`` 1 is a trace (the wheel scales intensity), 2 a map (it zooms)."""

    clicked = Signal(float, float)           # a plain left click, in view coordinates
    range_selected = Signal(float, float)    # a finished selecting drag: the lower and the higher horizontal bound
    dragged = Signal(str, float, float, float, float, bool)   # tool ("pick", "integrate", "measure"), start x and y, end x and y, finished
    context = Signal(float, float, object)   # a right click: view coordinates and the screen position, for a menu
    navigation_changed = Signal()
    gestured = Signal(bool)   # the wheel or a pan moved the view (True: its time axis too, so the linked plots move with it)
    tool_changed = Signal()

    def __init__(self, dimension=1):
        super().__init__(enableMenu=False)
        self.tool = "zoom"
        self.tools = ("zoom", "pan", "select")   # the tools this plot answers; a viewer adds those it handles
        self.zoom_mode = 0
        self.pan_axis = None
        self.space_pan = False
        self.dimension = dimension
        self.history = []
        self.history_index = -1
        self.full_range = None
        self._drag_tool = "zoom"
        # A viewer that lets things be dragged (a baseline point) sets these: grabber(point) gives what lies under a left
        # press, or None to use the tool as usual; mover(thing, point, finished) follows the drag. Points are in view coordinates.
        self.grabber, self.mover, self.held = None, None, None
        self._behind = {}   # axis -> the view it is linked to, which moved while this plot was not shown
        # A chromatogram's baseline can slope, which makes a peak hard to zoom in on: the
        # wheel zooms its time about the pointer, Ctrl + wheel its height, and its height follows the time shown.
        self.follows = False
        self.time_gesture = None   # "zoom" or "pan" while a gesture moves this view's time axis: views linked to it follow

    def linkedViewChanged(self, view, axis):
        """Follow the view this plot is linked to once this plot is shown: a plot behind a tab (the isoabsorbance map)
        that followed every step of a pan took a part of each frame. (A view linked to this one, which pyqtgraph also
        lets move it, is followed at once.) A gesture's move of the time axis is passed on, and a chromatogram fits its
        height to it (``follow``)."""
        if self.linksBlocked or view is None:
            return
        widget = getattr(self, "plot_widget", None)
        if widget is not None and isValid(widget) and not widget.isVisible() and view is self.linkedView(axis):
            self._behind[axis] = view
            return
        before = self.viewRange()[0]
        gesture = getattr(view, "time_gesture", None) if axis == self.XAxis else None
        self.time_gesture = gesture   # the views linked to this one hear of it too
        try:
            super().linkedViewChanged(view, axis)
        finally:
            self.time_gesture = None
        if gesture and self.follows:
            self.follow(gesture, before)

    @contextmanager
    def moving_time(self, kind, own=True):
        """Around a gesture's move of the time axis ("zoom" or "pan"): the views linked to this one's time fit their
        heights to it (``follow``), and so does this one once moved (``own``) when it ``follows``."""
        before, self.time_gesture = self.viewRange()[0], kind
        try:
            yield
        finally:
            self.time_gesture = None
        if own and self.follows:
            self.follow(kind, before)

    def data_span(self, low, high):
        """(lowest, highest) value of the traces this view draws between ``low`` and ``high`` across, or None."""
        lowest, highest = np.inf, -np.inf
        for item in self.addedItems:
            if not isinstance(item, pg.PlotDataItem) or not item.isVisible() or item.yData is None or not len(item.yData):
                continue
            inside = item.yData[(item.xData >= low) & (item.xData <= high)]
            inside = inside[np.isfinite(inside)]
            if len(inside):
                lowest, highest = min(lowest, float(inside.min())), max(highest, float(inside.max()))
        return (lowest, highest) if lowest <= highest else None

    def follow(self, kind="zoom", before=None):
        """Fit a chromatogram's height to the time shown. After a zoom: the lowest point shown stands at the bottom and
        the tallest under the top, with the margins ``fit`` gives the whole run (never less than a hundredth of the whole
        run's height, or a stretch of baseline fills the plot with its noise). After a pan from ``before`` (the time
        shown then): the view rises or falls with the lowest point shown, its height kept, so that a baseline that
        climbs with the gradient keeps its place on screen. The traces stay as recorded; only the view moves."""
        (low, high), (bottom, top) = self.viewRange()
        found = self.data_span(low, high)
        if found is None:
            return
        lowest, highest = found
        if kind == "zoom":
            whole = abs(self.full_range[1][1] - self.full_range[1][0]) if self.full_range is not None else 0.
            reach = max(highest - lowest, .01 * whole) or 1.
            self.setYRange(lowest - .03 * reach, highest + .1 * reach, padding=0)
        elif before is not None:
            earlier = self.data_span(*before)
            if earlier is not None and earlier[0] != lowest:
                self.setYRange(bottom + lowest - earlier[0], top + lowest - earlier[0], padding=0)

    def catch_up(self):
        """Take the ranges the linked views moved to while this plot was not shown."""
        behind, self._behind = self._behind, {}
        for axis, view in behind.items():
            if isValid(view):
                super().linkedViewChanged(view, axis)

    def reset_navigation(self, dimension=None):
        """Take the range now shown as the whole spectrum or run: what a fit returns to and where the history starts."""
        self.catch_up()
        if dimension is not None:
            self.dimension = dimension
        self.full_range = [list(span) for span in self.viewRange()]
        self.history = []
        self.history_index = -1
        self.remember()

    def remember(self):
        current = [list(span) for span in self.viewRange()]
        if self.history_index >= 0 and np.allclose(self.history[self.history_index], current):
            return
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
            with self.moving_time("zoom", own=False):
                self.setRange(xRange=self.history[index][0], yRange=self.history[index][1], padding=0)
            self.navigation_changed.emit()

    def fit_spectrum(self):
        if self.full_range is not None:
            with self.moving_time("zoom", own=False):
                self.setRange(xRange=self.full_range[0], yRange=self.full_range[1], padding=0)
            self.remember()

    def set_tool(self, tool):
        """Choose what a left drag does. Choosing "zoom" again moves on to vertical, then box, then horizontal zoom;
        "pan" again to panning across only, then up only, then free."""
        if tool == "zoom" and self.tool == "zoom":
            self.zoom_mode = (self.zoom_mode + 1) % 3
        elif tool == "pan" and self.tool == "pan":
            self.pan_axis = {None: 0, 0: 1, 1: None}[self.pan_axis]
        else:
            self.tool, self.pan_axis = tool, None
        self.update_cursor()

    def home_tool(self):
        """Back to the tool a plot opens with: a drag zooms to the span it covers."""
        self.tool, self.zoom_mode, self.pan_axis, self.space_pan = "zoom", 0, None, False
        self.rbScaleBox.hide()
        self.update_cursor()

    def take_tool(self, other):
        """The tool and modes of another view box, so that every plot of a viewer answers the mouse alike."""
        if (self.tool, self.zoom_mode, self.pan_axis) != (other.tool, other.zoom_mode, other.pan_axis):
            self.tool, self.zoom_mode, self.pan_axis = other.tool, other.zoom_mode, other.pan_axis
            self.update_cursor()

    def update_cursor(self):
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.tool == "pan" or self.space_pan else Qt.CursorShape.CrossCursor)
        self.tool_changed.emit()

    def zoom_region(self, start, end):
        ranges = self.viewRange()
        x = sorted((start.x(), end.x())) if self.zoom_mode in (0, 2) else ranges[0]
        y = sorted((start.y(), end.y())) if self.zoom_mode in (1, 2) else ranges[1]
        if x[1] > x[0] and y[1] > y[0]:
            with self.moving_time("zoom", own=self.zoom_mode == 0):   # a height or a box dragged is the user's own
                self.setRange(xRange=x, yRange=y, padding=0)
            self.remember()

    def mouseDragEvent(self, event, axis=None):
        button = event.button()
        right = button == Qt.MouseButton.RightButton   # a right-button drag picks peaks whatever the tool
        if button not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton) and not (right and "pick" in self.tools):
            event.ignore()
            return
        event.accept()
        if not right and (self.tool == "pan" or self.space_pan or axis is not None or button == Qt.MouseButton.MiddleButton):
            active = axis if axis is not None else self.pan_axis
            start, end = self.mapToView(event.lastPos()), self.mapToView(event.pos())
            self.gestured.emit(active != 1)
            with self.moving_time("pan", own=active != 1):
                self.translateBy(x=start.x() - end.x() if active != 1 else 0, y=start.y() - end.y() if active != 0 else 0)
            if event.isFinish():
                self.remember()
            return
        if event.isStart():
            self.held = self.grabber(self.mapToView(event.buttonDownPos())) if self.grabber is not None and not right else None
            shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            tool = "pick" if right else "select" if shift and self.tool == "zoom" else self.tool
            self._drag_tool = tool if tool in self.tools else "zoom"
        if self.held is not None:
            self.mover(self.held, self.mapToView(event.pos()), event.isFinish())
            if event.isFinish():
                self.held = None
            return
        tool, start, end = self._drag_tool, event.buttonDownPos(), event.pos()
        first, last = self.mapToView(start), self.mapToView(end)
        if tool != "measure":   # the span a drag covers; a measured distance is drawn by the viewer
            if event.isFinish():
                self.rbScaleBox.hide()
            else:
                rect = self.boundingRect()
                band = self.zoom_mode if tool == "zoom" else 0
                if band == 0:
                    start, end = QPointF(start.x(), rect.top()), QPointF(end.x(), rect.bottom())
                elif band == 1:
                    start, end = QPointF(rect.left(), start.y()), QPointF(rect.right(), end.y())
                self.updateScaleBox(start, end)
        if tool == "zoom":
            if event.isFinish():
                self.zoom_region(first, last)
        elif tool == "select":
            if event.isFinish():
                self.range_selected.emit(min(first.x(), last.x()), max(first.x(), last.x()))
        else:
            self.dragged.emit(tool, first.x(), first.y(), last.x(), last.y(), event.isFinish())

    def mouseClickEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            point = self.mapToView(event.pos())
            self.context.emit(point.x(), point.y(), event.screenPos())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        event.accept()
        if event.double():
            self.fit_spectrum()
        elif self.tool != "pan" and not self.space_pan:
            point = self.mapToView(event.pos())
            self.clicked.emit(point.x(), point.y())

    def wheelEvent(self, event, axis=None):
        """The wheel scales a trace's height and Ctrl + wheel zooms across about the pointer; a chromatogram's
        (``follows``) the other way round, its height following the time shown; a map zooms both about the pointer."""
        event.accept()
        across = self.dimension != 1 or bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier) != self.follows
        self.gestured.emit(across)
        factor = 1.2 ** np.clip(-event.delta() / 120, -20, 20)
        ranges = self.viewRange()
        if not across:   # about the baseline, which keeps its place on screen: a chromatogram's lowest point shown, else zero
            base = (self.data_span(*ranges[0]) or (0., 0.))[0] if self.follows else 0.
            self.setYRange(*(base + (value - base) * factor for value in ranges[1]), padding=0)
        else:
            centre = self.mapToView(event.pos())
            with self.moving_time("zoom"):
                self.setRange(xRange=[centre.x() + (value - centre.x()) * factor for value in ranges[0]],
                              yRange=ranges[1] if self.dimension == 1 else [centre.y() + (value - centre.y()) * factor for value in ranges[1]],
                              padding=0)
        self.remember()


def _hover_unless_dragging(scene, event, exitOnly=False):
    """pyqtgraph's hover events, except while a drag moves: they tell the items under the pointer that it is over
    them (a highlight, a tip), which nothing shows during a drag, and finding those items took a tenth of every frame
    of a pan. The release sends them again."""
    if not exitOnly and scene.dragButtons and event.type() == QEvent.Type.GraphicsSceneMouseMove:
        return
    type(scene).sendHoverEvents(scene, event, exitOnly)


def _segments(curve, pen):
    """Whether a trace is stroked as separate line segments (QPainter.drawLines) rather than one path: for any opaque
    solid pen wider than 1 px, smoothed or not. Qt strokes a wide path by outlining it first, about 250 ms for a noisy
    3,500-point trace where the segments take 4 ms and look the same; pyqtgraph segments only unsmoothed lines, for the
    overlap of smoothed ends, which does not show on an opaque pen. A broken line stays one path: each segment would
    start its dashes anew."""
    return pen.widthF() > 1. and pen.style() == Qt.PenStyle.SolidLine and pen.isSolid() and pen.color().alphaF() == 1.


class _ThinPlotItem(pg.PlotItem):
    """A plot item whose traces keep one point pair per half pixel (pyqtgraph's default: five per pixel) and, while
    the view stands still, are kept as pictures (``still``): a click that changes a band, a fill or a marker repaints
    the plot under it, and stroking the traces anew was most of that."""

    still = True

    def addItem(self, item, *args, **kargs):
        if isinstance(item, pg.PlotDataItem):
            item.opts["autoDownsampleFactor"] = THINNING
            item.curve._shouldUseDrawLineSegments = types.MethodType(_segments, item.curve)
            self._still(item)
        super().addItem(item, *args, **kargs)

    def set_still(self, still):
        """Traces as pictures and smoothed while the view stands still; stroked anew each frame, unsmoothed, while it moves
        (a smoothed stroke costs several times a plain one, and the eye does not follow its edges in motion)."""
        self.still = still
        for item in self.listDataItems():
            if isinstance(item, pg.PlotDataItem):
                self._still(item)

    def _still(self, item):
        item.curve.setCacheMode(CACHE if self.still else NO_CACHE)
        item.opts["antialias"] = item.curve.opts["antialias"] = self.still and pg.getConfigOption("antialias")
        thinning = THINNING if self.still else MOVING_THINNING
        if item.opts["autoDownsampleFactor"] != thinning:
            item.opts["autoDownsampleFactor"] = thinning
            item._datasetDisplay = None   # thinned again at the next paint
            item.updateItems(styleUpdate=False)
        item.curve.update()


class GesturePlotWidget(pg.PlotWidget):
    """A plot whose keys drive its ``GestureViewBox``; ``partners`` are other view boxes that change mode with it.

    Drawn as the NMR viewer's plots are, for frames under 16.7 ms on a slow computer: the NMR viewer's axis (each
    tick label measured once), no SI-prefix check, traces thinned to the pixel grid and clipped to the view. While the
    wheel or a pan moves it or a partner, only the main ticks are drawn and the traces are stroked unsmoothed and not
    kept as pictures; all comes back once the view has stood still for ``STILL_MS``. A range set by the viewer is no
    move: it would cost the plot two more paints (moving, then still again)."""

    escaped = Signal()   # Esc: the viewer also clears its selection
    deleted = Signal()   # Delete: the viewer removes what is selected

    def __init__(self, dimension=1, **options):
        background = options.pop("background", "default")
        super().__init__(background=background, plotItem=_ThinPlotItem(
            viewBox=GestureViewBox(dimension), axisItems={name: ShiftAxis(name) for name in AXES}, **options))
        self.partners = []
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for name in ("left", "bottom", "top", "right"):   # the check rewrote even a hidden axis's label at every view change
            self.getAxis(name).enableAutoSIPrefix(False)
        self.plotItem.setDownsampling(auto=True, mode="peak")
        self.plotItem.setClipToView(True)
        self._still = QTimer(self, singleShot=True, interval=STILL_MS)
        self._still.timeout.connect(self._stood_still)
        self.getViewBox().plot_widget = self
        # pyqtgraph places what a view box holds only when it paints, and the move that causes then asks for a second
        # paint of the frame (a plot linked to another's time axis painted twice per step of a pan): placed now, once.
        self.getViewBox().sigRangeChanged.connect(lambda view, *_: view.updateMatrix())
        self.getViewBox().gestured.connect(self._gestured)
        self.scene().sendHoverEvents = types.MethodType(_hover_unless_dragging, self.scene())

    def showEvent(self, event):
        self.getViewBox().catch_up()
        super().showEvent(event)

    def _gestured(self, linked):
        for view in self._views() if linked else [self.getViewBox()]:   # linked plots move with its time axis
            widget = getattr(view, "plot_widget", None)
            if widget is not None and isValid(widget):
                widget._moving()

    def _moving(self):
        if not self._still.isActive():
            self._ticks(0)
            self.plotItem.set_still(False)
        self._still.start()

    def _stood_still(self):
        if isValid(self) and self.plotItem is not None:
            self._ticks(FINE_TICKS)
            self.plotItem.set_still(True)

    def moving(self) -> bool:
        """Whether the view moved less than ``STILL_MS`` ago."""
        return self._still.isActive()

    def _ticks(self, level):
        if not isValid(self) or self.plotItem is None:
            return
        for name in AXES:
            axis = self.getAxis(name)
            if axis.style["maxTickLevel"] != level:
                axis.setStyle(maxTickLevel=level)

    def _views(self):
        """This plot's view box and its partners': those that still exist (a closing window loses focus plot by plot)."""
        own = [self.plotItem.getViewBox()] if self.plotItem is not None else []
        return [view for view in own + self.partners if isValid(view)]

    def keyPressEvent(self, event):
        view, key = self.getViewBox(), event.key()
        if key == Qt.Key.Key_Space:
            for each in self._views():
                each.space_pan = True
                each.update_cursor()
        elif key in TOOL_KEYS:   # the partners take the new tool and mode, not a step of their own
            view.set_tool(TOOL_KEYS[key])
            for each in self._views():
                each.take_tool(view)
        elif key == Qt.Key.Key_Escape:
            for each in self._views():
                each.home_tool()
            self.escaped.emit()
        elif key == Qt.Key.Key_Delete:
            self.deleted.emit()
        elif key == Qt.Key.Key_F:
            for each in self._views():
                each.fit_spectrum()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            (view.back if key == Qt.Key.Key_Left else view.forward)()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def _end_space_pan(self):
        for each in self._views():
            each.space_pan = False
            each.update_cursor()

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._end_space_pan()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._end_space_pan()
        super().focusOutEvent(event)
