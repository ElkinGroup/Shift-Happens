"""The NMR viewer's tool icons, the panels' close, pop-out and pop-in buttons (``window``), the tabs' close button
(``theme.Style``), the marks of the two analysis buttons and of the report's ChemDraw export, drawn as lines in a
24-unit box so they are sharp at any display ratio.

They take the theme's colours for a ``segment`` button: grey words, deep blue when checked, light grey when disabled;
an icon given a colour (a primary button's white words) keeps it in every state but disabled.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPainterPath, QPen, QPixmap

from ..theme import COLORS

KINDS = ("zoom", "zoom height", "zoom box", "pan", "pan across", "pan up", "select", "pick", "integrate", "measure",
         "fit", "back", "forward", "phase", "superimpose", "predicted", "full screen", "leave full screen", "find peak", "ratios",
         "close", "pop out", "pop in", "bolt", "fold", "unfold", "structure")


def _head(path, tip, angle):
    """An open arrowhead at ``tip`` for a line coming from ``angle`` (radians, 0 = from the left)."""
    for turn in (.6, -.6):
        path.moveTo(tip.x() - 4 * math.cos(angle + turn), tip.y() - 4 * math.sin(angle + turn))
        path.lineTo(tip)


def _lines(path, *points):
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)


def icon_path(kind: str) -> QPainterPath:
    """The lines of one icon."""
    path = QPainterPath()
    if kind.startswith("zoom"):   # a magnifier; what it zooms is drawn inside the glass
        path.addEllipse(QPointF(10, 10), 6.5, 6.5)
        _lines(path, (14.8, 14.8), (20.5, 20.5))
        if kind == "zoom height":
            _lines(path, (10, 6.5), (10, 13.5))
        elif kind == "zoom box":
            path.addRect(QRectF(7.5, 7.5, 5, 5))
    elif kind.startswith("pan"):   # arrows the way the spectrum moves
        if kind != "pan up":
            _lines(path, (3, 12), (21, 12))
            _head(path, QPointF(21, 12), 0)
            _head(path, QPointF(3, 12), math.pi)
        if kind != "pan across":
            _lines(path, (12, 3), (12, 21))
            _head(path, QPointF(12, 21), math.pi / 2)
            _head(path, QPointF(12, 3), -math.pi / 2)
    elif kind == "close":   # a thin cross: a panel's or a tab's close button (``theme.Style``)
        _lines(path, (7, 7), (17, 17))
        _lines(path, (17, 7), (7, 17))
    elif kind in ("pop out", "pop in"):   # an arrow leaving a box, or coming into it: a panel's button that moves it
        # into a window of its own, or, on that window, back into the main one
        _lines(path, (11, 5), (6, 5), (5, 6), (5, 18), (6, 19), (18, 19), (19, 18), (19, 13))
        _lines(path, (12, 12), (19, 5))
        if kind == "pop out":
            _lines(path, (14, 5), (19, 5), (19, 10))
        else:
            _lines(path, (12, 7), (12, 12), (17, 12))
    elif kind == "pencil":   # edit: a pencil, its point at the lower left
        _lines(path, (4, 20), (5, 15), (16, 4), (20, 8), (9, 19), (4, 20))
        _lines(path, (13.5, 6.5), (17.5, 10.5))
    elif kind == "select":   # a pointer
        _lines(path, (7, 3), (7, 19), (10.8, 15.3), (13.6, 21), (16, 19.9), (13.3, 14.3), (18.5, 14.3), (7, 3))
    elif kind == "pick":   # a peak with a mark above its top
        _lines(path, (3, 20), (9, 20), (12, 9), (15, 20), (21, 20))
        _lines(path, (9.5, 3), (14.5, 3), (12, 6), (9.5, 3))
    elif kind == "integrate":   # the integral sign
        path.moveTo(16.5, 4.5)
        path.cubicTo(14.5, 2, 12, 3.5, 12, 8)
        path.lineTo(12, 16)
        path.cubicTo(12, 20.5, 9.5, 22, 7.5, 19.5)
    elif kind == "measure":   # a distance between two bars
        _lines(path, (3, 7), (3, 17))
        _lines(path, (21, 7), (21, 17))
        _lines(path, (5, 12), (19, 12))
        _head(path, QPointF(19, 12), 0)
        _head(path, QPointF(5, 12), math.pi)
    elif kind == "fit":   # four corners: everything
        for (x, y), (dx, dy) in (((3, 3), (1, 1)), ((21, 3), (-1, 1)), ((21, 21), (-1, -1)), ((3, 21), (1, -1))):
            _lines(path, (x, y + 5 * dy), (x, y), (x + 5 * dx, y))
    elif kind in ("full screen", "leave full screen", "find peak"):   # arrows to the four corners, or in from them
        out = kind == "full screen"
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            inner, outer = QPointF(12 + 3 * dx, 12 + 3 * dy), QPointF(12 + 8.5 * dx, 12 + 8.5 * dy)
            start, tip = (inner, outer) if out else (outer, inner)
            _lines(path, (start.x(), start.y()), (tip.x(), tip.y()))
            _head(path, tip, math.atan2(tip.y() - start.y(), tip.x() - start.x()))
    elif kind in ("back", "forward"):
        left, right = (19, 5) if kind == "back" else (5, 19)
        _lines(path, (left, 12), (right, 12))
        _head(path, QPointF(right, 12), math.pi if kind == "back" else 0)
    elif kind == "phase":   # phi
        path.addEllipse(QPointF(12, 13), 5.5, 5)
        _lines(path, (12, 4), (12, 22))
    elif kind == "superimpose":   # two traces laid over each other
        _lines(path, (3, 18), (8, 18), (10.5, 7), (13, 18), (21, 18))
        _lines(path, (3, 18), (11, 18), (13.5, 10), (16, 18))
    elif kind == "predicted":   # a compound's marker over a dashed stick
        _lines(path, (12, 3), (15, 6), (12, 9), (9, 6), (12, 3))
        for top in (11, 15):
            _lines(path, (12, top), (12, top + 2))
        _lines(path, (5, 20.5), (19, 20.5))
    elif kind == "ratios":   # the integral sign over a bracketed stretch of baseline: what a ratio was measured from
        path.moveTo(15.5, 3.5)
        path.cubicTo(13.5, 1.5, 11.5, 3, 11.5, 6.5)
        path.lineTo(11.5, 12.5)
        path.cubicTo(11.5, 16, 9.5, 17, 8, 15)
        _lines(path, (5, 18), (5, 21), (19, 21), (19, 18))
    elif kind == "bolt":   # a lightning bolt: Quick analysis
        _lines(path, (14, 2.5), (5.5, 13.5), (11.5, 13.5), (10, 21.5), (18.5, 10.5), (12.5, 10.5), (14, 2.5))
    elif kind == "fold":   # a chevron pointing down: what is open folds to one line
        _lines(path, (6, 9), (12, 15), (18, 9))
    elif kind == "unfold":   # a chevron pointing right: a folded line opens
        _lines(path, (9, 6), (15, 12), (9, 18))
    elif kind == "browser":  # a globe: interactive HTML viewing copy
        path.addEllipse(QPointF(12, 12), 8.5, 8.5)
        path.addEllipse(QPointF(12, 12), 4.0, 8.5)
        _lines(path, (3.8, 12), (20.2, 12))
        _lines(path, (5.2, 7.5), (18.8, 7.5))
        _lines(path, (5.2, 16.5), (18.8, 16.5))
    elif kind == "copy":     # two overlapping pages: copy figure to clipboard
        path.addRect(QRectF(8.5, 4.0, 10.5, 13.0))
        _lines(path, (8.5, 7.5), (5.0, 7.5), (5.0, 20.0), (15.5, 20.0), (15.5, 17.0))
    elif kind == "structure":   # a ring with one bond leaving it: a drawn structure (Export to ChemDraw)
        _lines(path, (10.5, 6.5), (16.1, 9.75), (16.1, 16.25), (10.5, 19.5), (4.9, 16.25), (4.9, 9.75), (10.5, 6.5))
        _lines(path, (16.1, 9.75), (20.5, 7.2))
    else:
        raise ValueError(f"No icon called {kind!r}.")
    return path


class LineIcon(QIconEngine):
    """Paints ``icon_path(kind)`` scaled to the size asked for, in the colour of the button's state, or in ``colour``
    (a theme colour's name) in every state but disabled."""

    def __init__(self, kind: str, colour: str = ""):
        super().__init__()
        self.kind, self.colour, self.path = kind, colour, icon_path(kind)
        self._drawn = {}   # (width, height, mode, state, ratio) -> pixmap: the plot's corner buttons repaint with every frame

    def paint(self, painter: QPainter, rect, mode, state):
        colour = (COLORS["placeholder"] if mode == QIcon.Mode.Disabled else COLORS[self.colour] if self.colour
                  else COLORS["ink"] if state == QIcon.State.On or mode in (QIcon.Mode.Active, QIcon.Mode.Selected)
                  else COLORS["text_2"])
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = min(rect.width(), rect.height()) / 24
        painter.translate(rect.x() + (rect.width() - 24 * scale) / 2, rect.y() + (rect.height() - 24 * scale) / 2)
        painter.scale(scale, scale)
        pen = QPen(QColor(colour), 1.7)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path)
        painter.restore()

    def pixmap(self, size, mode, state):
        return self.scaledPixmap(size, mode, state, 1.)

    def scaledPixmap(self, size, mode, state, scale):
        """A transparent pixmap with the icon drawn on it, sharp on a display of this ratio. Qt's own default
        leaves the pixmap unfilled, which showed as noise behind the lines."""
        key = (size.width(), size.height(), mode, state, scale)
        if key not in self._drawn:
            self._drawn[key] = self._draw(size, mode, state, scale)
        return self._drawn[key]

    def _draw(self, size, mode, state, scale):
        pixmap = QPixmap(QSize(round(size.width() * scale), round(size.height() * scale)))
        pixmap.fill(Qt.GlobalColor.transparent)
        pixmap.setDevicePixelRatio(scale)
        painter = QPainter(pixmap)
        self.paint(painter, QRect(0, 0, size.width(), size.height()), mode, state)
        painter.end()
        return pixmap

    def clone(self):
        return LineIcon(self.kind, self.colour)


def line_icon(kind: str, colour: str = "") -> QIcon:
    return QIcon(LineIcon(kind, colour))
