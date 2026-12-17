"""A picture of a window of a spectrum, for a model that looks at the data as a chemist does.

The Full analysis sees the spectra and works on them with every tool it has.
The independent analyses spent three of their 24 minutes drawing regions to look at; this draws one in
a call: a 1D window with its axis, the app's picked peaks (with the listed compound each is given to), the signals of
the typed table as brackets with their hydrogens, or a window of a 2D map as contours with its picked cross-peaks.
Drawn with Qt onto an image in memory (no window, no file); the PNG goes back to the model as an image.
"""
from __future__ import annotations

WIDTH, HEIGHT = 920, 400         # pixels: about 500 tokens as an image
MOST_LABELS = 28                 # picked peaks labeled in one picture, the tallest
LEVELS_FLOOR = 6.                # contours of a map start this many times its noise


def _application():
    """Qt needs an application object before it draws text; outside the app (a script, a test) one is made, off screen."""
    import os

    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _application.made = QGuiApplication(["spectrum-view"])
    return QGuiApplication.instance()


def _ticks(low: float, high: float, most: int = 12) -> list[float]:
    import math
    span = max(high - low, 1e-9)
    step = 10 ** math.floor(math.log10(span / most))
    step = next(step * factor for factor in (1, 2, 5, 10, 20) if span / (step * factor) <= most)
    first = math.ceil(low / step) * step
    return [round(first + index * step, 10) for index in range(int((high - first) / step) + 1)]


def _png(image) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data())


def trace_png(x, y, noise: float, low: float, high: float, title: str, peaks=(), signals=(), scale: float = 1.) -> bytes:
    """A window of a 1D spectrum: ``x`` ascending in ppm, ``y`` its values. ``peaks``: ``[(ppm, label)]`` drawn as
    ticks above the trace (``MOST_LABELS`` tallest labeled); ``signals``: ``[(low, high, label)]`` drawn as brackets
    under it. ``scale``: how many times the tallest line would overfill the picture (10: small signals ten times
    larger, the tall ones cut off at the top, which the picture says)."""
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

    from .ui.fonts import figure_font   # the app's own typeface: off screen Qt has no system fonts

    _application()
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    inside = (x >= low) & (x <= high)
    xs, ys = x[inside], y[inside]
    image = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setFont(figure_font(13))
    plot = QRectF(18, 46, WIDTH - 36, HEIGHT - 46 - 78)
    top = max(float(ys.max()) if len(ys) else 1., 3 * noise) / max(float(scale), 1e-6)
    floor = -.06 * top

    def across(ppm):   # ppm runs right to left, as on every NMR axis
        return plot.right() - (np.asarray(ppm) - low) / (high - low) * plot.width()

    def up(value):
        return plot.bottom() - (np.clip(np.asarray(value), floor, top) - floor) / (top - floor) * plot.height()

    painter.setPen(QPen(QColor("#b0b0b0"), 1))
    painter.drawLine(QPointF(plot.left(), float(up(0.))), QPointF(plot.right(), float(up(0.))))
    painter.setPen(QPen(QColor("#202020"), 1.2))
    painter.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(across(xs), up(ys))]))
    painter.setPen(QPen(QColor("#202020"), 1))
    painter.drawLine(plot.bottomLeft(), plot.bottomRight())
    for tick in _ticks(low, high):
        at = float(across(tick))
        painter.drawLine(QPointF(at, plot.bottom()), QPointF(at, plot.bottom() + 5))
        painter.drawText(QRectF(at - 40, plot.bottom() + 6, 80, 16), Qt.AlignmentFlag.AlignHCenter, f"{tick:g}")
    painter.drawText(QRectF(plot.left(), plot.bottom() + 22, plot.width(), 16), Qt.AlignmentFlag.AlignHCenter, "ppm")
    # the app's signals as brackets under the axis: what it took as one multiplet, and its hydrogens
    painter.setPen(QPen(QColor("#1f5fa8"), 1.4))
    for row, (start, end, label) in enumerate(sorted(signals, key=lambda entry: -entry[1])):
        left, right, base = float(across(min(end, high))), float(across(max(start, low))), plot.bottom() + 42 + 16 * (row % 2)
        painter.drawLine(QPointF(left, base), QPointF(right, base))
        painter.drawLine(QPointF(left, base - 3), QPointF(left, base + 3))
        painter.drawLine(QPointF(right, base - 3), QPointF(right, base + 3))
        painter.drawText(QRectF((left + right) / 2 - 90, base + 1, 180, 15), Qt.AlignmentFlag.AlignHCenter, label)
    # the app's picked peaks as ticks above the trace, the tallest labeled
    heights = {ppm: float(np.interp(ppm, x, y)) for ppm, _ in peaks if low <= ppm <= high}
    labeled = set(sorted(heights, key=heights.get, reverse=True)[:MOST_LABELS])
    painter.setFont(figure_font(11))
    for ppm, label in peaks:
        if ppm not in heights:
            continue
        at, tip = float(across(ppm)), float(up(heights[ppm]))
        painter.setPen(QPen(QColor("#c0392b"), 1))
        painter.drawLine(QPointF(at, max(tip - 4, plot.top())), QPointF(at, max(tip - 14, plot.top() - 10)))
        if ppm in labeled:
            painter.save()
            painter.translate(at + 3, max(tip - 16, plot.top() - 12))
            painter.rotate(-90)
            painter.drawText(QPointF(0, 0), label)
            painter.restore()
    painter.setPen(QPen(QColor("#202020"), 1))
    painter.setFont(figure_font(13))
    cut = len(ys) and float(ys.max()) > top
    painter.drawText(QRectF(8, 4, WIDTH - 16, 34), Qt.TextFlag.TextWordWrap,
                     title + (f" Vertical scale times {scale:g}: lines taller than the picture are cut off at the top." if cut else "")
                     + " Red ticks: the app's picked peaks. Blue brackets: the app's multiplets with their hydrogens.")
    painter.end()
    return _png(image)


def stack_png(traces, low: float, high: float, title: str) -> bytes:
    """One window of several 1D spectra stacked, the first on top: ``traces`` ``[(x ascending, y, label)]``, each
    scaled to its own tallest point in the window, so the shapes and positions compare and the heights do not."""
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

    from .ui.fonts import figure_font

    _application()
    height = max(HEIGHT, 46 + 70 * len(traces) + 40)
    image = QImage(WIDTH, height, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    plot = QRectF(18, 46, WIDTH - 36, height - 46 - 40)
    band = plot.height() / max(len(traces), 1)

    def across(ppm):
        return plot.right() - (np.asarray(ppm) - low) / (high - low) * plot.width()

    for row, (x, y, label) in enumerate(traces):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        inside = (x >= low) & (x <= high)
        xs, ys = x[inside], y[inside]
        base, top = plot.top() + (row + 1) * band - 6, max(float(ys.max()) if len(ys) else 1., 1e-12)
        points = [QPointF(float(a), float(base - max(b, -.05 * top) / top * (band - 14))) for a, b in zip(across(xs), ys)]
        painter.setPen(QPen(QColor("#202020"), 1.1))
        painter.drawPolyline(QPolygonF(points))
        painter.setFont(figure_font(11))
        painter.setPen(QPen(QColor("#1f5fa8"), 1))
        painter.drawText(QRectF(plot.left(), base - band + 8, plot.width(), 14), Qt.AlignmentFlag.AlignLeft, label)
    painter.setPen(QPen(QColor("#202020"), 1))
    painter.setFont(figure_font(13))
    painter.drawLine(plot.bottomLeft(), plot.bottomRight())
    for tick in _ticks(low, high):
        at = float(across(tick))
        painter.drawLine(QPointF(at, plot.bottom()), QPointF(at, plot.bottom() + 5))
        painter.drawText(QRectF(at - 40, plot.bottom() + 6, 80, 16), Qt.AlignmentFlag.AlignHCenter, f"{tick:g}")
    painter.drawText(QRectF(8, 4, WIDTH - 16, 34), Qt.TextFlag.TextWordWrap, title + " Each trace is scaled to its own tallest point here.")
    painter.end()
    return _png(image)


def map_png(x, y, z, noise: float, window, title: str, peaks=(), names=("1H", "13C")) -> bytes:
    """A window of a 2D map: ``x`` and ``y`` its axes in ppm (the first across, right to left; the second downwards),
    ``z[y, x]``, ``window`` = (x low, x high, y low, y high). Positive contours black, negative grey and dashed, from
    ``LEVELS_FLOOR`` times the noise, each level 1.8 times the last. ``peaks``: ``[(x ppm, y ppm, label)]`` as crosses."""
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

    from .ui.fonts import figure_font   # the app's own typeface: off screen Qt has no system fonts

    from .ui.workbench.nmr_plot import prepare_contours

    _application()
    x, y, z = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    x_low, x_high, y_low, y_high = window
    keep_x, keep_y = (x >= x_low) & (x <= x_high), (y >= y_low) & (y <= y_high)
    image = QImage(WIDTH, HEIGHT + 130, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setFont(figure_font(13))
    plot = QRectF(70, 46, WIDTH - 90, HEIGHT + 130 - 46 - 50)

    def across(ppm):
        return plot.right() - (np.asarray(ppm) - x_low) / (x_high - x_low) * plot.width()

    def down(ppm):
        return plot.top() + (np.asarray(ppm) - y_low) / (y_high - y_low) * plot.height()

    part = z[np.ix_(keep_y, keep_x)]
    floor = LEVELS_FLOOR * noise
    if part.size and float(np.abs(part).max()) > floor:
        drawn = prepare_contours(x[keep_x], y[keep_y], part, floor)
        for sign, colour, style in ((1, "#202020", Qt.PenStyle.SolidLine), (-1, "#8a8a8a", Qt.PenStyle.DashLine)):
            points = drawn[sign]
            painter.setPen(QPen(QColor(colour), .8, style))
            for piece in np.split(points, np.flatnonzero(np.isnan(points[:, 0]))):
                piece = piece[~np.isnan(piece[:, 0])]
                if len(piece) > 1:
                    painter.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(across(piece[:, 0]), down(piece[:, 1]))]))
    painter.setPen(QPen(QColor("#202020"), 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(plot)
    for tick in _ticks(x_low, x_high):
        at = float(across(tick))
        painter.drawLine(QPointF(at, plot.bottom()), QPointF(at, plot.bottom() + 5))
        painter.drawText(QRectF(at - 40, plot.bottom() + 6, 80, 16), Qt.AlignmentFlag.AlignHCenter, f"{tick:g}")
    for tick in _ticks(y_low, y_high, 10):
        at = float(down(tick))
        painter.drawLine(QPointF(plot.left() - 5, at), QPointF(plot.left(), at))
        painter.drawText(QRectF(0, at - 8, plot.left() - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{tick:g}")
    painter.drawText(QRectF(plot.left(), plot.bottom() + 24, plot.width(), 16), Qt.AlignmentFlag.AlignHCenter, f"{names[0]} (ppm)")
    painter.setFont(figure_font(11))
    painter.setPen(QPen(QColor("#c0392b"), 1.2))
    for at_x, at_y, label in [peak for peak in peaks if x_low <= peak[0] <= x_high and y_low <= peak[1] <= y_high][:MOST_LABELS]:
        centre = QPointF(float(across(at_x)), float(down(at_y)))
        painter.drawLine(QPointF(centre.x() - 5, centre.y()), QPointF(centre.x() + 5, centre.y()))
        painter.drawLine(QPointF(centre.x(), centre.y() - 5), QPointF(centre.x(), centre.y() + 5))
        painter.drawText(QPointF(centre.x() + 6, centre.y() - 4), label)
    painter.setPen(QPen(QColor("#202020"), 1))
    painter.setFont(figure_font(13))
    painter.drawText(QRectF(8, 4, WIDTH - 16, 34), Qt.TextFlag.TextWordWrap,
                     title + f" {names[1]} runs downwards. Contours from {LEVELS_FLOOR:g} times the noise, each 1.8 times the last; negative ones "
                     "grey and dashed. Red crosses: the app's picked cross-peaks.")
    painter.end()
    return _png(image)
