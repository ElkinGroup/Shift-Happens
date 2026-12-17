"""The look of the app: greys leaning to the brand's blue, all from one tone, applied once to the application.

A pale blue-grey page carries white cards and panels with a hairline edge. Every grey is the one tone (``TONE``, a
navy of the page's hue) mixed over white at a fixed share (an edge 8 %, a card's edge 10 %, a fill 6 %, a field
4.5 %; the page is the tone at 4 %) or laid clear over what is under it for a state (under the pointer 5 %, pressed
or chosen 9 %). Text is the logo's ink and two lighter slates. The brand's copper blues are kept for the main action
of a screen (its gradient), for what is selected and for the keyboard's focus (one 2 px ring); red is a caution.
Corners come in three sizes: 8 px for cards, panels, menus and popups;
6 px for controls; fully round for pills (the main action, chips, counts, badges; Qt does not clamp a radius, so a
pill's is just under half its height). Text on screen is in the system's interface font at 14 px, with 13 px menus
and headings, 12 px captions and 11 px counts, regular or semibold (``SEMIBOLD``); the start page's title alone is
larger. What is printed or drawn as a figure stays in Arial (``fonts.figure_font``) and the Elkin greys. Light theme
only: spectra are drawn on white.

Every margin and gap is a step of the spacing scale below (``GAP_SMALL`` to ``PAGE``), and corners painted in code
use ``RADIUS`` or ``RADIUS_SMALL``, so that the pieces line up with each other.

Widgets take their look from a role, never from an inline stylesheet: ``set_role(widget, "primary")``.

Roles
- containers: ``workspace``, ``bar`` and ``panel`` (the grey page: a screen, a strip of controls, a side column),
  ``header`` (the white bar at the top of a screen, with a hairline under it),
  ``card`` (a white rounded box with a hairline edge; ``suggested="true"`` makes the edge dashed,
  ``selected="true"`` deep blue), ``dropArea`` (a large dashed frame; property ``active="true"``
  while a drag is over it), ``placeholder`` (a slot whose piece is not built yet);
- text: ``pageTitle``, ``sectionTitle``, ``cardTitle`` (a name on a card), ``muted``, ``caption``;
- boxes with a message: ``subject`` (blue tint: what was just done or found), ``note`` (grey: an explanation),
  ``warning`` (red tint: a caution), ``notice`` (one grey line of import notes). For a sentence
  that may wrap use ``Callout(text, role)``: Qt gives a wrapping label with padding the wrong height;
- floating: ``popup`` (a white card with a shadow over the window; ``caution="true"`` gives it the red tint), best
  made with ``Popup(text, caution)``; ``alert`` (a small round red "!" button that reopens a caution);
- buttons: ``primary`` (the main actions of a screen; a pill, deep running to copper blue), ``secondary`` (the
  default look: a light grey fill), ``accent`` (a darker grey fill: not the main action, but should be seen),
  ``ghost`` (clear at rest, grey under the pointer: a row of controls beside the main action), ``link``, ``danger``,
  ``segment`` (checkable words; grey when chosen), ``tool`` (an icon alone, a 28 px square; grey when chosen),
  ``tab`` (checkable; ink words on a 2 px ink underline when chosen), ``chip`` (a pill; properties
  ``selected="true"`` and ``shown="true"``, or checked), ``info`` (a small round "i" whose tooltip explains);
- ``badge``: a small label; ``set_result(label, word)`` colours it by result word.

Colours for painters, pyqtgraph pens and SVG come from ``COLORS`` (token names), ``SERIES`` (overlaid traces, in
order) and ``RESULT_COLORS`` (fill, ink and outline per result word).

The logo (``ui/assets/logo``, its README says which file is for what): ``app_icon()`` is the window's and taskbar's
icon, ``logo_pixmap(size)`` the tile as a picture, ``Lockup`` the tile with the app's name beside it.

A compound is told from the others by its marker, a small shape that can carry a number: ``marker(index)`` gives
the shape, colour and whether it is solid; ``draw_marker`` and ``marker_pixmap`` draw it, ``marker_path`` is its
outline. The first twelve differ from each other in shape or in being solid or outlined, so none is told apart by
colour alone.
"""

from __future__ import annotations

import functools
from pathlib import Path
from string import Template
import sys
from typing import NamedTuple

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QPropertyAnimation, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QIcon, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPalette, QPen,
                           QPixmap)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QFrame, QGraphicsDropShadowEffect,
                               QGraphicsOpacityEffect, QHBoxLayout,
                               QLabel, QMenu, QProxyStyle, QSizePolicy, QStyle, QTabBar, QToolButton, QVBoxLayout, QWidget)

from .fonts import SEMIBOLD_FAMILIES, configure_fonts


# The one tone every grey of the window is mixed from: a navy with the hue of the page (at 4 % over white it is
# #F5F7FA, the page but for one step of blue). A near-black ink cannot do it: at these shares its mixes come out
# neutral (#1B2333 at 6 % is #F1F2F3), which reads as grey laid on the blue page.
TONE = "#00307A"


def _mixed(share: float, over: str = "#FFFFFF") -> str:
    """The tone at ``share`` over ``over``, as one opaque colour: for an edge or a fill that sits on a white card."""
    tone, ground = (tuple(int(colour[at:at + 2], 16) for at in (1, 3, 5)) for colour in (TONE, over))
    return "#" + "".join(f"{round(below + (above - below) * share):02X}" for above, below in zip(tone, ground))


def _veiled(share: float, colour: str = TONE) -> str:
    """``colour`` at ``share`` and otherwise clear (#AARRGGBB, which stylesheets and painters both read): for a state
    such as hover, which must darken a white card and the grey page alike."""
    return f"#{round(share * 255):02X}{colour[1:]}"


COLORS = {
    "teal_tint": "#CDE0E1", "teal_light": "#57979B", "teal": "#006D72", "teal_dark": "#004C50",
    "purple_tint": "#DBD9F3", "purple_light": "#8680D5", "purple": "#5554AE", "purple_dark": "#373883",
    "red_tint": "#F2D1CE", "red_light": "#D2645B", "red": "#A52F2F", "red_dark": "#7A1118",
    "grey_1000": "#000000", "grey_800": "#333333", "grey_600": "#666666", "grey_400": "#999999",
    "grey_200": "#CCCCCC", "grey_100": "#E6E6E6", "grey_0": "#FFFFFF",
    "blue": "#1A619F", "green": "#007D00", "magenta": "#7A2B73",
    # The window's own grays, which lean to the logo's blue, with everything else adapted to them:
    # the page, the white of cards and panels, the tone mixed over white at fixed shares for edges and fills,
    # and text in the logo's ink and slates of the same hue (on the page: ink 16.7, text 9.7, text_2 5.6 to 1; the
    # placeholder, 2.4 to 1, is for words not yet typed and controls that are off). Spectra, markers and print keep
    # the Elkin grays above.
    "bg": "#FFFFFF", "surface": "#F5F7FB",
    "ink": "#0F172A", "text": "#334155", "text_2": "#566479", "placeholder": "#94A3B8",
    "field": _mixed(.045), "fill": _mixed(.06), "hairline": _mixed(.08), "panel_rule": _mixed(.10), "rule": _mixed(.20),
    # states, clear but for the tone's share: under the pointer, a filled control at rest, pressed or chosen, a filled
    # control pressed, a scrollbar's handle (at rest, under the pointer)
    "hover": _veiled(.05), "tint": _veiled(.06), "press": _veiled(.09), "deep": _veiled(.14),
    "handle": _veiled(.20), "handle_hover": _veiled(.35),
    # Beyond the Elkin palette, on screen only: the app's brand, whose colors follow
    # the logo's: copper blues after copper(II) salts. Deep copper blue (tetraammine) marks
    # what is selected, links and the keyboard's focus (a ring of it at 70 %); the main action of a screen runs from
    # deep to copper blue, as the logo's gradient does before it reaches cyan (white words on cyan are unreadable,
    # 1.8:1). The tints are the gradient's middle on white. Print keeps the Elkin palette.
    "brand_deep": "#1E3FC4", "brand_blue": "#1597E5", "brand_cyan": "#22D3EE", "brand_dark": "#172F93", "brand_ink": "#0F172A",
    "brand_tint": "#EDF3FC", "brand_rule": "#D6E4F7", "focus": _veiled(.70, "#1E3FC4"),
    # The compound markers' six colours, also beyond the Elkin palette and, since a marker identifies its compound
    # wherever it is drawn, in print too. This set ("Even") was chosen from four pictured ones.
    "marker_indigo": "#6B70FC", "marker_sky": "#34B8FD", "marker_emerald": "#00AF78", "marker_amber": "#F59E0B",
    "marker_pink": "#FF67B5", "marker_slate": "#64748B",
}

# A heading's weight in a stylesheet. On Windows, Qt finds only Regular and Bold in the interface family and draws 500
# as Regular and 600 as Bold; the semibold is a family of its own, named here. (Qt takes the first installed family of
# the list; with none installed it would take another typeface, so other systems ask for the weight alone.)
SEMIBOLD = ("font-family: " + ", ".join(f'"{family}"' for family in SEMIBOLD_FAMILIES) + "; " if sys.platform == "win32"
            else "") + "font-weight: 600;"

# The spacing scale, in pixels (the design system's steps). Use the name that says what the space is for.
GAP_SMALL = 4     # a marker and its label; an icon and its text
GAP = 8           # controls in one row; lines inside a card
GAP_LARGE = 12    # one card or list row and the next
PAD = 16          # inside a card or a panel, and around a strip of controls
GUTTER = 24       # one block of a screen and the next
PAGE = 32         # around a whole screen
RADIUS = 8        # corners of cards, panels, menus and popups
# Every structure on screen is drawn at one of two bond lengths, in pixels at 100 % (Qt scales them with the
# display), and never scaled to fit: a large molecule gets a larger drawing, or the room scrolls
# (one standard size for structure bond lengths across the board). BOND where a structure is looked at
# (details, the editor, assignments); BOND_SMALL where it is one of many (bank rows, scheme tiles, start page
# icons). Print keeps the ACS bond length of the report.
BOND = 21.
BOND_SMALL = 11.
RADIUS_SMALL = 6      # corners of controls: buttons, fields, tool buttons

# Overlaid traces, first to last. Red stays free for cautions; blue comes last because it is hard to tell from
# purple with deuteranopia.
SERIES = tuple(COLORS[name] for name in ("teal", "purple", "green", "magenta", "blue"))

# Result word -> (fill, ink, outline), by result_text's states, so a renamed word keeps its colours.
STATE_COLORS = {
    "found": (COLORS["teal"], COLORS["grey_0"], COLORS["teal"]),
    "tentative": (COLORS["teal_tint"], COLORS["teal_dark"], COLORS["teal_tint"]),
    "lcms": (COLORS["brand_tint"], COLORS["brand_deep"], COLORS["brand_tint"]),
    "apart": (COLORS["purple_tint"], COLORS["purple_dark"], COLORS["purple_tint"]),
    "not_found": (COLORS["fill"], COLORS["grey_600"], COLORS["fill"]),
    "not_checked": (COLORS["bg"], COLORS["grey_600"], COLORS["grey_200"]),
}


def _result_colors():
    # Two states can share a word (tentative and apart are both "Possibly"): the first state's colours stand.
    # "Likely" is a word of Claude's reading only, and shares the rule's tentative state with "Possibly": its badge is
    # shaded between Possibly's and Found's ("likely is shaded darker than possibly but lighter than
    # certain"): the design system's light teal, with black ink (6.3 to 1 on it; white would be 3.3 to 1).
    from ..result_text import WORDS
    colors = {}
    for state, shades in STATE_COLORS.items():
        colors.setdefault(WORDS[state], shades)
    colors.setdefault("Likely", (COLORS["teal_light"], COLORS["ink"], COLORS["teal_light"]))
    return colors


RESULT_COLORS = _result_colors()


class Marker(NamedTuple):
    """What tells one compound from the others wherever it is drawn: on its card, at its peaks, in the report."""
    shape: str      # one of MARKER_SHAPES
    colour: str     # "#RRGGBB": the marker's own colour
    filled: bool    # solid, or a band of the colour round a white middle

    @property
    def line(self) -> str:
        """The colour for a line drawn for this compound (a leader, a trace, an outline): the marker's colour,
        darkened just as far as a thin line needs to show on white. Amber and sky are too pale as they are."""
        return _shade(self.colour, contrast=3.)

    @property
    def edge(self) -> str:
        """The darker shade of the colour that outlines the marker and writes the number in an outlined one."""
        return _shade(self.colour, share=.42 if _luminance(self.colour) >= .2 else .3)


MARKER_SHAPES = ("circle", "square", "diamond", "triangle", "hexagon", "shield")
# Six mid-tones of like brightness. Smallest OKLab distance x 100 of any pair: 17.8 with normal vision, 8.3 with a
# simulated colour-vision deficiency (amber and pink); the design system asks for 15 and 8. As first written the set
# gave 3.1 (sky and emerald); lightness alone was moved until it passed, so emerald is deeper and sky and pink
# lighter than the others. None is a result word's colour, and none is near the red kept for cautions.
MARKER_COLOURS = tuple(COLORS[f"marker_{name}"] for name in ("indigo", "sky", "emerald", "amber", "pink", "slate"))


def marker(index: int) -> Marker:
    """The marker of the compound with this number, counted from 0.

    The shape repeats every six, solid for the first six and outlined for the next, so the first twelve differ in
    shape or in fill; the colour moves on by one with each round, so two markers of one shape also differ in colour.
    From the thirteenth on a shape and fill come back in another colour (36 different markers in all).
    """
    index %= 36
    return Marker(MARKER_SHAPES[index % 6], MARKER_COLOURS[(index + index // 6) % 6], index // 6 % 2 == 0)


class Drawing(NamedTuple):
    """A structure drawn by ``draw_structure``: SVG, where each atom's centre is in it, and its size in pixels."""
    svg: bytes
    atoms: tuple
    width: float
    height: float


def draw_structure(molblock: str = "", smiles: str = "", bond: float = BOND, numbered: bool = False,
                   hydrogens: bool = False, coloured: bool = False) -> Drawing:
    """``molblock`` (or ``smiles``) as SVG at ``bond`` pixels per bond, on nothing, the drawing as large as the
    molecule needs. ``numbered`` writes each atom's place beside it, counted from 1, as assignments name atoms;
    ``hydrogens`` keeps hydrogens the structure draws explicitly; ``coloured`` gives heteroatoms RDKit's element
    colours instead of black. An empty Drawing when nothing can be read."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from ..adapters.structures import layout
    mol = Chem.MolFromMolBlock(molblock, removeHs=not hydrogens) if molblock else Chem.MolFromSmiles(smiles or "")
    if mol is None or not mol.GetNumAtoms():
        return Drawing(b"", (), 1., 1.)
    if not mol.GetNumConformers() or not mol.GetConformer().GetPositions().any():
        layout(mol)    # a structure typed as SMILES has no drawing of its own
    # Bonds 1.5 units long afterwards; canonicalize=0 keeps the chemist's orientation (the default turns the molecule).
    rdDepictor.NormalizeDepiction(mol, canonicalize=0)
    # It leaves the median bond only near 1.5 (1.35 to 1.55 for one molecule brought in at different scales), so the
    # drawn bond would depend on the scale a drawing came in at: make the median bond exactly 1.5.
    conformer = mol.GetConformer()
    positions = conformer.GetPositions()
    lengths = sorted(float(((positions[b.GetBeginAtomIdx()] - positions[b.GetEndAtomIdx()]) ** 2).sum() ** .5)
                     for b in mol.GetBonds())
    if lengths and lengths[len(lengths) // 2] > 0:
        positions = positions * (1.5 / lengths[len(lengths) // 2])
        for index, place in enumerate(positions):
            conformer.SetAtomPosition(index, place.tolist())
    margin = .8 * bond      # room for an atom's label and a number beside it
    width, height = ((positions[:, axis].max() - positions[:, axis].min()) / 1.5 * bond + 2 * margin for axis in (0, 1))
    # A canvas of the molecule's own size: left to choose (-1, -1), RDKit sizes it at its default scale, about three
    # times too large at BOND_SMALL. With a fixed size and a fixed bond length it draws at that length, centred.
    drawer = rdMolDraw2D.MolDraw2DSVG(max(1, round(width)), max(1, round(height)))
    options = drawer.drawOptions()
    if not coloured:
        options.useBWAtomPalette()
    options.clearBackground = False
    options.fixedBondLength = bond / 1.5      # alone: with scalingFactor too, RDKit draws it about 8 % shorter
    options.fixedFontSize = max(9, round(bond * .58))
    options.bondLineWidth = max(1., bond / 17)
    options.padding = 0.
    if numbered:
        options.annotationFontScale = .7
        options.setAnnotationColour(tuple(int(COLORS["grey_600"][i:i + 2], 16) / 255 for i in (1, 3, 5)))
        for atom in mol.GetAtoms():
            atom.SetProp("atomNote", str(atom.GetIdx() + 1))
    drawer.DrawMolecule(rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False))
    drawer.FinishDrawing()
    atoms = tuple((drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y) for i in range(mol.GetNumAtoms()))
    return Drawing(drawer.GetDrawingText().encode("utf-8"), atoms, float(drawer.Width()), float(drawer.Height()))


def _luminance(colour: str) -> float:
    parts = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
             for value in (QColor(colour).redF(), QColor(colour).greenF(), QColor(colour).blueF())]
    return .2126 * parts[0] + .7152 * parts[1] + .0722 * parts[2]


def _shade(colour: str, share: float = 0., contrast: float = 0.) -> str:
    """``colour`` mixed with black by ``share``, or by the least share that gives ``contrast`` against white."""
    def mixed(by):
        base = QColor(colour)
        return QColor(round(base.red() * (1 - by)), round(base.green() * (1 - by)), round(base.blue() * (1 - by))).name()
    while contrast and share < .9 and 1.05 / (_luminance(mixed(share)) + .05) < contrast:
        share += .02
    return mixed(share)


# Corners of each shape in units of its size, centred on (0, 0) with y downwards; the circle has none. The sizes
# give the shapes about the same weight on screen and room for two digits.
_CORNERS = {
    "square": ((-.44, -.44), (.44, -.44), (.44, .44), (-.44, .44)),
    "diamond": ((0, -.64), (.64, 0), (0, .64), (-.64, 0)),
    "triangle": ((0, -.62), (.66, .48), (-.66, .48)),
    "hexagon": ((-.3, -.46), (.3, -.46), (.6, 0), (.3, .46), (-.3, .46), (-.6, 0)),
    "shield": ((-.46, -.48), (.46, -.48), (.46, .1), (0, .6), (-.46, .1)),
}
_NUMBER_AT = {"triangle": .13, "shield": -.06}     # where the number sits below the centre, in units of the size
_ROUNDING = .11     # how far along a side a corner's curve starts, in units of the size: soft, the shape still plain
_MIDDLE = .66       # an outlined marker's white middle, as a share of the marker


def marker_path(shape: str, size: float = 18.) -> QPainterPath:
    """The outline of a marker ``size`` pixels high, centred on (0, 0), its corners slightly rounded: for a painter
    or as a pyqtgraph symbol."""
    path = QPainterPath()
    if shape == "circle":
        path.addEllipse(QPointF(0, 0), size / 2, size / 2)
        return path
    points = [(x * size, y * size) for x, y in _CORNERS[shape]]
    for place, (x, y) in enumerate(points):
        ends = []
        for other_x, other_y in (points[place - 1], points[(place + 1) % len(points)]):
            length = ((other_x - x) ** 2 + (other_y - y) ** 2) ** .5
            share = min(_ROUNDING * size / length, .5)
            ends.append(QPointF(x + (other_x - x) * share, y + (other_y - y) * share))
        (path.lineTo if place else path.moveTo)(ends[0])
        path.quadTo(QPointF(x, y), ends[1])
    path.closeSubpath()
    return path


def draw_marker(painter: QPainter, centre: QPointF, index: int, number: str = "", size: float = 18.) -> None:
    """Draw compound ``index``'s marker at ``centre`` with ``number`` (one or two characters) inside.

    A solid marker is its colour with a darker edge of the same hue. An outlined one is a band of the colour round a
    white middle, with the same edge, so both carry the colour itself: drawn with an edge alone, the six darker
    shades could not be told apart with a colour-vision deficiency (pink and slate 1.5, where the colours have 8.3).
    A white rim round either keeps it whole over a spectrum's line or another marker.
    """
    mark = marker(index)
    round_pen = (Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(centre)
    stroke = max(1.5, size / 10)
    path = marker_path(mark.shape, size - stroke)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(COLORS["grey_0"]), stroke + 2.4, *round_pen))
    painter.drawPath(path)
    painter.setPen(QPen(QColor(mark.edge), stroke, *round_pen))
    painter.setBrush(QColor(mark.colour))
    painter.drawPath(path)
    lower = _NUMBER_AT.get(mark.shape, 0) * size
    if not mark.filled:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS["grey_0"]))
        painter.drawPath(marker_path(mark.shape, (size - stroke) * _MIDDLE).translated(0, lower * (1 - _MIDDLE)))
    if number:
        font = QFont(painter.font())
        font.setBold(True)
        font.setPixelSize(max(6, round(size * (.6 if len(str(number)) < 2 else .5))))
        painter.setFont(font)
        dark = COLORS["grey_1000"] if _luminance(mark.colour) >= .179 else COLORS["grey_0"]      # whichever contrasts more
        painter.setPen(QColor(dark if mark.filled else COLORS["grey_1000"]))
        painter.drawText(QRectF(-size, lower - size, 2 * size, 2 * size), Qt.AlignmentFlag.AlignCenter, str(number))
    painter.restore()


def marker_pixmap(index: int, number: str = "", size: float = 18., ratio: float = 1.) -> QPixmap:
    """Compound ``index``'s marker as a picture ``1.4 * size`` pixels square (every shape fits), for a label, an icon
    or a document; ``ratio`` is the display's device pixel ratio."""
    side = round(1.4 * size)
    pixmap = QPixmap(round(side * ratio), round(side * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    draw_marker(painter, QPointF(side / 2, side / 2), index, number, size)
    painter.end()
    return pixmap


_BADGES = "".join(
    f'QLabel[role="badge"][result="{word}"] {{ color: {ink}; background: {fill}; border-color: {outline}; }}\n'
    for word, (fill, ink, outline) in RESULT_COLORS.items())
# A result word as plain text on a list row, not a pill (pills on the rows
# look like buttons): the word in color, bold for the two that start on the spectra; each reads at 4.5 to 1 on white.
WORD_INK = {"Found": COLORS["teal"], "Likely": COLORS["teal"], "Possibly": COLORS["purple_dark"],
            "Possibly (mass only)": COLORS["purple_dark"], "Not found": COLORS["grey_600"], "Not checked": COLORS["grey_600"]}
_WORDS = "".join(
    f'QLabel[role="word"][result="{word}"] {{ color: {ink};{" " + SEMIBOLD if word in ("Found", "Likely") else ""} }}\n'
    for word, ink in WORD_INK.items())
# A section's heading in the structures list says its word in the same color, its count in a grey pill beside it.
_HEADINGS = "".join(
    f'QLabel[role="heading"][result="{word}"], QLabel[role="count"][result="{word}"] {{ color: {ink}; }}\n'
    for word, ink in WORD_INK.items())

STYLESHEET = Template("""
QWidget {
    color: $text;
    selection-background-color: $brand_rule;
    selection-color: $ink;
}
QMainWindow, QDialog, QWidget[role="workspace"], QWidget[role="bar"], QWidget[role="panel"] {
    background: $surface;
    border: none;
}
QWidget[role="header"] {
    background: $bg;
    border: none;
    border-bottom: 1px solid $hairline;
}
QWidget[role="card"] {
    background: $bg;
    border: 1px solid $panel_rule;
    border-radius: 8px;
}
QWidget[role="card"][suggested="true"] {
    border: 1px dashed $rule;
}
QWidget[role="card"][selected="true"] {
    border: 2px solid $brand_deep;
}
QWidget[role="card"][experiment="true"][selected="true"] {
    background: $field;
    border: 2px solid $brand_deep;
}
QWidget[role="dropArea"] {
    background: $bg;
    border: 2px dashed $rule;
    border-radius: 8px;
}
QWidget[role="dropArea"][active="true"] {
    background: $brand_tint;
    border: 2px solid $brand_deep;
}
QLabel {
    background: transparent;
    border: none;
}
QLabel[role="placeholder"] {
    color: $text_2;
    background: $bg;
    border: 1px dashed $rule;
    border-radius: 8px;
    padding: 16px;
}
QLabel[role="pageTitle"] {
    color: $ink;
    font-size: 26px;
    $semibold
}
QLabel[role="sectionTitle"] {
    color: $ink;
    font-size: 14px;
    $semibold
}
QLabel[role="cardTitle"] {
    color: $ink;
    $semibold
}
QLabel[role="muted"] {
    color: $text_2;
}
QLabel[role="caption"] {
    color: $text_2;
    font-size: 12px;
}
QLabel[role="badge"] {
    color: $teal_dark;
    background: $teal_tint;
    border: 1px solid $teal_tint;
    border-radius: 9px;
    padding: 2px 9px;
    font-size: 12px;
}
$badges
QLabel[role="word"] {
    color: $text_2;
    font-size: 12px;
}
$words
QLabel[role="heading"] {
    color: $text_2;
    font-size: 13px;
    $semibold
}
QLabel[role="count"] {
    color: $text_2;
    background: $fill;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
}
$headings
QFrame[role="rule"] {
    background: $hairline;
    border: none;
}
QLabel[role="subject"], QLabel[role="note"], QLabel[role="warning"] {
    color: $text;
    border-radius: 8px;
    padding: 8px 12px;
}
QFrame[role="subject"], QFrame[role="note"], QFrame[role="warning"] {
    border: none;
    border-radius: 8px;
}
QLabel[role="subject"], QFrame[role="subject"] {
    background: $brand_tint;
}
QLabel[role="note"], QFrame[role="note"] {
    background: $field;
}
QLabel[role="warning"], QFrame[role="warning"] {
    background: $red_tint;
}
QFrame[role="popup"] {
    background: $bg;
    border: 1px solid $panel_rule;
    border-radius: 8px;
}
QFrame[role="popup"][caution="true"] {
    background: $red_tint;
    border-color: $red_light;
}
QToolButton[role="alert"] {
    color: $red;
    background: $red_tint;
    border: 1px solid $red_tint;
    border-radius: 11px;
    padding: 0px;
    min-width: 20px;
    max-width: 20px;
    min-height: 20px;
    max-height: 20px;
    font-size: 12px;
    $semibold
}
QToolButton[role="alert"]:hover, QToolButton[role="alert"]:focus {
    border-color: $red;
}
QLabel[role="notice"] {
    color: $text_2;
    background: $bg;
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 12px;
}
QPushButton, QToolButton {
    color: $ink;
    background: $tint;
    border: 2px solid transparent;
    border-radius: 6px;
    padding: 8px 15px;
}
QPushButton:hover, QToolButton:hover {
    background: $press;
}
QPushButton:pressed, QToolButton:pressed {
    background: $deep;
}
QPushButton:checked, QToolButton:checked {
    background: $press;
}
QPushButton:checked:hover, QToolButton:checked:hover {
    background: $deep;
}
QPushButton:focus, QToolButton:focus {
    border-color: $focus;
}
QPushButton[primary="true"], QPushButton[role="primary"], QToolButton[role="primary"] {
    color: $grey_0;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 $brand_deep, stop:1 $brand_blue);
    border-color: transparent;
    border-radius: 18px;
    padding: 8px 19px;
    $semibold
}
QPushButton[primary="true"]:hover, QPushButton[role="primary"]:hover, QToolButton[role="primary"]:hover {
    color: $grey_0;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 $brand_dark, stop:1 $brand_deep);
    border-color: transparent;
}
QPushButton[primary="true"]:pressed, QPushButton[role="primary"]:pressed, QToolButton[role="primary"]:pressed {
    background: $brand_dark;
}
QPushButton[primary="true"]:disabled, QPushButton[role="primary"]:disabled, QToolButton[role="primary"]:disabled {
    background: $fill;
}
QPushButton[role="accent"], QToolButton[role="accent"] {
    background: $press;
}
QPushButton[role="accent"]:hover, QToolButton[role="accent"]:hover {
    background: $deep;
}
QPushButton[role="accent"]:pressed, QToolButton[role="accent"]:pressed {
    background: $handle;
}
QPushButton[primary="true"]:focus, QPushButton[role="primary"]:focus,
QToolButton[role="primary"]:focus {
    border-color: $brand_cyan;
}
QPushButton[role="ghost"], QToolButton[role="ghost"] {
    color: $text;
    background: transparent;
    padding: 8px 9px;
}
QPushButton[role="ghost"]:hover, QToolButton[role="ghost"]:hover {
    color: $ink;
    background: $hover;
}
QPushButton[role="ghost"]:pressed, QToolButton[role="ghost"]:pressed {
    background: $press;
}
QPushButton[role="ghost"]:checked, QToolButton[role="ghost"]:checked {
    color: $ink;
    background: $press;
}
QPushButton[role="link"] {
    color: $brand_deep;
    background: transparent;
    text-decoration: underline;
}
QPushButton[role="link"]:hover {
    color: $brand_dark;
}
QPushButton[role="link"]:pressed {
    color: $brand_ink;
}
QPushButton[role="warning"] {
    color: $text;
    background: $red_tint;
    border-color: $red_tint;
}
QPushButton[role="danger"] {
    color: $red;
    background: $bg;
    border-color: $red_tint;
}
QPushButton[role="danger"]:hover {
    background: $red_tint;
}
QPushButton[role="warning"]:pressed, QPushButton[role="danger"]:pressed {
    background: $red_tint;
    border-color: $red_light;
}
QPushButton[role="warning"]:focus, QPushButton[role="danger"]:focus {
    border-color: $focus;
}
QPushButton[role="segment"], QToolButton[role="segment"] {
    color: $text_2;
    background: transparent;
    padding: 5px 8px;
    margin: 0px 1px;
}
QPushButton[role="segment"]:hover, QToolButton[role="segment"]:hover {
    color: $ink;
    background: $hover;
}
QPushButton[role="segment"]:pressed, QToolButton[role="segment"]:pressed {
    background: $press;
}
QPushButton[role="segment"]:checked, QToolButton[role="segment"]:checked {
    color: $ink;
    background: $press;
}
QPushButton[role="tool"], QToolButton[role="tool"] {
    color: $text_2;
    background: transparent;
    padding: 3px;
}
QPushButton[role="tool"]:hover, QToolButton[role="tool"]:hover {
    color: $ink;
    background: $hover;
}
QPushButton[role="tool"]:pressed, QToolButton[role="tool"]:pressed,
QPushButton[role="tool"]:checked, QToolButton[role="tool"]:checked {
    color: $ink;
    background: $press;
}
QPushButton[role="tab"], QToolButton[role="tab"] {
    color: $text_2;
    background: transparent;
    border-radius: 0px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 5px 8px;
    margin: 0px 2px;
}
QPushButton[role="tab"]:hover, QToolButton[role="tab"]:hover {
    color: $ink;
    background: $hover;
}
QPushButton[role="tab"]:pressed, QToolButton[role="tab"]:pressed {
    background: $tint;
}
QPushButton[role="tab"]:checked, QToolButton[role="tab"]:checked {
    color: $ink;
    background: $tint;
    border-bottom-color: $ink;
}
QPushButton[role="chip"], QToolButton[role="chip"] {
    color: $text;
    background: $bg;
    border: 1px solid $panel_rule;
    border-radius: 14px;
    padding: 5px 14px;
}
QPushButton[role="chip"][size="small"] {
    border-radius: 11px;
    padding: 2px 9px;
    font-size: 12px;
}
QPushButton[role="chip"]:hover, QToolButton[role="chip"]:hover {
    background: $fill;
}
QPushButton[role="chip"]:pressed, QToolButton[role="chip"]:pressed {
    background: $hairline;
}
QPushButton[role="chip"][shown="true"], QToolButton[role="chip"][shown="true"] {
    background: $field;
}
QPushButton[role="chip"]:checked, QToolButton[role="chip"]:checked,
QPushButton[role="chip"][selected="true"], QToolButton[role="chip"][selected="true"] {
    color: $ink;
    background: $hairline;
    border-color: $hairline;
}
QToolButton[role="info"] {
    color: $text_2;
    background: $bg;
    border: 1px solid $rule;
    border-radius: 11px;
    padding: 0px;
    min-width: 20px;
    max-width: 20px;
    min-height: 20px;
    max-height: 20px;
    font-size: 12px;
    $semibold
}
QToolButton[role="info"]:hover, QToolButton[role="info"]:focus {
    color: $ink;
    background: $fill;
    border-color: $text_2;
}
QPushButton:disabled, QToolButton:disabled {
    color: $placeholder;
    background: $field;
}
QPushButton[role="ghost"]:disabled, QToolButton[role="ghost"]:disabled,
QPushButton[role="segment"]:disabled, QToolButton[role="segment"]:disabled,
QPushButton[role="tool"]:disabled, QToolButton[role="tool"]:disabled,
QPushButton[role="tab"]:disabled, QToolButton[role="tab"]:disabled, QPushButton[role="link"]:disabled {
    background: transparent;
}
QPushButton[role="link"]:disabled {
    text-decoration: none;
}
QPushButton[role="chip"]:focus, QToolButton[role="chip"]:focus {
    border: 2px solid $focus;
    padding: 4px 13px;
}
QPushButton[role="chip"][size="small"]:focus {
    padding: 1px 8px;
}
QPushButton:pressed, QToolButton:pressed {
    padding-top: 9px;
    padding-bottom: 7px;
}
QPushButton[role="segment"]:pressed, QToolButton[role="segment"]:pressed,
QPushButton[role="chip"]:pressed, QToolButton[role="chip"]:pressed,
QPushButton[role="tab"]:pressed, QToolButton[role="tab"]:pressed {
    padding-top: 6px;
    padding-bottom: 4px;
}
QPushButton[role="tool"]:pressed, QToolButton[role="tool"]:pressed {
    padding-top: 4px;
    padding-bottom: 2px;
}
QPushButton[role="chip"]:pressed:focus, QToolButton[role="chip"]:pressed:focus {
    padding-top: 5px;
    padding-bottom: 3px;
}
QPushButton[role="chip"][size="small"]:pressed {
    padding: 3px 9px 1px 9px;
}
QPushButton[role="chip"][size="small"]:pressed:focus {
    padding: 2px 8px 0px 8px;
}
QToolButton[role="info"]:pressed, QToolButton[role="alert"]:pressed {
    padding: 0px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit {
    color: $text;
    background: $field;
    border: 1px solid $hairline;
    border-radius: 6px;
    padding: 8px 12px;
    selection-background-color: $brand_rule;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QDateTimeEdit:focus {
    border: 2px solid $focus;
    padding: 7px 11px;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: $placeholder;
    background: $surface;
}
QComboBox {
    padding-right: 24px;
}
QComboBox:focus {
    padding-right: 23px;
}
QComboBox::drop-down {
    width: 22px;
    border: none;
}
QComboBox::down-arrow {
    image: url(:/qt-project.org/styles/commonstyle/images/arrow-down-16.png);
    width: 10px;
    height: 10px;
}
QToolButton::menu-indicator {
    image: url(:/qt-project.org/styles/commonstyle/images/arrow-down-16.png);
    width: 8px;
    height: 8px;
    subcontrol-position: right center;
    right: 6px;
}
QToolButton[popupMode="2"] {
    padding-right: 23px;
}
QComboBox QAbstractItemView {
    background: $bg;
    border: 1px solid $panel_rule;
    selection-background-color: $fill;
    selection-color: $ink;
    outline: none;
}
QCheckBox, QRadioButton {
    color: $text;
    spacing: 8px;
}
QCheckBox:disabled, QRadioButton:disabled {
    color: $placeholder;
}
QTableView, QTreeView, QListView, QTextBrowser, QTextEdit, QPlainTextEdit {
    color: $text;
    background: $bg;
    alternate-background-color: $surface;
    border: none;
    border-radius: 8px;
    gridline-color: $hairline;
    selection-background-color: $brand_rule;
    selection-color: $ink;
    outline: none;
}
QTableView::item, QTreeView::item, QListView::item {
    padding: 4px;
    border: none;
}
QTableView::item:selected, QTreeView::item:selected, QListView::item:selected {
    color: $ink;
    background: $brand_rule;
}
QHeaderView {
    background: $bg;
}
QHeaderView::section {
    color: $text_2;
    background: $bg;
    border: none;
    border-bottom: 1px solid $hairline;
    padding: 8px;
    font-size: 12px;
}
QTableCornerButton::section {
    background: $bg;
    border: none;
}
QTabWidget::pane {
    background: $bg;
    border: none;
    border-radius: 8px;
}
QTabBar {
    background: transparent;
}
QTabBar::tab {
    color: $text_2;
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 10px;
    margin: 0px 2px 8px 2px;
}
QTabBar::tab:hover {
    color: $ink;
    background: $hover;
}
QTabBar::tab:selected {
    color: $ink;
    background: $tint;
    border-bottom-color: $ink;
}
QProgressBar {
    color: $text_2;
    background: $fill;
    border: none;
    border-radius: 3px;
    text-align: center;
}
QProgressBar::chunk {
    background: $brand_deep;
    border-radius: 3px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 1px;
}
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 1px;
}
QScrollBar::handle:vertical {
    background: $handle;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:horizontal {
    background: $handle;
    border-radius: 4px;
    min-width: 28px;
}
QScrollBar::handle:hover {
    background: $handle_hover;
}
QScrollBar::add-line, QScrollBar::sub-line {
    height: 0px;
    width: 0px;
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: transparent;
}
QSplitter::handle {
    background: transparent;
}
QSplitter::handle:hover, QSplitter::handle:pressed {
    background: $press;
}
QStatusBar {
    color: $text_2;
    background: $surface;
    border: none;
    font-size: 12px;
}
QStatusBar::item {
    border: none;
}
QMenuBar {
    color: $text;
    background: $surface;
    border: none;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 8px;
    border-radius: 6px;
}
QMenuBar::item:selected {
    background: $hover;
}
QMenuBar::item:pressed {
    background: $press;
}
QMenu {
    color: $text;
    background: $bg;
    border: 1px solid $panel_rule;
    padding: 4px;
    font-size: 13px;
}
QMenu::item {
    padding: 6px 28px 6px 12px;
    border-radius: 6px;
}
QMenu::item:selected {
    color: $ink;
    background: $fill;
}
QMenu::item:disabled {
    color: $placeholder;
}
QMenu::separator {
    background: $hairline;
    height: 1px;
    margin: 4px 10px;
}
QToolTip {
    color: $grey_0;
    background: $ink;
    border: 1px solid $ink;
    border-radius: 6px;
    padding: 4px 8px;
}
QGroupBox {
    color: $text;
    background: $bg;
    border: 1px solid $panel_rule;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0px 4px;
    $semibold
}
""").substitute(COLORS, semibold=SEMIBOLD, badges=_BADGES, words=_WORDS, headings=_HEADINGS)


def apply_theme(app: QApplication | None) -> None:
    """Apply once per application; every window shares the theme."""
    if app is None or app.property("reactionnmrTheme") == "elkin":
        return
    app.setStyle(Style())
    app.setWindowIcon(app_icon())     # every window and dialog, and the taskbar's or Dock's button
    configure_fonts(app)
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: COLORS["surface"],
        QPalette.ColorRole.WindowText: COLORS["text"],
        QPalette.ColorRole.Base: COLORS["bg"],
        QPalette.ColorRole.AlternateBase: COLORS["surface"],
        QPalette.ColorRole.Text: COLORS["text"],
        QPalette.ColorRole.Button: COLORS["fill"],
        QPalette.ColorRole.ButtonText: COLORS["text"],
        QPalette.ColorRole.Highlight: COLORS["brand_rule"],      # what is selected is the brand's blue
        QPalette.ColorRole.HighlightedText: COLORS["text"],
        QPalette.ColorRole.Link: COLORS["brand_deep"],
        QPalette.ColorRole.PlaceholderText: COLORS["placeholder"],
        QPalette.ColorRole.ToolTipBase: COLORS["ink"],
        QPalette.ColorRole.ToolTipText: COLORS["grey_0"],
    }
    for role, color in roles.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText,
                 QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(COLORS["placeholder"]))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
    app.setProperty("reactionnmrTheme", "elkin")


# Motion: smooth click responses and small animations.
# One vocabulary for every piece: a few durations and one curve, and helpers for the common cases. Nothing lasts
# longer than 250 ms and nothing delays what a click does: the change happens at once and the motion only shows it.
# All of it is off with reduced motion (the experiment's setting, or Windows' "Animation effects" off).
PRESS_MS = 120      # a press or a hover
PANEL_MS = 200      # a panel opening or folding, a row appearing or going
FADE_MS = 220       # something fading in or out
EASE = QEasingCurve.Type.OutCubic
_reduced = False


def system_animations_off() -> bool:
    """Whether the computer asks for less motion: Windows' "Animation effects" off, or macOS's "Reduce motion" on
    (Accessibility, Display). Read each time, so a change of the setting takes effect at once."""
    if sys.platform == "win32":
        import ctypes
        enabled = ctypes.c_int(1)
        ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)  # SPI_GETCLIENTAREAANIMATION
        return not enabled.value
    if sys.platform == "darwin":
        ask = _mac_reduce_motion()
        return bool(ask and ask())
    return False


@functools.lru_cache(maxsize=1)
def _mac_reduce_motion():
    """``[NSWorkspace.sharedWorkspace accessibilityDisplayShouldReduceMotion]`` through the Objective-C runtime (no
    extra package), or None where it cannot be reached. objc_msgSend is called through a prototype of its own: on
    Apple silicon it must be called with the exact argument and result types."""
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("AppKit"))
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
        address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        send_object = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
        send_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(address)
        workspace = send_object(objc.objc_getClass(b"NSWorkspace"), objc.sel_registerName(b"sharedWorkspace"))
        question = objc.sel_registerName(b"accessibilityDisplayShouldReduceMotion")
        return lambda: send_bool(workspace, question) if workspace else None
    except (OSError, AttributeError, TypeError):
        return None


CTRL = "⌘" if sys.platform == "darwin" else "Ctrl"     # the Ctrl key's own word, for "Ctrl + wheel" and the like


def shortcut_words(key) -> str:
    """A shortcut as this computer writes it, for a tooltip: "Ctrl+V" on Windows, "⌘V" on a Mac. ``key`` is a
    ``QKeySequence.StandardKey`` or text such as "Ctrl+V" (Qt reads Ctrl as Command on a Mac)."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


def set_reduced_motion(reduced: bool) -> None:
    """The open experiment's "Reduce motion" setting, for every piece at once (the frame sets it)."""
    global _reduced
    _reduced = bool(reduced)


def motion_off() -> bool:
    return _reduced or system_animations_off()


def animate(target, prop: bytes, start, end, ms: int = PANEL_MS, done=None, owner=None):
    """Run ``target.prop`` from ``start`` to ``end`` on the theme's curve; ``done`` is called at the end. With motion
    off it is set to ``end`` at once. Returns the animation (kept alive by its ``owner``, the target by default)."""
    if motion_off():
        target.setProperty(prop.decode(), end)
        if done:
            done()
        return None
    # Owned by Python and kept on its owner, one at a time: an animation that deletes itself when it stops can be
    # deleted twice (by Qt, and by its owner or Python), which aborts the program.
    holder = owner or target
    previous = getattr(holder, "_motion", None)
    if previous is not None:
        previous.stop()
    animation = QPropertyAnimation(target, prop)
    animation.setDuration(ms)
    animation.setStartValue(start)
    animation.setEndValue(end)
    animation.setEasingCurve(EASE)
    if done:
        animation.finished.connect(done)
    holder._motion = animation
    animation.start()
    return animation


def fade(widget: QWidget, visible: bool, ms: int = FADE_MS, done=None):
    """Show ``widget`` fading in, or fade it out and hide it. Its opacity effect is switched off at the end, so it
    paints as usual afterwards (not deleted: the animation is still running on it when it ends). Not for a plot: a
    plot painted through an opacity effect is slow; fade a picture of it."""
    if motion_off():
        widget.setVisible(visible)
        if done:
            done()
        return None
    veil = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(veil)
    widget.show()

    def finish():
        if not visible:
            widget.hide()
        veil.setEnabled(False)
        if done:
            done()
    return animate(veil, b"opacity", 0. if visible else 1., 1. if visible else 0., ms, finish, owner=widget)


def flash(widget: QWidget, ms: int = FADE_MS):
    """A changed value shown by its widget coming in from faint to full: for a word or number that changed in place."""
    if motion_off() or not widget.isVisible():
        return None
    veil = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(veil)
    return animate(veil, b"opacity", .35, 1., ms, lambda: veil.setEnabled(False), owner=widget)


CHECK_BOX = 18          # px: the drawn box of a check box, at 100 %
TAB_CLOSE = 18          # px: a tab's close button
CORNER_ROUND = 2        # Windows 11's DWMWCP_ROUND: the 8 px corners of its own menus and windows


@functools.cache
def _glyph(kind: str) -> QIcon:
    from .workbench.nmr_icons import line_icon
    return line_icon(kind)


def _round_corners(window: QWidget) -> None:
    """Ask Windows 11 to round a window's corners (DwmSetWindowAttribute, DWMWA_WINDOW_CORNER_PREFERENCE). Elsewhere,
    and on Windows 10, which does not know the attribute, the corners stay square."""
    if sys.platform != "win32":
        return
    import ctypes
    preference = ctypes.c_int(CORNER_ROUND)
    try:
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(window.winId())), 33, ctypes.byref(preference),
                                                   ctypes.sizeof(preference))
    except (AttributeError, OSError):
        pass


class Style(QProxyStyle):
    """Fusion, with check boxes drawn the theme's way: a rounded square with a grey edge; filled deep blue with a white tick when checked; a
    deep blue edge under the pointer; the focus ring when it has the keyboard's focus. Every check box of the app
    takes it, with or without words beside it.

    A tab's close button is drawn the same way: a thin grey
    line icon (``nmr_icons``) that darkens on a rounded grey patch under the pointer, instead of Qt's red square with
    a white cross. A menu's tick is a thin line too, and a menu has Windows 11's rounded corners."""

    def __init__(self):
        super().__init__("Fusion")

    def polish(self, target):
        """Everything that can be clicked answers the pointer with the pointing hand, unless the widget chose a cursor of its own. Polish runs once per widget (and again on
        ``set_role``), never per event, so it costs nothing while the pointer moves.

        No :hover rule may go on a widget that holds others (a card, a dock): Qt then repaints the whole widget, plot
        and drawings included, each time the pointer enters or leaves it (16-20 ms frames in the viewer, measured)."""
        if (isinstance(target, (QAbstractButton, QTabBar)) or (isinstance(target, QComboBox) and not target.isEditable()))                 and not target.testAttribute(Qt.WidgetAttribute.WA_SetCursor):
            target.setCursor(Qt.CursorShape.PointingHandCursor)
        if isinstance(target, QMenu):
            target.installEventFilter(self)     # one filter per menu (installing it again only moves it to the front)
        return super().polish(target)

    def eventFilter(self, watched, event):
        """A menu about to be shown, its native window made and not yet on screen, gets rounded corners."""
        if event.type() == QEvent.Type.Show:
            _round_corners(watched)
        return False

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in (QStyle.PixelMetric.PM_IndicatorWidth, QStyle.PixelMetric.PM_IndicatorHeight):
            return CHECK_BOX + 4          # room for the focus ring round the box
        if metric == QStyle.PixelMetric.PM_CheckBoxLabelSpacing:
            return GAP
        if metric in (QStyle.PixelMetric.PM_TabCloseIndicatorWidth, QStyle.PixelMetric.PM_TabCloseIndicatorHeight):
            return TAB_CLOSE
        return super().pixelMetric(metric, option, widget)

    @staticmethod
    def _patch(option, painter, hover, press, inset=0) -> bool:
        """The rounded patch under a small icon button the pointer is on or presses; whether there is one."""
        state = option.state
        pressed = bool(state & QStyle.StateFlag.State_Sunken)
        if not state & QStyle.StateFlag.State_Enabled or not (pressed or state & QStyle.StateFlag.State_Raised):
            return False
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(press if pressed else hover))
        painter.drawRoundedRect(QRectF(option.rect).adjusted(inset, inset, -inset, -inset), RADIUS_SMALL, RADIUS_SMALL)
        painter.restore()
        return True

    def drawPrimitive(self, element, option, painter, widget=None):
        if element == QStyle.PrimitiveElement.PE_IndicatorTabClose:
            # inset: with the theme's tabs, Qt lays the button against the tab's outer edge, over its outline
            lit = self._patch(option, painter, COLORS["hover"], COLORS["press"], inset=2)
            mode = (QIcon.Mode.Active if lit else QIcon.Mode.Normal) if option.state & QStyle.StateFlag.State_Enabled \
                else QIcon.Mode.Disabled
            _glyph("close").paint(painter, option.rect, Qt.AlignmentFlag.AlignCenter, mode)
            return None
        if element == QStyle.PrimitiveElement.PE_IndicatorMenuCheckMark:
            return self._menu_tick(option, painter)
        if element != QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            return super().drawPrimitive(element, option, painter, widget)
        state = option.state
        enabled = bool(state & QStyle.StateFlag.State_Enabled)
        checked = bool(state & (QStyle.StateFlag.State_On | QStyle.StateFlag.State_NoChange))
        hovered = bool(state & QStyle.StateFlag.State_MouseOver) and enabled
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(option.rect.width(), option.rect.height(), CHECK_BOX + 4) - 4
        box = QRectF(option.rect.x() + (option.rect.width() - side) / 2, option.rect.y() + (option.rect.height() - side) / 2,
                     side, side)
        if state & QStyle.StateFlag.State_HasFocus:
            painter.setPen(QPen(QColor(COLORS["focus"]), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box.adjusted(-1, -1, 1, 1), 6, 6)
        if checked:
            fill = QColor(COLORS["brand_deep"] if enabled else COLORS["placeholder"])
            painter.setPen(QPen(fill, 1.5))
            painter.setBrush(fill)
        else:
            edge = COLORS["brand_deep"] if hovered else COLORS["text_2"] if enabled else COLORS["rule"]
            pressed = enabled and bool(state & QStyle.StateFlag.State_Sunken)
            painter.setPen(QPen(QColor(edge), 1.5))
            painter.setBrush(QColor(COLORS["brand_rule"] if pressed else COLORS["bg"] if enabled else COLORS["surface"]))
        painter.drawRoundedRect(box.adjusted(.75, .75, -.75, -.75), 5, 5)
        if checked:
            painter.setPen(QPen(QColor(COLORS["grey_0"]), max(1.8, side / 9), Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if state & QStyle.StateFlag.State_NoChange:          # partly: a dash
                painter.drawLine(QPointF(box.left() + side * .28, box.center().y()), QPointF(box.right() - side * .28, box.center().y()))
            else:
                tick = QPainterPath(QPointF(box.left() + side * .27, box.top() + side * .52))
                tick.lineTo(box.left() + side * .43, box.top() + side * .68)
                tick.lineTo(box.left() + side * .74, box.top() + side * .33)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(tick)
        painter.restore()

    @staticmethod
    def _menu_tick(option, painter):
        """A checked menu item's tick: a thin line in the words' colour."""
        if not option.state & QStyle.StateFlag.State_On:
            return
        side = min(option.rect.width(), option.rect.height(), 14)
        box = QRectF(option.rect.center().x() - side / 2 + .5, option.rect.center().y() - side / 2 + .5, side, side)
        tick = QPainterPath(QPointF(box.left() + side * .15, box.top() + side * .52))
        tick.lineTo(box.left() + side * .4, box.top() + side * .76)
        tick.lineTo(box.left() + side * .87, box.top() + side * .25)
        enabled = option.state & QStyle.StateFlag.State_Enabled
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(COLORS["text"] if enabled else COLORS["placeholder"]), 1.6, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(tick)
        painter.restore()


class Popup(QFrame):
    """A small card that floats over the window and says one thing, with a close button: for a notice or a caution
    that should not take room in the layout. Make it a
    child of the window and place it yourself (``move``); ``open()`` shows it and ``closed`` says it was closed."""

    closed = Signal()

    def __init__(self, text="", caution=False, parent=None):
        super().__init__(parent)
        set_role(self, "popup", caution=caution)
        row = QHBoxLayout(self)
        row.setContentsMargins(PAD, GAP_LARGE, GAP, GAP_LARGE)
        row.setSpacing(GAP)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.label, 1)
        self.close_button = set_role(QToolButton(), "ghost")
        self.close_button.setText("\u00d7")
        self.close_button.setAccessibleName("Close")
        self.close_button.setToolTip("Close")
        self.close_button.clicked.connect(self.dismiss)
        row.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 40))
        self.setGraphicsEffect(shadow)
        self.setMaximumWidth(480)
        self.hide()

    def setText(self, text):
        self.label.setText(text)
        self.adjustSize()

    def text(self):
        return self.label.text()

    def open(self):
        self.adjustSize()
        self.raise_()
        if self.isHidden():
            fade(self, True, PANEL_MS)

    def dismiss(self):
        self.closed.emit()
        fade(self, False, PANEL_MS)


class Elided(QLabel):
    """One line of text, cut with an ellipsis where it does not fit; the whole text is the tooltip. Set the property
    ``whole`` on one that should not be shortened (a file name a chemist reads): the cut-off finder then names it
    whenever it is."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setToolTip(text)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def shortened(self) -> bool:
        """Whether the label shows less than its whole text at its width."""
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width()) != self.text()

    def paintEvent(self, event):
        painter = QPainter(self)
        shown = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), shown)
        painter.end()


LOGO = Path(__file__).parent / "assets" / "logo"
SMALL_ICON = 32     # px: below this the tile with the bolder peak, whose line survives scaling (the sheet's rule)


def logo_pixmap(size: float, ratio: float = 1.) -> QPixmap:
    """The logo's tile, ``size`` pixels square on a transparent ground; ``ratio`` is the display's device pixel ratio."""
    side = max(1, round(size * ratio))
    pixmap = QPixmap(side, side)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(LOGO / ("icon-small.svg" if side < SMALL_ICON else "icon.svg"))).render(painter, QRectF(0, 0, side, side))
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


@functools.lru_cache(maxsize=1)
def app_icon() -> QIcon:
    """The app's icon for its windows and the taskbar or Dock: the tile drawn at each size the system asks for."""
    icon = QIcon()
    for side in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        icon.addPixmap(logo_pixmap(side))
    return icon


class Lockup(QWidget):
    """The tile with "Shift Happens" beside it, "Happens" in the brand's gradient, as in ``lockup-light.svg``; for the
    top of a screen. ``height`` is the tile's, in pixels; the words are in the system's font, bold."""

    def __init__(self, height: float = 40., parent=None):
        super().__init__(parent)
        from .. import APP_NAME
        self.first, _, self.second = APP_NAME.partition(" ")
        self.tile = height
        self.font_ = QFont(self.font())
        self.font_.setBold(True)
        self.font_.setPixelSize(round(height * .56))
        self.setAccessibleName(APP_NAME)
        self.setFixedSize(self.sizeHint())

    def _words_at(self):
        """Where the words start, and the widths of the first word with its space and of the second."""
        metrics = QFontMetricsF(self.font_)
        return self.tile * 1.3, metrics.horizontalAdvance(self.first + " "), metrics.horizontalAdvance(self.second)

    def sizeHint(self):
        start, first, second = self._words_at()
        return QSize(round(start + first + second + 2), round(self.tile))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, logo_pixmap(self.tile, self.devicePixelRatioF()))
        start, first, second = self._words_at()
        painter.setFont(self.font_)
        line = QRectF(start, 0, first + second + 2, self.tile)
        painter.setPen(QColor(COLORS["brand_ink"]))
        painter.drawText(line, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), self.first)
        ground = QLinearGradient(QPointF(start + first, 0), QPointF(start + first + second, 0))
        for at, name in ((0, "brand_deep"), (.58, "brand_blue"), (1, "brand_cyan")):
            ground.setColorAt(at, QColor(COLORS[name]))
        painter.setPen(QPen(ground, 1))
        painter.drawText(line.adjusted(first, 0, 0, 0), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         self.second)
        painter.end()


def set_role(widget: QWidget, role: str, **properties) -> QWidget:
    """Give a widget its role, or change it or the role's properties (``active``, ``selected``, ``shown``) later."""
    widget.setProperty("role", role)
    if not isinstance(widget, QAbstractButton):     # a button paints its own; with the attribute a partly clear fill is laid twice
        widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)     # a QWidget subclass paints no background without it
    for name, value in properties.items():
        widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()
    return widget


def show_if(widget: QWidget, shown: bool) -> QWidget:
    """``setVisible(shown)`` that never makes a window. Qt shows a widget that has no parent yet as a window of its
    own, so a piece that called ``setVisible(True)`` in its constructor flashed a bare window on the desktop before
    the frame put it in its layout. Without a parent this only hides; the widget then shows with what holds it."""
    if not shown:
        widget.hide()
    elif widget.parentWidget() is not None:
        widget.show()
    else:       # undo an earlier hide() only: a widget not hidden on purpose is shown by the layout it joins
        widget.setAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide, False)
    return widget


def set_result(label: QWidget, word: str) -> QWidget:
    """Make a label the badge of a result word (Found, Tentative, Cannot tell apart, Not found, Not checked)."""
    label.setText(word)
    return set_role(label, "badge", result=word)


def set_word(label: QWidget, word: str) -> QWidget:
    """Make a label a result word in plain colored text, as a row of the structures list says it (``WORD_INK``)."""
    label.setText(word)
    return set_role(label, "word", result=word)


class Callout(QFrame):
    """A tinted box holding a sentence that may wrap; its role is ``subject``, ``note`` or ``warning``."""

    def __init__(self, text="", role="note", parent=None):
        super().__init__(parent)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        layout.addWidget(self.label)
        self.least_lines = 1      # the box is never lower than this many lines, so a shorter sentence moves nothing
        set_role(self, role)

    def text(self):
        return self.label.text()

    def setText(self, text):
        self.label.setText(text)
        self._keep_lines()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._keep_lines()

    def _keep_lines(self):
        """A layout asks a wrapping label for the height of its words on one wide line, so in a tight column it gave
        the box less than its lines need and cut the last ones. The box's least height is that of its lines at the
        width it has."""
        margins = self.layout().contentsMargins()
        if self.least_lines > 1:     # the height a label of that many lines really takes, not lines x line spacing
            probe = QLabel("<br>".join(["Ag"] * self.least_lines))
            probe.setFont(self.label.font())
            probe.setWordWrap(True)
            lines = probe.heightForWidth(max(1, self.label.width()))
        else:
            lines = self.label.fontMetrics().height()
        least = margins.top() + margins.bottom() + lines
        self.setMinimumHeight(max(least, self.layout().heightForWidth(self.width())))
