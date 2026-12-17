"""The structure bank: every structure of the experiment at a glance, and the place where the chemist draws and assigns.

Each structure is a small tile (drawing, marker, name, result word, ratio), two lines high, so that the column
beside the spectra holds a dozen of them without scrolling; they stand in one column however wide the bank is.
They stand in sections by result word, Found first, then Likely, Possibly and the rest, the larger
amount first inside a section, then solvents and impurities, then what could not be checked; each says in a small tag
what it is (its role, or who suggested it). The word is plain colored text, not a pill. A line of counts above them,
one per verdict word ("3 found", "2 likely"), filters the tiles when clicked.
Tiles outside the view are counted, not left to the scrollbar.

Selecting a tile opens that structure's details straight under it, inside the list, as a folder opens (a pane
above the list shrank it): a large drawing with numbered atoms, the result's sentence,
what a consultation said of it, its assignments in the selected spectrum, and Keep, Dismiss, Remove and Role. The
details scroll with the rows; opening a structure brings its row and details into view in the same paint, and the
details of another structure replace them without fading in.

Keep says what it did: keeping is the chemist's choice and no evidence, so a result word stays as it was until the
spectra say more, and a structure never compared is compared at the next analysis.

Assigning: click atoms on the large drawing, then their peak in a viewer, and the assignment is made (Undo takes it
back). With a peak selected first, click its atoms and then Assign. Atoms the chemist assigned are ringed solid and
atoms the app matched dashed, in the compound's marker colour (``theme.marker``). Pointing at an atom lights its
peaks in the viewers (``session.highlight_atoms``). A click on a peak in a viewer opens the structure it is assigned
or matched to, with those atoms lit; when several structures share the peak each is shown small above the details.

"Amounts relative to" in the header (``RelativeTo``) is the one control for the compound whose amount is 1. The Role
"Standard" makes a compound the internal standard; it is listed once and offered under its own heading there.

Nothing flashes: the list is updated in place, once per turn of the event loop however many
announcements a change makes; a row whose words are unchanged is kept as it is, the scroll position stays, and a
dismissed row fades out before it goes, and nothing is laid over anything else. Compounds the analysis did not
find are left off the list; their count shows them when clicked.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import threading
import time
from html import escape
from functools import lru_cache
from hashlib import sha256

import shiboken6
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap, QPixmapCache, QShortcut
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QApplication, QBoxLayout, QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLayout, QStyle, QStyleOptionButton,
                               QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from ... import assignments, consult, detailed, evidence, known_compounds, lookalikes
from ...result_text import ORDER, WORDS
from . import signal_links
from .session import STARTS_SHOWN
from ..theme import (BOND, BOND_SMALL, COLORS, PANEL_MS, Callout, Elided, draw_structure, fade, marker, marker_pixmap,
                     motion_off, set_role, set_word, shortcut_words)

# The list is in sections by result word, strongest
# first, each row saying its role in a tag; "Likely" is a word of Claude's reading, filed under the rule's tentative
# state, and stands between Found and Possibly. A structure not analyzed yet comes last.
NOT_ANALYZED = "Not analyzed yet"


def word_rank(row: dict) -> int:
    """Where a structure's section stands: Found, Likely, then the rule's other words in their order, unanalyzed last."""
    result = row.get("result") or {}
    if result.get("word") == "Likely":
        return 1
    state = "tentative" if result.get("state") == "apart" else result.get("state")   # both read Possibly: one section
    return ORDER.index(state) + (1 if state != "found" else 0) if state in ORDER else len(ORDER) + 1


# Solvents and common impurities stand at the bottom of the structure bank in a section of their own,
# whatever their word: the tube's background (``knowns.BACKGROUND`` but the internal standard), a compound of the
# common-impurity table that the scheme does not draw as a reactant, reagent or product, and a suggestion whose note
# says it is a contaminant.
ASIDE = "Solvents and impurities"
# A compound with no prediction or no spectrum that can show it stands after ``ASIDE``, under this name.
UNCHECKED = "Could not be checked"
CONTAMINANT = re.compile(r"contamina|plasticis|plasticiz|slip.agent|leached|grease|column bleed|carr(?:y|ied).?over", re.I)


@lru_cache(maxsize=4096)
def _in_impurity_table(smiles: str) -> bool:
    from ...common_impurities import name_of
    return bool(name_of(smiles))


def set_aside(row: dict) -> bool:
    """Whether a ``structures()`` row stands in the last section, ``ASIDE``."""
    if row.get("role") not in ("", "solvent", None):
        return False
    if row.get("background"):
        return row["background"] != "standard"
    return row.get("role") == "solvent" or _in_impurity_table(row.get("smiles") or "") or bool(CONTAMINANT.search(row.get("note") or ""))


def amount_text(value: float) -> str:
    """An amount to two decimals; one that would read 0.00 to its first digit that is not zero: "0.002" (a trace
    read "ratio 0.00" beside "Likely")."""
    if not value or round(abs(value), 2):
        return f"{value:.2f}"
    return f"{value:.{-math.floor(math.log10(abs(value)))}f}"


def role_tag(row: dict) -> str:
    """The small tag on a row saying what the structure is: its role in the reaction, or who suggested it, short enough
    to stand beside a ratio and Keep and Dismiss ("suggested (LLM)")."""
    if not is_kept(row):
        origin = row.get("origin") or ""
        by = ("Full analysis" if origin in detailed.ORIGINS else "LLM" if "consultation" in origin
              else "app" if "app" in origin else "")
        return f"suggested ({by})" if by else "suggested"
    return ROLE_TEXT.get(row.get("role") or "", "").lower() if row.get("role") else "other"


def mark_source(word, result) -> None:
    """Say whose word a result's badge shows (the model decides what the rule leaves undecided): its source and the other word on
    hover, with no caption beside it."""
    note = consult.source_note(result)
    if note:
        word.setToolTip(note)


# What the consultation may say of a structure it suggested: the line's label and its key in ``consult.said``.
CONSULTED = (("Would explain", "explains"), ("Could form by", "forms_by"), ("To confirm", "confirm_by"), ("LC-MS peaks", "lc_text"))
# The roles a chemist can give a structure, as the session takes them, and as the details and their menu say them.
ROLES = (("starting material", "Starting material"), ("reagent", "Reagent"), ("solvent", "Solvent"),
         ("product", "Product"), ("standard", "Standard"), ("", "None"))
ROLE_TEXT = dict(ROLES, reactant="Starting material")   # "reactant" is the session's older word for it
SAYS = {"supports": "sees it", "consistent": "consistent", "silent": "silent", "against": "against"}   # evidence.table's words, in the details
ROW_DRAWING = 84       # widest a row's drawing is, px: a molecule wider at BOND_SMALL is shrunk to it, no other
MASS_CHIPS = {"tentative": "mass seen", "apart": "same mass", "not_checked": "mass not seen"}
PROPOSED = ("nmr", "mass")   # what a structure was proposed to explain (``Session.structures``' ``proposed_for``)
PROPOSED_SHOWN = 3     # labels the details name of what a structure was proposed for, before "and N more"
TILE = QSize(280, 50)  # a tile's size, px, unless its parts need more; a row's tiles share what width is left, up to TILE_WIDEST
TILE_WIDEST = 460
INDENT = 16            # px a row of an open fold stands in, under its fold's row


@lru_cache(maxsize=256)
@lru_cache(maxsize=512)
def depict(molblock: str, numbered: bool = False, bond: float = BOND):
    """A structure as the theme draws it (``theme.draw_structure``): ``(svg, atom centres, (width, height))`` at
    ``bond`` px per bond in the chemist's own orientation, on a canvas of the molecule's size. Hydrogens the
    structure draws are kept, so atom ``i`` is atom ``i`` of the MOL block, as assignments count them.

    ``numbered`` writes each atom's place beside it, counted from 1, as assignments and the viewers name atoms.
    """
    drawing = draw_structure(molblock, bond=bond, numbered=numbered, hydrogens=True)
    return drawing.svg, drawing.atoms, (drawing.width, drawing.height)



@lru_cache(maxsize=256)
def formula(molblock: str) -> str:
    """The molecular formula of a structure, "" when it cannot be read."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromMolBlock(molblock, removeHs=False) if molblock else None
    return CalcMolFormula(mol, separateIsotopes=True) if mol is not None else ""


def drawn(svg: bytes, width: int, height: int, ratio: float) -> QPixmap:
    """An SVG drawing as a transparent pixmap ``width`` x ``height`` logical pixels at pixel ratio ``ratio``, kept in
    Qt's pixmap cache (so it goes with the application, never after it)."""
    key = f"structure:{sha256(svg).hexdigest()}:{width}x{height}@{ratio}"
    picture = QPixmapCache.find(key)
    if picture is not None and not picture.isNull():
        return picture
    picture = QPixmap(max(1, round(width * ratio)), max(1, round(height * ratio)))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(svg).render(painter, QRectF(0, 0, width, height))
    painter.end()
    QPixmapCache.insert(key, picture)
    return picture


class MoleculeView(QWidget):
    """A drawing whose atoms can be pointed at and clicked. Marks are painted under the drawing, so it never redraws.

    A mark on an atom is a ring in the compound's colour (the colour of its marker): solid for an atom the chemist
    assigned, dashed for one the app matched.
    """

    atom_hovered = Signal(int)   # -1 when the pointer is on no atom
    atom_clicked = Signal(int)

    def __init__(self, molblock: str, numbered: bool = False, colour: str = "", bond: float = BOND,
                 widest: float | None = None, tallest: float | None = None, parent=None):
        """Drawn at ``bond`` px per bond and never enlarged; shrunk only to stay within ``widest`` and ``tallest``
        when they are given (a thumbnail in a list). The widget is as large as the drawing."""
        super().__init__(parent)
        self.bond = bond
        svg, self.points, self.extent = depict(molblock, numbered, bond)
        self.scale = min(1.0, (widest or 1e9) / self.extent[0], (tallest or 1e9) / self.extent[1])
        self.svg = svg
        self.picture = None   # the drawing as a pixmap, made at the first paint; painting it is a copy, not SVG
        self.colour = colour or COLORS["grey_600"]
        self.pickable = set()   # atoms that can give a signal in the selected spectrum
        self.hoverable = set()  # assigned atoms that can be hovered even when not pickable (e.g. on a Tile)
        self.marks = {}         # atom -> "chemist" or "app": assigned in the selected spectrum
        self.picked = set()     # atoms of an assignment being made
        self.lit = set()        # atoms under the pointer here, or of the peak selected in a viewer
        self.under = -1
        self.setMouseTracking(True)
        self.setFixedSize(round(self.extent[0] * self.scale) + 8, round(self.extent[1] * self.scale) + 8)

    def show_atoms(self, *, pickable=None, hoverable=None, marks=None, picked=None, lit=None):
        for name, value in (("pickable", pickable), ("hoverable", hoverable), ("marks", marks), ("picked", picked), ("lit", lit)):
            if value is not None:
                setattr(self, name, value if name == "marks" else set(value))
        self.update()

    def _frame(self):
        """Scale and top-left corner of the drawing, centred in the widget (which may be given more width)."""
        width, height = self.extent
        return self.scale, QPointF((self.width() - width * self.scale) / 2, (self.height() - height * self.scale) / 2)

    def atom_place(self, atom: int) -> QPointF:
        scale, corner = self._frame()
        x, y = self.points[atom]
        return QPointF(corner.x() + x * scale, corner.y() + y * scale)

    def atom_at(self, place) -> int:
        scale, _ = self._frame()
        near = [(QPointF(place - self.atom_place(atom)).manhattanLength(), atom) for atom in self.pickable
                if atom < len(self.points)]
        distance, atom = min(near, default=(1e9, -1))
        return atom if distance <= 0.6 * self.bond * scale else -1

    def hover_atom_at(self, place) -> int:
        scale, _ = self._frame()
        candidates = self.pickable | set(self.marks) | self.hoverable
        near = [(QPointF(place - self.atom_place(atom)).manhattanLength(), atom) for atom in candidates
                if atom < len(self.points)]
        distance, atom = min(near, default=(1e9, -1))
        return atom if distance <= 0.6 * self.bond * scale else -1

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale, corner = self._frame()
        radius = 0.4 * self.bond * scale
        for atom in set(self.marks) | self.lit | self.picked:
            if atom >= len(self.points):
                continue
            centre = self.atom_place(atom)
            if atom in self.lit:   # soft two-layer translucent halo in the compound's colour
                outer = QColor(self.colour)
                outer.setAlpha(45)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(outer)
                painter.drawEllipse(centre, radius * 1.45, radius * 1.45)
                inner = QColor(self.colour)
                inner.setAlpha(95)
                border = QColor(self.colour)
                border.setAlpha(200)
                painter.setPen(QPen(border, 1.4))
                painter.setBrush(inner)
                painter.drawEllipse(centre, radius * 1.05, radius * 1.05)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if atom in self.picked:   # being assigned now
                painter.setPen(QPen(QColor(COLORS["ink"]), 2.0))
            elif atom in self.marks:
                painter.setPen(ring_pen(self.colour, self.marks[atom] == "chemist"))
            else:
                continue
            painter.drawEllipse(centre, radius, radius)
        painter.drawPixmap(QRectF(corner.x(), corner.y(), self.extent[0] * scale, self.extent[1] * scale), self._picture(),
                           QRectF(self._picture().rect()))
        painter.end()

    def _picture(self) -> QPixmap:
        """The drawing rendered once at the screen's pixel ratio (``drawn``, shared by every view of one structure at
        one size): scrolling and repainting a row copy it instead of rendering its SVG each time."""
        if self.picture is None:
            scale = self.scale
            self.picture = drawn(self.svg, round(self.extent[0] * scale), round(self.extent[1] * scale), self.devicePixelRatioF())
        return self.picture

    def mouseMoveEvent(self, event):
        atom = self.hover_atom_at(event.position())
        if atom != self.under:
            self.under = atom
            pick = self.atom_at(event.position()) >= 0
            self.setCursor(Qt.CursorShape.PointingHandCursor if (pick or atom >= 0) else Qt.CursorShape.ArrowCursor)
            self.atom_hovered.emit(atom)

    def leaveEvent(self, event):
        if self.under != -1:
            self.under = -1
            self.atom_hovered.emit(-1)

    def mousePressEvent(self, event):
        atom = self.atom_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and atom >= 0:
            self.atom_clicked.emit(atom)
        else:
            super().mousePressEvent(event)   # the tile takes it: select the structure


class DrawingFrame(QScrollArea):
    """Holds a full-size drawing; a molecule wider than the panel scrolls sideways under it instead of shrinking
    (a long molecule shrunk to the panel is too small to read). The wheel still
    scrolls the panel up and down; Shift and the wheel, or the bar, move along the molecule."""

    def __init__(self, view: QWidget, parent=None):
        super().__init__(parent)
        self.setWidget(view)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._fit()

    def _fit(self):
        bar = self.horizontalScrollBar().sizeHint().height() if self.widget().width() > self.width() else 0
        self.setFixedHeight(self.widget().height() + bar)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def sizeHint(self):
        return QSize(self.widget().width(), self.widget().height())

    def wheelEvent(self, event):
        if event.angleDelta().x() or event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            super().wheelEvent(event)
        else:
            event.ignore()   # up and down: the panel scrolls


def ring_pen(colour: str, solid: bool) -> QPen:
    """The outline of an assigned atom: solid when the chemist assigned it, dashed when the app matched it."""
    pen = QPen(QColor(colour), 1.6)
    if not solid:
        pen.setDashPattern([2.2, 1.8])
    return pen


REPORTED_SHOWN = 90   # characters of pasted data a structure's details show


def known_pixmap(ratio: float = 1., size: int = 14) -> QPixmap:
    """The symbol of a known compound, an open book, ``size`` pixels square."""
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(COLORS["grey_600"]), 1.2)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    middle, top, bottom = size / 2, size * .27, size * .84
    for side in (-1, 1):   # two pages that meet at the spine
        edge = middle + side * size * .4
        painter.drawPolyline([QPointF(middle, top), QPointF(edge, top - size * .08), QPointF(edge, bottom - size * .08), QPointF(middle, bottom)])
    painter.drawLine(QPointF(middle, top), QPointF(middle, bottom))
    painter.end()
    return pixmap


def marker_index(row: dict, place: int) -> int:
    """The number of a structure's marker in the theme: the session's (``row["marker"]``), or the structure's place
    in the list until the session gives one (the viewers use the same rule meanwhile)."""
    return row["marker"] if isinstance(row.get("marker"), int) else place


def forms_here(row: dict) -> bool:
    """Whether the details, which show a structure's assignments and evidence, also offer how it could form:
    a suggestion, and a product the chemist drew."""
    return row["origin"].startswith("suggested") or row.get("role") == "product"


def is_kept(row: dict) -> bool:
    """Whether a structure is the chemist's: from the scheme, drawn, or a suggestion they kept."""
    return row.get("kept", not row["origin"].startswith("suggested"))


def order_key(row: dict):
    """Where a structure stands in the list: by result word (Found, Likely, Possibly, ...), then the larger ratio first."""
    result = row.get("result") or {}
    ratio = result.get("ratio")
    return (word_rank(row), -(ratio if ratio is not None else -1.0))


class Ring(QWidget):
    """A small ring before an assignment's line: solid for the chemist's, dashed for the app's, as on the drawing."""

    def __init__(self, colour: str, solid: bool, parent=None):
        super().__init__(parent)
        self.colour, self.solid = colour, solid
        self.setFixedSize(14, 14)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(ring_pen(self.colour, self.solid))
        painter.drawEllipse(QRectF(2, 2, 10, 10))
        painter.end()


class FlowLayout(QLayout):
    """Widgets in rows that fill the width, wrapping to as many rows as are needed.

    A widget with the property ``stretches`` shares what is left of its row's width with the others that have it
    (up to ``TILE_WIDEST`` each), so tiles fill a narrow bank as one column and a wide one as a grid; with
    ``one_column`` every widget has a row to itself, as wide as the layout. A widget with
    the property ``row`` (a group's heading) has a row to itself, as wide as the layout. A widget with the property
    ``indent`` (px; a row of an open fold) stands that far in from its place.
    """

    def __init__(self, parent=None, gap: int = 6, one_column: bool = False):
        super().__init__(parent)
        self.items = []
        self.gap = gap
        self.one_column = one_column
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self.place(rect, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        margins = self.contentsMargins()
        # A row of its own (a heading, the details) takes the width it is given and wraps its words: only its least
        # width counts, or the details would make the list wider than the panel.
        widest = max(((item.minimumSize() if item.widget().property("row") else item.sizeHint()).width()
                      + (item.widget().property("indent") or 0) for item in self.items), default=0)
        tallest = max((item.sizeHint().height() for item in self.items), default=0)
        return QSize(widest + margins.left() + margins.right(), tallest + margins.top() + margins.bottom())

    def place(self, rect, apply: bool) -> int:
        """Lay the widgets out in ``rect`` (when ``apply``) and return the height they take."""
        margins = self.contentsMargins()
        width = rect.width() - margins.left() - margins.right()
        rows, row, used = [], [], 0
        shown = [item for item in self.items if item.widget() is None or not item.widget().isHidden()]
        for item in shown:
            hint = item.sizeHint() + QSize(item.widget().property("indent") or 0, 0)
            alone = bool(item.widget().property("row"))
            if alone and item.hasHeightForWidth():   # wrapped words: as tall as they are at the layout's width
                hint = QSize(hint.width(), item.heightForWidth(width))
            if row and (alone or self.one_column or used + self.gap + hint.width() > width or row[0][0].widget().property("row")):
                rows.append(row)
                row, used = [], 0
            used += (self.gap if row else 0) + hint.width()
            row.append((item, hint))
        if row:
            rows.append(row)
        y = rect.y() + margins.top()
        for row in rows:
            height = max(hint.height() for _, hint in row)
            stretching = sum(bool(item.widget().property("stretches")) for item, _ in row)
            spare = max(0, width - sum(hint.width() for _, hint in row) - self.gap * (len(row) - 1))
            x = rect.x() + margins.left()
            for item, hint in row:
                stretches = bool(item.widget().property("stretches"))
                wide = hint.width() + (min(TILE_WIDEST - hint.width(), spare // stretching) if stretches else 0)
                if item.widget().property("row") or self.one_column and stretches:
                    wide = width
                indent = item.widget().property("indent") or 0   # a row of an open group stands in from its edge
                if apply:
                    item.setGeometry(QRect(x + indent, y, wide - indent, height if stretches else hint.height()))
                x += wide + self.gap
            y += height + self.gap
        return y - (self.gap if rows else 0) + margins.bottom() - rect.y()


def listed_words(words) -> str:
    """Words as a sentence lists them: "Br", "Br and Si", "Br, Cl and Si"."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def formation_lines(formation: dict, names: dict | None = None) -> list[str]:
    """A consultation's account of how a structure could form, as the lines the details show.

    ``formation`` is an entry of ``consult.formations``; ``names`` maps the question's labels (C1, C2) to the
    structures' names. Without any phrase (declined, failed, no way given) the one line is its sentence.
    """
    names = names or {}
    lines = []
    if formation.get("from"):
        lines.append("Forms from: " + ", ".join(names.get(item, item) for item in formation["from"]))
    lines += [f"{number}. {step}" for number, step in enumerate(formation.get("steps") or [], 1)]
    if formation.get("supports"):
        lines.append("Fits: " + "; ".join(formation["supports"]))
    if formation.get("refutes"):
        lines.append("Would rule it out: " + "; ".join(formation["refutes"]))
    return lines or [formation.get("message") or "The consultation gave no way for this structure to form."]


def kept_sentence(row: dict) -> str:
    """What Keep did to a suggestion, for the line above the list. Keeping makes it the chemist's structure and is no
    evidence: a suggestion already compared keeps its word, and one never compared is compared at the next analysis."""
    name = row.get("name") or row.get("smiles") or "The structure"
    result = row.get("result") or {}
    if not row.get("listed", True) or not result or result["state"] == "not_checked" and result.get("stale"):
        return f"Kept {name}. Analyze to include it: it has not been compared with the spectra yet."
    if result["state"] == "not_checked":   # compared, with nothing to compare (no shifts predicted in this solvent)
        return f"Kept {name}. It stays not checked: {result['reason']}"
    return (f"Kept {name} as one of your structures. Its word stays {result['word']}: it comes from the spectra, "
            "and keeping adds no evidence. Next experiments says which spectrum would.")


ASK_TIPS = {"key": "Asks the consultation once: one request to the AI service under your key (a few cents).",
            "paste": "Opens the question to copy into an LLM chat, and a box for its reply."}


def atoms_text(row: dict, atom_ids, isotopes) -> str:
    """Atoms as a chemist reads them for a spectrum of these nuclei: "H on C5" in a ¹H spectrum, else "C5"."""
    names = assignments.atom_names(_molecule(row), atom_ids)
    if not names:
        return row["name"]
    carried = [name for name in names if not name.startswith("H")]
    return ("H on " if list(isotopes) == ["1H"] and carried == names else "") + ", ".join(names)


class AssignmentRow(QWidget):
    """One assignment of the selected spectrum: its atoms, its position, whose it is, and Remove or Keep."""

    pointed = Signal(list)   # its atoms while the pointer is on the line, [] when it leaves
    acted = Signal()         # Remove (the chemist's) or Keep (the app's) was clicked
    clicked = Signal()       # the line itself was clicked: show its peak in the spectrum
    jumped = Signal()        # ↗ was clicked: open its spectrum and zoom into the peak

    def __init__(self, row: dict, atoms: str, colour: str, shown: bool = False, parent=None):
        super().__init__(parent)
        self.row, self.shown = row, shown   # ``shown``: its peak is the one selected in the viewers
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        mine = row["by"] == "chemist"
        layout.addWidget(Ring(colour, mine))
        text = f"{atoms}  ·  {assignments.peak_text(row)}"
        if row.get("stale"):
            text += "  ·  check: the spectrum has changed"
        label = QLabel(f"<b>{text}</b>" if shown else text)
        label.setWordWrap(True)   # a ring's five carbons and a position do not fit one line of a narrow bank
        told = row["by"] == assignments.ANALYSIS   # an analysis's: one to keep only where it numbered the atoms
        keep = " Keep it to make it your assignment." if row["atom_ids"] else ""
        label.setToolTip(("Assigned by you." if mine else f"Assigned by the {row['source']}.{keep}" if told else f"Matched by the app.{keep}")
                         + " Click to show this peak in the spectrum.")
        layout.addWidget(label, 1)
        self.jump_link = QLabel('<a href="jump" style="color:#2563eb; text-decoration:none;">↗</a>')
        self.jump_link.setToolTip("Open this spectrum and zoom to this signal.")
        self.jump_link.setAccessibleName(f"Jump to {atoms}")
        self.jump_link.linkActivated.connect(lambda _: self.jumped.emit())
        layout.addWidget(self.jump_link)
        self.verb = "Remove" if mine else "Keep" if row["atom_ids"] else ""
        if not self.verb:
            return
        self.action = QLabel(f'<a href="act">{self.verb}</a>')   # a link, so that a line is one line high
        self.action.setAccessibleName(("Remove the assignment of " if mine else "Keep the analysis's assignment of " if told else "Keep the app's assignment of ") + atoms)
        self.action.linkActivated.connect(lambda _: self.acted.emit())
        layout.addWidget(self.action)

    def enterEvent(self, event):
        self.pointed.emit(list(self.row["atom_ids"]))

    def leaveEvent(self, event):
        self.pointed.emit([])

    def mousePressEvent(self, event):
        self.clicked.emit()


class Tile(QFrame):
    """One structure at a glance, two lines beside a small drawing: its marker, name and result word; then its role
    tag, its ratio, and Keep and Dismiss on a suggestion."""

    clicked = Signal(str)
    chosen = Signal(str, str)   # the structure's id and "keep" or "dismiss", from the links on a suggestion's tile
    ticked = Signal(str, bool)  # the structure's id and whether its markers are to be drawn on the spectra

    def __init__(self, row: dict, rows: list[dict], *, selected: bool, kept: bool, formula: str = "", index: int = 0,
                 standard: bool = False, internal: bool = False, parent=None):
        super().__init__(parent)
        self.row, self.kept, self.marker_index = row, kept, index
        self.hint = None   # the size the tile needs, once asked
        self.setObjectName("structureTile")
        set_role(self, "card", selected="true" if selected else "false", suggested="false" if kept else "true")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("stretches", True)
        self.setAccessibleName(f"Structure {row['name']}")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 1, 8, 1)   # at least two lines of text and the card's outline
        layout.setSpacing(6)
        # A check box per compound; ticked, its markers are drawn on the spectra.
        self.tick = QCheckBox()
        self.tick.setChecked(bool(row.get("shown")))
        self.tick.setToolTip("Show this compound's markers on the spectra.")
        self.tick.setAccessibleName(f"Show {row['name']} on the spectra")
        self.tick.toggled.connect(lambda shown: self.ticked.emit(row["id"], shown))
        layout.addWidget(self.tick, 0, Qt.AlignmentFlag.AlignVCenter)
        # The theme's small bond length, one standard size for every structure, never shrunk but for a molecule
        # wider than the column; the row is as tall as its drawing needs.
        self.view = MoleculeView(row["molblock"], colour=marker(index).line, bond=BOND_SMALL, widest=ROW_DRAWING)
        self.view.setFixedWidth(ROW_DRAWING + 8)
        self.view.show_atoms(marks={atom: "chemist" for item in rows if item["by"] == "chemist" for atom in item["atom_ids"]})
        layout.addWidget(self.view, 0, Qt.AlignmentFlag.AlignVCenter)
        column = QVBoxLayout()
        column.setSpacing(2)
        column.addStretch(1)   # in a row made taller by its drawing, the two lines stay together in the middle

        top = QHBoxLayout()
        top.setSpacing(5)
        self.marker = QLabel()   # the theme's marker of this compound, as the viewers draw it at its peaks
        self.marker.setPixmap(marker_pixmap(index, size=13, ratio=self.devicePixelRatioF()))
        top.addWidget(self.marker)
        # Every structure numbered; Claude's answers name it "name (3)". Never cut off, as a long name is.
        self.number = set_role(QLabel(f"({row['number']})" if row.get("number") is not None else ""), "cardTitle")
        self.number.setToolTip("This structure's number: the LLM's answers name it by its name and this number.")
        top.addWidget(self.number)
        self.name = set_role(Elided(row["name"] or row["smiles"]), "cardTitle")
        top.addWidget(self.name, 1)
        self.known = QLabel()   # the symbol of a known compound, once PubChem has answered (``show_known``)
        self.known.setAccessibleName("Known compound")
        self.known.hide()
        top.addWidget(self.known)
        result = row.get("result")
        if result:
            self.word = set_word(QLabel(), result["word"])
            top.addWidget(self.word)
            mark_source(self.word, result)
        column.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        mine = sum(item["by"] == "chemist" for item in rows)
        # The list is in sections by word, so each row says what it is in a small tag: its role, or
        # who suggested it. ``formula`` is given when another structure has the same name: it tells the two tiles
        # apart, and stands here because a long name is cut at its end.
        self.tag = "internal standard" if internal else role_tag(row)
        self.facts = set_role(Elided(" · ".join(part for part in (self.tag, formula, f"{mine} assigned" if mine else "") if part)),
                              "caption")
        bottom.addWidget(self.facts, 1)
        if standard:
            self.ratio = set_role(QLabel("ratio 1 (reference)"), "caption")
            self.ratio.setToolTip("The amounts of the other compounds are relative to this one.")
            bottom.addWidget(self.ratio)
        elif result and result.get("shared"):   # one amount for this structure and others (said where it is shown)
            shared = f"{amount_text(result['shared']['ratio'])} shared"
            self.ratio = set_role(QLabel(f"ratio {amount_text(result['ratio'])} of {shared}" if result.get("ratio") is not None else f"ratio {shared}"), "caption")
            self.ratio.setToolTip("One amount for this structure and the others it was measured with: it cannot be split between them. "
                                  + (result.get("ratio_text") or ""))
            bottom.addWidget(self.ratio)
        elif result and result.get("ratio") is not None:
            self.ratio = set_role(QLabel(f"ratio {amount_text(result['ratio'])}"
                                         + (f" · {result['percent_words']}" if result.get("percent_words") else "")), "caption")
            self.ratio.setToolTip('Amount relative to the compound chosen under "Amounts relative to".'
                                  + (f" {result['percent_text']}" if result.get("percent_text") else ""))
            bottom.addWidget(self.ratio)
        elif result and result.get("at_most") is not None:   # Claude gave the most there can be, no amount
            self.ratio = set_role(QLabel(f"ratio below {result['at_most']:.2g}"), "caption")
            self.ratio.setToolTip(result.get("ratio_text") or "")
            bottom.addWidget(self.ratio)
        self.links = None
        if not kept:   # Keep and Dismiss on every suggested row
            self.links = QLabel('<a href="keep">Keep</a>&nbsp;&nbsp;<a href="dismiss">Dismiss</a>')
            self.links.setToolTip("Keep makes it one of your structures; Dismiss takes it off the list.")
            self.links.linkActivated.connect(lambda what: self.chosen.emit(row["id"], what))
            set_role(self.links, "caption")
            bottom.addWidget(self.links)
        column.addLayout(bottom)
        column.addStretch(1)
        layout.addLayout(column, 1)

    def show_known(self, answer: dict | None):
        """Show or hide the symbol of a known compound, in place, from PubChem's answer (None: not asked yet)."""
        known = answer is not None and known_compounds.is_known(answer)
        if known:
            if self.known.pixmap().isNull():
                self.known.setPixmap(known_pixmap(self.devicePixelRatioF()))
            self.known.setToolTip("Known compound. " + known_compounds.summary(answer))
        if known == self.known.isHidden():
            self.known.setVisible(known)
            self.hint = None

    def mark(self, selected: bool):
        """Show the tile as selected or not, in place: selecting a structure rebuilds no row."""
        set_role(self, "card", selected="true" if selected else "false", suggested="false" if self.kept else "true")

    def sizeHint(self):
        """``TILE``, or what the tile's parts need where that is more (another font, a row with every part): no
        word of a row is cut off. Worked out once (a row's words never change; a new font or style forgets it): the
        list is laid out several times per click, and asking 40 rows' layouts each time was most of a selection."""
        if self.hint is None:
            self.hint = QSize(TILE).expandedTo(self.layout().minimumSize() + QSize(2, 2))   # the card's outline is 1 px all round
        return self.hint

    def minimumSizeHint(self):
        return self.sizeHint()

    def changeEvent(self, event):
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.hint = None
        super().changeEvent(event)

    def mousePressEvent(self, event):
        self.clicked.emit(self.row["id"])


class Heading(QWidget):
    """A section's word on a line of its own over its rows, in the word's color, its count in a pill and a thin rule
    across the rest of the line."""

    def __init__(self, name: str, count: int, parent=None):
        super().__init__(parent)
        self.name = name
        self.setProperty("row", True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 10, 2, 2)
        layout.setSpacing(8)
        self.label = set_role(QLabel(name), "heading", result=name)
        self.number = set_role(QLabel(), "count", result=name)
        rule = set_role(QFrame(), "rule")
        rule.setFixedHeight(1)
        layout.addWidget(self.label)
        layout.addWidget(self.number)
        layout.addWidget(rule, 1, Qt.AlignmentFlag.AlignVCenter)
        self.count(count)

    def count(self, count: int):
        """Say how many the section holds, in place."""
        self.number.setText(str(count))


class GroupRow(QFrame):
    """One folded group on a row of its own: compounds the spectra cannot tell apart, or the model's proposals nothing
    speaks for. A chevron, the group's line and the markers of its members (each keeps its own marker on the spectra),
    then what would tell them apart; a click opens or folds the member rows under it."""

    toggled = Signal(str)        # the group's key
    dismiss = Signal(list)       # "Dismiss these" on the fold of proposals: their ids

    MARKERS = 8   # members' markers drawn on the row; more are counted

    def __init__(self, key: str, text: str, detail: str, markers: list[int], *, opened: bool, word: str = "",
                 dismissable: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.key = key
        self.setProperty("row", True)
        set_role(self, "card", selected="false", suggested="true" if dismissable is not None else "false")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(text)
        self.setToolTip("Click to " + ("fold the rows away." if opened else "show each compound's row."))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(6)
        self.chevron = Chevron(opened)   # drawn: the app's font has no chevron, and the style's arrow is faint
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)   # Space or Return opens and folds it
        top.addWidget(self.chevron, 0, Qt.AlignmentFlag.AlignTop)
        self.text = set_role(QLabel(text), "cardTitle")
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.text, 1)
        if word:
            self.word = set_word(QLabel(), word)
            top.addWidget(self.word, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        indent = self.chevron.width() + top.spacing()   # under the words, past the chevron
        signs = QHBoxLayout()
        signs.setSpacing(3)
        signs.setContentsMargins(indent, 0, 0, 0)
        for index in markers[:self.MARKERS]:
            sign = QLabel()
            sign.setPixmap(marker_pixmap(index, size=11, ratio=self.devicePixelRatioF()))
            signs.addWidget(sign)
        if len(markers) > self.MARKERS:
            signs.addWidget(set_role(QLabel(f"+{len(markers) - self.MARKERS}"), "caption"))
        signs.addStretch(1)
        self.link = None
        if dismissable:
            self.link = set_role(QLabel('<a href="dismiss">Dismiss these</a>'), "caption")
            self.link.setToolTip("Take every structure of this fold off the list.")
            self.link.linkActivated.connect(lambda _: self.dismiss.emit(list(dismissable)))
            signs.addWidget(self.link)
        layout.addLayout(signs)
        self.detail = set_role(QLabel(detail), "caption")
        self.detail.setWordWrap(True)
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail.setContentsMargins(indent, 0, 0, 0)
        layout.addWidget(self.detail)
        self.detail.setVisible(bool(detail))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.layout().totalHeightForWidth(width)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggled.emit(self.key)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.toggled.emit(self.key)
        else:
            super().keyPressEvent(event)


class Chevron(QWidget):
    """A small chevron: pointing right on a folded group, down on an open one."""

    def __init__(self, opened: bool, parent=None):
        super().__init__(parent)
        self.opened = opened
        self.setFixedSize(16, 20)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(COLORS["ink"]), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        x, y = 8., 10.
        points = ([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)] if self.opened else
                  [QPointF(x - 2, y - 4), QPointF(x + 2, y), QPointF(x - 2, y + 4)])
        painter.drawPolyline(points)
        painter.end()


class AskButton(QPushButton):
    """"Ask where this came from", which says when the pointer comes onto it (its cost is worked out then)."""
    pointed = Signal()

    def enterEvent(self, event):
        self.pointed.emit()
        super().enterEvent(event)


class Details(QWidget):
    """The selected structure in full: the large drawing to assign on, what the analysis and a consultation say of
    it, its assignments in the selected spectrum, and what can be done with it."""

    role_chosen = Signal(str, str)   # the structure's id and the role picked in the menu
    asked = Signal(str)              # "relative", "not relative", "keep shifts", "forget shifts", "where from" or
    #                                  "stop asking": a link or the button was clicked
    signal_jumped = Signal(str)      # a ``jump:...`` signal link was clicked
    estimate_wanted = Signal()       # the pointer is on "Ask where this came from" and its cost is not known yet
    collapse = Signal()              # a click on the card's own background, heading or text: close it, as a row's click does

    def __init__(self, row: dict, rows: list[dict], *, kept: bool, formula: str = "", index: int = 0, table: dict | None = None,
                 consulted: dict | None = None, pickable=(), standard: dict | None = None, shifts: dict | None = None,
                 shown: str = "", new_elements=(), formation: dict | None = None, names: dict | None = None,
                 asking: bool = False, route: str = "paste", still: bool = False, estimate: dict | None = None,
                 internal: bool = False, reported: dict | None = None, known: dict | None = None, parent=None):
        super().__init__(parent)
        self.row, self.rows, self.kept = row, rows, kept
        self.estimate = estimate   # what asking where it came from would cost (``consult_widgets.explain_estimate``)
        self._estimate_wanted = False
        self.route = route
        colour = marker(index).line   # rings are thin lines: the marker colour as dark as a line needs on white
        self.assignment_rows, self.role_actions = [], {}
        self.keep = self.dismiss = self.remove = self.role = None
        self.setAccessibleName(f"Details of {row['name']}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        drawing = QVBoxLayout()
        drawing.setSpacing(2)
        self.view = MoleculeView(row["molblock"], numbered=True, colour=colour)
        self.view.show_atoms(pickable=pickable, marks={atom: item["by"] for item in sorted(rows, key=lambda item: item["by"] == "chemist")
                                                       for atom in item["atom_ids"]})
        self.frame = DrawingFrame(self.view)
        drawing.addWidget(self.frame)
        if pickable:
            self.hint = set_role(QLabel("Click atoms, then their peak, to assign."), "caption")
            self.hint.setWordWrap(True)
            drawing.addWidget(self.hint)
        layout.addLayout(drawing)

        column = QVBoxLayout()
        column.setSpacing(5)
        heading = QHBoxLayout()
        heading.setSpacing(8)
        self.marker = QLabel()
        self.marker.setPixmap(marker_pixmap(index, size=18, ratio=self.devicePixelRatioF()))
        self.marker.setToolTip("This compound's marker: the same shape and color mark its peaks in the spectra.")
        heading.addWidget(self.marker, 0, Qt.AlignmentFlag.AlignTop)
        self.name = set_role(QLabel((f"({row['number']}) " if row.get("number") is not None else "") + (row["name"] or row["smiles"])
                                    + (f" ({formula})" if formula else "")), "cardTitle")
        self.name.setWordWrap(True)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        heading.addWidget(self.name, 1)
        result = row.get("result")
        if result:
            self.word = set_word(QLabel(), result["word"])
            heading.addWidget(self.word, 0, Qt.AlignmentFlag.AlignTop)
            mark_source(self.word, result)
        column.addLayout(heading)

        if result:
            if result.get("ratio") is not None:
                ratio = f"Ratio {amount_text(result['ratio'])}"
                if result.get("low") is not None and result.get("high") is not None:
                    ratio += f"  ({amount_text(result['low'])} to {amount_text(result['high'])})"
                self.ratio = QLabel(ratio)
                self.ratio.setToolTip('Amount relative to the compound chosen under "Amounts relative to", with the '
                                      "range the spectra allow.")
                column.addWidget(self.ratio)
            elif result.get("at_most") is not None:   # Claude gave the most there can be, no amount
                self.ratio = QLabel(f"Ratio below {result['at_most']:.2g}")
                self.ratio.setToolTip(result.get("ratio_text") or "")
                column.addWidget(self.ratio)
            self.evidence = set_role(QLabel(result["reason"]), "muted")
            self.evidence.setWordWrap(True)
            self.evidence.setToolTip("\n".join(f"{item['kind']}: {item['text']}" for item in result.get("evidence", [])))
            column.addWidget(self.evidence)
        # One evidence table per compound, naming what each technique says of it. It is read on a
        # worker thread and filled in when it arrives (``show_table``), without making the details again.
        self.table = set_role(QLabel(), "caption")
        self.table.setWordWrap(True)
        self.table.setToolTip("What each spectrum and the LC-MS run say of this compound. Silent: it cannot show it here.")
        self.table.linkActivated.connect(self.signal_jumped.emit)
        column.addWidget(self.table)
        self.show_table(table)
        self.jump_links = set_role(QLabel(), "caption")
        self.jump_links.setWordWrap(True)
        self.jump_links.linkActivated.connect(self.signal_jumped.emit)
        jumps = signal_links.extract_jumps((result or {}).get("reason") or "")
        if jumps:
            links_html = " · ".join(f'<a href="{href}" style="{signal_links.DEFAULT_LINK_STYLE}">{escape(lbl)}\u202f↗</a>'
                                    for lbl, href in jumps[:6])
            self.jump_links.setText(f"Jump to: {links_html}")
        column.addWidget(self.jump_links)
        self.jump_links.setVisible(bool(jumps))
        # The compound the ratios are relative to: the chemist's choice, on any listed compound.
        standard = standard or {}
        if kept and row.get("listed", True):
            if standard.get("id") == row["id"]:
                text = 'The amounts are relative to this compound. <a href="not relative">Undo</a>'
            elif standard.get("suggested_id") == row["id"] and not standard.get("id"):
                text = ('Its signals do not change between timepoints. '
                        '<a href="relative">Make the amounts relative to it</a>')
            else:
                text = '<a href="relative">Make the amounts relative to this compound</a>'
            self.standard = self._links(text, 'The same choice as "Amounts relative to" above the structures.')
            column.addWidget(self.standard)
        # The shifts measured for a found compound, kept on this computer for later analyses.
        if shifts:
            from .structure_library import kept_text
            self.shifts = self._links(f'Kept: {kept_text(shifts)}. <a href="forget shifts">Forget them</a>',
                                      "Later analyses in this solvent look for it at these shifts in place of predicted ones.")
            column.addWidget(self.shifts)
        elif (result or {}).get("keepable"):
            self.shifts = self._links('<a href="keep shifts">Confirm and keep its shifts</a>',
                                      "You confirm this compound is here. Its measured shifts are kept on this computer, and "
                                      "later analyses in the same solvent look for it at them in place of predicted ones.")
            column.addWidget(self.shifts)
        # What is reported and known of the compound: the data the chemist pasted from a paper (both Claude modes
        # read it) and PubChem's answer. Neither changes a result word.
        self.reported = self.known = None
        if row.get("listed"):
            if reported:
                cut = reported["text"][:REPORTED_SHOWN] + ("…" if len(reported["text"]) > REPORTED_SHOWN else "")
                where = f" ({escape(reported['source'])})" if reported.get("source") else ""
                text = f'Reported data{where}: {escape(cut)} <a href="reported">Edit</a>'
            else:
                text = '<a href="reported">Add reported data</a>'
            self.reported = self._links(text, "NMR data reported for this compound in a paper or a database, pasted as written. The LLM "
                                              "reads it beside the predicted shifts in the next Quick analysis or Full analysis.")
            column.addWidget(self.reported)
        if known is not None:
            text = escape(known_compounds.summary(known)) + (' <a href="pubchem">Open in PubChem</a>' if known.get("cid") else "")
            self.known = self._links(text, "What PubChem holds for this structure, asked by its InChIKey. It says what is known of "
                                           "the compound, not whether it is in this tube.")
            column.addWidget(self.known)
        # What a consultation said of a structure it suggested, in its own short phrases (they
        # stay, the heading that called them the model's goes); ``explains`` is also kept as the row's note.
        said = dict(consulted or {})
        consulted_too = "suggested by the consultation" in row["origin"].split("; ")   # also when entered twice, one row
        if consulted_too and not said.get("explains"):
            said["explains"] = row.get("note") or ""
        lines = [f"{label}: {said[key]}" for label, key in CONSULTED if said.get(key)]
        if consulted_too and lines:
            self.phrases = QLabel("\n".join(lines))
            self.phrases.setWordWrap(True)
            self.phrases.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            column.addWidget(self.phrases)
        elif row.get("note"):
            self.note = set_role(QLabel(row["note"]), "muted")
            self.note.setWordWrap(True)
            column.addWidget(self.note)
        targets = [label for key in PROPOSED for label in (row.get("proposed_for") or {}).get(key) or []]
        if targets:   # what it was proposed to explain, in a few words
            more = len(targets) - PROPOSED_SHOWN
            self.proposed = set_role(QLabel("Proposed for: " + ", ".join(targets[:PROPOSED_SHOWN])
                                            + (f" and {more} more" if more > 0 else "")), "caption")
            self.proposed.setToolTip("\n".join(targets))
            self.proposed.setWordWrap(True)
            column.addWidget(self.proposed)
        if new_elements:
            # In one experiment eight suggestions held bromine, which no compound of the scheme did.
            self.elements = set_role(QLabel(f"Contains {listed_words(new_elements)}, which nothing in the scheme contains."), "caption")
            self.elements.setWordWrap(True)
            column.addWidget(self.elements)
        # "Ask where this came from": how a proposed structure could form, asked of the consultation once and kept.
        self.ask = None
        if forms_here(row):
            if asking:
                # When "ask where this came from" is clicked, the throbber shows again.
                from .throbber import Throbber
                self.throbber = Throbber(still=still)
                self.throbber.setAccessibleName("The consultation is being asked how it could form")
                self.throbber.show_stage("Asking how it could form…")
                self.formation = self._links('<a href="stop asking">Stop</a>', "One request; the answer is kept with the experiment.")
                self.formation.setAlignment(Qt.AlignmentFlag.AlignHCenter)
                column.insertWidget(1, self.throbber)    # straight under the name, where it is seen without scrolling
                column.insertWidget(2, self.formation)
            elif formation:
                self.formation = QLabel("\n".join(formation_lines(formation, names)))
                self.formation.setWordWrap(True)
                self.formation.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                column.addWidget(self.formation)
            if not asking and (not formation or formation.get("status") in ("failed", "timed out", "cancelled", "cut off")):
                self.ask = AskButton("Ask again" if formation else "Ask where this came from")
                self.ask.pointed.connect(self._want_estimate)
                self.set_estimate(estimate)
                self.ask.clicked.connect(lambda: self.asked.emit("where from"))
                column.addWidget(self.ask, 0, Qt.AlignmentFlag.AlignLeft)

        if (result or {}).get("state", "not_checked") == "not_checked" and (not kept or (result or {}).get("stale")):
            # A suggestion is compared with the spectra only once it is kept, and a structure kept or added since the
            # analysis at the next one: say so, lest "Not checked" read as a result.
            self.unchecked = set_role(QLabel("Keep it, then Analyze, to have it compared with the spectra." if not kept else
                                             "Analyze to include it: it has not been compared with the spectra yet."), "muted")
            self.unchecked.setWordWrap(True)
            column.addWidget(self.unchecked)

        mine = sum(item["by"] == "chemist" for item in rows)
        # An assignment is recorded and shown and moves no result, so the count of signals the
        # chemist assigned stands beside the app's word and never in place of it.
        told = sum(item["by"] == assignments.ANALYSIS for item in rows)
        counts = [f"{count} signal{'' if count == 1 else 's'} {who}" for count, who in
                  ((mine, "assigned by you"), (told, "assigned by the analysis"), (len(rows) - mine - told, "matched by the app")) if count]
        if counts:
            self.summary = set_role(QLabel(", ".join(counts)), "caption")
            self.summary.setWordWrap(True)
            column.addWidget(self.summary)
        for item in sorted(rows, key=lambda item: (item["by"] != "chemist", item["atom_ids"])):
            atoms = atoms_text(row, item["atom_ids"], item.get("isotopes") or ()) if item["atom_ids"] or item["by"] != assignments.ANALYSIS else ""
            if item["by"] == assignments.ANALYSIS:   # its words, after the atoms where it numbered them
                atoms = ", ".join(part for part in (atoms, item.get("said")) if part) or "Signal"
            line = AssignmentRow(item, atoms, colour, shown=item["id"] == shown)
            self.assignment_rows.append(line)
            column.addWidget(line)

        # A small button to ask a question about this compound; the question opens in the pane "Ask the LLM". On a
        # line of its own: beside Role and Remove it widened the row past the bank's least width (wider fonts cut it)
        self.question = set_role(QPushButton("Ask a question"), "secondary")
        self.question.setToolTip("Ask the LLM about this compound: why it is this one, which signals show it, how it formed")
        self.question.clicked.connect(lambda: self.asked.emit("question"))
        column.addWidget(self.question, 0, Qt.AlignmentFlag.AlignLeft)
        # A compound that is Found or Likely has a button in its details that shows its assignments in the form of
        # a paper's Supporting Information.
        self.si = None
        if (result or {}).get("word") in STARTS_SHOWN:
            self.si = set_role(QPushButton("SI assignments"), "secondary")
            self.si.setToolTip("Its assignments as a Supporting Information listing, to copy: shift, pattern, J and hydrogens, highest shift first.")
            self.si.clicked.connect(lambda: self.asked.emit("si"))
            column.addWidget(self.si, 0, Qt.AlignmentFlag.AlignLeft)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        if row.get("listed", True):   # a suggestion that waits has no place in the scheme yet
            # The one place a chemist corrects what the scheme made of a structure.
            self.role = set_role(QPushButton("Role"), "ghost")
            self.role.setToolTip("Say what this structure is in the reaction: the scheme's reading can be wrong.")
            menu = QMenu(self.role)
            for value, text in ROLES:
                action = menu.addAction(text)
                action.setCheckable(True)
                action.setChecked(("Standard" if internal else ROLE_TEXT.get(row["role"], "None")) == text)
                action.triggered.connect(lambda _=False, value=value: self.role_chosen.emit(row["id"], value))
                self.role_actions[value] = action
            self.role.setMenu(menu)
            actions.addWidget(self.role)
        actions.addStretch()
        if not kept:
            self.dismiss = set_role(QPushButton("Dismiss"), "ghost")
            self.dismiss.setToolTip("Take it off the list.")
            self.keep = QPushButton("Keep")
            self.keep.setToolTip("Make this one of your structures.")
            actions.addWidget(self.dismiss)
            actions.addWidget(self.keep)
        else:
            self.remove = set_role(QPushButton("Remove structure"), "ghost")
            self.remove.setToolTip("Take this structure off the list.")
            actions.addWidget(self.remove)
        column.addLayout(actions)
        column.addStretch()
        layout.addLayout(column, 1)

    def mousePressEvent(self, event):
        """A click on the open card closes it. Its controls take their own clicks (buttons, links,
        the Keep links, the Role menu, an assignment's line) and never reach here; a click anywhere on the drawing,
        atom or not, is kept for assigning and does not close it either."""
        child = self.childAt(event.position().toPoint())
        on_drawing = child is not None and (child is self.frame or self.frame.isAncestorOf(child))
        if event.button() == Qt.MouseButton.LeftButton and not on_drawing:
            self.collapse.emit()
        else:
            super().mousePressEvent(event)

    def show_table(self, table: dict | None):
        lines = []
        for item in (table or {}).get("by") or ():
            detail_html, _ = signal_links.linkify_signals(item["detail"])
            lines.append(f"<b>{escape(item['technique'])}</b> {SAYS[item['says']]}: {detail_html}")
        text = "<br>".join(lines)
        if text != self.table.text():
            self.table.setText(text)
        self.table.setVisible(bool(text))

    def _want_estimate(self):
        if self.estimate is None and not self._estimate_wanted:   # asked once; the answer comes through set_estimate
            self._estimate_wanted = True
            self.estimate_wanted.emit()

    def set_estimate(self, estimate: dict | None):
        """Say on "Ask where this came from" what asking would cost; the bank works it out on a worker and brings it."""
        self.estimate = estimate
        if self.ask is not None:   # a cost estimate for every call to the model.
            self.ask.setToolTip(f"Asks the consultation once: one request to your LLM provider under your key, {estimate['words']}. "
                                + estimate["basis"] if self.route == "key" and estimate else ASK_TIPS[self.route])

    def _links(self, text: str, tip: str) -> QLabel:
        """One line with links in it; a click says which through ``asked``."""
        label = set_role(QLabel(text), "caption")
        label.setWordWrap(True)
        label.setToolTip(tip)
        label.linkActivated.connect(self.asked.emit)
        return label


def _molecule(row: dict) -> dict:
    """A ``structures()`` row as the assignment functions read a molecule: its molblock and one id per atom."""
    return {"molblock": row["molblock"], "atom_ids": list(range(len(depict(row["molblock"])[1])))}


def reference_choices(structures: list[dict], chosen: str | None, internal: str | None = None) -> list[tuple[str, list[dict]]]:
    """The compounds the amounts can be relative to, as the menu lists them: ``[(heading, rows)]``. The starting
    materials and reagents come first (a chemist thinks of the limiting reagent), then what the analysis found,
    then the internal standard (``internal``, its id) when one is set; a compound chosen before that is in none of
    these keeps a place. Each compound is listed once: the standard under its own heading, even when the scheme
    also has it among the reagents."""
    listed = [row for row in structures if is_kept(row) and row.get("listed", True)]
    standard = [row for row in listed if internal and row["id"] == internal]
    taken = {row["id"] for row in standard}

    def group(rows):
        rows = [row for row in rows if row["id"] not in taken]
        taken.update(row["id"] for row in rows)
        return rows

    groups = [("Starting materials and reagents", group([row for row in listed if row["role"] in ("reactant", "starting material", "reagent")])),
              (WORDS["found"], group(sorted((row for row in listed if (row.get("result") or {}).get("state") == "found"), key=order_key))),
              ("Internal standard", standard),
              ("Chosen before", group([row for row in listed if row["id"] == chosen]))]
    return [(heading, rows) for heading, rows in groups if rows]


class RelativeTo(QPushButton):
    """The compound the amounts are relative to, as a button with a menu of the compounds that can be the
    reference; ``CAPTION`` is the label that stands before it. Choosing one has every ratio measured again
    (``session.set_ratio_standard``). It keeps itself current from the session, so the bank's header and the
    report's scheme strip can each hold one.

    The button says the compound's name alone, so that its usual words fit the narrowest bank whole
    (``least_width``); a name too long for the room it has is shortened with an ellipsis and is whole in the tooltip.
    """

    chosen = Signal()   # the chemist chose a reference here (the window shows the scheme the choice was made on)

    CAPTION = "Amounts relative to"
    NONE = "the largest compound"   # what it says until the chemist chooses

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.actions_by_id = {}
        self.named = ""   # the compound's name as the button would say it with room for all of it
        set_role(self, "ghost")
        # A button's own policy makes a layout take its size hint (the whole name) as the least it can be given,
        # and the layout then squeezes its neighbours instead. This one may be given less, and shortens the name.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Compound the amounts are relative to")
        self.choices = QMenu(self)   # built once; its entries are replaced when the session changes
        self.setMenu(self.choices)
        self.soon = QTimer(self)
        self.soon.setSingleShot(True)
        self.soon.setInterval(0)
        self.soon.timeout.connect(self.fill)
        session.changed.connect(self._changed)
        self.fill()

    def _changed(self, kind):
        if kind in ("structures", "results", "settings"):
            self.soon.start()

    def fill(self):
        session = self.session
        structures = session.structures()
        standard = session.ratio_standard()
        chosen = next((row for row in structures if row["id"] == standard.get("id")), None)
        told = None if chosen else next((row for row in structures if row["id"] == standard.get("analysis_id")), None)
        replied = None if chosen or told else next((row for row in structures if row["id"] == standard.get("reply_id")), None)
        # an Analysis's amounts are per the compound it set to 1; a Quick analysis's too, where the table's unit would drop them
        name = chosen["name"] if chosen else told["name"] if told else replied["name"] if replied else self.NONE
        if name != self.named:   # the same compound asks for no new layout: nothing in the header repaints
            self.named = name
            self.fit()
            self.updateGeometry()   # the room it asks for is the whole name's
        self.setToolTip((f"The amounts are relative to {name}. " if chosen else
                         f"The amounts are the full analysis's, relative to {name}, the compound it set to 1. " if told else
                         f"The amounts are relative to {name}, the compound the Quick analysis's amounts are per mole of. " if replied else
                         "Until you choose, each timepoint's amounts are relative to its own largest compound, and "
                         "timepoints cannot be compared. ")
                        + "Choose the compound the amounts are relative to, for example the limiting reagent.")
        self.choices.clear()
        self.actions_by_id = {}
        for heading, rows in reference_choices(structures, standard.get("id"), session.internal_standard_id()):
            self.choices.addSeparator()
            self.choices.addAction(heading).setEnabled(False)
            for row in rows:
                steady = row["id"] == standard.get("suggested_id")
                action = self.choices.addAction(row["name"] + ("  (steady between timepoints)" if steady else ""))
                action.setCheckable(True)
                action.setChecked(chosen is not None and row["id"] == chosen["id"])
                action.triggered.connect(lambda _=False, candidate_id=row["id"]: session.set_ratio_standard(candidate_id))
                action.triggered.connect(lambda _=False: self.chosen.emit())
                self.actions_by_id[row["id"]] = action
        self.choices.addSeparator()
        action = self.choices.addAction("The largest compound of each timepoint")
        action.setCheckable(True)
        action.setChecked(chosen is None)
        action.triggered.connect(lambda _=False: session.set_ratio_standard(None))
        action.triggered.connect(lambda _=False: self.chosen.emit())
        self.actions_by_id[""] = action

    SLACK = 4   # px beyond what the style asks, so that rounding in another font never cuts the last letter

    def _words(self, text: str) -> int:
        """The width of words as a push button measures them."""
        return self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, text).width()

    def _around(self) -> int:
        """The width the button needs beside its words (padding, frame, the menu's arrow), asked of the style as the
        button itself asks it, with words long enough that the style's least button width plays no part."""
        option = QStyleOptionButton()
        self.initStyleOption(option)
        probe = "M" * 24
        option.text = probe
        words = QSize(self._words(probe) + self.style().pixelMetric(QStyle.PixelMetric.PM_MenuButtonIndicator, option, self),
                      self.fontMetrics().height())
        whole = self.style().sizeFromContents(QStyle.ContentsType.CT_PushButton, option, words, self)
        return whole.width() - self._words(probe) + self.SLACK

    def fit(self):
        """Say the compound's name, or as much of a long one as the button's width holds."""
        room = max(self.width() - self._around(), 0)
        self.setText(self.named if self._words(self.named) <= room else
                     self.fontMetrics().elidedText(self.named, Qt.TextElideMode.ElideRight, room))

    def sizeHint(self):
        """The size with the whole name, so that a layout gives the room for it where there is room."""
        return QSize(self._around() + self._words(self.named), super().sizeHint().height())

    def minimumSizeHint(self):
        """It can be given less than the whole name needs and then shortens the name; never less than an ellipsis
        (a button's own answer would be ``sizeHint``, and a layout would squeeze its neighbours instead)."""
        return QSize(self._around() + self._words("…"), super().sizeHint().height())

    def least_width(self) -> int:
        """The width at which its usual words, before the chemist has chosen, are whole."""
        return self._around() + self._words(self.NONE)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class Claim(QFrame):
    """One of several structures that share the selected peak: a small drawing with the peak's atoms lit, and its
    name. A click opens it in full."""

    clicked = Signal(str)

    def __init__(self, row: dict, atoms, index: int, selected: bool, parent=None):
        super().__init__(parent)
        self.row = row
        set_role(self, "card", selected="true" if selected else "false", suggested="false" if is_kept(row) else "true")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(116)
        self.setAccessibleName(f"Open {row['name']}")
        self.setToolTip(f"{row['name']}: this peak is assigned or matched to the atoms marked. Click to open it.")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(1)
        self.view = MoleculeView(row["molblock"], colour=marker(index).line, bond=BOND_SMALL, widest=104, tallest=80)
        self.view.show_atoms(lit=atoms)
        layout.addWidget(self.view)
        line = QHBoxLayout()
        line.setSpacing(4)
        sign = QLabel()
        sign.setPixmap(marker_pixmap(index, size=11, ratio=self.devicePixelRatioF()))
        line.addWidget(sign)
        self.name = set_role(Elided(row["name"] or row["smiles"]), "caption")
        line.addWidget(self.name, 1)
        layout.addLayout(line)

    def mousePressEvent(self, event):
        self.clicked.emit(self.row["id"])


class _Estimates(QObject):
    """What asking where a structure came from would cost, worked out on one worker thread through a connection of
    its own to the experiment: the question picks peaks and reads the amounts, and on the window's thread that held
    each opening of a structure's details, up to 18 s while an analysis process was writing to the experiment. The
    answer comes back to the window's thread as ``ready(folder, candidate id, estimate or None)``."""
    ready = Signal(str, str, object)

    def __init__(self):
        super().__init__()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="ask-estimate")

    def request(self, folder: str, candidate_id: str, smiles: str):
        def work():
            from ...store import Store
            from . import consult_widgets
            try:
                if not (Path(folder) / "analysis.sqlite").is_file():   # Store would make the folder: never an experiment gone
                    raise FileNotFoundError(folder)
                with Store(folder) as store:
                    found = consult_widgets.explain_estimate(store, candidate_id, smiles=smiles)
            except Exception:   # an estimate that cannot be made leaves the plain tooltip; asking still works
                found = None
            self.ready.emit(folder, candidate_id, found)
        self._pool.submit(work)


_estimates = None


def estimates() -> _Estimates:
    global _estimates
    if _estimates is None:
        _estimates = _Estimates()
    return _estimates


class _Relay(QObject):
    """Hands a call made on a worker thread to the window's thread. One for the program, never destroyed, so a worker
    can emit on it whatever was closed meanwhile."""
    call = Signal(object)

    def run(self, call):
        call()


_relayed = None


def _relay() -> _Relay:
    """The relay, made on the window's thread at first use."""
    global _relayed
    if _relayed is None:
        _relayed = _Relay()
        _relayed.call.connect(_relayed.run)
    return _relayed


class StructureBank(QWidget):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.cards = {}                 # candidate id -> Tile, of the tiles that are shown
        self.details = None             # the Details of the selected structure
        self.picked = ("", [])          # the structure and atoms of an assignment being made
        self.peak = ("", None)          # the spectrum and peak selected in a viewer
        self.said = ""                  # why the last attempt failed, shown until the next change
        self.made = ("", "")            # the id and the sentence of the assignment just made, for Undo
        self.looked = ""                # the assignment whose line was clicked to see its peak in the spectrum
        self.claims = []                # the structures the selected peak is assigned or matched to, the one to open first
        self.rows, self.markers = {}, {}   # candidate id -> its row and its marker's number, as last read
        self.asking = {}                # candidate id -> the consultation that is being asked how it could form
        self.filter = ""                # a result state or "likely": only those tiles are shown
        set_role(self, "panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumHeight(150)
        self.setAccessibleName("Structure bank")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(4)

        # The window's scheme switch, More, Add; under them the counts, then what is shown and what is out of view.
        # No heading of its own: the panel's title bar says "Structures".
        self.top = QGridLayout()
        self.top.setHorizontalSpacing(8)
        self.top.setVerticalSpacing(2)
        self.top.setColumnStretch(2, 1)
        self.counts = QWidget()   # the line of counts; each is a filter
        self.counts.setAccessibleName("Counts by result; click one to show only those")
        FlowLayout(self.counts)   # small chips with short words: one row down to about 480 px
        self.top.addWidget(self.counts, 1, 0, 1, 5)
        # One place in plain view to choose the compound the relative amounts are compared to.
        # The label is a caption before the button and the button says the compound alone, so that no text is
        # cut off (one button with both cut "the largest compound" at 200 %).
        self.relative_caption = set_role(QLabel(RelativeTo.CAPTION), "caption")
        self.relative = RelativeTo(session)
        self.relative_row = QHBoxLayout()
        self.relative_row.setSpacing(8)
        self.relative_row.addWidget(self.relative_caption)
        self.relative_row.addWidget(self.relative)
        self.relative_row.addStretch()
        self.top.addLayout(self.relative_row, 3, 0, 1, 5)
        self.more = set_role(QPushButton("More"), "ghost")
        self.more.setToolTip("The internal standard, and the compounds measured before.")
        # Built once and kept: the menu, the picker of internal standards and its entries, ticked when the menu opens.
        self.more_menu = QMenu(self.more)
        self.standards = self.more_menu.addMenu("Internal standard")
        self.standard_actions = {}
        for name in ["", *(item["name"] for item in session.internal_standards())]:
            action = self.standards.addAction(name or "None")
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, name=name: self.session.set_internal_standard(name))
            self.standard_actions[name] = action
        self.kept_action = self.more_menu.addAction("Compounds measured before…")
        self.kept_action.triggered.connect(self.open_kept)
        # Was "Dismiss all" on the Suggested heading; the list has sections by word now, so it lives here.
        self.dismiss_action = self.more_menu.addAction("Dismiss all suggestions…")
        self.dismiss_action.setToolTip("Take every suggested structure that you have not kept off the list.")
        self.dismiss_action.triggered.connect(
            lambda: self._dismiss_all([row["id"] for row in self.rows.values() if not is_kept(row)]))
        self.more_menu.aboutToShow.connect(self._tick_standard)
        self.more.setMenu(self.more_menu)
        self.top.addWidget(self.more, 0, 3, Qt.AlignmentFlag.AlignVCenter)
        self.add = set_role(QPushButton("Add"), "ghost")
        self.add.setToolTip(f"Draw a structure, type SMILES or paste from ChemDraw ({shortcut_words(QKeySequence.StandardKey.Paste)}).")
        self.add.setAccessibleName("Add a structure")
        self.add.clicked.connect(lambda: self.open_editor())
        self.top.addWidget(self.add, 0, 4, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(self.top)

        self.bar = Callout("", "subject")
        self.bar.layout().setContentsMargins(10, 5, 10, 5)
        self.assign_button = QPushButton("Assign")
        self.assign_button.clicked.connect(self.assign)
        self.undo_button = set_role(QPushButton("Undo"), "ghost")
        self.undo_button.clicked.connect(self.undo)
        self.clear_button = set_role(QPushButton("Clear"), "ghost")
        self.clear_button.clicked.connect(self.clear)
        line = self.bar.layout()
        line.setDirection(QBoxLayout.Direction.LeftToRight)
        for button in (self.clear_button, self.undo_button, self.assign_button):
            line.addWidget(button)
        line.setStretch(0, 1)   # the sentence takes the width; the buttons their own
        layout.addWidget(self.bar)
        self.shared = QWidget()   # the structures that share the selected peak, each small; hidden with fewer than two
        self.shared.setAccessibleName("Structures that share the selected peak")
        FlowLayout(self.shared, gap=4)
        self.shared.hide()
        layout.addWidget(self.shared)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        # The list's widget is made once and kept: a refresh moves, adds and removes rows inside it, so the scroll
        # position stays and nothing is torn down that did not change.
        self.body = set_role(QWidget(), "panel")
        self.flow = FlowLayout(self.body, gap=4, one_column=True)
        self.flow.setContentsMargins(0, 0, 6, 0)
        self.scroll.setWidget(self.body)
        self.keys = {}          # widget -> what it was made from, so that an unchanged one is kept
        self.spare = {}         # key -> a row taken out of the list by a filter or a fold: hidden, kept for its return
        self.details_key = None
        self.chips = {}         # result state or "likely" -> its count's chip
        self.reveal = ""        # a structure to bring into view after the next refresh
        self.told = ("", "")    # what Keep did, and the structure selected when it was said: shown until that changes
        self.opened = set()     # the keys of the folded groups the chemist opened
        self.folds = {}         # fold key -> the ids of its rows, as last shown
        self.followed = ""      # the structure opened at the last refresh: a newly opened one opens its fold
        layout.addWidget(self.scroll, 1)

        for keys, slot in ((QKeySequence(Qt.Key.Key_Return), self.assign), (QKeySequence(Qt.Key.Key_Escape), self.escape),
                           (QKeySequence.StandardKey.Paste, self.paste)):
            shortcut = QShortcut(keys, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

        self.soon = QTimer(self)   # one rebuild for the several kinds a single write announces
        self.soon.setSingleShot(True)
        self.soon.setInterval(0)
        self.soon.timeout.connect(self.refresh)
        self.reselecting = QTimer(self)   # a selection: the details and two rows' marks change in place (``_reselect``)
        self.reselecting.setSingleShot(True)
        self.reselecting.setInterval(0)
        self.reselecting.timeout.connect(self._reselect)
        self.to_asking = QTimer(self)   # once the details are laid out: scroll them to the throbber and its Stop
        self.to_asking.setSingleShot(True)
        self.to_asking.setInterval(0)
        self.to_asking.timeout.connect(self._show_asking)
        self.fading = QTimer(self)   # what waits for a row to fade out: run once the fade is over
        self.fading.setSingleShot(True)
        self.fading.timeout.connect(self._faded)
        self.after_fade = []
        self.poll = QTimer(self)   # while a consultation is being asked how a structure forms
        self.poll.setInterval(300)
        self.poll.timeout.connect(self._collect)
        asking = self.asking
        self.destroyed.connect(lambda: [handle.cancel() for handle in asking.values()])   # no request outlives the bank
        session.changed.connect(self._changed)
        session.facts_changed.connect(self._facts_changed)
        session.spectrum_selected.connect(self._spectrum_selected)   # a method, so it is disconnected with the bank
        session.structure_selected.connect(self._structure_selected)
        session.atoms_highlighted.connect(self._atoms_highlighted)
        session.peak_selected.connect(self._peak_selected)
        session.selection_cleared.connect(self.clear)   # Esc in a viewer also drops the atoms picked for an assignment
        estimates().ready.connect(self._estimated)
        self.refresh()
        self.setMinimumWidth(self._narrowest())

    def _narrowest(self) -> int:
        """The least width at which no word of the bank is cut off, worked out once from the font: the widest of
        the top row, the reference control with
        its usual words, and a row with every part a row can have beside the list's scroll bar. The frame never
        makes the bank narrower."""
        gap = self.top.horizontalSpacing()
        beside = (self.more, self.add)
        heading = sum(widget.sizeHint().width() for widget in beside) + (len(beside) - 1) * gap
        fullest = Tile({"id": "", "name": "", "smiles": "", "molblock": "", "origin": "suggested", "shown": False,
                        "result": {"word": max(WORDS.values(), key=len), "ratio": 0.0}}, [], selected=False, kept=False)
        row = fullest.sizeHint().width() + INDENT + 6 + self.scroll.verticalScrollBar().sizeHint().width()
        fullest.deleteLater()
        reference = self.relative_caption.sizeHint().width() + self.relative_row.spacing() + self.relative.least_width()
        margins = self.layout().contentsMargins()
        return max(heading, reference, row) + margins.left() + margins.right()

    def showEvent(self, event):
        super().showEvent(event)
        # The drawing canvas's page is started once the window has settled, so that Add opens on a canvas that is ready.
        # Qt's browser part started with the program (``structure_editor.start_browser``); the page's loading still
        # takes the processor, which on two slow cores held an experiment's opening 5 s more when it started at
        # launch, so it waits for the window thread to be idle: a fixed delay alone fired in the middle of the
        # viewers' first draw (one 5.9 s stall holding both was measured). The timer is the bank's own: closed
        # before it fires, nothing is started.
        if not hasattr(self, "warm"):
            self.warm = QTimer(self)
            self.warm.setSingleShot(True)
            self.warm.timeout.connect(self._warm_when_idle)
            self.quiet = 0          # probes in a row that came on time
            self.warm.start(1500)

    WARM_PROBE_MS = 250   # how often the window thread is checked before the canvas is started
    WARM_QUIET = 3        # probes in a row, each under WARM_LATE_MS late, that make the thread idle
    WARM_LATE_MS = 40

    def _warm_when_idle(self):
        """Start the canvas once the window thread has been idle for a while: each probe is a timer, and a timer
        that comes late means the thread was busy (drawing, reading) when it was due."""
        now = time.monotonic()
        probed = getattr(self, "probed", None)
        on_time = probed is not None and (now - probed) * 1000 - self.WARM_PROBE_MS < self.WARM_LATE_MS
        self.quiet = self.quiet + 1 if on_time else 0
        if self.quiet >= self.WARM_QUIET and self.window().isVisible():
            from .structure_editor import preload
            preload()
            return
        self.probed = now
        self.warm.start(self.WARM_PROBE_MS)

    # ---- reading the session ----------------------------------------------------------------------------------

    SPARE_DETAILS = 8   # the details of the structures opened last, kept hidden to be shown again at once

    def _keep(self, key, widget):
        """Keep a row or details taken out of the list, hidden; the oldest details beyond ``SPARE_DETAILS`` go."""
        widget.hide()
        self.spare[key] = widget
        kept = [other for other in self.spare if other[0] == "details"]
        for other in kept[:-self.SPARE_DETAILS]:
            self.spare.pop(other).deleteLater()   # hidden, so handling no click

    def _drop_spare(self):
        """Rows kept for a filter's return are of the list as it was: a change of what a row shows drops them."""
        for widget in self.spare.values():
            widget.setParent(None)
            widget.deleteLater()
        self.spare = {}

    def _changed(self, kind):
        if kind in ("structures", "results", "assignments"):
            self._drop_spare()
        if kind == "shown structures":   # a tick changes no row: only the boxes follow
            self._follow_ticks()
        elif kind == "evidence":   # a compound's evidence table was read: only the details show it
            if not self.soon.isActive():
                self.reselecting.start()
        elif kind in ("structures", "results", "assignments", "spectra") or (
                kind == "next steps" and any(key != "no evidence" for key in self.folds)):   # a group's row says what would split it
            self.soon.start()

    def _follow_known(self):
        """Each row's symbol says whether PubChem knows its compound; no row is made again for it."""
        for tile in self.cards.values():
            tile.show_known(self.session.known(tile.row["smiles"]))

    def _facts_changed(self):
        """What is reported or known of a compound changed: the symbols follow, and the open details are made again."""
        self._follow_known()
        if not self.soon.isActive():
            self.reselecting.start()

    def _report(self, selected):
        """The chemist pastes, edits or removes the data reported for the selected compound."""
        from .structure_library import ReportedDialog
        row = next((row for row in self.session.structures() if row["id"] == selected), None)
        if row is None:
            return
        dialog = ReportedDialog(row["name"] or row["smiles"], self.session.reported(selected), self.window())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            text, source = dialog.entry()
            self.told = (selected, "Kept. The LLM reads it in the next Quick analysis or Full analysis." if text else "The reported data were removed.")
            self.session.set_reported(selected, text, source)

    def _follow_ticks(self):
        """Each row's box says whether its compound is on the spectra, ticked here or by the line above the rows."""
        shown = {row["id"]: bool(row.get("shown")) for row in self.session.structures()}
        for candidate_id, tile in self.cards.items():
            if candidate_id in shown:
                self.rows[candidate_id] = dict(self.rows.get(candidate_id) or {}, shown=shown[candidate_id])
                tile.row = dict(tile.row, shown=shown[candidate_id])
                if tile.tick.isChecked() != shown[candidate_id]:
                    tile.tick.blockSignals(True)
                    tile.tick.setChecked(shown[candidate_id])
                    tile.tick.blockSignals(False)

    def _spectrum_selected(self, experiment_id):
        self.soon.start()   # assignments and the atoms that can be picked belong to the selected spectrum

    def _isotopes(self, experiment_id) -> list[str]:
        """The nuclei of a spectrum, [] for an LC-MS run or no spectrum. Read once while the store is unchanged: listing
        the experiments decodes every record and the LC-MS settings, twice per click."""
        def read():
            return {item["id"]: list(item.get("isotopes") or []) for item in self.session.experiments()}
        return list(self.session.store.memo("structure bank: isotopes", read).get(experiment_id, []))

    def refresh(self):
        """Build the counts, the tiles and the details again from the session, keeping what is picked and the scroll."""
        from ... import consult
        self.soon.stop()
        self.reselecting.stop()
        session = self.session
        spectrum = session.selected_spectrum()
        selected = session.selected_structure()
        isotopes = self._isotopes(spectrum)
        structures = session.structures()
        held = {row["id"] for row in structures}
        if self.picked[0] not in held:
            self.picked = ("", [])
        assigned = {}
        for item in session.assignments(experiment_id=spectrum) if spectrum else []:
            assigned.setdefault(item["candidate_id"], []).append(item)
        names = [row["name"] for row in structures]
        markers = {row["id"]: marker_index(row, place) for place, row in enumerate(structures)}
        self.rows, self.markers = {row["id"]: row for row in structures}, markers
        standard = session.ratio_standard()
        internal = session.internal_standard_id()

        # Analyzed from LC-MS alone: the states hold the words about masses, and the chips say those words.
        by_mass = any((row.get("result") or {}).get("lcms_only") for row in structures)   # nothing can be found from a mass
        words = dict(MASS_CHIPS if by_mass else dict(WORDS, not_checked=UNCHECKED), likely="Likely", none=NOT_ANALYZED)

        def said(state):
            return words.get(state, WORDS.get(state, state))
        # States that share a word (tentative and apart are both Possibly) make one chip, one filter and one section,
        # the first's. "Likely" is Claude's word for a tentative structure: a chip and a section of its own.
        chip_of = {state: next(other for other in ORDER if said(other) == said(state)) for state in ORDER}

        def key_of(row):
            result = row.get("result") or {}
            if not result or result.get("compared") is False:   # listed after the analysis: not analyzed yet
                return "none"
            return "likely" if result.get("word") == "Likely" else chip_of.get(result.get("state"), result.get("state"))

        # The verdict words (found, likely, possibly, not found) belong together as one set, and labels of another
        # kind among them (suggested, not checked, from NMR) would confuse: the line of
        # counts is the verdict set alone, one per word the list has, each a filter. Not checked is outside the set and
        # has no count (its section stands last); from LC-MS alone "mass not seen" is the run's reading and keeps one.
        keys = ("found", "likely", *ORDER[1:])
        tally = {key: sum(key_of(row) == key for row in structures) if by_mass or key != "not_checked" else 0 for key in keys}
        if not tally.get(self.filter):
            self.filter = ""
        self.dismiss_action.setEnabled(any(not is_kept(row) for row in structures))
        self.setUpdatesEnabled(False)   # everything below is painted once, when it is all done
        # The counts: a chip keeps its place and changes its words; only one that appears or goes is made or removed.
        flow = self.counts.layout()
        while flow.count():
            flow.takeAt(0)
        for key in keys:
            chip = self.chips.get(key)
            if not tally[key]:
                if chip is not None:   # it may be handling the click that led here
                    chip.hide()
                    chip.setParent(None)
                    chip.deleteLater()
                    del self.chips[key]
                continue
            if chip is None:
                chip = self.chips[key] = set_role(QPushButton(), "chip")
                chip.setProperty("size", "small")
                chip.setCheckable(True)
                chip.setToolTip("Left off the list; click to see them, and again to hide them." if key == "not_found"
                                else "Show only these; click again to show all.")
                chip.clicked.connect(lambda _=False, key=key: self._filter(key))
            chip.setText(f"{tally[key]} {said(key).lower()}")
            chip.setChecked(self.filter == key)
            flow.addWidget(chip)
            chip.show()
        self.counts.updateGeometry()

        def shown(row):
            state = (row.get("result") or {}).get("state")
            if state == "not_found" and self.filter != "not_found":
                return False   # structures that are "not found" do not appear
            return not self.filter or self.filter == key_of(row)

        # One list in sections by word, Found first, then Likely, Possibly and the rest; each row says
        # its role in a tag. Before any analysis there is one section, "Not analyzed yet". Solvents and impurities
        # come after the words, and what could not be checked last of all.
        groups = {said(key): [] for key in (*keys, "none")}
        groups[ASIDE] = []
        if not by_mass:
            groups[UNCHECKED] = groups.pop(UNCHECKED)
        for row in structures:
            groups[ASIDE if set_aside(row) and row["id"] != internal and row["id"] != standard.get("id") else said(key_of(row))].append(row)

        # The rows, in order. A widget whose inputs are those it was made from is kept as it is (``self.keys``); the
        # others are made anew. Nothing kept is torn down, so nothing kept flashes.
        old = {key: widget for widget, key in self.keys.items()}
        wanted = []

        def place(key, make):
            widget = old.pop(key, None) or self.spare.pop(key, None) or make()
            wanted.append((widget, key))
            return widget

        # A suggestion holding an element nothing in the flask is known to contain is less likely than the
        # others: in its group it comes after them, with its element line, and is not dropped.
        said = consult.said(session.store)

        odd = {}   # once per row and refresh: each asks the store whether it changed (273 asks, 0.2 s on a large crude)

        def strange(row):
            if row["id"] not in odd:
                flagged = (said.get(row["id"]) or {}).get("new_elements")
                odd[row["id"]] = bool(flagged if flagged is not None else consult.new_elements(session.store, row["smiles"]))
            return odd[row["id"]]

        # The details of the selected structure, made again only when what they show has changed. They stand in the
        # list straight under their structure's row, as a folder opens, and scroll
        # with the rows.
        row, inputs = self._details_inputs(selected, structures, assigned.get(selected, []), isotopes)
        details_key = self._details_key(inputs)
        made = []

        def make_details():
            made.append(self._make_details(row, inputs))
            return made[-1]

        def add_tile(item, member=False):
            # the chemist's assignments only: a tile shows no other, and the app's differ from spectrum to spectrum
            tile_inputs = dict(rows=[entry["atom_ids"] for entry in assigned.get(item["id"], []) if entry["by"] == "chemist"],
                               kept=is_kept(item), index=markers[item["id"]],
                               formula=formula(item["molblock"]) if names.count(item["name"]) > 1 else "",
                               standard=standard.get("id") == item["id"], internal=item["id"] == internal)
            # What the row shows, and nothing else: a removal that makes every result stale, or a tick, makes
            # no row again.
            result = item.get("result") or {}
            shows = [item["name"], item.get("number"), item["smiles"], item["molblock"], result.get("word"), result.get("ratio"), role_tag(item), tile_inputs]
            key = ("tile", item["id"], sha256(json.dumps(shows, sort_keys=True, default=str).encode()).hexdigest())
            self.cards[item["id"]] = place(key, lambda: self._tile(item, [entry for entry in assigned.get(item["id"], []) if entry["by"] == "chemist"],
                                                                   tile_inputs))
            self.cards[item["id"]].setProperty("indent", INDENT if member else 0)
            for other in alternatives.get(item["id"], []):   # a proposal that shares its signals: a line under its card
                line = evidence.alternative_line(other)
                place(("alternative", item["id"], other["id"], line), lambda line=line: self._alternative(line))
            if item["id"] == selected:
                self.details = place(details_key, make_details)

        # "Group the look-alikes": compounds the spectra cannot tell apart are one folded row per set
        # of signals they share (in each section, where two or more of a set are), and the model's proposals nothing
        # speaks for one fold at the end of the suggestions. Opening a structure inside a fold opens the fold.
        alternatives = session.alternatives()
        look = session.lookalikes()
        member_of = {identifier: number for number, group in enumerate(look["groups"]) for identifier in group["ids"]}
        idle = set(look["no_evidence"])
        advice = []   # the advice, read once a group's row is shown (on a worker: ``changed("next steps")`` brings it)

        def steps():
            if not advice:
                advice.append(session.next_steps(wait=False))
            return advice[0]

        if selected != self.followed:
            self.followed = selected
            for key, ids in self.folds.items():
                if selected in ids:
                    self.opened.add(key)
        self.folds = {}

        def add_fold(key, text, detail, members, word="", dismissable=None):
            self.folds[key] = [item["id"] for item in members]
            opened = key in self.opened
            inputs = (key, text, detail, [markers[item["id"]] for item in members], opened, word, dismissable)
            place(("fold", *map(str, inputs)), lambda: self._fold(*inputs))
            if opened:
                for item in members:
                    add_tile(item, member=True)

        self.cards, self.headings = {}, {}
        # The consultation's sentence when the data fit another starting material or reagent: over the list.
        differs = consult.advice(session.store)["scheme_differs"] if any(not is_kept(row) for row in structures) else ""
        if differs:
            self.differs = place(("differs", differs), lambda: self._differs(differs))
        for name, members in groups.items():
            rows = sorted((row for row in members if shown(row)), key=lambda row: (not is_kept(row) and strange(row), order_key(row)))
            if not rows:
                continue
            self.headings[name] = place(("heading", name), lambda: self._heading(name))
            self.headings[name].count(len(rows))
            here = {}   # group number -> its members in this section
            for item in rows:
                if item["id"] in member_of and item["id"] not in idle:
                    here.setdefault(member_of[item["id"]], []).append(item)
            done = set()
            for item in rows:
                number = member_of.get(item["id"])
                if item["id"] in idle:
                    continue
                if number is None or len(here[number]) < 2:
                    add_tile(item)
                elif number not in done:   # the group's row stands where its first member would
                    done.add(number)
                    group, members = look["groups"][number], here[number]
                    also = [self.rows[other]["name"] for other in group["ids"] if other not in {entry["id"] for entry in members}]
                    add_fold(f"{group['kind']}:{group['ids'][0]}",
                             group.get("headline") or lookalikes.headline(group["shared"], len(members), also),
                             group.get("reason") or lookalikes.split_text([entry["id"] for entry in members], steps()), members,
                             word=group.get("word") or WORDS["apart"])
            resting = [item for item in rows if item["id"] in idle]
            if resting:
                add_fold("no evidence", f"Considered, no evidence ({len(resting)})",
                         "Proposed by the consultation; none has a signal of its own here, and no observed mass fits them.",
                         resting, dismissable=[item["id"] for item in resting])
        if row is not None and selected not in self.cards:
            # Its row is filtered out or left off (a structure not found, opened from a peak): its details head the list.
            self.details = place(details_key, make_details)
            wanted.insert(0, wanted.pop())
        if row is None:
            self.details = None
        self.details_key = details_key
        if self.details is not None and inputs:
            self.details.show_table(inputs["table"])
        self.relative_caption.setVisible(bool(structures) and not by_mass)   # no ratios from a mass
        self.relative.setVisible(bool(structures) and not by_mass)
        if not structures:
            self.empty = place(("empty",), self._empty)
        while self.flow.count():
            self.flow.takeAt(0)   # the widgets stay; only their order is made again
        for widget, key in wanted:
            self.flow.addWidget(widget)
            widget.show()
        for key, widget in old.items():
            if key[0] == "tile" and key[1] in held or key[0] == "details":   # filtered out, folded or closed: kept
                self._keep(key, widget)
                continue
            widget.hide()   # what is gone or changed; it may be handling the click that led here
            widget.setParent(None)
            widget.deleteLater()

        self.keys = {widget: key for widget, key in wanted}
        for candidate_id, tile in self.cards.items():   # the selection is a mark on the row, not a reason to make it again
            tile.row = self.rows[candidate_id]
            if tile.property("selected") != ("true" if candidate_id == selected else "false"):
                tile.mark(candidate_id == selected)
            if tile.tick.isChecked() != bool(tile.row.get("shown")):   # ticked here or elsewhere: the box follows
                tile.tick.blockSignals(True)
                tile.tick.setChecked(bool(tile.row.get("shown")))
                tile.tick.blockSignals(False)
        self._follow_known()
        self._settle(selected, made)
        self._look_up_known()

    def _look_up_known(self):
        """After the results are on screen: which listed compounds are known (answers come through ``facts_changed``).
        The first time there are results on this computer, the chemist is asked whether PubChem may be."""
        from . import release
        if release.lookups_asked():
            self.session.look_up_known()
        elif any(row["result"] and row["listed"] for row in self.rows.values()):
            release.ask_about_lookups(self.window(), self._answered_about_lookups)

    def _answered_about_lookups(self):
        try:
            if self.isVisible():
                self.session.look_up_known()
        except RuntimeError:   # the bank was closed while the question was open
            pass

    def _settle(self, selected, made):
        """What follows a refresh or a selection: the details' picked atoms, the peak's structures, the sentence, and
        the rows laid out, painted once."""
        if self.details is not None:
            self.details.view.show_atoms(picked=self.picked[1] if self.picked[0] == selected else ())
        if made and hasattr(made[0], "throbber"):
            self.to_asking.start()
        if self.told[1] and self.told[0] != selected:   # what Keep did is said until another structure is opened
            self.told = ("", "")
        self._light_peak()
        self._say()
        # The rows laid out, the list made as tall as they are, what is out of view counted and a newly opened
        # structure brought into view now, inside this one paint: each done on a later turn painted the bank again
        # (a count that resized its label; a scroll after the details had been drawn where they were).
        self.flow.invalidate()
        for _ in range(2):   # a second time when the list's height brought its scroll bar in (or took it away)
            width = self.scroll.viewport().width()
            height = self.flow.heightForWidth(width)
            resized = self.body.size() != QSize(width, height)
            self.body.resize(width, height)   # a new size lays the rows out (QLayout on the resize event)
            if self.scroll.viewport().width() == width:
                break
        if not resized or not self.body.isVisible():   # a hidden list's resize waits; its rows are laid out now
            self.flow.setGeometry(QRect(0, 0, width, height))
        if self.reveal and self.reveal == selected:
            self._bring_into_view(self.reveal)
        elif self.reveal in self.cards:
            self.scroll.ensureWidgetVisible(self.cards[self.reveal], 0, 24)
        self.reveal = ""
        self.setUpdatesEnabled(True)

    def _bring_into_view(self, candidate_id):
        """Scroll so that an opened structure's row and its details are in view; when both do not fit, its row at
        the top and as much of the details as the view holds. Nothing moves when they are in view already."""
        parts = [widget for widget in (self.cards.get(candidate_id), self.details) if widget is not None]
        if not parts:
            return
        margin = 6
        top = min(widget.geometry().top() for widget in parts) - margin
        bottom = max(widget.geometry().bottom() for widget in parts) + margin
        bar, room = self.scroll.verticalScrollBar(), self.scroll.viewport().height()
        if bottom - top > room or top < bar.value():
            bar.setValue(top)
        elif bottom > bar.value() + room:
            bar.setValue(bottom - room)

    def _details_inputs(self, selected, structures, assigned, isotopes):
        """The selected structure's row (with the app's own check before a model's note) and what its details show;
        (None, None) with none selected."""
        from ... import consult
        from . import consult_widgets
        session = self.session
        row = next((row for row in structures if row["id"] == selected), None)
        if row is None:
            return None, None
        if row["origin"] in detailed.ORIGINS:   # what the app's own check makes of it, before the model's reason
            result = row.get("result") or {}
            check = detailed.check_line("" if result.get("stale") else result.get("state", ""))
            row = dict(row, note=f"{check[0].upper()}{check[1:]}. {row.get('note') or ''}".strip())
        twins = sum(item["name"] == row["name"] for item in structures) > 1
        return row, dict(
            row=row, rows=assigned, kept=is_kept(row), formula=formula(row["molblock"]) if twins else "",
            index=self.markers[selected], consulted=consult.said(session.store).get(selected),
            pickable=sorted(assignments.assignable(_molecule(row), isotopes)) if isotopes else (),
            standard=session.ratio_standard(),
            shifts=next((entry for entry in session.kept_compounds() if entry["candidate_id"] == selected), None),
            shown=self.looked, still=motion_off(), internal=selected == session.internal_standard_id(),
            reported=session.reported(selected) if row.get("listed") else None, known=session.known(row["smiles"]),
            table=session.evidence_table(selected, wait=False), **self._formation(row, consult, consult_widgets.mode()))

    @staticmethod
    def _details_key(inputs):
        """What the details are made from, but for the evidence table (``Details.show_table`` fills it in place) and the
        tick, which the details do not show."""
        if not inputs:
            return inputs
        return "details", sha256(json.dumps(dict(inputs, table=None, row=dict(inputs["row"], shown=None)), sort_keys=True, default=str).encode()).hexdigest()

    def _make_details(self, row, inputs):
        selected = row["id"]
        details = Details(**inputs)
        details.estimate_wanted.connect(lambda: self._estimate(row, inputs))
        details.collapse.connect(lambda: self.session.select_structure(""))
        set_role(details, "card", selected="true", suggested="false" if inputs["kept"] else "true")
        details.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        details.setProperty("row", True)   # a row of the list to itself, as wide as the list
        details.view.atom_hovered.connect(lambda atom: self._point(selected, [atom] if atom >= 0 else []))
        details.view.atom_clicked.connect(lambda atom: self._atom_clicked(selected, atom))
        details.role_chosen.connect(self._role_chosen)
        details.asked.connect(self._asked)
        for line in details.assignment_rows:
            line.pointed.connect(lambda atoms: self._point(selected, atoms))
            line.acted.connect(lambda item=line.row: self._row_action(item))
            line.clicked.connect(lambda item=line.row: self._look_at(item))
            line.jumped.connect(lambda item=line.row: self._jump_assignment(item))
            signal_links.install_widget_preview(
                line.jump_link, self.session,
                lambda item=line.row: (item["experiment_id"], item["peak"]),
                color=marker(inputs["index"]).line,
            )
        details.signal_jumped.connect(self._jump_url)
        signal_links.install_preview(details.table, self.session, color=marker(inputs["index"]).line)
        signal_links.install_preview(details.jump_links, self.session, color=marker(inputs["index"]).line)
        if details.keep:
            details.keep.clicked.connect(lambda: self._choose(selected, "keep"))
            details.dismiss.clicked.connect(lambda: self._choose(selected, "dismiss"))
        if details.remove:
            details.remove.clicked.connect(lambda: self._choose(selected, "dismiss"))
        return details

    def _reselect(self):
        """Another structure selected, or none: only the two rows' marks and the details change, in place. Every other
        row, the counts and the list's order stay as they are (a full refresh read and compared them all: 0.1-0.5 s
        on a 48-structure crude). A refresh that is due anyway, or a structure whose row is not in the list (in a
        closed fold, filtered out), takes the full way."""
        selected = self.session.selected_structure()
        if self.soon.isActive() or selected and selected not in self.cards:
            self.refresh()
            return
        self.followed = selected
        spectrum = self.session.selected_spectrum()
        assigned = [item for item in self.session.assignments(experiment_id=spectrum)
                    if item["candidate_id"] == selected] if spectrum and selected else []
        row, inputs = self._details_inputs(selected, self.session.structures(), assigned, self._isotopes(spectrum))
        details_key = self._details_key(inputs)
        self.setUpdatesEnabled(False)
        made = []
        if details_key != self.details_key or self.details is None and row is not None:
            if self.details is not None:
                index = next(i for i, item in enumerate(self.flow.items) if item.widget() is self.details)
                self.flow.takeAt(index)
                self._keep(self.keys.pop(self.details), self.details)
                self.details = None
            if row is not None:
                self.details = self.spare.pop(details_key, None)
                if self.details is None:
                    self.details = self._make_details(row, inputs)
                    made.append(self.details)
                place = next(i for i, item in enumerate(self.flow.items) if item.widget() is self.cards[selected]) + 1
                while place < len(self.flow.items) and self.keys.get(self.flow.items[place].widget(), ("",))[0] == "alternative" \
                        and self.keys[self.flow.items[place].widget()][1] == selected:
                    place += 1   # under the row's lines about the proposals that share its signals
                self.flow.addWidget(self.details)
                self.flow.items.insert(place, self.flow.items.pop())
                self.keys[self.details] = details_key
                self.details.show()
            self.details_key = details_key
        if self.details is not None:
            self.details.show_table(inputs["table"])
        for candidate_id, tile in self.cards.items():
            if tile.property("selected") != ("true" if candidate_id == selected else "false"):
                tile.mark(candidate_id == selected)
        self._settle(selected, made)

    # ---- the widgets of the list ------------------------------------------------------------------------------

    def _tile(self, row, assigned, inputs):
        tile = Tile(row, assigned, selected=row["id"] == self.session.selected_structure(), kept=inputs["kept"], formula=inputs["formula"],
                    index=inputs["index"], standard=inputs["standard"], internal=inputs["internal"])
        tile.clicked.connect(self._tile_clicked)
        tile.ticked.connect(self.session.set_shown)
        tile.chosen.connect(self._choose)
        tile.view.show_atoms(hoverable={atom for item in assigned for atom in item.get("atom_ids") or ()})
        tile.view.atom_hovered.connect(lambda atom, cid=row["id"]: self._point(cid, [atom] if atom >= 0 else []))
        return tile

    def _alternative(self, line):
        label = set_role(QLabel(line), "caption")
        label.setWordWrap(True)
        label.setProperty("row", True)
        label.setProperty("indent", INDENT)
        label.setToolTip("Proposed by the consultation. It has no NMR signal of its own here, so it is no card of its own; "
                         "the compound keeps its word.")
        return label

    def _fold(self, key, text, detail, markers, opened, word, dismissable):
        row = GroupRow(key, text, detail, markers, opened=opened, word=word, dismissable=dismissable)
        row.toggled.connect(self._toggle_fold)
        row.dismiss.connect(self._dismiss_all)
        return row

    def _toggle_fold(self, key):
        """Open a folded group, or fold it again; folding the group of the opened structure closes that structure."""
        if key in self.opened:
            self.opened.discard(key)
            if self.session.selected_structure() in self.folds.get(key, ()):
                self.session.select_structure("")
        else:
            self.opened.add(key)
        self.refresh()

    def _heading(self, name):
        return Heading(name, 0)

    def _differs(self, text):
        # The consultation's sentence when the data fit another starting material or reagent than the one drawn.
        label = set_role(QLabel(text), "muted")
        label.setWordWrap(True)
        label.setProperty("row", True)
        label.setToolTip("Said by the consultation; the analysis did not check it.")
        return label

    def _empty(self):
        label = set_role(QLabel("No structures yet. Structures from your reaction scheme appear here; "
                                "use Add to draw one, type SMILES or paste one from ChemDraw."), "muted")
        label.setWordWrap(True)
        label.setMinimumWidth(240)
        return label

    def _show_asking(self):
        if self.details is not None and hasattr(self.details, "throbber"):
            self.scroll.ensureWidgetVisible(self.details.formation, 0, 8)

    def _choose(self, candidate_id, what):
        """Keep or Dismiss on a row or in the details. Keep changes the row where it is; a dismissed row fades out
        and then goes, the rest of the list staying as it was."""
        if what == "keep":
            # Keep leaves the word as it was, which read as if the button had done nothing. Keeping is a choice, not evidence, so the word cannot change; the bank
            # says what Keep did and what would change the word.
            row = self.rows.get(candidate_id) or {}
            kept = self.session.keep_structure(candidate_id)
            if self.session.selected_structure() == kept:
                self.reveal = kept   # it moves to another group: its row and details are followed there
            self.told = (self.session.selected_structure(), kept_sentence(row))
            self._say()
            return
        tile = self.cards.get(candidate_id)
        if tile is None or not tile.isVisible() or motion_off():
            self.session.remove_structure(candidate_id)
            return
        fade(tile, False, PANEL_MS)   # the theme's fade for a row going; it builds no widget
        # The removal is the bank's own timer's, not the animation's: it happens even if the row goes first.
        self.after_fade.append(candidate_id)
        self.fading.start(PANEL_MS)

    def _faded(self):
        waiting, self.after_fade = self.after_fade, []
        if waiting:
            self.session.remove_structures(waiting)

    def _filter(self, key):
        self.filter = "" if self.filter == key else key
        self.refresh()

    def _formation(self, row, consult, route) -> dict:
        """What the details of a proposed structure need for "Ask where this came from" and the element line."""
        if not forms_here(row):
            return {}
        store = self.session.store
        from ...tubes import _canonical
        formations = consult.formations(store)
        # An account is kept under the id the structure had when it was asked about; a suggestion that was kept
        # since has a new id, so it is also looked for by structure.
        formation = formations.get(row["id"]) or next(
            (account for account in formations.values() if account.get("smiles") and account["smiles"] == _canonical(row["smiles"])), None)
        names = {}
        if formation and formation.get("from"):
            named = {item["id"]: item["name"] for item in self.session.structures()}
            names = {item["label"]: named.get(item["id"], item["label"]) for item in consult.packet(store)["listed"]}
        said = consult.said(store).get(row["id"])
        return {"formation": formation, "names": names, "asking": row["id"] in self.asking, "route": route,
                "new_elements": said["new_elements"] if said and "new_elements" in said else consult.new_elements(store, row["smiles"])}

    def _estimate(self, row, inputs) -> None:
        """Have what asking where a structure came from would cost worked out, when its details offer that by the key
        route; it reaches the details when it is ready (``_estimated``). The estimate builds the question (it picks
        peaks and conditions spectra: seconds of Python on a chemist's experiment, which slow the window's thread even
        from a worker thread), so it is asked for only when the pointer comes onto the button, once per details card."""
        formation = inputs.get("formation")
        offers = (inputs.get("route") == "key" and forms_here(row) and not inputs.get("asking")
                  and (not formation or formation.get("status") in ("failed", "timed out", "cancelled", "cut off")))
        if offers:
            estimates().request(str(self.session.path), row["id"], row["smiles"])

    def _estimated(self, folder, candidate_id, estimate):
        details = self.details
        if (folder == str(self.session.path) and details is not None and shiboken6.isValid(details)
                and details.row["id"] == candidate_id):
            details.set_estimate(estimate)

    def _collect(self):
        """Take the answers that have come and keep them with the experiment."""
        from ... import consult
        done = [candidate_id for candidate_id, handle in self.asking.items() if handle.ready()]
        for candidate_id in done:
            handle = self.asking.pop(candidate_id)
            consult.keep_formation(self.session.controller, handle.result(), handle.question)
        if not self.asking:
            self.poll.stop()
        if done:
            self.soon.start()

    def _si(self, row) -> QDialog:
        """The compound's assignments in the SI style (``assignments.si_text``) in a small window, selected for copying.
        The listing is made on a worker thread through a connection of its own to the experiment: when the 1H has no
        measured multiplets it line-fits the spectrum first, which held the window 3.7 s on the shipped example."""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"SI assignments: {row['name'] or row['smiles']}")
        layout = QVBoxLayout(dialog)
        box = QPlainTextEdit("Reading the multiplets of the spectrum…")
        box.setReadOnly(True)
        layout.addWidget(box)
        buttons = QHBoxLayout()
        buttons.addStretch()
        copy = QPushButton("Copy")
        copy.setEnabled(False)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(box.toPlainText()))
        close = set_role(QPushButton("Close"), "ghost")
        close.clicked.connect(dialog.accept)
        buttons.addWidget(close)
        buttons.addWidget(copy)
        layout.addLayout(buttons)
        dialog.resize(560, 220)

        def fill(text):
            if not shiboken6.isValid(box):
                return
            box.setPlainText(text or "No ¹H or ¹³C signal of a 1D spectrum is assigned to this compound yet: assign its "
                                     "peaks, or Analyze, first.")
            box.selectAll()
            copy.setEnabled(bool(text))

        folder, molblock, records = str(self.session.path), row["molblock"], self.session.assignments(candidate_id=row["id"])
        relay = _relay()

        def work():
            from ...store import Store
            try:
                if not (Path(folder) / "analysis.sqlite").is_file():   # Store would make the folder: never an experiment gone
                    raise FileNotFoundError(folder)
                with Store(folder) as store:
                    text = assignments.si_text(store, molblock, records)
            except Exception:   # an experiment closed or gone: the window says nothing is assigned
                text = ""
            relay.call.emit(lambda: fill(text))
        threading.Thread(target=work, name="si-listing", daemon=True).start()
        dialog.open()
        return dialog

    def _asked(self, what):
        """A link or button in the details: the compound the amounts are relative to, the compound's kept shifts, or asking
        the consultation how a proposed structure could form."""
        session, selected = self.session, self.session.selected_structure()
        if what == "reported":
            return self._report(selected)
        if what == "pubchem":
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            row = next((row for row in session.structures() if row["id"] == selected), None)
            answer = session.known(row["smiles"]) if row else None
            if answer and answer.get("cid"):
                QDesktopServices.openUrl(QUrl(known_compounds.PAGE.format(answer["cid"])))
            return None
        if what == "si":
            row = next((row for row in session.structures() if row["id"] == selected), None)
            if row is not None:
                return self._si(row)
        if what == "question":
            from . import consult_widgets
            row = next((row for row in session.structures() if row["id"] == selected), None)
            if row is not None:
                result = row.get("result") or {}
                consult_widgets.request_question(session, {
                    "kind": "compound", "title": row["name"] or row["smiles"], "name": row["name"] or "this compound",
                    "text": "\n".join(filter(None, [f"{row['name']} ({row['smiles']})",
                                                     f"The app's word: {result['word']}. {result.get('reason') or ''}" if result else
                                                     "Not compared with the spectra yet."]))})
        elif what == "where from":
            from ... import consult
            from . import consult_widgets
            # The SMILES lets a suggestion that is not listed yet be asked about; for a listed one it changes nothing.
            smiles = next((row["smiles"] for row in session.structures() if row["id"] == selected), "")
            if consult_widgets.mode() == "key":
                estimate = self.details.estimate if self.details is not None and self.details.row["id"] == selected else None
                if not consult_widgets.confirm_spend(self, estimate["words"] if estimate else ""):
                    return   # over the chemist's monthly limit, and they said no
                self.asking[selected] = consult.explain(session.controller, selected, consult_widgets.stored_key(), smiles=smiles)
                self.poll.start()
            else:
                consult_widgets.ExplainDialog(session, selected, self.window(), smiles=smiles).exec()
            self.refresh()
        elif what == "stop asking":
            if selected in self.asking:
                self.asking[selected].cancel()   # its outcome ("cancelled") is collected like any other
        elif what == "relative":
            session.set_ratio_standard(selected)
        elif what == "not relative":
            session.set_ratio_standard(None)
        elif what == "keep shifts":
            if session.keep_shifts(selected) is None:
                self.said = "Too few of its HSQC or ¹³C peaks were measured here to keep its shifts."
                self._say()
        elif what == "forget shifts" and self.details is not None:
            entry = next((entry for entry in session.kept_compounds() if entry["candidate_id"] == selected), None)
            if entry:
                session.forget_shifts(entry["id"])

    def _tick_standard(self):
        """As the More menu opens: tick the internal standard this experiment has."""
        chosen = self.session.internal_standard()
        if chosen and chosen not in self.standard_actions:   # a compound made the standard through its Role
            action = self.standards.addAction(chosen)
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, name=chosen, smiles=self.session.setting("internal_standard")["smiles"]:
                                     self.session.set_internal_standard(name, smiles))
            self.standard_actions[chosen] = action
        for name, action in self.standard_actions.items():
            action.setChecked(name == chosen)

    def open_kept(self):
        from .structure_library import KeptCompounds
        KeptCompounds(self.session, self.window()).exec()

    def _tile_clicked(self, candidate_id):
        """Select a structure; a click on the selected one closes its details."""
        self.session.select_structure("" if self.session.selected_structure() == candidate_id else candidate_id)

    # ---- pointing: atoms to peaks and peaks to atoms ----------------------------------------------------------

    def _point(self, candidate_id, atoms):
        """Tell the viewers which atoms the pointer is on; with none, the atoms being assigned stay lit."""
        if not atoms and self.picked[0]:
            candidate_id, atoms = self.picked
        self.session.highlight_atoms(candidate_id if atoms else "", atoms)

    def _views(self, candidate_id):
        """The drawings of one structure: its tile's and, when it is selected, the large one."""
        found = [self.cards[candidate_id].view] if candidate_id in self.cards else []
        if self.details is not None and self.details.row["id"] == candidate_id:
            found.append(self.details.view)
        return found

    def _atoms_highlighted(self, candidate_id, atoms):
        clearing = not candidate_id and not atoms
        claimed = self._claimed() if clearing else {}
        for cid in {*self.cards, *([self.details.row["id"]] if self.details else [])}:
            for view in self._views(cid):
                if clearing:
                    view.show_atoms(lit=claimed.get(cid, ()))
                else:
                    view.show_atoms(lit=atoms if cid == candidate_id else ())

    def _claimed(self) -> dict:
        """The structures the selected peak is assigned or matched to, each with its atoms: the chemist's own
        assignments first, then by result (Found first)."""
        experiment_id, peak = self.peak
        if peak is None:
            return {}
        records = self.session.assignments(experiment_id=experiment_id)
        found = assignments.atoms_of_peak(records, experiment_id, peak)
        mine = {item["candidate_id"] for item in records if item["by"] == "chemist" and item["experiment_id"] == experiment_id
                and assignments.same_peak(item["peak"], peak, item.get("isotopes", ()))}
        ordered = sorted((cid for cid in found if cid in self.rows), key=lambda cid: (cid not in mine, order_key(self.rows[cid])))
        return {cid: found[cid] for cid in ordered}

    def _light_peak(self):
        """Light the atoms assigned or matched to the peak selected in a viewer; when several structures share the
        peak, show each of them small above the details."""
        found = self._claimed()
        self.claims = list(found)
        if self.peak[1] is not None:
            for cid in {*self.cards, *([self.details.row["id"]] if self.details else [])}:
                for view in self._views(cid):
                    view.show_atoms(lit=found.get(cid, ()))
            first = next((self.cards[cid] for cid in found if cid in self.cards), None)
            if first is not None:
                self.scroll.ensureWidgetVisible(first, 0, 24)
        flow = self.shared.layout()
        while flow.count():
            old = flow.takeAt(0).widget()
            old.hide()
            old.setParent(None)
            old.deleteLater()   # one of them may be handling the click that led here
        if len(found) > 1:
            selected = self.session.selected_structure()
            for cid, atoms in found.items():
                claim = Claim(self.rows[cid], atoms, self.markers[cid], cid == selected)
                claim.clicked.connect(self.session.select_structure)
                flow.addWidget(claim)
        self.shared.setVisible(len(found) > 1)
        self.shared.updateGeometry()

    def _look_at(self, row):
        """An assigned signal's line was clicked: select its peak in the viewers, which bring it into view."""
        self.looked = row["id"]
        self.session.select_peak(row["experiment_id"], row["peak"])   # comes back through _peak_selected
        self.soon.start()   # the clicked line is drawn as the one shown; it may be handling this click still

    def _jump_assignment(self, row):
        """An assignment's ↗ link was clicked: open its spectrum and zoom into its peak."""
        self.looked = row["id"]
        self.session.jump_to_signal(row["experiment_id"], row["peak"])
        self.soon.start()

    def _jump_url(self, url: str):
        """A ``jump:...`` link in the details card was clicked: resolve the experiment and zoom to its signal."""
        data = signal_links.decode_jump(url)
        if not data:
            return
        exp_id, peak = signal_links.resolve_experiment(self.session, data["kind"], data["pos"], experiment_id=data.get("exp"))
        if exp_id:
            self.session.jump_to_signal(exp_id, peak)

    def _peak_selected(self, experiment_id, peak):
        if not peak:   # a click on empty baseline in a viewer: no peak is selected any more
            if self.looked:
                self.soon.start()   # no line is the one shown any more
            self.peak, self.looked, self.said, self.made = ("", None), "", "", ("", "")
            for cid in {*self.cards, *([self.details.row["id"]] if self.details else [])}:
                for view in self._views(cid):
                    view.show_atoms(lit=())
            self._light_peak()   # nothing shares a peak that is not there
            self._say()          # atoms picked for an assignment stay picked and ask for their peak again
            return
        looking = bool(self.looked) and any(item["id"] == self.looked and item["peak"] == peak
                                            for item in self.session.assignments(experiment_id=experiment_id))
        if not looking:
            if self.looked:
                self.soon.start()   # another peak was selected, in a viewer: no line is the one shown any more
            self.looked = ""
        self.peak = (experiment_id, dict(peak))
        self.said, self.made = "", ("", "")
        if looking:   # a look at an assigned signal completes no assignment and asks for none
            self.picked = ("", [])
        self._light_peak()
        if looking:
            self._say()
        elif self.picked[1] and "minutes" not in peak:   # the atoms were picked first: the peak completes the assignment
            self.assign()
        elif self.claims and self.session.selected_structure() not in self.claims:
            # A click on a peak of a spectrum opens the structures matched to it and lights the matched atoms.
            # The first opens in full; refresh lights its atoms and says so.
            self.session.select_structure(self.claims[0])
        else:
            self._say()

    def _structure_selected(self, candidate_id):
        self.reveal = candidate_id   # brought into view once the rows are laid out
        # On the next turn, so that the announcement a removal makes after it brings one refresh, not a selection
        # and then a refresh.
        self.reselecting.start()

    # ---- assigning --------------------------------------------------------------------------------------------

    def _atom_clicked(self, candidate_id, atom):
        atoms = list(self.picked[1]) if self.picked[0] == candidate_id else []
        atoms = sorted(set(atoms) ^ {atom})
        self.picked = (candidate_id, atoms) if atoms else ("", [])
        self.said, self.made = "", ("", "")
        for view in self._views(candidate_id):
            view.show_atoms(picked=atoms)
        self.session.highlight_atoms(candidate_id if atoms else "", atoms)
        self._say()

    def _ready(self):
        """(spectrum, peak, structure, atoms) when an assignment can be made, else None."""
        experiment_id, peak = self.peak
        if peak is None:
            return None
        if "minutes" in peak:   # a chromatogram peak belongs to a whole structure; one that has it already is not asked again
            structure = self.session.selected_structure()
            return (experiment_id, peak, structure, []) if structure and structure not in self.claims else None
        return (experiment_id, peak, *self.picked) if self.picked[1] else None

    def _words(self, experiment_id, peak, candidate_id, atoms) -> tuple[str, str]:
        """An assignment's two halves as text: the atoms of the structure (or its name) and the peak's position."""
        row = next((row for row in self.session.structures() if row["id"] == candidate_id), None)
        isotopes = self._isotopes(experiment_id or self.session.selected_spectrum())
        what = "" if row is None else f"{atoms_text(row, atoms, isotopes)} of {row['name']}" if atoms else row["name"]
        return what, assignments.peak_text({"peak": peak, "isotopes": isotopes}) if peak else ""

    def _say(self):
        """The line above the tiles: what is picked, what is still needed, what was just assigned, or why it failed."""
        experiment_id, peak = self.peak
        ready = self._ready()
        what, where = self._words(experiment_id, peak, *(ready[2:] if ready else self.picked))
        if self.said:
            text = self.said
        elif self.made[0]:
            text = self.made[1]
        elif ready and not ready[3]:
            text = f"Assign {what} to the peak at {where}?"
        elif ready:
            text = f"Assign {what} to {where}?"
        elif self.picked[1]:
            text = f"{what}. Now click its peak in the spectrum."
        elif peak and self.claims and not self.looked:   # a peak looked at through its assignment says nothing
            if len(self.claims) == 1:
                text = f"Peak at {where}: {self._words(experiment_id, peak, self.claims[0], self._claimed()[self.claims[0]])[0]}."
            else:
                text = f"Peak at {where}: assigned or matched to {len(self.claims)} structures."
        elif peak and "minutes" in peak:
            text = f"Peak at {where}: no structure is assigned to it. Click the structure it belongs to."
        elif peak and not self.looked:
            text = (f"Peak at {where}: no structure is assigned or matched to it. To assign it, "
                    + ("click its atoms in the drawing." if self.details is not None else "select a structure and click its atoms."))
        else:
            text = self.told[1]
        self.bar.setText(text)
        set_role(self.bar, "warning" if self.said else "subject")
        self.bar.setVisible(bool(text))
        self.assign_button.setVisible(bool(ready) and not self.said and not self.made[0])
        self.undo_button.setVisible(bool(self.made[0]))
        self.clear_button.setVisible(bool(text) and not self.made[0])
        self.clear_button.setText("Close" if text and text == self.told[1] else "Clear")

    def assign(self):
        ready = self._ready()
        if not ready:
            return
        what, where = self._words(*ready)
        try:
            made = self.session.assign(*ready)
        except ValueError as error:
            self.said = str(error)
            self._say()
            return
        self.clear()
        self.made = (made, f"Assigned {what} to {where}.")
        self._say()

    def undo(self):
        """Take back the assignment that was just made."""
        made, self.made = self.made[0], ("", "")
        if made:
            self.session.unassign(made)
        self._say()

    def escape(self):
        """Esc: drop an assignment that is being made, and the selected peak in every viewer; with none, close the
        details."""
        if self.picked[1] or self.peak[1] or self.said or self.made[0] or self.told[1]:
            self.session.clear_selection()   # the viewers drop the peak's band; the bank answers with clear()
        else:
            self.session.select_structure("")

    def clear(self):
        """Drop the atoms and the peak of an assignment that was being made."""
        self.picked, self.peak, self.said, self.made, self.told = ("", []), ("", None), "", ("", ""), ("", "")
        self._light_peak()   # no peak: nothing shares it
        for cid in list(self.cards):
            for view in self._views(cid):
                view.show_atoms(picked=(), lit=())
        if self.details is not None:
            self.details.view.show_atoms(picked=(), lit=())
        self.session.highlight_atoms("", [])
        self._say()

    def _dismiss_all(self, ids):
        """Take every suggestion not kept off the list, after one question: the next analysis may not suggest them again."""
        asked = QMessageBox.question(self, "Dismiss all", f"Take all {len(ids)} suggested structures off the list?")
        if asked == QMessageBox.StandardButton.Yes:
            self.session.remove_structures(ids)

    def _row_action(self, row):
        """Remove the chemist's assignment, or keep the app's as the chemist's own."""
        if row["by"] == "chemist":
            self.session.unassign(row["id"])
        else:
            self.session.assign(row["experiment_id"], row["peak"], row["candidate_id"], row["atom_ids"])
            # An assignment is recorded and shown and moves no result. Said here, because a Keep
            # that leaves the word as it was looked like a Keep that did nothing.
            self.told = (self.session.selected_structure(), "Kept as your assignment. Your assignments are shown beside "
                         "the app's result and do not change it.")
            self._say()

    def _role_chosen(self, candidate_id, role):
        """A role picked in the details. "Standard" makes the compound the internal standard and takes it out of the
        scheme's roles; another role for the standard leaves it no longer the standard."""
        session = self.session
        if role == "standard":
            row = self.rows[candidate_id]
            session.set_structure_role(candidate_id, "")
            session.set_internal_standard(row["name"] or row["smiles"], row["smiles"])
            return
        if session.internal_standard_id() == candidate_id:
            session.set_internal_standard("")
        session.set_structure_role(candidate_id, role)

    # ---- adding -----------------------------------------------------------------------------------------------

    def open_editor(self, text: str = "", drawing: bytes = b""):
        from .structure_editor import StructureEditor
        editor = StructureEditor(self.session, self.window())
        if drawing or text:
            editor.take(text=text, drawing=drawing)
        editor.exec()

    def paste(self):
        """Ctrl+V on the bank: open the editor on what the clipboard holds."""
        from .structure_editor import clipboard_structure
        text, drawing = clipboard_structure(QApplication.clipboard().mimeData())
        if text or drawing:
            self.open_editor(text, drawing)
