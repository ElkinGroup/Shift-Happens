"""The reaction under the viewers, in one row: reactants, arrow, and the structures ticked in the bank.

``SchemeStrip(session)`` draws every structure at the window's bond length for a structure that is one of many
(``theme.BOND_SMALL``, through ``theme.draw_structure``), never scaled, so a structure has the same size here as in
the bank's rows. Under each drawing stand its marker and its whole name (two
lines at most; the tile widens rather than cut it), its amount ("0.40 · relative to <compound>") and its result word
as a pill. When the row is wider than the strip it scrolls sideways; nothing is made smaller. Above the row, the
structure bank's "Amounts relative to" control and, when no ticked structure has an amount, one line that says why.

Everything else (the sentence that decided the word, the evidence, how the amount was measured) is the tile's tip
card: it opens as soon as the pointer is on the tile, is laid out once and kept, and a click on the tile pins it
open (a second click, or a click elsewhere, closes it). A click also selects the structure. The strip follows the
session: a tick, an analysis or a new reference compound redraws it.
"""
from __future__ import annotations

import math
import re
from html import escape

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QSizePolicy, QVBoxLayout,
                               QWidget)

from ... import result_scheme
from ..theme import BOND_SMALL, COLORS, FADE_MS, animate, draw_structure, marker_pixmap, set_result, set_role
from . import report_document
from .structure_bank import RelativeTo

TILE_LEAST = 96          # narrowest tile, px: room for a short name and the longest result word
TILE_WIDEST = 360        # a name or amount that needs more than two lines even this wide wraps to a third
STANDARD_HINT = "Internal standard and amount (optional)"
STANDARD_TIP = ("The internal standard and how much was added, e.g. \"mesitylene 0.05 mmol\" or \"mesitylene 0.5 equiv\". "
                "Optional: left empty, the balance gives ratios only. NMR yields are given when its amount is in equivalents "
                "of the starting material, or in mmol with the starting material's mmol in the conditions (\"0.1 mmol of each "
                "substrate\").")
STANDARD_WIDTH = 260     # px: the optional standard line
ARROW = 88               # width of the arrow and the conditions over it, px
PLUS = 16                # width of a plus sign, px
MARKER = 11.             # height of a compound's marker beside its name, px
TIP_WIDTH = 340          # width of a tip card's text, px
# kinds of change the strip shows ("shown structures": a tick in the bank; "shown": the timepoints stacked)
REDRAWS = ("timepoints", "structures", "shown structures", "results", "assignments", "settings", "shown")
BREAKS = "-,)]"          # characters after which a chemical name may break to the next line
NOT_YET = "No amounts yet: they are measured when the spectra are analyzed."
FROM_LCMS = ("Analyzed from LC-MS only: no mole ratios. A compound whose mass sits on a UV peak shows that peak's share of "
             "the UV area, which is not a mole ratio.")

FRAME = 8               # px between the frame around structures that share an amount and the structures
BETWEEN = 44            # px between two framed structures, for the "and/or" that stands there
LABEL = 14              # px: the line under a framed structure for what tells it from the others ("cis")


class Together(tuple):
    """Structures that share one amount, as one drawing: side by side in one frame, which makes
    it clear that they share the amount, each diastereomer drawn with its stereocentres marked and
    its label under it (``labels``, one per structure). Between them stands "and/or", not a plus: any of them may make
    up the amount, and a plus read as a sum of the numbers under them. It
    stands where a single ``theme.Drawing`` does."""
    svg = True
    labels = ()

    @property
    def width(self):
        return sum(one.width for one in self) + BETWEEN * (len(self) - 1) + 2 * FRAME

    @property
    def height(self):
        return max(one.height for one in self) + 2 * FRAME + (LABEL if any(self.labels) else 0)


def drawing(made, ratio) -> QPixmap:
    """A structure drawn by ``theme.draw_structure``, as a picture for a display of ``ratio`` device pixels per
    pixel, at its own size; ``Together``: its structures in their frame."""
    if isinstance(made, Together):
        image = QImage(math.ceil(made.width * ratio), math.ceil(made.height * ratio), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(ratio, ratio)
        painter.setPen(QPen(QColor(COLORS["grey_400"]), 1.))
        painter.drawRoundedRect(QRectF(.5, .5, made.width - 1, made.height - 1), 8, 8)
        painter.setPen(QColor(COLORS["text_2"]))
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        room = made.height - (LABEL if any(made.labels) else 0)      # the structures' part of the frame, over the labels
        across = float(FRAME)
        for place, one in enumerate(made):
            if place:
                painter.drawText(QRectF(across, 0, BETWEEN, room), Qt.AlignmentFlag.AlignCenter, "and/or")
                across += BETWEEN
            QSvgRenderer(one.svg).render(painter, QRectF(across, (room - one.height) / 2, one.width, one.height))
            if place < len(made.labels) and made.labels[place]:
                painter.drawText(QRectF(across - BETWEEN / 2, room - FRAME / 2, one.width + BETWEEN, LABEL),
                                 Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, made.labels[place])
            across += one.width
        painter.end()
        pixmap = QPixmap.fromImage(image)
        pixmap.setDevicePixelRatio(ratio)
        return pixmap
    svg, _, wide, high = made
    if not svg:
        return QPixmap()
    image = QImage(math.ceil(wide * ratio), math.ceil(high * ratio), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(svg).render(painter, QRectF(0, 0, wide * ratio, high * ratio))
    painter.end()
    pixmap = QPixmap.fromImage(image)
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def breakable(name) -> str:
    """``name`` with a zero-width space after each hyphen, comma and closing bracket, where a chemical name may break
    to the next line ("2-methyl-3-(4-nitrophenyl)propanal" has no space to break at)."""
    return "".join(character + ("​" if character in BREAKS else "") for character in name)


def lines(font, text, width) -> int:
    """How many lines ``text`` takes in ``font``, wrapped to ``width`` pixels."""
    if not text:
        return 0
    metrics = QFontMetrics(font)
    high = metrics.boundingRect(QRect(0, 0, width, 100000), Qt.TextFlag.TextWordWrap, text).height()
    return max(1, round(high / metrics.lineSpacing()))


def tile_width(least, texts, most=2) -> int:
    """The narrowest width from ``least`` up at which each ``(font, text, inset)`` takes ``most`` lines or fewer, up to
    ``TILE_WIDEST``, and in any case wide enough for the longest part of a text that cannot break: names and
    amounts wrap, never shorten."""
    unbroken = max([QFontMetrics(font).horizontalAdvance(part) + inset + 1
                    for font, text, inset in texts for part in re.split("[\\s\u200b]", text)] or [0])
    width = max(TILE_LEAST, least, unbroken)
    while width < TILE_WIDEST and any(lines(font, text, width - inset) > most for font, text, inset in texts):
        width += 8
    return width


def amount_text(item, reference, itself=False) -> str:
    """The ratio under a structure's name, as the printed report has it: "0.78 (0.75–0.91) · relative to
    Benzaldehyde", or why there is none ("no ratio: not measured, ..."), or "" before the amounts are measured."""
    if item.get("amount") is None:
        return item.get("ratio") or ""
    if itself:
        return "1.00 · the compound set to 1"
    said = result_scheme.ratio_text(item)
    return f"{said} · relative to {reference}" if reference else said


def tip(item, reference="") -> str:
    """What a tile's tip card says: everything the tile leaves out."""
    lines_ = [f"<b>{escape(item['caption'][0])}</b>"]
    if item.get("word"):
        lines_.append(escape(item["word"]) + (f" · {escape(item['ratio'])}" if item.get("ratio") else ""))
    elif item.get("ratio"):
        lines_.append(escape(item["ratio"]))
    if item.get("reason"):
        lines_.append(escape(item["reason"]))
    lines_ += [f"<b>{escape(report_document.EVIDENCE_KINDS.get(entry['kind'], entry['kind']))}.</b> {escape(entry['text'])}"
               for entry in item.get("evidence", [])]
    if item.get("ratio_how"):
        lines_.append(escape(item["ratio_how"]))
    elif item.get("amount") is not None and reference:
        lines_.append(escape(f"Amount relative to {reference}. Ratios are not yields."))
    lines_.append(f"<span style='color:{COLORS['grey_200']};'>Click the structure to keep this open.</span>")
    return "<br>".join(lines_)


class TipCard(QLabel):
    """A tile's tip card: a window of its own, laid out once when first shown and kept, so that showing it again
    is only a move. The theme's colours for a tip. The tile owns it, so Qt deletes it with the tile: a window owned
    by Python alone may be freed by Python's garbage collector after Qt has torn down what it refers to."""

    def __init__(self, html, tile):
        super().__init__(tile, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setStyleSheet(f"QLabel {{ color: {COLORS['grey_0']}; background: {COLORS['ink']}; "
                           f"border: 1px solid {COLORS['ink']}; border-radius: 6px; padding: 6px 10px; }}")
        self.setFixedWidth(TIP_WIDTH + 22)
        self.say(html)

    def say(self, html):
        """New words, laid out once; nothing when they are the same."""
        if html != self.text():
            self.setText(html)
            self.setFixedHeight(self.heightForWidth(TIP_WIDTH + 22))

    def appear(self, shown):
        """Fade the card in or out on the theme's curve (at once with reduced motion). It is a window of its own,
        so its window's opacity fades, not its contents (``theme.fade`` would leave the window's own ground showing)."""
        if shown:
            if not self.isVisible():
                self.setWindowOpacity(0.)
            self.show()
            animate(self, b"windowOpacity", self.windowOpacity(), 1., FADE_MS)
        elif self.isVisible():
            animate(self, b"windowOpacity", self.windowOpacity(), 0., FADE_MS, done=self.hide)

    def place(self, tile):
        """Above ``tile`` (the strip sits at the bottom of the window), or below it where there is no room above;
        kept on the tile's screen."""
        screen = (tile.screen() or QGuiApplication.primaryScreen()).availableGeometry()
        corner = tile.mapToGlobal(QPoint(0, 0))
        y = corner.y() - self.height() - 6
        if y < screen.top():
            y = corner.y() + tile.height() + 6
        x = min(max(corner.x(), screen.left()), screen.right() - self.width())
        self.move(x, y)


class Tile(QWidget):
    """One structure of the strip: drawing, marker and whole name, amount and result word. Built once per compound
    and changed in place (``show_item``), so that a change elsewhere in the session builds no widget here."""
    clicked = Signal(str)
    entered = Signal(object)
    left_ = Signal(object)

    def __init__(self, item, made, high, amount="", parent=None):
        super().__init__(parent)
        self.item, self.card, self._made, self._marker = {}, None, None, None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(2)
        self.drawing = QLabel()
        self.drawing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.drawing)
        self.name = set_role(QLabel(), "cardTitle")
        self.name.setWordWrap(True)
        self.name.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.mark = QLabel()
        named = QHBoxLayout()
        named.setSpacing(4)
        named.addStretch(1)
        named.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignTop)
        named.addWidget(self.name)
        named.addStretch(1)
        layout.addLayout(named)
        self.ratio = set_role(QLabel(), "caption")
        self.ratio.setWordWrap(True)
        self.ratio.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.ratio)
        under = QHBoxLayout()
        under.addStretch(1)
        self.word = set_role(QLabel(), "badge")
        under.addWidget(self.word)
        under.addStretch(1)
        layout.addLayout(under)
        layout.addStretch(1)
        self.show_item(item, made, high, amount)

    def show_item(self, item, made, high, amount=""):
        """Show ``item`` drawn as ``made``, its drawing ``high`` px tall, with ``amount`` under its name; each part
        is changed only where it differs."""
        self.item = item
        ratio = max(1., self.devicePixelRatioF())
        if made != self._made:
            self._made = made
            self.drawing.setPixmap(drawing(made, ratio))
        self.drawing.setFixedHeight(high)   # every drawing of the row centred on one line, as the arrow is
        name = breakable(item["caption"][0])
        self.setAccessibleName(item["caption"][0])
        if item.get("marker") != self._marker:
            self._marker = item.get("marker")
            if self._marker is not None:
                self.mark.setPixmap(marker_pixmap(self._marker, "", MARKER, ratio))
        self.mark.setVisible(self._marker is not None)
        inset = 8 + (round(1.4 * MARKER) + 4 if self._marker is not None else 0)
        # a tile of the flask as an Analysis counted it may take a third line: its row holds every compound, and a long
        # name over two lines made the row wider than the strip (it then scrolled sideways)
        wide = tile_width(round(self.drawing.pixmap().width() / ratio) + 8,
                          [(self.name.font(), name, inset), (self.ratio.font(), breakable(amount), 8)], most=3 if "shown" in item else 2)
        if self.name.text() != name:
            self.name.setText(name)
        if self.ratio.text() != breakable(amount):
            self.ratio.setText(breakable(amount))
        self.ratio.setVisible(bool(amount))
        self.setFixedWidth(wide)
        # A wrapped label takes the width it is given, not the one its words need: give it the width of its widest
        # line, so that the marker stands beside the name.
        block = QFontMetrics(self.name.font()).boundingRect(QRect(0, 0, wide - inset, 100000), Qt.TextFlag.TextWordWrap, name)
        self.name.setFixedWidth(min(wide - inset, block.width() + 2))
        self.ratio.setFixedWidth(wide - 8)
        word = item.get("word") or ""
        if self.word.text() != word:
            self.word.setText(word)
            if word:
                set_result(self.word, word)
        self.word.setVisible(bool(word))
        if self.card is not None:
            self.card.say(item.get("tip", ""))

    def tip_card(self) -> TipCard:
        if self.card is None:
            self.card = TipCard(self.item.get("tip", ""), self)
        return self.card

    def enterEvent(self, event):
        self.entered.emit(self)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.left_.emit(self)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self.clicked.emit(self.item["id"])
        super().mousePressEvent(event)



class Sign(QWidget):
    """A plus sign between reactants, centred on the drawings' line."""

    def __init__(self, high):
        super().__init__()
        self.sign = QLabel("+")
        self.sign.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.sign)
        box.addStretch(1)
        self.set_high(high)

    def set_high(self, high):
        self.sign.setFixedSize(PLUS, high)


class Arrow(QWidget):
    """The arrow, centred on the drawings' line, with the conditions over it."""

    def __init__(self, conditions, high):
        super().__init__()
        self.holder = QWidget()
        self.holder.setFixedWidth(ARROW)
        box = QVBoxLayout(self.holder)
        box.setContentsMargins(4, 0, 4, 0)
        box.setSpacing(0)
        self.words = set_role(QLabel(), "caption")   # the upper half, as tall as the empty lower one
        self.words.setWordWrap(True)
        self.words.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
        box.addWidget(self.words, 1)
        ratio = max(1., self.devicePixelRatioF())
        image = QImage.fromData(report_document.arrow_png(ARROW - 12))
        pixmap = QPixmap.fromImage(image.scaledToWidth(round((ARROW - 12) * ratio), Qt.TransformationMode.SmoothTransformation))
        pixmap.setDevicePixelRatio(ratio)
        arrow = QLabel()
        arrow.setPixmap(pixmap)
        arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(arrow)
        box.addWidget(QWidget(), 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.holder)
        outer.addStretch(1)
        self.show_conditions(conditions, high)

    def show_conditions(self, conditions, high):
        if self.words.text() != breakable(conditions):
            self.words.setText(breakable(conditions))
        self.words.setVisible(bool(conditions))
        self.holder.setFixedHeight(high)


class SchemeStrip(QWidget):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session, self.report, self._stale = session, None, True
        self.tiles, self.pinned, self.showing, self.parts = [], None, None, {}   # parts: the row's widgets by key
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        column = QVBoxLayout(self)
        column.setContentsMargins(12, 4, 12, 0)
        column.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        # The structure bank's control and its caption, as the bank's header has them: the same menu in both places.
        self.relative_caption = set_role(QLabel(RelativeTo.CAPTION), "caption")
        top.addWidget(self.relative_caption)
        self.relative = RelativeTo(session, self)
        top.addWidget(self.relative)
        # The internal standard and its amount, one optional line that never blocks; left empty, the
        # balance gives ratios only and says a yield needs it
        self.standard = QLineEdit()
        self.standard.setPlaceholderText(STANDARD_HINT)
        self.standard.setToolTip(STANDARD_TIP)
        self.standard.setAccessibleName("Internal standard and its amount (optional)")
        self.standard.setFixedWidth(STANDARD_WIDTH)
        self.standard.setText(session.standard_line())
        self.standard.editingFinished.connect(self._set_standard)
        top.addWidget(self.standard)
        self.standard_note = set_role(QLabel(), "caption")
        top.addWidget(self.standard_note)
        top.addStretch(1)   # the control keeps its own width
        column.addLayout(top)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setProperty("scrollsSideways", True)   # the frame's cut-off finder: hidden sideways on purpose
        self.scroll.viewport().installEventFilter(self)   # a turn of the wheel scrolls the row sideways
        self.scroll.viewport().setAutoFillBackground(False)
        self.row_widget = QWidget()
        self.row_widget.setAutoFillBackground(False)
        inside = QVBoxLayout(self.row_widget)
        inside.setContentsMargins(0, 0, 0, 4)
        inside.setSpacing(2)
        # Why no ticked structure has an amount, or what the chosen compound means: one line over the row, which
        # scrolls with it, so that a narrow strip cuts none of it.
        self.note = set_role(QLabel(""), "caption")
        inside.addWidget(self.note)
        self.row = QHBoxLayout()
        self.row.setSpacing(0)
        inside.addLayout(self.row)
        self.scroll.setWidget(self.row_widget)
        self._asked = None          # the row's height as last announced (eventFilter)
        self.row_widget.installEventFilter(self)
        column.addWidget(self.scroll, 1)
        self._soon = QTimer(self, singleShot=True, interval=0)   # a tick or an analysis says "changed" several times in a row
        self._soon.timeout.connect(self.refresh)
        session.changed.connect(self._changed)
        session.timepoint_selected.connect(self._timepoint_selected)

    # ---- following the session -------------------------------------------------------------------------------

    def _timepoint_selected(self, _timepoint):
        self._changed("results")

    def _changed(self, kind):
        if kind in REDRAWS:
            self._stale = True
            if self.isVisible():
                self._soon.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def hideEvent(self, event):
        self._hide_card(force=True)
        super().hideEvent(event)

    def _set_standard(self):
        """The optional standard line, as typed (``Session.set_standard``); what was set, or why not, beside it."""
        text = self.standard.text().strip()
        if text == self.session.standard_line():
            return
        try:
            said = self.session.set_standard(text)
        except ValueError as error:
            said = str(error)
        self.standard_note.setText(said)

    def refresh(self):
        """Read the scheme from the session again and draw it."""
        self._stale = False
        if not self.standard.hasFocus():
            self.standard.setText(self.session.standard_line())
        self.report = report_document.collect(self.session)
        self.draw()

    def shown_ids(self) -> list[str]:
        """The ticked structures, in their order."""
        return [item["id"] for item in (self.report or {"scheme": {"right": []}})["scheme"]["right"]]

    # ---- amounts ---------------------------------------------------------------------------------------------

    def amounts(self) -> tuple[bool, str, str]:
        """``(whether a ticked structure has a ratio, the reference compound's name, the line to show)`` for the
        timepoint the report describes, from the session's saved amounts and its compound set to 1: the printed
        report reads the same."""
        timepoint = self.report.get("timepoint_id")
        if getattr(self.session, "lcms_only", lambda timepoint=None: None)(timepoint) is not None:
            return False, "", FROM_LCMS
        names = {row["id"]: row["name"] for row in self.session.structures()}
        references = self.session.ratio_references(timepoint)
        current = references["current"] or {}
        measured = any(item.get("amount") is not None for item in self.report["scheme"]["right"])
        if measured:
            line = references["note"]
        elif not self.report["analyzed"] or not current:
            line = NOT_YET if self.report["scheme"]["right"] else ""
        else:
            line = "None of the ticked structures has a ratio: each says why." + (f" {references['note']}" if references["note"] else "")
        return measured, names.get(current.get("id"), ""), line

    # ---- drawing ---------------------------------------------------------------------------------------------

    def _told(self) -> list[dict] | None:
        """The flask's compounds as an Analysis counted them, for the tiles after the arrow: the
        structures with their amounts and any explanation under them, in place of a scrolling table;
        None while no Analysis leads the timepoint shown. One tile per row of ``Session.composition``
        (the stereoisomers of a compound, and compounds measured together, are one), the compound the amounts are
        relative to first; the solvents and the medium are left to the sentence under the strip. Under each structure
        its amount with the range and its word; the Analysis's reason is in the tile's card."""
        read = getattr(self.session, "composition", None)
        flask = read(self.report.get("timepoint_id")) if read else None
        if not flask or not flask.get("analysis"):
            return None
        results = {row["id"]: row.get("result") or {} for row in self.session.structures()}
        unit = (flask["basis"] or {}).get("id")
        items = []
        for row in flask["rows"]:
            if (row.get("analysis") or {}).get("place") == 2:
                continue
            together = ", ".join(form["name"] for form in row["forms"])
            shown = ("" if row["amount"] is None else "1.00 \u00b7 set to 1" if row["id"] == unit and not row["forms"]
                     else result_scheme.ratio_text(row) if row["low"] is not None else f"{row['amount']:.2f}")
            if not shown and row.get("amount_text"):   # an amount that is no number of moles ("0.026 H"), as the Analysis wrote it
                shown = row["amount_text"].split(" (")[0].strip()
            if row.get("shares"):     # one amount for the framed structures: the measured total, and that its split is not
                shown = f"{shown} in total \u00b7 split not measured" if shown else "measured together, no amount given"
            items.append({"id": row["id"], "caption": [row["name"]], "smiles": row["smiles"], "marker": row["marker"], "word": row["word"],
                          "shares": row.get("shares") or [],
                          "amount": row["amount"], "ratio": "", "shown": shown, "evidence": [],
                          "reason": " ".join(filter(None, [(results.get(row["id"]) or {}).get("reason") or "",
                                                            f"Counted with it, not told apart: {together}." if together else ""])),
                          "ratio_how": (row["how"][:1].upper() + row["how"][1:] + ".") if row["how"] else ""})
        for item in items:
            item["tip"] = tip(item)
        return items

    def draw(self):
        """Lay the row out from ``self.report``, keeping every part that is still wanted: a tile per compound, the
        plus signs, the arrow. A part that is still there changes in place; only a part that is new is built, and
        only one that is gone is deleted, so a change (a dismissal, a new result) flashes nothing."""
        scheme = self.report["scheme"]
        measured, reference, line = self.amounts()
        told = self._told()     # an Analysis leads the flask: after the arrow stand the compounds as it counted them
        right = scheme["right"] if told is None else told
        left = scheme["left"] if told is None else []   # what went in is among the Analysis's tiles, or in the sentence under them
        if told is not None:    # every tile says its amount (the unit is the control's above the row); the arrow's words stand here
            line = "Conditions: " + ", ".join(text for text in scheme["conditions"] if text) if any(scheme["conditions"]) else ""
        self.note.setText(line)
        self.note.setVisible(bool(line))
        if line == FROM_LCMS:   # no ratios from a mass: nothing to set to 1
            self.relative.hide()
        self.relative_caption.setVisible(self.relative.isVisibleTo(self))   # the control hides itself with nothing to choose
        by_id = {row["id"]: row for row in self.session.structures()}
        def structure(item):
            if item.get("shares"):     # structures that share one amount: every one drawn, side by side in one frame
                drawn = [(draw_structure(share["molblock"], share["smiles"], BOND_SMALL), share["label"]) for share in item["shares"]]
                framed = Together(one for one, _label in drawn if one.svg)
                framed.labels = tuple(label for one, label in drawn if one.svg)
                return framed
            return draw_structure((by_id.get(item["id"]) or {}).get("molblock") or "", item.get("smiles") or "", BOND_SMALL)

        made = {item["id"]: structure(item) for item in left + right}
        high = math.ceil(max([drawn.height for drawn in made.values() if drawn.svg] or [24]))   # the tallest drawing
        reference_id = next((key for key, row in by_id.items() if row["name"] == reference), None)
        old, self.parts = self.parts, {}
        while self.row.count():   # the parts stay children of the row; only the order is laid out again
            self.row.takeAt(0)

        def use(key, make, update):
            part = old.pop(key, None)
            if part is None:
                part = make()
            else:
                update(part)
            self.parts[key] = part
            self.row.addWidget(part, 0, Qt.AlignmentFlag.AlignTop)

        for place, item in enumerate(left):
            if place:
                use(("plus", place), lambda: Sign(high), lambda part: part.set_high(high))
            shown = dict(item, word="", tip=tip(dict(item, word=""), reference))
            use(("left", item["id"]), lambda: self._tile(shown, made[item["id"]], high, ""),
                lambda part: part.show_item(shown, made[item["id"]], high, ""))
        if told is None and (left or right):   # a condition breaks between conditions, not inside one ("80 °C")
            conditions = ", ".join(text.replace(" ", "\u00a0") for text in scheme["conditions"] if text)
            use(("arrow",), lambda: Arrow(conditions, high), lambda part: part.show_conditions(conditions, high))
        for item in right:
            amount = item["shown"] if told is not None else amount_text(item, reference, item["id"] == reference_id)
            share = ((by_id.get(item["id"]) or {}).get("result") or {}).get("uv_share")
            if not amount and share is not None:   # analyzed from LC-MS only: the UV share, said to be one
                amount = f"UV {100 * share:.0f}% of the area · not a mole ratio"
            shown = dict(item, tip=tip(item, reference))
            use(("right", item["id"]), lambda: self._tile(shown, made[item["id"]], high, amount),
                lambda part: part.show_item(shown, made[item["id"]], high, amount))
        words = ("No structure yet: add the reaction scheme or draw a compound." if not (left or right) else
                 "Tick a structure in the bank to show it here." if not right else "")
        if words:
            use(("words",), lambda: self._words(words), lambda part: part.setText(words))
        self.row.addStretch(1)
        for key, part in old.items():   # what is no longer wanted
            if self.pinned is part or self.showing is part:
                self._hide_card(force=True)
            part.hide()
            part.deleteLater()
        self.tiles = [part for key, part in self.parts.items() if key[0] in ("left", "right")]
        # Lay out now, in this pass of the event loop: a layout left to its next pass would move the parts and paint
        # them a second time, a moment after this paint.
        self.row_widget.layout().activate()
        QApplication.sendPostedEvents(self.row_widget, QEvent.Type.LayoutRequest)   # the scroll area sizes the row on it
        self.layout().activate()
        self.updateGeometry()

    def _tile(self, item, made, high, amount):
        tile = Tile(item, made, high, amount)
        tile.clicked.connect(self._clicked)
        tile.entered.connect(self._show_card)
        tile.left_.connect(lambda tile: self._hide_card())
        return tile

    def _words(self, text):
        words = set_role(QLabel(text), "caption")
        words.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        return words

    # ---- size ------------------------------------------------------------------------------------------------

    def sizeHint(self):
        """Room for the whole row's height, the line above it and a sideways scroll bar when the row is wider than
        the strip. The frame may give less: the row then also scrolls down."""
        margins = self.layout().contentsMargins()
        top = self.relative.sizeHint().height() if self.relative.isVisibleTo(self) else 0
        row = self.row_widget.sizeHint()
        bar = self.scroll.horizontalScrollBar().sizeHint().height() if row.width() > self.width() - 24 else 0
        return QSize(640, margins.top() + margins.bottom() + top + self.layout().spacing() + row.height() + bar)

    def minimumSizeHint(self):
        """The height of one tile, at most 120 px (the band's least): the rest scrolls."""
        tile = max([tile.sizeHint().height() for tile in self.tiles] or [96])
        return QSize(240, min(120, tile))

    # ---- the wheel scrolls sideways ----------------------------------------------------------------------------

    def eventFilter(self, watched, event):
        if watched is self.row_widget and event.type() == QEvent.Type.LayoutRequest:
            # The tiles reach their height after they are drawn (a name wraps once its tile has its width). Say so
            # then, once per height: the panel kept the height asked before, and the amounts and words under the
            # names were out of sight.
            asked = self.row_widget.sizeHint().height()
            if asked != self._asked:
                self._asked = asked
                self.updateGeometry()
        if watched is self.scroll.viewport() and event.type() == QEvent.Type.Wheel:
            across, down = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
            if across.maximum() > 0 and down.maximum() == 0 and not event.angleDelta().x():
                across.setValue(across.value() - event.angleDelta().y())
                return True
        return super().eventFilter(watched, event)

    # ---- tip cards -------------------------------------------------------------------------------------------

    def _show_card(self, tile):
        if self.pinned is not None and self.pinned is not tile:
            return   # a pinned card stays until it is closed
        if self.showing is not None and self.showing is not tile:
            self.showing.tip_card().appear(False)
        card = tile.tip_card()
        card.place(tile)
        card.appear(True)
        self.showing = tile

    def _hide_card(self, force=False):
        """Hide the card shown; a pinned one only when ``force``."""
        if self.pinned is not None and not force:
            return
        if self.showing is not None and self.showing.card is not None:
            self.showing.card.appear(False)
        if self.pinned is not None:
            QApplication.instance().removeEventFilter(self._outside)
        self.showing = self.pinned = None

    def _clicked(self, candidate_id):
        """Select the structure and pin its card open, or close the pinned card on a second click."""
        tile = next((tile for tile in self.tiles if tile.item["id"] == candidate_id), None)
        self.session.select_structure(candidate_id)
        if tile is None:
            return
        if self.pinned is tile:
            self._hide_card(force=True)
            return
        self._hide_card(force=True)
        self._show_card(tile)
        self.pinned = tile
        QApplication.instance().installEventFilter(self._outside)

    @property
    def _outside(self):
        if not hasattr(self, "_closer"):
            self._closer = _ClickOutside(self)
        return self._closer


class _ClickOutside(QWidget):
    """Closes the strip's pinned card at a click anywhere but on the strip's tiles or the card."""

    def __init__(self, strip):
        super().__init__(strip)
        self.strip = strip
        self.hide()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.MouseButtonPress and self.strip.pinned is not None:
            spot = event.globalPosition().toPoint()
            inside = [self.strip.pinned, self.strip.pinned.card] + self.strip.tiles
            if not any(widget is not None and widget.isVisible() and
                       QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size()).contains(spot) for widget in inside):
                self.strip._hide_card(force=True)
        return False

