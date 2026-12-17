"""Upload scheme from image: a photo or screenshot of a lab notebook page, read as fast as the API allows, then drawn
as a scheme with "Is this correct?" before anything is added.

``SchemeImageDialog`` is ``consult_widgets.SchemePictureDialog`` (the picture, the call, the review table and the
``scheme.txt`` text it emits) with a confirmation in front of the table: the reaction drawn as a chemist writes it,
starting materials, then the arrow with the reagents and catalysts over it and the solvent and conditions under it, then
the products, each compound with its amount, and Accept, Edit and Cancel. Edit opens the table, whose changes redraw the
scheme at once. Nothing reaches the experiment before Accept, and Accept waits until every compound kept has a
structure nobody has to settle. For speed: the fast model (``scheme_picture.CALL``) and the page sent as a JPEG (a
photo as a PNG is several times the bytes, which is upload time on a slow network).
"""
from __future__ import annotations

from PySide6.QtCore import QBuffer, QIODevice, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ... import ai_services
from ..theme import COLORS, GAP, GAP_LARGE, set_role
from .consult_widgets import SchemePictureDialog, structure_picture

LONG_EDGE = 1568      # px: the size the model reads a picture at; more is only upload time
JPEG_QUALITY = 85     # handwriting stays sharp at it
OVER, UNDER = ("reagent", "catalyst"), ("solvent",)   # what stands over and under the arrow
SHOWN_CONDITIONS = ("temperature", "time", "light", "atmosphere")


def jpeg(image: QImage) -> tuple[bytes, str]:
    """The page as the API takes it fastest: no larger than ``LONG_EDGE`` on its long edge, on white (a JPEG has no
    transparency), as a JPEG."""
    if max(image.width(), image.height()) > LONG_EDGE:
        image = image.scaled(LONG_EDGE, LONG_EDGE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    flat = QImage(image.size(), QImage.Format.Format_RGB32)
    flat.fill(QColor("white"))
    painter = QPainter(flat)
    painter.drawImage(0, 0, image)
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    flat.save(buffer, "JPG", JPEG_QUALITY)
    return bytes(buffer.data()), "image/jpeg"


class Arrow(QWidget):
    """The reaction arrow, as wide as the words over and under it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 16)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(COLORS["text"]), 1.6))
        y, end = self.height() / 2, self.width() - 2.
        painter.drawLine(QPointF(2, y), QPointF(end, y))
        painter.drawLine(QPointF(end - 9, y - 5), QPointF(end, y))
        painter.drawLine(QPointF(end - 9, y + 5), QPointF(end, y))


def _amount(compound: dict) -> str:
    equivalents = f"{compound['equivalents']:g} equiv" if compound["equivalents"] is not None else ""
    return ", ".join(filter(None, [compound["amount"], equivalents]))


def _named(compound: dict) -> str:
    """A compound as it stands by the arrow: its name with its amount, a "?" when its structure is still to settle."""
    amount = _amount(compound)
    return (compound["name"] or compound["listed"] or "unnamed") + (f" ({amount})" if amount else "") + (
        " ?" if compound["flagged"] or not compound["listed"] else "")


class SchemeImageDialog(SchemePictureDialog):
    """Upload scheme from image: read, then drawn and confirmed (see the module)."""

    TITLE, READ_WORDS = "Upload scheme from image", "Read the page"
    DOES = "The LLM reads its compounds, amounts and conditions in a few seconds"
    THEN = "You see the scheme it read and say whether it is correct before anything is added."

    def __init__(self, session=None, parent: QWidget | None = None, client=None):
        super().__init__(session, parent, client)
        self.setWindowTitle(self.TITLE)
        self._editing = False
        beside = self.review.parentWidget().layout()     # the picture, then what was read
        beside.removeWidget(self.review)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP_LARGE)
        self.confirm = QWidget()
        box = QVBoxLayout(self.confirm)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(GAP)
        box.addWidget(set_role(QLabel("Is this correct?"), "sectionTitle"))
        self.drawing = QWidget()
        self.row = QHBoxLayout(self.drawing)
        self.row.setSpacing(GAP_LARGE)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.drawing)
        scroll.setMinimumHeight(220)
        box.addWidget(scroll)
        self.extra = set_role(QLabel(), "muted")      # the internal standard, the workup, other conditions
        self.extra.setWordWrap(True)
        box.addWidget(self.extra)
        self.settle = QLabel()
        self.settle.setWordWrap(True)
        self.settle.setStyleSheet(f"color: {COLORS['red']}")
        box.addWidget(self.settle)
        answers = QHBoxLayout()
        self.accept_button = set_role(QPushButton("Accept"), "primary")
        self.accept_button.clicked.connect(self.add)
        self.edit_button = set_role(QPushButton("Edit"), "secondary")
        self.edit_button.clicked.connect(self.edit)
        self.cancel_button = set_role(QPushButton("Cancel"), "secondary")
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.accept_button, self.edit_button, self.cancel_button):
            answers.addWidget(button)
        answers.addStretch(1)
        box.addLayout(answers)
        column.addWidget(self.confirm)
        column.addWidget(self.review, 1)
        self.table.setMinimumHeight(300)     # once Edit shows it, the window grows to hold it under the drawing
        beside.addWidget(right, 5)
        self.confirm.hide()

    def take(self, image: QImage) -> bool:
        if not super().take(image):
            return False
        self.picture = jpeg(image)
        return True

    def read(self):
        super().read()
        if self.handle is not None and self.outcome is None:
            self.status.setText(f"Sent to {ai_services.name()}; reading the page…")

    def _show(self):
        super()._show()
        self.add_button.hide()       # Accept, by the drawing, takes its place

    def _answered(self, outcome):
        fresh = self._reviewed is not outcome
        super()._answered(outcome)
        if fresh:
            self.review.setVisible(self._editing)
            self.confirm.show()

    def edit(self):
        """Show the table (or hide it again): each field can be changed there, and the drawing follows."""
        self._editing = not self._editing
        self.review.setVisible(self._editing)
        self.edit_button.setText("Done editing" if self._editing else "Edit")
        self._usable()

    def _usable(self):
        super()._usable()
        self.accept_button.setEnabled(self.add_button.isEnabled())
        open_ = [compound for compound in self._used() if compound["flagged"] or not compound["listed"]]
        self.settle.setText("" if not open_ else
                            f"{len(open_)} compound{'' if len(open_) == 1 else 's'} marked ? still need{'s' if len(open_) == 1 else ''} "
                            "a structure you confirm. Press Edit, then write its SMILES, name or CAS number, click its "
                            "check once it is right, or untick Use to leave it out.")
        if not self._editing and self.outcome:
            self.status.setText(self.outcome["message"])
        self._draw()

    # the drawing

    def _draw(self):
        while self.row.count():
            widget = self.row.takeAt(0).widget()
            if widget is not None:     # out of the drawing at once; freed once the event loop runs
                widget.setParent(None)
                widget.deleteLater()
        used = self._used()
        conditions = {key: " ".join(field.text().split()) for key, field in self.fields.items()}
        self._side([c for c in used if c["role"] == "starting material"])
        self.row.addWidget(self._arrow([c for c in used if c["role"] in OVER],
                                       [_named(c) for c in used if c["role"] in UNDER]
                                       + [conditions[key] for key in SHOWN_CONDITIONS if conditions[key]]))
        self._side([c for c in used if c["role"] == "product"])
        self.row.addStretch(1)
        extra = [f"Internal standard: {_named(c)}" for c in used if c["role"] == "internal standard"]
        extra += [f"{key.capitalize()}: {conditions[key]}" for key in ("workup", "other") if conditions[key]]
        self.extra.setText("\n".join(extra))
        self.extra.setVisible(bool(extra))

    def _side(self, compounds: list[dict]):
        for place, compound in enumerate(compounds):
            if place:
                self.row.addWidget(set_role(QLabel("+"), "sectionTitle"))
            self.row.addWidget(self._compound(compound))

    def _compound(self, compound: dict) -> QWidget:
        """One compound in the drawing: its structure as the app would list it, its name as written, its amount."""
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        picture = QLabel()
        picture.setPixmap(structure_picture(compound["listed"]))
        picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        column.addWidget(picture)
        unsettled = compound["flagged"] or not compound["listed"]
        name = QLabel((compound["name"] or "unnamed") + (" ?" if unsettled else ""))
        name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if unsettled:
            name.setStyleSheet(f"color: {COLORS['red']}")
        column.addWidget(name)
        amount = set_role(QLabel(_amount(compound)), "muted")
        amount.setAlignment(Qt.AlignmentFlag.AlignCenter)
        column.addWidget(amount)
        column.addStretch(1)
        return holder

    def _arrow(self, over: list[dict], under: list[str]) -> QWidget:
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addStretch(1)
        for words, kind in (("\n".join(_named(c) for c in over), "over"), ("\n".join(under), "under")):
            label = QLabel(words)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            label.setMinimumWidth(180)
            label.setMaximumWidth(260)
            label.setObjectName(kind)
            if kind == "under":
                column.addWidget(Arrow())
            column.addWidget(label)
        column.addStretch(1)
        return holder


def open_scheme_image(parent: QWidget, session, take_text) -> SchemeImageDialog:
    """Open the dialog; ``take_text`` gets the accepted ``scheme.txt`` text. It reads by the consultation's route: the
    API key, or copy and paste."""
    dialog = SchemeImageDialog(session, parent)
    dialog.chosen.connect(take_text)
    dialog.open()
    return dialog
