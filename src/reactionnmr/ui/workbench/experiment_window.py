"""One suggested experiment in full: the window a click on a row or card of "Next experiments" opens.

It shows the experiment and its setting with the whole text; every open compound it
concerns with its drawing, marker, name and current result; for each, the predicted signals that would decide it and
the nearest signal of another listed compound (how far apart, in prediction errors), or for another NMR solvent where
the signal lies now, beside what, and how far clear it is predicted there; and what that kind of advice was tested on.
A proposal of the consultation shows the model's words and what each compound would show.

One window per band: another click replaces what it shows. Its parent is the band's own window, so it never shows as a
window of its own on the desktop, and it is shown only once its content is in place.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..theme import BOND_SMALL, GAP, GAP_LARGE, GAP_SMALL, PAD, draw_structure, marker_pixmap, set_role

NUCLEI = {"HSQC": ("¹H", "¹³C"), "HMBC": ("¹H", "¹³C"), "COSY": ("¹H", "¹H"), "¹³C": ("¹³C",)}
FROM_MODEL = "Suggested by the consultation, not a result of the app; not checked."
SIZE = QSize(620, 680)


def place(peak, nuclei=("¹H", "¹³C")) -> str:
    """A predicted position with its nuclei: "¹H 3.81 / ¹³C 166.0 ppm", "¹H 7.26 ppm"; "" when there is none."""
    if not peak:
        return ""
    values = [peak["ppm"]] + ([peak["ppm2"]] if peak.get("ppm2") is not None else [])
    labels = list(nuclei) + ["¹³C"] * len(values)
    return " / ".join(f"{label} {value:.{1 if label == '¹³C' else 2}f}" for label, value in zip(labels, values)) + " ppm"


def signal_lines(row: dict, identifier: str, names: dict) -> list[str]:
    """The sentences for one compound's deciding signals in one advice row."""
    lines = []
    for signal in row.get("signals", []):
        if signal["candidate_id"] != identifier:
            continue
        what = f" ({signal['what']})" if signal.get("what") else ""
        if row["kind"] == "solvent":
            now = signal.get("now") or {}
            beside = now.get("with")
            clear = f"{signal['gap']:.2f} ppm clear of the other compounds" if signal.get("gap") is not None else "clear of every other compound"
            line = f"In {row['run']}: ¹H {signal['peak']['ppm']:.2f} ppm{what}, {clear}."
            if beside:
                line += (f" Now at {now['ppm']:.2f} ppm, {now['gap']:.2f} ppm from {names.get(beside['candidate_id'], 'another compound')}'s "
                         f"{beside['what'] or 'signal'} at {beside['ppm']:.2f} ppm.")
            lines.append(line)
            continue
        nuclei = NUCLEI.get(row["run"], ("¹H", "¹³C"))
        line = f"{row['run']}: {place(signal.get('peak'), nuclei) or 'a signal'}{what}."
        nearest = signal.get("nearest")
        if nearest:
            line += (f" Nearest other signal: {names.get(nearest['candidate_id'], 'another compound')}'s {nearest['what'] or 'signal'} at "
                     f"{place(nearest.get('peak'), nuclei)}, {signal['margin']:.1f} prediction errors away.")
        elif signal.get("peak"):
            line += " No other listed compound predicts a signal there."
        lines.append(line)
    return lines


class ExperimentWindow(QDialog):
    """The window; ``show_advice`` or ``show_proposal`` puts content in and shows it."""
    compound_chosen = Signal(str)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setModal(False)
        self.resize(SIZE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, PAD, PAD, PAD)
        outer.setSpacing(GAP)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.close_button)
        outer.addLayout(bottom)
        self.body = None
        self.texts = []   # every sentence shown, in order (read by tests and for the accessible description)

    # ---- content ------------------------------------------------------------------------------------------

    def _start(self, title: str):
        self.setWindowTitle(title)
        self.texts = []
        self.body = QWidget()
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(0, 0, GAP, 0)
        self.layout_.setSpacing(GAP_SMALL)
        self._label(title, "sectionTitle")

    def _label(self, text: str, role: str = "", indent: int = 0):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if indent:
            label.setIndent(indent)
        if role:
            set_role(label, role)
        self.layout_.addWidget(label)
        self.texts.append(text)
        return label

    def _heading(self, text: str):
        self.layout_.addSpacing(GAP)
        self._label(text, "cardTitle")

    def _compound(self, structure: dict | None, identifier: str):
        """A compound's drawing, marker, name (a click selects it) and current result word."""
        row = QHBoxLayout()
        row.setSpacing(GAP)
        if structure is None:
            self._label(identifier)
            return
        drawing = draw_structure(structure.get("molblock") or "", structure.get("smiles") or "", bond=BOND_SMALL)
        if drawing.svg:
            # drawn once into a picture: a QSvgWidget rendered the SVG again on every paint of the scrolled window
            ratio, size = self.devicePixelRatioF(), QSize(round(drawing.width), round(drawing.height))
            drawn = QPixmap(size * ratio)
            drawn.setDevicePixelRatio(ratio)
            drawn.fill(Qt.GlobalColor.transparent)
            painter = QPainter(drawn)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            QSvgRenderer(drawing.svg).render(painter, QRectF(0, 0, size.width(), size.height()))
            painter.end()
            picture = QLabel()
            picture.setPixmap(drawn)
            picture.setFixedSize(size)
            row.addWidget(picture, 0, Qt.AlignmentFlag.AlignTop)
        mark = QLabel()
        mark.setPixmap(marker_pixmap(structure.get("marker", 0), size=12, ratio=self.devicePixelRatioF()))
        row.addWidget(mark, 0, Qt.AlignmentFlag.AlignTop)
        name = QPushButton(structure.get("name") or identifier)
        name.setCursor(Qt.CursorShape.PointingHandCursor)
        name.setToolTip("Select this compound")
        set_role(name, "link")
        name.clicked.connect(lambda _checked=False: self.compound_chosen.emit(identifier))
        row.addWidget(name, 0, Qt.AlignmentFlag.AlignTop)
        result = structure.get("result") or {}
        verdict = set_role(QLabel(f"Now: {result.get('word', 'Not checked')}"), "muted")
        row.addWidget(verdict, 0, Qt.AlignmentFlag.AlignTop)
        row.addStretch(1)
        self.layout_.addSpacing(GAP_SMALL)
        self.layout_.addLayout(row)
        self.texts += [structure.get("name") or identifier, verdict.text()]

    def _finish(self):
        self.layout_.addStretch(1)
        self.scroll.setWidget(self.body)
        self.setAccessibleDescription(" ".join(self.texts))
        if not self.isVisible():
            self.show()
        self.raise_()
        self.activateWindow()

    def show_advice(self, rows: list[dict], structures: dict):
        """The app's own advice: ``rows`` are ``session.next_steps()`` rows of one experiment, solvent or other
        measurement (one per open group it helps); ``structures`` maps compound ids to ``session.structures()`` rows."""
        names = {key: value.get("name") or key for key, value in structures.items()}
        first = rows[0]
        title = first["run"] or ("Another NMR solvent" if first["kind"] == "solvent" else "What to run next")
        self._start(title)
        if first.get("time"):
            self._label(f"Takes {first['time']}.", "muted")
        for sentence in dict.fromkeys(row["sentence"] for row in rows if row.get("sentence")):
            self._label(sentence)
        for still_open in dict.fromkeys(row["open"] for row in rows if row.get("open")):
            self._label(f"Open now: {still_open}", "muted")
        compounds = list(dict.fromkeys(identifier for row in rows for identifier in row.get("open_ids", [])))
        if compounds:
            self._heading("The compounds it concerns")
        for identifier in compounds:
            self._compound(structures.get(identifier), identifier)
            lines = [line for row in rows for line in signal_lines(row, identifier, names)]
            helped = any(identifier in row.get("compound_ids", []) for row in rows)
            for line in lines or ["No signal of its own is predicted here." if not helped else ""]:
                if line:
                    self._label(line, indent=GAP_LARGE)
        # An experiment's or a solvent's details say per signal what the lines under each compound say: not twice.
        details = list(dict.fromkeys(line for row in rows if row["kind"] not in ("experiment", "solvent") for line in row.get("details", [])))
        if details:
            self._heading("In full")
            for line in details:
                self._label(line)
        checked = list(dict.fromkeys(row["checked"] for row in rows if row.get("checked")))
        if checked:
            self._heading("What this kind of advice was tested on")
            for line in checked:
                self._label(line, "muted")
        self._finish()

    def show_proposal(self, experiment: dict, structures: dict):
        """An experiment the consultation proposed (``consult_widgets.advice``): the model's words, then each compound
        it decides between with what it would show."""
        title = experiment["experiment"][:1].upper() + experiment["experiment"][1:]
        self._start(title)
        if experiment.get("setting"):
            self._label(experiment["setting"])
        if experiment.get("settles"):
            self._heading("The compounds it decides between")
        for identifier in experiment.get("settles", []):
            self._compound(structures.get(identifier), identifier)
            shows = experiment.get("shows", {}).get(identifier, "")
            if shows:
                self._label(shows, indent=GAP_LARGE)
        self._heading("What this kind of advice was tested on")
        self._label(FROM_MODEL, "muted")
        self._finish()
