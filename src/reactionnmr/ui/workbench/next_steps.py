"""The Overview panel: what happened, the mass balance, what is still open, and what to run next.

From the top: the story with "Ask about this summary",
the mass balance and the open signals (``flask_panel.FlaskPanel``), then the proposed experiments, each card with "Ask
about this".

The story is what the analysis of the selected timepoint found, in plain sentences made from the app's own results
(``findings``): what was found, with ratios; what stays uncertain and why; whether the data fit the scheme as
drawn; what was newly suggested. It needs no consultation. With it, when the consultation's second look summed
up the measurements, its paragraph, under a heading that says whose words they are.

The experiments are those the consultation proposes to tell the undecided compounds apart, the most decisive
first, one small card each: what to run, the setting that matters, and the compounds it decides between. Hovering
over a card says what each compound would show, and a click opens it in full in a window of its own
(``experiment_window``), with the compounds drawn. A click on a compound selects
it; a click on a setting that names one shift shows that position in the viewer. They are read with
``consult_widgets.advice``; they are the model's words, not results of the app, and the panel says so.

Without proposals one quiet line says why there are none (the consultation's own sentence, ``why_none``) and, when
the consultation is switched off, where it is turned on. The app's own rule-based advice (``session.next_steps()``)
is offered only then, and only in a side panel under the cards, closed until the chemist opens it with its handle and
cut to a few short lines, since in full it is long and seldom helps; a click on a line opens that advice in
the same window, with every compound it concerns and the predicted shifts that would decide it. The piece is hidden
before an analysis. The sentences and the cards each scroll inside their own part.
"""
from __future__ import annotations

import re
from collections import Counter
from html import escape

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
                               QSizePolicy, QToolTip, QVBoxLayout, QWidget)

from ..theme import GAP, GAP_LARGE, GAP_SMALL, PAD, Callout, marker_pixmap, set_role, show_if
from ... import consult
from ...result_text import PHRASES, WORDS
from . import consult_widgets, signal_links

NAMES_SHOWN = 3
BAND_HEIGHT = 380   # what the piece asks for: the story, the balance and one row of cards
TWO_COLUMNS = 520   # from this width of the sentences on, the consultation's reading stands beside the findings
COMPOUNDS_ON_A_CARD = 2
TITLE_LENGTH, LINE_LENGTH, NAME_LENGTH = 40, 46, 24   # characters on a small card before "…"; hovering gives the whole
SHIFT = re.compile(r"(-?\d+(?:\.\d+)?)\s*ppm")
NUCLEI = (("13C", r"13C|¹³C|carbon"), ("19F", r"19F|¹⁹F|fluorine"), ("31P", r"31P|³¹P|phosphorus"))   # else the shift is a ¹H one
NOTHING_OPEN = "The spectra acquired leave no listed compound open, so no further experiment is suggested."
THE_MODELS = "Suggested by the consultation, not results of the app."
GENERAL = "The app's general advice"
NO_GENERAL = "The app's rules have nothing to add for this analysis."
WORKING = "Working out the app's general advice…"
SOLVENTS = "Predicting the listed compounds in other NMR solvents (about half a minute)…"
FROM_RULES = "From rules, not from the consultation: what to run and for which compounds."
ESSENTIALS = 4        # lines of the general advice in its side panel; the rest is in its hover text
READING = "The consultation's reading"
ASKED = "Questions asked"
ASKED_HEIGHT = 84   # about four lines: the list scrolls
HAPPENED = "What happened in this reaction"   # the app's own account (the story), from the saved results, no model
FINDINGS = "Findings"                         # its title before the story is saved
CONSULTATION = "Consultation"   # the same, on the switch of a narrow place
TURN_ON = f"Store a key under {consult_widgets.WHERE_KEY} in the top row, then analyze again."
STALE = "A structure or a spectrum has changed since this analysis. Analyze again to bring it up to date."
OPEN_STATES = ("tentative", "apart", "not_checked")   # result states of a compound the spectra have not settled
# A result state as the end of a sentence about one compound, and about several.
IS = {"found": "is found", "tentative": "is possibly there", "apart": "is possibly there, sharing every signal with another compound",
      "not_found": "is not found", "not_checked": "was not checked"}
ARE = {"found": "are found", "tentative": "are possibly there", "apart": "are possibly there, sharing every signal with other compounds",
       "not_found": "are not found", "not_checked": "were not checked"}


def _short(text: str, length: int) -> str:
    return text if len(text) <= length else text[:length - 1].rstrip() + "…"


def _amount(value: float) -> str:
    return f"{value:.2g}"


def _said_of(items: list[dict], one: str, several: str) -> str:
    """What the results say of the compounds of one role in the scheme: "the product is found", "the 2 products are
    possibly there", or each by name when they differ."""
    states = {item["result"]["state"] for item in items}
    if len(items) == 1:
        return f"the {one} {IS[states.pop()]}"
    if len(states) == 1:
        return f"the {len(items)} {several} {ARE[states.pop()]}"
    return "; ".join(f"{item['name']} {IS[item['result']['state']]}" for item in items)


def essentials(found: list[dict], names: dict) -> list[str]:
    """The app's general advice (``steps``) cut to one short line each, at most ``ESSENTIALS``: what to run and for
    which compounds ("HSQC (tens of minutes): methyl (E)-cinnamate and cinnamic acid"); advice on another kind of
    measurement keeps its first words. What is not predicted to help is left out."""
    return [f"{step['run']}: {_listed(names.get(key, key) for key in step['helps'])}" if step["kind"] not in ("other", "sample")
            else f"{step['run']}: {_short(step['settles'], LINE_LENGTH)}" for step in kept(found)]


def kept(found: list[dict]) -> list[dict]:
    """The steps ``essentials`` gives a line each, in its order."""
    return [step for step in found if step["kind"] in ("experiment", "solvent") and step["helps"]
            or step["kind"] in ("other", "sample") and step["run"]][:ESSENTIALS]


def findings(structures: list[dict]) -> list[str]:
    """What the analysis found, as plain sentences made from the app's own results (``session.structures()``).

    In this order, each only when there is something to say: that the results are out of date; what was found (or
    that nothing was); what is possibly there (with its own evidence, or sharing every signal) or was not checked, each with the reason most of
    those compounds share; what was not found; whether the data fit the scheme as drawn, from the results of its
    products and starting materials; which suggested structures wait to be kept or dismissed. A compound whose
    amount was measured carries it in brackets, as a ¹H ratio. Empty before an analysis.
    """
    compared = [item for item in structures if item.get("result")]
    if not compared:
        return []
    by = {}
    for item in compared:
        by.setdefault(item["result"]["state"], []).append(item)
    measured = [item for item in compared if item["result"].get("ratio") is not None]

    def named(items):
        return _listed((item["name"] or "an unnamed structure") + (f" ({_amount(item['result']['ratio'])})" if item in measured else "")
                       for item in items)

    said = [STALE] if any(item["result"].get("stale") for item in compared) else []
    said.append(f"{WORDS['found']}: {named(by['found'])}." if by.get("found") else
                f"None of the {len(compared)} compounds compared is {PHRASES['found']}.")
    for state, lead in ((state, WORDS[state]) for state in ("tentative", "apart", "not_checked")):
        items = by.get(state, [])
        reasons = Counter(item["result"]["reason"] for item in items if item["result"].get("reason")).most_common(1)
        if not items:
            continue
        why = ""
        if reasons:
            reason, count = reasons[0]
            why = f" {reason}" if len(items) == 1 else f" Reason for {'each' if count == len(items) else f'{count} of them'}: {reason}"
        said.append(f"{lead}: {named(items)}.{why}")
    if by.get("not_found"):
        said.append(f"Not found: {named(by['not_found'])}.")
    reference = next((item["result"]["ratio_reference"] for item in measured if item["result"].get("ratio_reference")), None)
    if measured and reference:
        against = next((item["name"] for item in compared if item["id"] == reference.get("id")), "") or "the reference compound"
        said.append(f"Amounts in brackets are ¹H ratios to {against} = 1, not yields.")
    products = [item for item in compared if item.get("role") == "product"]
    if products:
        states = {item["result"]["state"] for item in products}
        lead = ("The data fit the scheme as drawn" if states == {"found"} else
                "The data do not show the product of the scheme as drawn" if states == {"not_found"} else
                "Whether the reaction went as drawn is open")
        reactants = [item for item in compared if item.get("role") == "reactant"]
        parts = [_said_of(products, "product", "products")] + ([_said_of(reactants, "starting material", "starting materials")] if reactants else [])
        said.append(f"{lead}: {'; '.join(parts)}.")
    waiting = [item for item in structures if str(item.get("origin") or "").startswith("suggested") and not item.get("kept", True)]
    if waiting:
        said.append(f"Newly suggested, to keep or dismiss under Structures: {_listed(item['name'] or 'an unnamed structure' for item in waiting)}.")
    return said


def _listed(names) -> str:
    """Names as a chemist reads a list: "A", "A and B", "A, B and C", then a count."""
    names = list(names)
    if len(names) > NAMES_SHOWN:
        names = names[:NAMES_SHOWN - 1] + [f"{len(names) - NAMES_SHOWN + 1} more"]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def shift_of(setting: str) -> float | None:
    """The shift a setting names ("irradiate 6.44 ppm" gives 6.44), or None when it names none or more than one."""
    found = SHIFT.findall(setting or "")
    return float(found[0]) if len(found) == 1 else None


def spectrum_for(session, setting: str) -> str | None:
    """The 1D spectrum of the selected timepoint on which a setting's shift lies: ¹H unless the setting names another nucleus."""
    nucleus = next((name for name, words in NUCLEI if re.search(words, setting or "", re.IGNORECASE)), "1H")
    spectra = [item for item in session.experiments(session.selected_timepoint()) if item.get("dimension") == 1]
    return next((item["id"] for item in spectra if item.get("isotopes") == [nucleus]), None)


def steps(rows: list[dict], names: dict) -> list[dict]:
    """The app's own advice rows (``session.next_steps()``) as lines to show, the one that helps most open compounds first.

    Each line is ``{"kind", "run", "settles", "detail", "checked", "helps", "rows"}`` (``rows``: the session's rows it
    was made from, for the window that shows it in full). An experiment or a solvent that helps
    in several open groups is one line; the sample's own faults (a weak map, a solvent band, a compound only LC-MS
    sees) come first; experiments come before solvents that help as many compounds; then LC-MS
    and authentic material, then advice on acquiring the same spectrum again, then what is not predicted to help.
    """
    merged, plain = {}, []
    for row in rows:
        if row["kind"] in ("experiment", "solvent") and row["run"]:
            entry = merged.setdefault((row["kind"], row["run"]), {"helps": [], "detail": [], "time": row["time"], "checked": row["checked"],
                                                                  "rows": []})
            entry["rows"].append(row)
            entry["helps"] += [identifier for identifier in row["compound_ids"] if identifier not in entry["helps"]]
            entry["detail"] += [line for line in row["details"] if line not in entry["detail"]]
        else:
            plain.append(row)
    found = []
    for (kind, run), entry in merged.items():
        helped = _listed(names.get(identifier, identifier) for identifier in entry["helps"])
        found.append({"kind": kind, "helps": entry["helps"], "detail": entry["detail"], "checked": entry["checked"], "rows": entry["rows"],
                      "run": f"{run} ({entry['time']})" if kind == "experiment" else f"{run} as the NMR solvent",
                      "settles": f"Predicted to help with {helped}." if kind == "experiment" else
                                 f"Predicted to pull a ¹H signal of {helped} clear of the other compounds' signals."})
    found.sort(key=lambda step: (-len(step["helps"]), step["kind"] != "experiment"))   # stable: the session's order within a tie
    seen, first = set(), []
    for kind in ("sample", "other", "acquisition", "solvent", "none"):
        for row in plain:
            sentence = row["sentence"]
            if sentence.split(" ", 1)[0] in ("no", "the", "a", "an"):   # the session cut it after "LC-MS: "; a compound's name keeps its case
                sentence = sentence[:1].upper() + sentence[1:]
            if row["kind"] != kind or (row["run"], sentence, row["open"]) in seen:
                continue
            seen.add((row["run"], sentence, row["open"]))
            if kind == "solvent":   # no solvent is predicted to help with this group: say for which compounds
                sentence = f"For {_listed(names.get(identifier, identifier) for identifier in row['open_ids'])}: {sentence[:1].lower() + sentence[1:]}"
            (first if kind == "sample" else found).append(   # the sample's own faults come before any further experiment
                {"kind": kind, "run": row["run"], "settles": sentence, "detail": list(row["details"]), "helps": [], "rows": [row],
                 "checked": row["checked"] or ("A rule, with no prediction behind it." if kind in ("other", "acquisition", "sample") else "")})
    return first + found


class SmallCard(QFrame):
    """One thing to run, small: its name, one line (the setting, or what it is predicted to settle) and the compounds
    it decides between, each with its marker. Hovering gives the whole of it; a click opens it in full."""
    opened = Signal()
    asked = Signal()                # "Ask about this": a question about this experiment in the pane "Ask Claude"
    compound_chosen = Signal(str)   # a compound's id
    position_chosen = Signal(float)   # the shift the line names, in ppm

    def __init__(self, title: str, line: str, compounds=(), shift: float | None = None, tip: str = "", ratio: float = 1., parent=None):
        """``compounds``: the structures it decides between, as ``session.structures()`` gives them."""
        super().__init__(parent)
        set_role(self, "card")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(f"{title}. {line}".rstrip(". "))
        self.setToolTip("\n".join(filter(None, [tip, "Click to open."])))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(GAP_LARGE, GAP, GAP_LARGE, GAP)
        layout.setSpacing(GAP_SMALL)
        self.title = QLabel(_short(title, TITLE_LENGTH))
        set_role(self.title, "cardTitle")
        layout.addWidget(self.title)
        self.shift = shift
        self.line = QLabel()
        if shift is not None:   # the line names one shift: a click shows that position in the viewer
            self.line.setText(f'<a href="#">{escape(_short(line, LINE_LENGTH))}</a>')
            self.line.linkActivated.connect(lambda _link: self.position_chosen.emit(self.shift))
        else:
            self.line.setTextFormat(Qt.TextFormat.PlainText)
            self.line.setText(_short(line, LINE_LENGTH))
            set_role(self.line, "muted")
        self.line.setVisible(bool(line))
        layout.addWidget(self.line)
        self.names = {}   # a compound's id -> the label with its name
        compounds = list(compounds)
        for place, structure in enumerate(compounds[:COMPOUNDS_ON_A_CARD]):
            row = QHBoxLayout()
            row.setSpacing(GAP_SMALL)
            mark = QLabel()
            mark.setPixmap(marker_pixmap(structure["marker"], size=11, ratio=ratio))
            row.addWidget(mark)
            name = self.names[structure["id"]] = QLabel(f'<a href="{escape(structure["id"])}">{escape(_short(structure["name"], NAME_LENGTH))}</a>')
            name.setToolTip("Select this compound")
            name.linkActivated.connect(self.compound_chosen.emit)
            row.addWidget(name)
            if place == COMPOUNDS_ON_A_CARD - 1 and len(compounds) > COMPOUNDS_ON_A_CARD:
                row.addWidget(set_role(QLabel(f"and {len(compounds) - COMPOUNDS_ON_A_CARD} more"), "caption"))
            row.addStretch(1)
            layout.addLayout(row)
        layout.addStretch(1)
        self.ask = set_role(QLabel('<a href="ask">Ask about this</a>'), "caption")
        self.ask.setToolTip("Ask the LLM a follow-up question about this experiment")
        self.ask.linkActivated.connect(lambda _link: self.asked.emit())
        layout.addWidget(self.ask)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.opened.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.opened.emit()
        else:
            super().keyPressEvent(event)


class CardRow(QScrollArea):
    """Small cards side by side at their own width, scrolled sideways when there are more than fit, and up and down
    where the place is lower than a card."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.viewport().setAutoFillBackground(False)
        holder = QWidget()
        self.row = QHBoxLayout(holder)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(GAP)
        self.row.addStretch(1)
        self.setWidget(holder)
        holder.setAutoFillBackground(False)   # after setWidget, which switches it on: the cards stand on the band

    def add(self, card):
        self.row.insertWidget(self.row.count() - 1, card, 0, Qt.AlignmentFlag.AlignTop)
        card.show()   # at once, so that the row's size counts it in this same turn

    def sizeHint(self):
        wanted = self.widget().sizeHint()
        return QSize(wanted.width(), wanted.height() + self.horizontalScrollBar().sizeHint().height())

    def minimumSizeHint(self):
        return QSize(160, 56)

    def eventFilter(self, watched, event):
        # A scroll area follows its content's layout only for its scroll bars; its own height must follow too.
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(watched, event)


def story_html(items, names) -> str:
    """Sentences of the story (``[(place, item)]``) as rich text: one paragraph each, the headline in bold, each
    compound the sentence names a link to it, a sentence about signals ending in a link that shows them."""
    paragraphs = []
    for place, item in items:
        text, links = escape(item["text"]), {}
        for number, identifier in enumerate(sorted(set(item.get("compounds") or ()), key=lambda key: -len(names.get(key, "")))):
            name = escape(names.get(identifier, ""))
            if name and name in text:   # longest names first, through tokens: "Wittig reagent" inside "Wittig reagent (unreacted)"
                text = text.replace(name, f"\x00{number}\x00", 1)
                links[f"\x00{number}\x00"] = f'<a href="compound:{identifier}">{name}</a>'
        for token, link in links.items():
            text = text.replace(token, link)
        if item.get("signals"):
            text += f' <a href="signals:{place}">Show them</a>'
        paragraphs.append(f"<b>{text}</b>" if item.get("kind") == "headline" else text)
    return "".join(f'<p style="margin: 0 0 {GAP_SMALL}px 0;">{text}</p>' for text in paragraphs)


def amount_tip(flask, identifier) -> str:
    """A compound's amount with its basis, from the flask's rows (a form's from its parent's): "0.18 per DMC-2 (4-O-
    methyldavidigenin) by NMR (2 signals, spread 12 %)"; without an amount, why."""
    basis = flask.get("basis") or {}
    for row in flask.get("rows") or ():
        if row["id"] == identifier or identifier in {form["id"] for form in row.get("forms") or ()}:
            if row.get("amount") is None:
                return f"{row['name']}: no amount" + (f" ({row['how']})" if row.get("how") else "")
            return f"{row['name']}: {row['amount']:.2f} {basis.get('short', '')} {row.get('how') or ''}".rstrip()
    return "Not in the flask at this timepoint"


class Sentences(QScrollArea):
    """The sentences of the band: the app's findings and, when there is one, the consultation's reading under its own
    heading. Where there is width for two columns they stand side by side; in a narrower place one is shown at a
    time, chosen with a switch, so that neither is below the other out of sight. They scroll when they are taller
    than their place. A wrapped label's height depends on its width, which a scroll area does not ask its content
    for, so it is worked out here."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        holder = QWidget()
        self.rows = QVBoxLayout(holder)
        self.rows.setContentsMargins(0, 0, GAP, 0)
        self.rows.setSpacing(GAP_SMALL)
        self.switch = QWidget()   # in a narrow place: which of the two is shown
        switch = QHBoxLayout(self.switch)
        switch.setContentsMargins(0, 0, 0, 0)
        switch.setSpacing(GAP_SMALL)
        self.choice = QButtonGroup(self)
        for words, tip in (("Findings", "What the app's analysis found"), (CONSULTATION, READING + ": the model's words, not results of the app")):
            button = set_role(QPushButton(words), "segment")   # short words: the two must fit the narrowest place
            button.setCheckable(True)
            button.setChecked(words == "Findings")
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False: self.fit())
            self.choice.addButton(button)
            switch.addWidget(button)
        switch.addStretch(1)
        self.rows.addWidget(self.switch)
        self.blocks = QHBoxLayout()
        self.blocks.setSpacing(PAD)
        self.rows.addLayout(self.blocks)
        self.found, self.found_title, self.summary = self._block(FINDINGS)
        self.cautions = Callout(role="warning")   # the story's cautions, set apart above it
        self.cautions.label.setTextFormat(Qt.TextFormat.RichText)
        self.cautions.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.cautions.hide()
        self.found.layout().insertWidget(1, self.cautions)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.heard, self.heard_title, self.reading = self._block(READING)
        self.heard.setToolTip("The consultation's own summary of what the measurements show: the model's words, not results of the app.")
        self.has_reading = False
        self.rows.addStretch(1)
        self.setWidget(holder)
        holder.setAutoFillBackground(False)

    def _block(self, title: str) -> tuple[QWidget, QLabel, QLabel]:
        block = QWidget()
        layout = QVBoxLayout(block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP_SMALL)
        heading = set_role(QLabel(title), "cardTitle")
        layout.addWidget(heading)
        label = QLabel()
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setAccessibleName(title)
        layout.addWidget(label)
        layout.addStretch(1)
        self.blocks.addWidget(block, 1)
        return block, heading, label

    def set_texts(self, summary: str, reading: str, story=(), names=None):
        """The app's account and the consultation's reading. With a ``story`` the account is it, titled HAPPENED: its
        cautions in a box above, each compound's name a link (``compound:<id>``), a sentence about signals with a
        link that shows them (``signals:<n>``, n its place in ``story``); without, the findings as plain lines."""
        cautions = [(place, item) for place, item in enumerate(story) if item.get("kind") == "caution"]
        rest = [(place, item) for place, item in enumerate(story) if item.get("kind") != "caution"]
        self.found_title.setText(HAPPENED if story else FINDINGS)
        self.cautions.label.setText(story_html(cautions, names or {}))
        self.cautions.setVisible(bool(cautions))
        self.summary.setTextFormat(Qt.TextFormat.RichText if story else Qt.TextFormat.PlainText)
        self.summary.setText(story_html(rest, names or {}) if story else summary)
        reading_html, reading_links = signal_links.linkify_signals(reading)
        self.reading.setTextFormat(Qt.TextFormat.RichText if reading_links else Qt.TextFormat.PlainText)
        self.reading.setText(reading_html if reading_links else reading)
        self.has_reading = bool(reading)
        self.fit()

    def fit(self):
        """Lay the sentences out for the width there is, and give them the height their wrapped lines need."""
        width = max(self.viewport().width(), 160)
        one_at_a_time = self.has_reading and width < TWO_COLUMNS
        shown = self.choice.checkedButton().text() if one_at_a_time else ""
        self.switch.setVisible(one_at_a_time)
        self.found_title.setVisible(not one_at_a_time)   # the switch carries the two headings
        self.heard_title.setVisible(not one_at_a_time)
        self.found.setVisible(shown != CONSULTATION)
        self.heard.setVisible(self.has_reading and shown != "Findings")
        height = self.rows.heightForWidth(width) if self.rows.hasHeightForWidth() else self.rows.sizeHint().height()
        self.widget().setMinimumHeight(height)
        self.setFixedHeight(height + 2 * self.frameWidth())   # in the Overview's own scroll area: as high as its sentences

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def minimumSizeHint(self):
        return QSize(160, 40)


class NextSteps(QWidget):
    """The frame's piece of the band at the foot of the window: the findings of the selected timepoint's analysis, the
    consultation's reading of them when it gave one, and what to run next. Hidden until that timepoint has been analyzed."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.cards = []   # the consultation's experiments
        self.rows = []    # the lines of the app's general advice in the side panel, when the consultation proposed nothing
        self.proposed = []
        self._window = None   # the one window that shows an experiment in full (experiment_window), made at the first click
        self._kept = []       # the general advice's steps behind the side panel's lines, in their order
        parts = QVBoxLayout(self)
        parts.setContentsMargins(PAD, GAP, PAD, GAP)
        parts.setSpacing(GAP_LARGE)
        self.sentences = Sentences()
        self.summary, self.reading, self.heard = self.sentences.summary, self.sentences.reading, self.sentences.heard
        self.story, self.texts = [], None   # texts: (findings, reading, names), shown with the story
        for label in (self.summary, self.sentences.cautions.label):   # a compound's name selects it everywhere
            label.linkActivated.connect(self._story_link)
            label.linkHovered.connect(self._story_hover)
            signal_links.install_preview(label, self.session)
        self.reading.linkActivated.connect(self._story_link)
        signal_links.install_preview(self.reading, self.session)
        # The two parts share the width 5 : 6 whatever they hold, so a short quiet line does not hand its room to the sentences.
        self.sentences.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        left = QWidget()   # the sentences, and under them the questions asked about signals
        left.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP_SMALL)
        column.addWidget(self.sentences, 1)
        self.follow = set_role(QPushButton("Ask about this summary"), "secondary")
        self.follow.setToolTip("Ask the LLM a follow-up question about what happened in this reaction")
        self.follow.clicked.connect(self.ask_summary)
        column.addWidget(self.follow, 0, Qt.AlignmentFlag.AlignLeft)
        self.asked_title = set_role(QLabel(ASKED), "cardTitle")
        self.asked_title.setToolTip("Every question asked about signals, newest first: a click opens its answer as it was shown "
                                    "and selects its signals in the spectra.")
        column.addWidget(self.asked_title)
        self.asked = QListWidget()
        self.asked.setMaximumHeight(ASKED_HEIGHT)
        self.asked.itemClicked.connect(lambda item: self.session.open_question(item.data(Qt.ItemDataRole.UserRole)))
        column.addWidget(self.asked)
        parts.addWidget(left)
        from .flask_panel import FlaskPanel   # the mass balance and what is still open
        self.flask = FlaskPanel(session)
        parts.addWidget(self.flask)
        self.run_part = QWidget()
        self.run_part.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        run = QVBoxLayout(self.run_part)
        run.setContentsMargins(0, 0, 0, 0)
        run.setSpacing(GAP_SMALL)
        run.addWidget(set_role(QLabel("Next experiments"), "cardTitle"))
        top = QHBoxLayout()
        top.setSpacing(GAP)
        self.source = set_role(QLabel(), "caption")   # whose suggestions the cards are
        self.source.setWordWrap(True)
        top.addWidget(self.source, 1)
        self.handle = set_role(QPushButton(), "ghost")   # opens and closes the side panel of the general advice
        self.handle.setCheckable(True)
        self.handle.setToolTip("Show or hide the app's general advice, from rules")
        self.handle.toggled.connect(self._side_shown)
        top.addWidget(self.handle, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        run.addLayout(top)
        self.note = QLabel()   # the quiet line, when nothing is proposed
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        set_role(self.note, "muted")
        run.addWidget(self.note)
        self.scroll = CardRow()
        run.addWidget(self.scroll)
        run.addStretch(1)
        parts.addWidget(self.run_part)
        parts.addStretch(1)
        self.side = set_role(QFrame(), "panel")
        side = QVBoxLayout(self.side)
        side.setContentsMargins(GAP_LARGE, GAP, GAP_LARGE, GAP)
        side.setSpacing(GAP_SMALL)
        heading = set_role(QLabel(GENERAL), "cardTitle")
        heading.setToolTip(FROM_RULES)
        side.addWidget(heading)
        lines = QScrollArea()   # the band is low: the lines scroll inside the panel
        lines.setWidgetResizable(True)
        lines.setFrameShape(QFrame.Shape.NoFrame)
        lines.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lines.viewport().setAutoFillBackground(False)
        self.side_lines = QLabel()   # one link per line: a click opens that advice in full
        self.side_lines.setWordWrap(True)
        self.side_lines.setTextFormat(Qt.TextFormat.RichText)
        self.side_lines.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.side_lines.linkActivated.connect(lambda href: self.open_advice(self._kept[int(href)]))
        self.side_lines.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        lines.setWidget(self.side_lines)
        self.side_lines.setAutoFillBackground(False)
        side.addWidget(lines, 1)
        self.side.hide()   # closed until the chemist opens it
        parts.addWidget(self.side)
        session.question_opened.connect(self._open_asked)
        session.changed.connect(self._changed)
        session.timepoint_selected.connect(self.refresh)
        session.finished.connect(self.refresh)   # a consultation that proposed experiments and no structure changes neither
        self.refresh()

    def sizeHint(self):
        return QSize(720, BAND_HEIGHT)

    def minimumSizeHint(self):
        return QSize(360, 96)

    def show_position(self, setting: str, shift: float):
        """Show the shift a setting names in the viewer, on the spectrum of the nucleus it speaks of."""
        spectrum = spectrum_for(self.session, setting)
        if spectrum:
            self.session.select_peak(spectrum, {"ppm": shift, "ppm2": None})

    def experiment_window(self):
        """The window that shows one experiment in full, made at the first click with the main window as its parent,
        so it is never a window of its own on the desktop; later clicks replace what it shows. When the chemist has
        floated the panel out, the band's window is the floating dock, which may be closed or docked again: the
        dialog then belongs to the window the dock belongs to."""
        if self._window is None:
            from PySide6.QtWidgets import QDockWidget
            from .experiment_window import ExperimentWindow
            owner = self.window()
            if isinstance(owner, QDockWidget) and owner.parentWidget() is not None:
                owner = owner.parentWidget().window()
            self._window = ExperimentWindow(owner)
            self._window.compound_chosen.connect(self.session.select_structure)
        return self._window

    def open_advice(self, step: dict):
        """A line of the app's general advice (a ``steps`` entry) in full."""
        self.experiment_window().show_advice(step["rows"], {item["id"]: item for item in self.session.structures()})

    def open_proposal(self, experiment: dict):
        """An experiment the consultation proposed, in full."""
        self.experiment_window().show_proposal(experiment, {item["id"]: item for item in self.session.structures()})

    def _side_shown(self, shown: bool):
        """Open or close the side panel of the general advice; the handle's arrow points the way it will go. The
        advice is read from the session only while the panel is open: working it out took most of the 2 to 7 s an
        experiment took to open on one laptop, and most chemists never open the panel.
        Opening it also has the compounds predicted in other NMR solvents, for the solvent advice, once per list."""
        if shown:
            self.session.predict_solvents()
            self._read_general()
        self.side.setVisible(shown)
        self.handle.setText(f"{GENERAL} {'›' if shown else '‹'}")

    def _read_general(self, waited: bool = False):
        """The app's general advice, cut to its essentials, into the side panel. The session works it out on a worker
        thread (``next_steps(wait=False)``) and says ``changed("next steps")`` when it is there; until then the panel
        says it is being worked out, so the window never waits for it."""
        structures = {item["id"]: item for item in self.session.structures()}
        names = {key: item["name"] for key, item in structures.items()}
        found = steps(self.session.next_steps(wait=False), names)
        self._kept, lines = kept(found), essentials(found, names)
        self.rows = lines + ([SOLVENTS] if self.session.predicting_solvents else [])
        shown = ([f'<a href="{place}">· {escape(line)}</a>' for place, line in enumerate(lines)]
                 + [f"· {escape(line)}" for line in self.rows[len(lines):]])
        self.side_lines.setText("<br>".join(shown) or escape(NO_GENERAL if waited else WORKING))
        self.side_lines.setToolTip("\n\n".join("\n".join(filter(None, [step["run"], step["settles"], *step["detail"], step["checked"]]))
                                               for step in found))

    def _open_asked(self, record_id):
        consult_widgets.open_asked(self.session, record_id, self.window())

    def _changed(self, kind):
        if kind in ("questions", "results", "structures", "spectra"):
            self.list_questions()
        if kind in ("results", "structures"):
            self.refresh()
        elif kind == "next steps" and self.side.isVisible():
            self._read_general(waited=True)
        elif kind == "story":
            self._tell_story()

    def list_questions(self):
        """The questions asked about signals, newest first, one line each with its date; a stale one says so."""
        self.asked.clear()
        for item in self.session.questions_asked():
            line = QListWidgetItem(f"{item['line']}   {item['created_at'][:10]}" + ("   (from before a change)" if item["stale"] else ""))
            line.setData(Qt.ItemDataRole.UserRole, item["id"])
            line.setToolTip("The spectra or the listed structures have changed since this was answered." if item["stale"] else item["line"])
            self.asked.addItem(line)
        shown = bool(self.asked.count())
        self.asked_title.setVisible(shown)
        self.asked.setVisible(shown)

    def ask_summary(self):
        """A question about the summary in the pane "Ask Claude", sent with the story's sentences."""
        text = "\n".join(item["text"] for item in self.story) or self.summary.text()
        consult_widgets.request_question(self.session, {"kind": "summary", "title": "the summary", "name": "Summary", "text": text})

    def _story_link(self, link: str):
        """A compound's name selects it in the viewers, the bank and the flask; "Show them" shows the signals;
        a ``jump:`` signal link opens its spectrum and zooms to it."""
        if link.startswith("jump:"):
            data = signal_links.decode_jump(link)
            if data:
                exp_id, peak = signal_links.resolve_experiment(self.session, data["kind"], data["pos"], experiment_id=data.get("exp"))
                if exp_id:
                    self.session.jump_to_signal(exp_id, peak)
            return
        kind, _, what = link.partition(":")
        if kind == "compound":
            self.session.focus(what)
        elif kind == "signals" and what.isdigit() and int(what) < len(self.story):
            self.session.focus_signals(self.story[int(what)]["signals"])

    def _story_hover(self, link: str):
        """Over a compound's name: its amount and what it is measured against (the flask's row), or that it has none."""
        if not link.startswith("compound:"):
            QToolTip.hideText()
            return
        QToolTip.showText(QCursor.pos(), amount_tip(self.session.composition(wait=False) or {}, link.partition(":")[2]), self.summary)

    _stale = False   # a refresh came while the Overview was closed: it is made when the Overview is shown

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def _tell_story(self):
        """The story, once the session has read it on a worker thread (``changed("story")``); the findings until then."""
        if self.texts is None:
            return
        self.story = self.session.story(wait=False) or []
        summary, reading, names = self.texts
        self.sentences.set_texts(summary, reading, self.story, names)
        QTimer.singleShot(0, self.sentences, self.sentences.fit)   # once the layout has taken the new lines

    def refresh(self):
        """Read the results and the proposals again; called when results or structures change or another timepoint is
        selected. While something above it hides it (the Overview closed), only when it is shown: the story, the
        advice and the readings held the window up to 0.3 s at each change during an analysis with the Overview closed
        (offscreen probe on a cluster node). Hidden by itself (nothing compared yet) it still reads, so it
        can show itself."""
        if not self.isVisible() and not self.isHidden():
            self._stale = True
            return
        self._stale = False
        for widget in self.cards:
            widget.setParent(None)
            widget.deleteLater()
        self.cards, self.rows = [], []
        listed = self.session.structures()
        structures = {item["id"]: item for item in listed}
        compared = [item for item in listed if item.get("result")]
        self.list_questions()
        show_if(self, bool(compared))   # not setVisible: before the frame holds this piece, that would show it as a window
        if not compared:
            self.proposed = []
            return
        self.summary.setToolTip("\n".join(f"{item['name']}: {item['result']['word']}. {item['result']['reason']}" for item in compared))
        heard = consult_widgets.advice(self.session.store)
        # under the model's reading, what it took each distinctive unexplained signal for (nothing skipped)
        explained = consult.explained_lines(self.session.store, {key: item["name"] for key, item in structures.items()})
        asked = consult.request_lines(self.session.store)   # the data the model asked for and what it was given
        # its word and amount for each listed compound it judged, beside the app's own (the rule's word leads elsewhere)
        judged = consult.reading_lines(self.session.store, {key: item["name"] for key, item in structures.items()})
        self.texts = ("\n".join(findings(listed)), "\n\n".join(filter(None, [
            " ".join(filter(None, [heard["findings"], heard["scheme_differs"]])), "\n".join(judged), "\n".join(explained), "\n".join(asked)])),
            {key: item["name"] for key, item in structures.items()})
        self._tell_story()
        self.proposed = heard["experiments"]
        ratio = self.devicePixelRatioF()
        for experiment in self.proposed:
            setting = experiment.get("setting", "")
            settled = [structures[key] for key in experiment["settles"] if key in structures]
            shows = [f"{structures[key]['name'] if key in structures else key}: {experiment['shows'].get(key, '')}".rstrip(": ")
                     for key in experiment["settles"]]
            title = experiment["experiment"][:1].upper() + experiment["experiment"][1:]
            card = SmallCard(title, setting, settled, shift_of(setting) if spectrum_for(self.session, setting) else None,
                             "\n".join([" · ".join(filter(None, [title, setting])), *shows]), ratio)
            card.compound_chosen.connect(self.session.select_structure)
            card.position_chosen.connect(lambda shift, setting=setting: self.show_position(setting, shift))
            card.opened.connect(lambda experiment=experiment: self.open_proposal(experiment))
            card.asked.connect(lambda experiment=experiment, title=title, shows=shows: consult_widgets.request_question(
                self.session, {"kind": "experiment", "title": title, "name": title,
                               "text": "\n".join([" · ".join(filter(None, [title, experiment.get("setting", "")])), *shows])}))
            self.scroll.add(card)
            self.cards.append(card)
        # By state, not by word: an analysis from LC-MS alone says "Mass seen" or "Same mass as ..." in states that stay open.
        still_open = any(item["result"]["state"] in OPEN_STATES for item in compared)
        offered = still_open and not self.proposed   # the general advice: only when the consultation proposed nothing
        self.rows = []
        self.handle.setVisible(offered)
        if not offered:
            self.handle.setChecked(False)
        self._side_shown(self.handle.isChecked())   # read again only while the panel is open
        self.scroll.setVisible(bool(self.cards))
        self.scroll.updateGeometry()
        self.source.setText(THE_MODELS if self.cards else "")
        self.source.setVisible(bool(self.source.text()))
        # Nothing proposed can mean that nothing is open, or that no consultation looked: say which. Why none looked is
        # the consultation's sentence; where its key goes is added here, since only the key route without a key needs it.
        if self.cards:
            self.note.setText("")
        elif not still_open:
            self.note.setText(NOTHING_OPEN)
        else:
            switched_off = consult_widgets.chosen() != consult_widgets.mode()   # the key route, no key stored
            self.note.setText(" ".join(filter(None, [heard["why_none"], TURN_ON if switched_off else ""])))
        self.note.setVisible(bool(self.note.text()))
        self.note.setToolTip(self.note.text())
