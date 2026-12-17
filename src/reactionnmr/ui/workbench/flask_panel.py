"""The mass balance and what is still open, in the Overview panel.

The balance per input as a table (charged, found, unaccounted for), how much of the 1H integral and of the UV area the
listed compounds explain, the compounds not found, and the signals and LC-MS components still open. A click on an
open signal, or "Next open signal", selects it in its spectrum. ``evidence_html`` and ``percent`` also serve the report.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ... import composition, detailed
from .. import theme
from ..theme import COLORS, GAP, GAP_SMALL, set_role

MARKS = {"supports": "●", "consistent": "○", "silent": "–", "against": "×"}   # in every font the report may be set in
MARK_WORDS = {"supports": "seen", "consistent": "consistent", "silent": "silent", "against": "against"}
MARK_INK = {"supports": "ink", "consistent": "text_2", "silent": "grey_400", "against": "ink"}   # teal is a result word's, red an open signal's
WAITING = "Analyze to see the mass balance and what is still open."   # before an analysis
READING = "Reading the mass balance and what is still open…"   # while the session reads it on a worker thread


def summary_html(text: str) -> str:
    """A Full analysis's summary for the Overview: its first line, the conclusion, in bold, and of the lines it was
    written in (``detailed.summary_parts``) those of ``detailed.OVERVIEW_LABELS``, a paragraph each with its label in
    bold; then the link to the whole report, where the other lines are read. A summary of one paragraph, as reports
    were written before the lines, reads as it did."""
    link = '<a href="report">Read the full analysis</a>'
    parts = detailed.summary_parts(text)
    if len(parts) < 2:
        return (escape(" ".join(filter(None, parts[0]))) + " " if parts else "") + link
    parts = parts[:1] + [(label, words) for label, words in parts[1:] if label.lower() in detailed.OVERVIEW_LABELS]
    made = []
    for place, (label, words) in enumerate(parts):
        said = f"<b>{escape(words)}</b>" if place == 0 and not label else escape(words)
        made.append(f'<p style="margin: 0 0 {GAP_SMALL}px 0;">{f"<b>{escape(label)}</b> " if label else ""}{said}</p>')
    return "".join(made) + f'<p style="margin: 0;">{link}</p>'


def ledger_line(entry, unit) -> tuple[str, bool]:
    """An input's balance in a few words, and whether it is open (short, over or none found): "4-chlorothiophenol:
    0.06 of 0.1 equiv, 0.04 unaccounted for"."""
    name, status, basis = entry["name"], entry["status"], entry["basis"]
    if status == "no structure":
        return f"{name}: not followed (no structure)", False
    if status == "seen, no amount":   # flask_balance.SEEN
        return f"{name}: seen, but no amount could be measured, so its balance is open", False
    per = "mmol" if basis == "mmol" else "equiv" if basis.startswith("equiv") else f"per {unit['name']}"
    found = "none" if entry["found"] is None else f"{entry['found']:.2g} {per}"
    if entry["expected"] is None:
        return f"{name}: {found}" + (f" in {len(entry['counted'])} compounds" if len(entry["counted"]) > 1 else ""), False
    text = f"{name}: {'none' if entry['found'] is None else format(entry['found'], '.2g')} of {entry['expected']:.2g} {per}"
    if entry.get("against_lacking"):   # the substrate's total lacks look-alikes with no amount: no verdict on it
        return text + f", against a total that lacks {entry['against_lacking']} look-alike compounds", True
    if status == "short":
        return text + f", {entry['shortfall']:.2g} unaccounted for", True
    if status == "over":
        return text + ", more than charged", True
    if status == "not found":
        return text + ", none found", True
    return text + ", closes", False


OPEN_GROUPS = 3       # open groups listed under the balance, the largest first


def largest_groups(groups) -> list[dict]:
    """The largest groups of unclaimed signals (``signal_table.groups``), at most ``OPEN_GROUPS``."""
    found = (groups or {}).get("groups") or []
    return sorted(found, key=lambda group: -(group.get("size") or group.get("relative") or 0.))[:OPEN_GROUPS]


def group_line(group, unit) -> str:
    """An open group in a few words: "Open: 8.23, 7.70, 7.55 ppm (2:1:2), 3.2 per mesitylene; nitrobenzene?"."""
    shifts = ", ".join(f"{ppm:.2f}" for ppm in group.get("ppm") or [])
    size = f", {group['size']:.2g} per {unit['name']}" if group.get("size") is not None else ""
    hit = next(iter(group.get("lookup") or []), None)
    return f"Open: {shifts} ppm" + (f" ({group['ratio']})" if group.get("ratio") and ":" in group["ratio"] else "") + size + (
        f"; {hit['name']}?" if hit else "")


def percent(share) -> str:
    return "not measured" if share is None else f"{100 * share:.0f} %"


def evidence_html(marks: dict) -> str:
    """A compound's marks, one per technique in ``composition.TECHNIQUES`` order, each in its colour: "● ¹H ● HSQC ○ HMBC"."""
    return "&nbsp; ".join(f'<span style="color:{COLORS[MARK_INK[marks[technique]]]}">{MARKS[marks[technique]]}</span>&nbsp;{technique}'
                          for technique in composition.TECHNIQUES if technique in marks)


BALANCE_COLUMNS = ("Input", "Charged", "Found", "Unaccounted for", "")


def _canonical(smiles) -> str:
    """One way of writing a structure, so that the balance's inputs and the listed structures meet; "" when unreadable."""
    from ...tubes import _canonical as canonical
    try:
        return canonical(smiles) if smiles else ""
    except Exception:
        return ""


def balance_rows(ledger, seen=frozenset()) -> list[dict]:
    """The mass balance as table rows, one per input with something to say (substrate, reagent, catalyst, solvent),
    those that do not close first: ``{"name", "charged", "found", "short", "note", "open"}`` in words. ``seen``: the
    SMILES of the inputs the analysis found without an amount. The balance counts amounts only, so such an input has
    nothing found; said as "none found" it contradicted its own card's "Found" (a real reaction's starting material)."""
    if not ledger:
        return []
    unit, rows = ledger["unit"], []
    for entry in ledger["inputs"]:
        if entry["role"] == "standard" or (entry["found"] is None and entry["expected"] is None):
            continue
        basis = entry["basis"]
        per = "mmol" if basis == "mmol" else "equiv" if basis.startswith("equiv") else f"per {unit['name']}"
        note, is_open = ledger_line(entry, unit)
        status = entry["status"]
        # there, but no amount could be measured: the balance says so (SEEN); ``seen`` adds what the Analysis found since
        if status == "seen, no amount" or status in ("not found", "no charge") and _canonical(entry.get("smiles")) in seen:
            rows.append({"name": entry["name"], "charged": "" if entry["expected"] is None else f"{entry['expected']:.2g} {per}",
                         "found": "seen, no amount", "short": "", "note": "no amount measured", "open": False,
                         "sentence": f"{entry['name']}: seen, but no amount could be measured, so its balance is open"})
            continue
        followed = status != "no structure"   # no structure to look for: nothing was looked for, so not "none"
        rows.append({"name": entry["name"],
                     "charged": "" if entry["expected"] is None else f"{entry['expected']:.2g} {per}",
                     "found": "\u2013" if not followed else "none" if entry["found"] is None else f"{entry['found']:.2g} {per}",
                     "short": f"{entry['shortfall']:.2g} {per}" if status == "short" and entry.get("shortfall") is not None else "",
                     "note": {"short": "does not close", "over": "more than charged", "not found": "none found",
                              "no structure": "not followed: no structure"}.get(status, "closes" if entry["expected"] is not None else ""),
                     "open": is_open, "sentence": note})
    rows.sort(key=lambda row: not row["open"])
    return rows


class FlaskPanel(QWidget):
    """The Overview's account of the flask, read from ``Session.composition``: the mass balance as a table (what was
    charged of each input, what was found, what is unaccounted for), the share of the signal the listed compounds
    explain, what was looked for and not found, the solvents and medium, and the signals still open as links. The
    compounds themselves, with amounts and words, are the structures' cards, so that the bank and
    the flask are one view and not two."""

    report_wanted = Signal()   # "Read the full analysis": the workbench opens its report

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setObjectName("flaskPanel")
        self.session, self.found, self.open_place = session, None, -1
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP_SMALL)
        self.check = theme.Callout("", "warning")       # the tube does not match its scheme: said before anything else
        self.check.hide()
        layout.addWidget(self.check)
        self.explained = QLabel()   # while an Analysis leads: its summary, a paragraph per line it was written in
        self.explained.setWordWrap(True)
        self.explained.setTextFormat(Qt.TextFormat.RichText)
        self.explained.setAccessibleName("What the full analysis concluded")
        self.explained.linkActivated.connect(lambda _link: self.report_wanted.emit())
        layout.addWidget(self.explained)
        head = QHBoxLayout()
        head.setSpacing(GAP)
        head.addWidget(set_role(QLabel("Mass balance"), "cardTitle"))
        self.basis = set_role(QLabel(), "caption")   # the unit of the amounts
        self.basis.setWordWrap(True)
        head.addWidget(self.basis, 1)
        layout.addLayout(head)
        self.table = QTableWidget(0, len(BALANCE_COLUMNS))
        self.table.setAccessibleName("Mass balance")
        self.table.setHorizontalHeaderLabels(BALANCE_COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setShowGrid(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        self.balance = set_role(QLabel(), "caption")   # the comment: the Analysis's balance, or why there is no table
        self.balance.setWordWrap(True)
        layout.addWidget(self.balance)
        self.shares = set_role(QLabel(), "caption")
        self.shares.setWordWrap(True)
        layout.addWidget(self.shares)
        self.medium = set_role(QLabel(), "caption")
        self.medium.setWordWrap(True)
        layout.addWidget(self.medium)
        self.unknowns = set_role(QLabel(), "caption")   # what the Analysis wrote no structure for: its fragment and amount
        self.unknowns.setWordWrap(True)
        self.unknowns.setAccessibleName("Unknowns of the full analysis")
        layout.addWidget(self.unknowns)
        row = QHBoxLayout()
        row.setSpacing(GAP)
        self.open_line = set_role(QLabel(), "caption")
        self.open_line.setWordWrap(True)
        self.open_line.setTextFormat(Qt.TextFormat.RichText)
        self.open_line.setAccessibleName("Signals still open")
        self.open_line.linkActivated.connect(self._open_link)
        row.addWidget(self.open_line, 1)
        self.next_open = set_role(QPushButton("Next open signal"), "ghost")
        self.next_open.setToolTip("Select the next signal no listed compound explains, in its spectrum")
        self.next_open.clicked.connect(self.step_open)
        row.addWidget(self.next_open, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(row)
        self.fragments = QLabel()   # what the app built from open signals, each a link that shows its signals
        self.fragments.setWordWrap(True)
        self.fragments.setTextFormat(Qt.TextFormat.RichText)
        self.fragments.setAccessibleName("Fragments built from open signals")
        self.fragments.linkActivated.connect(lambda link: self.session.focus_signals(self.found["fragments"][int(link)]["signals"]))
        set_role(self.fragments, "caption")
        layout.addWidget(self.fragments)
        self.waiting = set_role(QLabel(WAITING), "caption")
        self.waiting.setWordWrap(True)
        layout.addWidget(self.waiting)
        self.found, self._stale = None, True
        session.changed.connect(self._changed)
        session.timepoint_selected.connect(self.refresh)
        self.refresh()

    def _changed(self, kind):
        if kind in ("results", "structures", "spectra", "timepoints", "settings", "assignments", "composition"):
            self.refresh()

    # ---- what is shown --------------------------------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def refresh(self):
        """Read the flask again (``Session.composition``, kept until something changes) and show what is there; only
        while the panel is on screen, else when it is shown: building the flask (the amounts, the signals' owners, the
        LC-MS components) held each opening of an experiment up to 5.5 s with the Overview closed."""
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        self.found = self.session.composition(wait=False)   # None while it is read: "changed(composition)" comes
        ready = bool(self.found)
        for widget in self.findChildren(QWidget):
            if widget.parentWidget() is self and widget is not self.waiting:
                widget.setVisible(ready)
        self.waiting.setVisible(not ready)
        if not ready:
            self.waiting.setText(READING if self.session.composition_due() else WAITING)
            return
        found, basis = self.found, self.found["basis"]
        self.check.setText(found.get("scheme_check") or "")
        self.check.setVisible(bool(found.get("scheme_check")))
        analysis = found.get("analysis")
        self.explained.setText(summary_html(analysis["summary"] if analysis else ""))
        self.explained.setVisible(bool(analysis))
        self.basis.setText(f"Amounts {basis['short']}" if basis else "No amounts: no compound has a ¹H signal of its own to integrate")
        self.basis.setToolTip(basis["sentence"] if basis else "")
        self._fill_balance()
        parts = [f"¹H integral explained by the listed compounds: {percent(found['explained_1h'])}"]
        if found["explained_uv"] is not None:
            parts.append(f"UV area explained: {percent(found['explained_uv'])}")
        if found["balance"]:
            parts.append(composition.balance_words(found["balance"]))
        if found["not_found"]:
            parts.append("Looked for and not found: " + ", ".join(found["not_found"]))
        self.shares.setText(" · ".join(parts))
        self.shares.setToolTip(" ".join(item["sentence"] for item in found["balance"]) + " The share of the ¹H integral that "
                               "falls inside a listed compound's signals (the NMR solvent and water left out); the share of "
                               "the UV area on LC peaks whose mass is a listed compound's.")
        self._fill_medium()
        items = self._open_items()
        self.open_line.setText("Still open: " + " · ".join(f'<a href="{number}">{escape(words)}</a>' for number, (words, *_rest) in enumerate(items))
                               if items else "No signal is left open.")
        self.open_line.setToolTip("\n".join(sentence for _words, sentence, *_rest in items))
        self.next_open.setVisible(bool(items))
        self.open_place = -1
        fragments = found["fragments"]
        self.fragments.setText("Fragments built from open signals: " + " · ".join(
            f'<a href="{number}">{escape(fragment["text"])}</a>' for number, fragment in enumerate(fragments)))
        self.fragments.setVisible(bool(fragments))
        self.updateGeometry()

    def _fill_balance(self):
        """The table of the balance per input, red where it does not close; under it the 1H regions that do not
        close and the largest open groups, or the Analysis's own balance, or why there is no balance."""
        ledger = self.found.get("ledger")
        seen = {_canonical(row["smiles"]) for row in self.session.structures()
                if ((row.get("result") or {}).get("state") in ("found", "tentative"))}
        rows = balance_rows(ledger, seen)
        self.table.setRowCount(len(rows))
        for number, row in enumerate(rows):
            for column, key in enumerate(("name", "charged", "found", "short", "note")):
                item = QTableWidgetItem(row[key])
                item.setToolTip(row["sentence"])
                if row["open"]:
                    item.setForeground(QBrush(QColor(COLORS["red_dark"])))
                self.table.setItem(number, column, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.resizeRowsToContents()
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + 2 * self.table.frameWidth()
                                  + sum(self.table.rowHeight(number) for number in range(len(rows))))
        self.table.setVisible(bool(rows))
        lines = []
        if ledger:
            lines += [f"{line['label']} H: {line['status']}" for line in ledger["hydrogen"] if line["status"] in ("short", "over")]
            lines += [group_line(group, ledger["unit"]) for group in largest_groups(self.found.get("groups"))]
        told = (self.found.get("analysis") or {}).get("balance") or []
        if told:
            lines = ["The full analysis: " + " · ".join(told)] + lines
        if not rows and not told:
            lines.insert(0, "No mass balance: the scheme states no amounts charged. Add them to the conditions (Edit scheme and "
                            "conditions, in the Reaction scheme panel), such as \"0.2 mmol\" or \"1.5 equiv\".")
        self.balance.setText("\n".join(lines))
        self.balance.setToolTip(" ".join((ledger or {}).get("sentences") or []))
        self.balance.setVisible(bool(lines))

    def _fill_medium(self):
        basis = self.found["basis"]
        medium = [(row["name"], row["amount"], row.get("amount_text") or "", f"{row['word']}. {row['how']}")
                  for row in self.found["rows"] if (row.get("analysis") or {}).get("place") == 2]
        unlisted = (self.found.get("analysis") or {}).get("unlisted") or []
        medium += [(item["name"], item["amount"], item["text"], "Recorded by the full analysis; not a listed structure.")
                   for item in unlisted if not item.get("unknown")]
        medium.sort(key=lambda item: -(item[1] or 0.))
        self.medium.setText("Solvents and medium" + (f", per {basis['name']}" if basis else "") + ": " + " · ".join(
            name + (f" {amount:.2g}" if amount is not None else f" {text.split(' (')[0]}" if text else "") for name, amount, text, _how in medium))
        self.medium.setToolTip("\n".join(f"{name}: {how}" for name, _amount, _text, how in medium))
        self.medium.setVisible(bool(medium))
        unknowns = [item for item in unlisted if item.get("unknown")]
        self.unknowns.setText(" · ".join(item["name"] + (f" {item['amount']:.2g}" if item["amount"] is not None else "") for item in unknowns))
        self.unknowns.setToolTip("No structure was written for these: what the full analysis established, with its amount"
                                 + (f" per {basis['name']}" if basis else "") + ".")
        self.unknowns.setVisible(bool(unknowns))

    def _open_items(self) -> list[tuple[str, str, str, dict]]:
        """(words, sentence, experiment id, peak) of every open NMR signal, then every open LC-MS component."""
        found = []
        for item in self.found.get("open_signals") or []:
            second = item["signal"].get("ppm2")
            words = f"{item['kind']} {item['signal']['ppm']:.2f}" + (f" / {second:.1f}" if second is not None else "") + " ppm"
            found.append((words, item["text"], item["experiment_id"], {"ppm": item["signal"]["ppm"], "ppm2": item["signal"].get("ppm2")}))
        run = next((item["id"] for item in self.session.experiments(self.found["timepoint_id"]) if item["kind"] == "LC-MS"), None)
        for part in self.found["open_components"]:
            mass = f"M {part['mass']:.1f}" if part["mass"] is not None else "doesn't ionize"
            uv = f", {100 * part['uv_share']:.0f} % of the UV area" if part["uv_share"] else ""
            fits = part.get("fits") or ""   # "fits two units of ... less 2 H (C24H28N2O6); no structure reached by the app's steps"
            found.append((f"LC-MS {part['minutes']:.2f} min, {mass}{uv}" + (f": {fits}" if fits else ""),
                          "An LC-MS compound no listed structure's mass explains." + (f" Its mass {fits}." if fits else ""),
                          run, {"minutes": part["minutes"]}))
        return found

    # ---- navigation -----------------------------------------------------------------------------------------------

    def _open_link(self, link):
        self.show_open(int(link))

    def show_open(self, number):
        items = self._open_items() if self.found else []
        if 0 <= number < len(items) and items[number][2]:
            self.open_place = number
            self.session.select_peak(items[number][2], items[number][3])
            self.session.open_signal_stepped.emit(items[number][2], dict(items[number][3]), number, len(items))

    def step_open(self):
        """Select the next open signal (from the first after the last), in its spectrum."""
        count = len(self._open_items()) if self.found else 0
        if count:
            self.show_open((self.open_place + 1) % count)
