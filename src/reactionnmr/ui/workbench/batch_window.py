"""Batch: the analysis run on many reactions at once, in a window of its own: one bundle of files per reaction, then
"Process all".

A bundle is one reaction's folder or zip: its spectra, its LC-MS runs and ``scheme.txt``.
``reactionnmr.batch`` reads bundles into experiments and analyzes them on its own threads, reporting
from those threads; ``Engine`` brings its reports to the window's thread as a Qt signal. This window takes bundles by
drop or by choosing (a bundle is listed at once from a quick look, then read in the background), shows one row per
reaction with what was read and any problem in one sentence (the scheme can be corrected, the row removed, a failed
reaction run again), says what the consultation will cost and how long the batch will take, and processes all of
them with progress per row and overall; cancel stops, "Process the rest" goes on. A finished row sums up what was
found, what is uncertain, what was unexpected and what to run next; a click opens its experiment in the workbench.
Rows can be ordered to triage a campaign, and the summary is exported as CSV. Nothing slow runs on the window's thread.
"""
from __future__ import annotations

import csv
import threading
import zipfile
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ... import consult
from ...adapters import archives
from ...assignments import NUCLEUS
from ...result_text import WORDS
from ..theme import COLORS, GAP, GAP_LARGE, GAP_SMALL, GUTTER, PAD, Elided, flash, marker_pixmap, set_role, show_if
from . import choose_paths, consult_widgets, experiments_menu
from .experiments_menu import SchemeIcon

ORDERS = (("added", "In the order added"), ("unexpected", "Unexpected first"), ("failed", "Problems first"),
          ("minutes", "Longest first"))
STATE_WORDS = {"reading": "Reading…", "waiting": "Waiting", "running": "Running", "done": "Done", "failed": "Failed",
               "stopped": "Stopped", "not ready": "Not ready"}
NAMES_SHOWN = 4           # compounds named on a row before "and N more"; the hover text names them all
CSV_COLUMNS = ("reaction", "state", "found", "tentative", "unexpected", "suggested", "next experiment", "minutes",
               "consultation cost (USD)", "experiment", "problem")
WINDOW_SIZE = (1000, 740)
SCHEME_TEMPLATE = "name: \nstarting material: \nreagent: \nproduct: \n"
CALL_WORDS = {"hit": "Hit", "trace": "Trace", "nothing": "Nothing"}
MAP_HEIGHT = 320       # px at most for the screen map; more rows scroll inside it
SUMMARY_COLUMNS = ("Reaction", "Call", "Why", "Main new masses", "Yield")
SUMMARY_HEIGHT = 360   # px at most for the screen's table (six reactions of two lines each); more scroll inside it
MASSES_SHOWN = 3       # new masses in the table's column, strongest first


def yield_words(entry: dict) -> str:
    """A reaction's new compounds with their yield, or their amount per mol of standard when no yield can be given;
    "" when there is none to give."""
    words = []
    for line in entry.get("rows", []):
        if line["kind"] != "new":
            continue
        if line.get("percent") is not None:
            words.append(f"{line['name']} {line['percent']:.0f} %")
        elif line.get("per_standard") is not None:
            words.append(f"{line['name']} {line['per_standard']:.2g} per {entry['standard']}")
    return ", ".join(words)


def _listed(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class ScreenSummary(QFrame):
    """What the batch's reactions show side by side (``batch.compare``): a table with each reaction's call, why, its
    main new masses and its yield, a fold with what the reactions share (background ions), and the question for the
    internal standard's amount when yields need it."""
    amount_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        set_role(self, "card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD, PAD, PAD, PAD)
        layout.setSpacing(GAP)
        head = QHBoxLayout()
        head.addWidget(set_role(QLabel("The screen"), "sectionTitle"))
        head.addStretch(1)
        self.amount = set_role(QPushButton(), "secondary")
        self.amount.clicked.connect(self.amount_requested)
        head.addWidget(self.amount)
        layout.addLayout(head)
        self.table = QWidget()
        self.grid = QGridLayout(self.table)
        self.grid.setContentsMargins(0, 0, GAP, 0)
        self.grid.setHorizontalSpacing(GAP_LARGE)
        self.grid.setVerticalSpacing(GAP)
        self.grid.setColumnStretch(2, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMaximumHeight(SUMMARY_HEIGHT)
        scroll.setWidget(self.table)
        scroll.viewport().setAutoFillBackground(False)
        self.table.setAutoFillBackground(False)
        self.scroll = scroll
        layout.addWidget(scroll)
        self.fold = set_role(QToolButton(), "ghost")
        self.fold.setText("What the reactions share")
        self.fold.setCheckable(True)
        self.fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.ArrowType.RightArrow)
        self.fold.toggled.connect(self._fold)
        layout.addWidget(self.fold)
        self.shared = set_role(QLabel(), "muted")
        self.shared.setWordWrap(True)
        self.shared.hide()
        layout.addWidget(self.shared)
        self.result = None

    def _fold(self, opened):
        self.fold.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        self.shared.setVisible(opened)

    def show_result(self, result: dict | None):
        self.result = result
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not result:
            self.hide()
            return
        for column, words in enumerate(SUMMARY_COLUMNS):
            self.grid.addWidget(set_role(QLabel(words), "caption"), 0, column)
        yields = {entry["reaction"]: entry for entry in result["yields"]}
        for place, line in enumerate(result["summary"], start=1):
            masses = ", ".join(str(mz) for mz in line["new_masses"][:MASSES_SHOWN])
            entry = yields.get(line["reaction"], {})
            cells = (line["reaction"], CALL_WORDS[line["call"]], line["why"], masses,
                     yield_words(entry) or entry.get("short_note", ""))
            for column, words in enumerate(cells):
                label = QLabel(words)
                if column == 4 and entry.get("note"):
                    label.setToolTip(entry["note"])
                label.setWordWrap(column != 1)
                label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                if column == 1:
                    set_role(label, "cardTitle")
                elif column == 4 and not yield_words(yields.get(line["reaction"], {})):
                    set_role(label, "muted")     # why there is no yield
                self.grid.addWidget(label, place, column)
        self.grid.setColumnMinimumWidth(0, 160)
        self.grid.setColumnMinimumWidth(4, 150)
        self.grid.setRowStretch(len(result["summary"]) + 1, 1)     # the rows keep their own heights
        background = result["ions"]["background"]
        self.fold.setVisible(bool(background))
        if background:
            masses = _listed(f"m/z {row['mz']} at {row['rt']:.2f} min" if row["mz"] else f"a UV peak at {row['rt']:.2f} min" for row in background)
            masses = masses if masses.startswith("m/z") else masses[:1].upper() + masses[1:]
            self.shared.setText(f"{masses} appear{'s' if len(background) == 1 else ''} in most of the "
                                f"{len(result['summary'])} reactions, so they come from "
                                "what every reaction holds (solvent, catalyst, additive) or from the instrument. They are "
                                "left out of each reaction's new masses.")
        standard = next((entry["standard"] for entry in result["yields"] if entry["standard"]), "")
        self.amount.setText(f"Give the amount of {standard}…")
        self.amount.setVisible("standard_amount" in result["needs"] and bool(standard))
        self.show()
        QTimer.singleShot(0, self, self._fit)     # once the columns have their widths

    def _fit(self):
        """As high as the table's rows at the widths their columns have, up to SUMMARY_HEIGHT: the window's layout would
        otherwise give it its least height and the list below all the rest. (The grid gives no height for a width,
        so each row's tallest label is asked at its column's width.)"""
        rows = self.grid.rowCount()
        heights = []
        for row in range(rows):
            cells = [(self.grid.itemAtPosition(row, column), self.grid.cellRect(row, column).width()) for column in range(5)]
            heights.append(max((item.widget().heightForWidth(width) if item.widget().wordWrap() else item.widget().sizeHint().height())
                               for item, width in cells if item and item.widget() and width > 0) if any(
                item and width > 0 for item, width in cells) else 0)
        margins = self.grid.contentsMargins()
        need = sum(heights) + self.grid.verticalSpacing() * max(0, len([h for h in heights if h]) - 1) + margins.top() + margins.bottom()
        self.scroll.setFixedHeight(min(max(need, 1), SUMMARY_HEIGHT))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.result:
            self._fit()



def screen_map(result: dict) -> dict:
    """The screen as compounds by vials, from ``batch.compare``: ``{"vials": [names], "headers": {vial: (words,
    sentence)}, "rows": [{"name", "kind", "smiles", "minutes", "cells": {vial: (words, sentence)}}]}``. A vial's header
    says what the screen's design (``compare()["design"]``) makes of it: a control, two portions, its duplicates,
    controls and conversion in the sentence. A compound NMR measures against the internal standard
    gives its amount per standard; a compound only the LC-MS run shows gives its share of that run's UV area ("UV
    34 %"; "MS" without a UV peak), which is not an amount. ``kind`` "nmr", "lcms" or "background" (in most vials: greyed,
    last). The map does not put a UV share on the standard."""
    vials = [line["reaction"] for line in result["summary"]]
    headers = {}
    for entry in result.get("design") or []:
        marks = (["control"] if entry["role"] == "control" else []) + [f"{count}× {name}" for name, count in entry["portions"].items()]
        said = [f"{entry['reaction']}: {', '.join(entry['substrates'])}" + (f" ({entry['role']})" if entry["role"] != "alone" else "") + "."]
        said += [f"It holds {count} portions of {name}." for name, count in entry["portions"].items()]
        if entry["controls"]:
            said.append(f"Its controls: {', '.join(entry['controls'])}.")
        if entry["duplicates"]:
            said.append(f"Duplicate of {', '.join(entry['duplicates'])}.")
        said += [f"{name}: {100 * item['converted']:.0f} % converted ({item['basis']})." for name, item in entry["conversion"].items()
                 if item.get("converted") is not None]
        headers[entry["reaction"]] = ("\n".join([entry["reaction"], *marks]), " ".join(said))
    rows, seen = [], {}
    for entry in result["yields"]:
        for line in entry["rows"]:
            if line["per_standard"] is None:
                continue
            row = seen.get(line["smiles"])
            if row is None:
                row = seen[line["smiles"]] = {"name": line["name"], "kind": "nmr", "smiles": line["smiles"], "minutes": None, "cells": {}}
                rows.append(row)
            row["cells"][entry["reaction"]] = (f"{line['per_standard']:.2f}",
                                               f"{line['name']} in {entry['reaction']}: {line['word']}, {line['per_standard']:.2f} per "
                                               f"{entry['standard']} by NMR" + (f", {line['percent']:.0f} % yield" if line["percent"] is not None else ""))
    names = {row["name"] for row in rows}
    for kind, group in (("lcms", result["ions"]["rows"]), ("background", result["ions"]["background"])):
        for item in group:
            if item["known"] in names:   # NMR measures it: its amount stands in its own row
                continue
            name = item["known"] or (f"m/z {item['mz']}" if item["mz"] else "UV peak") + f" at {item['rt']:.2f} min"
            cells = {}
            for vial in item["reactions"]:
                share = (item.get("uv_shares") or {}).get(vial)
                cells[vial] = (f"UV {100 * share:.0f} %" if share else "MS",
                               f"{name} in {vial}: " + (f"{100 * share:.0f} % of the run's UV area (not an amount)" if share else
                                                        "seen by its ions, no UV peak"))
            rows.append({"name": name, "kind": kind, "smiles": "", "minutes": item["rt"], "cells": cells})
    return {"vials": vials, "headers": headers, "rows": rows}


class ScreenMap(QFrame):
    """The screen map: compounds by vials, each cell what that vial holds of the compound; a click on a cell
    opens that vial at that compound (``open_at``: the vial's name and {"smiles"} or {"minutes"})."""
    open_at = Signal(str, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        set_role(self, "card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD, PAD, PAD, PAD)
        layout.setSpacing(GAP)
        layout.addWidget(set_role(QLabel("Compounds by vial"), "sectionTitle"))
        self.key = set_role(QLabel("Numbers: amount per internal standard by NMR. UV %: share of that vial's UV area, not an "
                                   "amount. Gray: found in most vials (solvent, catalyst, instrument). A vial's header says when it is "
                                   "a control or holds two portions (2×). Click a cell to open the vial."),
                            "muted")
        self.key.setWordWrap(True)
        layout.addWidget(self.key)
        self.table = QTableWidget(0, 0)
        self.table.setAccessibleName("Compounds by vial")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setMaximumHeight(MAP_HEIGHT)
        self.table.cellClicked.connect(self._clicked)
        layout.addWidget(self.table)
        self.found = None

    def show_result(self, result: dict | None):
        self.found = screen_map(result) if result else None
        if not self.found or not self.found["rows"]:
            self.hide()
            return
        vials, rows = self.found["vials"], self.found["rows"]
        self.table.clear()
        self.table.setColumnCount(len(vials))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels([self.found["headers"].get(vial, (vial, ""))[0] for vial in vials])
        for column, vial in enumerate(vials):
            self.table.horizontalHeaderItem(column).setToolTip(self.found["headers"].get(vial, ("", ""))[1])
        self.table.setVerticalHeaderLabels([row["name"] for row in rows])
        for number, row in enumerate(rows):
            grey = row["kind"] == "background"
            for column, vial in enumerate(vials):
                words, sentence = row["cells"].get(vial, ("", ""))
                item = QTableWidgetItem(words)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(sentence)
                item.setForeground(QBrush(QColor(COLORS["grey_400"] if grey else COLORS["text_2"] if row["kind"] == "lcms" else COLORS["ink"])))
                self.table.setItem(number, column, item)
            self.table.verticalHeaderItem(number).setForeground(QBrush(QColor(COLORS["grey_400"] if grey else COLORS["text"])))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        height = self.table.horizontalHeader().height() + sum(self.table.rowHeight(number) for number in range(len(rows)))
        self.table.setFixedHeight(min(MAP_HEIGHT, height + 2 * self.table.frameWidth()))
        self.show()

    def _clicked(self, number, column):
        row = self.found["rows"][number]
        vial = self.found["vials"][column]
        if vial in row["cells"]:
            self.open_at.emit(vial, {"smiles": row["smiles"]} if row["smiles"] else {"minutes": row["minutes"]})


def batch_folder() -> Path:
    """Where the batch keeps its experiments and its list: a "Batch" folder in the experiments folder."""
    return experiments_menu.experiments_folder() / "Batch"


def scheme_drawing(scheme: dict | None) -> dict | None:
    """``{"reactants", "products"}`` SMILES for the row's drawing, from ``batch.read_scheme``'s dict (a ``reaction:`` line,
    else the starting materials and products named one by one)."""
    if not scheme:
        return None
    if scheme.get("reaction"):
        left, _middle, right = scheme["reaction"].split(">")
        return {"reactants": [item for item in left.split(".") if item], "products": [item for item in right.split(".") if item]}
    roles = {"starting material": "reactants", "reactant": "reactants", "product": "products"}
    drawn = {"reactants": [], "products": []}
    for compound in scheme.get("compounds", []):
        if compound.get("smiles") and compound["role"] in roles:
            drawn[roles[compound["role"]]].append(compound["smiles"])
    return drawn if drawn["reactants"] or drawn["products"] else None


def scheme_text_of(bundle: Path) -> str:
    """The bundle's own ``scheme.txt``, as the chemist wrote it ("" when it has none)."""
    bundle = Path(bundle)
    try:
        if bundle.suffix.lower() == ".zip":
            with zipfile.ZipFile(bundle) as archive:
                name = next((name for name in archive.namelist() if Path(name).name.lower() == "scheme.txt"), None)
                return archive.read(name).decode("utf-8-sig") if name else ""
        if archives.is_archive(bundle):
            with archives.unpacked(bundle) as folder:
                return scheme_text_of(folder)
        found = next((item for item in bundle.iterdir() if item.name.lower() == "scheme.txt"), None)
        return found.read_text(encoding="utf-8-sig") if found else ""
    except (OSError, ValueError, zipfile.BadZipFile):
        return ""


def read_words(experiment: str) -> str:
    """What was read into a reaction's experiment, as a chemist says it: "¹H, ¹³C, HSQC · LC-MS"."""
    if not experiment or not Path(experiment).is_dir():
        return ""
    found = experiments_menu.summary(Path(experiment))
    kinds = list(dict.fromkeys(NUCLEUS.get(kind, kind) for kind in found.get("kinds", [])))
    nmr = [kind for kind in kinds if kind != "LC-MS"]
    return " · ".join([", ".join(nmr) if nmr else "no NMR spectrum"] + (["LC-MS"] if "LC-MS" in kinds else []))


def problem_of(row: dict) -> str:
    """The one sentence that says what is wrong with a reaction, if anything."""
    if row.get("state") == "failed":
        return row.get("error") or "The analysis stopped."
    if row.get("state") == "not ready":
        return (row.get("notes") or ["It cannot be analyzed yet."])[-1]
    return ""


def order_key(order: str, row: dict, place: int):
    """How rows are ordered: as added; unexpected compounds first (most first); problems first; longest first."""
    summary = row.get("summary") or {}
    if order == "unexpected":
        return (-len(summary.get("unexpected", [])), place)
    if order == "failed":
        return (not problem_of(row), place)
    if order == "minutes":
        return (-(row.get("minutes") or 0.), place)
    return place


def csv_rows(rows: list[dict]) -> list[list]:
    """The summary of every reaction, one line each, for a spreadsheet."""
    lines = [list(CSV_COLUMNS)]
    for row in rows:
        summary = row.get("summary") or {}
        lines.append([row["name"], STATE_WORDS.get(row.get("state", "waiting"), row.get("state", "")),
                      "; ".join(named(item) for item in summary.get("found", [])),
                      "; ".join(named(item) for item in summary.get("tentative", [])),
                      "; ".join(f"{item['name']} ({item['why']})" if item.get("why") else item["name"]
                                for item in summary.get("unexpected", [])),
                      "; ".join(summary.get("suggested", [])), summary.get("next_experiment", ""),
                      "" if row.get("minutes") is None else f"{row['minutes']:.1f}",
                      "" if summary.get("cost_usd") is None else f"{summary['cost_usd']:.2f}",
                      row.get("experiment", ""), problem_of(row)])
    return lines


def named(item: dict) -> str:
    """A compound's name in the batch's lists, with the consultation's word when that is its verdict (Claude decides
    the undecided): "N-methylaniline (Likely, the LLM's reading)". A batch kept by an earlier version holds
    "Claude's reading", said as the new."""
    source = consult.SOURCE_REPLY if item.get("source") == "Claude's reading" else item.get("source")
    return f"{item['name']} ({item['word']}, {source})" if source else item["name"]


def _marked(items, ratio: float) -> QWidget:
    """Compounds in a line, each with its marker (and its ratio, when measured)."""
    line = QWidget()
    layout = QHBoxLayout(line)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(GAP_SMALL)
    for item in items[:NAMES_SHOWN]:
        mark = QLabel()
        mark.setPixmap(marker_pixmap(item.get("marker", 0), size=11, ratio=ratio))
        layout.addWidget(mark)
        layout.addWidget(QLabel(item["name"] + (f" ({item['ratio']:.2g})" if item.get("ratio") is not None else "")))
        layout.addSpacing(GAP)
    if len(items) > NAMES_SHOWN:
        layout.addWidget(set_role(QLabel(f"and {len(items) - NAMES_SHOWN} more"), "caption"))
    layout.addStretch(1)
    line.setToolTip(", ".join(item["name"] for item in items))
    return line


class Engine(QObject):
    """``reactionnmr.batch.Batch`` with its reports, made on worker threads, brought to the window's thread."""
    heard = Signal(str, str, object)   # reaction id ("" for the batch), kind ("state", "progress", "finished", "added"), values
    compared = Signal(object, object)  # what was compared (finished reactions, standard's amount), batch.compare's result

    def __init__(self, folder: Path, make=None):
        super().__init__()
        if make is None:
            from ...batch import Batch as make
        self.batch = make(folder, report=lambda reaction_id, kind, *values: self.heard.emit(reaction_id or "", kind, values))

    def add(self, paths, again="keep"):
        """Read bundles into the batch on a thread of their own (each is read in full); ``heard("", "added")`` after.
        ``again``: for a bundle read before, "replace" or "keep" (``Batch.add``)."""
        def read():
            try:
                self.batch.add(paths, again)
            finally:
                self.heard.emit("", "added", tuple(str(path) for path in paths))
        threading.Thread(target=read, name="batch-add", daemon=True).start()

    def compare(self, key):
        """Compare the finished reactions on a thread of its own (reading the runs' traces takes seconds);
        ``compared(key, result)`` after."""
        def work():
            try:
                result = self.batch.compare()
            except Exception:   # the screen is left as it was; the rows and their experiments are unaffected
                import traceback
                traceback.print_exc()
                return
            self.compared.emit(key, result)
        threading.Thread(target=work, name="batch-compare", daemon=True).start()

    def set_scheme(self, reaction_id: str, text: str):
        """The corrected scheme.txt: the bundle is read again, on a thread of its own."""
        def read():
            try:
                self.batch.set_scheme(reaction_id, text)
            except ValueError as error:
                self.heard.emit(reaction_id, "refused", (str(error),))
        threading.Thread(target=read, name="batch-scheme", daemon=True).start()


class BatchRow(QFrame):
    """One reaction: its name, what was read, its scheme, its state; a problem in one sentence with the way to fix it;
    progress while it runs; its summary when done (a click then opens the experiment)."""
    remove_requested = Signal(str)
    fix_requested = Signal(str)
    retry_requested = Signal(str)
    open_requested = Signal(str)   # the experiment's folder

    def __init__(self, row: dict, parent=None):
        super().__init__(parent)
        self.key, self.row = row["id"], row
        set_role(self, "card")
        self.setAccessibleName(f"Reaction {row['name']}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        outer.setSpacing(GAP)
        top = QHBoxLayout()
        top.setSpacing(GAP_LARGE)
        texts = QVBoxLayout()
        texts.setSpacing(GAP_SMALL)
        self.name = set_role(Elided(row["name"]), "cardTitle")
        self.name.setMinimumWidth(160)
        texts.addWidget(self.name)
        self.read = set_role(Elided(""), "muted")
        self.read.setMinimumWidth(160)
        texts.addWidget(self.read)
        top.addLayout(texts, 2)
        self.scheme_place = QHBoxLayout()
        self.scheme = None
        top.addLayout(self.scheme_place, 3)
        self.state = set_role(QLabel(), "muted")
        top.addWidget(self.state, 0, Qt.AlignmentFlag.AlignTop)
        self.fix = set_role(QPushButton("Fix scheme…"), "ghost")
        self.fix.clicked.connect(lambda: self.fix_requested.emit(self.key))
        top.addWidget(self.fix, 0, Qt.AlignmentFlag.AlignTop)
        self.retry = set_role(QPushButton("Run again"), "ghost")
        self.retry.clicked.connect(lambda: self.retry_requested.emit(self.key))
        top.addWidget(self.retry, 0, Qt.AlignmentFlag.AlignTop)
        self.remove = set_role(QPushButton("Remove"), "ghost")
        self.remove.setAccessibleName(f"Remove {row['name']}")
        self.remove.clicked.connect(lambda: self.remove_requested.emit(self.key))
        top.addWidget(self.remove, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(top)
        self.problem = set_role(QLabel(), "warning")
        self.problem.setWordWrap(True)
        outer.addWidget(self.problem)
        progress = QHBoxLayout()
        progress.setSpacing(GAP)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        progress.addWidget(self.bar, 1)
        self.stage = set_role(QLabel(), "caption")
        progress.addWidget(self.stage)
        self.progress = QWidget()
        self.progress.setLayout(progress)
        outer.addWidget(self.progress)
        self.summary = QWidget()   # filled when the reaction is done
        self.summary_layout = QVBoxLayout(self.summary)
        self.summary_layout.setContentsMargins(0, 0, 0, 0)
        self.summary_layout.setSpacing(GAP_SMALL)
        outer.addWidget(self.summary)
        self._drawn = False   # nothing drawn yet: the first show_row draws the scheme, or its empty place
        self.show_row(row)

    def show_row(self, row: dict, drawing: dict | None = None, words: str = ""):
        """Draw the row as the engine has it now; ``drawing`` the scheme to draw, ``words`` what was read."""
        before = self.row.get("state")
        self.row = row
        state = row.get("state", "waiting")
        self.name.setText(row["name"])
        if words:
            self.read.setText(words)
        if drawing != self._drawn:
            self._drawn = drawing
            if self.scheme is not None:
                self.scheme.setParent(None)
                self.scheme.deleteLater()
            self.scheme = SchemeIcon(drawing)
            self.scheme.setMinimumWidth(120)
            self.scheme_place.addWidget(self.scheme)
        self.state.setText(STATE_WORDS.get(state, state))
        self.problem.setText(problem_of(row))
        show_if(self.problem, bool(self.problem.text()))
        notes = [note for note in row.get("notes", []) if note != self.problem.text()]
        self.read.setToolTip("\n".join(notes))
        show_if(self.fix, state in ("not ready", "waiting", "failed", "stopped"))
        show_if(self.retry, state in ("failed", "stopped"))
        self.remove.setEnabled(state not in ("running", "reading"))
        show_if(self.progress, state == "running")
        if state == "running":
            self.stage.setText(row.get("progress") or "")
            self.bar.setValue(int(round(100 * max(0., min(1., row.get("fraction") or 0.)))))
        if state != "done" or before != "done":
            self._fill_summary(row.get("summary") if state == "done" else None)
        self.setCursor(Qt.CursorShape.PointingHandCursor if state == "done" else Qt.CursorShape.ArrowCursor)
        self.setToolTip("Click to open this reaction in the workbench" if state == "done" else "")

    def show_progress(self, stage: str, fraction: float):
        self.stage.setText(stage)
        self.bar.setValue(int(round(100 * max(0., min(1., fraction)))))

    def _fill_summary(self, summary: dict | None):
        while self.summary_layout.count():
            gone = self.summary_layout.takeAt(0).widget()
            if gone is not None:
                gone.setParent(None)
                gone.deleteLater()
        show_if(self.summary, bool(summary))
        if not summary:
            return
        ratio = self.devicePixelRatioF()
        for words, items in ((WORDS["found"], summary.get("found", [])), (WORDS["tentative"], summary.get("tentative", []))):
            if items:
                line = QHBoxLayout()
                line.setSpacing(GAP)
                line.addWidget(set_role(QLabel(words), "muted"))
                line.addWidget(_marked([dict(item, name=named(item)) for item in items], ratio), 1)
                holder = QWidget()
                holder.setLayout(line)
                self.summary_layout.addWidget(holder)
        for item in summary.get("unexpected", []):   # not in the scheme: the reason to look at this reaction
            note = set_role(QLabel(f"Unexpected: {item['name']}" + (f" ({item['why']})" if item.get("why") else "")), "note")
            note.setWordWrap(True)
            self.summary_layout.addWidget(note)
        if summary.get("suggested"):
            suggested = set_role(QLabel("Suggested, to keep or dismiss in the workbench: " + ", ".join(summary["suggested"][:NAMES_SHOWN])
                                        + (f" and {len(summary['suggested']) - NAMES_SHOWN} more" if len(summary["suggested"]) > NAMES_SHOWN else "")),
                                 "note")
            suggested.setWordWrap(True)
            self.summary_layout.addWidget(suggested)
        if summary.get("next_experiment"):
            following = set_role(QLabel(f"Next: {summary['next_experiment']}"), "muted")
            following.setWordWrap(True)
            self.summary_layout.addWidget(following)
        if not (summary.get("found") or summary.get("tentative") or summary.get("unexpected")):
            self.summary_layout.addWidget(set_role(QLabel("No compound was found."), "muted"))
        flash(self.summary)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.row.get("state") == "done" and self.row.get("experiment"):
            self.open_requested.emit(str(self.row["experiment"]))


class BatchWindow(QWidget):
    """The batch window: bundles in, one row per reaction, "Process all", summaries out."""
    open_requested = Signal(str)   # an experiment's folder, to open in the workbench
    open_at_requested = Signal(str, dict)   # an experiment's folder and where in it: {"smiles"} or {"minutes"} (the screen map)

    def __init__(self, folder: Path | None = None, make=None, parent=None):
        """``folder``: where the batch keeps its experiments and list (``batch_folder()``); ``make``: the batch class
        (``reactionnmr.batch.Batch``; a test passes a stand-in)."""
        super().__init__(parent, Qt.WindowType.Window)
        self.engine = Engine(folder or batch_folder(), make)
        self.batch = self.engine.batch
        self.rows = {}        # id -> BatchRow; a bundle being read has its path as id until it is
        self.reading = {}     # path -> the quick look at a bundle that is being read
        self.looks = {}       # reaction id -> the drawing and words shown for it, read once
        self.setWindowTitle("Batch: many reactions")
        set_role(self, "workspace")
        self.setAcceptDrops(True)
        self.resize(*WINDOW_SIZE)
        page = QVBoxLayout(self)
        page.setContentsMargins(GUTTER, PAD, GUTTER, PAD)
        page.setSpacing(GAP_LARGE)
        top = QHBoxLayout()
        top.setSpacing(GAP)
        heading = QVBoxLayout()
        heading.setSpacing(GAP_SMALL)
        heading.addWidget(set_role(QLabel("Batch"), "pageTitle"))
        hint = set_role(QLabel("One folder or zip per reaction: its spectra, its LC-MS runs, and scheme.txt with the reaction. "
                               "Drop them here, many at once."), "muted")
        hint.setWordWrap(True)
        heading.addWidget(hint)
        top.addLayout(heading, 1)
        self.add_button = set_role(QPushButton(choose_paths.WORDS), "accent")
        self.add_button.setToolTip("Reactions' folders or zipped bundles, several at once")
        self.add_button.clicked.connect(self.choose_paths)
        top.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignTop)
        page.addLayout(top)
        tools = QHBoxLayout()
        tools.setSpacing(GAP)
        self.count = set_role(QLabel(), "muted")
        tools.addWidget(self.count)
        tools.addStretch(1)
        self.order = QComboBox()
        self.order.setAccessibleName("Order of the reactions")
        for key, words in ORDERS:
            self.order.addItem(words, key)
        self.order.currentIndexChanged.connect(lambda _index: self._place_rows())
        tools.addWidget(self.order)
        self.export = set_role(QPushButton("Export CSV…"), "secondary")
        self.export.clicked.connect(self.export_csv)
        tools.addWidget(self.export)
        page.addLayout(tools)
        self.screen = ScreenSummary()     # once two reactions are done: the batch compared, above the list
        self.screen.hide()
        self.screen.amount_requested.connect(self.ask_amount)
        page.addWidget(self.screen)
        self.map = ScreenMap()            # the same comparison as compounds by vials, under the table
        self.map.hide()
        self.map.open_at.connect(self._open_at)
        page.addWidget(self.map)
        self._compared = None             # what the screen was last compared for: the finished reactions and the amount
        self.empty = set_role(QLabel("No reactions yet. Drop their bundles here."), "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        page.addWidget(self.empty, 1)
        self.list = QScrollArea()
        self.list.setWidgetResizable(True)
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.viewport().setAutoFillBackground(False)
        body = QWidget()
        self.row_layout = QVBoxLayout(body)
        self.row_layout.setContentsMargins(0, 0, GAP, 0)
        self.row_layout.setSpacing(GAP)
        self.row_layout.addStretch(1)
        self.list.setWidget(body)
        body.setAutoFillBackground(False)
        page.addWidget(self.list, 1)
        foot = QHBoxLayout()
        foot.setSpacing(GAP_LARGE)
        words = QVBoxLayout()
        words.setSpacing(GAP_SMALL)
        self.route = set_role(QLabel(), "muted")   # what the consultation will do, and what it will cost
        self.route.setWordWrap(True)
        words.addWidget(self.route)
        self.estimate = set_role(QLabel(), "caption")
        words.addWidget(self.estimate)
        foot.addLayout(words, 1)
        overall = QVBoxLayout()
        overall.setSpacing(GAP_SMALL)
        self.overall = QProgressBar()
        self.overall.setRange(0, 100)
        self.overall.setTextVisible(False)
        self.overall.setFixedHeight(6)
        self.overall.setMinimumWidth(200)
        overall.addWidget(self.overall)
        self.overall_words = set_role(QLabel(), "caption")
        overall.addWidget(self.overall_words)
        self.overall_box = QWidget()
        self.overall_box.setLayout(overall)
        foot.addWidget(self.overall_box)
        self.cancel = set_role(QPushButton("Cancel"), "secondary")
        self.cancel.setToolTip("Stop the batch; the reactions not finished stay in the list, and Process the rest goes on")
        self.cancel.clicked.connect(lambda: self.batch.cancel(None))
        foot.addWidget(self.cancel)
        self.process = set_role(QPushButton("Process all"), "primary")
        self.process.clicked.connect(self.process_all)
        foot.addWidget(self.process)
        page.addLayout(foot)
        self.engine.heard.connect(self._heard)
        self.engine.compared.connect(self._compared_now)
        self.refresh()

    # ---- bundles in ---------------------------------------------------------------------------------------------

    def add_paths(self, paths):
        """List bundles at once from a quick look (no spectrum read), then read them in full in the background."""
        from ...batch import peek
        paths = [Path(path) for path in paths]
        for path in paths:
            try:
                look = peek(path)
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                look = {"name": path.stem, "scheme": None, "problems": [f"{path.name} could not be opened ({error})."]}
            self.reading[str(path)] = look
        self.engine.add(paths, self.ask_again(paths))
        self.refresh()

    def ask_again(self, paths) -> str:
        """For bundles this batch processed before: "replace" the earlier reactions, or "keep" both (the default; the
        new ones are named with today's date)."""
        earlier = self.engine.batch.already_added(paths)
        if not earlier:
            return "keep"
        box = QMessageBox(QMessageBox.Icon.Question, "Processed before",
                          f"{', '.join(earlier[:3])}{' and others' if len(earlier) > 3 else ''} "
                          f"{'was' if len(earlier) == 1 else 'were'} processed in this batch before.", parent=self)
        box.setInformativeText("Keep both (the new one is named with today's date), or replace the earlier results?")
        keep = box.addButton("Keep both", QMessageBox.ButtonRole.AcceptRole)
        replace = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(keep)
        box.exec()
        return "replace" if box.clickedButton() is replace else "keep"

    def choose_paths(self):
        paths = choose_paths.ask(self, "Choose reactions' folders or zipped bundles",
                                 (f"Zipped bundles and folders ({' '.join('*' + suffix for suffix in archives.SUFFIXES)})", "All files (*)"))
        if paths:
            self.add_paths(paths)

    @staticmethod
    def _paths(mime) -> list[Path]:
        return [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._paths(event.mimeData()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self._paths(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = self._paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)

    # ---- rows ---------------------------------------------------------------------------------------------------

    def _all_rows(self) -> list[dict]:
        """The batch's reactions, then the bundles still being read (as rows in state "reading")."""
        rows = self.batch.reactions()
        held = {row.get("bundle") for row in rows}
        rows += [{"id": path, "name": look["name"], "bundle": path, "experiment": "", "state": "reading", "notes": look.get("problems", []),
                  "summary": None, "minutes": None} for path, look in self.reading.items() if path not in held]
        return rows

    def _look(self, row: dict) -> tuple[dict | None, str]:
        """The scheme to draw and the words for what was read, for a row: from the experiment once it is read (once),
        from the quick look while it is being read."""
        if row["state"] == "reading":
            look = self.reading.get(row["id"], {})
            files = look.get("files", [])
            return scheme_drawing(look.get("scheme")), f"Reading {len(files)} item{'s' if len(files) != 1 else ''}…" if files else "Reading…"
        known = self.looks.get(row["id"])
        made = (row.get("experiment"), row.get("scheme_text"))   # a corrected scheme reads the bundle into the same folder again
        if known is None or known[2] != made:
            found = experiments_menu.summary(Path(row["experiment"])) if row.get("experiment") and Path(row["experiment"]).is_dir() else {}
            drawing = found.get("reaction") if found.get("reaction") and (found["reaction"]["reactants"] or found["reaction"]["products"]) else None
            known = self.looks[row["id"]] = (drawing, read_words(row.get("experiment", "")), made)
        return known[0], known[1]

    def refresh(self):
        """Read the batch's rows again: new rows are made, gone ones removed, the rest redrawn."""
        rows = {row["id"]: row for row in self._all_rows()}
        for key in [key for key in self.rows if key not in rows]:
            widget = self.rows.pop(key)
            widget.setParent(None)
            widget.deleteLater()
        for key, row in rows.items():
            drawing, words = self._look(row)
            if key in self.rows:
                self.rows[key].show_row(row, drawing, words)
                continue
            widget = self.rows[key] = BatchRow(row)
            widget.show_row(row, drawing, words)
            widget.remove_requested.connect(self.remove)
            widget.fix_requested.connect(self.fix_scheme)
            widget.retry_requested.connect(self.retry)
            widget.open_requested.connect(self.open_requested)
        self._place_rows()
        self._tell(estimate=True)
        self.compare()

    def compare(self, again: bool = False):
        """Compare the finished reactions (``batch.compare``, in the background) when they or the standard's amount
        changed."""
        done = tuple(sorted(row["id"] for row in self.batch.reactions() if row["state"] == "done"))
        key = (done, getattr(self.batch, "standard_amount", None))
        if key == self._compared and not again:
            return
        self._compared = key
        if len(done) >= 2:
            self.engine.compare(key)
        else:
            self.screen.show_result(None)

    def _compared_now(self, key, result):
        if key == self._compared:   # an older comparison that ends late is not shown
            self.screen.show_result(result)
            self.map.show_result(result)

    def _open_at(self, vial: str, place: dict):
        """A cell of the screen map: that vial's experiment, opened at that compound."""
        row = next((row for row in self._all_rows() if row.get("name") == vial and row.get("experiment")), None)
        if row is not None:
            self.open_at_requested.emit(str(row["experiment"]), place)

    def ask_amount(self):
        """The internal standard's amount in each reaction, asked once for the batch, for amounts in mmol and yields."""
        standard = next((entry["standard"] for entry in (self.screen.result or {}).get("yields", []) if entry["standard"]), "the standard")
        amount, ok = QInputDialog.getDouble(self, "Internal standard", f"Amount of {standard} in each reaction (mmol):",
                                            .05, .0001, 1000., 4)
        if ok:
            self.batch.set_standard_amount(amount)
            self.compare()

    def _place_rows(self):
        order = self.order.currentData() or "added"
        rows = self._all_rows()
        places = {row["id"]: place for place, row in enumerate(rows)}
        for row in sorted(rows, key=lambda row: order_key(order, row, places[row["id"]])):
            widget = self.rows.get(row["id"])
            if widget is None:
                continue
            self.row_layout.removeWidget(widget)
            self.row_layout.insertWidget(self.row_layout.count() - 1, widget)
            widget.show()

    def _heard(self, reaction_id: str, kind: str, values):
        """A report of the batch, on the window's thread."""
        if kind == "added":
            for path in values:
                self.reading.pop(path, None)
            self.refresh()
        elif kind == "state":
            row = values[0]
            if row.get("standard_choices") and row.get("state") != "running":
                from .timepoint_bar import ask_standard
                self.batch.set_standard(reaction_id, ask_standard(self, row["standard_choices"]))
                return      # set_standard reports the row again
            widget = self.rows.get(reaction_id)
            if widget is None:
                self.refresh()
                return
            drawing, words = self._look(row)
            widget.show_row(row, drawing, words)
            self._place_rows()
            self._tell(estimate=row.get("state") not in ("running",))
        elif kind == "progress":
            if reaction_id in self.rows:
                self.rows[reaction_id].show_progress(*values)
            self._tell()
        elif kind == "finished":
            self.refresh()
        elif kind == "refused":
            QMessageBox.information(self, "Batch", values[0])

    def remove(self, key: str):
        if key in self.reading:
            return
        try:
            self.batch.remove(key)
        except ValueError as error:
            QMessageBox.information(self, "Batch", str(error))
        self.refresh()

    def retry(self, key: str):
        self.batch.retry(key)
        self.refresh()

    def fix_scheme(self, key: str):
        """Correct a reaction's scheme.txt; the bundle is then read again with it."""
        row = next(row for row in self.batch.reactions() if row["id"] == key)
        now = row.get("scheme_text") or scheme_text_of(Path(row["bundle"])) or SCHEME_TEMPLATE
        text, ok = QInputDialog.getMultiLineText(self, f"Scheme of {row['name']}",
                                                 "One line each: name, starting material, reagent, solvent, product or compound, "
                                                 "then a SMILES, a CAS number or a name; or reaction: with reaction SMILES.", now)
        if ok and text.strip() and text != now:
            self.engine.set_scheme(key, text)

    # ---- process all --------------------------------------------------------------------------------------------

    def process_all(self):
        """Run every waiting reaction; with the consultation route "with my key", within the chemist's limit."""
        key = None
        if consult_widgets.mode() == "key":
            if not consult_widgets.confirm_spend(self, self.batch.estimate(with_key=True)["words"]):
                return
            key = consult_widgets.stored_key()
        self.batch.start(consult_key=key, limit=consult_widgets.limit())
        self._tell()

    def _tell(self, estimate: bool = False):
        """The counts, the route and its estimate, the overall progress and what each button may do now."""
        rows = self._all_rows()
        states = [row.get("state", "waiting") for row in rows]
        done, waiting, running = states.count("done"), states.count("waiting"), self.batch.running
        problems = sum(1 for row in rows if problem_of(row))
        self.count.setText(f"{len(rows)} reaction{'s' if len(rows) != 1 else ''}" + (f" · {done} done" if done else "") +
                           (f" · {problems} with a problem" if problems else ""))
        show_if(self.empty, not rows)
        show_if(self.list, bool(rows))
        route = consult_widgets.mode()
        self.route.setText(consult_widgets.route_line(route) + (": the copy-and-paste consultation is not offered in a batch, "
                                                                "so these reactions are analyzed without it." if route == "paste" else ""))
        if estimate:
            if waiting and not running:
                guess = self.batch.estimate(with_key=route == "key")   # the consultation's own time, with the key
                self.estimate.setText(f"About {guess['minutes']:g} min for {waiting} reaction{'s' if waiting != 1 else ''}" +
                                      (f"; the consultation {guess['words']}" if route == "key" and guess.get("reactions") else ""))
            elif not waiting and not running:
                self.estimate.setText("Every reaction is done." if rows and done == len(rows) else "")
        show_if(self.overall_box, running)
        active = [row for row in rows if row.get("state") in ("running", "done", "waiting")]
        if running and active:
            share = sum(1. if row["state"] == "done" else row.get("fraction") or 0. for row in active) / len(active)
            self.overall.setValue(int(round(100 * share)))
            self.overall_words.setText(f"{done} of {len(active)} done")
        self.process.setEnabled(bool(waiting) and not running)
        self.process.setText("Process the rest" if done and waiting else "Process all")
        show_if(self.cancel, running)
        self.export.setEnabled(bool(done or problems))

    # ---- out ----------------------------------------------------------------------------------------------------

    def export_csv(self):
        path, _filter = QFileDialog.getSaveFileName(self, "Export the summary", str(batch_folder() / "Batch summary.csv"), "CSV (*.csv)")
        if path:
            self.write_csv(Path(path))

    def write_csv(self, path: Path):
        with open(path, "w", newline="", encoding="utf-8-sig") as file:   # with the mark Excel looks for to read UTF-8
            csv.writer(file).writerows(csv_rows(self.batch.reactions()))

    def resizeEvent(self, event):
        super().resizeEvent(event)

    def closeEvent(self, event):
        if self.batch.running:
            answer = QMessageBox.question(self, "Batch is running", "Stop the batch and close? The reactions not finished "
                                          "stay in the list, and Process the rest goes on from there.")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.batch.cancel(None)
        super().closeEvent(event)
