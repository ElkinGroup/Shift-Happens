"""The timepoints of the open experiment: one chip each, on top of the workbench.

A timepoint is one sample of the reaction: a clean starting material, the crude, the crude after workup. From
here the chemist adds one, drops more files onto one, renames it, sets what it is, puts them in order, and chooses
which are shown or stacked in the viewers. A chip is one line, so the spectrum keeps the height: it says how many
spectra the timepoint holds, its hover text names each with the file it came from, and its menu shows one or moves
it to another timepoint. A spectrum dragged from the NMR viewer's chips onto a chip, or onto "Add timepoint", moves
it there. Every change is asked of the session; the bar redraws when it says so. Whatever a drop left out is said
in one line under the chips, the rest a click away.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath

from PySide6.QtCore import QEvent, QMimeData, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QDrag
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

from ... import scheme_picture
from ...adapters import archives
from ...adapters.chromatography import run_choice, runs, same_sample, similar_sample
from ...adapters.scheme_files import scheme_caution
from ...assignments import NUCLEUS
from ...models import BridgeError
from ...tubes import FRACTION_ROLE, SECTIONS, section_names
from ..theme import COLORS, GAP, GAP_LARGE, GAP_SMALL, PAD, Elided, Popup, flash, set_role
from . import choose_paths
from .start_screen import _open_folder, bundle_look, left_out, samples_of, scheme_smiles_file, sort_paths, while_painting

ROLE_WORDS = SECTIONS   # what a timepoint is, in the words of its section
# The crude is the subject (teal), a clean reference the reference (purple), a column fraction a part of the crude (blue).
ROLE_COLOURS = {"starting material": COLORS["purple"], "reaction": COLORS["teal"], "after workup": COLORS["text_2"],
                FRACTION_ROLE: COLORS["blue"]}
CHIP_MIME = "application/x-shift-happens-timepoint"
SPECTRUM_MIME = "application/x-shift-happens-spectrum"   # data: a spectrum's or run's id, UTF-8; the NMR viewer's chips drag it
NAME_LENGTH = 40   # characters of a file name in the chip's menu before its middle is cut out; the hover text has it whole
ROLE_PLACE = "To change what a compound is, select its card under Structures and use Role."   # the one place for it
CAUTION_WIDTH = 480   # the scheme caution's box over the window, px at most (the theme's Popup is no wider)
NO_STANDARD = "None of these"   # the internal-standard question's last choice


def guess_role(name: str) -> str:
    """What a sample probably is, from words chemists put in folder names; anything else is the reaction mixture."""
    words = set(re.findall(r"[a-z]+", name.lower()))
    if words & {"sm", "starting", "start"}:
        return "starting material"
    if words & {"workup", "wu", "worked", "quenched", "quench"} or "work-up" in name.lower():
        return "after workup"
    return "reaction"


def section_choices(timepoints: list[dict], guessed: str = "reaction", new: bool = False) -> tuple[list[tuple[str, str]], str]:
    """The sections added spectra can be filed in: every timepoint's (its id), then a new one of each kind ("new:<role>"),
    numbered after those there are ("Crude 2", "Column fraction group 1"). With the key chosen at first: a new section of
    ``guessed`` when the folder's name says it is no crude (``guess_role``) or ``new`` asks for a new one; else the
    selected timepoint when it is a crude section (``selected`` in the dicts), else the first crude section."""
    choices = [(item["section"] if item["name"] in (item["section"], "Reaction mixture") else f"{item['section']} ({item['name']})", item["id"])
               for item in timepoints]
    roles = [item["role"] for item in timepoints]
    choices += [(f"{section_names([*[r for r in roles if r == role], role])[-1]} (new)", f"new:{role}") for role in SECTIONS]
    crude = [item for item in timepoints if item["role"] == "reaction"]
    chosen = (f"new:{guessed}" if guessed != "reaction" or new or not crude
              else next((item["id"] for item in crude if item.get("selected")), crude[0]["id"]))
    return choices, chosen


def ask_section(parent, choices: list[tuple[str, str]], chosen: str) -> str | None:
    """Which section added spectra are filed in (``section_choices``): the chosen key, or None to add nothing."""
    labels = [label for label, _key in choices]
    keys = [key for _label, key in choices]
    label, ok = QInputDialog.getItem(parent, "Add spectra", "Section:", labels, keys.index(chosen), False)
    return keys[labels.index(label)] if ok else None


def ask_separate(parent, names: list[str], target: str) -> str | None:
    """Several samples were added at once: "separate" timepoints, all "together" in one, or None to add nothing."""
    listed = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
    box = QMessageBox(QMessageBox.Icon.Question, "Several samples", f"These are {len(names)} samples: {listed}.", parent=parent)
    box.setInformativeText("Samples of one reaction taken at different times, or before and after workup, are "
                           "kept as separate timepoints so that they can be compared.")
    separate = box.addButton("Separate timepoints", QMessageBox.ButtonRole.AcceptRole)
    together = box.addButton(f"All in {target}", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(separate)
    box.exec()
    return "separate" if box.clickedButton() is separate else "together" if box.clickedButton() is together else None


def acquired_words(text: str) -> str:
    """When a run was acquired, as the files write it ("2026-01-01T12:00:00Z"), in this computer's time: "1 Jan 2026, 12:00"."""
    from datetime import datetime
    try:
        when = datetime.fromisoformat(text).astimezone()
    except ValueError:
        return text
    return f"{when.day} {when:%b %Y, %H:%M}"


HERE, NEW = "here", "new"   # where a run goes besides a named timepoint: the one the files were added to, one of its own


class RunsDialog(QDialog):
    """Several LC-MS runs came at once (a result set written for a sequence, a folder of runs, runs beside several
    samples): one row each with its sample name, vial and acquisition time, and the timepoint it goes to, which the
    chemist chooses (files of one sample named a little differently became two samples).
    ``places``: ``[(key, name)]``, the timepoints a run can go to; ``guessed``: ``{row: key}`` for the runs named like
    one. A run the sequence does not call a sample says what it is called (a blank, a standard)."""

    def __init__(self, found: list[dict], guessed: dict, places: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Several LC-MS runs")
        self.places = list(places)
        self.keys = [None] + [key for key, _name in self.places] + [NEW]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD, PAD, PAD, PAD)
        layout.setSpacing(GAP)
        layout.addWidget(set_role(QLabel(f"These are {len(found)} LC-MS runs. Which timepoint does each belong to?"), "sectionTitle"))
        note = set_role(QLabel("A run named like a timepoint is put with it already: check it. A timepoint holds one run."), "muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setContentsMargins(0, GAP_SMALL, 0, GAP_SMALL)
        grid.setHorizontalSpacing(GAP_LARGE)
        grid.setVerticalSpacing(GAP_SMALL)
        self.boxes = []
        for row, run in enumerate(found):
            name = QLabel(run["name"])
            name.setToolTip(str(archives.origin(run["path"])))
            grid.addWidget(name, row, 0)
            words = (f"vial {run['vial']}" if run["vial"] else "", acquired_words(run["acquired"]),
                     "" if run["type"].lower() == "sample" else run["type"])
            for column, word in enumerate(words, 1):
                grid.addWidget(set_role(QLabel(word), "muted"), row, column)
            box = QComboBox()
            box.setAccessibleName(f"Timepoint of {run['name']}")
            box.addItems(["Do not add"] + [name for _key, name in self.places] + ["A new timepoint"])
            box.setCurrentIndex(self.keys.index(guessed[row]) if guessed.get(row) in self.keys[1:] else 0)
            box.currentIndexChanged.connect(self._changed)
            self.boxes.append(box)
            grid.addWidget(box, row, 4)
        grid.setColumnStretch(0, 1)
        scroll = QScrollArea()   # a long sequence scrolls; a short one shows whole
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(rows)
        scroll.setMaximumHeight(360)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox()
        self.add = set_role(buttons.addButton("Add", QDialogButtonBox.ButtonRole.AcceptRole), "primary")
        set_role(buttons.addButton(QDialogButtonBox.StandardButton.Cancel), "secondary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(max(620, rows.sizeHint().width() + 2 * PAD + GAP_LARGE), self.sizeHint().height())
        self._changed()

    def _changed(self):
        placed = list(self.placed().values())
        twice = next((name for key, name in self.places if placed.count(key) > 1), "")
        self.add.setEnabled(bool(placed) and not twice)
        self.add.setToolTip(f"Two runs go to {twice}, and a timepoint holds one run" if twice else
                            "" if placed else "Choose a timepoint for the runs to add first")

    def placed(self) -> dict:
        """``{row: key}`` for the runs to add: a key of ``places``, or NEW for a timepoint of its own."""
        return {row: self.keys[box.currentIndex()] for row, box in enumerate(self.boxes) if box.currentIndex()}


def ask_runs(parent, found: list[dict], guessed: dict, places: list[tuple[str, str]]) -> dict | None:
    """Where each of several LC-MS runs goes (``RunsDialog``): ``{index in found: key}``, or None to add nothing."""
    dialog = RunsDialog(found, guessed, places, parent)
    try:
        return dialog.placed() if dialog.exec() == QDialog.DialogCode.Accepted else None
    finally:
        dialog.deleteLater()


def ask_split(parent, name: str, groups: dict) -> bool:
    """A dropped folder held spectra in several NMR solvents: True to give each solvent a timepoint of its own."""
    counts = ", ".join(f"{solvent} ({len(ids)} spectr{'um' if len(ids) == 1 else 'a'})" for solvent, ids in groups.items())
    box = QMessageBox(QMessageBox.Icon.Question, "Spectra in several solvents", f"{name} holds spectra in {counts}.", parent=parent)
    box.setInformativeText("Shifts move with the solvent, so spectra in different solvents are compared one solvent "
                           "at a time. The solvent with the most spectra stays in this timepoint; each other one gets "
                           "a timepoint of its own.")
    split = box.addButton("One timepoint per solvent", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Keep together", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(split)
    box.exec()
    return box.clickedButton() is split


def _named_by(lines, relative: Path):
    """The scheme.txt timepoint line that names a found sample or run (by the path itself, one inside it or one around
    it), or None."""
    found = PurePosixPath(relative.as_posix())
    for line in lines:
        for name in line["files"]:
            named = PurePosixPath(name.replace("\\", "/").strip("/"))
            if found == named or found.is_relative_to(named) or named.is_relative_to(found):
                return line
    return None


def ask_standard(parent, choices: list[dict]) -> dict | None:
    """Which compound is the internal standard, when the conditions name one that scheme.txt does not make clear;
    None when the chemist says none of them."""
    from PySide6.QtWidgets import QInputDialog
    names = [choice["name"] for choice in choices] + [NO_STANDARD]
    picked, taken = QInputDialog.getItem(parent, "Internal standard", "The conditions name an internal standard. Which "
                                         "compound is it?", names, 0, False)
    return next((choice for choice in choices if taken and choice["name"] == picked), None)


def ask_scheme(parent, name: str, replace: bool) -> bool:
    """Added files brought a scheme.txt with a reaction: use it? With no scheme yet "Use it" is the default; over the
    experiment's own scheme, keeping that one is."""
    box = QMessageBox(QMessageBox.Icon.Question, "Reaction in scheme.txt",
                      f"{name} has a scheme.txt with a reaction. " + ("Replace this experiment's scheme with it?" if replace
                                                                     else "Use it as this experiment's scheme?"), parent=parent)
    if replace:
        box.setInformativeText("The compounds the current scheme listed stay in the structure list; remove any you no "
                               "longer want.")
    use = box.addButton("Replace it" if replace else "Use it", QMessageBox.ButtonRole.AcceptRole)
    keep = box.addButton("Keep the current one" if replace else "Not now", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(keep if replace else use)
    box.exec()
    return box.clickedButton() is use


def confirm_remove(parent, name: str, held: str) -> bool:
    """Ask before a timepoint that holds spectra is removed; an empty one goes without a question."""
    box = QMessageBox(QMessageBox.Icon.Warning, "Remove timepoint", f"Remove “{name}” ({held}) from this experiment?",
                      QMessageBox.StandardButton.Cancel, parent)
    box.setInformativeText("Its spectra and what was picked or assigned in them are removed from the experiment. "
                           "Your instrument files are not touched.")
    remove = box.addButton("Remove", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is remove


def confirm_remove_spectrum(parent, label: str) -> bool:
    """Ask before one spectrum or LC-MS run is taken out of the experiment; ``label`` is how it is named ("¹³C ·
    Sample-7-RP1/3"). Also for the NMR viewer's chips, so both places ask the same."""
    box = QMessageBox(QMessageBox.Icon.Question, "Remove spectrum",
                      f"Remove {label} from this experiment? The file on disk is not touched.",
                      QMessageBox.StandardButton.Cancel, parent)
    remove = box.addButton("Remove", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is remove


def source_of(experiment: dict) -> tuple[str, str]:
    """Where a spectrum came from, as (folder, item): ("Run-1-30min", "1") for experiment 1 of a TopSpin sample
    folder, ("", "crude.jdx") for a file. A record that names no source gives its own name."""
    folder, _, item = (experiment.get("source_name") or experiment.get("name") or experiment["kind"]).rpartition("/")
    return folder, item


def kind_names(spectra: list[dict]) -> dict:
    """``{id: "¹H"}``, with a number from the second spectrum of one kind on ("¹H 2"), as the NMR viewer names them."""
    seen, found = {}, {}
    for item in spectra:
        seen[item["kind"]] = seen.get(item["kind"], 0) + 1
        found[item["id"]] = NUCLEUS.get(item["kind"], item["kind"]) + (f" {seen[item['kind']]}" if seen[item["kind"]] > 1 else "")
    return found


class TimepointChip(QFrame):
    """One timepoint on one line: a tick for being shown, its name, how many spectra it holds, and a menu that also
    shows each spectrum or moves it to another timepoint."""
    clicked = Signal(str)
    shown_changed = Signal(str, bool)
    renamed = Signal(str, str)
    role_chosen = Signal(str, str)
    files_dropped = Signal(str, list)
    spectrum_dropped = Signal(str, str)      # the spectrum's id, this timepoint's id
    spectrum_chosen = Signal(str, str)       # this timepoint's id, the spectrum's id: show it
    spectrum_moved = Signal(str, str)        # the spectrum's id, the timepoint's id ("" for a new timepoint)
    spectrum_removed = Signal(str, str)      # the spectrum's id, how it is named in the menu
    files_requested = Signal(str)            # id: files or folders are wanted for it
    moved = Signal(str, str, bool)           # the dragged id, the id it was dropped on, whether before it
    nudged = Signal(str, int)                # id, -1 for left or +1 for right
    remove_requested = Signal(str)

    def __init__(self, timepoint: dict, held: str, selected: bool, shown: bool, spectra=(), others=(), spectrum="", parent=None):
        """``spectra``: the timepoint's spectra and LC-MS runs (``session.experiments``); ``others``: ``(id, name)`` of
        the other timepoints, for the menu; ``spectrum``: the id of the spectrum the viewer shows."""
        super().__init__(parent)
        self.timepoint = timepoint
        self.id = timepoint["id"]
        self._pressed = None
        self.spectra = {}   # id of a spectrum or LC-MS run -> its submenu in the chip's menu
        self._titles = {}   # id of a spectrum or LC-MS run -> its submenu's title without "(on show)"
        self.selected = None
        self.set_selected(selected)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(f"Timepoint {timepoint['name']}")
        names = kind_names(list(spectra))
        listed = [f"{names[item['id']]} · {'/'.join(filter(None, source_of(item)))}" + (f"\n    {item['source_path']}" if item.get("source_path") else "")
                  for item in spectra]
        self.setToolTip("\n".join([f"{timepoint['section']} · {held}", *listed,
                                   "Drop files or a spectrum of another timepoint here to add them. Drag to reorder."]))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(GAP_LARGE, GAP_SMALL, GAP, GAP_SMALL)
        layout.setSpacing(GAP)
        self.tick = QCheckBox()
        self.tick.setChecked(shown)
        self.tick.setAccessibleName(f"Show {timepoint['name']} in the viewers")
        self.tick.setToolTip("Show in the viewers. Tick several timepoints to stack them.")
        self.tick.setCursor(Qt.CursorShape.ArrowCursor)
        self.tick.clicked.connect(lambda on: self.shown_changed.emit(self.id, on))
        layout.addWidget(self.tick)
        dot = QLabel()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(f"background: {ROLE_COLOURS[timepoint['role']]}; border-radius: 4px;")
        layout.addWidget(dot)
        self.section = QLabel(timepoint["section"])   # the section it is filed in; its name follows when it says more
        set_role(self.section, "cardTitle")
        layout.addWidget(self.section)
        self.name = QLabel(timepoint["name"])
        self.plain = timepoint["name"] in (timepoint["section"], "Reaction mixture")   # a name that says nothing more is not shown
        layout.addWidget(self.name)
        self.name.setVisible(not self.plain)
        self.held = QLabel(held)   # "6 spectra"; the hover text and the menu name each one
        set_role(self.held, "muted")
        layout.addWidget(self.held)
        layout.addStretch(1)
        self.editor = QLineEdit(timepoint["name"])   # takes the place of the two labels while the name is changed
        self.editor.setAccessibleName("Name of the timepoint")
        self.editor.setMinimumWidth(150)
        self.editor.editingFinished.connect(self._finish_rename)
        self.editor.hide()
        layout.addWidget(self.editor)
        self.menu_button = QToolButton()
        self.menu_button.setArrowType(Qt.ArrowType.DownArrow)
        self.menu_button.setAccessibleName(f"Change {timepoint['name']}")
        self.menu_button.setToolTip("Its spectra, name and section; add files, move or remove it")
        self.menu_button.setCursor(Qt.CursorShape.ArrowCursor)
        set_role(self.menu_button, "ghost")
        self.menu = QMenu(self.menu_button)
        if spectra:   # each spectrum: show it, or move it to another timepoint
            self.menu.addSection("Spectra")
            for item in spectra:
                source = "/".join(filter(None, source_of(item)))
                shown = source if len(source) <= NAME_LENGTH else f"{source[:NAME_LENGTH // 2]}…{source[-(NAME_LENGTH // 2 - 1):]}"
                self._titles[item["id"]] = f"{names[item['id']]} · {shown}"
                entry = self.spectra[item["id"]] = self.menu.addMenu(self._titles[item["id"]])
                entry.setToolTipsVisible(True)
                entry.addAction("Show", lambda key=item["id"]: self.spectrum_chosen.emit(self.id, key))
                entry.addSeparator()
                for timepoint_id, other in others:
                    entry.addAction(f"Move to {other}", lambda key=item["id"], timepoint_id=timepoint_id: self.spectrum_moved.emit(key, timepoint_id))
                entry.addAction("Move to a new timepoint", lambda key=item["id"]: self.spectrum_moved.emit(key, ""))
                entry.addSeparator()
                label = f"{names[item['id']]} · {source}"
                entry.addAction("Remove this spectrum…", lambda key=item["id"], label=label: self.spectrum_removed.emit(key, label))
            self.menu.addSection("Timepoint")
        self.menu.addAction("Rename", self.start_rename)
        self.menu.addAction(choose_paths.WORDS, lambda: self.files_requested.emit(self.id))
        self.menu.addSeparator()
        self.role_actions = QActionGroup(self.menu)
        for role, word in ROLE_WORDS.items():
            action = QAction(word, self.menu, checkable=True, checked=role == timepoint["role"])
            action.triggered.connect(lambda _on, role=role: self.role_chosen.emit(self.id, role))
            self.role_actions.addAction(action)
            self.menu.addAction(action)
        self.menu.addSeparator()
        self.left_action = self.menu.addAction("Move left", lambda: self.nudged.emit(self.id, -1))
        self.right_action = self.menu.addAction("Move right", lambda: self.nudged.emit(self.id, 1))
        self.menu.addSeparator()
        self.remove_action = self.menu.addAction("Remove…", lambda: self.remove_requested.emit(self.id))
        self.menu_button.clicked.connect(lambda: self.menu.popup(self.menu_button.mapToGlobal(self.menu_button.rect().bottomLeft())))
        layout.addWidget(self.menu_button)
        self.on_show = None
        self.set_on_show(spectrum)

    def set_selected(self, selected: bool):
        """Whether this is the current timepoint (the card's outline); restyled only when it changes."""
        if selected != self.selected:
            self.selected = selected
            set_role(self, "card", selected="true" if selected else "false")

    def set_on_show(self, spectrum: str):
        """Say "(on show)" in the menu beside the spectrum the viewer shows, and nowhere else."""
        if spectrum != self.on_show:
            for key in (self.on_show, spectrum):
                if key in self.spectra:
                    self.spectra[key].setTitle(self._titles[key] + ("  (on show)" if key == spectrum else ""))
            self.on_show = spectrum

    # ---- renaming in place --------------------------------------------------------------------------------------

    def _edit(self, on: bool):
        self.section.setVisible(not on)
        self.name.setVisible(not on and not self.plain)
        self.held.setVisible(not on)
        self.editor.setVisible(on)

    def start_rename(self):
        self.editor.setText(self.timepoint["name"])
        self._edit(True)
        self.editor.selectAll()
        self.editor.setFocus()

    def _finish_rename(self):
        if self.editor.isHidden():
            return
        self._edit(False)
        name = self.editor.text().strip()
        if name and name != self.timepoint["name"]:
            self.renamed.emit(self.id, name)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and not self.editor.isHidden():
            self.editor.setText(self.timepoint["name"])
            self._edit(False)
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self.id)
        elif event.key() == Qt.Key.Key_F2:
            self.start_rename()
        else:
            super().keyPressEvent(event)

    # ---- click, drag to reorder, drop files ---------------------------------------------------------------------

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.position().toPoint()

    def mouseMoveEvent(self, event):
        if self._pressed is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        if (event.position().toPoint() - self._pressed).manhattanLength() < QApplication.startDragDistance():
            return
        self._pressed = None
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(CHIP_MIME, self.id.encode("utf-8"))
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(QPoint(12, self.height() // 2))
        drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressed is not None and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.id)
        self._pressed = None

    def mouseDoubleClickEvent(self, event):
        self.start_rename()

    def _mark(self, on: bool):
        set_role(self, "card", suggested="true" if on else "false")   # a dashed outline, like the drop area's

    @staticmethod
    def _accepts(mime) -> bool:
        return mime.hasFormat(CHIP_MIME) or mime.hasFormat(SPECTRUM_MIME) or any(url.isLocalFile() for url in mime.urls())

    def dragEnterEvent(self, event):
        if self._accepts(event.mimeData()):
            self._mark(True)
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self._accepts(event.mimeData()):
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self._mark(False)

    def dropEvent(self, event):
        self._mark(False)
        mime = event.mimeData()
        if mime.hasFormat(CHIP_MIME):
            dragged = bytes(mime.data(CHIP_MIME)).decode("utf-8")
            if dragged != self.id:
                self.moved.emit(dragged, self.id, event.position().x() < self.width() / 2)
            event.acceptProposedAction()
        elif mime.hasFormat(SPECTRUM_MIME):
            self.spectrum_dropped.emit(bytes(mime.data(SPECTRUM_MIME)).decode("utf-8"), self.id)
            event.acceptProposedAction()
        elif self._accepts(mime):
            self.files_dropped.emit(self.id, [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()])
            event.acceptProposedAction()


LEAST_ROOM = 300   # px the chip strip keeps however small the window; past it the chips scroll sideways


class ChipStrip(QScrollArea):
    """The row of chips: as wide as the chips while there is room, scrolling sideways when there is not."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        holder = QWidget()
        self.row = QHBoxLayout(holder)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(GAP)
        self.setWidget(holder)

    def sizeHint(self):
        # Room for the sideways scroll bar only while the chips are wider than the strip: otherwise every chip
        # would stand that much taller than it needs.
        wanted = self.widget().sizeHint()
        crowded = 0 < self.width() < wanted.width()
        return QSize(wanted.width(), wanted.height() + (self.horizontalScrollBar().sizeHint().height() if crowded else 0))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.updateGeometry()   # crowded or not may have changed

    def minimumSizeHint(self):
        # As wide as the chips up to LEAST_ROOM: an experiment's one or two timepoints never run under a scroll bar
        # (a Reaction scheme button took 158 px of this row, and a fixed 120 px let the chips be squeezed).
        return QSize(min(self.widget().sizeHint().width(), LEAST_ROOM), self.sizeHint().height())

    def eventFilter(self, watched, event):
        # A scroll area follows its content's layout only for its scroll bars; its own size must follow too.
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(watched, event)


class TimepointBar(QWidget):
    exports_dropped = Signal(list)   # exported experiments (.shexp) among added files: the window opens each

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.chips = {}
        self._content = None  # what the chips were made from: they are made anew only when it changes
        self.notes = []       # every sentence shown under the chips
        self.cautions = []    # those of them that say something was not read
        self.setAcceptDrops(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(GAP)
        top = QHBoxLayout()
        top.setSpacing(GAP)
        self.strip = ChipStrip()
        self.row = self.strip.row
        top.addWidget(self.strip)
        self.add_button = QPushButton("Add timepoint")
        self.add_button.setToolTip("A new section: a later crude, a clean reference, a column fraction group, or the mixture after workup. "
                                   "You can also drop its files here, or a spectrum of another timepoint.")
        set_role(self.add_button, "ghost")
        self.add_button.clicked.connect(self.start_adding)
        top.addWidget(self.add_button)
        self.form = QWidget()
        form = QHBoxLayout(self.form)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(GAP)
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("Name, for example 30 min")
        self.new_name.setAccessibleName("Name of the new timepoint")
        self.new_name.setMinimumWidth(170)
        self.new_name.returnPressed.connect(self.finish_adding)
        form.addWidget(self.new_name)
        self.new_role = QComboBox()
        self.new_role.setAccessibleName("What the new timepoint is")
        for role, word in ROLE_WORDS.items():
            self.new_role.addItem(word, role)
        form.addWidget(self.new_role)
        self.confirm_add = QPushButton("Add")   # the default look: the workbench's one primary button is "Automatically analyze"
        self.confirm_add.clicked.connect(self.finish_adding)
        form.addWidget(self.confirm_add)
        self.cancel_add = QPushButton("Cancel")
        set_role(self.cancel_add, "ghost")
        self.cancel_add.clicked.connect(self.stop_adding)
        form.addWidget(self.cancel_add)
        self.form.hide()
        top.addWidget(self.form)
        self.reading = QLabel("Reading files…")
        set_role(self.reading, "muted")
        self.reading.hide()
        top.addWidget(self.reading)
        # How the scheme was read, in words. It takes the width the chips leave and is cut with an ellipsis in a
        # narrow window: at its full length it left the chips 120 px of a 1139 px window.
        # While the scheme, as read, cannot be the reaction that was run: a caution sign, and
        # a box floating over the window that says why. The box opens by itself when a caution first appears, closes
        # with its x, and opens again from the sign; it takes no room from the spectra.
        self.caution_button = set_role(QToolButton(), "alert")   # the theme's small round red "!"
        self.caution_button.setText("!")
        self.caution_button.setAccessibleName("Show the caution about the scheme")
        self.caution_button.setToolTip("Show the caution about the scheme: as read, it cannot be the reaction that was run.")
        self.caution_button.clicked.connect(self.open_caution)
        self.caution_button.hide()
        top.addWidget(self.caution_button)
        top.addStretch(1)
        outer.addLayout(top)
        self.scheme_caution = Popup(caution=True, parent=self)   # placed over the window when shown, never in a layout
        self.scheme_text = self.scheme_caution.label
        self.caution_close = self.scheme_caution.close_button
        self.caution_close.setToolTip("Close; the red ! opens it again")
        self._cautioned = ""   # the caution last opened by itself, so that it opens by itself once
        self.notice = QFrame()
        set_role(self.notice, "warning")
        notice = QHBoxLayout(self.notice)   # one line: the first sentence, how many more (a click shows them all), Dismiss
        notice.setContentsMargins(PAD, GAP_SMALL, GAP, GAP_SMALL)
        notice.setSpacing(GAP)
        self.notice_text = Elided()
        notice.addWidget(self.notice_text, 1)
        self.more = set_role(QPushButton(), "link")
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.clicked.connect(self.show_all_notes)
        notice.addWidget(self.more)
        dismiss = QPushButton("Dismiss")
        dismiss.setAccessibleName("Dismiss the notes about what was added")
        set_role(dismiss, "ghost")
        dismiss.clicked.connect(self.clear_notes)
        notice.addWidget(dismiss)
        self.notice.hide()
        outer.addWidget(self.notice)
        self._reading = 0   # imports this bar asked for that have not reported yet
        self._made = set()  # timepoints made for a drop whose reading has not reported yet
        self._scratch = []  # folders of scheme files written for an import, removed once every import has reported
        self._unpacked = []   # paths taken from archives' temporary copies, which go once every import has reported
        self._scheme = None     # a taken scheme.txt as read: its names, conditions and standard go in once it is listed
        session.changed.connect(self._on_changed)
        session.timepoint_selected.connect(self.refresh)
        session.spectrum_selected.connect(self.refresh)   # the chip's menu says which spectrum is on show
        session.imported.connect(self._imported)
        self.refresh()
        self.show_scheme()

    # ---- drawing ------------------------------------------------------------------------------------------------

    def _on_changed(self, kind: str):
        if kind in ("timepoints", "spectra", "shown"):
            self.refresh()
        elif kind == "structures":
            self.show_scheme()

    def show_scheme(self):
        """Keep a red sign while the scheme cannot be the reaction that was run (no line saying how it was read)."""
        scheme = self.session.scheme()
        caution = scheme_caution(scheme) if scheme else ""
        self.scheme_caution.setText(f"{caution} {ROLE_PLACE}" if caution else "")
        self.caution_button.setVisible(bool(caution))
        if not caution:
            self.scheme_caution.hide()
        elif caution != self._cautioned:   # a new caution opens by itself, once
            self.open_caution()
        self._cautioned = caution

    def open_caution(self):
        """Show the box that says why the scheme cannot be right, over the window under its sign."""
        window = self.window()
        if self.scheme_caution.parentWidget() is not window:
            self.scheme_caution.setParent(window)
            self.scheme_caution.hide()
        self._place_caution()
        self.scheme_caution.open()

    def _place_caution(self):
        window = self.window()
        anchor = self.caution_button if self.caution_button.isVisible() else self
        width = max(240, min(CAUTION_WIDTH, window.width() - 2 * PAD))
        self.scheme_caution.setFixedWidth(width)
        self.scheme_caution.adjustSize()
        corner = anchor.mapTo(window, QPoint(0, anchor.height() + GAP_SMALL))
        self.scheme_caution.move(max(PAD, min(corner.x(), window.width() - width - PAD)), corner.y())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.scheme_caution.isVisible():
            self._place_caution()

    @staticmethod
    def _held(spectra) -> str:
        kinds = [item["kind"] for item in spectra]
        spectra, runs = sum(kind != "LC-MS" for kind in kinds), sum(kind == "LC-MS" for kind in kinds)
        parts = ([f"{spectra} spectrum" if spectra == 1 else f"{spectra} spectra"] if spectra else []) + (["LC-MS"] if runs else [])
        return " · ".join(parts) or "empty"

    def refresh(self):
        """Show every timepoint as a chip. The chips are made anew only when what they hold changed (timepoints,
        their spectra, names, roles, order): a change of the selected timepoint or spectrum, or of those shown, is
        set on the chips there are. Making them anew held the window 110-180 ms at every spectrum chosen on a
        12-spectrum crude."""
        timepoints = self.session.timepoints()
        selected, shown, spectrum = self.session.selected_timepoint(), set(self.session.shown_timepoints()), self.session.selected_spectrum()
        held = {}
        for experiment in self.session.experiments():
            held.setdefault(experiment["timepoint_id"], []).append(experiment)
        content = [(timepoint, held.get(timepoint["id"], [])) for timepoint in timepoints]
        if content != self._content:
            self._build(timepoints, held, selected, shown, spectrum)
            self._content = content
        for key, chip in self.chips.items():
            chip.set_selected(key == selected)
            chip.tick.setChecked(key in shown)
            chip.set_on_show(spectrum)
        if selected in self.chips:
            self.strip.ensureWidgetVisible(self.chips[selected])   # when there are more chips than fit, the current one is in view

    def _build(self, timepoints, held, selected, shown, spectrum):
        before = {key: chip.held.text() for key, chip in self.chips.items()}   # what each chip said, to flash a change
        for chip in self.chips.values():
            self.row.removeWidget(chip)
            chip.setParent(None)
            chip.deleteLater()
        self.chips = {}
        for place, timepoint in enumerate(timepoints):
            others = [(other["id"], other["name"]) for other in timepoints if other["id"] != timepoint["id"]]
            chip = TimepointChip(timepoint, self._held(held.get(timepoint["id"], [])), timepoint["id"] == selected,
                                 timepoint["id"] in shown, held.get(timepoint["id"], []), others, spectrum)
            chip.spectrum_dropped.connect(self.move_spectrum)
            chip.spectrum_chosen.connect(self.show_spectrum)
            chip.spectrum_moved.connect(lambda experiment_id, target: self.move_spectrum(experiment_id, target or None))
            chip.spectrum_removed.connect(self.remove_spectrum)
            chip.left_action.setEnabled(place > 0)
            chip.right_action.setEnabled(place < len(timepoints) - 1)
            chip.clicked.connect(self.select)
            chip.shown_changed.connect(self.set_shown)
            chip.renamed.connect(self.session.rename_timepoint)
            chip.role_chosen.connect(self.session.set_timepoint_role)
            chip.files_dropped.connect(lambda timepoint_id, paths: self.take_paths(paths, timepoint_id))
            chip.files_requested.connect(self.choose)
            chip.moved.connect(self.move)
            chip.nudged.connect(self.nudge)
            chip.remove_requested.connect(self.remove)
            self.row.addWidget(chip)
            chip.show()   # at once, not by the layout's queued call, so the strip is sized for it in this same turn
            self.chips[timepoint["id"]] = chip
        self.strip.updateGeometry()
        for key, chip in self.chips.items():   # a count that changed in place comes in from faint (the theme's motion)
            if key in before and before[key] != chip.held.text():
                flash(chip.held)

    def _ids(self) -> list[str]:
        return [timepoint["id"] for timepoint in self.session.timepoints()]

    # ---- the spectra of a timepoint -----------------------------------------------------------------------------

    def show_spectrum(self, timepoint_id: str, experiment_id: str):
        """Show one spectrum or LC-MS run in the viewer, with its timepoint."""
        if timepoint_id != self.session.selected_timepoint():
            self.session.select_timepoint(timepoint_id)
        self.session.select_spectrum(experiment_id)

    def remove_spectrum(self, experiment_id: str, label: str):
        """Take one spectrum or LC-MS run out of the experiment, after a yes; the file on disk is not touched. The
        session removes what was computed from it and marks the results out of date; a refusal is said under the bar."""
        if not confirm_remove_spectrum(self, label):
            return
        try:
            self.session.remove_spectrum(experiment_id)
        except ValueError as error:   # an analysis is running, or this one cannot be removed
            self.add_notes([str(error)], caution=True)

    def move_spectrum(self, experiment_id: str, timepoint_id: str | None = None):
        """Put a spectrum or LC-MS run under another timepoint; without one, under a new timepoint whose name is
        asked for in its chip at once. The session marks the results that used it as out of date."""
        held = next((item for item in self.session.experiments() if item["id"] == experiment_id), None)
        if held is None or held["timepoint_id"] == timepoint_id:
            return
        made = None if timepoint_id else self.session.add_timepoint("New timepoint")
        try:
            self.session.move_spectrum(experiment_id, timepoint_id or made)
        except ValueError as error:   # an analysis is running, or this one cannot be moved
            if made:
                self.session.remove_timepoint(made)
            self.add_notes([str(error)], caution=True)
            return
        if made in self.chips:
            self.chips[made].start_rename()

    # ---- shown, order -------------------------------------------------------------------------------------------

    def select(self, timepoint_id: str):
        """Make one timepoint the current one; the session shows it alone unless it is among the stacked ones."""
        self.session.select_timepoint(timepoint_id)

    def set_shown(self, timepoint_id: str, shown: bool):
        """Stack a timepoint in the viewers or take it out; the last one shown stays."""
        ids = self._ids()
        wanted = set(self.session.shown_timepoints()) - {timepoint_id} | ({timepoint_id} if shown else set())
        if not wanted:
            self.refresh()   # puts the tick back
            return
        ordered = [item for item in ids if item in wanted]
        self.session.show_timepoints(ordered)
        if self.session.selected_timepoint() not in wanted:
            self.session.select_timepoint(ordered[0])

    def move(self, dragged: str, target: str, before: bool):
        ids = [item for item in self._ids() if item != dragged]
        ids.insert(ids.index(target) + (0 if before else 1), dragged)
        self.session.reorder_timepoints(ids)

    def remove(self, timepoint_id: str):
        """Take a timepoint out of the experiment, after a confirmation when it holds anything."""
        chip = self.chips[timepoint_id]
        if self.session.experiments(timepoint_id) and not confirm_remove(self, chip.timepoint["name"], chip.held.text()):
            return
        try:
            self.session.remove_timepoint(timepoint_id)
        except ValueError as error:   # the experiment's own reaction timepoint, or an analysis is running
            self.add_notes([str(error)], caution=True)

    def nudge(self, timepoint_id: str, step: int):
        ids = self._ids()
        place = ids.index(timepoint_id)
        if 0 <= place + step < len(ids):
            ids[place], ids[place + step] = ids[place + step], ids[place]
            self.session.reorder_timepoints(ids)

    # ---- adding a timepoint -------------------------------------------------------------------------------------

    def start_adding(self):
        self.add_button.hide()
        self.form.show()
        self.new_name.clear()
        self.new_role.setCurrentIndex(list(ROLE_WORDS).index("reaction"))
        self.new_name.setFocus()

    def stop_adding(self):
        self.form.hide()
        self.add_button.show()

    def finish_adding(self):
        role = self.new_role.currentData()
        added = self.session.add_timepoint(self.new_name.text().strip() or ROLE_WORDS[role], role)
        self.stop_adding()
        self.select(added)

    # ---- adding files -------------------------------------------------------------------------------------------

    def choose(self, timepoint_id: str):
        paths = choose_paths.ask(self, "Choose spectra, sample folders, LC-MS runs or a reaction scheme")
        if paths:
            self.take_paths(paths, timepoint_id)

    def take_paths(self, paths, timepoint_id: str | None = None, new: bool = False):
        """Add dropped or chosen files and folders: to one timepoint, or (``timepoint_id`` None) to the section the
        chemist chooses once for them (``ask_section``; ``new`` preselects a new crude section). An archive is taken
        as what it holds. Several samples at once are offered as separate timepoints, and of several LC-MS runs at
        once (a result set written for a sequence, a folder of runs) the chemist says which timepoint each goes to (``_place_runs``).
        A scheme or an LC-MS run among them is added to the experiment either way, and whatever could not be read is
        said under the bar.
        """
        try:
            self._take([Path(path) for path in paths], timepoint_id, new)
        finally:
            self._tidy()   # nothing was handed to the session (a question was cancelled): the archives' copies go now

    def _take(self, paths, timepoint_id, new):
        texts = [path for path in paths if path.is_file() and path.name.lower() == "scheme.txt"]   # chosen with Add files or folders
        items = while_painting(sort_paths, [path for path in paths if path not in texts])   # a large archive takes seconds to unpack
        self._unpacked += [item["path"] for item in items]
        notes, bundled, remarks = [], [], []
        for bundle in [item for item in items if item["kind"] == "bundle"]:
            found, said, told = self._unpack_bundle(bundle["path"])
            bundled += found
            notes += said
            remarks += told
        items = [item for item in items if item["kind"] != "bundle"]
        exports = [item["path"] for item in items if item["kind"] == "export"]
        if exports:
            self.exports_dropped.emit(exports)
        notes += [item["detail"] for item in items if item["kind"] == "unreadable"]
        notes += [f"{item['label']} is another experiment. Open it from Experiments." for item in items if item["kind"] == "experiment"]
        spectra = [item for item in items if item["kind"] == "nmr"]
        others = [item["path"] for item in items + bundled if item["kind"] == "scheme"]
        added = [item["path"] for item in items + bundled if item["kind"] == "lcms" and not item.get("timepoint")]
        found = [run for path in added for run in runs(path)]   # a result set written for a sequence is several
        for text in texts:
            from ... import batch
            scheme = batch.read_scheme(text.read_text(encoding="utf-8-sig"))
            notes += scheme["notes"]
            offered = self._offer_scheme(scheme, text.parent.name)
            others += [offered] if offered else []
        # A bundle's samples are one tube's, so they are not offered as separate timepoints: they go to the chosen one,
        # except those its scheme.txt puts in a timepoint of their own (as Batch does).
        held = [item["path"] for item in bundled if item["kind"] == "nmr" and not item.get("timepoint")]
        apart = {}
        for item in bundled:
            if item.get("timepoint"):
                apart.setdefault(item["timepoint"], []).append(item["path"])
        samples = samples_of(spectra)
        listed = self.session.timepoints()
        timepoints = {timepoint["id"]: timepoint for timepoint in listed}
        target = None if new else timepoint_id or self.session.selected_timepoint()
        role = None   # the role of a new section the spectra are filed in
        if timepoint_id is None and (spectra or held):
            selected = self.session.selected_timepoint()
            choices, chosen = section_choices([dict(item, selected=item["id"] == selected) for item in listed],
                                              guess_role(Path(samples[0] if samples else held[0]).name), new)
            key = ask_section(self, choices, chosen)
            if key is None:
                return
            target, role = (None, key[4:]) if key.startswith("new:") else (key, None)
        separate = False
        if len(samples) > 1:
            answer = ask_separate(self, [Path(sample).name for sample in samples],
                                  timepoints[target]["name"] if target in timepoints else "one new timepoint")
            if answer is None:
                return
            separate = answer == "separate"
        placed = None   # several runs, or runs beside several samples: each run to read and the timepoint it goes to
        if len(found) > 1 or found and separate:
            aim = (timepoints[target]["name"] if target in timepoints else Path(samples[0] if samples else held[0]).name
                   if samples or held else "a new timepoint")
            placed = self._place_runs(found, target, timepoints, [Path(sample).name for sample in samples] if separate else [], aim, remarks)
            if placed is None:
                return
            added = []
        others += added
        self.add_notes(notes, caution=True)
        self.add_notes(remarks)   # what a bundle gave: grey, after anything left out
        if others:
            self._read(others, target)
        first, made_for = None, {}   # made_for: the timepoint each sample got
        if separate:
            # The one empty timepoint a new experiment starts with takes the first sample, so none is left empty.
            free = [target] if target in timepoints and not timepoints[target]["experiment_ids"] else []
            for sample in samples:
                name = Path(sample).name
                # a folder whose name says what it is (a starting material, a workup) is that; the rest the chosen section
                kind = guess_role(name) if guess_role(name) != "reaction" else role or timepoints.get(target, {}).get("role", "reaction")
                if free:
                    place = free.pop()
                    self.session.rename_timepoint(place, name)
                    if kind != timepoints[place]["role"]:
                        self.session.set_timepoint_role(place, kind)
                else:
                    place = self.session.add_timepoint(name, kind)
                    self._made.add(place)
                first = first or place
                made_for.setdefault(name, place)
                self._read([item["path"] for item in spectra if item["sample"] == sample], place)
        elif spectra or held:
            if target is None:
                name = Path(samples[0] if samples else held[0]).name
                target = self.session.add_timepoint(name, role or guess_role(name))
                self._made.add(target)
            first = target
            self._read([item["path"] for item in spectra] + held, target)
        if held and separate:   # the samples were spread over timepoints; a bundle's own stay together in the first
            self._read(held, first)
        for (name, kind), files in apart.items():
            place = self.session.add_timepoint(name, kind)
            self._made.add(place)
            self._read(files, place)
        for run, key in placed or []:   # after the samples' timepoints exist
            if key == NEW:
                place = self.session.add_timepoint(run["name"], role or timepoints.get(target, {}).get("role", "reaction"))
                self._made.add(place)
            else:
                place = (first or target) if key == HERE else made_for.get(key[len("sample:"):]) if key.startswith("sample:") else key
            self._read([run["path"]], place)
        if first:
            self.select(first)

    def _place_runs(self, found: list[dict], target, timepoints: dict, ahead: list[str], aim: str, remarks: list) -> list | None:
        """Where each of several LC-MS runs added at once goes: ``[(run, key)]``, None when the chemist adds nothing.
        ``key``: a timepoint's id, HERE (the timepoint the files were added to, named ``aim``), "sample:<name>" (a
        sample added with them that gets a timepoint of its own, ``ahead``) or NEW.

        With one timepoint to go to, the one run named like it or like the experiment, or the only sample among blanks
        and standards, is taken without a question and ``remarks`` says so (``chromatography.run_choice``). Beside
        several samples, the runs go to the samples named exactly like them without a question when that places every
        run the sequence calls a sample. Otherwise the chemist says (``ask_runs``); a run named like one timepoint
        (``same_sample``, then ``similar_sample``) is put with it already, except with a timepoint that holds a run."""
        if not ahead:
            picked, sure = run_choice(found, [aim, self.session.name])
            if sure:
                name = found[picked[0]]["name"]
                why = ("it is named like this timepoint or experiment" if any(same_sample(name, other) for other in (aim, self.session.name))
                       else "it is the only one its sequence calls a sample")
                remarks.append(f"Of the {len(found)} LC-MS runs added, {name} was read: {why}. Add another by its own file.")
                return [(found[picked[0]], HERE)]
        holding = {item["timepoint_id"] for item in self.session.experiments() if item["kind"] == "LC-MS"}
        free = target in timepoints and not timepoints[target]["experiment_ids"]   # takes the first sample's name
        places = ([(f"sample:{name}", name) for name in dict.fromkeys(ahead)] if ahead else [(HERE, aim)]) + [
            (key, item["name"]) for key, item in timepoints.items() if key != target or ahead and not free]
        samples = [index for index, run in enumerate(found) if run["type"].lower() == "sample"]
        guessed = {}
        for alike in (same_sample, similar_sample):
            for index in samples:
                name = found[index]["name"]
                fits = [key for key, place in places if key not in guessed.values() and (key == HERE or key not in holding)
                        and (alike(name, place) or key == HERE and alike(name, self.session.name))]
                if index not in guessed and (len(fits) == 1 or fits and alike is same_sample):
                    guessed[index] = fits[0]
            if alike is same_sample and ahead and samples and len(guessed) == len(samples):
                remarks.append("Each LC-MS run was put with the sample named like it: "
                               + ", ".join(found[index]["name"] for index in guessed) + ".")
                return [(found[index], key) for index, key in guessed.items()]
        placed = ask_runs(self, found, guessed, [(key, name + (" (replaces its run)" if (target if key == HERE else key) in holding else ""))
                                                 for key, name in places])
        return None if placed is None else [(found[index], key) for index, key in sorted(placed.items())]

    def _unpack_bundle(self, bundle: Path):
        """A batch bundle (spectra with scheme.txt) added to a timepoint: every sample, all its
        experiments, LC-MS runs and schemes found down its folders, as the start screen walks a folder, and a
        sentence on what was found and on what was left out and why. Its scheme.txt is offered (``ask_scheme``). A
        bundle in an archive is unpacked for it.
        Returns (the items to read, the sentences on what was left out, the sentences on what was found)."""
        name, bundle = Path(bundle).name, Path(bundle)
        if archives.is_archive(bundle):   # read from a temporary copy, which goes once every import has reported
            try:
                bundle = while_painting(archives.unpack, bundle)
            except BridgeError as error:
                return [], [str(error)], []
            self._unpacked.append(bundle)
        look = bundle_look(bundle)
        found = _open_folder(bundle)
        items = [item for item in found if item["kind"] in ("nmr", "lcms", "scheme")]
        said = [item["detail"] for item in found if item["kind"] == "unreadable"]
        told = []
        parts = [f"{item['label']} ({item['detail']})" for item in items if item["kind"] == "nmr"]
        parts += [f"the LC-MS run {Path(item['path']).name}" for item in items if item["kind"] == "lcms"]
        parts += [f"the scheme {Path(item['path']).name}" for item in items if item["kind"] == "scheme"]
        if parts:
            told.append(f"From {name}: {', '.join(parts)}.")
        left = left_out(bundle, items)
        if left:
            listed = ", ".join(left[:6]) + (f" and {len(left) - 6} more" if len(left) > 6 else "")
            said.append(f"Left out of {name}: {listed}, which are not spectra, LC-MS runs or schemes.")
        scheme = (look or {}).get("scheme")
        if scheme:
            said += scheme["notes"]
            lines = scheme["timepoints"]
            own = next((line for line in lines if line["role"] == "reaction"), None)   # the chosen timepoint's files
            for item in items:
                line = _named_by(lines, Path(item["path"]).relative_to(bundle))
                if line is not None and line is not own:
                    item["timepoint"] = (line["name"], line["role"])
            made = list(dict.fromkeys(item["timepoint"][0] for item in items if item.get("timepoint")))
            if made:
                told.append(f"The scheme.txt of {name} puts some of its files in timepoints of their own: "
                            f"{', '.join(made)} {'was' if len(made) == 1 else 'were'} added.")
            offered = self._offer_scheme(scheme, name)
            items += [{"kind": "scheme", "path": offered}] if offered else []
        return items, said, told

    def _offer_scheme(self, scheme: dict, name: str) -> Path | None:
        """The .smi file to import for a scheme.txt that holds a reaction or compounds, if the chemist takes it."""
        if not (scheme["reaction"] or scheme["compounds"]):
            return None
        # a scheme read from a notebook page was accepted in its review (consult_widgets.keep_scheme_text names its folder)
        if not name.endswith(f"({scheme_picture.MARK})") and not ask_scheme(self, name, replace=self.session.scheme() is not None):
            return None
        self._scheme = scheme
        self._scratch.append(Path(tempfile.mkdtemp(prefix="shift-happens-scheme-")))
        return scheme_smiles_file(scheme, self._scratch[-1], f"{name} scheme")

    def _read(self, paths, timepoint_id):
        """Hand files to the session, which reads them in the background and reports with ``imported``."""
        self._reading += 1
        self.reading.show()
        self.session.import_paths([str(path) for path in paths], timepoint_id=timepoint_id)

    def _tidy(self):
        """Once nothing is being read: remove the scheme files written for the reading and the copies archives were
        unpacked to."""
        if not self._reading:
            for folder in self._scratch:
                shutil.rmtree(folder, ignore_errors=True)
            self._scratch.clear()
            archives.discard(*self._unpacked)
            self._unpacked.clear()

    def _imported(self, result: dict):
        """An import is done, this bar's or one the frame started: say what was not read, then the importer's remarks."""
        self._reading = max(0, self._reading - 1)
        if self._scheme and result.get("reaction_id"):   # scheme.txt's names, conditions and standard
            choices, self._scheme = self.session.take_scheme_details(self._scheme), None
            chosen = ask_standard(self, choices) if choices else None
            if chosen:
                self.session.set_internal_standard(chosen["name"], chosen["smiles"])
        self._tidy()
        self.reading.setVisible(self._reading > 0)
        self.add_notes(result["errors"], caution=True)
        made = result["timepoint_id"]
        if made in self._made:   # a timepoint made for files of which none could be read is not left behind empty
            self._made.discard(made)
            if not self.session.experiments(made):
                self.session.remove_timepoint(made)
        self.add_notes([note for note in result["notes"] if note not in result["errors"]])
        for mixed in result.get("mixed_solvents", []):
            if ask_split(self, mixed["name"], mixed["groups"]):
                try:
                    self.session.split_by_solvent(mixed["groups"], made)
                except ValueError as error:   # an analysis started meanwhile
                    self.add_notes([str(error)], caution=True)

    def add_notes(self, notes, caution=False):
        """Show sentences under the chips, each once, on one line: a sentence that says something was not read comes
        first and turns the line red; remarks about what was read (how a spectrum was referenced) stay grey. The
        first sentence is shown, cut with an ellipsis where it does not fit; "and N more" shows them all."""
        new = [note for note in notes if note and note not in self.notes]
        self.notes += new
        if caution:
            self.cautions += new
        ordered = self.cautions + [note for note in self.notes if note not in self.cautions]
        self.notice_text.setText(ordered[0] if ordered else "")
        self.notice_text.setToolTip("\n".join(ordered))
        self.more.setText(f"and {len(ordered) - 1} more" if len(ordered) > 1 else "Show")
        self.more.setVisible(bool(ordered))
        set_role(self.notice, "warning" if self.cautions else "panel")
        self.notice.setVisible(bool(self.notes))

    def show_all_notes(self):
        """Every sentence of the line, in a box under it that closes on a click elsewhere."""
        box = self._all = QFrame(self, Qt.WindowType.Popup)
        set_role(box, "warning" if self.cautions else "panel")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(PAD, GAP, PAD, GAP)
        words = QLabel("\n".join(self.cautions + [note for note in self.notes if note not in self.cautions]))
        words.setWordWrap(True)
        words.setTextFormat(Qt.TextFormat.PlainText)
        words.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(words)
        box.setFixedWidth(max(self.notice.width(), 360))
        box.adjustSize()
        box.move(self.notice.mapToGlobal(QPoint(0, self.notice.height())))
        box.show()

    def clear_notes(self):
        self.notes, self.cautions = [], []
        self.notice.hide()

    # ---- drops on the bar itself --------------------------------------------------------------------------------

    @staticmethod
    def _paths(mime) -> list[Path]:
        return [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._paths(event.mimeData()) or event.mimeData().hasFormat(SPECTRUM_MIME):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        # Files may land anywhere on the bar; a spectrum dragged out of a chip only on "Add timepoint" (or a chip).
        if self._paths(event.mimeData()) or (event.mimeData().hasFormat(SPECTRUM_MIME)
                                              and self.childAt(event.position().toPoint()) is self.add_button):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._paths(event.mimeData())
        over = self.childAt(event.position().toPoint())
        if paths:
            event.acceptProposedAction()
            self.take_paths(paths, new=over is self.add_button)   # on "Add timepoint": a new one; elsewhere: the selected one
        elif event.mimeData().hasFormat(SPECTRUM_MIME) and over is self.add_button:
            event.acceptProposedAction()
            self.move_spectrum(bytes(event.mimeData().data(SPECTRUM_MIME)).decode("utf-8"))
