"""The first screen: where data and reaction schemes go in, the consultation setting, and the earlier experiments.

Files and folders dropped here (or chosen, or pasted) are sorted by the importers' own detection code before
anything is created: each is shown as what it was taken for, and a file the app does not read gets one sentence.
``new_requested`` goes out when the chemist opens the experiment; reading the spectra is the session's work.
"""
from __future__ import annotations

import errno
import os
import re
import threading
import zipfile
from pathlib import Path

from PySide6.QtCore import QEvent, QEventLoop, QPoint, QRectF, Qt, QTemporaryDir, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton,
                               QMessageBox, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from ...adapters import archives
from ...adapters.chromatography import runs
from ...adapters.instrument_files import JCAMP_SUFFIXES, READABLE, is_instrument_path, is_lcms_path, unsupported_reason
from ...adapters.scheme_files import PICTURE_SUFFIXES, STRUCTURE_SUFFIXES, read_scheme, scheme_caution, scheme_summary
from ... import sharing
from ...common_impurities import mark_solvents
from ...models import BridgeError
from ..theme import (COLORS, GAP, GAP_LARGE, GAP_SMALL, GUTTER, PAD, PAGE, SEMIBOLD, Callout, Elided, Lockup, fade, logo_pixmap,
                     set_role, shortcut_words)
from . import acknowledgements, choose_paths, experiments_menu, guide, release, update
from .consult_widgets import ConsultSetting
from .experiments_menu import ExperimentCard, ExperimentsPanel, SchemeIcon

EXPERIMENT_FILES = {"acqus", "procpar", "acqu.par"}   # one in a folder makes it a Bruker, Varian or Spinsolve experiment
SPECTRUM_FILES = JCAMP_SUFFIXES | {".jdf", ".mnova"}
FOLDER_SCHEMES = {".cdxml", ".cdx", ".rxn"}           # taken from inside a dropped folder; other structure files only when dropped themselves
FOLDER_DEPTH = 5       # folders are looked into this many levels below a dropped folder
FOLDER_LIMIT = 4000    # folders looked through under one dropped folder
SAMPLE_LIMIT = 12      # samples taken from one dropped folder
SIDE_WIDTH = 320       # the sidebar: "Change where experiments are saved…" needs 270 px with the cluster's wider font
LOCKUP_HEIGHT = 28    # the lockup's tile at the top of the sidebar, in pixels
CENTRE_WIDTH = 720    # the drop area, what was added and Claude's card are no wider, and sit in the middle of the rest
KIND_WORDS = {"scheme": "Reaction scheme", "nmr": "NMR", "lcms": "Chromatography / MS", "imported": "Imported", "unreadable": "Not added"}
# What the readers take, by file ending, for the list in the drop area. The endings themselves come from the
# adapters (JCAMP_SUFFIXES, STRUCTURE_SUFFIXES, archives.SUFFIXES) or are the ones ``is_instrument_path`` and
# ``is_lcms_path`` test for.
NMR_SUFFIXES = JCAMP_SUFFIXES | {".mnova", ".jdf"}
LCMS_SUFFIXES = {".rslt", ".d", ".raw", ".mzml", ".mzxml", ".cdf", ".nc", ".msp", ".mgf"}
FORMAT_NAMES = {".jdx": "JCAMP-DX", ".dx": "JCAMP-DX", ".jcamp": "JCAMP-DX", ".mnova": "Mnova",
                ".jdf": "JEOL", ".rslt": "Agilent OpenLab", ".d": "Agilent ChemStation", ".raw": "Waters MassLynx",
                ".mzml": "mzML", ".mzxml": "mzXML", ".cdf": "ANDI NetCDF", ".nc": "ANDI NetCDF",
                ".msp": "NIST MSP", ".mgf": "MGF",
                ".cdxml": "ChemDraw", ".cdx": "ChemDraw", ".mol": "MOL", ".sdf": "SDF", ".rxn": "RXN", ".smi": "SMILES",
                ".smiles": "SMILES"}
SHOWN_ENDING = {".d": ".D", ".mzml": ".mzML", ".mzxml": ".mzXML"}   # as the instruments write them
FOLDERS = "Bruker, Varian and Spinsolve folders"   # read by finding their files inside (bruker_folders and the like)
LOGO = 52    # the logo's tile over the drop area, px (only the logo's icon above the box)
CARD_ROOM = 300       # px kept under the drop area for Claude's open card, while the window has them
AREA_AT = .4          # the middle of the logo and the empty drop area, as a share of the page's height from its top
EMPTY_AREA = 196      # px, the drop area's height while nothing was added; it never changes with the card
STAGED_DRAWING = 360   # px of a staged scheme's drawing in its row; a wider scheme is shrunk to fit it
CLIPBOARD_DRAWING = "ChemDraw Interchange Format"


def _named(suffixes) -> str:
    """File endings as a chemist reads them: "JCAMP-DX (.dx, .jcamp, .jdx), JEOL (.jdf)"."""
    groups = {}
    for suffix in sorted(suffixes):
        groups.setdefault(FORMAT_NAMES[suffix], []).append(SHOWN_ENDING.get(suffix, suffix))
    return ", ".join(f"{name} ({', '.join(endings)})" for name, endings in groups.items())


def supported_types() -> list[tuple[str, str]]:
    """What the app reads, as ``(kind, list)`` for the drop area, each list short enough for one line: NMR folders,
    NMR files, LC-MS runs, reaction schemes, archives of any of them (``archives.SUFFIXES``), exported experiments."""
    return [("NMR folders", FOLDERS), ("NMR files", _named(NMR_SUFFIXES)),
            ("LC-MS", _named(LCMS_SUFFIXES)), ("Schemes", _named(STRUCTURE_SUFFIXES)),
            ("Archives", f"any of these zipped or compressed ({', '.join(archives.SUFFIXES)})"),
            ("Experiments", f"exported from Shift Happens ({sharing.SUFFIX})")]


class Tile(QWidget):
    """The logo's tile alone, without its words, sharp at the display's ratio."""

    def __init__(self, size: int, parent=None):
        super().__init__(parent)
        self.side = size
        self.setFixedSize(size, size)
        self.setAccessibleName("Shift Happens")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, logo_pixmap(self.side, self.devicePixelRatioF()))
        painter.end()


def text_button(words: str, slot, tip: str = "", small: bool = False) -> QPushButton:
    """The page's one link style: words in the text's color, no underline, the brand's
    blue on a faint patch under the pointer (the screen's ``LINKS`` rules)."""
    button = set_role(QPushButton(words), "text", small="true" if small else "false")   # not "size": QWidget's own
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setToolTip(tip)
    button.clicked.connect(slot)
    return button


def _item(kind, path, label=None, detail="", sample=None, reaction=None, caution=""):
    return {"kind": kind, "path": Path(path), "label": label or Path(path).name, "detail": detail,
            "sample": str(sample) if sample else None, "reaction": reaction, "caution": caution}


def _run_item(path: Path) -> dict:
    """An LC-MS run; a result set written for a sequence says how many injections it holds and whose (which of them
    are added is settled when the experiment reads it: the timepoint bar's ``take_paths``)."""
    found = runs(path)
    named = ", ".join(run["name"] for run in found[:4]) + ("…" if len(found) > 4 else "")
    return _item("lcms", path, detail=f"{len(found)} injections: {named}" if len(found) > 1 else "")


def _count(number, one, many=None):
    return f"{number} {one if number == 1 else many or one + 's'}"


def scheme_lists(scheme: dict) -> dict:
    """A scheme.txt, as ``batch.read_scheme`` read it, as the reaction's lists: ``{"reactants", "reagents", "products"}``."""
    from ... import batch
    lists = {"reactants": [], "reagents": [], "products": []}
    if scheme["reaction"]:
        for key, part in zip(lists, scheme["reaction"].split(">")):
            lists[key] += [smiles for smiles in part.split(".") if smiles]
    for compound in scheme["compounds"]:
        if batch.ROLES[compound["role"]] is not None:
            lists[batch.ROLES[compound["role"]]].append(compound["smiles"])
    return lists


def _scheme_text_item(path: Path) -> dict:
    """A scheme.txt on its own: its reaction and compounds as the workbench will list them, said as a scheme file is.
    It is labeled by its folder, which names the reaction it was written for."""
    from ... import batch
    try:
        scheme = batch.read_scheme(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        return _item("unreadable", path, detail=f"{path.name} could not be opened ({error.strerror or error}).")
    lists = scheme_lists(scheme)
    if not (lists["reactants"] or scheme["compounds"]):
        return _item("unreadable", path, detail=" ".join(scheme["notes"]) or f"{path.name} names no compound.")
    marked = mark_solvents(lists)
    read = dict(marked, reagents=[smiles for smiles in marked["reagents"] if smiles not in marked["solvents"]])
    return _item("scheme", path, label=path.parent.name, detail=scheme_summary(read),
                 reaction=dict(lists, solvents=marked["solvents"]) if lists["reactants"] else None, caution=scheme_caution(lists))


def _scheme_item(path: Path) -> dict:
    """A scheme or structure file, read now: it is small, and its drawing shows that it was understood."""
    try:
        scheme = read_scheme(path)
    except BridgeError as error:
        return _item("unreadable", path, detail=str(error))
    except OSError as error:
        return _item("unreadable", path, detail=f"{path.name} could not be opened ({error.strerror or error}).")
    if scheme["reactants"]:   # how it was read, and a sentence when that cannot be the reaction that was run
        # A common solvent over the arrow is counted as the solvent, by the rule the import applies, so that this
        # row and the workbench say the same of one scheme.
        marked = mark_solvents({role: list(scheme[role]) for role in ("reactants", "reagents", "products")})
        read = dict(marked, reagents=[smiles for smiles in marked["reagents"] if smiles not in marked["solvents"]])
        return _item("scheme", path, detail=scheme_summary(read), reaction=scheme, caution=scheme_caution(scheme))
    return _item("scheme", path, detail=_count(len(scheme["others"]), "structure") + ", no reaction arrow")


def _reads(sample: Path, source: Path) -> bool:
    """Whether reading the folder ``sample`` also reads ``source``, an experiment folder or a spectrum file:
    ``read_spectra`` takes experiments up to two folders down and spectrum files up to three."""
    return sample in source.parents and len(source.relative_to(sample).parts) <= (2 if source.is_dir() else 3)


def _open_folder(folder: Path) -> list[dict]:
    """What a dropped folder holds: its NMR samples, LC-MS runs and ChemDraw schemes, found without reading spectra.

    A sample is the folder that holds experiment folders or spectrum files. A folder that is one sample gives one
    item; a folder of several samples gives one item each, so that they can become separate timepoints.
    """
    if (folder / "procs").is_file():   # a processed-data folder: <sample>/<experiment>/pdata/<number>
        experiment = folder.parent.parent
        return [_item("nmr", folder, f"{experiment.parent.name}/{experiment.name}", _count(1, "spectrum", "spectra"), experiment.parent)]
    if any((folder / name).is_file() for name in EXPERIMENT_FILES):
        return [_item("nmr", folder, f"{folder.parent.name}/{folder.name}", _count(1, "spectrum", "spectra"), folder.parent)]
    samples, found_runs, schemes, records, looked = {}, [], [], [], 0
    for root, folders, files in os.walk(folder):
        root = Path(root)
        looked += 1
        if looked > FOLDER_LIMIT:
            return [_item("unreadable", folder, detail=f"{folder.name} holds too many folders to look through. "
                                                       "Add the sample folders of one experiment.")]
        level = len(root.relative_to(folder).parts)
        if {name.lower() for name in files} & EXPERIMENT_FILES:
            samples.setdefault(root.parent, []).append(root)
            folders[:] = []
            continue
        found_runs += [root / name for name in folders if is_lcms_path(root / name)]
        folders[:] = [name for name in sorted(folders) if level + 1 < FOLDER_DEPTH and not name.startswith(".")
                      and Path(name).suffix.lower() not in (".rslt", ".d", ".raw", ".rnmr")]
        for name in sorted(files):
            file, suffix = root / name, Path(name).suffix.lower()
            if suffix in (".mzml", ".mzxml", ".cdf", ".nc", ".msp", ".mgf") or suffix in JCAMP_SUFFIXES and is_lcms_path(file):
                found_runs.append(file)
            elif suffix in SPECTRUM_FILES:
                samples.setdefault(root, []).append(file)
            elif suffix == ".json" and is_spectrum_record(file):   # read file by file: the importer takes a record, not its folder
                records.append(file)
            elif suffix in FOLDER_SCHEMES and level <= 1 and not (suffix == ".cdx" and file.with_suffix(".cdxml").is_file()):
                schemes.append(file)
    # Reading a sample folder also reads what lies just below it (``_reads``), so a sample kept inside another is
    # listed with the outer one and not a second time.
    outer = []
    for sample in sorted(samples, key=lambda place: len(place.parts)):
        if not all(any(_reads(other, source) for other in outer) for source in samples[sample]):
            outer.append(sample)
    if len(outer) > SAMPLE_LIMIT:
        return [_item("unreadable", folder, detail=f"{folder.name} holds {len(outer)} samples. Add the sample folders "
                                                   "of one experiment.")]
    sources = [source for found in samples.values() for source in found]
    items = [_item("nmr", sample, sample.name, _count(sum(_reads(sample, source) for source in sources), "spectrum", "spectra"), sample)
             for sample in sorted(outer)]
    items += [_item("nmr", file, file.name, _count(1, "spectrum", "spectra"), file.parent) for file in records]
    items += [_run_item(run) for run in found_runs] + [_scheme_item(file) for file in schemes]
    return items or [_item("unreadable", folder, detail=f"No spectrum was found in {folder.name}. Add {READABLE}.")]


def is_spectrum_record(path: Path) -> bool:
    """Whether a .json file is a spectrum as this app writes one (the shipped bundles' spectra): it opens with the
    spectrum's kind and name. Any other .json in a folder (a batch list, a tool's settings) is not one."""
    try:
        with open(path, "rb") as file:
            head = file.read(400)
    except OSError:
        return False
    return re.match(rb'\s*\{\s*"kind"\s*:\s*"[^"]+"\s*,\s*"name"\s*:', head) is not None


def left_out(folder: Path, items) -> list[str]:
    """The files in a walked folder that no item reads (its notes, pictures, documents), as paths below the folder;
    what lies inside a sample folder or an LC-MS run is the reader's own business, and scheme.txt is offered apart."""
    taken = [Path(item["path"]) for item in items if item["kind"] in ("nmr", "lcms", "scheme")]
    found = []
    for root, folders, files in os.walk(folder):
        root = Path(root)
        if any(root == place or root.is_relative_to(place) for place in taken if place.is_dir()) or \
                len(root.relative_to(folder).parts) >= FOLDER_DEPTH:
            folders[:] = []
            continue
        folders[:] = [name for name in folders if not name.startswith(".")]
        found += [(root / name).relative_to(folder).as_posix() for name in sorted(files)
                  if not name.startswith(".") and name.lower() != "scheme.txt" and root / name not in taken]
    return found


def scheme_smiles_file(scheme: dict, folder: Path, name: str) -> Path:
    """A bundle's scheme.txt, as ``batch.read_scheme`` read it, written as a .smi file the scheme importer takes: the
    reaction on its first line (starting materials > reagents and solvents > products), then each compound the
    chemist named, or listed without a role, on a line of its own with its name."""
    from ... import batch
    lists = scheme_lists(scheme)
    lines = []
    for compound in scheme["compounds"]:
        target = batch.ROLES[compound["role"]]
        # A name goes on a line of its own; a salt in the reaction is listed as its ions there (as the batch reads it),
        # so a line for the whole salt would list it a second time.
        if target is None or compound["name"] and "." not in compound["smiles"]:
            lines.append(f"{compound['smiles']} {compound['name']}".strip())
    if lists["reactants"]:
        lines.insert(0, ">".join(".".join(lists[key]) for key in lists))
    else:   # no starting material: no reaction, every compound listed on its own
        lines += [smiles for key in ("reagents", "products") for smiles in lists[key]]
    path = folder / f"{name}.smi"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def bundle_look(path: Path) -> dict | None:
    """A batch bundle (a folder, or a zip of one, with scheme.txt at its top) as the batch engine
    sees it at a glance (``batch.peek``), or None for anything else."""
    if not (path.is_dir() or path.suffix.lower() == ".zip"):
        return None
    from ... import batch
    try:
        look = batch.peek(path)
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return look if look["scheme_source"] == batch.SCHEME_FILE else None


def ask_bundles(parent, names: list[str]) -> str | None:
    """Batch bundles were dropped: one opens as an experiment ("experiment", the default) or in the batch window
    ("batch"); several go to the batch window. None adds nothing."""
    one = len(names) == 1
    box = QMessageBox(QMessageBox.Icon.Question, "Batch bundle" if one else "Batch bundles",
                      f"{names[0]} is a batch bundle: its spectra with scheme.txt." if one else
                      f"These {len(names)} folders or zips are batch bundles, one reaction each.", parent=parent)
    box.setInformativeText("Open it as an experiment here, or add it to the batch window to analyze it with others." if one
                           else "The batch window analyzes them one after another and sums each one up.")
    here = box.addButton("Open as an experiment", QMessageBox.ButtonRole.AcceptRole) if one else None
    batch = box.addButton("Open in Batch", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(here or batch)
    box.exec()
    return "experiment" if here is not None and box.clickedButton() is here else "batch" if box.clickedButton() is batch else None


def _open_archive(path: Path) -> list[dict]:
    """What an archive holds, sorted as the folder it unpacks to would be: its samples, its runs and its schemes, all
    of them when it holds several kinds. It is unpacked to a temporary folder (``archives.unpack``) that is removed
    once it was read, or when nothing in it can be (``archives.discard``); an archive that cannot be unpacked gets the
    one sentence that says why. What cannot be added is listed under the archive's own path, never the copy's."""
    try:
        folder = archives.unpack(path)
    except BridgeError as error:
        return [_item("unreadable", path, detail=str(error))]
    items = _sort_one(folder)
    if items[0]["kind"] == "bundle":   # a batch bundle in an archive that is no zip: read from the archive, as a zipped one is
        items = [dict(items[0], path=path)]
    for item in items:
        if item["kind"] in ("experiment", "export"):
            item.update(kind="unreadable", detail=f"{path.name} holds {item['path'].name}, an experiment of this app. "
                                                  "Unpack it and add that.")
        if item["kind"] == "unreadable":
            item["path"] = archives.origin(item["path"])
    if not any(item["kind"] in ("nmr", "lcms", "scheme") for item in items):
        archives.discard(folder)
    return items


def _sort_one(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if not path.exists():
        return [_item("unreadable", path, detail=f"{path.name} was not found.")]
    if path.is_dir() and (path / "analysis.sqlite").is_file():
        return [_item("experiment", path)]
    if suffix == sharing.SUFFIX and path.is_file():   # an exported experiment; what it holds is checked as it is imported
        return [_item("export", path)]
    look = bundle_look(path)
    if look is not None:
        return [_item("bundle", path, label=look["name"])]
    if archives.is_archive(path):
        return _open_archive(path)
    if is_lcms_path(path):
        return [_run_item(path)]
    if path.is_dir():
        return _open_folder(path)
    if path.name.lower() == "scheme.txt":   # a bundle's scheme file alone, or one read from a notebook page
        return [_scheme_text_item(path)]
    if suffix in STRUCTURE_SUFFIXES | PICTURE_SUFFIXES:
        return [_scheme_item(path)]
    if suffix == ".csv":
        return [_item("unreadable", path, detail=f"{path.name} is a table of points without the nucleus, frequency and "
                                                 "reference of the spectrum. Export the spectrum as JCAMP-DX (.jdx) and add that file.")]
    if is_instrument_path(path) or suffix == ".json":
        return [_item("nmr", path, sample=path.parent)]
    return [_item("unreadable", path, detail=unsupported_reason(path))]


def sort_paths(paths) -> list[dict]:
    """What each dropped or chosen file or folder is, by the importers' detection code; spectra are not read.

    One item per thing to add: ``{"kind", "path", "label", "detail", "sample", "reaction"}``. ``kind`` is "nmr",
    "lcms", "scheme", "experiment" (an ``.rnmr`` folder to open), "export" (an exported experiment, ``sharing.SUFFIX``,
    to bring into the experiments folder) or "unreadable", whose ``detail`` is the one
    sentence that says why and what to add instead. ``sample`` tells NMR items of different samples apart;
    ``reaction`` is the scheme as read, when it has an arrow.
    """
    items, seen = [], set()
    for path in paths:
        for item in _sort_one(Path(path)):
            key = (item["kind"], str(item["path"]).lower())
            if key not in seen:
                seen.add(key)
                items.append(item)
    return without_nested(items)


def while_painting(call, *arguments):
    """``call(*arguments)`` on a thread of its own while the window keeps painting and takes no input, under a wait
    cursor: its result, or its error raised here. For what a drop does before anything is shown and can take seconds:
    sorted on the window's thread, a 378 MB archive held the window 8.2 s for its unpacking (a 25 MB one 0.35 s), and
    Windows calls a window that is held 5 s "Not responding"."""
    result, done = {}, threading.Event()

    def work():
        try:
            result["value"] = call(*arguments)
        except BaseException as error:   # raised again where it was asked for
            result["error"] = error
        finally:
            done.set()

    threading.Thread(target=work, name="at the door", daemon=True).start()
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        while not done.wait(.01):
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    finally:
        QApplication.restoreOverrideCursor()
    if "error" in result:
        raise result["error"]
    return result["value"]


def ask_move(parent, count: int, old: Path, new: Path) -> bool:
    """After the folder was changed: move the experiments that are in the old one too? No unless the chemist says so."""
    box = QMessageBox(QMessageBox.Icon.Question, "Experiments in the old folder",
                      f"Move the {count} experiment{'s' if count != 1 else ''} in {old} to {new}?", parent=parent)
    box.setInformativeText("If you leave them, they stay where they are and you can still open them from the list.")
    move = box.addButton("Move them", QMessageBox.ButtonRole.AcceptRole)
    leave = box.addButton("Leave them", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(leave)
    box.exec()
    return box.clickedButton() is move


def move_experiments(paths, folder: Path, in_use=()) -> tuple[int, list[Path]]:
    """Move experiment folders into ``folder``. Returns (moved, kept): one stays, whole, where it is when its name is
    taken there, when it is ``in_use`` (open in the app, or being analyzed) or when a file of it is open in any
    program. A folder moves by one rename; Windows refuses that while a file in it is open, and the copy made instead
    left half of the experiment in each place. To another drive it is copied whole, then the original removed."""
    import shutil
    folder.mkdir(parents=True, exist_ok=True)
    busy = {Path(path).resolve() for path in in_use}
    moved, kept = 0, []
    for path in paths:
        target = folder / path.name
        if target.exists() or path.resolve() in busy:
            kept.append(path)
            continue
        try:
            os.rename(path, target)
        except OSError as error:
            if error.errno != errno.EXDEV:   # not "another drive": a file of it is open, or the folder cannot be written
                kept.append(path)
                continue
            aside = path.with_name(path.name + ".moving")
            try:
                shutil.copytree(path, target)
                os.rename(path, aside)   # refused while a file of it is open: then the copy goes, the original stays
            except OSError:
                shutil.rmtree(target, ignore_errors=True)
                kept.append(path)
                continue
            shutil.rmtree(aside, ignore_errors=True)
        moved += 1
    return moved, kept


def without_nested(items) -> list[dict]:
    """The items less any NMR item that lies inside another one (a sample's experiment folder added together with
    the sample folder): the outer one reads it already, and reading both put the same spectrum in twice."""
    folders = [item["path"] for item in items if item["kind"] == "nmr"]

    def inside(path):
        return any(other != path and path.is_relative_to(other) for other in folders)

    return [item for item in items if item["kind"] != "nmr" or not inside(item["path"])]


def samples_of(items) -> list[str]:
    """The distinct samples among sorted NMR items, in the order they came."""
    return list(dict.fromkeys(item["sample"] for item in items if item["kind"] == "nmr"))


def suggested_name(items) -> str:
    """A name for a new experiment from what was added: the first sample, else the scheme file, else the LC-MS run."""
    for kind in ("nmr", "scheme", "lcms"):
        for item in items:
            if item["kind"] == kind and item["path"].name.lower() == "scheme.txt":   # named by its folder
                return item["label"].replace(" (read from a picture)", "")
            if item["kind"] == kind and not item["path"].name.startswith(("Pasted scheme", "Drawn scheme")):
                return Path(item["sample"]).name if kind == "nmr" and item["path"].is_dir() else item["path"].stem
    return ""


class DropArea(QFrame):
    """The dashed box that invites a drop (the logo's tile stands over it): one line, what can be dropped in a few words with the full list one
    click away ("All formats"), and the ways in as two buttons: files and folders in one, the scheme's three in one
    menu. A click anywhere on the box offers them all as a menu."""
    paths_requested = Signal()
    paste_requested = Signal()
    draw_requested = Signal()
    picture_requested = Signal()
    guide_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        set_role(self, "dropArea")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Drop data and reaction schemes here")
        layout = QVBoxLayout(self)
        layout.setSpacing(GAP)
        layout.addStretch(1)
        self.heading = QLabel()
        self.heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        set_role(self.heading, "sectionTitle")
        layout.addWidget(self.heading)
        # What can be dropped, in a few words; the full list (supported_types) one click away, and the user guide.
        self.hint = QWidget()
        line = QHBoxLayout(self.hint)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(GAP_SMALL)
        line.addStretch(1)
        self.kinds = set_role(QLabel("NMR folders and files, LC-MS runs, ChemDraw files — or paste straight from ChemDraw."), "muted")
        line.addWidget(self.kinds)
        self.formats_button = text_button("All formats \u203a", self.show_formats, "Every kind of file and folder the app reads")
        self.guide_button = text_button("User guide \u203a", self.guide_requested.emit,
                                        "The guide that came with the app: installing, a first analysis, reading the result")
        line.addWidget(self.formats_button)
        line.addWidget(self.guide_button)
        line.addStretch(1)
        layout.addWidget(self.hint)
        self.formats = None   # the full list, a card under the line, made on the first click
        row = QHBoxLayout()
        row.setSpacing(GAP)
        self.add_button = QPushButton(choose_paths.WORDS)
        self.add_button.setToolTip("Spectra, sample folders, LC-MS runs and schemes, several at once ("
                                   + shortcut_words(QKeySequence.StandardKey.Open) + ")")
        self.add_button.clicked.connect(self.paths_requested)
        self.scheme_button = QPushButton("Scheme  \u25be")
        self.scheme_button.setToolTip("Paste, draw or read the reaction scheme from a picture")
        self.scheme_button.clicked.connect(lambda: self.scheme_menu.popup(
            self.scheme_button.mapToGlobal(QPoint(0, self.scheme_button.height() + GAP_SMALL))))
        self.scheme_menu = QMenu(self)
        self.scheme_menu.setToolTipsVisible(True)
        self.paste_action = self.scheme_menu.addAction("Paste a scheme", self.paste_requested.emit)
        self.paste_action.setShortcut(QKeySequence.StandardKey.Paste)   # shown in the menu; the screen's own shortcut acts
        self.paste_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self.paste_action.setToolTip("Copy the scheme in ChemDraw, or copy SMILES, then choose this or press "
                                     + shortcut_words(QKeySequence.StandardKey.Paste))
        self.draw_action = self.scheme_menu.addAction("Draw a scheme", self.draw_requested.emit)
        self.draw_action.setToolTip("Draw the starting materials, an arrow and the product; what stands over the arrow is a reagent")
        self.picture_action = self.scheme_menu.addAction("Upload scheme from image…", self.picture_requested.emit)
        self.picture_action.setToolTip("A photo or screenshot of a lab notebook page, read by the LLM in a few seconds; you "
                                       "see the scheme it read and say whether it is correct before it is added")
        from . import structure_editor
        self.draw_action.setVisible(structure_editor.can_draw())   # no canvas on this computer: no item (never a window of its own)
        row.addStretch(1)
        for button in (self.add_button, self.scheme_button):
            set_role(button, "accent")
            button.setCursor(Qt.CursorShape.ArrowCursor)
            row.addWidget(button)
        row.addStretch(1)
        layout.addSpacing(GAP)
        layout.addLayout(row)
        layout.addStretch(1)
        self.set_compact(False)

    def show_formats(self):
        """The full list of what the app reads, one line per kind, in a card under the line that named them."""
        if self.formats is None:
            self.formats = set_role(QFrame(self, Qt.WindowType.Popup), "popup")
            grid = QGridLayout(self.formats)
            grid.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
            grid.setHorizontalSpacing(GAP_LARGE)
            grid.setVerticalSpacing(GAP_SMALL)
            for row, (kind, listed) in enumerate(supported_types()):
                grid.addWidget(set_role(QLabel(kind), "cardTitle"), row, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
                grid.addWidget(set_role(QLabel(listed), "muted"), row, 1)
            self.formats.adjustSize()
        corner = self.hint.mapToGlobal(QPoint(self.hint.width() // 2, self.hint.height() + GAP))
        self.formats.move(corner.x() - self.formats.width() // 2, corner.y())
        self.formats.show()

    def set_compact(self, compact: bool):
        """Give the room to the list of what was added once there is one; the area stays to take more."""
        self.layout().setContentsMargins(*((PAD, GAP_LARGE, PAD, GAP_LARGE) if compact else (PAGE, PAD, PAGE, PAD)))
        self.hint.setVisible(not compact)
        self.heading.setText("Drop more here" if compact else "Drop your data and reaction scheme")
        self.heading.setStyleSheet("" if compact else "font-size: 20px;")   # the page's one large invitation while it is empty
        # Fixed, so opening the consultation card never resizes it; compact, what its heading and its row need.
        self.layout().invalidate()   # the pieces just hidden, not the cached minimum
        self.setFixedHeight(self.layout().totalMinimumSize().height() if compact else EMPTY_AREA)

    def set_active(self, active: bool):
        """Mark the area while a drag is over the screen."""
        set_role(self, "dropArea", active="true" if active else "false")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            menu = QMenu(self)
            menu.addAction(choose_paths.WORDS, self.paths_requested.emit)
            menu.addSeparator()
            for action in self.scheme_menu.actions():
                if action.isVisible():
                    menu.addAction(action)
            menu.popup(event.globalPosition().toPoint())


class RecentRow(ExperimentCard):
    """An experiment as one flat row of the sidebar: a dot (teal once analyzed), its name, then when it was made and
    whether it was analyzed. Under the pointer the row is tinted and its actions take the second line."""
    DOT = 7   # px

    def __init__(self, record, is_current=False, parent=None):
        super().__init__(record, is_current, parent)
        self.drawing.hide()
        self.layout().setContentsMargins(GAP_LARGE + self.DOT + GAP, GAP, GAP, GAP)
        for button in (self.folder_button, self.export_button, self.delete_button):
            button.setStyleSheet("padding: 0px;")   # the actions' line no taller than the date line it stands in for
        self.second.setFixedHeight(max(self.state.sizeHint().height(), self.folder_button.sizeHint().height()))
        self._show_actions(False)

    def _show_actions(self, shown: bool):
        set_role(self, "row", selected="true" if shown else "false")
        self.second.setCurrentIndex(1 if shown else 0)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS["teal"] if self.record["analysed"] else COLORS["rule"]))
        middle = self.name.geometry().center().y() + 1
        painter.drawEllipse(QRectF(GAP_LARGE, middle - self.DOT / 2, self.DOT, self.DOT))
        painter.end()


class StagedRow(QFrame):
    """One thing that was added, as what it was taken for, or the sentence for a file that was not read."""
    removed = Signal(object)

    def __init__(self, item: dict, parent=None):
        super().__init__(parent)
        self.item = item
        unreadable = item["kind"] in ("unreadable", "imported")   # a sentence, with nothing to open from this row
        set_role(self, "warning" if item["kind"] == "unreadable" else "subject" if unreadable else "card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        outer.setSpacing(GAP)
        layout = QHBoxLayout()
        layout.setSpacing(GAP_LARGE)
        outer.addLayout(layout)
        kind = QLabel(KIND_WORDS[item["kind"]])
        kind.setFixedWidth(112)
        set_role(kind, "muted")
        layout.addWidget(kind, 0, Qt.AlignmentFlag.AlignTop if unreadable else Qt.AlignmentFlag.AlignVCenter)
        if item["reaction"]:
            drawing = SchemeIcon(item["reaction"])   # at the page's one bond length, shrunk only to fit its place
            drawing.setFixedWidth(STAGED_DRAWING)
            drawing.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)   # a box layout ignores a fixed width under "Ignored"
            layout.addWidget(drawing)
        self.text = QLabel(item["detail"] if unreadable else item["label"] + (f" · {item['detail']}" if item["detail"] else ""))
        self.text.setWordWrap(True)
        self.text.setToolTip(str(archives.origin(item["path"])))   # of one in an archive: the archive, not its unpacked copy
        layout.addWidget(self.text, 1)
        self.remove = QPushButton("Dismiss" if unreadable else "Remove")
        self.remove.setAccessibleName(f"{self.remove.text()} {item['label']}")
        set_role(self.remove, "ghost")
        self.remove.clicked.connect(lambda: self.removed.emit(self))
        layout.addWidget(self.remove, 0, Qt.AlignmentFlag.AlignTop if unreadable else Qt.AlignmentFlag.AlignVCenter)
        self.caution = None
        if item["caution"]:   # the scheme was read, but as read it cannot be right: said here, before anything is analyzed
            self.caution = Callout(item["caution"] + " Remove it and add the corrected scheme, or open the experiment and change "
                                   "what a compound is on its card under Structures.", "warning")
            outer.addWidget(self.caution)


# The page's one link style (``text_button``) and the corner tutorial button, on the screen's own style sheet.
LINKS = f"""
QPushButton[role="text"] {{ color: {COLORS["text"]}; background: transparent; border: 2px solid transparent;
    border-radius: 6px; padding: 1px 5px; }}
QPushButton[role="text"][small="true"] {{ font-size: 12px; }}
QPushButton[role="text"]:hover {{ color: {COLORS["brand_deep"]}; background: {COLORS["hover"]}; }}
QPushButton[role="text"]:pressed {{ color: {COLORS["brand_dark"]}; background: {COLORS["press"]}; padding: 1px 5px; }}
QPushButton[role="text"]:focus {{ border-color: {COLORS["focus"]}; }}
QToolButton#tutorial-help {{ color: {COLORS["text_2"]}; background: {COLORS["bg"]}; border: 1px solid {COLORS["rule"]};
    border-radius: 14px; padding: 0px; font-size: 14px; {SEMIBOLD} }}
QToolButton#tutorial-help:hover, QToolButton#tutorial-help:focus {{ color: {COLORS["brand_deep"]};
    background: {COLORS["brand_tint"]}; border-color: {COLORS["brand_blue"]}; }}
"""


class StartScreen(QWidget):
    """The first screen: a white sidebar with the logo, a search and the
    recent experiments, and quiet buttons and the version line at its foot; in the middle the drop area and, under
    it, Claude's setup: a large card until it is complete, then a two-way switch. An available update is a banner
    over the middle."""
    open_requested = Signal(str)        # an existing experiment's folder
    open_at_requested = Signal(str, dict)   # one, opened at a compound (the batch's screen map): {"smiles"} or {"minutes"}
    new_requested = Signal(str, list)   # a name and the files and folders to read into a new experiment
    tour_requested = Signal()           # start the interactive 1-minute guided tour

    def __init__(self, parent=None):
        super().__init__(parent)
        set_role(self, "workspace")
        self.setAcceptDrops(True)
        self.items = []
        self.rows = []
        self._name_typed = False
        self._pasted = None   # a temporary folder for pasted schemes, made on the first paste
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        page = QHBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        # Left: the logo, the search and the recent experiments, on white with a hairline edge.
        side = QFrame()
        side.setObjectName("sidebar")
        self.setStyleSheet(LINKS)
        side.setStyleSheet(f"""
            QFrame#sidebar {{ background: {COLORS["bg"]}; border: none; border-right: 1px solid {COLORS["hairline"]}; }}
            QFrame#sidebar QFrame[role="row"] {{ background: transparent; border: none; border-radius: 6px; }}
            QFrame#sidebar QFrame[role="row"][selected="true"] {{ background: {COLORS["hover"]}; }}
            QFrame#sidebar QPushButton[role="ghost"] {{ text-align: left; padding: 5px 8px; }}""")
        side.setFixedWidth(SIDE_WIDTH)
        column = QVBoxLayout(side)
        column.setContentsMargins(PAD, GUTTER, PAD, PAD)
        column.setSpacing(GAP)
        self.title = Lockup(LOCKUP_HEIGHT)   # the brand's lockup (tile and name)
        column.addWidget(self.title, 0, Qt.AlignmentFlag.AlignLeft)
        column.addSpacing(PAD)
        self.experiments = ExperimentsPanel(read=False, card=RecentRow, searched=True)   # read as the screen is shown
        self.experiments.rows.setSpacing(2)
        self._listed = False
        self.experiments.open_requested.connect(self.open_requested)
        self.experiments.export_requested.connect(lambda path: experiments_menu.export(self, Path(path)))
        column.addWidget(self.experiments.search)   # the search over the list's heading
        column.addSpacing(GAP)
        recent = set_role(QLabel("Recent"), "heading")
        recent.setContentsMargins(GAP_SMALL, 0, 0, 0)
        column.addWidget(recent)
        column.addWidget(self.experiments, 1)
        # Quiet buttons at the foot: preloaded examples to try the app on, batch, folder.
        self.example_button = set_role(QPushButton("Mitsunobu example (1D + 2D NMR)"), "ghost")
        self.example_button.setToolTip(
            "Unpurified Mitsunobu coupling in THF: 1H, 13C, COSY, edited HSQC, and HMBC spectra with a pre-saved Full analysis report"
        )
        self.example_button.clicked.connect(lambda: self.open_example("mitsunobu"))
        self.example_2d_button = set_role(QPushButton("Photoredox example (NMR + LC-MS)"), "ghost")
        self.example_2d_button.setToolTip(
            "Unpurified photoredox discovery vial (styrene + N,N-dimethylaniline in DMA): 1D/2D NMR, UPLC-MS, and a pre-saved Full analysis report"
        )
        self.example_2d_button.clicked.connect(lambda: self.open_example("photoredox"))
        # Batch: many reactions analyzed in one go, in a window of its own.
        self.batch_button = set_role(QPushButton("Batch: many reactions…"), "ghost")
        self.batch_button.setToolTip("Analyze many reactions at once: one folder or zip per reaction, with its scheme in a text file")
        self.batch_button.clicked.connect(self.open_batch)
        self.batch = None   # the batch window, made the first time it is asked for
        self.location_button = set_role(QPushButton("Change where experiments are saved…"), "ghost")
        self.location_button.clicked.connect(self.change_location)
        column.addSpacing(GAP)
        quiet = QVBoxLayout()
        quiet.setSpacing(0)
        for button in (self.example_button, self.example_2d_button, self.batch_button, self.location_button):
            quiet.addWidget(button)
        column.addLayout(quiet)
        # The version, About and the acknowledgements (the models, data and software the app uses, with their
        # citations), reachable before any experiment exists: a chemist whose import fails never reaches the
        # workbench's Options menu.
        self.about_line = set_role(QLabel(release.version_line()), "caption")
        self.about_line.setContentsMargins(GAP, GAP_SMALL, 0, 0)
        column.addWidget(self.about_line)
        footer = QHBoxLayout()   # under the version: one line with both did not fit the sidebar with a Mac's wider font
        footer.setContentsMargins(GAP_SMALL, 0, 0, 0)
        footer.setSpacing(2)
        self.about_button = text_button("About", lambda: release.show_about(self), small=True)
        self.thanks_button = text_button("Acknowledgements", lambda: acknowledgements.show_acknowledgements(self),
                                         "The models, data and software Shift Happens uses, with their citations and licenses",
                                         small=True)
        footer.addWidget(self.about_button)
        footer.addWidget(self.thanks_button)
        footer.addStretch(1)
        column.addLayout(footer)
        page.addWidget(side)

        # Middle: the update's banner and the sync note over the page, then the drop area, what was added and Claude.
        right = QWidget()
        stack = QVBoxLayout(right)
        stack.setContentsMargins(PAGE, PAD, PAGE, 0)
        stack.setSpacing(GAP_LARGE)
        # The update banner, whose button installs a newer version from the start screen; shown only once a check
        # found one (release.available, or the start-up check's answer), or a version installed and waiting for a restart.
        self.update_banner = set_role(QFrame(), "subject")
        self.update_banner.setMaximumWidth(CENTRE_WIDTH)
        banner = QHBoxLayout(self.update_banner)
        banner.setContentsMargins(PAD, GAP_LARGE, GAP_LARGE, GAP_LARGE)
        banner.setSpacing(GAP_LARGE)
        said = QVBoxLayout()
        said.setSpacing(2)
        self.update_title = set_role(QLabel(), "cardTitle")
        said.addWidget(self.update_title)
        self.update_notes = set_role(Elided(), "muted")
        said.addWidget(self.update_notes)
        banner.addLayout(said, 1)
        self.update_button = set_role(QPushButton(), "primary")
        self.update_button.clicked.connect(self.install_update)
        banner.addWidget(self.update_button)
        self.later_button = set_role(QPushButton("Later"), "ghost")
        self.later_button.setToolTip("Hide this until the app is opened again")
        self.later_button.clicked.connect(self.update_banner.hide)
        banner.addWidget(self.later_button)
        for widget in (self.update_banner, self.update_button):
            widget.hide()
        self._update, self._installed = None, False
        stack.addLayout(self._centred(self.update_banner))
        release.relay().found.connect(self.offer_update)
        self.offer_update(release.available())
        if update.ready():          # a kit update installed beside this version, waiting for a restart
            self._ready(update.ready())
        # Said once while new experiments go to a folder a sync client watches, with the way out (see show_sync_note).
        self.sync_note = set_role(QFrame(), "note")
        self.sync_note.setMaximumWidth(CENTRE_WIDTH)
        note = QVBoxLayout(self.sync_note)
        note.setContentsMargins(GAP_LARGE, GAP, GAP_LARGE, GAP)
        note.setSpacing(GAP)
        self.sync_text = QLabel()
        self.sync_text.setWordWrap(True)
        note.addWidget(self.sync_text)
        actions = QHBoxLayout()
        actions.setSpacing(GAP)
        self.sync_choose = set_role(QPushButton("Choose another folder…"), "accent")
        self.sync_choose.clicked.connect(self.change_location)
        actions.addWidget(self.sync_choose)
        self.sync_keep = set_role(QPushButton("Keep it"), "ghost")
        self.sync_keep.clicked.connect(self.keep_synced_folder)
        actions.addWidget(self.sync_keep)
        actions.addStretch(1)
        note.addLayout(actions)
        self.sync_note.hide()
        stack.addLayout(self._centred(self.sync_note))

        middle = QWidget()
        middle.setMaximumWidth(CENTRE_WIDTH)
        centre = QVBoxLayout(middle)
        centre.setContentsMargins(0, 0, 0, 0)
        centre.setSpacing(GAP_LARGE)
        self.centre = centre
        self.above = QWidget()   # empty room above the logo and the drop area, from the window's height alone: see _balance
        centre.addWidget(self.above)
        self.logo = Tile(LOGO)
        centre.addWidget(self.logo, 0, Qt.AlignmentFlag.AlignHCenter)
        centre.addSpacing(GUTTER - GAP_LARGE)   # the logo stands a gutter over the drop area
        self.area = DropArea()
        self.area.paths_requested.connect(self.choose_paths)
        self.area.paste_requested.connect(self.paste)
        self.area.draw_requested.connect(self.draw)
        self.area.picture_requested.connect(self.from_picture)
        self.area.guide_requested.connect(self.open_guide)
        centre.addWidget(self.area)

        self.staged = QWidget()
        staged = QVBoxLayout(self.staged)
        staged.setContentsMargins(0, 0, 0, 0)
        staged.setSpacing(GAP)
        self.list = QScrollArea()
        self.list.setWidgetResizable(True)
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.row_layout = QVBoxLayout(body)
        self.row_layout.setContentsMargins(0, 0, 0, 0)
        self.row_layout.setSpacing(GAP_LARGE)
        self.row_layout.addStretch(1)
        self.list.setWidget(body)
        staged.addWidget(self.list, 1)
        bottom = QHBoxLayout()
        bottom.setSpacing(GAP)
        label = QLabel("Name")
        set_role(label, "muted")
        bottom.addWidget(label)
        self.name = QLineEdit()
        self.name.setAccessibleName("Name of the experiment")
        self.name.setPlaceholderText("For example Mitsunobu coupling")
        self.name.textEdited.connect(lambda _text: setattr(self, "_name_typed", True))
        self.name.returnPressed.connect(self.open_new)
        bottom.addWidget(self.name, 1)
        self.open_button = QPushButton("Open experiment")
        set_role(self.open_button, "primary")
        self.open_button.clicked.connect(self.open_new)
        bottom.addWidget(self.open_button)
        staged.addLayout(bottom)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        set_role(self.hint, "muted")
        staged.addWidget(self.hint)
        centre.addWidget(self.staged, 8)
        # Claude's setup stands under the drop area: a large card until it is complete, then a two-way switch (its
        # own choice); either way the drop area stays where it is.
        self.below = QWidget()
        below = QVBoxLayout(self.below)
        below.setContentsMargins(0, GUTTER - GAP_LARGE, 0, 0)
        below.setSpacing(0)
        self.consult = ConsultSetting(folds=True)
        below.addWidget(self.consult)
        below.addStretch(1)
        centre.addWidget(self.below, 1)
        self.below.installEventFilter(self)
        # The middle scrolls as a whole when its parts are taller than the window (the open card in a short window),
        # so that nothing above the card is squeezed or moved to make room for it.
        self.page_scroll = QScrollArea()
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.page_scroll.viewport().setAutoFillBackground(False)
        holder = QWidget()
        outer = QHBoxLayout(holder)
        outer.setContentsMargins(0, 0, 0, PAD)
        outer.addStretch(1)
        outer.addWidget(middle, 30)
        outer.addStretch(1)
        self.page_scroll.setWidget(holder)
        holder.setAutoFillBackground(False)   # after setWidget, which switches it on: the page keeps its ground
        stack.addWidget(self.page_scroll, 1)
        page.addWidget(right, 1)

        # Corner "?" button so anyone can reopen the interactive tutorial anytime.
        self.tour_button = QToolButton(self)
        self.tour_button.setObjectName("tutorial-help")
        self.tour_button.setText("?")
        self.tour_button.setFixedSize(28, 28)
        self.tour_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tour_button.setToolTip("Interactive tutorial — see how Shift Happens works")
        self.tour_button.setAccessibleName("Interactive tutorial")
        self.tour_button.clicked.connect(self.tour_requested.emit)

        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste)
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose_paths)
        self._show_items()
        self._place_tour_button()

    @staticmethod
    def _centred(widget):
        """A row that gives ``widget`` the middle's width (``CENTRE_WIDTH``, its maximum) in the middle of the page."""
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(widget, 100)
        row.addStretch(1)
        return row

    def _balance(self):
        """Place the drop area so that it never moves when Claude's card opens or folds.

        The room above it depends on the window alone: the middle of the logo and the area at ``AREA_AT`` of the
        page's height, less
        when the window would leave less than ``CARD_ROOM`` under it for the open card. Under the drop area the card
        takes the height it needs; when that is more than the window has left, the page scrolls, and the drop
        area keeps its size.
        """
        height = self.page_scroll.viewport().height() - PAD
        block = self.area.height() + 2 * GAP_LARGE + (LOGO + GUTTER if self.logo.isVisibleTo(self) else 0)
        needed = 0 if self.items else max(0, min(round(height * AREA_AT - block / 2), height - block - CARD_ROOM))
        if self.above.height() != needed or self.above.minimumHeight() != needed:
            self.above.setFixedHeight(needed)
        # The card's own height for its width, as the least the page gives it (the page scrolls rather than squeeze it).
        width = self.below.width() if self.below.width() > 0 else CENTRE_WIDTH
        under = self.below.heightForWidth(width) if self.below.hasHeightForWidth() else self.below.sizeHint().height()
        if self.below.minimumHeight() != under:
            self.below.setMinimumHeight(under)

    def _place_tour_button(self):
        self.tour_button.move(max(0, self.width() - PAD - self.tour_button.width()),
                              max(0, self.height() - PAD - self.tour_button.height()))
        self.tour_button.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._balance()
        self._place_tour_button()

    def eventFilter(self, watched, event):
        if watched is self.below and event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            self._balance()
        return super().eventFilter(watched, event)

    # ---- ways in ------------------------------------------------------------------------------------------------

    @staticmethod
    def _paths(mime) -> list[Path]:
        return [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]

    def dragEnterEvent(self, event):
        if self._paths(event.mimeData()):   # anything from the file manager is taken and answered, never refused silently
            self.area.set_active(True)
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self._paths(event.mimeData()):
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.area.set_active(False)

    def dropEvent(self, event):
        self.area.set_active(False)
        paths = self._paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)

    def choose_paths(self):
        paths = choose_paths.ask(self, "Choose spectra, sample folders, LC-MS runs or a reaction scheme")
        if paths:
            self.add_paths(paths)

    def paste(self):
        """Take what the clipboard holds: files copied in the file manager, a drawing copied in ChemDraw, or text."""
        self.take_mime(QApplication.clipboard().mimeData())

    def take_mime(self, mime):
        """Files, a ChemDraw drawing or text, as pasted (``paste``) or pasted into a version's scheme field."""
        if mime is not None and self._paths(mime):
            self.add_paths(self._paths(mime))
            return
        drawing = next((bytes(mime.data(name)) for name in mime.formats() if CLIPBOARD_DRAWING in name), b"") if mime else b""
        text = mime.text() if mime else ""
        if not drawing and not text.strip():
            self._add_items([_item("unreadable", Path("clipboard"), detail="The clipboard holds no structure. Copy the scheme "
                                   "in ChemDraw, or copy SMILES, then paste again.")])
            return
        self.add_paths([self._keep("Pasted scheme", text, drawing)])

    def draw(self):
        """Let the chemist draw the reaction; what is drawn is added exactly as a pasted scheme is."""
        from . import structure_editor
        text = structure_editor.draw_scheme(self)
        if text.strip():
            self.add_paths([self._keep("Drawn scheme", text)])

    def from_picture(self):
        """Upload scheme from image: what the chemist accepts as correct is added as a scheme."""
        from .consult_widgets import keep_scheme_text
        from .scheme_image import open_scheme_image
        open_scheme_image(self, None, lambda text: self.add_paths([keep_scheme_text(text, self._scratch())]))

    def offer_update(self, found):
        """Show the update's banner for a newer version that names its wheel (``release.check_in_background``): what
        is ready, the first line of its notes, Update now and Later."""
        if self._installed or not found or not found.get("wheel") or not release.newer(str(found.get("version", ""))):
            return
        self._update = found
        notes = str(found.get("notes") or "").strip()
        self._banner(f"Shift Happens {found['version']} is ready", notes.splitlines()[0] if notes else
                     "A newer version of the app. Your experiments and settings stay as they are.", "Update now", notes)

    def install_update(self):
        """Install the newer version (asked first, with its notes and what it downloads) in the update window, which
        ends with Restart now or Later (``update.UpdateWindow``)."""
        if self._installed:
            update.restart(self.window())
            return
        found, notes = self._update, str(self._update.get("notes") or "").strip()
        kit = update.from_kit() and update.needs_kit(found)
        kits = found.get("kits") if isinstance(found.get("kits"), dict) else {}
        size = (kits.get(update.kit_key()) or {}).get("size") if kit else found.get("size")
        megabytes = f"about {size / 1e6:.0f} MB" if isinstance(size, int) and size > 0 else "the new files"
        what = (f"It downloads the new installer ({megabytes}) and the packages and prediction models that changed, "
                "installs them beside the version you have and switches over when the app restarts." if kit
                else f"It downloads {megabytes} and installs it.")
        asked = QMessageBox.question(self, "Update", f"Install Shift Happens {found['version']}?"
                                     + (f"\n\n{notes}" if notes else "")
                                     + f"\n\n{what} Your experiments and settings stay as they are.")
        if asked != QMessageBox.StandardButton.Yes:
            return
        self.update_button.setEnabled(False)
        self.update_button.setText("Updating…")
        self.update_window = update.UpdateWindow(found, self)
        self.update_window.installed.connect(self._ready)
        self.update_window.finished.connect(lambda _code: None if self._installed else self.offer_update(found))
        self.update_window.open()

    def _ready(self, version: str):
        """The new version waits for a restart (Later in the update window, or a stage from an earlier start)."""
        self._installed = True
        self._banner(f"Shift Happens {version} is installed", "Restart the app to use it.", "Restart now",
                     "Closes the app and opens the new version")

    def _banner(self, title: str, line: str, action: str, tip: str):
        self.update_title.setText(title)
        self.update_notes.setText(line)
        self.update_button.setText(action)
        self.update_button.setToolTip(tip)
        self.update_button.setEnabled(True)
        self.update_button.show()
        self.update_banner.show()

    def _scratch(self) -> str:
        if self._pasted is None:
            self._pasted = QTemporaryDir()
        return self._pasted.path()

    def _keep(self, name: str, text: str = "", drawing: bytes = b"") -> Path:
        """A scheme that came as text or as ChemDraw's clipboard drawing, kept as a file in a temporary folder, so
        that it is read, shown and handed to the experiment like any scheme file."""
        count = sum(file.stem.startswith(name) for file in Path(self._scratch()).iterdir()) + 1
        stem = Path(self._scratch()) / (name + (f" {count}" if count > 1 else ""))
        if drawing:
            file = stem.with_suffix(".cdx")
            file.write_bytes(drawing)
        else:
            file = stem.with_suffix(".cdxml" if text.lstrip().startswith("<") else ".rxn" if text.lstrip().startswith("$RXN")
                                    else ".mol" if "M  END" in text else ".smi")
            file.write_text(text, encoding="utf-8")
        return file

    def add_paths(self, paths):
        """Sort files and folders and show what each is (an archive as what it holds, unpacked for that); an
        experiment's own folder is opened at once, and an exported experiment is brought into the experiments folder first."""
        items = while_painting(sort_paths, paths)   # a large archive takes seconds to unpack
        opened = next((item for item in items if item["kind"] == "experiment"), None)
        if opened is not None:
            archives.discard(*(item["path"] for item in items))   # what came with it is not staged
            self.open_requested.emit(str(opened["path"]))
            return
        bundles = [item for item in items if item["kind"] == "bundle"]
        items = [item for item in items if item["kind"] != "bundle"]
        if bundles:
            answer = ask_bundles(self, [item["label"] for item in bundles])
            if answer == "experiment":
                opened, note = self.open_bundle(bundles[0]["path"], bundles[0]["label"])
                if opened is not None and not items:
                    self.open_requested.emit(str(opened))
                    return
                items.append(note)
            elif answer == "batch":
                self.open_batch()
                self.batch.add_paths([item["path"] for item in bundles])
            if not items:
                return
        exports = [item for item in items if item["kind"] == "export"]
        others = [item for item in items if item["kind"] != "export"]
        alone = len(exports) == 1 and not others and not self.readable()   # the one thing added: opened once unpacked
        for item in exports:
            experiments_menu.import_exported(self, item["path"], lambda folder, sentence, archive=item["path"]:
                                             self._imported(archive, folder, sentence, alone))
        if others:
            self._add_items(others)

    def open_bundle(self, bundle: Path, name: str):
        """Read one batch bundle into a new experiment in the experiments folder, as the batch engine reads it (its
        scheme.txt, timepoint lines and notes). Returns (its folder or None, the row that says what happened)."""
        from ... import batch
        folder = experiments_menu.new_experiment_path(name)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            read = batch.read_bundle(bundle, folder)
        except (BridgeError, OSError, ValueError) as error:
            return None, _item("unreadable", bundle, detail=f"{bundle.name} could not be read as a batch bundle ({error}).")
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh()
        said = " ".join(read["notes"])
        return folder, _item("imported", bundle, detail=f"{bundle.name} was opened as the experiment “{folder.stem}”. {said}".strip())

    def _imported(self, archive: Path, folder, sentence: str, alone: bool):
        """An exported experiment was unpacked into the experiments folder (``folder``), or could not be: open it
        when it was the one thing added, else say in its row what happened. Nothing is said when it was stopped."""
        if folder is not None:
            self.refresh()
            if alone:
                self.open_requested.emit(str(folder))   # like its folder would be
                return
        if sentence:
            self._add_items([_item("imported" if folder is not None else "unreadable", archive, detail=sentence)])

    def _add_items(self, items):
        known = {(item["kind"], str(item["path"]).lower(), item["detail"]) for item in self.items}
        self.items += [item for item in items if (item["kind"], str(item["path"]).lower(), item["detail"]) not in known]
        self.items = without_nested(self.items)   # a folder added after a folder inside it, or before it, is read once
        self._show_items()

    # ---- what was added -----------------------------------------------------------------------------------------

    def readable(self) -> list[dict]:
        return [item for item in self.items if item["kind"] in ("scheme", "nmr", "lcms")]

    def _show_items(self):
        shown = {id(row.item) for row in self.rows}
        for row in self.rows:
            row.setParent(None)
            row.deleteLater()
        self.rows = []
        self.items.sort(key=lambda item: list(KIND_WORDS).index(item["kind"]))   # scheme, spectra, LC-MS, then what was not added
        for item in self.items:
            row = StagedRow(item)
            row.removed.connect(self._remove)
            self.row_layout.insertWidget(self.row_layout.count() - 1, row)
            self.rows.append(row)
            if id(item) not in shown:
                fade(row, True)     # a row just added fades in; the rows already there stay still
        readable = self.readable()
        kinds = {item["kind"] for item in readable}
        self.staged.setVisible(bool(self.items))
        for widget in (self.name, self.open_button):
            widget.setEnabled(bool(readable))
        self.open_button.setToolTip("Make a new experiment of what was added and open it" if readable else
                                    "Add a spectrum, an LC-MS run or a reaction scheme first")
        if not self._name_typed:
            self.name.setText(suggested_name(readable))
        schemes = sum(item["kind"] == "scheme" for item in readable)
        samples = len(samples_of(readable))
        self.hint.setText(
            "" if not readable else
            f"{schemes} schemes were added and an experiment has one reaction: remove the ones that do not belong." if schemes > 1 else
            f"{samples} samples: when the experiment opens you can keep them as separate timepoints." if samples > 1 else
            "No spectra yet. You can also add them after opening." if not kinds & {"nmr", "lcms"} else
            "No reaction scheme yet. You can also add or draw it after opening." if "scheme" not in kinds else "")
        self.hint.setVisible(bool(self.hint.text()))
        self.area.set_compact(bool(self.items))
        self.logo.setVisible(not self.items)   # once something was added the list takes the room
        self.centre.setStretchFactor(self.below, 0 if self.items else 1)   # once something was added the list takes the room
        self._balance()

    def _remove(self, row):
        self.items = [item for item in self.items if item is not row.item]
        archives.discard(row.item["path"], keep=[item["path"] for item in self.items])   # an archive's copy no row needs
        self._show_items()

    def open_new(self):
        """Ask for the experiment to be made from what was added."""
        readable = self.readable()
        if not readable:
            return
        name = self.name.text().strip() or suggested_name(readable)
        paths = [str(item["path"]) for item in readable]
        self.items, self._name_typed = [], False
        self._show_items()
        self.new_requested.emit(name, paths)

    def open_batch(self):
        """Open the batch window (one for the app); a reaction opened from it opens in the workbench like any other."""
        from . import batch_window
        if self.batch is None:
            self.batch = batch_window.BatchWindow()
            self.batch.open_requested.connect(self.open_requested)
            self.batch.open_at_requested.connect(self.open_at_requested)
        self.batch.show()
        self.batch.raise_()
        self.batch.activateWindow()

    def open_guide(self, _link: str = ""):
        """Open the user guide in the browser; say so when it cannot be opened (a page missing from the installation)."""
        if not guide.open_guide():
            QMessageBox.information(self, "User guide", f"The user guide could not be opened. It should be at {guide.guide_path()}.")

    def open_example(self, name: str = "mitsunobu"):
        from ... import example
        self.open_requested.emit(str(example.example_path(name=name)))

    def change_location(self):
        """Choose where new experiments are saved. The experiments already in the old folder move only when the
        chemist says so; otherwise they stay where they are, and the list still shows those opened before."""
        old = experiments_menu.experiments_folder()
        folder = QFileDialog.getExistingDirectory(self, "Where new experiments are saved", str(old))
        if not folder or Path(folder) == old:
            return
        experiments_menu.set_experiments_folder(Path(folder))
        held = sorted(path for path in old.glob("*.rnmr") if (path / "analysis.sqlite").is_file()) if old.is_dir() else []
        if held and ask_move(self, len(held), old, Path(folder)):
            from .runs import registry
            session = getattr(self.window(), "session", None)   # the experiment that stays open behind this screen
            moved, kept = move_experiments(held, Path(folder), [path for path in held if registry().active(path)]
                                           + ([session.path] if session is not None else []))
            taken = [path.stem for path in kept if (Path(folder) / path.name).exists()]
            open_now = [path.stem for path in kept if path.stem not in taken]
            if kept:
                QMessageBox.information(self, "Moving experiments", f"{moved} moved." + (
                    f" {len(taken)} stayed in {old}, because an experiment of the same name is in the new folder: "
                    f"{', '.join(taken)}." if taken else "") + (
                    f" {len(open_now)} stayed in {old}, because {'it is' if len(open_now) == 1 else 'they are'} open or being "
                    f"analyzed: {', '.join(open_now)}." if open_now else ""))
        self.refresh()

    def keep_synced_folder(self):
        """The chemist keeps a synced folder: the note is not said again for this folder."""
        experiments_menu.settings().setValue("sync_note_kept", str(experiments_menu.experiments_folder()))
        self.show_sync_note()

    def show_sync_note(self):
        """While new experiments go to a folder OneDrive, Dropbox, Google Drive or iCloud watches, say so once, with
        the way to choose another folder (on one laptop Documents is in OneDrive)."""
        folder = experiments_menu.experiments_folder()
        client = experiments_menu.synced_by(folder)
        kept = experiments_menu.settings().value("sync_note_kept", "") == str(folder)
        self.sync_text.setText(f"New experiments are saved in a folder {client} copies ({folder}). A sync client copying an "
                               "experiment while the app writes it can slow the app and damage the experiment."
                               if client else "")
        self.sync_note.setVisible(bool(client) and not kept)

    def refresh(self):
        """Read the earlier experiments again; the frame calls this when the screen is shown."""
        self.experiments.refresh()
        self.show_sync_note()
        self._listed = True

    def showEvent(self, event):
        # Read once per showing: the list was read in the constructor, by the frame's show_start and again here, each
        # read on the window's thread (0.3 s with 37 experiments, seconds with a cold disk cache).
        if not self._listed:
            self.refresh()
        self.setFocus()   # no button wears the focus frame before the chemist has touched anything
        super().showEvent(event)

    def hideEvent(self, event):
        if not event.spontaneous():   # another page in front, not the window minimized
            self._listed = False
        super().hideEvent(event)
