"""Earlier experiments: where they are kept, what the list shows of each, and the panel and menu that list them.

An experiment is one ``.rnmr`` folder. New ones are saved under Documents/Shift Happens by name, with no save
dialog; the list holds every experiment in that folder and every one opened from elsewhere. The panel reads each
experiment's database read-only, so listing never changes an experiment and never waits for one that is open.

An experiment is shared as one exported file (``sharing``): "Export" on its card or "Export experiment…" in the menu
writes it, and "Open an exported experiment…" (or dropping the file on the start screen) unpacks one into the
experiments folder; both run on a thread of their own behind a progress dialog with Stop, so the window stays free.
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from concurrent.futures import ThreadPoolExecutor
import itertools
import time

from PySide6.QtCore import (QCoreApplication, QFile, QObject, QPointF, QRectF, QSettings, QSize, QSizeF, QStandardPaths, Qt, QUrl,
                            Signal)
from PySide6.QtGui import QDesktopServices, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QProgressDialog,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget, QWidgetAction)

from ... import APP_NAME, packing, sharing
from ..theme import BOND_SMALL, GAP, GAP_LARGE, GAP_SMALL, Elided, draw_structure, set_role

RECENT_LIMIT = 50
# Small structures are drawn as the theme draws every small one (``draw_structure`` at ``BOND_SMALL``, black like the
# structure bank; one standard size for structure drawings), so schemes that fit are all to the same scale; a
# scheme wider or taller than its place is shrunk as a whole to fit it (a product cut off at the card's edge was
# worse than a smaller drawing), never enlarged.
ICON_HEIGHT = 56   # the scheme's band on a card, px
_drawings = {}   # drawings by SMILES, so that a list refreshed while typing draws each structure once


def settings():
    """The per-user settings, in the default format so that tests can point them at a temporary folder."""
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


def _documents_folder() -> Path:
    """The folder earlier versions put new experiments in (Documents/Shift Happens)."""
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)) / APP_NAME


def experiments_folder() -> Path:
    """Where new experiments are saved: the folder the user chose; else Documents/Shift Happens for someone who
    already has experiments there (the earlier default, kept as it is); else a "Shift Happens" folder in the user's
    own folder (C:\\Users\\<name>\\Shift Happens).

    Not Documents for a new user: Windows often hands Documents to OneDrive, and a sync client that uploads and locks
    the database and its files while the app writes them stalls the app and can damage the experiment. The user's
    own folder is watched by no sync client unless the user made it so, and unlike the app-data folder it is visible
    in Explorer, so the chemist can find, copy and back up an experiment."""
    chosen = settings().value("analyses_folder", "")
    if chosen:
        return Path(chosen)
    earlier = _documents_folder()
    if earlier.is_dir() and any(_is_experiment(path) for path in earlier.glob("*.rnmr")):
        return earlier
    return Path.home() / APP_NAME


SYNC_FOLDER_NAMES = (("onedrive", "OneDrive"), ("dropbox", "Dropbox"), ("google drive", "Google Drive"),
                     ("my drive", "Google Drive"), ("googledrive", "Google Drive"), ("icloud drive", "iCloud"),
                     ("iclouddrive", "iCloud"), ("mobile documents", "iCloud"))


def _sync_roots() -> list[tuple[Path, str]]:
    """The folders sync clients say they watch: OneDrive's from its environment variables, Dropbox's from its
    info.json (in AppData on Windows, in ~/.dropbox on a Mac or Linux); Google Drive and iCloud are found by their
    folder names (``SYNC_FOLDER_NAMES``)."""
    import os
    roots = [(Path(os.environ[name]), "OneDrive") for name in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer")
             if os.environ.get(name)]
    infos = [Path(base) / "Dropbox" / "info.json" for base in (os.environ.get("APPDATA"), os.environ.get("LOCALAPPDATA")) if base]
    for info in infos + [Path.home() / ".dropbox" / "info.json"]:
        if info.is_file():
            try:
                accounts = json.loads(info.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            roots += [(Path(account["path"]), "Dropbox") for account in accounts.values()
                      if isinstance(account, dict) and account.get("path")]
    return roots


def synced_by(path: Path) -> str:
    """The sync client that watches ``path``: "OneDrive", "Dropbox", "Google Drive" or "iCloud", else ""."""
    path = Path(path).absolute()
    for root, client in _sync_roots():
        if path.is_relative_to(root.absolute()):
            return client
    for part in path.parts:
        for word, client in SYNC_FOLDER_NAMES:
            if word in part.lower():
                return client
    return ""


def set_experiments_folder(folder: Path):
    settings().setValue("analyses_folder", str(folder))


def _is_experiment(path: Path) -> bool:
    return (path / "analysis.sqlite").is_file()


def _changed_at(path: Path) -> float:
    """When the experiment was last written; SQLite writes to the ``-wal`` file first."""
    files = (path / "analysis.sqlite", path / "analysis.sqlite-wal")
    return max(file.stat().st_mtime for file in files if file.is_file())


def _recent() -> list[Path]:
    stored = settings().value("recent", []) or []
    return [Path(item) for item in ([stored] if isinstance(stored, str) else stored)]


def remember(path: Path):
    """Keep an experiment that was opened in the list, wherever its folder is."""
    path = Path(path).resolve()
    kept = [str(path)] + [str(item) for item in _recent() if item.resolve() != path and _is_experiment(item)]
    settings().setValue("recent", kept[:RECENT_LIMIT])


def forget(path: Path):
    path = Path(path).resolve()
    settings().setValue("recent", [str(item) for item in _recent() if item.resolve() != path])


BATCH_STATES = {"done": "Analyzed", "failed": "Failed", "waiting": "Waiting", "running": "Running",
                "not ready": "Not ready"}


def batch_groups() -> list[dict]:
    """The batches kept in the experiments folder (the batch window's "Batch" folder), each ``{"folder", "name",
    "date", "reactions": [{"path", "name", "state", "why"}]}``: every reaction a batch read, in its order, with the
    state its list keeps ("Analyzed", "Failed" with the reason, "Waiting"...). Its experiments are full analyzed
    experiments, opened like any other."""
    found = []
    folder = experiments_folder() / "Batch"
    state = folder / "batch.json"
    if not state.is_file():
        return found
    try:
        rows = json.loads(state.read_text(encoding="utf-8")).get("reactions", [])
    except (OSError, ValueError):
        return found
    reactions = [{"path": Path(row["experiment"]), "name": row.get("name") or Path(row["experiment"]).stem,
                  "state": BATCH_STATES.get(row.get("state"), row.get("state") or ""), "why": row.get("error") or ""}
                 for row in rows if row.get("experiment") and _is_experiment(Path(row["experiment"]))]
    if reactions:
        dates = [datetime.fromisoformat(row["added_at"]) for row in rows if row.get("added_at")]
        found.append({"folder": folder, "name": "Batch", "reactions": reactions,
                      "date": (max(dates).astimezone().replace(tzinfo=None) if dates else datetime.fromtimestamp(state.stat().st_mtime))})
    return found


def _in_a_batch(path: Path) -> bool:
    return (experiments_folder() / "Batch").resolve() in path.resolve().parents


def known_experiments() -> list[Path]:
    """Every experiment in the experiments folder or opened from elsewhere, the one changed last first; a batch's
    experiments are listed under their batch (``batch_groups``), not here."""
    folder = experiments_folder()
    paths = _recent() + (sorted(folder.glob("*.rnmr")) if folder.is_dir() else [])
    unique = {}
    for path in paths:
        if _is_experiment(path) and not _in_a_batch(path):
            unique.setdefault(str(path.resolve()).lower(), path.resolve())
    return sorted(unique.values(), key=_changed_at, reverse=True)


def new_experiment_path(name: str, folder: Path | None = None) -> Path:
    """A folder for a new experiment called ``name`` that does not exist yet ("Wittig.rnmr", then "Wittig 2.rnmr")."""
    folder = folder or experiments_folder()
    stem = _stem(name)
    path, count = folder / f"{stem}.rnmr", 1
    while path.exists():
        count += 1
        path = folder / f"{stem} {count}.rnmr"
    return path


def _stem(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name).strip(" .") or "Experiment"


def import_path(name: str) -> Path:
    """Where an exported experiment called ``name`` is unpacked: under that name, or "name (imported)" when an
    experiment of that name is already there ("name (imported) 2" after that); none is ever written over."""
    taken = (experiments_folder() / f"{_stem(name)}.rnmr").exists()
    return new_experiment_path(f"{_stem(name)} (imported)" if taken else name)


def summary(path: Path) -> dict:
    """What the list shows of one experiment: ``{path, name, date, analyzed, reaction, spectra, kinds}``.

    ``date`` is when the experiment was made; ``analyzed`` whether a comparison of its spectra with compounds has
    been saved; ``reaction`` the scheme as ``{"reactants", "reagents", "products"}`` SMILES lists, or None; ``kinds``
    the spectra's kinds ("1H", "HSQC"), with "LC-MS" when an LC-MS run was read (the batch window says them). A
    database that cannot be read gives the folder's name and date and nothing else.
    """
    path = Path(path)
    found = {"path": path, "name": path.stem, "date": datetime.fromtimestamp(_changed_at(path)), "analysed": False,
             "reaction": None, "spectra": 0, "kinds": []}
    name = str(path / "analysis.sqlite").replace("\\", "/")
    # a network share's name (//server/share/...) straight after "file:" would be read as the address's host
    address = "file:" + ("//" if name.startswith("//") else "") + quote(name) + "?mode=ro"
    try:
        connection = sqlite3.connect(address, uri=True, timeout=2)
    except sqlite3.Error:
        return found
    try:
        def bodies(kind):
            rows = connection.execute("SELECT body FROM documents WHERE kind = ? ORDER BY updated_at", (kind,))
            return [json.loads(packing.unpack_text(body)) for (body,) in rows]

        def count(kind):
            return connection.execute("SELECT COUNT(*) FROM documents WHERE kind = ?", (kind,)).fetchone()[0]

        analysis = (bodies("analysis") or [{}])[0]
        reactions = bodies("reaction")
        kinds = [body.get("kind") for body in bodies("experiment") if body.get("role") == "target"]
        kinds += ["LC-MS"] if count("lcms-run") or any(body.get("lcms_source") for body in bodies("settings")) else []
        found.update(name=analysis.get("title") or path.stem, analysed=count("spectral-screen") > 0,
                     spectra=count("experiment"), kinds=kinds,
                     reaction={role: list(reactions[-1].get(role) or []) for role in ("reactants", "reagents", "products")}
                     if reactions else None)
        if analysis.get("created_at"):
            found["date"] = datetime.fromisoformat(analysis["created_at"]).astimezone().replace(tzinfo=None)
    except (sqlite3.Error, ValueError, TypeError):
        pass
    finally:
        connection.close()
    return found


def structure_svg(smiles: str) -> bytes:
    """One structure as the theme draws a small one, in black; b'' when the SMILES cannot be read."""
    if smiles not in _drawings:
        from rdkit import rdBase
        with rdBase.BlockLogs():
            _drawings[smiles] = draw_structure(smiles=smiles, bond=BOND_SMALL).svg
    return _drawings[smiles]


def read_list() -> tuple[list[dict], list[tuple[dict, list[dict]]]]:
    """What the list shows, read from the disk: the experiments' records, and each batch with its reactions' records.
    Touches no widget and no RDKit (``ExperimentsPanel`` runs it on a worker thread; the schemes are drawn, once each,
    as the cards are made on the window's thread: RDKit on two threads at once has crashed test runs here)."""
    records = [summary(path) for path in known_experiments()]
    batches = [(batch, [dict(summary(reaction["path"]), name=reaction["name"],
                             batch_state=reaction["state"] + (f": {reaction['why']}" if reaction["why"] else ""))
                        for reaction in batch["reactions"]])
               for batch in batch_groups()]
    return records, batches


class _Lists(QObject):
    """Reads lists on one worker thread; each answer comes back to the window's thread as ``read(key, number, found)``
    (found None when the read failed). A panel deleted meanwhile is no longer connected."""
    read = Signal(int, int, object)

    def __init__(self):
        super().__init__()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="experiment-list")

    def request(self, key, number):
        def work():
            try:
                found = read_list()
            except Exception:
                traceback.print_exc()
                found = None
            self.read.emit(key, number, found)
        self._pool.submit(work)


_lists = None
_keys = itertools.count(1)


def lists() -> _Lists:
    global _lists
    if _lists is None:
        _lists = _Lists()
    return _lists


class SchemeIcon(QWidget):
    """A reaction's starting materials and, when it has any, an arrow and its products (reagents are left out), in one
    row centred in its place: at the standard small size when the row fits, else shrunk as a whole to fit the place's
    width and ``ICON_HEIGHT``, never cut and never enlarged. ``drawings`` holds the structures' renderers."""
    PLUS, ARROW = "+", "\u2192"

    def __init__(self, reaction: dict | None, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)   # the place's width, not the drawing's
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.drawings, self.items = [], []      # items: ("svg", renderer) or ("text", "+" / "→"), left to right
        self._pictures = {}   # item's place -> (size key, the structure drawn at that size)
        sides = [[QSvgRenderer(drawn) for drawn in map(structure_svg, side) if drawn]
                 for side in ((reaction or {}).get("reactants") or [], (reaction or {}).get("products") or [])]
        for place, side in enumerate(sides):
            if place == 1 and side and self.items:
                self.items.append(("text", self.ARROW))
            for number, renderer in enumerate(side):
                if number:
                    self.items.append(("text", self.PLUS))
                self.items.append(("svg", renderer))
                self.drawings.append(renderer)
        self.setFixedHeight(ICON_HEIGHT if self.drawings else 0)

    def _parts(self):
        """The structures' natural sizes, the symbols' widths (they keep the text's size) and the fixed gaps, px."""
        metrics = self.fontMetrics()
        structures = [item.defaultSize() for kind, item in self.items if kind == "svg"]
        symbols = sum(metrics.horizontalAdvance(item) + 2 * GAP_SMALL for kind, item in self.items if kind == "text")
        return structures, symbols, GAP_SMALL * max(0, len(self.items) - 1)

    def scale(self) -> float:
        """How much the structures are shrunk to fit the place: 1 when the row fits as it is."""
        structures, symbols, gaps = self._parts()
        width, height = sum(size.width() for size in structures), max((size.height() for size in structures), default=0)
        if not width or not height:
            return 1.
        return max(.05, min(1., (max(1, self.width()) - symbols - gaps) / width, ICON_HEIGHT / height))

    def sizeHint(self):
        structures, symbols, gaps = self._parts()
        return QSize(sum(size.width() for size in structures) + symbols + gaps, self.height())

    def drawn_width(self) -> int:
        """How wide the row is drawn in the place now, px; never more than the place's width."""
        structures, symbols, gaps = self._parts()
        return round(sum(size.width() for size in structures) * self.scale() + symbols + gaps)

    def paintEvent(self, event):
        if not self.items:
            return
        scale, metrics = self.scale(), self.fontMetrics()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        x, middle = (self.width() - self.drawn_width()) / 2, self.height() / 2
        ratio = self.devicePixelRatioF()
        for number, (kind, item) in enumerate(self.items):
            if kind == "svg":
                size = QSizeF(item.defaultSize()) * scale
                painter.drawPixmap(QPointF(x, middle - size.height() / 2), self._picture(number, item, size, ratio))
                x += size.width()
            else:
                width = metrics.horizontalAdvance(item) + 2 * GAP_SMALL
                painter.drawText(QRectF(x, 0, width, self.height()), Qt.AlignmentFlag.AlignCenter, item)
                x += width
            x += GAP_SMALL
        painter.end()

    def _picture(self, number, renderer, size: QSizeF, ratio: float) -> QPixmap:
        """The structure drawn once at this size: rendering the SVGs on every paint held a list of 34 cards 20+ ms
        per scroll step on a slow laptop."""
        key = (round(size.width() * ratio), round(size.height() * ratio), ratio)
        found = self._pictures.get(number)
        if found is None or found[0] != key:
            picture = QPixmap(max(1, key[0]), max(1, key[1]))
            picture.setDevicePixelRatio(ratio)
            picture.fill(Qt.GlobalColor.transparent)
            painter = QPainter(picture)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            renderer.render(painter, QRectF(QPointF(0, 0), size))
            painter.end()
            self._pictures[number] = found = (key, picture)
        return found[1]


def date_text(when: datetime) -> str:
    return f"{when.day} {when:%b %Y}"


def reveal(path: Path):
    """Show the experiment in the file manager, selected where the platform allows it (Explorer, Finder)."""
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


def trash_name() -> str:
    """What the platform calls the bin deleted files go to: the Recycle Bin on Windows, the Trash elsewhere."""
    return "Recycle Bin" if sys.platform == "win32" else "Trash"


def confirm_delete(parent, name: str) -> bool:
    """Ask before an experiment is deleted; nothing is deleted without a yes here."""
    box = QMessageBox(QMessageBox.Icon.Warning, "Delete experiment",
                      f"Delete “{name}”?", QMessageBox.StandardButton.Cancel, parent)
    box.setInformativeText(f"Its spectra, structures and results in this app are moved to the {trash_name()}. "
                           "Your instrument files are not touched.")
    delete = box.addButton(f"Move to {trash_name()}", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is delete


class Transfer(QProgressDialog):
    """An export or an import on a thread of its own, behind a progress bar with Stop; the window stays free.

    ``work(progress, cancelled)`` runs on the thread (``sharing``'s functions take both); ``then(result, problem)``
    runs on the window's thread when it ends: the result, or None with the sentence that says why ("" when stopped)."""
    _post = Signal(object)   # a call handed from the thread to the window's

    def __init__(self, parent, title: str, work, then):
        super().__init__(title, "Stop", 0, 1000, parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setMinimumDuration(0)
        self.cancelled = threading.Event()
        self.canceled.connect(self.cancelled.set)
        self._post.connect(lambda call: call())
        self.show()

        def run():
            result, problem = None, ""
            try:
                result = work(lambda sentence, fraction: self._post.emit(lambda: self._show(sentence, fraction)), self.cancelled)
            except sharing.Cancelled:
                pass
            except sharing.ShareError as error:
                problem = str(error)
            except Exception as error:   # said, not lost: a thread that ends silently would leave the dialog open
                traceback.print_exc()
                problem = f"{type(error).__name__}: {error}"
            self._post.emit(lambda: self._finish(then, result, problem))

        threading.Thread(target=run, name=title, daemon=True).start()

    def _show(self, sentence: str, fraction: float):
        self.setLabelText(sentence)
        self.setRange(0, 0 if fraction < 0 else 1000)   # a moving bar while the share is not known
        if fraction >= 0:
            self.setValue(round(1000 * fraction))

    def _finish(self, then, result, problem):
        self.close()
        self.deleteLater()
        then(result, problem)


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.0f} MB" if size >= 1e6 else "under 1 MB"


def export(parent, folder: Path):
    """Ask where to write the experiment in ``folder`` as one file (its size in the dialog's title) and write it.
    Returns the ``Transfer`` doing it, or None when no file was chosen."""
    from .release import build_commit, version
    name = summary(folder)["name"]
    start = Path(settings().value("export_folder", "") or QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.DocumentsLocation)) / f"{_stem(name)}{sharing.SUFFIX}"
    target, _ = QFileDialog.getSaveFileName(parent, f"Export “{name}”: {_megabytes(sharing.experiment_size(folder))}, "
                                                    "the file is this size or smaller", str(start),
                                            f"Exported {APP_NAME} experiment (*{sharing.SUFFIX})")
    if not target:
        return None
    target = Path(target)
    target = target if target.suffix.lower() == sharing.SUFFIX else target.with_name(target.name + sharing.SUFFIX)
    settings().setValue("export_folder", str(target.parent))

    def work(progress, cancelled):
        from ...store import Store
        with Store(folder) as store:
            return sharing.export_experiment(store, target, build=build_commit(), version=version(),
                                             progress=progress, cancelled=cancelled)

    def then(written, problem):
        if written:
            QMessageBox.information(parent, "Experiment exported", f"“{name}” was exported to {written}. It holds the "
                                    "spectra, LC-MS runs, structures, results, amounts and consultations; no folder names "
                                    "of this computer and no key. Send the file as it is.")
        elif problem:
            QMessageBox.warning(parent, "Export experiment", f"“{name}” could not be exported ({problem}).")

    return Transfer(parent, f"Exporting {name}", work, then)


def export_html_dialog(parent, folder: Path | None):
    """Save a single-file offline interactive HTML viewing copy of ``folder`` behind a progress dialog."""
    if folder is None:
        return None
    name = folder.name
    chosen, _ = QFileDialog.getSaveFileName(parent, "Export interactive HTML",
                                            str(Path.home() / "Documents" / f"{name} viewing copy.html"),
                                            "Interactive HTML (*.html)")
    if not chosen:
        return None
    dest = Path(chosen)

    def work(progress, _stop):
        from ...html_export import export_html
        return export_html(folder, dest, progress=progress)

    def then(written, problem):
        if written:
            QMessageBox.information(parent, "Interactive HTML saved",
                                    f"Saved to {written}.\n\nOpen it in any web browser — no internet connection or Shift Happens install is needed.")
        elif problem:
            QMessageBox.warning(parent, "Export interactive HTML", f"“{name}” could not be exported ({problem}).")

    return Transfer(parent, f"Exporting {name} to HTML", work, then)


def choose_exported(parent) -> Path | None:
    archive, _ = QFileDialog.getOpenFileName(parent, "Open an exported experiment", settings().value("last_folder", "") or "",
                                             f"Exported {APP_NAME} experiment (*{sharing.SUFFIX})")
    if archive:
        settings().setValue("last_folder", str(Path(archive).parent))
    return Path(archive) if archive else None


def import_exported(parent, archive: Path, then):
    """Unpack the exported experiment ``archive`` into the experiments folder, on a thread with progress; then
    ``then(its folder or None, the sentence that says what happened)`` ("" when stopped). Returns the ``Transfer``,
    or None when the file was refused at once (``then`` has been called)."""
    try:
        sharing.read_manifest(archive)   # a few bytes: a file that cannot be imported is said at once
    except sharing.ShareError as error:
        then(None, str(error))
        return None
    destination, wanted = import_path(archive.stem), _stem(archive.stem)

    def work(progress, cancelled):
        return sharing.import_experiment(archive, destination, progress=progress, cancelled=cancelled)

    def done(manifest, problem):
        if manifest is None:
            return then(None, problem)
        taken = "" if destination.stem == wanted else (f" An experiment called “{wanted}” was already there and is "
                                                        f"untouched; this one is kept as “{destination.stem}”.")
        then(destination, f"{archive.name} was imported and is listed under earlier experiments.{taken}")

    return Transfer(parent, f"Opening {archive.name}", work, done)


class ExperimentCard(QFrame):
    """One experiment in the list: its scheme drawn across the top, then its name, date and whether it was analyzed.
    A click opens it."""
    open_requested = Signal(str)
    reveal_requested = Signal(str)
    export_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, record: dict, is_current=False, parent=None):
        super().__init__(parent)
        self.record = record
        self.path = str(record["path"])
        set_role(self, "card", experiment="true")   # the brand's rule and tint, not the plain card's grey
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"Open {record['name']}")
        self.setToolTip(self.path)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(GAP_LARGE, GAP, GAP_LARGE, GAP)
        layout.setSpacing(GAP_SMALL)
        self.drawing = SchemeIcon(record["reaction"])
        if not self.drawing.drawings:   # the same height, so that every card in the list is alike
            self.drawing = set_role(QLabel("No reaction scheme"), "caption")
            self.drawing.setFixedHeight(ICON_HEIGHT)
            self.drawing.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.drawing.setMinimumWidth(110)
        layout.addWidget(self.drawing)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.name = Elided(record["name"])   # a long name ends in an ellipsis at the card's edge; the card keeps its width
        set_role(self.name, "cardTitle")
        text.addWidget(self.name)
        state = ("Open now" if is_current else record.get("batch_state") or ("Analyzed" if record["analysed"] else "Not analyzed yet"))
        self.state = Elided(f"{date_text(record['date'])} · {state}")
        set_role(self.state, "caption")
        for label in (self.name, self.state):
            label.setMinimumWidth(110)
            label.setToolTip(f"{record['name']}\n{self.path}")
        layout.addLayout(text)
        self.folder_button = QPushButton("Show in folder")
        self.folder_button.clicked.connect(lambda: self.reveal_requested.emit(self.path))
        self.export_button = QPushButton("Export")
        self.export_button.setAccessibleName(f"Export {record['name']}")
        self.export_button.setToolTip("Save it as one file to send to someone, who opens it in Shift Happens")
        self.export_button.clicked.connect(lambda: self.export_requested.emit(self.path))
        self.delete_button = QPushButton("Delete")
        self.delete_button.setAccessibleName(f"Delete {record['name']}")
        self.delete_button.setEnabled(not is_current)
        self.delete_button.setToolTip("Close this experiment before deleting it." if is_current else "")
        self.delete_button.clicked.connect(lambda: self.delete_requested.emit(self.path))
        # Under the pointer the two actions take the place of the date line, so the card is no wider or taller for them.
        self.second = QStackedWidget()
        self.second.addWidget(self.state)
        actions = QWidget()
        row = QHBoxLayout(actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(GAP)
        for button in (self.folder_button, self.export_button, self.delete_button):
            set_role(button, "link")
            # a link needs no button's side padding: with it the three overflowed a 330 px card and the first was cut
            button.setStyleSheet("padding-left: 0px; padding-right: 0px;")
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(button)
        row.addStretch(1)
        self.second.addWidget(actions)
        self.second.setFixedHeight(max(self.state.sizeHint().height(), self.folder_button.sizeHint().height()))
        self.second.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)   # the card's width is the column's
        self.second.setMinimumWidth(110)
        text.addWidget(self.second)

    def _show_actions(self, shown: bool):
        """Under the pointer or with the focus: outline the card and show what else can be done with it."""
        set_role(self, "card", experiment="true", selected="true" if shown else "false")
        self.second.setCurrentIndex(1 if shown else 0)

    def enterEvent(self, event):
        self._show_actions(True)

    def leaveEvent(self, event):
        self._show_actions(self.hasFocus())

    def focusInEvent(self, event):
        self._show_actions(True)
        super().focusInEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.open_requested.emit(self.path)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.open_requested.emit(self.path)
        else:
            super().keyPressEvent(event)


class ExperimentsPanel(QWidget):
    """The list of earlier experiments with a search field; used on the start screen and inside ``ExperimentsMenu``."""
    open_requested = Signal(str)   # the experiment's folder
    export_requested = Signal(str)   # the experiment's folder; whoever holds the list asks where to write it (``export``)

    def __init__(self, parent=None, read=True, card=None, searched=False):
        """``read`` False leaves the list empty until ``refresh``: the workbench's menu reads it as it opens. ``card``
        is the class of an experiment's card (``ExperimentCard``); ``searched`` shows the search field however short
        the list is (the start page's sidebar)."""
        super().__init__(parent)
        self.card, self.searched = card or ExperimentCard, searched
        self.current = None   # the experiment that is open, which cannot be deleted from here
        self.cards = []
        self.headers = []   # (header, its cards): a batch's heading shows while one of its reactions does
        self._key, self._asked, self.reading = next(_keys), 0, False
        lists().read.connect(self._read)   # a method: dropped with the panel, while a read may still be on its way
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by name")
        self.search.setAccessibleName("Search experiments by name")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.viewport().setAutoFillBackground(False)   # the list stands on whatever it is placed on
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(GAP_LARGE)
        self.rows.addStretch(1)
        self.scroll.setWidget(self.body)
        self.body.setAutoFillBackground(False)   # after setWidget, which switches it on
        layout.addWidget(self.scroll, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)   # under the heading, not mid-page, when the list is empty
        set_role(self.message, "muted")
        layout.addWidget(self.message)
        if read:
            self.refresh()

    def set_current(self, path):
        self.current = Path(path).resolve() if path else None
        self.refresh()

    def refresh(self):
        """Read the experiments again, on a worker thread (``read_list``); called when the panel is shown and after one
        is deleted. The cards there stay until the new ones replace them (``reading`` is True meanwhile; ``wait``).

        On the window's thread one read took 0.3 s with 37 experiments on an idle laptop, and 1 to 8 s with the laptop
        busy (an analysis's processes, other programs): the window froze on going back to the start screen."""
        self._asked += 1
        self.reading = True
        if not self.cards:
            self.message.setText("Reading the experiments…")
            self.message.show()
        lists().request(self._key, self._asked)

    def wait(self, seconds: float = 30.) -> bool:
        """Let the window's events run until the list asked for last is shown; whether it is."""
        end = time.monotonic() + seconds
        while self.reading and time.monotonic() < end:
            QCoreApplication.processEvents()
            time.sleep(.002)
        return not self.reading

    def _read(self, key, number, found):
        if key != self._key or number != self._asked:   # another panel's, or a read asked for again since
            return
        self.reading = False
        if found is None:   # said on the console by the worker; the list stays as it was
            self._filter(self.search.text())
            return
        self.setUpdatesEnabled(False)   # the old cards give way to the new ones in one paint
        try:
            self._show(*found)
        finally:
            self.setUpdatesEnabled(True)

    def _show(self, records, batches):
        for card in self.cards:
            card.setParent(None)
            card.deleteLater()
        self.cards = []
        for header, _cards in self.headers:
            header.setParent(None)
            header.deleteLater()
        self.headers = []

        def add(record):
            card = self.card(record, is_current=record["path"] == self.current)
            card.open_requested.connect(self.open_requested)
            card.reveal_requested.connect(lambda path: reveal(Path(path)))
            card.export_requested.connect(self.export_requested)
            card.delete_requested.connect(self.delete)
            self.rows.insertWidget(self.rows.count() - 1, card)
            self.cards.append(card)
            return card

        for record in records:
            add(record)
        for batch, rows in batches:   # a batch's reactions under its heading, each with the state its batch keeps
            header = set_role(QLabel(f"{batch['name']} · {date_text(batch['date'])} · {len(batch['reactions'])} "
                                     f"reaction{'s' if len(batch['reactions']) != 1 else ''}"), "sectionTitle")
            self.rows.insertWidget(self.rows.count() - 1, header)
            self.headers.append((header, [add(record) for record in rows]))
        self._filter(self.search.text())

    def _filter(self, text: str):
        words = text.lower().split()
        shown = 0
        for card in self.cards:
            match = all(word in card.record["name"].lower() for word in words)
            card.setVisible(match)
            shown += match
        for header, cards in getattr(self, "headers", []):
            header.setVisible(any(card.isVisibleTo(self.body) for card in cards))
        self.search.setVisible(self.searched or len(self.cards) > 4 or bool(text))   # a search field over three rows is clutter
        self.message.setText("" if shown else f"No experiment is called “{text.strip()}”." if self.cards
                             else "Experiments you add appear here.")
        self.message.setVisible(not shown)
        self.scroll.setVisible(bool(shown))

    def delete(self, path: str):
        """Move one experiment to the Recycle Bin (the Trash on a Mac), after a confirmation."""
        folder = Path(path)
        name = next((card.record["name"] for card in self.cards if card.path == path), folder.stem)
        if folder.resolve() == self.current:
            return
        from . import runs
        if runs.registry().active(folder):   # its analysis writes into it while another experiment is open
            self.message.setText(f"{name} is being analyzed. Stop its analysis first: the blue mark at the top lists it.")
            self.message.show()
            return
        if not confirm_delete(self, name):
            return
        if QFile.moveToTrash(str(folder)):
            forget(folder)
            self.refresh()
        else:
            self.message.setText(f"{name} could not be deleted: one of its files is in use. Close it and try again.")
            self.message.show()


class ExperimentsMenu(QMenu):
    """The earlier experiments as a menu for the workbench's "Experiments" button: search, open, show in folder, export,
    delete; under them, the open experiment's export and the opening of an exported one."""
    open_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Read as the menu opens (``_shown``), not as the workbench is built: reading every experiment's database and
        # drawing its scheme, twice, held each opening of an experiment 0.6 s with 37 experiments in the folder, and
        # seconds when their files were not in the disk cache.
        self.panel = ExperimentsPanel(read=False)
        self.panel.setMinimumSize(380, 380)
        self.panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.panel.setContentsMargins(GAP, GAP, GAP, GAP)
        self.panel.open_requested.connect(self._open)
        self.panel.export_requested.connect(lambda path: (self.close(), export(self.parentWidget(), Path(path))))
        action = QWidgetAction(self)
        action.setDefaultWidget(self.panel)
        self.addAction(action)
        self.addSeparator()
        self.export_action = self.addAction("Export experiment…", lambda: export(self.parentWidget(), self.panel.current))
        self.export_action.setToolTip("Save the open experiment as one file to send to someone")
        self.export_action.setEnabled(False)
        self.export_html_action = self.addAction("Export interactive HTML…",
                                                 lambda: export_html_dialog(self.parentWidget(), self.panel.current))
        self.export_html_action.setToolTip("Save a single-file offline interactive HTML viewing copy for any browser")
        self.export_html_action.setEnabled(False)
        self.addAction("Open an exported experiment…", self.open_exported)
        self.aboutToShow.connect(self._shown)

    def set_current(self, path):
        """Say which experiment is open, so that the list marks it and does not offer to delete it (once it is read)."""
        self.panel.current = Path(path).resolve() if path else None
        self.export_action.setEnabled(self.panel.current is not None)
        self.export_html_action.setEnabled(self.panel.current is not None)

    def open_exported(self):
        """Choose an exported experiment, unpack it into the experiments folder and open it."""
        archive = choose_exported(self.parentWidget())
        if archive is not None:
            import_exported(self.parentWidget(), archive, self._imported)

    def _imported(self, folder, sentence):
        if folder is not None:
            self.open_requested.emit(str(folder))
        elif sentence:
            QMessageBox.warning(self.parentWidget(), "Open an exported experiment", sentence)

    def _shown(self):
        self.panel.refresh()
        self.panel.search.setFocus()

    def _open(self, path: str):
        self.close()
        self.open_requested.emit(path)
