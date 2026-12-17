"""Adding structures to the bank: drawn, found by name, typed as SMILES, pasted as MOL or ChemDraw text, or copied
from ChemDraw.

Drawing is EPAM's Ketcher (Apache-2.0), its standalone page shown in a web view. It runs from the files in
``ketcher/`` beside this module with every request to the network refused. The browser part of Qt is started as the
program starts, before its window is shown (``start_browser``), and a canvas page by ``preload`` once the window is
idle (the bank calls it) and kept started, so that Add opens on a canvas that is ready (started when Add is clicked,
the window was slow to open); without a preload it is loaded when the drawing tab is first shown. Without that folder the editor has no drawing tab.

``draw_scheme`` opens the same canvas for a whole reaction (the start screen uses it) and returns a reaction SMILES;
given the experiment's scheme, the canvas opens with it drawn, for editing.

Both dialogs have a search by name (``name_search``): a common solvent or reagent is picked from the names the app
ships, and for a scheme it is given its place (starting material, over the arrow, product) without being drawn.

Whatever is typed or pasted is read as it changes and drawn underneath, so the chemist sees what will be added
before adding it. Several structures can be added at once: one SMILES per line (a name may follow it), several
MOL blocks, a ChemDraw selection holding several molecules, or several molecules on the canvas.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from ..theme import set_role
from .name_search import SCHEME_ROLES, NameSearch
from .structure_bank import MoleculeView

KETCHER = Path(__file__).parent / "ketcher" / "index.html"
RETRY_MS = 6000   # a canvas shown and not started after this long is loaded again (``DrawingCanvas._reload``)
MARK = "shift-happens:"   # what the page's script writes to the console starts with this
# Wait for the editor object and say that it is there.
READY = """
(function wait() {
  if (!window.ketcher) { setTimeout(wait, 50); return; }
  console.log('MARKready:');
})()
""".replace("MARK", MARK)
# Report every later change of the canvas as text. ``%s`` is the page's expression for that text (a promise of a string).
WATCH = """
window.ketcher.editor.subscribe('change', function () {
  (%s).then(function (text) { console.log('MARKdrawn:' + text); });
});
""".replace("MARK", MARK)
# What a canvas reports: one structure or several as a MOL block; a scheme as a reaction SMILES, which keeps what
# stands over the arrow (reactants>over the arrow>products), after a word saying whether an arrow is drawn.
REPORTS = {
    "structures": "window.ketcher.getMolfile('v2000')",
    "scheme": "window.ketcher.getSmiles().then(function (s) {"
              " return (window.ketcher.containsReaction() ? 'reaction:' : 'structures:') + s; })",
}


def can_draw() -> bool:
    """Whether the drawing canvas is there on this computer: Ketcher's files and Qt's browser part."""
    from importlib.util import find_spec
    return KETCHER.is_file() and find_spec("PySide6.QtWebEngineWidgets") is not None


def clipboard_structure(mime) -> tuple[str, bytes]:
    """What the clipboard holds of a structure: its text, and ChemDraw's own binary drawing when ChemDraw put it there."""
    drawing = next((bytes(mime.data(name)) for name in mime.formats() if "ChemDraw Interchange Format" in name), b"")
    return mime.text().strip(), drawing


def drawing_smiles(drawing: bytes) -> str:
    """Every structure of a drawing copied in ChemDraw, as SMILES, one per line."""
    from ...adapters.scheme_files import scheme_from_drawing
    scheme = scheme_from_drawing(drawing)
    return "\n".join(dict.fromkeys(smiles for key in ("reactants", "reagents", "products", "others") for smiles in scheme[key]))


def read_structures(text: str) -> list[dict]:
    """The structures in typed or pasted text: ``[{text, name, molblock, formula}]``; ``text`` is what is added.

    Raises ``ValueError`` with a sentence for the chemist when something in it cannot be read.
    """
    from ...adapters.structures import normalize_structure, normalize_structures
    stripped = text.strip()
    if not stripped:
        return []
    try:
        if stripped.startswith("<"):
            records = [(record, record.molblock, "") for record in normalize_structures(stripped, "cdxml")]
        elif "M  END" in text:
            # The first line of a MOL block is its name and may be empty, so only the line break after "$$$$" goes.
            blocks = ["\n".join(block.splitlines()[1:] if number else block.splitlines()) + "\n"
                      for number, block in enumerate(text.split("$$$$"))]
            records = [(normalize_structure(block, "mol"), block, block.splitlines()[0].strip())
                       for block in blocks if "M  END" in block]
        else:
            lines = [line.strip() for line in stripped.splitlines() if line.strip()]
            records = []
            for number, line in enumerate(lines, 1):
                smiles, _, name = line.partition(" ")
                try:
                    records.append((normalize_structure(smiles, "smiles"), smiles, name.strip()))
                except Exception as error:   # RDKit has its own error types for SMILES it cannot make a molecule of
                    where = f"Line {number}" if len(lines) > 1 else "This"
                    raise ValueError(f"{where} is not a structure the app can read: {smiles[:60]}") from error
    except ValueError:
        raise
    except Exception as error:   # malformed XML, or an RDKit error that is not a ValueError
        raise ValueError("This is not a structure the app can read.") from error
    return [{"text": added, "name": name, "molblock": record.molblock, "formula": record.formula}
            for record, added, name in records]


def read_drawn(molfile: str) -> list[dict]:
    """The structures on the drawing canvas, as ``read_structures`` gives them.

    Molecules drawn apart are separate structures, each keeping its drawing. The ions of a salt are drawn apart
    too, so the pieces that carry a net charge are read together as one structure; a piece whose charges cancel (a
    nitro group, a zwitterion) is a molecule of its own.
    """
    from functools import reduce

    from rdkit import Chem
    mol = Chem.MolFromMolBlock(molfile, sanitize=False, removeHs=False)
    if mol is None or not mol.GetNumAtoms():
        return []
    blocks, parts = [molfile], Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    ions = [part for part in parts if sum(atom.GetFormalCharge() for atom in part.GetAtoms())]
    parts = [part for part in parts if not any(part is ion for ion in ions)] + ([reduce(Chem.CombineMols, ions)] if ions else [])
    if len(parts) > 1:
        for part in parts:
            part.UpdatePropertyCache(strict=False)   # unsanitized: a half-drawn molecule is refused below, with a sentence
        blocks = [Chem.MolToMolBlock(part, kekulize=False) for part in parts]
    try:
        return [dict(structure, name="") for structure in read_structures("$$$$\n".join(blocks))]
    except ValueError as error:
        raise ValueError(f"The drawing cannot be read as a structure yet ({str(error).rstrip('.')}).") from error


_held = {}   # "profile": the program's one browser profile; "spare": a canvas page started ahead (view, page); "closed"


def _profile():
    """The program's one browser profile, off the record (no cache or cookies in the user's folders), with every
    request that is not for a local file refused and its pages let use the clipboard. Its first making holds the
    window thread 1 to 2.5 s."""
    if "profile" not in _held:
        from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor

        class LocalOnly(QWebEngineUrlRequestInterceptor):
            def interceptRequest(self, info):
                if info.requestUrl().scheme() not in ("file", "blob", "data"):
                    info.block(True)

        app = QApplication.instance()
        profile = QWebEngineProfile(app)
        profile.interceptor = LocalOnly(profile)
        profile.setUrlRequestInterceptor(profile.interceptor)
        # Ketcher copies and cuts (its buttons and Ctrl+C, Ctrl+X alike) by writing to the browser's clipboard, for
        # which Qt asks the program's leave. Nothing answered, so the write waited for ever: the clipboard stayed
        # empty, Ctrl+V had nothing to paste and a cut structure was gone. With both settings on
        # Qt grants it unasked, and Ketcher's Paste button works too. The page reaches no network to pass it on to.
        for attribute in (QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard,
                          QWebEngineSettings.WebAttribute.JavascriptCanPaste):
            profile.settings().setAttribute(attribute, True)
        _held["profile"] = profile
        app.aboutToQuit.connect(_release)
    return _held["profile"]


def start_browser():
    """Start Qt's browser part (its profile), with no page: 1.2-2.5 s on the window thread, so before the window is
    shown (``app.main``). Not where drawing is not possible, nor under the offscreen platform, nor where memory is
    not roomy (``machine.starts_editor_ahead``): there it starts when the chemist first opens the editor."""
    from PySide6.QtGui import QGuiApplication
    from ... import machine
    if can_draw() and machine.starts_editor_ahead() and QGuiApplication.platformName() != "offscreen":
        _profile()


def _release():
    """As the program ends: the pages before their profile, in the order the browser part needs."""
    _held["closed"] = True
    holder, _page = _held.pop("spare", (None, None))
    if holder is not None:
        holder.deleteLater()   # and the page with it
    profile = _held.pop("profile", None)
    if profile is not None:
        profile.deleteLater()


def _start_page():
    """A page loading Ketcher, in no view yet. It passes what the page's script says to ``listener`` once there is
    one, and remembers that the editor is ready, for a listener that comes later."""
    from PySide6.QtWebEngineCore import QWebEnginePage

    class Page(QWebEnginePage):
        listener = None
        ready = False

        def javaScriptConsoleMessage(self, level, message, line, source):
            if message.startswith(MARK):
                self.ready = self.ready or message == MARK + "ready:"
                if self.listener is not None:
                    self.listener(message[len(MARK):])

    page = Page(_profile())
    page.loadFinished.connect(lambda ok: page.runJavaScript(READY) if ok else page.listener and page.listener("failed:"))
    page.load(QUrl.fromLocalFile(str(KETCHER)))
    return page


def preload():
    """Start Qt's browser part and a canvas page now, so that the next drawing dialog opens on a canvas that is ready:
    the window thread is held once, here, instead of when the chemist asks for the editor. Does nothing where drawing
    is not possible, under the offscreen platform (tests: Ketcher takes over a minute there), as the program ends,
    while a started page waits, or where memory is not roomy (``machine.starts_editor_ahead``: the page's process
    holds 0.25 GB for as long as it waits)."""
    from PySide6.QtGui import QGuiApplication
    from ... import machine
    if ("spare" in _held or _held.get("closed") or not can_draw() or not machine.starts_editor_ahead()
            or QGuiApplication.platformName() == "offscreen"):
        return
    # In a view that is shown but not on the screen: a page in no view, or in a hidden one, is never laid out and
    # Ketcher does not finish starting. The dialog takes the page into a view of its own; the preloaded view itself
    # moved into the dialog held the window up to 1.2 s as it changed windows.
    from PySide6.QtWebEngineWidgets import QWebEngineView
    holder = QWebEngineView()
    holder.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    holder.resize(900, 600)
    page = _start_page()
    page.setParent(holder)
    holder.setPage(page)
    holder.show()
    _held["spare"] = (holder, page)   # held here: a view with no parent and no reference is deleted, its page with it


class DrawingCanvas(QWidget):
    """Ketcher in a web view: the page ``preload`` started, or one started when the canvas is first shown."""

    drawn = Signal(str)   # the canvas as text (see ``REPORTS``), after every change

    def __init__(self, report: str = "structures", parent=None, opening: str = ""):
        super().__init__(parent)
        self.report = REPORTS[report]
        self.opening = opening   # what the canvas opens with (SMILES, reaction SMILES or a MOL block), "" for an empty one
        self.page = self.view = None
        self.due = False   # a start is waiting for the next turn of the event loop
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.status = QLabel("Starting the drawing canvas…")
        set_role(self.status, "muted")
        layout.addWidget(self.status)
        self.late = QTimer(self)
        self.late.setSingleShot(True)
        self.late.setInterval(30000)
        self.late.timeout.connect(lambda: self.status.setText(
            "The drawing canvas did not start. Type or paste the structure instead."))
        # A page started off the screen can stall there (on macOS the scheme dialog then sometimes
        # does not open at all); shown here and still not started after RETRY_MS, it is loaded again, once, in this view.
        self.retry = QTimer(self, singleShot=True, interval=RETRY_MS, timeout=self._reload)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.view is None and not self.due:
            # Without a preload, Qt's browser part takes 1 to 2.5 s to start, on the window's thread, the first time in
            # a program. Started from the first paint (not on show, which comes before the dialog is on screen), the
            # dialog is already there with the status line showing, and the canvas starts on the next turn of the loop.
            self.due = True
            QTimer.singleShot(0, self, self.start)

    def start(self):
        if not self.due:   # shut before it started
            return
        self.due = False
        from PySide6.QtWebEngineWidgets import QWebEngineView
        holder, self.page = _held.pop("spare", None) or (None, _start_page())   # holder: the preloaded page's off-screen view
        self.view = QWebEngineView(self)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.page.setParent(self.view)
        self.view.setPage(self.page)
        if holder is not None:
            holder.deleteLater()
        self.layout().addWidget(self.view, 1)
        self.page.listener = self.heard
        if self.page.ready:   # the preloaded page is ready already
            self.heard("ready:")
        else:
            self.late.start()
            self.retry.start()

    def _reload(self):
        if self.page is not None and not self.page.ready:
            self.status.setText("Starting the drawing canvas again…")
            self.page.load(QUrl.fromLocalFile(str(KETCHER)))

    def heard(self, message: str):
        kind, _, rest = message.partition(":")
        if kind == "ready":
            self.late.stop()
            self.retry.stop()
            self.status.hide()
            self.page.runJavaScript(WATCH % self.report)
            if self.opening:   # after the watch, so the canvas reports what it opened with
                self.page.runJavaScript(f"window.ketcher.setMolecule({json.dumps(self.opening)})")
        elif kind == "drawn":
            self.drawn.emit(rest)
        elif kind == "failed":
            self.late.timeout.emit()

    def shut(self):
        """Take the page down before its profile, in the order the browser part needs."""
        self.late.stop()
        self.retry.stop()
        self.due = False
        if self.view is not None:
            self.page.listener = None
            self.view.setPage(None)
            self.page.deleteLater()
            self.view.deleteLater()
            self.page = self.view = None
            QTimer.singleShot(1000, preload)   # a fresh page for the next dialog (the profile is kept)


class StructureEditor(QDialog):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.structures = []
        self.added = []      # the ids of the structures this dialog added
        self.molfile = ""    # the drawing canvas as last reported
        self.named = []      # the compounds picked by name, as ``read_structures`` gives a structure
        self.setWindowTitle("Add a structure")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.name = QLineEdit()
        self.name.setPlaceholderText("Name (optional)")
        self.name.setAccessibleName("Name of the structure")
        layout.addWidget(self.name)

        typed = QWidget()
        column = QVBoxLayout(typed)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(10)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Type SMILES (one structure per line), or paste a MOL block or a structure copied from ChemDraw.")
        self.text.setAccessibleName("Structure as SMILES, MOL or ChemDraw text")
        self.text.setTabChangesFocus(True)
        self.text.setFixedHeight(96)
        column.addWidget(self.text)
        row = QHBoxLayout()
        self.paste_button = QPushButton("Paste from ChemDraw")
        self.paste_button.setToolTip("Copy the structure in ChemDraw, then click here.")
        self.paste_button.clicked.connect(self.paste)
        row.addWidget(self.paste_button)
        row.addStretch()
        column.addLayout(row)
        self.preview = QScrollArea()
        self.preview.setWidgetResizable(True)
        self.preview.setAccessibleName("Drawing of what will be added")
        column.addWidget(self.preview, 1)

        # A search by name, for common reagents and chemicals
        self.by_name = QWidget()
        column = QVBoxLayout(self.by_name)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(10)
        self.search = NameSearch()
        self.search.picked.connect(self.take_named)
        column.addWidget(self.search)
        self.chosen = QScrollArea()
        self.chosen.setWidgetResizable(True)
        self.chosen.setAccessibleName("Compounds picked by name")
        column.addWidget(self.chosen, 1)

        self.typed = typed
        self.canvas = None
        self.tabs = QTabWidget()
        if can_draw():
            self.canvas = DrawingCanvas()
            self.canvas.drawn.connect(self.take_drawing)
            self.tabs.addTab(self.canvas, "Draw")
        self.tabs.addTab(self.by_name, "Search by name")
        self.tabs.addTab(typed, "Type or paste")
        if self.canvas is None:
            self.tabs.setCurrentWidget(typed)   # without a canvas the dialog opens ready to type or paste
        self.tabs.currentChanged.connect(lambda _: self.read())
        layout.addWidget(self.tabs, 1)
        self.resize(*((940, 720) if self.canvas else (560, 520)))

        self.message = QLabel()
        self.message.setWordWrap(True)
        set_role(self.message, "muted")
        layout.addWidget(self.message)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = set_role(QPushButton("Cancel"), "ghost")
        cancel.clicked.connect(self.reject)
        self.add_button = set_role(QPushButton("Add"), "primary")
        self.add_button.setDefault(True)
        self.add_button.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.add_button)
        layout.addLayout(buttons)

        self.timer = QTimer(self)   # read once the typing pauses
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.read)
        self.text.textChanged.connect(self.timer.start)
        self.read()

    def drawing(self) -> bool:
        """Whether the drawing tab is the one in front."""
        return self.canvas is not None and self.tabs.currentWidget() is self.canvas

    def take(self, text: str = "", drawing: bytes = b""):
        """Fill the editor from pasted text or from a drawing copied in ChemDraw, and read it at once."""
        self.tabs.setCurrentIndex(self.tabs.count() - 1)   # the typing tab
        if drawing:
            try:
                text = drawing_smiles(drawing) or text
            except ValueError as error:   # includes the reader's own BridgeError
                self.say(str(error), problem=True)
                return
        self.text.setPlainText(text)
        self.timer.stop()
        self.read()

    def take_drawing(self, molfile: str):
        """The canvas changed."""
        self.molfile = molfile
        if self.drawing():
            self.read()

    def take_named(self, compound: dict, role: str = ""):
        """A compound was picked in the search: it is added with the others picked there."""
        from .name_search import molblock
        from .structure_bank import formula
        if all(compound["smiles"] != structure["text"] for structure in self.named):
            drawn = molblock(compound["smiles"])
            self.named.append({"text": compound["smiles"], "name": compound["name"], "molblock": drawn, "formula": formula(drawn)})
        self.read()

    def drop_named(self, smiles: str):
        self.named = [structure for structure in self.named if structure["text"] != smiles]
        self.read()

    def paste(self):
        text, drawing = clipboard_structure(QApplication.clipboard().mimeData())
        if not text and not drawing:
            self.say("The clipboard holds no structure. Copy it in ChemDraw, or copy SMILES, then paste again.", problem=True)
            return
        self.take(text, drawing)

    def say(self, sentence: str, problem: bool = False):
        self.message.setText(sentence)
        set_role(self.message, "warning" if problem else "muted")
        self.message.setVisible(bool(sentence))

    def read(self):
        """Read the tab in front and, for typed text, draw what it holds; Add is enabled only when all of it can be read."""
        front = self.tabs.currentWidget()
        try:
            self.structures = (read_drawn(self.molfile) if self.drawing() else list(self.named) if front is self.by_name
                               else read_structures(self.text.toPlainText()))
            count = len(self.structures)
            self.say("" if count < 2 else f"{count} structures will be added.")
        except ValueError as error:
            self.structures = []
            self.say(str(error), problem=True)
        if not self.drawing():
            body = QWidget()
            column = QVBoxLayout(body)
            column.setSpacing(4)
            for structure in self.structures:
                column.addWidget(MoleculeView(structure["molblock"]))
                caption = QLabel(structure["name"] or structure["formula"])
                if front is self.by_name:   # one picked by name can be taken out again
                    caption.setText(f'{structure["name"]} &nbsp; <a href="{structure["text"]}">Remove</a>')
                    caption.linkActivated.connect(self.drop_named)
                caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
                set_role(caption, "caption")
                column.addWidget(caption)
            column.addStretch()
            area = self.chosen if front is self.by_name else self.preview
            old = area.takeWidget()   # a Remove link in it may be handling the click that led here
            if old is not None:
                old.hide()
                old.deleteLater()
            area.setWidget(body)
        self.name.setEnabled(len(self.structures) < 2)
        self.add_button.setEnabled(bool(self.structures))
        self.add_button.setText("Add" if len(self.structures) < 2 else f"Add {len(self.structures)} structures")

    def accept(self):
        self.timer.stop()
        self.read()
        if not self.structures:
            return
        typed = self.name.text().strip() if len(self.structures) == 1 else ""
        try:
            for structure in self.structures:
                self.added.append(self.session.add_structure(
                    structure["text"], typed or structure["name"] or structure["formula"], origin="drawn"))
        except ValueError as error:
            self.say(str(error), problem=True)
            return
        self.session.select_structure(self.added[-1])
        super().accept()

    def done(self, result):
        if self.canvas is not None:
            self.canvas.shut()
        super().done(result)


def with_named(kind: str, smiles: str, named) -> str:
    """The canvas's text with the compounds picked by name put in: ``named`` is ``[(compound, role)]``.

    In a reaction (or on an empty canvas) each goes to its role's part of the reaction SMILES. Structures drawn
    without an arrow have no roles, so the picked compounds join them without one: one structure per line, as the
    scheme's reader takes separate structures (it reads a dotted SMILES as one species, which a salt is).
    """
    if smiles and kind != "reaction":
        from rdkit import Chem
        whole = Chem.MolFromSmiles(smiles)
        apart = whole is not None and not any(atom.GetFormalCharge() for atom in whole.GetAtoms())
        return "\n".join([*(smiles.split(".") if apart else [smiles]), *(compound["smiles"] for compound, _ in named)])
    if not named:
        return smiles
    smiles = smiles.partition(" ")[0]   # an extension after the SMILES numbers its parts, and would no longer fit
    parts = (smiles.split(">") + ["", "", ""])[:3]
    for place, (role, _) in enumerate(SCHEME_ROLES):
        parts[place] = ".".join(part for part in (parts[place], *(compound["smiles"] for compound, given in named if given == role)) if part)
    return ">".join(parts)


class SchemeEditor(QDialog):
    """Draw one reaction: structures and an arrow, with what stands over the arrow. Needs no experiment."""

    def __init__(self, parent=None, current: str = ""):
        super().__init__(parent)
        self.text = ""    # the scheme as a reaction SMILES, "" while nothing is drawn or picked
        self.kind = ""    # "reaction" when the canvas holds an arrow, else "structures"
        self.drawn = ""   # the canvas alone, as SMILES
        self.named = []   # the compounds picked by name, each with its role
        self.setWindowTitle("Draw the reaction scheme")
        self.resize(940, 720)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        hint = QLabel("Draw the starting materials, an arrow and the products. What you draw over the arrow is read as a "
                      "reagent. A common solvent or reagent can be added by name instead of drawing it. To label an "
                      "atom with 15N, double-click the atom and type 15 under Isotope (atomic mass).")
        hint.setWordWrap(True)
        set_role(hint, "muted")
        layout.addWidget(hint)
        self.search = NameSearch(SCHEME_ROLES)
        self.search.picked.connect(self.take_named)
        layout.addWidget(self.search)
        self.chosen = QLabel()   # the compounds picked by name, each with its role and a link to take it out
        self.chosen.setWordWrap(True)
        self.chosen.setAccessibleName("Compounds added by name")
        self.chosen.linkActivated.connect(self.drop_named)
        self.chosen.hide()
        layout.addWidget(self.chosen)
        self.canvas = DrawingCanvas("scheme", opening=current)
        self.canvas.drawn.connect(self.take_drawing)
        layout.addWidget(self.canvas, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        set_role(self.message, "warning")
        self.message.hide()
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = set_role(QPushButton("Cancel"), "ghost")
        cancel.clicked.connect(self.reject)
        self.use_button = set_role(QPushButton("Use this scheme"), "primary")
        self.use_button.setDefault(True)
        self.use_button.setEnabled(False)
        self.use_button.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.use_button)
        layout.addLayout(buttons)
        if current:   # the scheme it opens with stands until the canvas reports it
            self.take_drawing("reaction:" + current)

    def take_drawing(self, report: str):
        """The canvas changed: ``report`` is "reaction:" or "structures:" and the SMILES of what is drawn."""
        kind, _, smiles = report.partition(":")
        self.kind, self.drawn = kind, smiles.strip()
        self.update_scheme()

    def take_named(self, compound: dict, role: str):
        """A compound was picked in the search with its place in the scheme."""
        self.named = [(held, given) for held, given in self.named if held["smiles"] != compound["smiles"]] + [(compound, role)]
        self.update_scheme()

    def drop_named(self, smiles: str):
        self.named = [(held, given) for held, given in self.named if held["smiles"] != smiles]
        self.update_scheme()

    def update_scheme(self):
        """The scheme is the canvas and the compounds picked by name together."""
        self.text = with_named(self.kind, self.drawn, self.named)
        self.use_button.setEnabled(bool(self.text))
        said = dict(SCHEME_ROLES)
        self.chosen.setText("Added by name: " + "; ".join(
            f'{compound["name"]}, {said[role].lower()} (<a href="{compound["smiles"]}">remove</a>)' for compound, role in self.named))
        self.chosen.setVisible(bool(self.named))
        self.message.setText("" if self.kind == "reaction" or not self.drawn else
                             "No arrow is drawn yet: without one the structures are added with no roles.")
        self.message.setVisible(bool(self.message.text()))

    def done(self, result):
        self.canvas.shut()
        super().done(result)


def draw_scheme(parent=None, current: str = "") -> str:
    """Let the chemist draw a reaction and return it as text that ``adapters.scheme_files.scheme_from_text`` reads
    (a reaction SMILES, reactants>over the arrow>products); "" when it was cancelled, left empty, or drawing is not
    possible on this computer (``can_draw``). ``current``: the scheme drawn so far, as such a SMILES, which the canvas
    opens with, for editing."""
    if not can_draw():
        return ""
    editor = SchemeEditor(parent, current)
    return editor.text if editor.exec() == QDialog.DialogCode.Accepted else ""
