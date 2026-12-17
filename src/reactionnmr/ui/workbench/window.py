"""The app's window: the start screen, and the workbench of the experiment that is open.

``Workbench`` is the window. It opens and closes the session of one experiment at a time and shows either the start
screen or that experiment's ``Bench``: under the buttons that analyze and show the report, the timepoint bar, and
under it the panels the chemist can drag, resize, close and bring back from their switches (``PANELS``). The
structures are on the left and the others in a stack on their right: a panel that opens goes on top of the stack,
and the page of panels scrolls when they need more height than the window has. The layout is kept per user and
"Reset panel layout" brings back the start. Each piece is another module of this package and
takes the session as its only argument; a piece whose module is missing shows as a labelled placeholder, which the
packaged check reports.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
from string import Template
import threading
import traceback

from PySide6.QtCore import (QElapsedTimer, QEasingCurve, QEvent, QEventLoop, QObject, QPoint, QPropertyAnimation, QRect,
                            QPointF, QSettings, QSize, QTimer, Qt, Signal)
from PySide6.QtGui import QActionGroup, QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QApplication, QDialog, QDockWidget,
                               QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox,
                               QFrame, QPushButton, QScrollArea, QSizePolicy, QStackedLayout, QStackedWidget, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from ... import APP_NAME
from ...result_text import counted
from .. import collection, theme
from ..theme import GAP, GAP_LARGE, GAP_SMALL, GUTTER, PAD, Callout, Elided, apply_theme, set_role, shortcut_words
from . import options, release, runs
from .peak_table import focus_settled
from .throbber import Throbber

FADE_MS = theme.FADE_MS     # the throbber's hand-over to the bank
# The panels, by name: the title on the panel and in the View menu, and what it is, for the tooltips.
PANELS = {"structures": ("Structures", "the structure bank"),
          "spectra": ("Spectra", "the NMR spectra of the timepoint"),
          "lcms": ("Chromatography", "the chromatography or mass-spec run of the timepoint (LC-MS, UPLC, HPLC, GC-MS, MS)"),
          # the brief written overview and the next experiments together in one panel, with the mass balance; the
          # compounds themselves, with their amounts, are the structures' cards
          "overview": ("Overview", "what happened in this reaction, the mass balance, what is still open and the "
                                   "experiments that would settle it"),
          # questions open in a pane of the main window, one tab per question; it can be opened, and a question
          # asked in it, without a peak selected
          "ask": ("Ask the LLM", "questions about this experiment and their answers, one tab each"),
          # which peaks the app picked, with their integrals, splitting and couplings, and the chemist's
          "peaks": ("Peaks", "the peaks of the selected spectrum, the app's and yours"),
          # the reaction scheme in a panel of its own, with a box in plain view for the chemist's notes
          "scheme": ("Reaction scheme", "the reaction scheme, its conditions and your notes")}
LAYOUT_KEY = "panel_layout"     # the chemist's own layout of the stack's panels, in the user's settings
STRUCTURES_KEY = "structures_layout"    # and of the structures beside them: open, closed or out of the window
TOOLBAR_WORDS = {}              # a panel's word in the small toolbar, where it differs from its title
LAYOUT_VERSION = 9              # raised when the panels or the start change, so a layout saved before is dropped once
OPEN_AT_START = ("structures", "spectra")   # the panels open when a reaction's page opens; the others from the toolbar
BAND_ORDER = ("scheme", "overview")   # the band panels, in the order they are given height
_AREA = Qt.DockWidgetArea
# Where each panel may dock, its home first: where it goes back to from a window of its own. No panel docks along
# the top: the window's upper corners would belong to the top, so a drop near the upper left would take the whole
# width, and the structures could not be put back on the left. The structures dock only on the left, so closed
# and opened again they come back there.
AREAS = {"structures": (_AREA.LeftDockWidgetArea,),
         "spectra": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea),
         "lcms": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea),
         "peaks": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea),
         "ask": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea),
         "overview": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea),
         "scheme": (_AREA.RightDockWidgetArea, _AREA.LeftDockWidgetArea, _AREA.BottomDockWidgetArea)}
STACK_AREA = _AREA.RightDockWidgetArea      # the stack beside the structures, where a panel opens (``Bench._opened``)
NOTES_SAVE_MS = 800             # the pause in typing after which the scheme's notes are saved
NO_SCHEME_WARNING = ("No reaction scheme: an analysis looks only for solvents, common impurities and the structures you "
                     "add, not for the reaction's products or side products. Add the scheme in the Reaction scheme panel.")
DONE_OPACITY = .6               # a mode's button once its results are current: slightly grayed, still clickable
# When an experiment already analyzed gains spectra, the buttons go back to full color under the names for the new
# information (``NAMES_NEW``); the continuing itself is the runs' own.
NAMES = {"analyse": "Quick analysis", "detailed": "Full analysis"}
NAMES_NEW = {"analyse": "Brief analysis of new information", "detailed": "Full analysis of new information"}
ICONS = {"analyse": "bolt", "detailed": "zoom"}   # beside each name, in the button's white: a lightning bolt, a magnifying glass
ICON_SIZE = 16                  # px: the buttons' icons, no taller than their words
BAND_SHARE = .4                 # the most of the panels' height the band panels grow to by themselves, together
ASK_SHARE = .45                 # the most of the panels' height the pane "Ask the LLM" takes when a question opens
STRUCTURES_LEAST = 400         # px: the least height of the structures panel's contents (the line, the scheme's switch and the bank)
# px: the least height of any panel's contents, the least the spectra can be read at (``VIEWERS_LEAST``). With every
# panel open the others were squeezed to their title bars (95 to 177 px) and the window grew to 1334 px, past a
# laptop's screen; at this height each can be used, and a stack that needs more than the window has scrolls.
PANEL_LEAST = 300
CLOSE_SIZE = 28                 # px: the banner's round close button
BANNER_KEY = "banner_folded"    # the user's last choice: the line above the bank folded to its first line, or open
BANNER_SHARE = .4              # opened, the line grows to at most this share of the structures panel, then scrolls
BANNER_LINES = 3               # before any choice, a text longer than this many lines starts folded
FLOAT_LEAST, FLOAT_MOST =QSize(560, 360), QSize(1200, 800)     # a panel dragged out of the window starts in between
# Each panel is a card, its title bar on top, with the gray page between the cards as their border, so that it is
# clear how the screen is organized. Out of the window, the card sits in a rim of the page's color.
PANEL_STYLE = Template("""
QWidget#panels-page, QMainWindow, QDockWidget { background: $surface; }
QWidget#panel-title {
    background: $bg; border: 1px solid $panel_rule; border-bottom: none;
    border-top-left-radius: ${radius}px; border-top-right-radius: ${radius}px;
}
QWidget#panel-title QLabel { color: $ink; $semibold }
QFrame#panel-card {
    background: $bg; border: 1px solid $panel_rule; border-top: none;
    border-bottom-left-radius: ${radius}px; border-bottom-right-radius: ${radius}px;
}
QFrame#panel-card QWidget[role="panel"], QFrame#panel-card QWidget[role="bar"],
QFrame#panel-card QWidget[role="workspace"] { background: $bg; }
QToolButton#panel-button { background: transparent; border: none; border-radius: 6px; padding: 3px; }
QToolButton#panel-button:hover { background: $hover; }
QToolButton#panel-button:pressed { background: $press; }
QTabBar::tab { padding: 3px 10px; margin: 0px 2px 2px 2px; }
QTabWidget > QToolButton { padding: 1px 10px; margin: 0px; }
QMainWindow::separator { background: transparent; width: 8px; height: 8px; }
QMainWindow::separator:hover { background: $press; }
""")
PANEL_BUTTON = 22               # px: a panel's title-bar buttons, round their 16 px icons
FLASK_WHERE = "What happened, the mass balance and what to run next: the Overview switch above."
ROUTE_TIP = "Whether Quick analysis also asks a model for compounds that are not on the list"
# The hover is informative and makes the difference clear: its first
# line says it against Full analysis's (``detailed_view.TIP``)
QUICK_TIP = ("Quick analysis — typically about 40 cents (with an API key) and 2 to 3 minutes a sample: the app screens the listed and proposed structures "
             "against your spectra.\n"
             "1. Lists what could be there: the scheme's compounds, the structures you drew, side products the app "
             "proposes and common impurities of the solvent.\n"
             "2. Predicts each structure's ¹H, ¹³C and 2D spectra and compares them with your spectra and the LC-MS run.\n"
             "3. Gives each a word (Found, Likely, Possibly or Not found) and an amount from the ¹H integrals.\n"
             "4. With API key or Copy and paste chosen beside Full analysis, a model then reads the result, judges the "
             "undecided compounds and may propose ones not on the list.\n"
             "It judges structures, not signals: Full analysis, beside it, has a model work through every signal itself.")
ROUTE_WORDS = {"key": "API key", "paste": "Copy and paste"}   # the route on its button
CLEAR_QUESTION = ("Clear the analysis and start again?\n\n"
                  "Goes: the results and amounts, the story and the advice on what to run next, the structures the app or "
                  "a model suggested that you did not keep, and the consultations and full analyses with their questions "
                  "and answers.\n\n"
                  "Stays: the spectra and LC-MS runs with your phasing, referencing, picks, integrals and assignments, the "
                  "reaction scheme, the structures you drew, imported or kept, the timepoints and the sample type.\n\n"
                  "Options > Undo clear brings it back until the next analysis.")
# Asked once before the first analysis of a reaction drawn without a product: the product may be left blank, and
# the question says what drawing one helps with and makes sure the blank is meant. What it says a
# product changes is what the code does with one: the checklist lists it with its isomers, what the reagents do to it
# and what the step that makes it releases; the candidate pool builds from it too; the story says whether the
# intended product is found; the amounts are relative to it when it is found. On five textbook reactions, analyzed
# with and without their product drawn, the checklist had 0 to 5 more structures with it, the
# candidate pool 45 to 85 % more, and in four of the five the product was listed even when not drawn, as a side
# product of the starting materials.
NO_PRODUCT_QUESTION = (
    "The reaction scheme has no product. You can analyze without one: the starting materials, the reagents and the "
    "side products the app's rules make from them are still listed and compared with the spectra.\n\n"
    "A drawn product helps: the app also lists the product, its isomers and what the reagents do to it, proposes more "
    "structures for signals and masses nothing explains, says whether the intended product is found, and measures the "
    "amounts relative to it.")
NO_PRODUCT_KEY = "analyze_without_product"     # the experiment's setting: the chemist chose to analyze without one
COST_SETTLE_MS = 1000   # the cost estimate waits this long after the experiment's last change
STILL_SETTLE_MS = 150   # the panels' contents come back this long after the window's or a separator's last move
LET_GO_STEP_MS = 16     # and one step a frame: a panel laid out, then painted, then the next
BAND_QUIET_MS, BAND_HOLD_MS =250, 800  # the band is held still while an analysis's results arrive (_hold_band)
REPORT_PATIENCE_MS = 1500 # the longest "Print report" keeps the spectra up while the report is laid out
OPEN_PATIENCE_MS = 15000  # the longest the opening page waits for a busy piece before showing the workbench
# The least room the frame gives the viewers, whatever they ask for themselves: their tool rows wrap below about
# 760 px and then need 300 px of height for a plot that can be read (a wrapping row tells a layout the height of one
# row only).
VIEWERS_LEAST = (640, 300)
# What opening an experiment imports, imported on a thread while the start screen waits: it took the longest stall of
# opening the example from 1.2-1.4 s to 0.7-0.9 s (three interleaved pairs). None of them makes a font,
# picture or widget when imported, which is what may only happen on the window's thread. The last: the Full analysis
# button reads it as the workbench first shows, and its import (0.39 s) froze the first frame of every opening by 0.3
# to 0.7 s (stall samples of opening copies of real experiments).
PIECE_MODULES = ("session", "timepoint_bar", "nmr_viewer", "lc_viewer", "structure_bank", "scheme_strip", "next_steps",
                 "detailed_view")
# What the pieces import inside functions on the way to the first view, imported on the same thread after them: the
# opening read scipy.signal for 0.8-1.0 s and the 2D map reader for 0.3 s on the window's thread (cProfile of the open
# step, cluster node).
DEFERRED_MODULES = ("scipy.signal", "reactionnmr.multispectral")
# Set while no thread is importing them. Another thread's first import of the same package meeting it half done can
# fail, and a package whose import failed leaves the submodules it had finished in sys.modules: scipy imported again
# then lacks its `_lib` attribute for the rest of the process (test_multiplets in a split suite run; pyqtgraph the same
# way before). So nothing imports pieces or opens a session until these imports are finished.
PIECES_IMPORTED = threading.Event()
PIECES_IMPORTED.set()
PIECES_PATIENCE_S = 60   # the longest a caller waits; past it, it imports for itself as before


def _import_pieces():
    try:
        for name in [f"{__package__}.{name}" for name in PIECE_MODULES] + list(DEFERRED_MODULES):
            try:
                importlib.import_module(name)
            except Exception:       # the window's own import, when it comes, shows what is wrong
                return
    finally:
        PIECES_IMPORTED.set()


def _module(name):
    """A piece's module, or None while it is not written."""
    if threading.current_thread().name != "import pieces":
        PIECES_IMPORTED.wait(PIECES_PATIENCE_S)
    name = f"{__package__}.{name}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return None


def _piece(module, name):
    """A piece's class, or None while its module is not written."""
    module = _module(module)
    return module and getattr(module, name)


def _slot(module, name, title, text, *arguments):
    piece = _piece(module, name)
    if piece is not None:
        return piece(*arguments)
    label = QLabel(f"<b>{title}</b><br>{text}")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setWordWrap(True)
    label.setMinimumSize(220, 120)      # room for its lines; a wrapping label asks a layout for less than they need
    return set_role(label, "placeholder")


class _Later(QWidget):
    """What a closed panel holds until it is first shown: its piece is built then (``build`` returns it). Building the
    chromatography viewer, the peaks and the overview at every opening held the window 0.3-1 s each on a large crude,
    for panels that start closed. Shown in any way (its switch, a selected
    run, a saved layout, back from out of the window), a widget gets its show event once it is on screen."""

    def __init__(self, build):
        super().__init__()
        self._build = build
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

    def built(self):
        """Build the piece now, if it is not yet."""
        if self._build is not None:
            build, self._build = self._build, None
            piece = build()
            self.layout().addWidget(piece)
            piece.show()     # added to a widget on screen, a child shows only when told

    def showEvent(self, event):
        self.built()
        super().showEvent(event)


def _let_paint():
    """Between the pieces an opening experiment builds: what is on screen (the opening page's throbber) is painted, no
    input is taken. The pieces were built in one frame, 0.9-1.4 s on a large crude."""
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)


def _user_settings():
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


def system_animations_off():
    return theme.system_animations_off()


class _Estimates(QObject):
    """What an analysis with the key would cost, worked out in a process of its own (``runner.estimate``) that a
    worker thread waits on. The last answer is kept for the experiment's revision and this computer's record of
    calls, as ``consult.analysis_estimate`` keeps it, so an unchanged experiment starts no process. The answer comes
    back to the window's thread as ``ready(folder, estimate)``; a window closed meanwhile is no longer connected, and
    one showing another experiment ignores it by its folder."""
    ready = Signal(str, object)

    def __init__(self):
        super().__init__()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="cost-estimate")
        self._kept = (None, None)   # (folder, revision, ledger size), its estimate

    def request(self, folder):
        def work():
            try:
                from ...consult import ledger
                from ...store import Store
                from .runner import estimate as worked_out
                if not (Path(folder) / "analysis.sqlite").is_file():   # Store would make the folder
                    raise FileNotFoundError(folder)
                try:
                    size = ledger().stat().st_size
                except OSError:
                    size = 0
                with Store(folder) as store:
                    key = (str(folder), store.revision, size)
                if self._kept[0] != key:
                    self._kept = (key, worked_out(folder))
                estimate = dict(self._kept[1]) if self._kept[1] else None
            except Exception:       # e.g. FileNotFoundError for an experiment that is gone (it makes nothing then):
                                    # no amount is shown rather than a wrong one; the click still asks past the limit
                estimate = None
            self.ready.emit(folder, estimate)
        self._pool.submit(work)


_estimates = None


def estimates():
    global _estimates
    if _estimates is None:
        _estimates = _Estimates()
    return _estimates


def _chevron(down):
    """A 16 px chevron pointing down (the text is open) or right (folded), in the text colour."""
    ratio = QApplication.instance().devicePixelRatio() if QApplication.instance() else 1.
    picture = QPixmap(round(16 * ratio), round(16 * ratio))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(theme.COLORS["text"]), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin))
    points = ((4, 6), (8, 10), (12, 6)) if down else ((6, 4), (10, 8), (6, 12))
    painter.drawPolyline([QPointF(x, y) for x, y in points])
    painter.end()
    return QIcon(picture)


DETAILED_TELL_MS = 5000     # how often the line above the bank reads where a running Full analysis is
RUNNING_LINE = "Full analysis running"   # as ``detailed_view.DetailedDialog.standing`` starts its first line
SHOW_PROGRESS = "Show progress"


class Banner(Callout):
    """The line above the bank, with a close button in its corner; ``closed`` says the chemist closed it.

    What an analysis ended with can run to a dozen lines (counts, suggestions, both consultation answers), which
    pushed the structures far down, so it can be folded. A text of more than one line
    gets a chevron: folded, only its first line shows (the counts). Folded or open is the user's last choice
    (``BANNER_KEY``), kept for later analyses; before any choice, a text longer than BANNER_LINES lines starts folded.
    The fold changes the height at once, never in steps, so the panels are laid out once."""
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.whole = ""     # the full text; the label shows its first line while folded
        self.fold = self._corner_button("", "Show less", self.toggle)
        self.fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.fold.setIconSize(QSize(16, 16))
        self.fold.setStyleSheet("padding: 0px;")     # the ghost role's padding left 8 px of the 28 for the icon
        self.close_button = self._corner_button("×", "Close this line", self.dismiss)
        self.close_button.setAccessibleName("Close")
        margins = self.layout().contentsMargins()     # the words keep clear of the buttons
        margins.setRight(margins.right() + 2 * CLOSE_SIZE)
        self.layout().setContentsMargins(margins)
        # Opened, all of the text shows: the line grows to it, up to BANNER_SHARE of the structures panel, and scrolls
        # beyond that, so the structures stay in reach (a dozen lines were cut at the panel's height before).
        self.layout().removeWidget(self.label)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        self.scroll.setWidget(self.label)
        self.layout().addWidget(self.scroll)
        self.action = set_role(QPushButton(), "link")   # one thing to do about the line ("Show progress"): ``set_action``
        self.action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action.setStyleSheet("padding: 0px;")     # under the words' left edge, not a button's width in
        self.action.clicked.connect(lambda: self._act and self._act())
        self.action.hide()
        self._act = None
        self.layout().addWidget(self.action, 0, Qt.AlignmentFlag.AlignLeft)
        self.room = None    # the height of the column it stands in; set by that column as it is laid out

    def _keep_lines(self):
        """As high as its lines at the width it has (at least ``least_lines``), and no higher than BANNER_SHARE of
        the column it stands in; the rest scrolls."""
        margins = self.layout().contentsMargins()
        width = max(1, self.width() - margins.left() - margins.right())
        lines = self.label.heightForWidth(width)
        if self.least_lines > 1:
            probe = QLabel("<br>".join(["Ag"] * self.least_lines))
            probe.setFont(self.label.font())
            probe.setWordWrap(True)
            lines = max(lines, probe.heightForWidth(width))
        most = int(self.room * BANNER_SHARE) - margins.top() - margins.bottom() if self.room else lines
        action = 0 if self.action.isHidden() else self.layout().spacing() + self.action.sizeHint().height()
        self.setFixedHeight(margins.top() + margins.bottom() + max(min(lines, most), self.label.fontMetrics().height()) + action)

    def set_room(self, height):
        if height != self.room:
            self.room = height
            self._keep_lines()

    def _corner_button(self, words, tip, action):
        button = set_role(QToolButton(self), "ghost")
        button.setText(words)
        button.setFixedSize(CLOSE_SIZE, CLOSE_SIZE)
        button.setToolTip(tip)
        button.clicked.connect(action)
        return button

    def text(self):
        return self.whole

    def setText(self, text):
        self.whole = text
        self.action.hide()      # a new text has nothing to do about it until ``set_action`` says so
        self._show()

    def set_action(self, words, action):
        """Under the text, a link that does one thing about it."""
        self.action.setText(words)
        self._act = action
        self.action.show()
        self._keep_lines()

    def folds(self):
        """Whether there is more than the first line to show."""
        return "\n" in self.whole.strip()

    def folded(self):
        if not self.folds():
            return False
        chosen = _user_settings().value(BANNER_KEY)
        if chosen is None:      # no choice yet: a long text starts folded
            width = self.label.width() if self.label.width() > 50 else self.parentWidget().minimumSizeHint().width() - 3 * CLOSE_SIZE
            lines = self.label.fontMetrics().boundingRect(0, 0, width, 100000, Qt.TextFlag.TextWordWrap, self.whole).height()
            return lines > BANNER_LINES * self.label.fontMetrics().lineSpacing()
        return chosen in (True, "true")

    def toggle(self):
        """Fold or open the text, and keep the choice for later analyses."""
        _user_settings().setValue(BANNER_KEY, not self.folded())
        self._show()

    def _show(self):
        folded = self.folded()
        Callout.setText(self, self.whole.strip().split("\n")[0] if folded else self.whole)
        self.fold.setVisible(self.folds())
        self.fold.setIcon(_chevron(down=not folded))      # drawn: the arrow glyphs and the style's arrow came out a speck
        self.fold.setToolTip("Show all of it" if folded else "Show only the first line")
        self.fold.setAccessibleName(self.fold.toolTip())

    def dismiss(self):
        self.hide()
        self.closed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        top, right = theme.GAP_SMALL, self.width() - theme.GAP_SMALL
        self.close_button.move(right - CLOSE_SIZE, top)
        self.fold.move(right - 2 * CLOSE_SIZE, top)


class _Column(QWidget):
    """The line above the bank and the bank: tells the line the height it stands in, so that it can be no more than
    a share of it (a resize of the column itself, not an event filter, which on a widget being destroyed corrupted
    the heap once)."""

    def __init__(self, banner):
        super().__init__()
        self.banner = banner

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.banner.set_room(event.size().height())


class _Still(QWidget):
    """A picture of ``widgets`` (a panel's content, or the whole page), shown in their place while the panels move
    (Bench._hold_still). They are hidden meanwhile, so they are neither laid out nor painted at each step: one picture
    is drawn instead. Hidden, they keep their size limits and stretch in the layout (``retainSizeWhenHidden``), so a
    separator or the window stops where it would have; room gained beyond the picture is the window's colour until
    they come back (``remove``), laid out once at the final size."""

    def __init__(self, holder, widgets, hide=True):
        super().__init__(holder)
        place = widgets[0].geometry()
        for widget in widgets[1:]:
            place = place.united(widget.geometry())
        # Not hidden (``hide`` False), they are laid out at each step but not painted: Qt paints nothing under an
        # opaque widget. Hiding the whole page and showing it again took 35 ms and 20-80 ms at each end of a resize.
        self.holder, self.widgets = holder, widgets if hide else []
        self.picture = self._picture(holder, place)
        self.margins = (place.left(), place.top(), holder.width() - place.right() - 1,
                        holder.height() - place.bottom() - 1)
        self.policies = [widget.sizePolicy() for widget in self.widgets]
        focus = QApplication.focusWidget()
        self.focus = focus if focus is not None and any(widget.isAncestorOf(focus) for widget in self.widgets) else None
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAttribute(Qt.WidgetAttribute.WA_StaticContents)   # grown, it paints only the strip it gained
        self.setAutoFillBackground(True)
        self.setGeometry(place)
        holder.installEventFilter(self)
        self.show()
        for widget, policy in zip(self.widgets, self.policies):
            kept = QSizePolicy(policy)
            kept.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(kept)
            widget.hide()

    @staticmethod
    def _picture(holder, place):
        """What the window last showed of ``place`` in ``holder``: a copy out of the window's own backing store (about
        2 ms; reading the screen took 10-130 ms), or the holder drawn again where there is none, or where the window
        does not show all of ``place`` (a panel partly scrolled out of the page's view)."""
        store = holder.window().backingStore()
        image = store.paintDevice() if store is not None else None
        if isinstance(image, QImage) and not image.isNull() and holder.visibleRegion().boundingRect().contains(place):
            ratio = image.devicePixelRatio() or 1
            corner = holder.mapTo(holder.window(), place.topLeft())
            area = QRect(round(corner.x() * ratio), round(corner.y() * ratio), round(place.width() * ratio),
                         round(place.height() * ratio))
            if image.rect().contains(area):
                picture = image.copy(area)
                picture.setDevicePixelRatio(ratio)
                return picture
        return holder.grab(place).toImage()

    def eventFilter(self, watched, event):
        if watched is self.holder and event.type() == QEvent.Type.Resize:
            left, top, right, bottom = self.margins
            self.setGeometry(self.holder.rect().adjusted(left, top, -right, -bottom))
        return False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(event.rect(), self.palette().window())
        painter.drawImage(0, 0, self.picture)
        painter.end()

    def uncover(self):
        """The widgets shown again under the picture: laid out at the size they have now, not yet painted (the
        picture is opaque), so their layout and their paint fall in two frames."""
        for widget, policy in zip(self.widgets, self.policies):
            widget.show()
            widget.setSizePolicy(policy)
        self.widgets = []

    def remove(self):
        """The widgets back in their place, laid out at the size they have now."""
        self.holder.removeEventFilter(self)
        self.uncover()
        self.hide()
        if self.focus is not None:
            self.focus.setFocus()
        self.deleteLater()


class _Scroller(QScrollArea):
    """The page of panels, scrolling up and down when the panels stacked beside the structures need more height than
    the window has. Each panel
    keeps its least height (``PANEL_LEAST``) and the page grows under the window's edge, where before the window
    itself grew past the screen. The wheel scrolls the page wherever what is under the pointer leaves the wheel
    alone (a panel's title bar, the gap between two panels); a plot still zooms and a list still scrolls itself. The
    window is never lower than its tallest panel needs, nor narrower than the panels with the scroll bar beside them."""

    def __init__(self, panels):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # the keys stay with the piece that had them
        self.setWidget(panels)

    def focusNextPrevChild(self, next):
        """The page follows the keys when Tab takes them to a panel out of view, as a scroll area does. It stays where
        it is when they move on because what had them was hidden (a panel closed, or the panels' contents while
        pictures stand in for them, ``_Still``): a window resized with the page scrolled down threw it back up."""
        had = QApplication.focusWidget()
        if had is None or had.isVisible():
            return super().focusNextPrevChild(next)
        value = self.verticalScrollBar().value()
        moved = super().focusNextPrevChild(next)
        self.verticalScrollBar().setValue(value)
        return moved

    def minimumSizeHint(self):
        least = self.widget().minimumSizeHint()
        tallest = max((dock.minimumSizeHint().height() for dock in self.widget().findChildren(QDockWidget)
                       if not dock.isHidden() and not dock.isFloating()), default=0)
        return QSize(least.width() + self.verticalScrollBar().sizeHint().width(), min(least.height(), tallest))


class _Panel(QDockWidget):
    """A panel. Closed while out of the window, it goes back to its place in the window when it opens again. It is
    put back once shown, as its title bar's button does: put back while hidden, Qt left it out of the layout with its
    window's size and place, over the other panels."""

    def __init__(self, title, parent, areas):
        super().__init__(title, parent)
        self._back_in = False
        self.areas = areas      # where it may dock, its home first (``AREAS``)
        allowed = areas[0]
        for area in areas[1:]:
            allowed |= area
        self.setAllowedAreas(allowed)
        self.visibilityChanged.connect(self._shown)
        self.topLevelChanged.connect(self._docked)

    def _docked(self, floating):
        """Back in the window: into the place it left, if that is one of its areas, else at its home. From the second
        time a panel came back, Qt kept it at its window's size and place, out of the layout and over the
        other panels, until the window laid itself out again with the panel stacked elsewhere (the Structures
        above the spectra); and the place it left could be one it may no longer take (a layout an earlier version
        saved had the structures along the top)."""
        window = self.parentWidget()
        if floating or window is None:
            return
        window.restoreDockWidget(self)
        if window.dockWidgetArea(self) not in self.areas:
            window.addDockWidget(self.areas[0], self)

    def closeEvent(self, event):
        super().closeEvent(event)
        self._back_in = event.isAccepted() and self.isFloating()

    def _shown(self, visible):
        if visible and self._back_in:
            self._back_in = False
            self.setFloating(False)


class _TitleBar(QWidget):
    """A panel's title bar: its name, the button that moves it into a window of its own and, on that window, back
    (the same button, its arrow pointing the other way), and its close button. Qt's own bar gives a panel out of the window the system's frame instead, which
    has only a close button. Presses on the name pass to the panel, which is dragged by them as by its own bar."""

    def __init__(self, dock):
        super().__init__(dock)
        from .nmr_icons import line_icon
        self.setObjectName("panel-title")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.dock, self.icons = dock, {floating: line_icon("pop in" if floating else "pop out") for floating in (False, True)}
        row = QHBoxLayout(self)
        row.setContentsMargins(GAP_LARGE, GAP_SMALL, GAP_SMALL, 2)
        row.setSpacing(2)
        row.addWidget(Elided(dock.windowTitle()), 1)
        self.move_button = self._button(lambda: dock.setFloating(not dock.isFloating()))
        self.close_button = self._button(dock.close)
        self.close_button.setIcon(line_icon("close"))
        self.close_button.setToolTip(f"Close {dock.windowTitle()}; its button at the top right brings it back")
        row.addWidget(self.move_button)
        row.addWidget(self.close_button)
        dock.topLevelChanged.connect(self._placed)
        self._placed(dock.isFloating())

    def _button(self, pressed):
        button = QToolButton(self)
        button.setObjectName("panel-button")
        button.setFixedSize(PANEL_BUTTON, PANEL_BUTTON)
        button.setIconSize(QSize(16, 16))
        button.setAutoRaise(True)       # its icon darkens under the pointer
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(pressed)
        return button

    def _placed(self, floating):
        title = self.dock.windowTitle()
        self.move_button.setIcon(self.icons[floating])
        self.move_button.setToolTip(f"Put {title} back in the window" if floating
                                    else f"Move {title} into a window of its own")


class Bench(QWidget):
    """The workbench of one experiment."""
    start_requested = Signal()
    open_requested = Signal(str)     # another experiment's folder, chosen in the menu of earlier experiments

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session, self.running, self.report_view, self._listed, self._route = session, False, None, set(), None
        self._clicked = False    # start_analysis is answering a click on Quick analysis
        self._ask_question = False   # that click's analysis, by copy and paste, opens the question when it ends
        self._report_clock = None   # running while the report is laid out before it is shown
        self._stated = False      # whether the line above the bank says the next step (not what an analysis ended with)
        self._closed = None       # the next step the chemist closed the line on, while it is the same
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header_bar = self._header()
        layout.addWidget(self.header_bar)
        self.body = QStackedWidget()
        layout.addWidget(self.body, 1)

        self.timepoints = _slot("timepoint_bar", "TimepointBar", "Timepoints",
                                "Starting material, reaction, after workup: one for each sample", session)
        _let_paint()
        self.nmr = _slot("nmr_viewer", "NMRViewer", "NMR viewer",
                         "The spectra of the timepoint: zoom, stack, pick and assign", session)
        _let_paint()
        self.lc = self.peak_table = self.next_steps = self.flask = None   # built once their panels are first shown (_Later)
        self.bank = _slot("structure_bank", "StructureBank", "Structure bank",
                          "The structures of this experiment: draw, assign, and see what the analysis suggests", session)
        _let_paint()
        if hasattr(self.timepoints, "exports_dropped"):
            self.timepoints.exports_dropped.connect(self.open_exported)
        if hasattr(self.nmr, "question_shown"):   # a question about peaks opens in the pane "Ask the LLM"
            self.nmr.question_shown.connect(self.show_question)

        # The page of the spectra: the timepoints and the panel switches across the top, the panels under them. The
        # timepoint chosen sets what every panel shows, so it is no panel itself and stays in view.
        self.work = QWidget()
        page = QVBoxLayout(self.work)
        page.setContentsMargins(GUTTER, 0, PAD, GAP_LARGE)      # the window's margins (nothing cut off at the left)
        page.setSpacing(GAP)
        top = QHBoxLayout()
        top.setSpacing(GAP)
        top.addWidget(self.timepoints, 1)
        page.addLayout(top)
        # Two main windows inside the page, only to hold the panels (a main window is what docks to). ``frame`` has the
        # structures on its left and, as its middle, the page that scrolls; ``panels`` is that page, with every other
        # panel. So the structures stay in view while the stack beside them scrolls: in one main window they were as
        # high as the whole stack, and their cards scrolled away from the spectrum being read.
        self.frame, self.panels = QMainWindow(), QMainWindow()
        for holder in (self.frame, self.panels):
            holder.setWindowFlags(Qt.WindowType.Widget)
            # No tabs: a tab row over each panel's own title bar duplicated the top left
            # labels; there is one title bar per panel, each open panel in a place of its own.
            holder.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowNestedDocks)
        for corner in (Qt.Corner.BottomLeftCorner, Qt.Corner.BottomRightCorner):
            self.panels.setCorner(corner, Qt.DockWidgetArea.BottomDockWidgetArea)   # a band runs under the whole stack
        empty = QWidget()       # the panels take all the room: the middle a main window must have is kept empty
        empty.hide()
        self.panels.setCentralWidget(empty)
        self.work.setObjectName("panels-page")
        # its background opaque (styled), so the report laid out under it does not show through
        self.work.setStyleSheet(PANEL_STYLE.substitute(theme.COLORS, radius=theme.RADIUS, semibold=theme.SEMIBOLD))
        page.addWidget(self.frame, 1)   # each holder in place before the panels are made: each is styled once, where it stays
        self.scroll = _Scroller(self.panels)
        self.frame.setCentralWidget(self.scroll)
        self.body.addWidget(self.work)

        self.docks = {}
        self._stills = {}     # dock -> the picture shown over its content while the panels move (_hold_still)
        self._separator_held = False
        self._settle = QTimer(self, singleShot=True, interval=STILL_SETTLE_MS, timeout=self._let_go)
        self.frame.installEventFilter(self)
        self.panels.installEventFilter(self)
        self.installEventFilter(self)
        self.tabs = {}        # the band's pieces by panel name: "overview"
        self._band_sized = {}       # the height each band panel was last given here; another is the chemist's own
        self._raised = False        # whether the panel for the experiment's data was opened on the first show
        # The bank says it can be 221 px high, but its rows of result buttons need more than that once they wrap: a
        # strut keeps the panel at least STRUCTURES_LEAST high.
        side = QWidget()
        held = QHBoxLayout(side)
        held.setContentsMargins(0, 0, 0, 0)
        held.addStrut(STRUCTURES_LEAST)
        held.addWidget(self._side())
        self._dock("structures", side).visibilityChanged.connect(self._structures_shown)
        self._structures_closed = False     # closed since they were last fitted (``_structures_shown``)
        # Struts raise the least size and never lower what the viewer asks for itself (a least size set on this
        # holder would replace the viewer's larger one).
        viewer = QWidget()
        across = QVBoxLayout(viewer)
        across.setContentsMargins(0, 0, 0, 0)
        across.addStrut(VIEWERS_LEAST[0])
        held = QHBoxLayout()
        held.addStrut(VIEWERS_LEAST[1])
        held.addWidget(self.nmr)
        across.addLayout(held)
        self._dock("spectra", viewer)
        self._later = {"lcms": _Later(self._build_lc), "peaks": _Later(self._build_peaks)}
        self._dock("lcms", self._later["lcms"])
        self._dock("peaks", self._later["peaks"])
        self.questions = QTabWidget()   # each question about peaks a tab, the newest in front; closed with its own Close
        self.questions.setTabsClosable(True)
        self.questions.setDocumentMode(True)
        self.questions.tabCloseRequested.connect(lambda index: self.questions.widget(index).close())
        new = self.new_question_button = set_role(QToolButton(), "ghost")
        new.setText("New question")
        new.setToolTip("Ask about this experiment without choosing a signal")
        new.clicked.connect(lambda: self.new_question())
        self.questions.setCornerWidget(new, Qt.Corner.TopRightCorner)
        self._dock("ask", self.questions)
        # a question asked anywhere about this experiment (a compound's card, an experiment, the summary) opens here
        widgets = _module("consult_widgets")
        if hasattr(widgets, "relay"):
            widgets.relay().asked.connect(self._question_requested)
            widgets.relay().opened.connect(self._question_opened)
        self.docks["ask"].visibilityChanged.connect(lambda shown: shown and not self.questions.count() and self.new_question())
        _let_paint()
        self._band()
        _let_paint()
        self.panel_buttons = {}
        for name, dock in self.docks.items():      # the small toolbar: one switch for each panel, as in the View menu
            button = set_role(QToolButton(), "tab")
            button.setDefaultAction(dock.toggleViewAction())
            if name in TOOLBAR_WORDS:   # a shorter word in the toolbar, whose row it shares with the timepoints
                dock.toggleViewAction().setIconText(TOOLBAR_WORDS[name])
            top.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
            self.panel_buttons[name] = button
        self.default_layout()
        self.restore_layout()
        for name, later in self._later.items():
            if not self.docks[name].isHidden():     # open in the layout the chemist left: built now, read with the rest
                later.built()

        session.progress.connect(self.throbber.show_stage)
        session.finished.connect(self._finished)
        session.failed.connect(self._failed)
        # the search for structures after an Analyze with Claude ends after its result: what it says joins the result's lines
        session.proposed.connect(self._proposed)
        session.spectrum_selected.connect(self._follow)
        session.changed.connect(self._changed)
        self._band_quiet = QTimer(self, singleShot=True, interval=BAND_QUIET_MS)
        self._band_quiet.timeout.connect(self._release_band)
        session.changed.connect(self._band_change)
        session.finished.connect(self._ask_cost)
        self._cost = None           # the latest estimate of an analysis with the key, for this experiment
        self._cost_soon = QTimer(self, singleShot=True, interval=COST_SETTLE_MS)
        self._cost_soon.timeout.connect(self._ask_cost_now)
        estimates().ready.connect(self._take_cost)
        self._show_state()
        imported = session.import_note()   # once, on the first opening after an import
        if imported:
            self.notice.setText(imported)
            set_role(self.notice, "note").show()
            self._stated = False
        if runs.registry().active(session, runs.DETAILED):   # back to a detailed analysis that is going: its window
            self._detailed_view()                                # lists its compounds and has them compared when it ends
        if runs.registry().active(session, runs.ANALYZE):   # the chemist came back to an experiment being analyzed
            self._set_running(True)
            queued = next(run for run in runs.registry().active(session, runs.ANALYZE))
            if queued.state == "queued":
                self.throbber.show_stage(queued.line)

    def _header(self):
        header = set_role(QWidget(), "header")
        row = QHBoxLayout(header)
        row.setContentsMargins(GUTTER - 10, GAP_LARGE, PAD, GAP_LARGE)     # the first button's own padding is 10
        row.setSpacing(GAP)
        menu = _piece("experiments_menu", "ExperimentsMenu")
        if menu is None:
            self.experiments_menu = QMenu(self)
            self.experiments_menu.addAction("Earlier experiments appear here").setEnabled(False)
        else:
            self.experiments_menu = menu(self)
            self.experiments_menu.open_requested.connect(self.open_requested)
            self.experiments_menu.set_current(str(self.session.path))
        self.experiments_menu.addSeparator()
        self.experiments_menu.addAction("Start screen", self.start_requested.emit)
        # The analyses of every experiment, going or ended unseen, as a line of this menu that opens
        # their list: the blinking number itself is in the button of the analysis that runs here, and on the start screen.
        self.analyses = self.experiments_menu.addAction("", self.open_runs)
        self.runs_panel = None
        runs.registry().changed.connect(self._show_runs)
        self._show_runs()
        # Back to the start screen: first in the header, where a back arrow is looked for, with the key browsers use.
        from .nmr_icons import line_icon
        keys = QKeySequence("Alt+Left")
        self.back = set_role(QToolButton(), "ghost")
        self.back.setIcon(line_icon("back", "ink"))
        self.back.setIconSize(QSize(20, 20))
        self.back.setText("Start screen")
        self.back.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.back.setToolTip(f"Back to the start screen ({keys.toString(QKeySequence.SequenceFormat.NativeText)})")
        self.back.setShortcut(keys)
        self.back.clicked.connect(self.start_requested.emit)
        row.addWidget(self.back)
        self.experiments = self._menu_button("Experiments", self.experiments_menu)
        self.experiments.setToolTip("Open an earlier experiment or start a new one")
        row.addWidget(self.experiments)
        # The name takes the room the buttons leave and is shortened when there is little, so no button loses its words.
        self.title = set_role(Elided(self.session.name), "sectionTitle")
        self.title.setMinimumWidth(60)
        row.addWidget(self.title, 1)
        # the buttons for the two analyses are the same color and shape
        self.analyse = set_role(QPushButton(NAMES["analyse"]), "primary")
        self.analyse.setToolTip(QUICK_TIP)
        self.analyse.clicked.connect(self._quick_clicked)
        # What the sample is (crude, pure compound, column fraction, isolation mixture), chosen where Analyze is
        # clicked.
        sample = _piece("sample_type", "SampleTypeButton")
        self.sample_type = sample(self.session) if sample else None
        if self.sample_type is not None:
            row.addWidget(self.sample_type)
        row.addWidget(self.analyse)
        # The Full analysis: the model works through the spectra and runs themselves and writes a report; it needs a
        # stored key, and says so when there is none. Beside the Quick analysis, so the two ways to analyze sit
        # together; the order of the row is also the order Tab goes through it.
        self.detailed = set_role(QPushButton(NAMES["detailed"]), "primary")
        self.counts = {}   # the number of analyses going, in the button of each kind while this experiment's own runs
        for name, button, kind in (("analyse", self.analyse, runs.ANALYZE), ("detailed", self.detailed, runs.DETAILED)):
            button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
            self.counts[name] = runs.CountMark(button, kind, self.session, line_icon(ICONS[name], "grey_0"))
        self.detailed.clicked.connect(self.open_detailed)
        self.detailed_dialog = None
        # while a Full analysis runs, the line above the bank says so (``_tell_detailed``); closed by the chemist, it stays closed
        self._detailed_clock, self._detailed_closed = QTimer(self, interval=DETAILED_TELL_MS), False
        self._detailed_clock.timeout.connect(self._tell_detailed)
        self.detailed.hide()   # shown once the piece and a route are known (_show_detailed)
        row.addWidget(self.detailed)
        # What an analysis does about the consultation, as a control that says it and a menu that changes it.
        self.route = set_role(QToolButton(), "ghost")
        self.route.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.route.setToolTip(ROUTE_TIP)
        self.routes = {}
        row.addWidget(self.route)
        self.consult = set_role(QPushButton("Consult"), "ghost")
        self.consult.setToolTip("Copy a question about this experiment for an assistant of your choice and paste its "
                                "reply back")
        self.consult.clicked.connect(self.open_consult)
        row.addWidget(self.consult)
        self.report = set_role(QPushButton("Print report"), "ghost")
        self.report.setToolTip("The structures with their assignments, results, evidence and ratios, ready to print ("
                               + shortcut_words(QKeySequence.StandardKey.Print) + ")")
        self.report.clicked.connect(self.toggle_report)
        QShortcut(QKeySequence.StandardKey.Print, self, lambda: self.report.isEnabled() and self.toggle_report())
        row.addWidget(self.report)
        self.options = QMenu(self)
        self.reduce_motion = self.options.addAction("Reduce motion")
        self.reduce_motion.setCheckable(True)
        self.reduce_motion.setChecked(bool(self.session.setting("reduced_motion", False)))
        theme.set_reduced_motion(self.reduce_motion.isChecked())      # every piece reads it from the theme
        self.reduce_motion.toggled.connect(self._set_reduced_motion)
        self.options.addSeparator()
        # Clears the analysis, so that the chemist can start again: in this menu, not in the
        # row, so a slip of the mouse beside Analyze clears nothing; it asks first and can be undone until the next analysis.
        self.clear = self.options.addAction("Clear the analysis…", self.clear_analysis)
        self.undo_clear = self.options.addAction("Undo clear", self.undo_clear_analysis)
        self.options.aboutToShow.connect(self._offer_clear)
        self.options.addSeparator()
        # What no piece shows; each waits while an analysis runs, since each reads or changes what the analysis uses.
        self.when_idle = [
            self.options.addAction("Observed masses…", lambda: options.observed_masses(self, self.session)),
            self.options.addAction("Residual-solvent peak…", lambda: options.solvent_peak(self, self.session)),
            self.options.addAction("Setup diagnostics…", lambda: options.diagnostics(self, self.session))]
        self.options.addSeparator()
        # The panels open and close from their switches beside the timepoints, and no View menu repeats the
        # switches; their reset is here.
        self.options.addAction("Reset panel layout", self.reset_layout).setToolTip(
            "Put the panels back as they start: the structures and the spectra open, the others closed in their places")
        self.options.addSeparator()
        self.options.addAction(f"About {APP_NAME}…", lambda: release.show_about(self, self.session))
        self.options.addAction("Interactive tour…", self._start_tour)
        self.options.addAction("User guide…", lambda: release.open_user_guide(self))    # also on the start screen
        self.options.addAction("Acknowledgements…", self.show_acknowledgements)    # also on the start screen
        row.addWidget(self._menu_button("Options", self.options))
        return header

    def _show_runs(self):
        said = runs.registry().words()
        self.analyses.setVisible(bool(said))
        self.analyses.setText(f"{said}…" if said else "")

    def open_runs(self):
        """The list of every experiment's analyses, under the Experiments button."""
        if self.runs_panel is None:
            self.runs_panel = runs.RunsPanel(self)
        self.runs_panel.open_under(self.experiments, right=False)

    def _start_tour(self):
        top = self.window()
        if hasattr(top, "start_tour"):
            top.start_tour()

    def show_acknowledgements(self):
        """The models, data and software the app stands on (a non-modal dialog; it may stay open beside the work)."""
        from .acknowledgements import show_acknowledgements
        return show_acknowledgements(self)

    def _menu_button(self, text, menu):
        button = set_role(QToolButton(), "ghost")
        button.setText(text)
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        return button

    def _side(self):
        """The structure bank under its line, with the throbber laid over them while the experiment is analyzed."""
        side = set_role(QWidget(), "panel")
        cell = QGridLayout(side)
        cell.setContentsMargins(0, 0, 0, 0)
        self.notice = Banner()
        self.bank_column = _Column(self.notice)
        column = QVBoxLayout(self.bank_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP)
        # To leave the top of the window to the panels, the line is one slim line, shown only
        # when it has something to say.
        margins = self.notice.layout().contentsMargins()
        self.notice.layout().setContentsMargins(GAP_LARGE, 6, margins.right() - margins.left() + GAP_LARGE, 6)
        self.notice.hide()
        self.notice.closed.connect(self._banner_closed)
        column.addWidget(self.notice)
        column.addWidget(self.bank, 1)
        cell.addWidget(self.bank_column, 0, 0)

        self.cover = set_role(QWidget(), "panel")
        centred = QVBoxLayout(self.cover)
        centred.setContentsMargins(GUTTER, GUTTER, GUTTER, GUTTER)
        centred.setSpacing(PAD)
        centred.addStretch(1)
        self.throbber = Throbber()
        self.throbber.setMaximumWidth(360)
        self.throbber.setMinimumWidth(240)
        centred.addWidget(self.throbber, 0, Qt.AlignmentFlag.AlignHCenter)     # in the middle of a wide side too
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.cancel_analysis)
        centred.addWidget(self.cancel, 0, Qt.AlignmentFlag.AlignHCenter)
        centred.addStretch(2)
        self.cover.hide()
        cell.addWidget(self.cover, 0, 0)
        self._veil = QGraphicsOpacityEffect(self.cover)      # switched on only while the throbber fades away
        self._veil.setEnabled(False)
        self.cover.setGraphicsEffect(self._veil)
        self._fade = QPropertyAnimation(self._veil, b"opacity", self)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fade.finished.connect(self._faded)
        return side

    def _scheme_panel(self):
        """The reaction scheme as a panel of its own, not a part of another: the ways to change it as
        buttons in view, the scheme with its amounts and words, its conditions, and, in plain view, a box
        for the chemist's notes, saved with the experiment and sent to the LLM with the scheme."""
        holder = set_role(QWidget(), "panel")
        column = QVBoxLayout(holder)
        column.setContentsMargins(GAP_SMALL, GAP_SMALL, GAP_SMALL, GAP_SMALL)
        column.setSpacing(GAP)
        edits = QHBoxLayout()
        edits.setSpacing(GAP_SMALL)
        for words, tip, call in (("Edit scheme and conditions…", "The scheme, its conditions and amounts as text, one line each",
                                  self.edit_scheme),
                                 ("Draw…", "Draw the starting materials, an arrow and the products", self.draw_scheme),
                                 ("From a picture…", "Read the scheme from a picture or a notebook photo", self.open_scheme_picture)):
            button = set_role(QPushButton(words), "ghost")
            button.setToolTip(tip)
            button.clicked.connect(call)
            edits.addWidget(button)
        edits.addStretch(1)
        column.addLayout(edits)
        strip = _piece("scheme_strip", "SchemeStrip")
        self.scheme = strip(self.session) if strip else None
        if self.scheme is not None:
            column.addWidget(self.scheme)
        self.conditions = set_role(QLabel(), "caption")
        self.conditions.setWordWrap(True)
        self.conditions.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column.addWidget(self.conditions)
        column.addWidget(set_role(QLabel("Notes"), "cardTitle"))
        from PySide6.QtWidgets import QPlainTextEdit
        self.notes = QPlainTextEdit(self.session.notes() if hasattr(self.session, "notes") else "")
        self.notes.setPlaceholderText("What you saw or did: a color change, gas, a precipitate, how it was worked up. "
                                      "Saved with the experiment and sent to the LLM with the scheme.")
        self.notes.setMinimumHeight(64)
        self.notes.setMaximumHeight(140)
        self._notes_soon = QTimer(self, singleShot=True, interval=NOTES_SAVE_MS, timeout=self._save_notes)
        self.notes.textChanged.connect(self._notes_soon.start)
        column.addWidget(self.notes)
        self.session.changed.connect(self._show_conditions)
        self._show_conditions()
        return holder

    def _save_notes(self):
        if hasattr(self.session, "set_notes"):
            self.session.set_notes(self.notes.toPlainText())

    def _show_conditions(self, kind="structures"):
        if kind not in ("structures", "settings", "results"):
            return
        store = getattr(self.session, "store", None)
        reaction = (store.list("reaction") or [{}])[-1] if hasattr(store, "list") else {}
        conditions = (reaction.get("conditions") or "").strip()
        self.conditions.setText(f"Conditions: {conditions}" if conditions else
                                "No conditions are listed: Edit scheme and conditions adds them (solvent, temperature, time, amounts).")

    def scheme_text(self) -> str:
        """The experiment's scheme as a scheme.txt says it (``batch.read_scheme``), for the chemist to change."""
        reaction = (self.session.store.list("reaction") or [{}])[-1]
        lines = [f"name: {self.session.name}", f"conditions: {reaction.get('conditions') or ''}"]
        words = {"reactant": "starting material", "reagent": "reagent", "solvent": "solvent", "product": "product"}
        for item in self.session.structures():
            if item.get("listed", True) and item.get("role") in words and item["origin"].split("; ")[0] == "scheme":
                lines += [f"# {item['name']}", f"{words[item['role']]}: {item['smiles']}"]
        return "\n".join(lines) + "\n"

    def edit_scheme(self):
        """The scheme and its conditions as text, one line each (``starting material: benzaldehyde``; a name, a CAS
        number or SMILES); Save takes it as a scheme.txt is taken."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Edit the reaction")
        dialog.resize(620, 460)
        layout = QVBoxLayout(dialog)
        layout.addWidget(Callout("One line each: \"name: ...\", \"conditions: DMF, 80 °C, 2 h, 0.2 mmol\", and one per "
                                 "compound, \"starting material: ...\", \"reagent: ...\", \"catalyst: ...\", \"solvent: ...\", "
                                 "\"product: ...\" (a name, a CAS number or SMILES). Lines starting with # are notes.", "note"))
        from PySide6.QtWidgets import QPlainTextEdit
        field = QPlainTextEdit(self.scheme_text())
        layout.addWidget(field, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = set_role(QPushButton("Cancel"), "secondary")
        cancel.clicked.connect(dialog.reject)
        save = set_role(QPushButton("Save"), "primary")
        save.clicked.connect(dialog.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and field.toPlainText().strip():
            self._scheme_read(field.toPlainText())

    def draw_scheme(self):
        from . import structure_editor
        scheme = self.session.scheme() or {}
        # the canvas opens with the scheme drawn: solvents over the arrow with the reagents, as a scheme is drawn
        current = ">".join(".".join(part) for part in (scheme.get("reactants") or [], (scheme.get("reagents") or []) + (scheme.get("solvents") or []),
                                                        scheme.get("products") or []))
        text = structure_editor.draw_scheme(self, current if scheme.get("reactants") else "")
        if text.strip():   # its conditions kept; the compounds keep their names (``batch.name_listed`` only fills app-given ones)
            reaction = (self.session.store.list("reaction") or [{}])[-1]
            self._scheme_read(f"name: {self.session.name}\nconditions: {reaction.get('conditions') or ''}\nreaction: {text.strip()}\n")

    # the panels

    def _dock(self, name, widget):
        """Put ``widget`` in the panel ``name``: it can be dragged to one of its sides (``AREAS``) beside another panel,
        out of the window, resized, and closed; its switch at the top right brings it back."""
        title, tip = PANELS[name]
        dock = _Panel(title, self.frame if name == "structures" else self.panels, AREAS[name])
        dock.setObjectName(f"panel-{name}")         # how the saved layout knows it
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dock.setTitleBarWidget(_TitleBar(dock))
        card = QFrame()
        card.setObjectName("panel-card")
        inside = QHBoxLayout(card)
        inside.setContentsMargins(GAP_SMALL, 0, GAP_SMALL, GAP_SMALL)    # clear of the card's rounded corners
        inside.addStrut(PANEL_LEAST)    # a strut, which never lowers what the piece asks for itself
        inside.addWidget(widget)
        dock.setWidget(card)
        action = dock.toggleViewAction()
        action.setToolTip(f"Show or hide {tip}")
        # its switch: Qt's own slot has shown or closed the panel by now; ``show_panel`` is the other way to open one
        action.triggered.connect(lambda checked, name=name: checked and self._opened(name))
        dock.topLevelChanged.connect(lambda floating, dock=dock: floating and self._float_size(dock))
        dock.dockLocationChanged.connect(lambda _area, name=name: self._moved(name))
        dock.visibilityChanged.connect(lambda shown, name=name: shown and self._moved(name))   # opened: its piece's height
        self.docks[name] = dock
        return dock

    def _band(self):
        """The band's pieces, each its panel: "Reaction scheme" (the reaction as the report draws it, its conditions
        and the chemist's notes) and "Overview" (what happened, the mass balance and the experiments that would settle
        what is open). A piece that is not built gets no panel; a piece with nothing to show yet (it hides itself)
        leaves a line saying so."""
        scheme = self._scheme_panel()
        if scheme is not None:
            self._dock("scheme", self._band_holder("scheme", scheme, ""))
        self._later["overview"] = _Later(self._build_overview)
        self._dock("overview", self._later["overview"])

    def _band_holder(self, name, piece, empty, parent=None):
        """What a band panel holds: ``piece`` scrolling, and under it the line ``empty`` while the piece hides itself.

        ``parent`` is what the holder goes into, when that is there already. Each part is put into the one above it
        before it takes its own: under the program's style sheet Qt styles a whole subtree anew each time its top gets
        another parent, and putting the scroll area with the piece into the holder, and the holder into its panel,
        was 0.9 s of the 2 s the Overview's first showing held the window on a large crude."""
        holder = QWidget(parent)   # what the panel holds, so the piece's own hiding is left to the piece
        inside = QVBoxLayout(holder)
        inside.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()   # in a low place it scrolls rather than lay its parts over each other
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inside.addWidget(scroll)
        scroll.setWidget(piece)
        if hasattr(piece, "refresh"):
            piece.refresh()     # setWidget shows it; the piece hides itself again before an analysis
        waiting = set_role(QLabel(empty), "caption")
        waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inside.addWidget(waiting)
        waiting.setVisible(piece.isHidden())        # only once it has a parent: before, it would be a window
        piece.installEventFilter(self)
        holder.installEventFilter(self)
        self.tabs[name] = (waiting, piece)
        return holder

    def _build_lc(self):
        self.lc = _slot("lc_viewer", "LCViewer", "Chromatography viewer",
                        "The chromatogram of the timepoint with its mass and UV spectra", self.session)
        if hasattr(self.lc, "question_shown"):
            self.lc.question_shown.connect(self.show_question)
        return self.lc

    def _build_peaks(self):
        self.peak_table = _slot("peak_table", "PeakTable", "Peaks", "The peaks of the selected spectrum", self.session)
        return self.peak_table

    def _build_overview(self):
        self.next_steps = _slot("next_steps", "NextSteps", "Overview", "What happened, the mass balance, and what to run next",
                                self.session)
        self.flask = getattr(self.next_steps, "flask", None)
        if hasattr(self.flask, "report_wanted"):
            self.flask.report_wanted.connect(self.open_detailed)   # "Read the whole Analysis"
        return self._band_holder("overview", self.next_steps, "Nothing is analyzed yet: the overview follows an analysis.",
                                 self._later["overview"])

    def built(self, name):
        """Build the closed panel ``name``'s piece now (the smoke test checks every piece is in the bundle)."""
        self._later[name].built()

    def default_layout(self):
        """Structures on the left and the spectra on their right. Only these two are open at the start;
        the others open on top of the stack on the right, from
        their switches at the top right or when the app has something to show in them (``_opened``)."""
        docks = self.docks
        for dock in docks.values():
            dock.parentWidget().removeDockWidget(dock)
            dock.setFloating(False)
        for name in ("structures", "spectra", "lcms", "peaks", "ask", "overview", "scheme"):
            if name in docks:
                docks[name].parentWidget().addDockWidget(docks[name].areas[0], docks[name])
        for name, dock in docks.items():
            dock.setVisible(name in OPEN_AT_START)
        self._band_sized = {}
        self._sized = False
        if self.isVisible():
            QTimer.singleShot(0, self, self._first_sizes)

    def _start_sizes(self):
        """The default layout's sizes; a main window takes them only once it is laid out, so the first show sets them."""
        self._sized = True
        self.frame.layout().activate()
        self.panels.layout().activate()
        self._fit_structures()
        self._band_sized = {}

    def _fit_structures(self):
        """The structures as wide as their cards and no wider: the panel's least width, at which no word of a card or
        of the bank's top row is cut off (``StructureBank._narrowest``). The chemist can drag it wider; it opens fitted, and
        is fitted again whenever it is closed and opened."""
        dock = self.docks["structures"]
        if not dock.isHidden() and not dock.isFloating():
            self._resize_dock(dock, dock.minimumSizeHint().width(), Qt.Orientation.Horizontal)

    def _structures_shown(self, shown):
        """Closed and opened again (its X, its switch, or out of the window and back), the structures are fitted
        again; a width the chemist dragged stays otherwise: the panel is also hidden when the window is minimized or
        another page shows, but then it is not hidden itself (``isHidden``)."""
        if not shown:
            self._structures_closed = self._structures_closed or self.docks["structures"].isHidden()
        elif self._structures_closed:
            self._structures_closed = False
            QTimer.singleShot(0, self, self._fit_structures)    # once the panel is back in the layout

    def _resize_dock(self, dock, size, orientation):
        """Make ``dock`` ``size`` px wide or high, taking the room from (or giving it to) the panels across from it.

        ``resizeDocks`` with one panel only gives a wish, and a main window with no middle of its own to take up
        the difference (the stack's) shares it out in proportion (asked for 250 px, a band panel of 192 got 201; asked
        for less, it stayed). Told both sides, it is exact, less a shared place's tabs, which a second round makes up."""
        panels = dock.parentWidget()
        across = orientation == Qt.Orientation.Horizontal
        extent = (lambda widget: widget.width()) if across else (lambda widget: widget.height())
        area = panels.dockWidgetArea(dock)
        Area = Qt.DockWidgetArea
        if across:
            facing = {Area.LeftDockWidgetArea: (Area.RightDockWidgetArea,),
                      Area.RightDockWidgetArea: (Area.LeftDockWidgetArea,)}.get(area, ())
        else:
            facing = ((Area.LeftDockWidgetArea, Area.RightDockWidgetArea)
                      if area in (Area.TopDockWidgetArea, Area.BottomDockWidgetArea) else ())
        others = [other for other in self.docks.values() if other is not dock and other.parentWidget() is panels
                  and not other.isFloating() and other.isVisible() and panels.dockWidgetArea(other) in facing]
        asked = size
        for _ in range(3):
            now = extent(dock)
            if abs(now - size) <= 1:
                return
            panels.resizeDocks([dock, *others], [asked, *(extent(other) + now - asked for other in others)], orientation)
            panels.layout().activate()
            if extent(dock) == now:
                return      # held by its own least size or its neighbours'
            asked += size - extent(dock)

    def reset_layout(self):
        """Back to the layout the window starts with, for this and every later experiment."""
        self.default_layout()
        for key in (LAYOUT_KEY, STRUCTURES_KEY):
            _user_settings().remove(key)
        self._raise_for_data()

    def save_layout(self):
        """Keep where the panels are, their sizes and which are closed, for the next experiment the chemist opens."""
        settings = _user_settings()
        settings.setValue(LAYOUT_KEY, self.panels.saveState(LAYOUT_VERSION))
        settings.setValue(STRUCTURES_KEY, self.frame.saveState(LAYOUT_VERSION))

    def restore_layout(self):
        """Take the layout the chemist left; one saved by a window with other panels is dropped for the default."""
        settings = _user_settings()
        state, structures = settings.value(LAYOUT_KEY), settings.value(STRUCTURES_KEY)
        if state is not None and structures is not None:
            if self.panels.restoreState(state, LAYOUT_VERSION) and self.frame.restoreState(structures, LAYOUT_VERSION):
                self._sized = True      # the sizes are the chemist's
            else:
                self.default_layout()
        self._band_sized = {}

    def show_panel(self, name):
        """Bring the panel ``name`` into view: opened on top of the stack if it was closed (``_opened``), scrolled to
        if the page had it out of view. Every part of the app that shows a panel calls this."""
        dock = self.docks[name]
        if dock.isHidden():
            dock.show()
            self._opened(name)
        elif not dock.isFloating():
            self.scroll.ensureWidgetVisible(dock, 0, 0)

    def _opened(self, name):
        """The closed panel ``name`` was opened, by its switch or by ``show_panel``: it goes on top of the stack
        beside the structures, whatever place it was closed in and whatever opened it, pushing the others down, and
        the page scrolls up to it. Qt has no call that puts a panel first in its
        side, so it is put under the first of the stack, and that one then under it. The structures open in their
        own place beside the stack; a panel that opens out of the window stays there."""
        dock, panels = self.docks[name], self.panels
        if dock.isFloating() or dock.parentWidget() is not panels:
            return
        panels.layout().activate()      # the places of the panels as they are now, before the window's first show too
        stack = [other for other in self.docks.values() if other is not dock and other.parentWidget() is panels
                 and not other.isHidden() and not other.isFloating() and panels.dockWidgetArea(other) == STACK_AREA]
        if stack:
            first = min(stack, key=lambda other: (other.y(), other.x()))
            panels.splitDockWidget(first, dock, Qt.Orientation.Vertical)
            panels.splitDockWidget(dock, first, Qt.Orientation.Vertical)
        else:
            panels.addDockWidget(STACK_AREA, dock)
        self.scroll.verticalScrollBar().setValue(0)

    def _float_size(self, dock):
        """A panel dragged out of the window starts at a size it can be read at, not the sliver it may have had."""
        least = dock.widget().minimumSizeHint()
        wished = dock.widget().sizeHint().boundedTo(FLOAT_MOST).expandedTo(FLOAT_LEAST)
        dock.resize(wished.expandedTo(least))

    # while the panels move: pictures of their contents

    def _hold_still(self, whole=False):
        """Show each open panel's content as a picture of itself while the panels move (a separator dragged; with
        ``whole``, the window resized: then the page too, as one picture). Laying out and repainting the viewer's
        plot, the bank's cards and the page at every step took 30-50 ms a frame at 200 % scaling; a picture is one copy
        of pixels. The pieces come back once the motion settles (``_let_go``)."""
        self._settle.start()
        if not self._stills:
            for dock in self.docks.values():
                content = dock.widget()
                if dock.isFloating() or not content.isVisible() or content.width() < 2:
                    continue
                self._stills[dock] = _Still(dock, [content])
        if whole and self not in self._stills:
            self._stills[self] = _Still(self, [self.header_bar, self.body], hide=False)

    def _let_go(self):
        """The motion settled: the pieces come back, the page first, then each panel, its layout in one frame and its
        paint in the next (together they took 25-55 ms, one frame each is about half)."""
        if self._separator_held:
            self._settle.start()
            return
        if self._stills:
            key = self if self in self._stills else next(iter(self._stills))
            if self._stills[key].widgets:
                self._stills[key].uncover()
            else:
                self._stills.pop(key).remove()
            if self._stills:
                QTimer.singleShot(LET_GO_STEP_MS, self, self._let_go)
            else:
                self._fit_band()     # skipped while the pieces were pictures

    def _fit_band(self):
        """Give the band panels docked above or below the others the heights their pieces ask for, together at most
        BAND_SHARE of the panels' height (the scheme with its amounts needs more than it had).
        When their wishes do not fit, the scheme (the thing the chemist set amounts for) has its wish first and the
        flask, then the next experiments, take what is left and scroll. A height the chemist set by dragging an edge
        is theirs and counts against the budget."""
        budget = int(self.scroll.viewport().height() * BAND_SHARE)
        fitted = []
        for name in sorted(self.tabs, key=lambda name: BAND_ORDER.index(name) if name in BAND_ORDER else len(BAND_ORDER)):
            piece, dock = self.tabs[name][1], self.docks[name]
            if (dock.isFloating() or not piece.isVisible() or self.panels.dockWidgetArea(dock)
                    not in (Qt.DockWidgetArea.TopDockWidgetArea, Qt.DockWidgetArea.BottomDockWidgetArea)):
                continue
            given = self._band_sized.get(name)
            if given is not None and abs(dock.height() - given) > 2:
                budget -= dock.height()     # dragged by the chemist: theirs
                continue
            extra = dock.height() - piece.height()   # the title and the tabs of a shared place
            fitted.append((name, dock, piece, extra))
        targets = {}
        for name, dock, piece, extra in fitted:   # in BAND_ORDER: the scheme's wish first, the rest share what is left
            targets[name] = max(0, min(piece.sizeHint().height() + extra, budget))
            budget -= targets[name]
        for name, dock, piece, extra in fitted:   # first give back what is over its share, so the others can grow into it;
            # one that only asks for less keeps its height (the scheme strip fits its rows to it: it would swing for good)
            if dock.height() > targets[name] and targets[name] < piece.sizeHint().height() + extra:
                self._resize_dock(dock, max(targets[name], dock.minimumSizeHint().height()), Qt.Orientation.Vertical)
        for name, dock, piece, extra in fitted:   # then grow
            if targets[name] > dock.height():
                self._resize_dock(dock, targets[name], Qt.Orientation.Vertical)
        for name, dock, _piece, _extra in fitted:
            self._band_sized[name] = dock.height()

    def _moved(self, name):
        """A panel dragged to another place starts there at the height its piece asks for."""
        self._band_sized.pop(name, None)
        QTimer.singleShot(0, self, self._fit_band)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # The window shares a change of its size among the panels in proportion: not the chemist's doing. Once the
        # panels have their new size.
        self._band_sized = {}
        QTimer.singleShot(0, self, self._fit_band)

    def eventFilter(self, watched, event):
        """A piece of the band that hides or shows itself changes what its panel says, and one that comes to ask for
        more height than it has (the scheme once its structures and their amounts are drawn) makes its panel higher.
        Only more: a piece whose wish depends on the height it is given (the scheme strip fits its rows to it) would
        otherwise make the panel swing between two heights for good."""
        if (watched is self and event.type() == QEvent.Type.Resize and self._sized and self.isVisible()
                and event.oldSize().isValid()):
            self._hold_still(whole=True)    # here, before the page's layout resizes everything in it
            return super().eventFilter(watched, event)
        if watched is self.panels and event.type() == QEvent.Type.LayoutRequest:
            self.scroll.updateGeometry()    # a panel opened or closed: the least size of the page is another
        if watched in (self.frame, self.panels) and event.type() in (QEvent.Type.MouseButtonPress,
                                                                     QEvent.Type.MouseButtonRelease):
            # A press on a separator between panels (no widget under it) or its release. A press a panel's content
            # does not accept reaches the panels too: the spectrum's plot passes its presses on, and taking them for a
            # separator hid the plot under its picture while the button was down (the zoom band was
            # gone, a double-click no longer showed everything).
            pressed = event.type() == QEvent.Type.MouseButtonPress
            if not pressed or watched.childAt(event.position().toPoint()) is None:
                self._separator_held = pressed
                if pressed:
                    self._hold_still()
            return super().eventFilter(watched, event)
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            for waiting, piece in self.tabs.values():
                if watched is piece:
                    waiting.setVisible(piece.isHidden())
        elif (event.type() == QEvent.Type.LayoutRequest
              and any(watched is piece.parentWidget() and piece.isVisible() and piece.sizeHint().height() > piece.height()
                      for piece in [piece for _waiting, piece in self.tabs.values()] if piece is not None)):
            QTimer.singleShot(0, self, self._fit_band)
        return super().eventFilter(watched, event)

    # which viewer is in front

    def _raise_for_data(self):
        """An experiment with only an LC-MS run opens with the LC-MS panel open."""
        kinds = {experiment.get("kind") for experiment in self.session.experiments()}
        if "LC-MS" in kinds and not kinds - {"LC-MS"}:
            self.show_panel("lcms")

    def _follow(self, experiment_id):
        """A selected LC-MS run or spectrum brings its panel into view (opened again if it was closed)."""
        kind = next((experiment.get("kind") for experiment in self.session.experiments()
                     if experiment["id"] == experiment_id), None)
        self.show_panel("lcms" if kind == "LC-MS" else "spectra")

    # analyzing

    def start_analysis(self):
        if not self._product_settled() or not focus_settled(self, self.session):
            return
        widgets = _module("consult_widgets")
        self._route = widgets and (widgets.mode(), widgets.chosen())     # as it is at the click, for the sentence after
        consult = True
        if widgets and widgets.mode() == "key" and widgets.over_limit():
            # Over the monthly limit the chemist set: ask before anything is spent; a "no" analyzes without the
            # consultation. The estimate takes about half a second, so it is worked out only here, to word the question.
            consult = widgets.confirm_spend(self, widgets.analysis_estimate(self.session.store)["words"])
            if not consult:
                self._route = ("declined", "key")
        self._set_running(True)     # first: a queued analysis says it waits, over the throbber's "Starting"
        refused = runs.registry().analyse(self.session, consult)   # at once, or queued behind another experiment's
        run = runs.registry().latest(self.session, runs.ANALYZE)
        self._ask_question = bool(self._clicked and not refused and self._route and self._route[0] == "paste"
                                  and run is not None and run.state == "running")
        if refused:
            self._set_running(False)
            self.cover.hide()
            self.notice.setText(refused)
            set_role(self.notice, "warning").show()

    def _product_settled(self):
        """Whether to analyze, asked once for a scheme with starting materials and no product: "Add a product" opens
        the structure editor and gives what it adds the role of product, and stops; "Analyze without one" is kept
        with the experiment and not asked again."""
        scheme = self.session.scheme()
        if not scheme or not scheme["reactants"] or scheme["products"] or self.session.setting(NO_PRODUCT_KEY):
            return True
        box = QMessageBox(QMessageBox.Icon.Question, APP_NAME, NO_PRODUCT_QUESTION, parent=self)
        add = box.addButton("Add a product", QMessageBox.ButtonRole.AcceptRole)
        without = box.addButton("Analyze without one", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(add)
        box.exec()
        if box.clickedButton() is without:
            self.session.set_setting(NO_PRODUCT_KEY, True)
            return True
        if box.clickedButton() is add:
            from .structure_editor import StructureEditor
            editor = StructureEditor(self.session, self)
            editor.setWindowTitle("Add the product")
            if editor.exec() and editor.added:
                for added in editor.added:
                    self.session.set_structure_role(added, "product")
        return False

    def _proposed(self, lines):
        """What the search after the result says, under the result's lines. A method, not a lambda: Qt cuts a method's
        connection when this workbench is deleted, and a lambda's went on calling into the deleted line."""
        if lines:
            self.notice.setText("\n".join([self.notice.text(), *lines]))

    def cancel_analysis(self):
        self.cancel.setEnabled(False)
        self.throbber.show_stage("Stopping")
        for run in runs.registry().active(self.session, runs.ANALYZE):   # a queued one is taken out of the queue
            runs.registry().stop(run)

    def _may_analyse(self):
        """Neither an analysis nor a detailed analysis is going: the experiment both read does not change under them."""
        return not self.running and not (self.detailed_dialog is not None and self.detailed_dialog.running())

    def _offer_clear(self):
        """As the Options menu opens: clearing and its undo are offered only when there is something to clear or bring
        back and no analysis or detailed analysis is going."""
        idle = self._may_analyse()
        self.clear.setEnabled(idle and self.session.can_clear())
        self.undo_clear.setEnabled(idle and self.session.can_undo_clear())

    def clear_analysis(self):
        """Ask, then return the experiment to where it was before its first analysis (``Session.clear_analysis``)."""
        if not (self._may_analyse() and self.session.can_clear()):
            return
        if QMessageBox.question(self, APP_NAME, CLEAR_QUESTION, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.session.clear_analysis()
        self._after_clear("The analysis is cleared. Options > Undo clear brings it back until the next analysis.")

    def undo_clear_analysis(self):
        if self._may_analyse() and self.session.can_undo_clear():
            self.session.undo_clear()
            self._after_clear("The cleared analysis is back.")

    def _after_clear(self, sentence):
        """Say what happened above the bank; a cleared experiment shows its scheme under the panels, as before its first analysis."""
        self.notice.setText("\n".join(filter(None, [sentence, self._next_step()])))
        set_role(self.notice, "subject").show()
        self._stated, self._closed = False, None
        self._show_done()

    def _set_running(self, running):
        self.running = running
        self.analyse.setEnabled(self._may_analyse())
        self.report.setEnabled(not running)
        self.consult.setEnabled(not running)
        self.route.setEnabled(not running)
        self._show_detailed()
        if self.sample_type is not None:
            self.sample_type.setEnabled(not running)
        for action in self.when_idle:
            action.setEnabled(not running)
        self.bank_column.setEnabled(not running)
        if running:
            self._listed = {structure["id"] for structure in self.session.structures()}
            self._fade.stop()
            self._veil.setEnabled(False)
            self.cancel.setEnabled(True)
            self.throbber.set_still(self.reduced_motion())
            self.throbber.restart()
            self.cover.show()
            self.cover.raise_()
        self._show_done()      # the results arrive while it still runs

    def _finished(self):
        if self._detailed_going():   # the first step of a Full analysis, or an analysis beside one: nothing has finished
            self._ask_question = self._detailed_closed = False
            self._hand_over(*self._detailed_said())
            self.notice.set_action(SHOW_PROGRESS, self.open_detailed)
            self._detailed_clock.start()
            return   # and the question whether to look further waits for an analysis the chemist can act on
        structures = self.session.structures()
        states = Counter((structure.get("result") or {}).get("state") for structure in structures)
        counts = counted(states)
        suggested = sum(structure["origin"].startswith("suggested") and structure["id"] not in self._listed
                        for structure in structures)
        # From an LC-MS run alone the words are about masses, not structures: the session words that line itself.
        headline = getattr(self.session, "lcms_headline", lambda: None)()
        sentence = headline or (f"Finished: {', '.join(counts)}." if counts else "Finished: no structure was found.")
        if suggested:
            sentence += (" 1 suggested structure was added: keep it if you believe it, or dismiss it." if suggested == 1
                         else f" {suggested} suggested structures were added: keep the ones you believe, dismiss the rest.")
        flask = self.docks.get("overview")
        if flask is not None and not flask.isHidden():      # opened by the chemist: the result is shown there
            flask.raise_()
        where = [FLASK_WHERE] if flask is not None and flask.isHidden() else []     # closed: said where, not opened
        self._hand_over(sentence, "subject", [*self._consultation_sentence(), *where])
        # By copy and paste, a Quick analysis the chemist clicked opens the question to copy when it ends.
        # Not modal, so nothing waits on it; never after a queued run, a reply's analysis
        # or one started elsewhere (the runs panel, a batch).
        if self._ask_question and self.isVisible():
            QTimer.singleShot(0, self, self._open_question)
        self._ask_question = False
        ask = getattr(self.session, "tolerance_question", None)
        question = ask() if ask else None
        if question:        # once the hand-over is shown
            QTimer.singleShot(0, self, lambda: self._ask_tolerance(question))

    def _ask_tolerance(self, question):
        """The rule's question after an analysis: a spectrum was re-referenced for a solvent shift and
        compounds stay unclear; may the matching tolerance be widened? Asked once per experiment; a yes analyzes again
        with it. The tolerance is never widened without the chemist's yes."""
        if self.running:
            return
        yes = QMessageBox.question(self, APP_NAME, question["text"],
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                   QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
        self.session.answer_tolerance(yes)
        if yes:
            self.start_analysis()

    def _next_step(self):
        """What the chemist does next, as one sentence; "" when the analysis on screen is up to date."""
        if not self.session.experiments():
            return "Add the spectra: drop the sample's folder on the window."
        structures = self.session.structures()
        results = [structure["result"] for structure in structures if structure.get("result")]
        if self._no_scheme():   # spectra can be analyzed with no scheme, under a clear warning,
            # which stays until a scheme is added
            return NO_SCHEME_WARNING + ("" if results else " Click Quick analysis to see what is in the mixture.")
        if not results:
            return "Nothing is analyzed yet. Click Quick analysis to see what is in the mixture."
        if any(result.get("stale") for result in results):
            return "The structures or spectra have changed since the analysis. Analyze again to update the results."
        return ""

    def _no_scheme(self) -> bool:
        """Whether the experiment has no reaction drawn: no starting material is known."""
        scheme = self.session.scheme() if hasattr(self.session, "scheme") else None
        return not (scheme or {}).get("reactants")

    def new_question(self, about=None):
        """A new tab in the pane "Ask the LLM": free, or about a compound, an experiment or the summary. With a key it
        is a chat (``chat_view.ChatTab``); without one, the single question asked by copy and paste."""
        widgets = _module("consult_widgets")
        if widgets is None:
            return None
        chats = widgets.mode() == "key"
        self.new_question_button.setText("New chat" if chats else "New question")
        dialog = (_module("chat_view").ChatTab if chats else widgets.SignalsDialog)(self.session, self, about=about)
        self.show_question(dialog)
        return dialog

    def _question_requested(self, session, about):
        if session is self.session:
            self.new_question(about)

    def _question_opened(self, session, dialog):
        if session is self.session:
            self.show_question(dialog)

    def show_question(self, dialog):
        """A question (``consult_widgets.ask_about`` made or reused its window, or ``new_question``): shown in the panel
        "Ask Claude" as a tab, the newest in front, instead of a window of its own. Called in the turn that made the
        window, before it is ever painted as one."""
        if self.questions.indexOf(dialog) < 0:
            dialog.setWindowFlags(Qt.WindowType.Widget)
            about = getattr(dialog, "about", None)
            title = (dialog.title() if hasattr(dialog, "title") else   # a chat is named by its first message
                     (about or {}).get("name") or (about or {}).get("title") or f"Question {self.questions.count() + 1}")
            self.questions.addTab(dialog, title if len(title) <= 24 else title[:23] + "…")
            self.questions.setTabToolTip(self.questions.indexOf(dialog), (about or {}).get("title") or "")
            dialog.finished.connect(lambda _code, dialog=dialog: self._question_closed(dialog))
        dialog.show()
        self.questions.setCurrentWidget(dialog)
        self.show_panel("ask")
        typed = getattr(dialog, "typed", None)
        if typed is not None and not getattr(dialog, "reopened", False):
            # the keys go to the question, not to the spectrum a signal was right-clicked on, where letters switch
            # its tools (typing into the pane switched on Pan; a paste went to the plot)
            typed.setFocus()
        QTimer.singleShot(0, self, self._ask_height)

    def _ask_height(self):
        """The pane "Ask the LLM" opened over the spectra gets room to read the question: up to ASK_SHARE of the height
        the page shows, never less than it has."""
        dock = self.docks["ask"]
        if dock.isFloating() or not dock.isVisible():
            return
        question = self.questions.currentWidget()
        wish = (question.sizeHint().height() if question is not None else 0) + self.questions.tabBar().sizeHint().height()
        wanted = min(wish + dock.height() - self.questions.height(), int(self.scroll.viewport().height() * ASK_SHARE))
        if wanted > dock.height():
            self._resize_dock(dock, wanted, Qt.Orientation.Vertical)

    def _question_closed(self, dialog):
        index = self.questions.indexOf(dialog)
        if index >= 0:
            self.questions.removeTab(index)
            dialog.deleteLater()

    def new_information(self) -> list:
        """What was added to an experiment a model has already reviewed, since its newest review (a consultation or an
        Analysis record): ``sheet.new_information`` where the app has it, else the spectra and LC-MS runs
        stored after that review, by their names. Empty when there is no review, or nothing came after it."""
        store = getattr(self.session, "store", None)
        if not hasattr(store, "list"):   # a session without an experiment's store (a stand-in)
            return []
        from ... import sheet
        if hasattr(sheet, "new_information"):
            return list(sheet.new_information(store).get("added") or [])
        reviewed = [record.get("created_at") or "" for kind in ("consultation", "detailed-analysis") for record in store.list(kind)]
        since = max(reviewed, default="")
        return [record.get("name") or record.get("source_name") or record["id"] for kind in ("experiment", "lcms-run")
                for record in store.list(kind) if since and (record.get("created_at") or "") > since]

    def _show_done(self):
        """Each mode's button slightly grayed while its results are the experiment's current ones;
        still clickable, as a second run must stay possible. Back to
        normal after Options > Clear the analysis…, or once the results are out of date. When a reviewed experiment gains spectra or a
        run (``new_information``), both are at full colour under the names for the new information. Also whether there is
        something to clear. One function, so the words, the dimming and what Options offers to clear agree."""
        results = [row["result"] for row in self.session.structures() if row.get("result")]
        current = bool(results) and not any(result.get("stale") for result in results)
        store = getattr(self.session, "store", None)
        analysed = current and hasattr(store, "list") and _module("detailed_view") is not None and bool(store.list("detailed-analysis"))
        added = self.new_information()
        for name, button in (("analyse", self.analyse), ("detailed", self.detailed)):
            button.setText((NAMES_NEW if added else NAMES)[name])
        for button, done in ((self.analyse, current and not added), (self.detailed, analysed and not added)):
            if done and button.graphicsEffect() is None:
                effect = QGraphicsOpacityEffect(button)
                effect.setOpacity(DONE_OPACITY)
                button.setGraphicsEffect(effect)
            elif not done and button.graphicsEffect() is not None:
                button.setGraphicsEffect(None)
            button.setProperty("done", done)

    def _changed(self, kind):
        if kind in ("spectra", "timepoints", "structures", "results"):
            self._show_state()
        self._ask_cost()

    def _show_state(self):
        """Keep the line above the bank saying the next step. With nothing left to do it keeps what the last analysis
        ended with until the next change, and then goes, so that no box that only says the analysis is up to date
        takes room at the top of the window for good. A line the chemist closed
        stays closed until it would say another next step, or an analysis ends."""
        self._show_done()
        if self.running or self._detailed_going():   # a running Full analysis keeps the line
            return
        sentence = self._next_step()
        if sentence == self._closed:
            return
        self._closed = None
        if sentence:
            self.notice.setText(sentence)
            set_role(self.notice, "warning" if sentence.startswith(NO_SCHEME_WARNING) else "note").show()
            self._stated = True
        elif self._stated:
            self.notice.hide()
            self._stated = False

    def _banner_closed(self):
        """The chemist closed the line above the bank: what it would say next, unless that changes, stays unsaid."""
        self._closed = self._next_step()
        self._detailed_closed = self._detailed_going()

    def _detailed_going(self):
        """Whether a Full analysis of this experiment runs, or waits for the app's own analysis it started first."""
        return self.detailed_dialog is not None and self.detailed_dialog.running()

    def _detailed_said(self):
        """The line above the bank while a Full analysis runs, as ``_hand_over`` takes it: sentence, role, the rest."""
        first, *rest = self.detailed_dialog.standing()
        return first, "subject", rest

    def _tell_detailed(self):
        """Keep the line above the bank on the running Full analysis: where it is, and whose the rows are meanwhile. Not
        while the throbber covers the bank (``_finished`` says it then), nor once the chemist closed the line."""
        if not self._detailed_going():
            return self._detailed_clock.stop()
        self._detailed_clock.start()
        if self.running or self._detailed_closed:
            return
        first, role, rest = self._detailed_said()
        text = "\n".join([first, *self.session.remarks(), *rest])
        if text != self.notice.text() or self.notice.isHidden():
            self.notice.setText(text)
            self.notice.set_action(SHOW_PROGRESS, self.open_detailed)
            set_role(self.notice, role).show()
            self._stated, self._closed = False, None

    def _detailed_started(self):
        self._detailed_closed = False
        self._tell_detailed()

    def _detailed_ended(self):
        """A Full analysis ended, with a report or without: the line stops saying it runs (``_detailed_kept`` says more)."""
        self._detailed_clock.stop()
        if not self.running and not self._detailed_closed and self.notice.text().startswith(RUNNING_LINE):
            self.notice.setText("The Full analysis has ended.")
            self.notice.set_action("Open its window", self.open_detailed)

    def _consultation_sentence(self):
        """What to say of the consultation after an analysis that asked no model; one that did says so itself."""
        if not self._route or self._route[0] == "key":
            return []
        if self._route[0] == "declined":
            return ["The consultation was not used: it is past the monthly limit you set."]
        if self._route[1] == "key":
            return ["The consultation was not used: no API key is stored."]
        return ["The consultation is by copy and paste: Consult shows the question to copy."]

    def _failed(self, reason):
        from .runner import STOPPED
        self._ask_question = False
        self._hand_over(reason, "note" if reason == STOPPED else "warning")     # stopping on request is no caution

    def _hold_band(self):
        """Keep the band's picture still while the results of an analysis arrive, and show them in one change. They
        come in steps a few turns apart (the compounds and results, then the amounts from their own process), and the
        scheme strip drawn at each step flickered (seen at 50 ms and 33 ms on the fixture). Held from the first change
        while an analysis runs, or from its end, until the session has said nothing for BAND_QUIET_MS, at most
        BAND_HOLD_MS; a step that comes later shows as a change of its own."""
        for name in [name for name in BAND_ORDER if name in self.docks]:   # built or not: one opened while held is held
            self.docks[name].setUpdatesEnabled(False)
        self._band_clock = QElapsedTimer()
        self._band_clock.start()
        self._band_quiet.start()

    def _band_change(self, _kind=None):
        if self._band_quiet.isActive():
            if self._band_clock.elapsed() < BAND_HOLD_MS:
                self._band_quiet.start()
        elif self.session.analysing:      # compounds are listed while it runs: the first step comes before finished
            self._hold_band()

    def _release_band(self):
        for name in [name for name in BAND_ORDER if name in self.docks]:   # built or not: one opened while held is held
            self.docks[name].setUpdatesEnabled(True)

    def _hand_over(self, sentence, role, more=()):
        """From the throbber to the bank: say what happened above the bank and fade the throbber away over it.

        Under the sentence go the analysis's own remarks (a spectrum it left out, a step that failed, what the
        consultation answered) and then ``more``."""
        self.notice.setText("\n".join([sentence, *self.session.remarks(), *more]))
        set_role(self.notice, role).show()
        self._stated, self._closed = False, None
        self._set_running(False)
        if not self._band_quiet.isActive():
            self._hold_band()
        if self.reduced_motion() or not self.cover.isVisible():
            self.cover.hide()
            return
        self._veil.setOpacity(1.0)
        self._veil.setEnabled(True)
        self._fade.setDuration(FADE_MS)
        self._fade.start()

    def _faded(self):
        self.cover.hide()
        self._veil.setEnabled(False)

    def reduced_motion(self):
        return self.reduce_motion.isChecked() or system_animations_off()

    def _set_reduced_motion(self, reduced):
        theme.set_reduced_motion(reduced)
        self.session.set_setting("reduced_motion", reduced)
        self.throbber.set_still(self.reduced_motion())

    # consultation by copy and paste (with a key it runs inside the analysis; with neither there is nothing to show)

    def showEvent(self, event):
        self._show_route()
        super().showEvent(event)
        QTimer.singleShot(0, self, self._first_sizes)       # once the panels are laid out at the window's size

    def _first_sizes(self):
        if not self._sized:
            self._start_sizes()
        if not self._raised:
            self._raised = True
            # every experiment opens with the structures fitted, whatever width the saved layout left them
            self._fit_structures()
            self._raise_for_data()
        self._fit_band()

    def _show_route(self):
        """Say in the top row what an analysis will do about the consultation, and tick it in the menu."""
        widgets = _module("consult_widgets")
        self.route.setVisible(bool(widgets))
        self.consult.setVisible(bool(widgets) and widgets.mode() == "paste")
        if not widgets:
            return
        if not self.routes:
            menu, group = QMenu(self.route), QActionGroup(self)
            for route, words in widgets.CHOICES:
                action = self.routes[route] = menu.addAction(words)
                action.setCheckable(True)
                action.triggered.connect(lambda _checked=False, route=route: self.pick_route(route))
                group.addAction(action)
            menu.addSeparator()
            menu.addAction("Key and what is sent…", self.choose_route)
            # the reader of a spectrum from a screenshot or photo: with a stored key on
            # the key route, or by copy and paste
            if hasattr(widgets, "PictureDialog"):
                menu.setToolTipsVisible(True)
                self.picture_action = menu.addAction("Spectrum from a picture…",
                                                     lambda: widgets.PictureDialog(self.session, self).open())
                self.scheme_picture_action = menu.addAction("Upload scheme from image…", self.open_scheme_picture)
            self.route.setMenu(menu)
        self.routes[widgets.chosen()].setChecked(True)
        self._show_detailed()
        costs = widgets.mode() == "key" and self._cost
        # The button says the route in two words; the whole line and the cost are its tooltip
        # (so the window fits a 1280 px laptop screen).
        from ... import ai_services
        service = ai_services.current()   # another service is named after the route: "API key: Parley"
        self.route.setText(ROUTE_WORDS.get(widgets.chosen(), widgets.chosen()) + (
            f": {ai_services.PRESETS[service['provider']]['short']}" if widgets.chosen() == "key" and service["provider"] != "anthropic" else ""))
        self.route.setToolTip(widgets.route_line() + (f" · {self._cost['words']}" if costs else "") + "\n" + ROUTE_TIP
                              + (f"\n\nWhat an analysis would cost: {self._cost['basis']}" if costs else ""))
        if widgets.mode() == "key" and not self._cost:
            self._ask_cost()

    def _ask_cost(self):
        """Work out what an analysis would cost once the experiment has stopped changing for COST_SETTLE_MS, and never
        while an analysis runs (its end asks again). Every change asked at once before, and each estimate built the
        whole question: on a chemist's experiment that kept a thread picking peaks through a whole analysis and the
        window stalled."""
        self._cost_soon.start()

    def _ask_cost_now(self):
        """Start working out what an analysis would cost, when it would be spent (the key route)."""
        if self.session.analysing:
            return
        widgets = _module("consult_widgets")
        if widgets and widgets.mode() == "key":
            estimates().request(str(self.session.path))

    def _take_cost(self, folder, estimate):
        if folder != str(self.session.path) or estimate == self._cost:
            return
        self._cost = estimate
        self._show_route()

    def pick_route(self, route):
        """Take the route chosen in the menu; the key route without a stored key shows where the key goes."""
        widgets = _module("consult_widgets")
        widgets.choose(route)
        if route == "key" and not widgets.stored_key():
            self.choose_route()
        self._show_route()

    def choose_route(self):
        """Show the consultation's own setting: the routes, the key field and what is sent."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Consultation")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(GUTTER, GUTTER, GUTTER, PAD)
        layout.setSpacing(PAD)
        setting = _module("consult_widgets").ConsultSetting()
        setting.changed.connect(lambda _route: self._show_route())
        layout.addWidget(setting)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.exec()
        self._show_route()

    def _show_detailed(self):
        """Offer the detailed analysis when a key is stored, a saved report exists, or a run is going."""
        view, widgets = _module("detailed_view"), _module("consult_widgets")
        theme.show_if(self.detailed, bool(view and widgets))
        if not (view and widgets):
            return
        store = getattr(self.session, "store", None)
        has_report = hasattr(store, "list") and bool(store.list("detailed-analysis"))
        key, going = bool(widgets.stored_key()), self.detailed_dialog is not None and self.detailed_dialog.running()
        self.detailed.setEnabled(going or ((key or has_report) and not self.running))
        self.detailed.setToolTip(view.TIP if key or going or has_report else view.TIP + "\n" + view.NO_KEY_TIP)
        if self.body.currentIndex() == 0 and self._report_clock is None:   # the report page keeps Analyze off itself
            self.analyse.setEnabled(self._may_analyse())

    def _detailed_view(self):
        """The detailed analysis's window of this experiment, made once."""
        if self.detailed_dialog is None:
            self.detailed_dialog = _module("detailed_view").DetailedDialog(self.session, self)
            self.detailed_dialog.started.connect(self._show_detailed)
            self.detailed_dialog.ended.connect(self._show_detailed)
            self.detailed_dialog.started.connect(self._detailed_started)
            self.detailed_dialog.ended.connect(self._detailed_ended)
            self.detailed_dialog.kept.connect(self._detailed_kept)
            self.detailed_dialog.measuring.connect(self._detailed_measuring)
            self.detailed_dialog.print_requested.connect(self.show_full_report)
            self.session.changed.connect(self._detailed_changed)
            return True
        return False

    def _detailed_changed(self, kind):
        if kind == "results" and self.detailed_dialog is not None:
            self.detailed_dialog.refresh_report()

    def open_detailed(self):
        """Show the detailed analysis's window: what is sent and the cost before a run, its progress, or its report."""
        made = self._detailed_view()
        if not made and not self.detailed_dialog.running() and self.detailed_dialog.pages.currentIndex() == 0:
            self.detailed_dialog.show_before()   # a key stored or removed since
        self.detailed_dialog.show()
        self.detailed_dialog.raise_()
        self.detailed_dialog.activateWindow()

    def _detailed_measuring(self):
        """The Analysis was started on an experiment the app's own analysis does not cover (spectra added since) and has
        started that analysis first, with no model asked: shown here as any analysis, and the run follows it."""
        widgets = _module("consult_widgets")
        self._route = widgets and (widgets.mode(), widgets.chosen())
        self._set_running(True)

    def _detailed_kept(self, record):
        """A detailed analysis ended and its compounds are listed: the app's own comparison now judges them. No model is
        asked again for that (the run was the consultation)."""
        self.session.analysis_recorded()   # the rows and the flask take the Analysis's words and amounts
        if not self.running:
            self.notice.setText("Full analysis finished. The rows and marks below are from its report.")
            set_role(self.notice, "subject").show()
            self._stated, self._closed = False, None
        if record["added"] and not self.running and not runs.registry().analyse(self.session, consult=False, later=True,
                                                                                 button=runs.DETAILED):
            widgets = _module("consult_widgets")
            self._route = widgets and (widgets.mode(), widgets.chosen())
            self._set_running(True)

    def show_full_report(self):
        """The report page with Full details, which prints the detailed analysis with the app's own results."""
        if self.running:
            return
        if self.body.currentIndex() == 0 and self._report_clock is None:
            self.toggle_report()
        full = getattr(self.report_view, "full", None)
        if full is not None:
            full.setChecked(True)

    def _consult_kept(self, added):
        """A Copy-Paste consultation reply was applied: refresh the workbench immediately, and run the app's
        comparison on any newly added structures without re-opening the consultation dialog."""
        self.session.analysis_recorded()
        if added and not self.running and not runs.registry().analyse(self.session, consult=False, later=True):
            widgets = _module("consult_widgets")
            self._route = widgets and (widgets.mode(), widgets.chosen())
            self._set_running(True)

    def open_consult(self):
        """Show the question to copy and the box for the reply; structures taken from a reply are then analyzed."""
        dialog = _module("consult_widgets").ConsultDialog(self.session)
        dialog.suggested.connect(self._consult_kept)
        dialog.exec()

    def _open_question(self):
        """The same dialog, opened without blocking: the window, its runs and other experiments go on beside it."""
        dialog = _module("consult_widgets").ConsultDialog(self.session)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.suggested.connect(self._consult_kept)
        self._question = dialog   # kept while it is open
        dialog.show()

    def _quick_clicked(self):
        self._clicked = True
        try:
            self.start_analysis()
        finally:
            self._clicked = False

    # report

    def toggle_report(self):
        """Show the report in place of the viewers and the bank, or go back to them."""
        if self.body.currentIndex() == 0 and self._report_clock is None:
            if self.report_view is None:
                self.report_view = _slot("report_view", "ReportView", "Report",
                                         "The scheme of all structures with their assignments, results, evidence and "
                                         "ratios, ready to print", self.session)
                self.body.addWidget(self.report_view)
            # Shown under the spectra (both pages stacked, the spectra on top), so it lays itself out at its real
            # size out of sight, and brought to the front once it is laid out. Shown first and filled after, it
            # flashed empty (63 ms on the fixture); laid out while hidden, at the wrong width (141 ms); with the
            # body's painting held, the bank's area went white (33 ms). A page slower than REPORT_PATIENCE_MS shows
            # as it is.
            self.report.setText("Back to the spectra")
            self.analyse.setEnabled(False)
            self.body.layout().setStackingMode(QStackedLayout.StackingMode.StackAll)
            self.work.raise_()
            self._report_clock = QElapsedTimer()
            self._report_clock.start()
            self._show_report_when_ready()
            return
        self._report_clock = None
        self.body.setCurrentIndex(0)
        self._stack_one()
        self.report.setText("Print report")
        self.analyse.setEnabled(self._may_analyse())

    def _stack_one(self):
        """Back to one page at a time; Qt leaves the others shown when the mode changes, so they are hidden here."""
        self.body.layout().setStackingMode(QStackedLayout.StackingMode.StackOne)
        for index in range(self.body.count()):
            page = self.body.widget(index)
            if page is not self.body.currentWidget():
                page.hide()

    def _show_report_when_ready(self):
        if self._report_clock is None:          # "Back to the spectra" clicked meanwhile
            return
        busy = getattr(self.report_view, "busy", None)
        if busy and busy() and self._report_clock.elapsed() < REPORT_PATIENCE_MS:
            QTimer.singleShot(15, self, self._show_report_when_ready)
            return
        self._report_clock = None
        self.body.setCurrentWidget(self.report_view)
        self._stack_one()

    # files dropped anywhere on the workbench that no piece took itself

    def open_exported(self, archives):
        """Exported experiments dropped or chosen here: unpacked into the experiments folder, as Experiments > Open an
        exported experiment does, and the last one opened."""
        menu = _module("experiments_menu")

        def then(folder, sentence, last):
            if folder is not None and last:
                self.open_requested.emit(str(folder))
            elif folder is None and sentence:
                QMessageBox.warning(self, "Open an exported experiment", sentence)

        for index, archive in enumerate(archives):
            menu.import_exported(self, Path(archive), lambda folder, sentence, last=index == len(archives) - 1:
                                 then(folder, sentence, last))

    def take_paths(self, paths):
        take = getattr(self.timepoints, "take_paths", None) or self.session.import_paths
        take([str(path) for path in paths])

    def open_scheme_picture(self):
        """Upload scheme from image: a notebook page read by the fast model; what the chemist accepts in its check ("Is this
        correct?") is taken as a scheme.txt is."""
        dialog = _module("scheme_image").SchemeImageDialog(self.session, self)
        dialog.chosen.connect(self._scheme_read)
        dialog.open()

    def _scheme_read(self, text):
        import shutil
        import tempfile
        folder = tempfile.mkdtemp(prefix="shift-happens-page-")
        try:      # read at once by the bar, which lists it from a file of its own
            self.take_paths([_module("consult_widgets").keep_scheme_text(text, folder)])
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.take_paths(paths)


PREDICTION_BROKEN = ("Shift prediction isn't working on this computer, so results can't be checked against the spectra. "
                     "Reinstall, or report it on the project's GitHub Issues page.")
PREDICTION_CHECK_DELAY = 1500   # ms after the window opens: the start screen is painted and the pieces are importing


class _PredictionCheck(QObject):
    """Carries the start-up prediction check's answer from its thread to the window (queued: it lives in the window's
    thread). ``answered`` gets None when prediction works, otherwise the reason."""
    answered = Signal(object)

    def start(self):
        def work():
            from ...adapters import csp5
            reason = csp5.self_check()
            try:
                self.answered.emit(reason)
            except RuntimeError:    # the window closed while the check ran
                pass
        threading.Thread(target=work, name="prediction check", daemon=True).start()


class Workbench(QMainWindow):
    """The app's one window."""

    def __init__(self):
        super().__init__()
        apply_theme(QApplication.instance())
        from .release import build_commit
        threading.Thread(target=build_commit, name="build commit", daemon=True).start()   # About, an import's note
        self.session = self.bench = None
        self.setWindowTitle(APP_NAME)
        self.resize(1440, 900)
        self.pages = set_role(QStackedWidget(), "workspace")
        # Above every page: a line saying shift prediction cannot run here, shown only when the start-up check fails
        central = set_role(QWidget(), "workspace")
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.prediction_note = Callout(role="warning")
        self.prediction_note.hide()
        column.addWidget(self.prediction_note)
        from .tutorial import GuidedTour
        self.tour = GuidedTour(self)
        column.addWidget(self.tour)
        column.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.start = _slot("start_screen", "StartScreen", "Start screen",
                           "Drop data and reaction schemes here, set up the consultation, or open an earlier experiment")
        if hasattr(self.start, "open_requested"):
            self.start.open_requested.connect(self.open_experiment)
        if hasattr(self.start, "open_at_requested"):
            self.start.open_at_requested.connect(self.open_at)
            self.start.new_requested.connect(self.new_experiment)
        if hasattr(self.start, "tour_requested"):
            self.start.tour_requested.connect(self.start_tour)
        self.pages.addWidget(self.start)
        # The runs' mark on the start screen too, in its top corner.
        self.start_runs = runs.RunsButton(self.start)
        self.start.installEventFilter(self)
        runs.registry().open_requested.connect(self.open_run)
        # While an experiment opens: the throbber and "Opening <name>…", until every piece has its data.
        self.opening = set_role(QWidget(), "workspace")
        centred = QVBoxLayout(self.opening)
        centred.addStretch(1)
        centred.addWidget(theme.Lockup(40), 0, Qt.AlignmentFlag.AlignHCenter)     # the app's name over its first wait
        centred.addSpacing(theme.GUTTER)
        self.opening_throbber = Throbber()
        self.opening_throbber.setAccessibleName("The experiment is opening")
        self.opening_throbber.elapsed.hide()
        self.opening_throbber.setMaximumWidth(360)
        self.opening_throbber.setMinimumWidth(240)
        centred.addWidget(self.opening_throbber, 0, Qt.AlignmentFlag.AlignHCenter)
        centred.addStretch(2)
        self.pages.addWidget(self.opening)
        self._waiting = QTimer(self, interval=50, timeout=self._reveal_when_ready)
        self._waited = QElapsedTimer()
        # once the start screen is painted (a timer runs only when the event loop does)
        QTimer.singleShot(0, self, self._start_importing_pieces)
        self.update_note = theme.Popup(parent=self)     # "a newer version is available", once, quietly
        self.update_note.label.setOpenExternalLinks(True)
        self.update_note.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        release.relay().found.connect(self._newer_version)
        QTimer.singleShot(3000, self, release.check_in_background)     # at most once a day; off without a token
        # One small prediction through the analysis's own route, once per launch and off the window's thread: when it
        # fails, the chemist learns it now rather than from an analysis whose proposals went unchecked
        self.prediction_check = _PredictionCheck(self)
        self.prediction_check.answered.connect(self._prediction_answer)
        QTimer.singleShot(PREDICTION_CHECK_DELAY, self, self.prediction_check.start)

    def _prediction_answer(self, reason):
        if reason:
            self.prediction_note.setText(f"{PREDICTION_BROKEN}\n{reason}")
        self.prediction_note.setVisible(bool(reason))

    def _newer_version(self, found):
        if "version" not in found or not release.newer(found["version"]):
            return      # a check from About that found nothing new says so there
        text = release.update_sentence(found)
        if found.get("download"):
            text += f' <a href="{found["download"]}">Download page</a>'
        self.update_note.setText(text)
        self.update_note.adjustSize()       # in the bottom corner, clear of the start screen's title, header and ? button
        self.update_note.move(self.width() - self.update_note.width() - theme.GUTTER,
                              self.height() - self.update_note.height() - theme.GUTTER - 36)
        self.update_note.open()

    def show_fitted(self):
        """Show the window at its own size where the screen has room for it, and filling the screen where not."""
        room = self.screen().availableGeometry()
        if room.width() < self.width() + 40 or room.height() < self.height() + 60:
            self.showMaximized()
        else:
            self.show()

    def new_experiment(self, name, paths):
        """Make an experiment called ``name`` and read the dropped files into it."""
        self.open_experiment(_module("experiments_menu").new_experiment_path(name), paths)

    def open_run(self, path, kind):
        """The runs list's Open: the run's experiment, and for an Analysis its window, so Open shows something even when
        that experiment is the one already open (it did nothing there)."""
        self.open_experiment(path)
        if kind == runs.DETAILED and self.bench is not None:
            self.bench.open_detailed()

    def _start_importing_pieces(self):
        # Not once an experiment is opening (its painting runs this timer after the session's threads have started),
        # nor while another window's thread is still at it.
        if getattr(self, "_opening_began", False) or not PIECES_IMPORTED.is_set():
            return
        PIECES_IMPORTED.clear()
        threading.Thread(target=_import_pieces, name="import pieces", daemon=True).start()

    def open_experiment(self, path, paths=()):
        """Show the workbench of the experiment in ``path`` (a new folder makes a new experiment)."""
        path = Path(path).resolve()
        if self.session is not None and self.session.path.resolve() == path:
            self.pages.setCurrentWidget(self.bench)
        else:
            self._opening_began = True
            PIECES_IMPORTED.wait(PIECES_PATIENCE_S)   # before the session's threads import anything (PIECES_IMPORTED)
            from .session import Session
            # an experiment whose run went on while another was open comes back with its own session (one owner of its store)
            session = runs.registry().session_for(path) or Session(path)     # 0.16 s on the example
            self.opening_throbber.set_still(system_animations_off())
            self.opening_throbber.show_stage(f"Opening {session.name}…")
            self.pages.setCurrentWidget(self.opening)
            # Painted now, before the pieces are built: building them holds the window's thread for about a second.
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            self._read_first(session)
            self.show_session(session, reveal=False)
            self._waited.start()
            self._waiting.start()
        if paths:
            self.bench.take_paths(paths)

    @staticmethod
    def _read_first(session):
        """What the pieces read first (``Session.first_read``), read on a thread while the opening page keeps painting:
        the window's thread waits without stalling, and the pieces then find it in the session's cache. A read that
        fails leaves the pieces to read it themselves."""
        entries, done = {}, threading.Event()

        def read():
            try:
                entries.update(session.first_read()())
            except Exception:
                traceback.print_exc()
            finally:
                done.set()

        threading.Thread(target=read, name="first read", daemon=True).start()
        while not done.wait(.01):
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        session.keep(entries)

    def open_at(self, path, place):
        """A vial of the batch's screen map, opened at one compound: a listed structure shown everywhere
        (``Session.focus``), or an LC-MS compound's peak selected once the run is read."""
        self.open_experiment(path)
        session = self.session
        if session is None or session.path.resolve() != Path(path).resolve():
            return
        if place.get("smiles"):
            from ...tubes import _canonical
            wanted = _canonical(place["smiles"])
            found = next((row["id"] for row in session.structures() if row["listed"] and _canonical(row["smiles"]) == wanted), None)
            if found:
                self.bench.show_panel("structures")
                QTimer.singleShot(0, self, lambda: session.focus(found))
        elif place.get("minutes") is not None:
            run = next((item["id"] for item in session.experiments() if item.get("kind") == "LC-MS"), None)
            if run:
                self.bench.show_panel("lcms")
                self._select_when_read(session, run, place["minutes"], 50)

    def _select_when_read(self, session, run, minutes, tries):
        """Select a time of the LC-MS run once the viewer has read it (it reads on a worker thread)."""
        viewer = getattr(self.bench, "lc", None)     # built once its panel is on screen
        if session is not self.session or tries <= 0:
            return
        if viewer is not None and getattr(viewer, "experiment_id", None) == run and not getattr(viewer, "loading", None):
            session.select_peak(run, {"minutes": minutes})
        else:
            QTimer.singleShot(200, self, lambda: self._select_when_read(session, run, minutes, tries - 1))

    def show_session(self, session, reveal=True):
        """Make ``session`` the open experiment; the one that was open is closed. With ``reveal`` False the page that
        says it is opening stays until the pieces have their data."""
        self.close_session()
        runs.registry().show(session)       # the runs of this experiment that ended are seen
        self.session, self.bench = session, Bench(session)
        self.bench.start_requested.connect(self.show_start)
        self.bench.open_requested.connect(self.open_experiment)
        self.pages.addWidget(self.bench)
        if reveal:
            self.pages.setCurrentWidget(self.bench)
            self.bench.nmr.setFocus()     # the viewer's keys work at once, and no button is ringed
        self.setWindowTitle(f"{session.name} · {APP_NAME}")
        menu = _module("experiments_menu")
        if menu:
            menu.remember(session.path)

    def _busy_pieces(self):
        """The pieces still reading what they show: a piece says so with a ``busy()`` method, if it has one."""
        bench = self.bench
        pieces = (bench.timepoints, bench.nmr, bench.lc, bench.bank, bench.scheme, bench.next_steps)
        def busy(piece):
            said = getattr(piece, "busy", False)
            return bool(said() if callable(said) else said)
        return [piece for piece in pieces if piece is not None and busy(piece)]

    def _reveal_when_ready(self):
        """Fade from the opening page to the workbench once no piece is busy, or after OPEN_PATIENCE_MS at most."""
        if self.bench is None:
            self._waiting.stop()
            return
        if self._busy_pieces() and self._waited.elapsed() < OPEN_PATIENCE_MS:
            return
        self._waiting.stop()
        collection.settle()   # while the opening page still shows: the full collections after it skip what is open now
        fading = not system_animations_off() and not self.bench.reduced_motion()
        picture = self.opening.grab() if fading else None
        self.pages.setCurrentWidget(self.bench)
        self.bench.nmr.setFocus()
        if fading:
            # A still picture of the opening page fades away over the workbench: the pieces themselves are never
            # painted through an opacity effect, which is slow for plots.
            cover = QLabel(self.pages)
            cover.setPixmap(picture)
            cover.setGeometry(self.opening.geometry())
            cover.show()
            veil = QGraphicsOpacityEffect(cover)
            cover.setGraphicsEffect(veil)
            fade = QPropertyAnimation(veil, b"opacity", cover)
            fade.setDuration(theme.FADE_MS)
            fade.setEasingCurve(theme.EASE)
            fade.setStartValue(1.)
            fade.setEndValue(0.)
            fade.finished.connect(cover.deleteLater)
            fade.start()

    def start_tour(self):
        """Start the interactive 1-minute guided tour."""
        self.tour.start()

    def greet_on_start(self, first: bool):
        """After the window opens: report an unfinished update, or open the tutorial once per user."""
        from . import tutorial, update
        problem = update.after_restart()
        if problem is not None:
            return update.explain(self, "Update", problem)
        if self.session is None and not tutorial.tour_seen():
            self.start_tour()
            return self.tour
        return release.greet(self, first)

    def save_space(self):
        """Pack the experiments an earlier build wrote unpacked (``compaction``), beside the window. Found on a
        thread (each experiment's database is opened to see whether it is done), then left to ``runner.save_space``."""
        def work():
            from ... import compaction
            from . import experiments_menu, runner
            folders = experiments_menu.known_experiments() + [
                reaction["path"] for group in experiments_menu.batch_groups() for reaction in group["reactions"]]
            runner.save_space(compaction.pending(folders))
        threading.Thread(target=work, name="save-space", daemon=True).start()

    def show_start(self):
        """Back to the start screen; the experiment stays open behind it."""
        refresh = getattr(self.start, "refresh", None)
        if refresh:
            refresh()
        self.pages.setCurrentWidget(self.start)

    def close_session(self):
        """Leave the open experiment. Its analysis goes on when one is going (``runs.Runs.keep``): the session then
        stays open in the application's runs, which close it once the run has ended."""
        if self.session is None:
            return
        for dialog in self.bench.findChildren(QDialog):       # an open editor or setting closes with its experiment
            dialog.close()
        self.bench.save_layout()        # the next experiment opens with the panels where the chemist left them
        collection.thaw()               # what this experiment leaves is collected
        self.pages.removeWidget(self.bench)
        self.bench.deleteLater()
        if not runs.registry().keep(self.session):
            self.session.close()
        self.session = self.bench = None
        self.setWindowTitle(APP_NAME)

    def _may_quit(self):
        """Quitting stops every run that is going, of any experiment: ask once, naming them."""
        going = [run for run in runs.registry().runs if run.active]
        if not going:
            return True
        named = "\n".join(f"· {run.name}: {run.kind.lower()}, {run.state}" for run in going)
        return QMessageBox.question(
            self, APP_NAME, f"{'An analysis is' if len(going) == 1 else 'Analyses are'} still going:\n{named}\n\n"
            "Quit and stop them? Each keeps what it found so far.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def eventFilter(self, watched, event):
        """The runs' mark stays in the start screen's top corner as it resizes."""
        if watched is self.start and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.start_runs.adjustSize()
            self.start_runs.move(self.start.width() - PAD - self.start_runs.width(), GAP_LARGE)
            self.start_runs.raise_()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        """An Esc that no piece took (keys on a button, the timepoint bar, a panel's title, or nowhere): the
        selection is cleared in every piece, as Esc in a viewer does."""
        if event.key() == Qt.Key.Key_Escape and self.session is not None:
            self.session.clear_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if not self._may_quit():
            event.ignore()
            return
        self.close_session()
        runs.registry().shutdown()
        super().closeEvent(event)


def clipped_text(root):
    """The labels and buttons shown under ``root`` whose words are cut off, as (class, words, what is wrong).

    Words are cut off when the widget is smaller than its words need, or when part of it lies outside a widget it
    is in. Not counted: a label that shortens its own words with an ellipsis (``theme.Elided``) unless it has the
    property ``whole`` (a file name the chemist must read, which was once cut to its first four letters), and what a list
    has scrolled out of view downwards, or sideways in a scroll area marked ``scrollsSideways`` (the scheme strip,
    which is meant to scroll). Counted: what any other scroll area hides sideways (a strip of chips running off
    under a scrollbar is cut). Not seen at all: words drawn inside a plot, a table or a text box.
    """
    found = []
    for widget in root.findChildren(QWidget):
        words = widget.text() if isinstance(widget, (QLabel, QAbstractButton)) else ""
        if not words or not widget.isVisibleTo(root):
            continue
        if isinstance(widget, Elided):     # shortens itself by design, unless it says its words must be read whole
            if widget.property("whole") and widget.shortened():
                found.append((type(widget).__name__, " ".join(words.split())[:60], "shortened with an ellipsis"))
            continue
        need, wrong = widget.minimumSizeHint(), ""
        if isinstance(widget, QAbstractButton) and widget.minimumSize() == widget.maximumSize():
            # a size fixed by the theme (the round "i" and "!"): the style's least size adds a frame those buttons do
            # not have, so measure the words themselves
            need = widget.fontMetrics().size(0, words)
        if isinstance(widget, QLabel) and widget.wordWrap():
            if widget.height() < widget.heightForWidth(widget.width()):
                wrong = f"{widget.height()} px high, its lines need {widget.heightForWidth(widget.width())}"
        elif widget.width() < need.width() or widget.height() < need.height():
            wrong = f"{widget.width()} x {widget.height()} px, its words need {need.width()} x {need.height()}"
        inside, outer = widget.rect(), widget.parentWidget()
        while not wrong and outer is not None and widget is not root:
            inside = QRect(widget.mapTo(outer, QPoint(0, 0)), widget.size())
            scrolls = outer.parentWidget() if isinstance(outer.parentWidget(), QAbstractScrollArea) else None
            if scrolls is not None and outer is scrolls.viewport():
                off = Qt.ScrollBarPolicy.ScrollBarAlwaysOff      # no bar: what lies outside cannot be brought into view
                across = (bool(scrolls.property("scrollsSideways")) and scrolls.horizontalScrollBar().maximum() > 0
                          or inside.left() >= 0 and inside.right() < outer.width())      # sideways scrolling cuts
                down = (scrolls.verticalScrollBarPolicy() != off and scrolls.verticalScrollBar().maximum() > 0
                        or inside.top() >= 0 and inside.bottom() < outer.height())
                if not (across and down):
                    wrong = f"partly outside the {type(scrolls).__name__} it is in"
                break
            if not outer.rect().contains(inside):
                wrong = f"partly outside the {type(outer).__name__} it is in"
            if outer is root:
                break
            outer = outer.parentWidget()
        if wrong:
            found.append((type(widget).__name__, " ".join(words.split())[:60], wrong))
    return found


def smoke_report(window):
    """What ``--smoke-test`` records of the window: enough for the packaged check to see that every piece is in the
    bundle and that opening an experiment changed nothing in it."""
    report = {"window_logical_size": [window.width(), window.height()], "device_pixel_ratio": window.devicePixelRatioF(),
              "page": "start" if window.pages.currentWidget() is window.start else "workbench"}
    slots = {"start_screen": window.start}
    bench = window.bench
    if bench is not None:
        session = window.session
        for name in ("lcms", "peaks", "overview"):
            bench.built(name)
        slots.update(timepoint_bar=bench.timepoints, nmr_viewer=bench.nmr, lc_viewer=bench.lc, structure_bank=bench.bank,
                     next_steps=bench.next_steps)
        if bench.scheme is not None:
            slots.update(scheme_strip=bench.scheme)
        report.update(experiment=session.name, structure_count=len(session.structures()),
                      spectrum_count=len(session.experiments()), timepoint_count=len(session.timepoints()),
                      buttons=[bench.analyse.text(), bench.route.text(), bench.report.text()],
                      options=[action.text() for action in bench.options.actions() if not action.isSeparator()],
                      revision=session.store.revision, data_integrity=session.store.inspect_artifacts())
    report["placeholders"] = sorted(name for name, piece in slots.items() if piece.property("role") == "placeholder")
    report["clipped_text"] = [list(found) for found in clipped_text(window)]
    return report
