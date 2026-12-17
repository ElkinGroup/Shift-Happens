"""The NMR viewer of the workbench: 1D spectra and 2D maps, inspected as in MestReNova.

One widget draws the selected spectrum as the active trace, with the same kind of spectrum of every other shown
timepoint stacked above it or laid over it. It reads everything from the session and changes nothing itself: a
click or a dragged region becomes ``session.select_peak`` (the structure bank answers by lighting up the atoms and
is where an assignment is made), a picked peak ``session.add_peak``. Integrals are kept with the experiment
(``session.set_nmr_integrals``); a measured distance lives only in the viewer.

Ctrl+Z (Cmd+Z on a Mac) takes back the last change made in the viewer, Ctrl+Shift+Z (or Ctrl+Y) does it again: views
(zoom and pan), integrals, the chemist's assignments and picked peaks (whichever piece made them) and removed
spectra, on one stack for the open experiment. F11 or the full-screen button gives the spectrum the whole screen;
Esc brings it back, and otherwise clears the selected peak and the atoms lit or picked for it.

An assigned peak carries its compound's marker (``theme.draw_marker``: the one on the compound's card in the
structure bank) with the atom's number inside. A ring round it and a solid line to the peak say the chemist made
the assignment; a dashed line says the app matched it. A small marker on a dashed stick is a predicted position.
Hovering a marker names the compound. Teal marks what the chemist picked or selected.
"""
from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QAbstractAnimation, QMimeData, QObject, QPoint, QPointF, QRectF, QSize, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QDrag, QFont, QFontMetricsF, QKeySequence, QPainter, QShortcut, QTransform
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu,
                               QMessageBox, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget, QWidgetAction)

from ...assignments import peaks_of_atoms, same_peak
from ...processing import normalize_solvent
from ...store import StoreError
from ..fonts import figure_font
from ..theme import COLORS, CTRL, GAP, GAP_SMALL, PRESS_MS, Elided, animate, marker, set_role
from . import consult_widgets, timepoint_bar
from .nmr_phase import PhaseStrip
from .nmr_plot import (CHEMIST, FAINT, INK, LEVEL_STEP, MUTED, SEARCH_FACTOR, SEARCH_WINDOWS, SELECTED, TRACE_COLORS,
                       Contourer, Marks, NMRCanvas, WrapLayout, contour_floor, integral, integral_curve, joined, ladder,
                       level_lines, lighter, marker_line, nearest_peak, nearest_peak_2d, noise_level, orient,
                       peaks_between, search_peak, search_peak_2d, spread, thinned, word_length)
from .viewer_tools import FullScreen, gap, icon_button, show_tool, tool_buttons

# The app's integrals behind the ratios, so that the chemist sees where each ratio comes from: their labels
# stand in rows under the baseline, in room kept there while they are shown.
RATIO_ROOM = .08           # the plot's share under the baseline for those labels' first row (40 px of a 500 px plot)
BASE_GAP = .02             # the share between the baseline and the axis without them
TOP_MARGIN = .06           # above the tallest line, as a share of the traces' height
FOCUS_MARGIN = {"1H": .2, "13C": 4., "19F": 2., "31P": 2.}   # ppm beside a compound's outermost signals when it is shown (``_focused``)
OWNER_HALF = {"1H": .006, "13C": .08, "19F": .03, "31P": .03}   # ppm either side of a picked peak that its owner's colour covers on a trace
SELECTED_WIDTH = 3.2       # px: the selected compound's coloured stretches (the others 1.8, faded while one is selected)
ASKED = COLORS["brand_deep"]   # the "?" on a signal a kept question asked about (a click reopens it)
OWNER_INK = {"open": COLORS["red"], "medium": COLORS["grey_400"], "artifact": COLORS["grey_200"]}   # a compound's: its marker's
RATIO_ROWS = 3             # rows of labels; a label with no room in any shows its ratio alone, then only on hovering
REFERENCE_BY = {"chosen": "set to 1 by you", "internal standard": "the internal standard, set to 1 by the app",
                "intended product": "the intended product, set to 1 by the app",
                "largest found compound": "the largest compound found, set to 1 by the app",
                "largest scheme compound": "the largest compound of the scheme, set to 1 by the app (none is found)"}

ISOTOPES = {"1H": "¹H", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P"}
ORDER = ("1H", "13C", "19F", "31P", "HSQC", "HMQC", "HMBC", "COSY")   # the spectra of a timepoint, left to right
TOOLS = (
    ("zoom", "Zoom", f"Drag to zoom. Wheel changes the height (on a map, the lowest contour), {CTRL} + wheel zooms, "
                     "double-click shows everything. (Z)"),
    ("pan", "Pan", "Drag to move the spectrum; so does Space + drag with any tool. (P)"),
    ("select", "Select", "Click a peak or drag across a region to select it; so does Shift + drag. (S)"),
    ("pick", "Pick peaks", "Click a peak to mark it, or drag across several to mark them and read the distance "
                                 "between neighbors in ppm and Hz; a right-button drag does the same with any tool. "
                                 "Right-click a mark to remove it. (K)"),
    ("integrate", "Integrate", "Drag across a signal to integrate it. Drag an integral's end to move it, with any tool. "
                               "Right-click an integral to set its number of H; the others follow. (I)"),
    ("measure", "Measure", "Drag from one peak to another to read the distance in ppm and Hz beside it. (M)"),
)
REACH = 7   # pixels within which a click finds a mark or a peak top
MOST = 6    # markers drawn in one stack; a stack with more says how many more
AS_FILED = "As the file says"   # the last entry of the solvent menu: drop the chemist's correction
MERGE_S = .6   # view changes closer together than this are one step of undo (a turn of the wheel sends several)
EDGE_PX = 5    # pixels either side of an integral's end within which a press drags that end
LOWEST_RUNG = -5           # the wheel's lowest contour on a map: LEVEL_STEP ** -5, three times the noise (0.38 of the floor)
HIGHEST_RUNG = 23          # and its highest, 90 times the floor
KEPT_RUNGS = 240           # levels of contour lines kept, every map's together
HOLD_S = 120   # the longest a dragged window of the app's is drawn while its amounts are measured again
# A 1D trace is thinned to its lowest and highest point per half pixel (one pixel of a display at 200 %), not
# pyqtgraph's default of five per pixel: the same picture, and a frame of a pan strokes 2.5 times fewer points.
THINNING = 2.
MARKS_BUDGET = .004   # s: placing the marks may take this much of a frame while the view moves (``_view_moved``)
SETTLE_MS = 120       # the view has stood still this long: marks that were too slow to follow it are placed


@dataclass
class Trace:
    """One spectrum as drawn: its arrays with rising ppm axes, its label and its colour."""
    id: str
    name: str
    color: str
    dimension: int
    x: np.ndarray
    y: np.ndarray | None      # the second ppm axis of a map
    data: np.ndarray          # a map is data[row of y, column of x]
    isotopes: list
    frequencies: list
    noise: float
    scale: float              # its tallest distance from zero
    floor: float = 0.         # a map's lowest contour level before the wheel changes it
    contours: dict = field(default_factory=dict)
    levels: dict = field(default_factory=dict)   # a map's lines per rung of the contour ladder, as first read
    contourer: object = None  # a map's ``Contourer``, made once when it is read
    sides: dict = field(default_factory=dict)   # a map's 1D traces: {"top": (ppm, intensity), "side": (ppm, intensity)}
    flipped: bool = False     # a 1D spectrum stored with falling ppm: its arrays here are the stored ones reversed


def read_trace(session, experiment_id, side_ids):
    """Everything a trace needs that takes time: the arrays and, for a map, its contours and the traces on its axes.

    ``side_ids`` names the 1D spectra of the same timepoint to draw on the axes (``{"top": id, "side": id}``); an
    axis without one gets the map's own projection.
    """
    shown = orient(session.spectrum(experiment_id))
    data = shown["data"]
    if shown["dimension"] == 2:
        shown["floor"] = contour_floor(data)
        shown["contourer"] = Contourer(shown["x"], shown["y"], data)
        shown["levels"] = level_lines(shown["contourer"], shown["floor"], ladder(0, shown["floor"], shown["contourer"].maximum))
        shown["contours"] = joined(list(shown["levels"].values()))
        shown["sides"] = {"top": (shown["x"], data.max(axis=0)), "side": (shown["y"], data.max(axis=1))}
        for place, other in side_ids.items():
            one = orient(session.spectrum(other))
            shown["sides"][place] = (one["x"], one["data"])
    return dict(shown, noise=noise_level(data), scale=float(np.max(np.abs(data))) or 1.)


def atom_numbers(atom_ids):
    """Atom numbers as the structure bank shows them: places in the molblock, counted from 1."""
    return sorted(int(str(atom).rsplit("-", 1)[-1]) + 1 for atom in atom_ids)


def atoms_text(atom_ids):
    """The atoms of an assignment in words: "3, 7"."""
    return ", ".join(str(number) for number in atom_numbers(atom_ids))


def marker_number(atom_ids):
    """What is written inside a compound's marker: the atom's number, or the first of several and a plus ("3+")."""
    numbers = atom_numbers(atom_ids)
    if not numbers:   # a predicted COSY cross-peak comes without its atoms
        return ""
    text = str(numbers[0]) + ("+" if len(numbers) > 1 else "")
    return text if len(text) <= 3 else str(numbers[0])


class Line(Elided):
    """The spectrum's name, last in the row above the plot, in its colour where it has one (overlaid maps are named
    in theirs). It asks for its whole width; only in a viewer narrower than that does it end in an ellipsis, with
    the tooltip holding all of it."""
    parts = ()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(80)

    def _widths(self):
        fonts = [QFont(self.font()) for _ in self.parts]
        for font, (_, _, bold) in zip(fonts, self.parts):
            font.setBold(bold)
        return fonts, [QFontMetricsF(font).horizontalAdvance(text) for font, (text, _, _) in zip(fonts, self.parts)]

    def sizeHint(self):
        _, widths = self._widths()
        gap = QFontMetricsF(self.font()).horizontalAdvance("   ")
        return QSize(math.ceil(sum(widths) + gap * max(0, len(widths) - 1)) + 2, super().sizeHint().height())

    def minimumSizeHint(self):
        return QSize(self.minimumWidth(), super().sizeHint().height())

    def say(self, *parts):
        """``parts``: each a string, or (text, colour, bold) for words in a colour of their own."""
        self.parts = [part if isinstance(part, tuple) else (part, None, False) for part in parts]
        self.setText("   ".join(text for text, _, _ in self.parts))

    def paintEvent(self, event):
        painter = QPainter(self)
        plain, gap = painter.pen().color(), QFontMetricsF(self.font()).horizontalAdvance("   ")
        fonts, widths = self._widths()
        x = 0.
        for font, wide, (text, colour, _) in zip(fonts, widths, self.parts):
            room = self.width() - x
            if room <= 0:
                break
            painter.setFont(font)
            painter.setPen(QColor(colour) if colour else plain)
            painter.drawText(QRectF(x, 0, room, self.height()), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                             QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, room))
            x += wide + gap
        painter.end()


class SpectrumChip(QToolButton):
    """One spectrum of the timepoint in view, by its kind ("¹H", "HSQC", "¹H 2"). A click shows it; a drag onto
    another timepoint in the timepoint bar moves it there (the bar takes the drop); a right-click offers to remove
    it."""
    remove_requested = Signal(str)   # the spectrum's id

    def __init__(self, experiment_id, name, tip):
        super().__init__()
        self.id, self._pressed = experiment_id, None
        set_role(self, "tab")
        self.setText(name)
        self.setToolTip(f"{tip}\nDrag it onto another timepoint to move it there; right-click to remove it.")
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)   # keys stay with the spectrum
        self.menu = QMenu(self)
        self.menu.addAction("Remove this spectrum…", lambda: self.remove_requested.emit(self.id))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu_asked)

    def _menu_asked(self, point):
        self.menu.popup(self.mapToGlobal(point))

    def mime(self):
        """What a drag of this chip carries: the timepoint bar's spectrum type, with the spectrum's id."""
        data = QMimeData()
        data.setData(timepoint_bar.SPECTRUM_MIME, self.id.encode("utf-8"))
        return data

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        far = (self._pressed is not None and event.buttons() & Qt.MouseButton.LeftButton
               and (event.position().toPoint() - self._pressed).manhattanLength() >= QApplication.startDragDistance())
        if not far:
            super().mouseMoveEvent(event)
            return
        self._pressed = None
        self.setDown(False)   # the press became a drag, not a click
        drag = QDrag(self)
        drag.setMimeData(self.mime())
        drag.setPixmap(self.grab())
        drag.exec(Qt.DropAction.MoveAction)


class _Reader(QObject):
    read = Signal(int, str, object)        # request, experiment id, what read_trace returned or the error
    contoured = Signal(int, str, object)   # request, experiment id, contour lines


class NMRViewer(FullScreen, QWidget):
    question_shown = Signal(object)   # the window of a question about peaks it opened, for the workbench's panel

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.traces = []                         # bottom to top
        self.active_id = ""
        self.structure_id = session.selected_structure()
        self.highlight = ("", frozenset())       # candidate id and its atoms under the pointer in the bank
        self.selected = None                     # (experiment id, peak)
        self._banded = None                      # the selection whose band was last brought in
        self.superimposed = False
        self.show_predicted = False
        # The app's integrals behind each ratio start hidden: they are
        # drawn only once an analysis mode has run, and from then on the amounts on the cards are that analysis's.
        self.show_ratios = False
        self.gain = 1.                           # height of every 1D trace; the wheel changes it
        self.level = 1.                          # lowest contour level of a map, as a multiple of each map's own
        self.integrals = {}                      # experiment id -> {"regions": [{"low", "high"}], "reference": index, "value": H}
        self.distances = []                      # measured distances, each two (x, y) points
        self.marks = []                          # what is drawn on the active trace, for clicks and tests
        self._jobs = 0                           # readings and contourings still on their way
        self._gains = {}                         # experiment id -> its own height factor (Shift + wheel)
        self._read = {}                          # experiment id -> what read_trace returned
        self._rows = []
        self._signature = self._layout = None
        self._views = {}                         # kind of spectrum -> (view range, gain, level) when it was last shown
        self._opened = None                      # the spectrum last made active: another one opens with the zoom tool
        self._request = 0
        self._curves, self._mark_items, self._cross, self._side_curves = {}, [], [], []
        # Items of the marks, kept and reused from one redraw to the next by kind (adding an item to a plot costs about
        # a millisecond, and a crowded spectrum has dozens); those a redraw does not use are hidden.
        self._pools, self._used = {}, {}
        self._collected = None                   # the marks of the active trace, kept while only the view moves
        self._owner_items, self._owner_key = [], None   # the owners' coloured stretches, kept while only the view moves
        self._names, self._markers = {}, {}     # candidate id -> its name; its marker's number in the theme
        self._shown = set()                      # the compounds ticked in the bank: theirs are the marks drawn
        self._predictions = {}                   # (candidate id, experiment id) -> its predicted signals, until something changes
        self._evidence = {}                      # experiment id -> session.ratio_evidence, until something changes
        self._held = {}                          # experiment id -> (time, evidence with a dragged window) while measured again
        self._on_edge = False                    # the pointer is on an integral's end (its cursor shows it)
        self._owners = {}                        # experiment id -> session.signal_owners, until something changes
        self.only_open = False                   # "Only open": the signals no one explains, and nothing else marked
        self._ratio_regions = []                 # (signal, compound) drawn on the active trace, for hovering
        self._sought = False                     # a peak chosen elsewhere waits for its spectrum to be drawn
        self._tip, self._spectra = "", []   # the chips' (id, name, tip), to rebuild them only when these change
        self._can_phase = False                  # whether the active spectrum has a FID's two parts to phase
        self._undo, self._redo = [], []          # steps to take back and to do again, the newest last
        self._applying = False                   # an undo or redo is being carried out: what it changes is not a new step
        self._pending_view = None                # (experiment id, view range) to show once that spectrum is drawn
        self._pending_focus = None               # a compound's ranges (``_focused``) waiting for their spectrum to be drawn
        self._kept = self._chemist_marks()       # the chemist's assignments and picked peaks, to tell what changed
        self._reader = _Reader(self)
        self._reader.read.connect(self._was_read)
        self._reader.contoured.connect(self._was_contoured)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP_SMALL)
        # One row above the plot, which leaves the spectrum more room: the spectra of the timepoint in view and the
        # tools on the left, in rows that wrap when the viewer is narrow; the spectrum's name and its solvent on the
        # right. The pointer's shift is read on the axes.
        tools = QWidget()
        self.tool_row = bar = WrapLayout(tools, gap=GAP_SMALL)
        self.spectrum_buttons = {}               # experiment id -> its chip, first in the row
        self._chip_space = gap()
        bar.addWidget(self._chip_space)
        self.canvas = NMRCanvas()
        view = self.canvas.view
        self.tool_buttons, group = tool_buttons(TOOLS, self)
        group.idClicked.connect(self._tool_clicked)
        for button in self.tool_buttons.values():
            bar.addWidget(button)
        bar.addWidget(gap())
        self.back_button = icon_button("Previous view", "The zoom before this one. (Shift + Left)", "back")
        self.forward_button = icon_button("Next view", "The zoom after this one. (Shift + Right)", "forward")
        for button, action in ((self.back_button, view.back), (self.forward_button, view.forward)):
            button.clicked.connect(action)
            bar.addWidget(button)
        self.phase_button = icon_button("Phase", "Correct the phase of this spectrum, which the app transformed from its FID.",
                                         "phase", checkable=True)   # shown only for such a spectrum
        self.phase_button.toggled.connect(self._set_phasing)
        bar.addWidget(self.phase_button)
        self.superimpose_button = icon_button("Superimpose", "Lay the timepoints over each other instead of stacking them.",
                                               "superimpose", checkable=True)
        self.superimpose_button.toggled.connect(self._set_superimposed)
        self.predicted_button = icon_button("Predicted", "Show where the selected structure's signals are predicted.",
                                             "predicted", checkable=True)
        self.predicted_button.setChecked(False)   # off until asked for
        self.predicted_button.toggled.connect(self._set_predicted)
        bar.addWidget(self.superimpose_button)
        bar.addWidget(self.predicted_button)
        bar.addWidget(gap())
        # Search for a peak: a diagnostic shift, looked for at a lower threshold than the app's own picking. The
        # button opens a field under it, so the row keeps its width.
        self.search_button = icon_button("Find a peak", "Type a shift and press Enter: the spectrum is searched there "
                                          "at a lower threshold. A right-click on the spectrum offers the same.", "find peak")
        self.search_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.search_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0; }")
        self.search_field = QLineEdit()
        self.search_field.setPlaceholderText("Find peak at ppm")
        self.search_field.setToolTip("Type a shift (for a map, two: \"3.62, 50.1\") and press Enter. The spectrum is searched "
                                     f"within ±{SEARCH_WINDOWS['1H']} ppm for ¹H, ±{SEARCH_WINDOWS['13C']} ppm for other nuclei, "
                                     f"for a peak {SEARCH_FACTOR:g} times the noise (on a 1D spectrum smoothed over 1 Hz first); a peak found joins the "
                                     "picked peaks.")
        self.search_field.setFixedWidth(150)
        self.search_field.returnPressed.connect(self._search_typed)
        search_menu = QMenu(self.search_button)
        held = QWidgetAction(search_menu)
        held.setDefaultWidget(self.search_field)
        search_menu.addAction(held)
        search_menu.aboutToShow.connect(self.search_field.setFocus)
        self.search_button.setMenu(search_menu)
        bar.addWidget(self.search_button)
        bar.addWidget(gap())
        self.solvent_button = set_role(QPushButton(), "ghost")   # the spectrum's NMR solvent, and the way to correct it
        self.solvent_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        menu = QMenu(self.solvent_button)
        menu.triggered.connect(self._solvent_chosen)
        self.solvent_button.setMenu(menu)
        self.solvent_button.hide()
        bar.addWidget(self.solvent_button)
        # The spectrum's name last, at its full width, so that the file's name is not cut off: where the row
        # has no room for it, it stands on a short line of its own under the row.
        self.caption = set_role(Line(), "muted", whole=True)   # the frame's check counts it cut whenever it shortens
        self.caption.say("Add a spectrum to see it here.")
        bar.addWidget(self.caption)
        # Never narrower than the nine tools side by side: the row then needs at most four short lines.
        navigation = [*self.tool_buttons.values(), self.back_button, self.forward_button]
        for button in navigation:
            button.ensurePolished()
        tools.setMinimumWidth(sum(button.sizeHint().width() for button in navigation) + GAP_SMALL * (len(navigation) + 1))
        layout.addWidget(tools)
        # What a search found, or that it found nothing; gone after a while or at the next search.
        self.notice = set_role(Elided(), "muted")
        self.notice.hide()
        layout.addWidget(self.notice)
        self._notice_timer = QTimer(self, singleShot=True, interval=12000)
        self._notice_timer.timeout.connect(self.notice.hide)
        self.phase_strip = PhaseStrip()
        self.phase_strip.changed.connect(self._phase_changed)
        self.phase_strip.applied.connect(self._apply_phase)
        self.phase_strip.closed.connect(self._close_phase)
        layout.addWidget(self.phase_strip)
        layout.addWidget(self.canvas, 1)
        # In the plot's top right corner, apart from the arrows through earlier views (zoom reset and
        # "back" read as one control): "Reset zoom", worded and shown only while the view is zoomed or scaled, and
        # the full-screen button; before it "Show integrations", shown once the spectrum has measured ratios (in
        # the row of tools it made the row wrap at the viewer's least width).
        self.corner = QWidget(self.canvas)
        corner = QHBoxLayout(self.corner)
        corner.setContentsMargins(0, 0, 0, 0)
        corner.setSpacing(GAP_SMALL)
        self.reset_button = icon_button("Reset zoom", "Show the whole spectrum at its first height. (F or double-click)", "fit")
        self.reset_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.reset_button.clicked.connect(view.fit)
        self.reset_button.hide()
        self.keep_full_screen(self.canvas, "Shift Happens: spectrum", "spectrum")
        self.ratios_button = icon_button("Show integrations", "Shade the signals each ratio was measured from, in the "
                                          "compound's color, with their integrals per hydrogen.", "ratios", checkable=True)
        self.ratios_button.setChecked(self.show_ratios)
        self.ratios_button.toggled.connect(self._set_ratios)
        self.ratios_button.hide()
        self.open_button = icon_button("Only open", "Show only the signals no listed or known compound explains, in red; "
                                        "the others' colors and markers are left off.", "find peak", checkable=True)
        self.open_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.open_button.toggled.connect(self._set_only_open)
        self.open_button.hide()
        self.copy_button = icon_button("Copy figure", "Copy the current spectrum view as a high-resolution image to the clipboard. (Ctrl+Shift+C)", "copy")
        self.copy_button.clicked.connect(self.copy_figure)
        for button in (self.reset_button, self.open_button, self.ratios_button, self.copy_button, self.full_button):
            set_role(button, "ghost")
            corner.addWidget(button)
        QShortcut(QKeySequence("Ctrl+Shift+C"), self).activated.connect(self.copy_figure)
        self._open_index = 0
        self._open_list: list[tuple[str, dict]] = []
        self._open_stepper_active = False
        self.open_stepper = QFrame(self.canvas)
        self.open_stepper.setObjectName("open_stepper")
        self.open_stepper.setStyleSheet(
            "QFrame#open_stepper { background: rgba(255, 255, 255, 240); border: 1px solid #cbd5e1; border-radius: 14px; }"
        )
        step_row = QHBoxLayout(self.open_stepper)
        step_row.setContentsMargins(6, 2, 6, 2)
        step_row.setSpacing(4)
        self.open_prev_btn = QPushButton("‹")
        self.open_prev_btn.setFlat(True)
        self.open_prev_btn.setFixedSize(20, 20)
        self.open_prev_btn.setToolTip("Previous open signal")
        self.open_prev_btn.clicked.connect(lambda: self._step_open(-1))
        self.open_step_label = QLabel("Open 1 / 1")
        self.open_step_label.setStyleSheet("QLabel { color: #0f172a; font-size: 11px; font-weight: 600; border: none; }")
        self.open_next_btn = QPushButton("›")
        self.open_next_btn.setFlat(True)
        self.open_next_btn.setFixedSize(20, 20)
        self.open_next_btn.setToolTip("Next open signal")
        self.open_next_btn.clicked.connect(lambda: self._step_open(1))
        self.open_ask_btn = QPushButton("Ask…")
        self.open_ask_btn.setStyleSheet(
            "QPushButton { background: #2563eb; color: #fff; border: none; border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #1d4ed8; }"
        )
        self.open_ask_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_ask_btn.setToolTip("Ask the LLM about this open signal")
        self.open_ask_btn.clicked.connect(self._ask_open_current)
        self.open_close_btn = QPushButton("×")
        self.open_close_btn.setFlat(True)
        self.open_close_btn.setFixedSize(18, 18)
        self.open_close_btn.setToolTip("Hide open-signal stepper")
        self.open_close_btn.clicked.connect(self._hide_open_stepper)
        for w in (self.open_prev_btn, self.open_step_label, self.open_next_btn, self.open_ask_btn, self.open_close_btn):
            step_row.addWidget(w)
        self.open_stepper.hide()
        session.open_signal_stepped.connect(self._on_open_stepped)
        self.canvas.installEventFilter(self)
        # What hovering a marker or an integral says, beside the pointer. A label in the plot, not a tooltip: showing
        # or hiding Qt's tooltip window took 35 to 80 ms on a slow computer, a dropped frame at every marker passed.
        self.tip = QLabel(self.canvas)
        self.tip.setStyleSheet(f"QLabel {{ color: {COLORS['grey_0']}; background: {COLORS['ink']}; "
                               "border-radius: 6px; padding: 4px 8px; }")
        self.tip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.tip.hide()

        self._marks_timer = QTimer(self, singleShot=True, interval=0)
        self._marks_timer.timeout.connect(self._draw_marks)
        self._contour_timer = QTimer(self, singleShot=True, interval=80)   # one drawing for a turn of the wheel
        self._contour_timer.timeout.connect(self._recontour)
        self._contours = OrderedDict()   # (experiment id, rung of the ladder) -> that level's lines, the last ones drawn
        self._coming = set()             # (experiment id, rung) being worked out on another thread
        self._wheel_rest = 0.            # the part of a turn of the wheel on a map not yet a whole rung (a touchpad)
        # While the view moves (a pan, a zoom, the wheel's height), the marks are placed again with each move, before
        # the frame is painted, from the marks already collected: only where they stand changes. A placement that took
        # longer than MARKS_BUDGET (a slow computer, a crowded spectrum) is left until the view has stood still for a
        # moment, so that no frame waits for it; the marks then move with the spectrum meanwhile, as they are.
        self._settle_timer = QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._settle_timer.timeout.connect(self._settled)
        self._slow_marks = False
        self._laid_out = None                    # ``_layout_key`` of the marks last placed while the view moved
        # A click on empty baseline takes the selection away, but only once it is known not to be the first half of
        # a double-click, which shows everything and leaves the selection alone.
        self._clear_timer = QTimer(self, singleShot=True, interval=QApplication.doubleClickInterval())
        self._clear_timer.timeout.connect(self._deselect)
        view.tool_changed.connect(self._sync_controls)
        view.navigation_changed.connect(self._sync_controls)
        view.clicked.connect(self._clicked)
        view.dragged.connect(self._dragged)
        view.edge_at = self._edge_at
        view.wheeled.connect(self._wheeled)
        view.fitted.connect(self._fitted)
        view.remembered.connect(self._view_remembered)
        view.sigRangeChanged.connect(self._range_changed)
        self.canvas.settled.connect(self._view_settled)
        self.canvas.key_pressed.connect(self._key)
        # The cross-hair, readouts and tips follow the pointer in the same frame (pyqtgraph sends at most 100 moves a
        # second): delayed through a SignalProxy they cost a second paint per move during a pan.
        self.canvas.scene().sigMouseMoved.connect(self._moved)
        session.spectrum_selected.connect(self.show_spectrum)
        session.timepoint_selected.connect(self._timepoint_selected)
        session.structure_selected.connect(self._structure_selected)
        session.atoms_highlighted.connect(self._atoms_highlighted)
        session.peak_selected.connect(self._peak_selected)
        session.selection_cleared.connect(self._selection_cleared)   # Esc anywhere in the workbench
        session.focused.connect(self._focused)                         # a compound chosen in "In the flask"
        session.changed.connect(self._changed)
        # Redo is the platform's: Ctrl+Y and Ctrl+Shift+Z on Windows, Cmd+Shift+Z on a Mac (a second shortcut for
        # Ctrl+Shift+Z made the key ambiguous, and then neither fired).
        for keys, slot in ((QKeySequence.StandardKey.Undo, self.undo), (QKeySequence.StandardKey.Redo, self.redo)):
            shortcut = QShortcut(keys, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
        self._changed("structures")
        self._sync_controls()
        self.show_spectrum(session.selected_spectrum())

    def busy(self) -> bool:
        """Whether a spectrum is still being read, a map's contours are still being drawn or waiting to be, or the
        marks wait to be placed again after the view moved: the frame keeps its "Opening ..." page up until this is
        False."""
        return (self._jobs > 0 or self._contour_timer.isActive() or self._settle_timer.isActive()
                or self.canvas.moving())

    def _tool_clicked(self, place):
        self.canvas.view.set_tool(TOOLS[place][0])

    # ---- which spectra, and reading them ----------------------------------------------------------------------

    @staticmethod
    def _kind(experiment):
        """What makes two spectra the same kind, so that they stack and share a view."""
        return experiment["dimension"], tuple(experiment["isotopes"]), experiment["kind"]

    def _stack(self, experiment_id):
        """(experiment, timepoint) for every trace to draw, bottom first: one spectrum of this kind per shown timepoint."""
        experiments = {item["id"]: item for item in self.session.experiments()}
        chosen = experiments.get(experiment_id)
        if chosen is None or chosen["kind"] == "LC-MS":
            return []
        kind = self._kind(chosen)
        timepoints = {item["id"]: item for item in self.session.timepoints()}
        shown = list(self.session.shown_timepoints())
        if chosen["timepoint_id"] not in shown:
            shown.append(chosen["timepoint_id"])
        rows = []
        for timepoint in (timepoints[key] for key in shown if key in timepoints):
            alike = [experiments[key] for key in timepoint["experiment_ids"] if key in experiments
                     and self._kind(experiments[key]) == kind]
            if timepoint["id"] == chosen["timepoint_id"]:
                rows.append((chosen, timepoint))
            elif alike:
                rows.append((alike[0], timepoint))
        return rows

    def _sides(self, item):
        """The 1D spectra of a map's own timepoint that belong on its axes."""
        if item["dimension"] != 2:
            return {}
        nuclei = item["isotopes"]
        across = "1H" if "1H" in nuclei else nuclei[0]
        down = next((nucleus for nucleus in nuclei if nucleus != across), across)
        ones = [other for other in self.session.experiments(item["timepoint_id"]) if other["dimension"] == 1]
        found = {place: next((other["id"] for other in ones if other["isotopes"] == [nucleus]), None)
                 for place, nucleus in (("top", across), ("side", down))}
        return {place: other for place, other in found.items() if other}

    def show_spectrum(self, experiment_id):
        """Draw one spectrum as the active trace, with the same kind of spectrum of every other shown timepoint."""
        rows = self._stack(experiment_id)
        if not rows:   # an LC-MS run belongs to the other viewer; no spectrum at all empties this one
            if not experiment_id:
                self._empty()
            self._fill_spectra()
            return
        self.active_id, self._rows = experiment_id, rows
        self._fill_spectra()
        missing = [item for item, _ in rows if item["id"] not in self._read]
        if not missing:
            self._build()
            return
        self.caption.say("Reading the spectrum…")
        self._request += 1
        for item in missing:
            self._run(self._reader.read, item["id"], lambda item=item: read_trace(self.session, item["id"], self._sides(item)))

    def _timepoint_selected(self, timepoint_id):
        self._fill_spectra()

    def _fill_spectra(self):
        """One chip for every spectrum of the timepoint in view, named by its kind; the one drawn is checked."""
        experiments = self.session.experiments()
        current = next((item["timepoint_id"] for item in experiments if item["id"] == self.active_id),
                       self.session.selected_timepoint())
        held = sorted((item for item in experiments if item["timepoint_id"] == current and item["dimension"] in (1, 2)),
                      key=lambda item: (item["dimension"], ORDER.index(item["kind"]) if item["kind"] in ORDER else len(ORDER)))
        wanted, seen = [], {}
        for item in held:   # two spectra of one kind are told apart by a number
            seen[item["kind"]] = seen.get(item["kind"], 0) + 1
            name = ISOTOPES.get(item["kind"], item["kind"]) + (f" {seen[item['kind']]}" if seen[item["kind"]] > 1 else "")
            wanted.append((item["id"], name, " · ".join(filter(None, (item["name"], item["solvent"])))))
        if wanted != self._spectra:
            self._spectra = wanted
            for chip in self.spectrum_buttons.values():
                self.tool_row.removeWidget(chip)
                chip.deleteLater()
            self.spectrum_buttons = {}
            for place, (key, name, tip) in enumerate(wanted):
                chip = self.spectrum_buttons[key] = SpectrumChip(key, name, tip)
                chip.clicked.connect(self._chip_clicked)
                chip.remove_requested.connect(self._remove_spectrum)
                self.tool_row.insertWidget(place, chip)
            self._chip_space.setVisible(bool(wanted))
        for key, chip in self.spectrum_buttons.items():
            chip.setChecked(key == self.active_id)

    def _chip_clicked(self):
        self.session.select_spectrum(self.sender().id)

    def _remove_spectrum(self, experiment_id):
        """Take one spectrum out of the experiment once the chemist confirms, with the timepoint bar's own question.
        When it was the one shown, the session selects its neighbour and the viewer follows."""
        item = next((item for item in self.session.experiments() if item["id"] == experiment_id), None)
        if item is None:
            return
        label = f"{ISOTOPES.get(item['kind'], item['kind'])} · {item.get('source_name') or item['name']}"
        if not timepoint_bar.confirm_remove_spectrum(self, label):
            return
        try:
            saved = self.session.remove_spectrum(experiment_id)
        except ValueError as error:   # an analysis is running, or it is the reaction timepoint's only spectrum
            QMessageBox.warning(self, "Remove spectrum", str(error))
            return
        self._push({"kind": "spectrum", "saved": saved})

    def _run(self, signal, experiment_id, work):
        """Do slow work on another thread and bring its result, or its error, back through ``signal``."""
        request = self._request
        self._jobs += 1

        def run():
            try:
                result = work()
            except Exception as error:   # shown as the caption; nothing here may take the window down
                result = error
            try:
                signal.emit(request, experiment_id, result)
            except RuntimeError:         # the viewer was closed meanwhile
                pass
        QThreadPool.globalInstance().start(run)

    def _was_read(self, request, experiment_id, result):
        self._jobs -= 1
        if isinstance(result, Exception):
            if request == self._request:
                self.caption.say(str(result) or "This spectrum could not be read.")
            return
        self._read[experiment_id] = result
        if request == self._request and all(item["id"] in self._read for item, _ in self._rows):
            self._build()

    def _empty(self):
        self.traces, self.active_id, self._rows, self._signature, self.marks = [], "", [], None, []
        for item in (self.canvas.plot, self.canvas.top, self.canvas.side):
            item.clear()
        self._mark_items, self._cross, self._pools, self._collected, self._curves, self._side_curves = [], [], {}, None, {}, []
        self._margin_bands = {}
        self._owner_items, self._owner_key = [], None
        self.caption.say("Add a spectrum to see it here.")
        self.solvent_button.hide()
        self._can_phase = False
        self._close_phase()
        self._sync_controls()

    # ---- drawing the traces -----------------------------------------------------------------------------------

    def _active(self):
        return next((trace for trace in self.traces if trace.id == self.active_id), None)

    def _build(self):
        """Make the traces of the chosen spectra and their curves; keep the view when the kind of spectrum is the same."""
        canvas, view = self.canvas, self.canvas.view
        chosen = next(item for item, _ in self._rows if item["id"] == self.active_id)
        signature = self._kind(chosen)
        same = signature == self._signature and bool(self.traces)
        if self.traces:
            self._views[self._signature] = (view.viewRange(), self.gain, self.level)
        kept = view.viewRange() if same else None
        layout = (len(self._rows), self.superimposed)   # with another number of baselines the old heights mean nothing
        several = len(self._rows) > 1
        self.traces = [Trace(id=item["id"], name=timepoint["name"] if several else item["name"],
                             color=TRACE_COLORS[timepoint["order"] % len(TRACE_COLORS)] if several else INK,
                             **self._read[item["id"]])
                       for item, timepoint in self._rows]
        active = self._active()
        canvas.set_dimension(active.dimension)
        if active.id != self._opened:   # a tool chosen on one spectrum (Pan, Pick...) is not left on the next
            self._opened = active.id
            view.home_tool()
        self._place_corner()
        # Only the traces' curves are taken away: the marks' items (the pools), the owners' and the cross-hair are kept
        # for the next spectrum. Clearing the plots and adding them all again was most of a switch of spectrum.
        for curve in (curve for curves in self._curves.values() for curve in curves):
            canvas.plot.removeItem(curve)
        for item, curve in zip((canvas.top, canvas.side), self._side_curves):
            item.removeItem(curve)
        self._clear_owners()
        self._mark_items, self._curves, self._side_curves, self._collected = [], {}, [], None
        for trace in sorted(self.traces, key=lambda trace: trace is active):   # the active trace is drawn last, on top
            if trace.dimension == 1:
                curve = pg.PlotDataItem(pen=pg.mkPen(trace.color, width=1))   # one pixel: wider lines paint eight times slower
                curve.opts["autoDownsampleFactor"] = THINNING
                self._curves[trace.id] = [curve]
            else:
                self._curves[trace.id] = [pg.PlotCurveItem(pen=pg.mkPen(color, width=1))
                                          for color in (trace.color, lighter(trace.color))]
            for curve in self._curves[trace.id]:
                canvas.plot.addItem(curve)
        names = [ISOTOPES.get(isotope, isotope) for isotope in active.isotopes]
        canvas.plot.setLabel("bottom", f"{names[0]} (ppm)", color=INK)
        if active.dimension == 2:
            canvas.plot.setLabel("right", f"{names[1]} (ppm)", color=INK)
            self._side_curves = [canvas.top.plot(pen=pg.mkPen(INK, width=1)), canvas.side.plot(pen=pg.mkPen(INK, width=1))]
            self._side_curves[0].opts["autoDownsampleFactor"] = THINNING
        canvas.keep_as_pictures([curve for curves in self._curves.values() for curve in curves] + self._side_curves)
        # The cross-hair says the pointer's shift where it meets an axis: across at the foot, down at the right.
        if not self._cross:
            hair = pg.mkPen(FAINT, width=1, style=Qt.PenStyle.DotLine)
            tags = [dict(label="", labelOpts={"position": place, "color": INK, "fill": (255, 255, 255, 230), "movable": False})
                    for place in (.03, .97)]
            self._cross = [pg.InfiniteLine(angle=90, pen=hair, **tags[0]), pg.InfiniteLine(angle=0, pen=hair, **tags[1]),
                           pg.InfiniteLine(angle=90, pen=hair), pg.InfiniteLine(angle=0, pen=hair)]
            for line in self._cross[:2]:
                line.label.setFont(figure_font(11))
            for line, item in zip(self._cross, (canvas.plot, canvas.plot, canvas.top, canvas.side)):
                item.addItem(line, ignoreBounds=True)
        for line, isotope in zip(self._cross[:2], active.isotopes + ["13C"]):
            line.label.setFormat(f"{{value:.{3 if isotope in ('1H', '19F', '31P') else 2}f}}")
        for line in self._cross:
            line.hide()

        if not same:
            saved = self._views.get(signature)
            self.gain, self.level = (saved[1], saved[2]) if saved else (1., 1.)
        self._arrange()
        if not same:
            view.setRange(xRange=view.full_range[0], yRange=view.full_range[1], padding=0)
            view.reset_navigation(active.dimension, view.full_range)
            opening = self._views[signature][0] if signature in self._views else self._signal_range(active)
            if opening:
                view.setRange(xRange=opening[0], yRange=opening[1], padding=0)
                self._quietly(view.remember)   # the app's own move: not a step of undo
        else:
            view.setRange(xRange=kept[0], padding=0,
                          yRange=kept[1] if active.dimension == 2 or layout == self._layout else view.full_range[1])
        if active.dimension == 2:   # at the level it was left at, and the levels a turn of the wheel away worked out
            self._contour_timer.start()
        if self._pending_view and self._pending_view[0] == active.id:   # an undone view of a spectrum not shown then
            view.setRange(xRange=self._pending_view[1][0], yRange=self._pending_view[1][1], padding=0)
            self._pending_view = None
        self._signature, self._layout = signature, layout
        self._read_integrals(active.id)
        self._show_solvent(self.session.solvent(active.id))
        self._close_phase()
        self._can_phase = active.dimension == 1 and self.session.phase(active.id) is not None
        if several and active.dimension == 2:   # overlaid maps are told apart by colour; a 1D trace is named at its baseline
            self.caption.say(*[(trace.name, trace.color, trace is active) for trace in self.traces])
        else:
            self.caption.say(chosen["name"])
        self._sync_controls()
        if self._sought and self.selected and self.selected[0] == self.active_id:
            self._sought = False
            self._bring_into_view()
        if self._pending_focus and self.active_id in self._pending_focus:
            ranges, self._pending_focus = self._pending_focus, None
            self._focused(ranges)
        self._draw_marks()

    @staticmethod
    def _signal_range(trace):
        """Where a map holds signal, with a margin: a map opens there; Fit shows all of it."""
        points = np.concatenate([lines for lines in trace.contours.values()]) if trace.dimension == 2 else np.empty((0, 2))
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return None
        found = []
        for index, axis in enumerate((trace.x, trace.y)):
            margin = .04 * float(axis[-1] - axis[0])
            found.append([max(float(axis[0]), float(points[:, index].min()) - margin),
                          min(float(axis[-1]), float(points[:, index].max()) + margin)])
        return found

    def _offset(self, trace):
        """The baseline of a 1D trace: stacked traces stand one above the other, one unit apart."""
        return 0. if self.superimposed else float(self.traces.index(trace))

    def _drawn(self, trace):
        """A 1D trace's intensities as drawn: the spectrum, or for the active one the phase being tried."""
        if trace.id == self.active_id and self.phase_strip.isVisibleTo(self):
            tried = self.phase_strip.preview()
            return tried[::-1] if trace.flipped else tried
        return trace.data

    def _set_phasing(self, on):
        """Open the phase strip on the active spectrum's two parts, or close it and draw the spectrum as it is kept."""
        active = self._active()
        if on and active is not None and self._can_phase:
            found = self.session.phase(active.id)
            self.phase_strip.show()
            self.phase_strip.start(found["real"], found["imaginary"], found["zero"], found["first"])
        else:
            self._close_phase()

    def _close_phase(self):
        was = self.phase_strip.isVisibleTo(self)
        self.phase_strip.hide()
        self.phase_button.blockSignals(True)
        self.phase_button.setChecked(False)
        self.phase_button.blockSignals(False)
        if was and self._active() is not None and self._active().dimension == 1:
            self._arrange()
            self._draw_marks()

    def _phase_changed(self):
        active = self._active()
        if active is None or not self.phase_strip.isVisibleTo(self):
            return
        place = self.phase_strip.pivot
        pivot = float(active.x[len(active.x) - 1 - place if active.flipped else place])
        self.phase_strip.pivot_label.setText(f"Pivot at {pivot:.2f} ppm. Click the spectrum to move it.")
        self._arrange()
        self._draw_marks()

    def _apply_phase(self, zero, first):
        experiment_id = self.active_id
        self._close_phase()
        self.session.set_phase(experiment_id, zero, first)   # the session says "spectra" changed and the trace is read anew

    def _show_solvent(self, found):
        """Put a spectrum's NMR solvent on its button, with the session's choices in the menu.

        When the file's own record and its name disagree and nobody has settled it, the session does not compare
        the spectrum: the button then asks, in the caution's colour, and its tip says why.
        """
        button, menu, solvent = self.solvent_button, self.solvent_button.menu(), found["solvent"]
        menu.clear()
        offered = list(found["choices"])
        if solvent and all(normalize_solvent(name) != normalize_solvent(solvent) for name in offered):
            offered.append(solvent)   # one the session does not list, as the file or the chemist names it
        for name in offered:
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(bool(solvent) and normalize_solvent(name) == normalize_solvent(solvent))
        menu.addSeparator()
        menu.addAction(AS_FILED).setEnabled(found["chosen"])
        # A file's "cdcl3" is shown as the menu spells it.
        solvent = next((name for name in offered if solvent and normalize_solvent(name) == normalize_solvent(solvent)), solvent)
        set_role(button, "warning" if found["conflict"] else "ghost")
        button.setText(f"{solvent}?" if found["conflict"] else solvent or "Set the solvent")
        tip = "The NMR solvent of this spectrum. Choose another if the file names the wrong one."
        if found["conflict"]:
            tip = " ".join(found["warnings"]) + " Choose the solvent; until then this spectrum is not compared."
        elif found["chosen"]:
            tip = f"Set by you. The file says {found['from_file'] or 'nothing'}."
        button.setToolTip(tip)
        button.show()

    def _solvent_chosen(self, action):
        self.session.set_solvent(self.active_id, "" if action.text() == AS_FILED else action.text())

    def _factor(self, trace):
        """What a 1D trace's intensities are multiplied by: its tallest point is one unit at the first height."""
        return self.gain * self._gains.get(trace.id, 1.) / trace.scale

    def _placing(self, trace):
        """The transform that gives a 1D trace's curves, their intensities divided by its tallest, their height and
        baseline."""
        return QTransform(1., 0., 0., self._factor(trace) * trace.scale, 0., self._offset(trace))

    def _arrange(self):
        """Give every trace its place and height, and the view its whole extent."""
        active = self._active()
        low_x = min(float(trace.x[0]) for trace in self.traces)
        high_x = max(float(trace.x[-1]) for trace in self.traces)
        if active.dimension == 1:
            for trace in self.traces:
                # The intensities are set once, scaled to the tallest line (pyqtgraph checks and thins every point of
                # a 65,536-point trace at each setData); its height and baseline are the curve's transform, so a turn
                # of the wheel changes only that.
                curve, drawn = self._curves[trace.id][0], self._drawn(trace)
                if getattr(curve, "source", None) is not drawn:
                    curve.setData(trace.x, drawn / trace.scale)
                    curve.source = drawn
                curve.setTransform(self._placing(trace))
            top = max(self._offset(trace) for trace in self.traces) + 1.
            low = min(self._offset(trace) + min(0., float(trace.data.min()) / trace.scale) for trace in self.traces)
            # the baseline close to the axis, with room under it: about one row of the integrals'
            # labels when they are shown, else a small gap (a share of the plot, so a reflow of the window moves nothing)
            room = RATIO_ROOM if self._ratios_shown(active) else BASE_GAP
            whole = (top - low) * (1 + TOP_MARGIN) / (1 - room)
            self.canvas.view.full_range = [[low_x, high_x], [low - room * whole, top + TOP_MARGIN * (top - low)]]
            return
        for trace in self.traces:
            self._set_contours(trace)
        self.canvas.view.full_range = [[low_x, high_x], [min(float(trace.y[0]) for trace in self.traces),
                                                         max(float(trace.y[-1]) for trace in self.traces)]]
        (top_x, top_y), (side_x, side_y) = active.sides["top"], active.sides["side"]
        self._side_curves[0].setData(top_x, top_y)
        self._side_curves[1].setData(side_y, side_x)
        self.canvas.set_side_traces((top_x, top_y), (side_x, side_y))
        self.canvas._follow()

    def _set_contours(self, trace):
        for sign, curve in zip((1, -1), self._curves[trace.id]):
            lines = trace.contours[sign]
            curve.setData(lines[:, 0], lines[:, 1], connect="finite")

    def _rung(self):
        return round(math.log(self.level, LEVEL_STEP))

    def _known(self, rung):
        """Whether every map shown has the lines of every level drawn at ``rung`` (from its read or worked out since)."""
        return all((trace.id, index) in self._contours or index in trace.levels
                   for trace in self.traces if trace.dimension == 2
                   for index in ladder(rung, trace.floor, trace.contourer.maximum))

    def _recontour(self):
        """Draw every map's contours from the lowest level the wheel has set. Each level is one rung of a ladder
        (``nmr_plot.ladder``) whose lines are kept: the levels known are drawn at once; the others are worked out on
        another thread, and the levels one and two turns of the wheel away are worked out ahead."""
        rung = self._rung()
        for trace in self.traces:
            if trace.dimension != 2:
                continue
            read = trace.levels
            for index, lines in read.items():
                self._contours.setdefault((trace.id, index), lines)
            wanted = ladder(rung, trace.floor, trace.contourer.maximum)
            self._draw_rungs(trace, wanted)
            ahead = [index for step in (0, 1, -1, 2, -2) for index in ladder(rung + step, trace.floor, trace.contourer.maximum)]
            missing = list(dict.fromkeys(index for index in ahead
                                         if (trace.id, index) not in self._contours and (trace.id, index) not in self._coming))
            if missing:
                self._coming.update((trace.id, index) for index in missing)
                self._run(self._reader.contoured, trace.id,
                          lambda trace=trace, missing=missing: level_lines(trace.contourer, trace.floor, missing))

    def _draw_rungs(self, trace, wanted):
        """Draw a map's contours at the rungs ``wanted`` once every one of them is known."""
        if all((trace.id, index) in self._contours for index in wanted):
            for index in wanted:
                self._contours.move_to_end((trace.id, index))
            trace.contours = joined([self._contours[(trace.id, index)] for index in wanted])
            self._set_contours(trace)

    def _was_contoured(self, request, experiment_id, found):
        self._jobs -= 1
        if isinstance(found, Exception):
            self._coming = {key for key in self._coming if key[0] != experiment_id}
            return
        self._coming -= {(experiment_id, index) for index in found}
        for index, lines in found.items():
            self._contours[(experiment_id, index)] = lines
        while len(self._contours) > KEPT_RUNGS:   # an 8k x 2k map's level is some 100 kB of lines
            self._contours.popitem(last=False)
        trace = next((trace for trace in self.traces if trace.id == experiment_id), None)
        if trace is not None and trace.dimension == 2:
            self._draw_rungs(trace, ladder(self._rung(), trace.floor, trace.contourer.maximum))

    # ---- controls ---------------------------------------------------------------------------------------------

    def eventFilter(self, watched, event):
        if watched is self.canvas and event.type() == QEvent.Type.Resize:
            self._place_corner()
        if watched is self.canvas and event.type() == QEvent.Type.Leave:
            self._show_tip("", None)
        return super().eventFilter(watched, event)

    def _show_tip(self, tip, place):
        """Say ``tip`` beside the pointer at ``place`` (a point of the scene), or take it away when it is empty."""
        self._tip = tip
        if not tip:
            self.tip.hide()
            return
        self.tip.setText(tip)
        self.tip.adjustSize()
        spot = self.canvas.mapFromScene(place) + QPoint(14, 18)   # below and right of the pointer, as a tooltip
        room = self.canvas.rect()
        self.tip.move(max(0, min(spot.x(), room.width() - self.tip.width())),
                      max(0, min(spot.y(), room.height() - self.tip.height())))
        self.tip.show()
        self.tip.raise_()

    def _place_corner(self):
        """The corner buttons at the top right of the plot, clear of the axis on the right of a map."""
        self.corner.adjustSize()
        right = self.canvas.width() - GAP - (48 if self.canvas.dimension == 2 else 0)
        self.corner.move(right - self.corner.width(), GAP)
        self.corner.raise_()

    def _zoomed(self):
        """Whether the view shows less than the whole spectrum, or the heights or contours were changed."""
        view, active = self.canvas.view, self._active()
        if active is None or view.full_range is None:
            return False
        near = 1e-6 * max(abs(view.full_range[0][1] - view.full_range[0][0]), 1e-9)   # plain floats: this runs with every move
        moved = any(abs(a - b) > near for shown, full in zip(view.viewRange(), view.full_range) for a, b in zip(shown, full))
        return moved or self.gain != 1. or self.level != 1. or bool(self._gains)

    def _range_changed(self, *_):
        """Marks keep their size on screen, so they are placed again when the view moves.

        A method, not a lambda: Qt drops a connection to a method when the viewer goes, while a lambda stays
        connected and was called on a viewer half taken down, which corrupted memory.
        """
        self._view_moved()
        if self.reset_button.isHidden() == self._zoomed():
            self._sync_controls()

    def _sync_controls(self):
        view = self.canvas.view
        show_tool(self.tool_buttons, TOOLS, view.tool, view.zoom_mode, view.pan_axis)
        if self.reset_button.isHidden() == self._zoomed():
            self.reset_button.setVisible(self._zoomed())
            self._place_corner()
        self.back_button.setEnabled(view.history_index > 0)
        self.forward_button.setEnabled(view.history_index < len(view.history) - 1)
        active = self._active()
        one_d = active is not None and active.dimension == 1
        self.tool_buttons["integrate"].setEnabled(active is None or one_d)
        self.superimpose_button.setVisible(one_d and len(self.traces) > 1)
        owned = active is not None and bool(self._owners_for(active.id))
        if self.open_button.isHidden() == owned:
            self.open_button.setVisible(owned)
            self._place_corner()
        measured = one_d and bool((self._evidence_for(active.id) or {}).get("compounds"))
        if self.ratios_button.isHidden() == measured:
            self.ratios_button.setVisible(measured)
            self._place_corner()
        self.phase_button.setVisible(self._can_phase)

    def _set_superimposed(self, superimposed):
        self.superimposed = superimposed
        active = self._active()
        if active is not None and active.dimension == 1:
            self._arrange()
            self.canvas.view.setYRange(*self.canvas.view.full_range[1], padding=0)
            self._draw_marks()

    def _set_predicted(self, shown):
        self.show_predicted = shown
        self._draw_marks()

    def _set_only_open(self, shown):
        self.only_open = shown
        self._draw_marks()
        if shown:
            self._open_list = self._collect_open_signals()
            self._open_index = 0
        self._update_open_stepper()

    def _owners_for(self, experiment_id):
        """The session's ``signal_owners``, worked out on its worker thread: [] until ``changed("owners")`` brings them."""
        if experiment_id not in self._owners:
            try:
                found = self.session.signal_owners(experiment_id, wait=False)
            except StoreError:   # the experiment was closed while a redraw was still waiting
                return []
            if found is None:
                return []
            self._owners[experiment_id] = found
        return self._owners[experiment_id]

    def _owner_ink(self, item):
        return marker(self._markers[item["owner"]]).colour if item["kind"] == "compound" and item["owner"] in self._markers \
            else OWNER_INK.get(item["kind"], OWNER_INK["medium"])

    def _draw_owners(self, active):
        """Each picked peak in its owner's colour: a compound's marker colour, the medium grey, a satellite or artifact
        light grey, an open signal red. On a 1D trace the trace itself is coloured about the peak; on a map a dot marks
        it (a compound's cross-peaks carry their markers already). With "Only open", only the open ones.

        A pan keeps the curves (every view move redraws the other marks): rebuilt on every move, over the whole trace,
        they took about two thirds of each step (138 -> 39 ms a pan step on the shipped example). A zoom thins them as
        the trace is thinned (``thinned``): a 1.8 px line stroked through every point cost more than the rest of a frame."""
        everyone = self._owners_for(active.id)
        step = 1
        if active.dimension == 1 and len(active.x) > 1:   # points of the trace per half pixel, as pyqtgraph thins it
            step = max(1, int(self.canvas.view.viewPixelSize()[0] / 2 / float(active.x[1] - active.x[0])))
        # the very trace data and list of owners drawn (held, so compared by identity), and what places and colours them
        key = (active.data, everyone, self.only_open, tuple(sorted(self._markers.items())), step, tuple(sorted(self._shown)),
               self.structure_id)
        phasing = self.phase_strip.isVisibleTo(self)   # the trace changes under the same key
        if (not phasing and self._owner_key is not None and all(a is b for a, b in zip(key[:2], self._owner_key[:2]))
                and key[2:] == self._owner_key[2:]):
            if active.dimension == 1:   # the wheel's height or the stacking moved the trace: they move with it
                for item in self._owner_items:
                    item.setTransform(self._placing(active))
            return
        # The 1D curves are set anew on the items already drawn (the wheel's height and a zoom change the key).
        spare = [item for item in self._owner_items if isinstance(item, pg.PlotCurveItem)] if active.dimension == 1 else []
        self._owner_items = [item for item in self._owner_items if item not in spare]
        self._clear_owners()
        self._owner_key = key
        try:
            self._place_owners(active, everyone, spare, step)
        finally:
            for item in spare:
                self.canvas.plot.removeItem(item)

    def _visible_owner(self, item):
        """Whether a picked peak's owner colour is drawn (with nothing ticked or selected no colours,
        the medium's grey kept): a compound's when it is ticked or selected, an open signal's red only with "Only
        open", which leaves nothing else; the medium's and an artifact's always."""
        if self.only_open:
            return item["kind"] == "open"
        if item["kind"] == "compound":
            return item["owner"] in self._shown or item["owner"] == self.structure_id
        return item["kind"] != "open"

    def _place_owners(self, active, everyone, spare, step):
        # every line the picker took (a floor on the noise, none relative to another line)
        owners = [item for item in everyone if self._visible_owner(item)]
        if not owners:
            return
        if active.dimension == 2:
            dots = [item for item in owners if item["kind"] != "compound" and len(item["position"]) > 1]
            if dots:
                self._own(pg.ScatterPlotItem([item["position"][0] for item in dots], [item["position"][1] for item in dots], size=6,
                                             pen=pg.mkPen(None), brush=[pg.mkBrush(self._owner_ink(item)) for item in dots])).setZValue(5)
            return
        half = OWNER_HALF.get(active.isotopes[0], .01)
        y = self._drawn(active) / active.scale   # placed as the trace is, by the same transform
        by_ink = {}
        for item in owners:   # the selected compound's lines stand out: thicker, the other compounds' faded
            chosen = item["kind"] == "compound" and item["owner"] == self.structure_id
            faded = bool(self.structure_id) and item["kind"] == "compound" and not chosen
            ink = self._owner_ink(item)
            by_ink.setdefault((lighter(ink) if faded else ink, SELECTED_WIDTH if chosen else 1.8), []).append(item["position"][0])
        for order, ((ink, width), places) in enumerate(sorted(by_ink.items(), key=lambda pair: pair[0][1])):
            inside = np.zeros(active.x.size, dtype=bool)
            for ppm in places:
                low, high = np.searchsorted(active.x, [ppm - half, ppm + half])
                inside[low:high] = True
            if spare:
                curve = spare.pop()
                self._owner_items.append(curve)
            else:
                curve = self._own(pg.PlotCurveItem())
            curve.still_pen = pg.mkPen(ink, width=width)   # one pixel wide while the view moves (``canvas.pen``)
            curve.setData(*thinned(active.x, y, inside, step), pen=self.canvas.pen(curve.still_pen), connect="finite")
            curve.setTransform(self._placing(active))
            curve.setZValue(2 + order / 1000)   # overlapping colours stack the same way whichever item a redraw reuses
            curve.owners = len(places)   # how many peaks it colours (and what tells it from the other curves drawn)

    def _own(self, item):
        self.canvas.plot.addItem(item, ignoreBounds=True)
        self._owner_items.append(item)
        return item

    def _clear_owners(self):
        for item in self._owner_items:
            self.canvas.plot.removeItem(item)
        self._owner_items, self._owner_key = [], None

    def _set_ratios(self, shown):
        self.show_ratios = shown
        self._make_room()
        self._draw_marks()

    def _ratios_shown(self, trace):
        """Whether the app's integrals are drawn on a trace: a 1D trace with measured amounts, while they are shown."""
        return self.show_ratios and trace is not None and trace.dimension == 1 and bool(
            (self._evidence_for(trace.id) or {}).get("compounds"))

    def _evidence_for(self, experiment_id):
        if experiment_id not in self._evidence:
            try:
                found = self.session.ratio_evidence(experiment_id)
            except StoreError:   # the experiment was closed while a redraw was still waiting
                return None
            # while the amounts are measured again after a window was dragged (25 s on a real crude), the dragged
            # window stays drawn and says so; a measurement that never comes back is not waited for past HOLD_S
            held_at, held = self._held.get(experiment_id, (0., None))
            if found is not None or time.monotonic() - held_at > HOLD_S:
                self._held.pop(experiment_id, None)
            self._evidence[experiment_id] = held if found is None and experiment_id in self._held else found
        return self._evidence[experiment_id]

    def _make_room(self):
        """Keep room under the baseline for the integrals' labels, or give it back, when they come or go; a view
        that showed the bottom of the traces is moved with it (not a step of undo)."""
        active = self._active()
        if active is None or active.dimension != 1:
            return
        view = self.canvas.view
        before = view.full_range[1][0]
        self._arrange()
        after = view.full_range[1][0]
        low, high = view.viewRange()[1]
        if after != before and low <= before + 1e-9:
            self._quietly(lambda: view.setYRange(after, high, padding=0))

    def _fitted(self):
        self._clear_timer.stop()   # the click before this was the first half of a double-click: the selection stays
        self.gain, self._gains = 1., {}
        if self.level != 1.:
            self.level = 1.
            self._recontour()
        if self._active() is not None and self._active().dimension == 1:
            self._arrange()
        self._sync_controls()

    def _wheeled(self, factor, own):
        """The wheel: taller or lower 1D traces (with Shift only the active one), or a map's lowest contour level."""
        active = self._active()
        if active is None:
            return
        if active.dimension == 2:   # whole rungs of the contour ladder, never below three times the noise
            exponent = math.log(self.level, LEVEL_STEP) - math.log(factor, LEVEL_STEP) + self._wheel_rest
            rung = int(np.clip(round(exponent), LOWEST_RUNG, HIGHEST_RUNG))
            self._wheel_rest = exponent - rung if LOWEST_RUNG < round(exponent) < HIGHEST_RUNG else 0.
            self.level = LEVEL_STEP ** rung
            if self._known(rung):
                self._contour_timer.stop()
                self._recontour()
            else:
                self._contour_timer.start()
            self._sync_controls()
            return
        if own:
            self._gains[active.id] = self._gains.get(active.id, 1.) * factor
        else:
            self.gain *= factor
        self.canvas.moved()   # the traces change height with every step: stroked, not kept as pictures, meanwhile
        self._arrange()
        self._view_moved()
        self._sync_controls()

    def _key(self, key):
        if key == "escape":   # in full screen the shortcut answers Esc first and returns from it
            self.session.clear_selection()   # every piece drops what it shows of the selection (_selection_cleared here)
        elif key in ("up", "down") and len(self.traces) > 1:
            index = self.traces.index(self._active()) + (1 if key == "up" else -1)
            if 0 <= index < len(self.traces):
                self.session.select_spectrum(self.traces[index].id)
        elif key == "delete" and self.selected:
            picked = next((mark for mark in self.marks if mark["kind"] == "pick"
                           and self._close(mark["peak"], self.selected[1])), None)
            if picked:
                self.session.remove_peak(picked["id"])

    # ---- what the session says --------------------------------------------------------------------------------

    def _changed(self, kind):
        if kind == "spectra":
            self._read.clear()
            self._contours.clear()
            self._kept = self._chemist_marks()   # what went with a removed spectrum is not a step of its own
        if kind in ("assignments", "peaks"):
            self._marks_changed()
        if kind == "nmr integrals" and self.active_id:
            self._read_integrals(self.active_id)
            self._marks_timer.start()
        if kind in ("spectra", "structures", "results"):
            self._predictions.clear()
        if kind in ("spectra", "timepoints", "structures", "results", "assignments", "owners"):   # the amounts were measured again, or may have been
            if kind != "owners":
                self._evidence.clear()
            self._owners.clear()
            if kind in ("structures", "results"):
                self._make_room()
            if kind in ("structures", "results", "owners"):   # "Only open" is offered once a spectrum has owners
                self._sync_controls()
        if kind in ("structures", "results", "shown structures"):
            rows = self.session.structures()
            self._names = {item["id"]: item["name"] for item in rows}
            self._markers = {item["id"]: item["marker"] for item in rows}   # a compound's number in the theme
            self._shown = {item["id"] for item in rows if item["shown"]}    # ticked in the bank, or the app's own choice
        if kind in ("spectra", "timepoints", "shown"):   # "shown" is said of the timepoints that are stacked
            self.show_spectrum(self.session.selected_spectrum())
        elif kind in ("structures", "results", "shown structures", "assignments", "peaks", "owners", "questions"):
            self._marks_timer.start()   # "questions": a kept question's "?" came, or its basis was read again

    def _selection_cleared(self):
        """Esc, wherever the keys were in the workbench: the selected peak's band, circle and shift go (a found
        peak is shown the same way), and so do lit atoms, a measured distance, the cross-hair with its readouts (back
        at the next move of the pointer) and the line saying what a search found."""
        self.selected, self.distances, self.highlight = None, [], ("", frozenset())
        for line in self._cross:
            line.hide()
        self._notice_timer.stop()
        self.notice.hide()
        self._draw_marks()

    def _structure_selected(self, candidate_id):
        self.structure_id = candidate_id
        self._draw_marks()

    def _atoms_highlighted(self, candidate_id, atoms):
        self.highlight = (candidate_id, frozenset(int(atom) for atom in atoms))
        self._draw_marks()

    def copy_figure(self):
        """Render the current spectrum canvas cleanly at 2x resolution onto the OS clipboard."""
        from PySide6.QtGui import QImage
        size = self.canvas.size()
        if size.width() <= 0 or size.height() <= 0:
            return None
        image = QImage(size.width() * 2, size.height() * 2, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(2.0)
        image.fill(QColor("#ffffff"))
        overlays = [w for w in (self.corner, self.tip, getattr(self, "ask_region_button", None),
                                getattr(self, "open_stepper", None)) if w is not None and w.isVisible()]
        cross_vis = [line.isVisible() for line in self._cross]
        for w in overlays:
            w.hide()
        for line in self._cross:
            line.setVisible(False)
        painter = QPainter(image)
        try:
            self.canvas.render(painter)
        finally:
            painter.end()
            for w in overlays:
                w.show()
            for line, vis in zip(self._cross, cross_vis):
                line.setVisible(vis)
        QApplication.clipboard().setImage(image)
        if hasattr(self, "notice"):
            self.notice.setText("Copied spectrum figure to clipboard")
            self.notice.show()
        return image

    def _collect_open_signals(self) -> list[tuple[str, dict]]:
        """Collect open NMR signals for the active spectrum, high-to-low ppm."""
        active = self._active()
        if active is None:
            return []
        comp = self.session.composition(wait=False) or {}
        found = []
        for item in comp.get("open_signals") or []:
            if item.get("experiment_id") == active.id and item.get("signal", {}).get("ppm") is not None:
                sig = item["signal"]
                found.append((active.id, {"ppm": float(sig["ppm"]), "ppm2": sig.get("ppm2")}))
        if not found:
            owners = self._owners.get(active.id) or []
            seen_ppms: list[float] = []
            for item in sorted((o for o in owners if o.get("kind") == "open" and o.get("ppm") is not None),
                               key=lambda o: -float(o["ppm"])):
                ppm = float(item["ppm"])
                if not any(abs(ppm - p) < 0.03 for p in seen_ppms):
                    seen_ppms.append(ppm)
                    found.append((active.id, {"ppm": ppm, "ppm2": item.get("ppm2")}))
        return found

    def _on_open_stepped(self, experiment_id: str, peak: dict, index: int, total: int):
        if "ppm" not in peak:
            return
        self._open_list = self._collect_open_signals() or [(experiment_id, dict(peak))]
        self._open_index = max(0, min(index, len(self._open_list) - 1))
        self._open_stepper_active = True
        self._update_open_stepper()

    def _update_open_stepper(self):
        if not (self.only_open or self._open_stepper_active):
            self.open_stepper.hide()
            return
        if not self._open_list:
            self._open_list = self._collect_open_signals()
        if not self._open_list:
            self.open_stepper.hide()
            return
        self._open_index %= len(self._open_list)
        self.open_step_label.setText(f"Open {self._open_index + 1} / {len(self._open_list)}")
        self.open_stepper.adjustSize()
        ask_btn = getattr(self, "ask_region_button", None)
        y = 42 if (ask_btn is not None and ask_btn.isVisible()) else 10
        self.open_stepper.move(12, y)
        self.open_stepper.raise_()
        self.open_stepper.show()

    def _step_open(self, delta: int):
        if not self._open_list:
            self._open_list = self._collect_open_signals()
        if not self._open_list:
            return
        self._open_index = (self._open_index + delta) % len(self._open_list)
        exp_id, peak = self._open_list[self._open_index]
        self._update_open_stepper()
        self.session.jump_to_signal(exp_id, peak)

    def _ask_open_current(self):
        if not self._open_list:
            return
        exp_id, peak = self._open_list[self._open_index % len(self._open_list)]
        self.question_shown.emit(consult_widgets.ask_about(self.session, exp_id, dict(peak), self.window()))

    def _hide_open_stepper(self):
        self._open_stepper_active = False
        self.open_stepper.hide()
        if self.only_open:
            self.open_button.setChecked(False)

    def _update_ask_region_button(self):
        """Show a floating pill on the canvas when a 1D or 2D region is dragged so the chemist can ask the LLM in one click."""
        btn = getattr(self, "ask_region_button", None)
        if btn is None:
            btn = self.ask_region_button = QPushButton(self.canvas)
            btn.setObjectName("ask_region_button")
            btn.setStyleSheet(
                "QPushButton#ask_region_button {"
                " background-color: #2563eb; color: white; border: none; border-radius: 12px;"
                " padding: 4px 12px; font-size: 11px; font-weight: 600; }"
                "QPushButton#ask_region_button:hover { background-color: #1d4ed8; }"
            )
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(self._ask_selected_region)
            btn.hide()
        selected = self.selected[1] if self.selected and self.selected[0] == self.active_id else None
        if not selected or not selected.get("range"):
            btn.hide()
            return
        low, high = sorted(float(v) for v in selected["range"])
        if selected.get("range2"):
            l2, h2 = sorted(float(v) for v in selected["range2"])
            span = f"{low:.2f}–{high:.2f} / {l2:.1f}–{h2:.1f} ppm"
        else:
            span = f"{low:.2f}–{high:.2f} ppm"
        prefix = "Add " if consult_widgets.asking(self.session) else "Ask about "
        suffix = " to question" if consult_widgets.asking(self.session) else "…"
        btn.setText(f"{prefix}{span}{suffix}")
        btn.adjustSize()
        btn.move(12, 10)
        btn.raise_()
        btn.show()

    def _ask_selected_region(self):
        if self.selected and self.selected[0] == self.active_id and self.selected[1].get("range"):
            self.question_shown.emit(
                consult_widgets.ask_about(self.session, self.active_id, dict(self.selected[1]), self.window())
            )
            self._update_ask_region_button()

    def _selected_region_at(self, x, y):
        selected = self.selected[1] if self.selected and self.selected[0] == self.active_id else None
        if not selected or not selected.get("range"):
            return None
        low, high = sorted(float(v) for v in selected["range"])
        if not (low <= x <= high):
            return None
        if selected.get("range2"):
            l2, h2 = sorted(float(v) for v in selected["range2"])
            if not (l2 <= y <= h2):
                return None
        return dict(selected)

    def _peak_selected(self, experiment_id, peak):
        """A peak was chosen, here or in a compound's details in the bank: mark it and make sure it can be seen."""
        if "ppm" not in peak:
            if not peak and self.selected:   # an empty peak: none is selected any more
                self.selected = None
                self._draw_marks()
            self._update_ask_region_button()
            return
        self.selected = (experiment_id, dict(peak))
        if experiment_id != self.active_id:   # a signal of another spectrum: that spectrum is shown first
            if any(item["id"] == experiment_id and item["dimension"] in (1, 2) for item in self.session.experiments()):
                self._sought = True
                self.session.select_spectrum(experiment_id)
            self._update_ask_region_button()
            return
        self._bring_into_view()
        self._draw_marks()
        self._update_ask_region_button()

    def _focused(self, ranges):
        """Show a compound's signals (``Session.focus``): the view spans them with a margin, on the spectrum shown when it
        has some, else on the first of the timepoint's spectra that has. Back returns to where it was."""
        active = self._active()
        if active is None or not ranges:
            return
        if self.active_id not in ranges:
            other = next((experiment_id for experiment_id in ranges if any(item["id"] == experiment_id for item, _ in self._rows)), None)
            if other is not None:
                self.session.select_spectrum(other)   # the zoom follows once that spectrum is drawn
                self._pending_focus = ranges
            return
        view, wanted = self.canvas.view, ranges[self.active_id]
        moved = []
        for (low, high), isotope in zip(wanted, active.isotopes):
            margin = max(.15 * (high - low), FOCUS_MARGIN.get(isotope, .2))
            moved.append([low - margin, high + margin])
        view.setRange(xRange=moved[0], yRange=moved[1] if active.dimension == 2 and len(moved) > 1 else view.full_range[1], padding=0)
        self._quietly(view.remember)

    def _bring_into_view(self):
        """Move the view just enough to hold the selected peak: its width is kept, and Back returns to where it was."""
        active, view, peak = self._active(), self.canvas.view, self.selected[1]
        wanted = [peak.get("range") or [peak["ppm"]] * 2]
        if active.dimension == 2:
            wanted.append(peak.get("range2") or [peak["ppm2"]] * 2)
        ranges = [list(axis) for axis in view.viewRange()]
        moved = []
        for (low, high), (start, end) in zip(wanted, ranges):
            width = max(end - start, 1.25 * (high - low))   # a region wider than the view is shown whole
            middle = (low + high) / 2
            moved.append([start, end] if start <= low and high <= end else [middle - width / 2, middle + width / 2])
        if moved != ranges[:len(moved)]:
            view.setRange(xRange=moved[0], yRange=moved[1] if len(moved) > 1 else ranges[1], padding=0)
            self._quietly(view.remember)   # Back returns; Ctrl+Z takes back what the chemist did, not this

    # ---- the mouse --------------------------------------------------------------------------------------------

    def _moved(self, place):
        active, view = self._active(), self.canvas.view
        dragged = self.canvas.scene().dragButtons
        if dragged and (view.tool == "pan" or view.space_pan or Qt.MouseButton.MiddleButton in dragged):
            return   # the spectrum moves with the pointer: the cross-hair stays on the shift it was grabbed at
        inside = active is not None and view.sceneBoundingRect().contains(place)
        for index, line in enumerate(self._cross):   # the line across only on a map (shown and hidden again per move,
            line.setVisible(inside and (index in (0, 2) or active.dimension == 2))   # it repainted the whole plot)
        pointing = inside and not dragged   # no tips during a drag
        under = self._mark_at(place) if pointing else None
        tip = self.tip_text(under) if under else ""
        if pointing and not tip:   # over a shaded integral or its label: where the compound's ratio comes from
            tip = self._ratio_tip(view.mapSceneToView(place))
        if tip != self._tip:   # a marker under the pointer names its compound beside the pointer
            self._show_tip(tip, place)
        if under and under.get("kind") == "assignment" and under.get("candidate_id") and under.get("atom_ids"):
            new_owner = (under["candidate_id"], tuple(sorted(int(a) for a in under["atom_ids"])))
        else:
            new_owner = ("", ())
        prev_owner = getattr(self, "_hover_owner", ("", ()))
        if new_owner != prev_owner:
            self._hover_owner = new_owner
            self.session.highlight_atoms(new_owner[0], list(new_owner[1]))
        if not inside:
            return
        point = view.mapSceneToView(place)
        on_edge = pointing and not view.space_pan and view.tool != "pan" and self._edge_at(point.x(), point.y()) is not None
        if on_edge != self._on_edge:   # an integral's end that a drag would move
            self._on_edge = on_edge
            if on_edge:
                view.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                view.update_cursor()
        self._cross[0].setValue(point.x())
        self._cross[2].setValue(point.x())
        if active.dimension == 2:
            self._cross[1].setValue(point.y())
            self._cross[3].setValue(point.y())

    def _distance_text(self, ends):
        active = self._active()
        if active is None:
            return ""
        parts = []
        for index in range(active.dimension):
            apart = abs(ends[1][index] - ends[0][index])
            frequency = active.frequencies[index]
            name = ISOTOPES.get(active.isotopes[index], active.isotopes[index])
            parts.append(f"Δ {name} {apart:.4f} ppm" + (f" = {apart * frequency:.2f} Hz" if frequency else ""))
        return "   ".join(parts)

    def _close(self, first, second):
        """Whether two peaks are the same place on the active trace: within its line spacing, or one inside the other's region."""
        active = self._active()
        for key, bounds, axis in (("ppm", "range", active.x), ("ppm2", "range2", active.y)):
            a, b = first.get(key), second.get(key)
            if a is None or b is None:
                continue
            inside = any(peak.get(bounds) and peak[bounds][0] <= other <= peak[bounds][1]
                         for peak, other in ((first, b), (second, a)))
            if not inside and abs(a - b) > 2.5 * float(axis[1] - axis[0]):
                return False
        return True

    def _places(self, peak):
        """Where a peak is drawn on the active map: a peak between like nuclei shows on both sides of the diagonal."""
        active = self._active()
        if active.dimension == 1:
            return [(peak["ppm"], None)]
        here = (peak["ppm"], peak["ppm2"])
        return [here, here[::-1]] if active.isotopes[0] == active.isotopes[1] and here[0] != here[1] else [here]

    def _peak_at(self, x, y):
        """The peak a click means: the marker under the pointer, else a picked or assigned peak within reach (of any
        compound, shown or not), else the peak top under the pointer, else None."""
        active, view = self._active(), self.canvas.view
        px, py = view.viewPixelSize()
        under = self._mark_at(view.mapViewToScene(QPointF(x, y)))
        near = [(0., under["peak"])] if under and under["kind"] != "predicted" else []
        known = [mark["peak"] for mark in self.marks if mark["kind"] == "pick"]
        for peak in known + [row["peak"] for row in self.session.assignments(experiment_id=self.active_id)]:
            for place_x, place_y in self._places(peak):
                apart = abs(place_x - x) / px if place_y is None else float(np.hypot((place_x - x) / px, (place_y - y) / py))
                near.append((apart, peak))
        if near and min(near, key=lambda pair: pair[0])[0] <= REACH:
            peak = min(near, key=lambda pair: pair[0])[1]
            return {key: peak.get(key) for key in ("ppm", "ppm2", "range", "range2") if key in ("ppm", "ppm2") or peak.get(key)}
        column = int(np.clip(np.searchsorted(active.x, x), 0, len(active.x) - 1))
        reach = max(2, int(REACH * px / float(active.x[1] - active.x[0])))
        if active.dimension == 1:
            top = nearest_peak(active.data, column, reach, max(5 * active.noise, 1e-6 * active.scale))
            return None if top is None else {"ppm": float(active.x[top]), "ppm2": None}
        row = int(np.clip(np.searchsorted(active.y, y), 0, len(active.y) - 1))
        reach = (max(2, int(REACH * py / float(active.y[1] - active.y[0]))), reach)
        top = nearest_peak_2d(active.data, row, column, reach, active.floor * self.level)
        return None if top is None else self._map_peak(active, float(active.x[top[1]]), float(active.y[top[0]]))

    @staticmethod
    def _map_peak(trace, x, y):
        """A cross-peak as the session keeps it: between like nuclei the larger shift comes first."""
        if trace.isotopes[0] == trace.isotopes[1] and x < y:
            x, y = y, x
        return {"ppm": x, "ppm2": y}

    def _clicked(self, x, y, right):
        active = self._active()
        if active is None:
            return
        if right:
            actions = self.menu_actions(x, y)
            if actions:
                menu = QMenu(self)
                for text, action in actions:
                    menu.addAction(text, action)
                menu.exec(QCursor.pos())
            return
        under = self._mark_at(self.canvas.view.mapViewToScene(QPointF(x, y)))
        if under and under["kind"] == "asked":   # a kept question's "?": its answer opens again
            self.session.open_question(under["record_id"])
            return
        if self.phase_strip.isVisibleTo(self):   # while phasing, a click says where the first order turns about
            place = int(np.clip(np.searchsorted(active.x, x), 0, len(active.x) - 1))
            self.phase_strip.set_pivot(len(active.x) - 1 - place if active.flipped else place)
            return
        peak = self._peak_at(x, y)
        if active.dimension == 1 and len(self.traces) > 1 and not self.superimposed:
            # A click on another trace makes it the active one. A tall line of the active trace reaches into the
            # traces above it, so a click anywhere between its baseline and its tip still means that line.
            base, reach = self._offset(active), REACH * self.canvas.view.viewPixelSize()[1]
            tip = self._height(active, peak["ppm"]) if peak else base
            under = self.traces[int(np.clip(np.floor(y), 0, len(self.traces) - 1))]
            if under is not active and not min(base, tip) - reach <= y <= max(base, tip) + reach:
                self.session.select_spectrum(under.id)
                return
        if self.canvas.view.tool == "pick":
            peak = peak or ({"ppm": x, "ppm2": None} if active.dimension == 1 else self._map_peak(active, x, y))
            self._pick(peak)
        if peak:
            self._clear_timer.stop()
            self._select(peak)
        else:
            self._clear_timer.start()

    def _pick(self, peak):
        if not any(mark["kind"] == "pick" and self._close(mark["peak"], peak) for mark in self.marks):
            self.session.add_peak(self.active_id, self._as_kept(peak))

    def _as_kept(self, peak):
        """A picked peak as the analysis reads it: its height, its nucleus (a map: its kind),
        and the referencing it was picked on, ``reference_ppm`` = [1H or 1D shift, 13C shift of a map, else 0], so
        that it moves with the spectrum when the analysis re-references it."""
        from ...processed_spectra import current_processing
        active = self._active()
        column = int(np.clip(np.searchsorted(active.x, peak["ppm"]), 0, len(active.x) - 1))
        if active.dimension == 1:
            height, nucleus = float(active.data[column]), active.isotopes[0]
        else:
            row = int(np.clip(np.searchsorted(active.y, peak["ppm2"]), 0, len(active.y) - 1))
            if active.isotopes[0] == active.isotopes[1] and peak["ppm"] != float(active.x[column]):   # kept larger shift first
                row = int(np.clip(np.searchsorted(active.y, peak["ppm"]), 0, len(active.y) - 1))
                column = int(np.clip(np.searchsorted(active.x, peak["ppm2"]), 0, len(active.x) - 1))
            height = float(active.data[row, column])
            nucleus = next((item["kind"] for item in self.session.experiments() if item["id"] == active.id), "")
        processing = current_processing(self.session.store, active.id) or {}
        reference = [float(processing.get("alignment_ppm") or 0.), float(processing.get("carbon_alignment_ppm") or 0.)]
        return dict(peak, height=height, nucleus=nucleus, reference_ppm=reference)

    def _select(self, peak):
        """Tell the session which peak is selected and what is assigned to it: the structure bank opens those
        structures and lights their atoms, whether their markers are shown here or not."""
        rows = self.session.assignments(experiment_id=self.active_id)
        peak = dict(peak, assigned=[{key: row[key] for key in ("id", "candidate_id", "atom_ids", "by")}
                                    for row in rows if same_peak(row["peak"], peak, row.get("isotopes", ()))])
        self.session.select_peak(self.active_id, peak)   # comes back through _peak_selected, which marks it

    def _deselect(self):
        """No peak is selected any more, here or in the bank: the session is told an empty peak."""
        if self.active_id:
            self.session.select_peak(self.active_id, {})

    def _dragged(self, tool, x0, y0, x1, y1, finished):
        active = self._active()
        if active is None:
            return
        if tool == "edge":
            self._edge_dragged(self.canvas.view.edge, x1, finished)
            return
        if tool == "measure":
            ends = [(x0, y0), (x1, y1)]
            if finished and active.dimension == 1:   # a distance between two peaks is read from their tops
                ends = [((self._peak_at(x, y) or {"ppm": x})["ppm"], y) for x, y in ends]
            self.distances = [ends]
            self._draw_marks()
            return
        if not finished:
            return
        (low, high), (low2, high2) = sorted((x0, x1)), sorted((y0, y1))
        first, last = np.searchsorted(active.x, [low, high])
        if last - first < 1:
            return
        if active.dimension == 2:
            rows = slice(*np.searchsorted(active.y, [low2, high2]))
            part = np.abs(active.data[rows, first:last])
            if not part.size or tool == "integrate":
                return
            row, column = np.unravel_index(int(np.argmax(part)), part.shape)
            peak = self._map_peak(active, float(active.x[first + column]), float(active.y[rows.start + row]))
            if tool == "pick":
                self._pick(peak)
            else:
                swapped = peak["ppm"] != float(active.x[first + column])
                self._select(dict(peak, range=[low2, high2] if swapped else [low, high],
                                  range2=[low, high] if swapped else [low2, high2]))
        elif tool == "select":
            top = first + int(np.argmax(np.abs(active.data[first:last])))
            self._select({"ppm": float(active.x[top]), "ppm2": None, "range": [float(low), float(high)]})
        elif tool == "pick":   # one change for the whole drag (``Session.add_peaks``)
            found = [{"ppm": float(active.x[index]), "ppm2": None} for index in peaks_between(active.x, active.data, low, high, active.noise)]
            new = [peak for peak in found if not any(mark["kind"] == "pick" and self._close(mark["peak"], peak) for mark in self.marks)]
            # the distance between neighboring picked peaks in the range, as the measure tool reads it: one readout
            # per gap reads every J of a multiplet (the outermost pair would give only the sum)
            shifts = sorted({mark["peak"]["ppm"] for mark in self.marks if mark["kind"] == "pick" and low <= mark["peak"]["ppm"] <= high}
                            | {peak["ppm"] for peak in new}, reverse=True)
            self.distances = [((a, y0), (b, y0)) for a, b in zip(shifts, shifts[1:])]
            self.session.add_peaks(self.active_id, [self._as_kept(peak) for peak in new])
            self._draw_marks()
        elif tool == "integrate":
            now = self.integrals.get(active.id) or {"regions": [], "reference": 0, "value": 1.}
            self._set_integrals(active.id, dict(now, regions=[*now["regions"], {"low": float(low), "high": float(high)}]))

    # ---- integrals, kept with the experiment ------------------------------------------------------------------

    def _edge_at(self, x, y):
        """The end of an integral within ``EDGE_PX`` of a place on the active 1D trace, nearest first: one of the
        chemist's integrals (``{"kind": "integral", "index", "side"}``) or a window behind a ratio
        (``{"kind": "ratio", "signal", "compound", "side"}``, under its box or bracket). None elsewhere."""
        active = self._active()
        if active is None or active.dimension != 1:
            return None
        px, py = self.canvas.view.viewPixelSize()
        found = []
        for index, region in enumerate((self.integrals.get(active.id) or {}).get("regions", [])):
            found += [(abs(x - region[side]), {"kind": "integral", "index": index, "side": side}) for side in ("low", "high")]
        base = self._offset(active)
        if base - 10 * py <= y:   # the app's windows: from the bracket under the baseline up
            for signal, compound in self._ratio_regions:
                found += [(abs(x - signal[side]), {"kind": "ratio", "signal": signal, "compound": compound, "side": side})
                          for side in ("low", "high")]
        near = [item for item in found if item[0] <= EDGE_PX * px]
        return dict(min(near, key=lambda item: item[0])[1]) if near else None

    def _edge_dragged(self, edge, x, finished):
        """Move the dragged end to ``x`` (never past the other end), drawn as it moves; on release the chemist's
        integral is changed (a step of undo), or the app's window is kept as the chemist's for that signal and the
        amounts are measured again (``session.set_ratio_window``)."""
        active = self._active()
        if edge["kind"] == "integral":
            now = self.integrals.get(active.id)
            region = now["regions"][edge["index"]]
            if "before" not in edge:
                edge["before"] = copy.deepcopy(now)
        else:
            region = edge["signal"]
            if "before" not in edge:
                edge["before"] = (region["low"], region["high"])
        step = 2 * abs(float(active.x[1] - active.x[0]))
        region[edge["side"]] = min(x, region["high"] - step) if edge["side"] == "low" else max(x, region["low"] + step)
        if not finished:
            self._draw_marks()
            return
        if edge["kind"] == "integral":
            if now != edge["before"]:
                after = copy.deepcopy(now)
                self.integrals[active.id] = edge["before"]   # _set_integrals reads what it was for undo
                self._set_integrals(active.id, after)
            return
        evidence = self._evidence.get(active.id)
        if evidence is None or (region["low"], region["high"]) == edge["before"]:
            return
        region["pending"] = True
        self._held[active.id] = (time.monotonic(), evidence)
        place = (evidence["sample_id"], edge["compound"]["id"], region["key"])
        before = self.session.ratio_window(*place)
        self._push({"kind": "window", "experiment": active.id, "place": place, "before": before,
                    "after": [region["low"], region["high"]]})
        self.session.set_ratio_window(*place, [region["low"], region["high"]])

    def _read_integrals(self, experiment_id):
        found = self.session.nmr_integrals(experiment_id)
        if found:
            self.integrals[experiment_id] = found
        else:
            self.integrals.pop(experiment_id, None)

    def _set_integrals(self, experiment_id, value):
        """Change one spectrum's integrals: kept with the experiment, and a step of undo."""
        before = self.integrals.get(experiment_id)
        if not value["regions"]:
            value = None
        elif value["reference"] >= len(value["regions"]):   # the reference was removed: the first one counts
            value = dict(value, reference=0, value=1.)
        self._push({"kind": "integrals", "experiment": experiment_id, "before": before, "after": value})
        self._write_integrals(experiment_id, value)

    def _write_integrals(self, experiment_id, value):
        if value:
            self.integrals[experiment_id] = value
        else:
            self.integrals.pop(experiment_id, None)
        self.session.set_nmr_integrals(experiment_id, value)   # says "nmr integrals", which redraws
        self._draw_marks()

    def areas(self, experiment_id):
        """The area of each integral of a spectrum that is drawn, in the order they were made."""
        trace = next((trace for trace in self.traces if trace.id == experiment_id), None)
        regions = (self.integrals.get(experiment_id) or {}).get("regions", [])
        return [integral(trace.x, trace.data, region["low"], region["high"]) for region in regions] if trace else []

    def integral_value(self, experiment_id, index):
        """An integral in H, against the one the chemist set (the first one, as 1.00, until the chemist says)."""
        found, areas = self.integrals[experiment_id], self.areas(experiment_id)
        unit = areas[found["reference"]] / found["value"]
        return areas[index] / unit if unit else 0.

    def count_as(self, index, protons):
        """Say how many H the active trace's integral ``index`` stands for; the others follow."""
        now = self.integrals[self.active_id]
        self._set_integrals(self.active_id, dict(now, reference=index, value=float(protons)))

    def _ask_count(self, index):
        protons, ok = QInputDialog.getDouble(self, "Set integral", "Number of H this integral stands for:",
                                             round(self.integral_value(self.active_id, index), 2), .01, 1000., 2)
        if ok:
            self.count_as(index, protons)

    def remove_integral(self, index):
        now = self.integrals[self.active_id]
        regions = [region for place, region in enumerate(now["regions"]) if place != index]
        reference = now["reference"] - (index < now["reference"])
        self._set_integrals(self.active_id, dict(now, regions=regions, reference=reference,
                                                 value=now["value"] if index != now["reference"] else 1.))

    def _reset_window(self, place):
        self._push({"kind": "window", "experiment": self.active_id, "place": place,
                    "before": self.session.ratio_window(*place), "after": None})
        self.session.set_ratio_window(*place, None)

    def menu_actions(self, x, y):
        """What a right-click at a place offers, as (words, what it does)."""
        actions = []
        regions = (self.integrals.get(self.active_id) or {}).get("regions", [])
        areas = self.areas(self.active_id)
        for index, region in enumerate(regions):
            if region["low"] <= x <= region["high"] and areas[index]:
                actions += [(f"Set to {protons} H", lambda index=index, protons=protons: self.count_as(index, protons))
                            for protons in (1, 2, 3)]
                actions.append(("Set to…", lambda index=index: self._ask_count(index)))
                actions.append(("Remove integral", lambda index=index: self.remove_integral(index)))
                break
        evidence = self._evidence.get(self.active_id) or {}
        for signal, compound in self._ratio_regions:   # a window of the app's the chemist drew
            if signal.get("chemist") and signal["low"] <= x <= signal["high"] and evidence.get("sample_id"):
                place = (evidence["sample_id"], compound["id"], signal["key"])
                actions.append(("Use the app's window", lambda place=place: self._reset_window(place)))
                break
        peak = self._peak_at(x, y)
        picked = next((mark for mark in self.marks if peak and mark["kind"] == "pick" and self._close(mark["peak"], peak)), None)
        if picked:
            actions.append(("Remove picked peak", lambda: self.session.remove_peak(picked["id"])))
        under = self._mark_at(self.canvas.view.mapViewToScene(QPointF(x, y)))
        asked = under if under and under["kind"] == "asked" else next(
            (mark for mark in self.marks if peak and mark["kind"] == "asked" and self._close(mark["peak"], peak)), None)
        if asked:   # the question kept about this signal
            actions.insert(0, ("Show the answer", lambda: self.session.open_question(asked["record_id"])))
        active = self._active()
        region = self._selected_region_at(x, y)
        signal = region or peak
        if signal and active is not None:   # ask about specific signals; first in the list
            words = ("Add to the question about signals" if consult_widgets.asking(self.session)
                     else ("Ask about this region…" if signal.get("range") else "Ask about this peak…"))
            actions.insert(0, (words, lambda signal=dict(signal): self.question_shown.emit(
                consult_widgets.ask_about(self.session, self.active_id, signal, self.window()))))
        if active is not None:
            place = f"{x:.2f}" if active.dimension == 1 else f"{x:.2f}, {y:.1f}"
            actions.append((f"Look for a peak near {place} ppm", lambda: self.search(x, y if active.dimension == 2 else None)))
        return actions

    # ---- looking for a peak the chemist names -------------------------------------------------------------

    def _search_typed(self):
        numbers = [part for part in self.search_field.text().replace(",", " ").split() if part]
        try:
            values = [float(part) for part in numbers]
        except ValueError:
            values = []
        active = self._active()
        if active is None or len(values) != active.dimension:
            self._say("Type one shift for a 1D spectrum, two for a map (¹H first)." if active else "Add a spectrum first.")
            return
        self.search(*values) if active.dimension == 2 else self.search(values[0])

    def search(self, ppm, ppm2=None):
        """Look near a shift of the active spectrum at a lower threshold than the app's own picking; a peak found
        joins the picked peaks (``session.add_peak`` with ``searched`` and its signal to noise) and is selected, and
        either way the viewer says what it found. Returns the peak added, or None."""
        active = self._active()
        if active is None:
            return None
        windows = [SEARCH_WINDOWS.get(isotope, .5) for isotope in active.isotopes]
        names = [ISOTOPES.get(isotope, isotope) for isotope in active.isotopes]
        if active.dimension == 1:
            # One line width: 1 Hz at the spectrum's frequency (0.0025 ppm for 1H at 400 MHz), when the file says it.
            line_ppm = 1. / active.frequencies[0] if active.frequencies[0] else .0025
            index, ratio = search_peak(active.x, active.data, ppm, windows[0], line_ppm)
            peak = None if index is None else {"ppm": float(active.x[index]), "ppm2": None}
            where = f"{ppm:.3f} ppm (±{windows[0]:g} ppm)"
        else:
            top, ratio = search_peak_2d(active.x, active.y, active.data, ppm, ppm2, windows)
            peak = None if top is None else self._map_peak(active, float(active.x[top[1]]), float(active.y[top[0]]))
            where = f"{names[0]} {ppm:.2f}, {names[1]} {ppm2:.1f} ppm (±{windows[0]:g}, ±{windows[1]:g})"
        if peak is None:
            self._say(f"No peak {SEARCH_FACTOR:g} times the noise near {where}; the tallest point there is "
                      f"{ratio:.1f} times the noise.")
            return None
        peak = dict(peak, searched=True, snr=round(ratio, 1))
        self._pick(peak)
        self._select(peak)
        times = "over 100 times" if ratio > 100 else f"{ratio:.1f} times"
        close = " Near the threshold: check it by eye." if ratio < 1.5 * SEARCH_FACTOR else ""
        self._say(f"Found a peak at {self._shift_text(peak)} ppm, {times} the noise; it is now a picked peak. "
                  f"Analyze to include it.{close}")
        return peak

    def _say(self, text):
        self.notice.setText(text)
        self.notice.show()
        self._notice_timer.start()

    # ---- undo and redo ----------------------------------------------------------------------------------

    def _chemist_marks(self):
        """The chemist's assignments and picked peaks, keyed by what they say rather than by id (an assignment made
        again by an undo has a new id)."""
        def place(peak):
            return tuple(round(peak[key], 6) if isinstance(peak.get(key), (int, float)) else None for key in ("ppm", "ppm2"))
        found = {}
        for row in self.session.assignments():
            if row.get("by") == "chemist":
                found[("assignment", row["experiment_id"], row["candidate_id"], tuple(sorted(map(str, row["atom_ids"]))),
                       place(row["peak"]))] = row
        for row in self.session.peaks():
            found[("pick", row["experiment_id"], place(row["peak"]))] = row
        return found

    def _marks_changed(self):
        """An assignment or picked peak came or went, from here or the bank: one step of undo, unless an undo did it."""
        now = self._chemist_marks()
        added = [now[key] for key in now.keys() - self._kept.keys()]
        removed = [self._kept[key] for key in self._kept.keys() - now.keys()]
        self._kept = now
        if (added or removed) and not self._applying:
            self._push({"kind": "marks", "added": added, "removed": removed})

    def _view_remembered(self, before, after):
        if self._applying or not self.active_id:
            return
        last = self._undo[-1] if self._undo else None
        if (last and last["kind"] == "view" and last["experiment"] == self.active_id
                and self._clock() - last["at"] < MERGE_S and not self._redo):
            last.update(after=after, at=self._clock())   # one turn of the wheel, one step
            return
        self._push({"kind": "view", "experiment": self.active_id, "before": before, "after": after, "at": self._clock()})

    def _quietly(self, action):
        """Do something whose changes are no step of undo (a view the app moves itself)."""
        was, self._applying = self._applying, True
        try:
            action()
        finally:
            self._applying = was

    @staticmethod
    def _clock():
        return time.monotonic()

    def _push(self, step):
        if self._applying:
            return
        self._undo = (self._undo + [step])[-200:]
        self._redo = []

    def undo(self):
        """Take back the newest change made in the viewer (Ctrl+Z, Cmd+Z on a Mac)."""
        if self._undo:
            step = self._undo.pop()
            self._apply(step, back=True)
            self._redo.append(step)

    def redo(self):
        """Do the change last taken back again (Ctrl+Shift+Z or Ctrl+Y)."""
        if self._redo:
            step = self._redo.pop()
            self._apply(step, back=False)
            self._undo.append(step)

    def _apply(self, step, back):
        self._applying = True
        try:
            kind = step["kind"]
            if kind == "view":
                wanted = step["before"] if back else step["after"]
                if step["experiment"] == self.active_id:
                    self.canvas.view.setRange(xRange=wanted[0], yRange=wanted[1], padding=0)
                    self.canvas.view.remember()
                else:   # shown once that spectrum is drawn
                    self._pending_view = (step["experiment"], wanted)
                    self.session.select_spectrum(step["experiment"])
            elif kind == "integrals":
                if step["experiment"] != self.active_id:
                    self.session.select_spectrum(step["experiment"])
                self._write_integrals(step["experiment"], step["before"] if back else step["after"])
            elif kind == "window":   # a window of the app's the chemist dragged: the amounts are measured again
                if step["experiment"] != self.active_id:
                    self.session.select_spectrum(step["experiment"])
                self.session.set_ratio_window(*step["place"], step["before"] if back else step["after"])
            elif kind == "spectrum":
                if back:
                    self.session.restore_spectrum(step["saved"])
                else:
                    step["saved"] = self.session.remove_spectrum(step["saved"]["id"])
            elif kind == "marks":
                self._swap_marks(*((step["added"], step["removed"]) if back else (step["removed"], step["added"])))
        except ValueError as error:   # an analysis is running, or a spectrum is gone: the step cannot be carried out
            self._say(str(error))
        finally:
            self._applying = False
            self._kept = self._chemist_marks()

    def _swap_marks(self, gone, back):
        """Remove the marks ``gone`` (found again by what they say) and make the marks ``back`` again."""
        held = {item["id"] for item in self.session.experiments()}
        now = self._chemist_marks()
        for row in gone:
            key = next((key for key, item in now.items() if item is not None and self._same_mark(item, row)), None)
            if key is None:
                continue
            if key[0] == "assignment":
                self.session.unassign(now[key]["id"])
            else:
                self.session.remove_peak(now[key]["id"])
        for row in back:
            if row["experiment_id"] not in held:
                continue
            if "candidate_id" in row:
                self.session.assign(row["experiment_id"], row["peak"], row["candidate_id"], row["atom_ids"], "chemist")
            else:
                self.session.add_peak(row["experiment_id"], row["peak"])

    @staticmethod
    def _same_mark(first, second):
        return (first["experiment_id"] == second["experiment_id"] and first.get("candidate_id") == second.get("candidate_id")
                and sorted(map(str, first.get("atom_ids", ()))) == sorted(map(str, second.get("atom_ids", ())))
                and all(first["peak"].get(key) == second["peak"].get(key) for key in ("ppm", "ppm2")))

    # ---- marks on the active trace ----------------------------------------------------------------------------

    def _shift_text(self, peak):
        active = self._active()
        digits = [2 if isotope in ("1H", "19F", "31P") else 1 for isotope in active.isotopes]
        return ", ".join(f"{peak[key]:.{digit}f}" for key, digit in zip(("ppm", "ppm2"), digits))

    def _collect_marks(self, trace):
        """Everything to draw on the active trace, as plain dicts: assignments, picked peaks, the selection, predictions.

        A compound's assignments and predictions are drawn when it is shown (ticked in the bank) or selected; with
        nineteen compounds listed, everything at once left the spectrum unreadable.
        """
        marks = []
        rows = self.session.assignments(experiment_id=trace.id)
        alight = {row["id"] for row in peaks_of_atoms(rows, *self.highlight)}
        for item in rows:
            own = item["candidate_id"] == self.structure_id
            if "ppm" not in item["peak"] or not (own or item["candidate_id"] in self._shown):
                continue
            lit = item["id"] in alight
            marks.append({"kind": "assignment", "peak": item["peak"], "by": item["by"], "candidate_id": item["candidate_id"],
                          "atom_ids": item["atom_ids"], "text": atoms_text(item["atom_ids"]),
                          "said": item.get("said", ""), "source": item.get("source", ""), "numbered_by": item.get("numbered_by", ""),
                          "state": "lit" if lit else "own" if own or not self.structure_id else "other"})
        for item in self.session.peaks(trace.id):
            marks.append({"kind": "pick", "peak": item["peak"], "id": item["id"], "text": self._shift_text(item["peak"])})
        if self.selected and self.selected[0] == trace.id:
            marks.append({"kind": "selected", "peak": self.selected[1], "text": self._shift_text(self.selected[1])})
        for item in self.session.asked_marks(trace.id):   # a question kept about this signal (easily reopened)
            marks.append({"kind": "asked", "peak": item["peak"], "record_id": item["record_id"], "text": item["text"],
                          "stale": item["stale"]})
        if self.show_predicted:
            # The selected compound's predicted places, with their atoms. With none selected, a spectrum on which
            # nothing of the shown compounds is assigned (a COSY map) gets their predicted places, so that it says
            # something; elsewhere their assignments are the marks, and predictions on top of them crowd the plot.
            if self.structure_id:
                wanted = [self.structure_id]
            else:
                wanted = [] if marks and any(mark["kind"] == "assignment" for mark in marks) else [
                    key for key in self._markers if key in self._shown]
            for candidate_id in wanted:
                if (candidate_id, trace.id) not in self._predictions:
                    self._predictions[candidate_id, trace.id] = self.session.predicted(candidate_id, trace.id)
                for item in self._predictions[candidate_id, trace.id]:
                    marks.append({"kind": "predicted", "peak": {"ppm": item["ppm"], "ppm2": item.get("ppm2")},
                                  "candidate_id": candidate_id, "atom_ids": item["atom_ids"],
                                  "text": atoms_text(item["atom_ids"]),
                                  "state": "own" if candidate_id == self.structure_id else "shown"})
        return marks

    def _glyph(self, mark, size=16):
        """The marker of a mark's compound as ``Marks`` draws it: the theme's, the one on the compound's card.

        Its number is the atom's (the first of several with a plus; hovering gives them all). A ring round the
        marker says the chemist made the assignment; the app's has none and a dashed line to its peak, as a solid
        or dashed ring says on the card's drawing. A predicted position is the marker alone, small, on a dashed
        stick. Marks of compounds other than the selected one are faint; the mark of atoms highlighted in the bank
        is larger.
        """
        index = self._markers.get(mark["candidate_id"])
        opacity = .4 if mark.get("state") == "other" else 1.
        if index is None:   # a compound that is no longer listed
            return {"symbol": "circle", "color": MUTED, "size": 10, "opacity": opacity, "leader": MUTED}
        # Lines and words for a compound take its line colour: amber and sky as they are do not show as a thin line.
        glyph = {"marker": index, "opacity": opacity, "leader": marker_line(index)}
        if mark["kind"] == "predicted":
            return dict(glyph, size=10)
        number = marker_number(mark["atom_ids"])
        return dict(glyph, number=number, size=(size if len(number) < 3 else size + 4) + (4 if mark["state"] == "lit" else 0),
                    ring=mark["by"] == "chemist")

    def tip_text(self, mark):
        """What hovering a mark says: the compound, the atoms, the shift and whose mark it is."""
        shift = self._shift_text(mark["peak"]) + " ppm"
        if mark["kind"] == "asked":
            return (f"You asked: {mark['text']}" + ("\nThe spectra or the listed structures have changed since." if mark["stale"] else "")
                    + "\nClick to show the answer.")
        if mark["kind"] == "pick":
            snr = mark["peak"].get("snr", 0)
            return (f"Found by search at {shift}, " + ("over 100" if snr > 100 else f"{snr:.1f}") + " times the noise"
                    if mark["peak"].get("searched")
                    else f"Picked peak at {shift}")
        name = self._names.get(mark["candidate_id"]) or "Unnamed structure"
        if mark["kind"] == "predicted" and not mark["atom_ids"]:
            return f"{name}: predicted at {shift}"
        atoms = ("atom " if len(mark["atom_ids"]) == 1 else "atoms ") + mark["text"]
        if mark["kind"] == "predicted":
            return f"{name}, {atoms}: predicted at {shift}"
        if mark["by"] == "analysis":   # an analysis names the atoms in words, and numbers them only when asked to
            said = ", ".join(part for part in (atoms if mark["atom_ids"] else "", mark["said"]) if part)
            return (f"{name}" + (f", {said}" if said else "") + f": {shift}, assigned by the {mark['source']}"
                    + ("; the atom is the app's match on this peak" if mark.get("numbered_by") == "app" else ""))
        return f"{name}, {atoms}: {shift}, " + ("assigned by you" if mark["by"] == "chemist" else "matched by the app")

    def _mark_at(self, scene_point):
        """The assignment, prediction or picked peak whose marker is under a place of the canvas (within 10 px), or None."""
        places = [(mark, *place) for mark in self.marks for place in mark.get("at", ())]
        if not places:
            return None
        view = self.canvas.view
        view.updateMatrix()
        placed = view.childGroup.sceneTransform()   # one mapping for all of them: this runs with every move of the pointer
        x, y, across, down = np.array([place[1:] for place in places], dtype=float).T
        apart = np.hypot(placed.m11() * x + placed.m21() * y + placed.dx() + across - scene_point.x(),
                         placed.m12() * x + placed.m22() * y + placed.dy() + down - scene_point.y())
        nearest = int(np.argmin(apart))
        return places[nearest][0] if apart[nearest] < 10. else None

    def _take(self, kind, make):
        """An item of the marks of this kind: one kept from an earlier redraw, else ``make()`` added to the plot."""
        pool = self._pools.setdefault(kind, [])
        used = self._used.get(kind, 0)
        self._used[kind] = used + 1
        if used < len(pool):
            item = pool[used]
            item.show()
        else:
            item = make()
            self.canvas.plot.addItem(item, ignoreBounds=True)
            pool.append(item)
        self._mark_items.append(item)
        return item

    def _curve(self, x, y, pen, connect="all"):
        """A curve of the marks (``PlotCurveItem``), set anew on an item kept from an earlier redraw."""
        curve = self._take("curve", pg.PlotCurveItem)
        curve.setData(np.asarray(x, dtype=float), np.asarray(y, dtype=float), pen=pen, connect=connect)
        return curve

    def _region(self, kind, bounds, brush):
        """A band down the plot (``LinearRegionItem``): "band" the selection's, "shade" an integral's."""
        band = self._take(kind, lambda: pg.LinearRegionItem(movable=False, pen=pg.mkPen(None)))
        band.setRegion(bounds)
        band.setBrush(brush)
        band.setZValue(-10)
        return band

    def _view_moved(self):
        if self._collected is None or self._collected[0] != self.active_id:   # a full drawing is on its way
            return
        if self.canvas.previewing():   # frames show the picture taken at the start, marks and all, moved with the view
            return
        if self._slow_marks:
            self._settle_timer.start()
            return
        self._settled()

    def _view_settled(self):
        """The view stood still after moving: the marks are placed exactly where it now is."""
        if self._collected is not None and self._collected[0] == self.active_id:
            self._settled()

    def _settled(self):
        laid_out = self._layout_key()
        if laid_out is not None and laid_out == self._laid_out:   # the marks moved with the spectrum as they are
            return
        start = time.perf_counter()
        self._draw_marks(moved=True)
        self._slow_marks = time.perf_counter() - start > MARKS_BUDGET
        self._laid_out = laid_out

    def _layout_key(self):
        """What places the marks of a 1D trace, apart from where the view is across: the size of a pixel, the heights
        shown, the traces' heights and which marks and ratio windows are in view. A pan across that leaves it the same
        moves every mark with the spectrum (they stand at places of it), so nothing needs placing again. None for a
        map, or before the marks are collected."""
        active, view = self._active(), self.canvas.view
        if active is None or active.dimension != 1 or self._collected is None or self._collected[0] != active.id:
            return None
        px, py = view.viewPixelSize()
        (left, right), (bottom, top) = view.viewRange()
        shifts = np.array([mark["peak"]["ppm"] for mark in self._collected[1]], dtype=float)
        windows = np.array([(signal["low"], signal["high"]) for compound in (self._evidence.get(active.id) or {}).get(
            "compounds", ()) for signal in compound["signals"]], dtype=float).reshape(-1, 2)
        return (f"{px:.10g}", f"{py:.10g}", bottom, top, right if len(self.traces) > 1 else None,
                ((shifts >= left - 30 * px) & (shifts <= right + 30 * px)).tobytes(),
                ((windows[:, 1] >= left) & (windows[:, 0] <= right)).tobytes(), self.gain, tuple(self._gains.items()))

    def _draw_marks(self, moved=False):
        """Draw everything marked on the active trace. ``moved``: only the view or the traces' height changed, so the
        marks collected last time are placed again without asking the session."""
        self._mark_items, self._used, self._segments, self._boxes = [], {}, [], []
        if not moved:
            self._laid_out = None
        try:
            self._place_marks(moved)
        finally:
            for kind, pool in self._pools.items():
                for item in pool[self._used.get(kind, 0):]:
                    item.hide()

    def _place_marks(self, moved):
        active = self._active()
        if active is None:
            self.marks = []
            self._clear_owners()
            return
        if moved and self._collected is not None and self._collected[0] == active.id:
            self.marks = self._collected[1]
            for mark in self.marks:
                mark.pop("at", None)
        else:
            try:
                self.marks = self._collect_marks(active)
            except StoreError:      # the experiment was closed while a redraw was still waiting: nothing left to draw
                self.marks = []
                self._clear_owners()
                return
            if self.only_open:   # the selection and the chemist's picks stay
                self.marks = [mark for mark in self.marks if mark["kind"] in ("selected", "pick", "asked")]
            self._collected = (active.id, self.marks)
        self._draw_owners(active)
        (self._draw_1d if active.dimension == 1 else self._draw_2d)(active)

    def _show_marks(self, words, spots):
        """Words, markers and lines in one item over the traces, under the owners' coloured stretches; the ratios'
        boxes in another under the traces."""
        drawn = self._take("marks", Marks)
        drawn.setZValue(1)
        drawn.show_marks(words, spots, self._segments)
        if self._boxes:
            under = self._take("under", Marks)
            under.setZValue(-11)
            under.show_marks(boxes=self._boxes)

    def _height(self, trace, ppm):
        """Where the active 1D trace is drawn at a shift: the tip of the line there."""
        index = int(np.clip(np.searchsorted(trace.x, ppm), 2, len(trace.x) - 3))
        near = self._drawn(trace)[index - 2:index + 3]
        return self._offset(trace) + self._factor(trace) * float(near[np.argmax(np.abs(near))])

    def _draw_1d(self, active):
        view = self.canvas.view
        px, py = view.viewPixelSize()
        (left, right), (bottom, top) = view.viewRange()
        base = self._offset(active)
        spots, words, entries, sticks, bars, numbered = [], [], [], {}, {}, []
        for mark in self.marks:
            ppm, bounds = mark["peak"]["ppm"], mark["peak"].get("range")
            if not left - 30 * px <= ppm <= right + 30 * px:
                continue
            tip = self._height(active, ppm)
            if bounds and mark["kind"] == "assignment":   # a signal assigned as a range: its tallest line, not its middle
                inside = (active.x >= min(bounds)) & (active.x <= max(bounds))
                if inside.any():
                    tip = self._offset(active) + self._factor(active) * float(self._drawn(active)[inside].max())
            if mark["kind"] == "predicted":   # a dashed stick from the baseline with the compound's marker on top
                glyph = self._glyph(mark)
                full = mark["state"] == "own"   # the selected compound's carry their atoms; the shown compounds' do not
                rise = .22 if full else .12
                sticks.setdefault(glyph["leader"], []).extend([(ppm, base), (ppm, base + rise)])
                spots.append(dict(glyph, x=ppm, y=base + rise))
                mark["at"] = [(ppm, base + rise, 0, 0)]
                if full and all(abs(ppm - other) >= 14 * px for other in numbered):   # its atoms, where there is room for them
                    numbered.append(ppm)
                    words.append({"text": marker_number(mark["atom_ids"]), "color": glyph["leader"], "size": 11, "x": ppm,
                                  "y": base + .22, "anchor": (.5, 1), "shift": (0, -8), "paper": True})
            elif mark["kind"] == "selected":
                spots.append({"x": ppm, "y": tip, "size": 14, "symbol": "circle", "color": SELECTED, "width": 2})
                # A band down the whole plot says where the selected peak is, however small it is at this zoom.
                self._bring_in(self._region("band", bounds or [ppm - 5 * px, ppm + 5 * px], pg.mkBrush(SELECTED + "30")))
                if not any(abs(ppm - entry["ppm"]) < 4 * px for entry in entries):   # its shift, unless a marker stands there
                    entries.append({"ppm": ppm, "tip": tip, "color": (SELECTED, False), "glyph": None, "mark": mark, "rank": (2,),
                                    "word": {"text": mark["text"], "color": SELECTED, "size": 11, "bold": True}})
            elif mark["kind"] == "asked":   # a "?" over the top of a signal a kept question asked about; a click reopens it
                y = min(tip + 22 * py, top - 10 * py)
                words.append({"text": "?", "color": FAINT if mark["stale"] else ASKED, "size": 14, "bold": True, "x": ppm, "y": y,
                              "anchor": (.5, .5), "paper": True})
                mark["at"] = [(ppm, y, 0, 0)]
            elif mark["kind"] == "pick":
                spots.append({"x": ppm, "y": tip + 7 * py, "size": 7, "symbol": "t", "color": CHEMIST, "fill": CHEMIST})
                mark["at"] = [(ppm, tip + 7 * py, 0, 0)]
                entries.append({"ppm": ppm, "tip": tip + 6 * py, "color": (MUTED, False), "glyph": None, "mark": mark, "rank": (2,),
                                "word": {"text": mark["text"], "color": MUTED, "size": 11}})
            else:
                glyph = self._glyph(mark)   # the leader is solid for the chemist's assignment, dashed for the app's
                entries.append({"ppm": ppm, "tip": tip, "glyph": glyph, "word": None, "mark": mark,
                                "color": (glyph["leader"] if glyph["opacity"] == 1. else FAINT, mark["by"] != "chemist"),
                                "rank": (mark["state"] != "lit", mark["by"] != "chemist", mark["state"] == "other")})
                if bounds:   # an assigned region is underlined
                    bars.setdefault(glyph["leader"], []).extend([(bounds[0], base - 4 * py), (bounds[1], base - 4 * py)])
                if mark["state"] == "lit":
                    pad = 0.035 if active.isotopes[0] == "1H" else 0.6
                    span = bounds or [ppm - pad, ppm + pad]
                    tint = QColor(glyph["leader"])
                    fill = QColor(tint)
                    fill.setAlpha(42)
                    edge = QColor(tint)
                    edge.setAlpha(130)
                    lit_band = self._region("lit_band", span, pg.mkBrush(fill))
                    lit_band.setZValue(-4)
                    for border_line in lit_band.lines:
                        border_line.setPen(pg.mkPen(edge, width=1))
        if entries:
            # Markers of peaks that lie within 18 pixels of each other stand in one stack, the chemist's own and the
            # highlighted ones lowest, each joined to its own peak; stacks that would touch are moved apart.
            entries.sort(key=lambda entry: entry["ppm"])
            stacks, leaders = [], {}
            for entry in entries:
                if stacks and (entry["ppm"] - stacks[-1][0]["ppm"]) / px <= 18:
                    stacks[-1].append(entry)
                else:
                    stacks.append([entry])
            places = spread([np.mean([entry["ppm"] for entry in stack]) / px for stack in stacks], 22) * px
            for stack, place in zip(stacks, places):
                stack.sort(key=lambda entry: entry["rank"])
                glyphs = [entry for entry in stack if entry["glyph"]]
                word = next((entry["word"] for entry in stack if entry["word"]), None)
                if len(glyphs) > MOST:   # the rest are counted, and show when the chemist zooms in
                    word = {"text": f"+{len(glyphs) - MOST}", "color": MUTED, "size": 11}
                    glyphs = glyphs[:MOST]
                tall = 12 + sum(entry["glyph"]["size"] + 2 for entry in glyphs) + (word_length(word) + 4 if word else 0)
                foot = min(max(entry["tip"] for entry in stack), top - (tall + 4) * py)   # under the top of the plot
                for entry in stack:
                    leaders.setdefault(entry["color"], []).extend([(entry["ppm"], min(entry["tip"], foot) + 4 * py),
                                                                   (place, foot + 10 * py)])
                rise = 12.
                for entry in glyphs:
                    y = foot + (rise + entry["glyph"]["size"] / 2) * py
                    spots.append(dict(entry["glyph"], x=place, y=y))
                    entry["mark"]["at"] = [(place, y, 0, 0)]
                    rise += entry["glyph"]["size"] + 2
                if word:   # a picked or selected peak's shift stands upright on top
                    words.append(dict(word, x=place, y=foot + (rise + 2) * py, vertical=True, paper=True))
            for (color, dashed), points in leaders.items():
                self._lines(points, pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
        for color, points in sticks.items():
            self._lines(points, pg.mkPen(color, width=1.5, style=Qt.PenStyle.DashLine))
        for color, points in bars.items():
            self._lines(points, pg.mkPen(color, width=2))
        found = self.integrals.get(active.id)
        if found:
            # Each integral: a light band, its running integral as a curve over the signal (the tallest rises half a
            # unit of height), and its value in H under the baseline; the one the others are counted from is bold.
            areas = self.areas(active.id)
            tallest = max((abs(area) for area in areas), default=0.) or 1.
            curves = []
            for index, region in enumerate(found["regions"]):
                self._region("shade", [region["low"], region["high"]], pg.mkBrush(0, 0, 0, 10))
                shifts, running = integral_curve(active.x, active.data, region["low"], region["high"])
                if len(shifts):
                    curves.append(np.column_stack([shifts, base + .08 + .5 * running / tallest]))
                    curves.append(np.full((1, 2), np.nan))
                words.append({"x": (region["low"] + region["high"]) / 2, "y": base - 7 * py, "anchor": (.5, 0), "color": INK,
                              "bold": index == found["reference"], "paper": True,
                              "text": f"{self.integral_value(active.id, index):.2f}" if areas[index] else "0"})
            if curves:
                points = np.concatenate(curves)
                self._curve(points[:, 0], points[:, 1], pg.mkPen(CHEMIST, width=1), connect="finite")
        for row, ends in enumerate(self.distances):   # several (neighbors in a picked range) step down 18 px each
            (x0, y0), (x1, _) = ends
            y0 -= 18 * row * py
            self._lines([(x0, y0 - 6 * py), (x0, y0 + 6 * py), (x0, y0), (x1, y0), (x1, y0 - 6 * py), (x1, y0 + 6 * py)],
                        pg.mkPen(CHEMIST, width=1.5))
            words.append({"x": (x0 + x1) / 2, "y": y0, "anchor": (.5, 1), "shift": (0, -8), "color": CHEMIST, "size": 11,
                          "paper": True, "text": self._distance_text(ends)})   # the distance, written above its line
        if self.phase_strip.isVisibleTo(self):   # the pivot of the phase being tried
            place = self.phase_strip.pivot
            pivot = float(active.x[len(active.x) - 1 - place if active.flipped else place])
            self._lines([(pivot, bottom), (pivot, top)], pg.mkPen(CHEMIST, width=1, style=Qt.PenStyle.DashLine))
        if len(self.traces) > 1:
            for row, trace in enumerate(self.traces):
                name = {"text": trace.name, "color": trace.color, "bold": trace is active, "paper": True, "x": right - 6 * px}
                if self.superimposed:   # no baseline of its own to stand on: the names are listed in the corner
                    words.append(dict(name, y=top - (10 + 16 * row) * py, anchor=(0, 0)))
                else:
                    words.append(dict(name, y=self._offset(trace) + 6 * py, anchor=(0, 1)))
        self._draw_ratios(active, words)
        self._show_marks(words, spots)

    def _draw_ratios(self, active, words):
        """The app's integrals behind each ratio, for the compounds shown or selected: the area under the trace over
        each window it integrated, filled in the compound's colour (hatched for a signal the ratio left out, shown for
        the selected compound only), and a label under the baseline: "2 H · 1.84 → 0.92 per H", the integral in
        hydrogens of the compound set to 1 and what it gives per hydrogen. The compound set to 1 is labelled bold.
        Selecting a compound (its card, its ratio, its place in the scheme) brings its integrals forward. The
        chemist's own integrals are grey bands with a teal running integral, labelled in black just under the
        baseline, so the two never look alike."""
        self._ratio_regions = []
        evidence = self._evidence_for(active.id) if self._ratios_shown(active) and not self.only_open else None
        if not evidence:
            return
        view = self.canvas.view
        px, py = view.viewPixelSize()
        (left, right), _ = view.viewRange()
        left, right = min(left, right), max(left, right)
        base, factor, drawn = self._offset(active), self._factor(active), self._drawn(active)
        reference = evidence["reference"].get("id")
        labels = []
        for compound in evidence["compounds"]:
            index, own = self._markers.get(compound["id"]), compound["id"] == self.structure_id
            if index is None or not (own or compound["id"] in self._shown):
                continue
            faded = bool(self.structure_id) and not own
            color = QColor(marker_line(index))
            for signal in compound["signals"]:
                if not (signal["used"] or own) or signal["high"] < left or signal["low"] > right:
                    continue
                inside = (active.x >= signal["low"]) & (active.x <= signal["high"])
                if not inside.any():
                    continue
                # A light box from the baseline to the signal's tip (the area under a sharp line is too thin to see),
                # and a bracket under the baseline across the window integrated: dashed for a signal left out.
                fill = QColor(color)
                fill.setAlpha((70 if own else 18 if faded else 40) if signal["used"] else 90)
                brush = QBrush(fill) if signal["used"] else QBrush(fill, Qt.BrushStyle.BDiagPattern)
                tip = base + factor * max(float(drawn[inside].max()), 0.)
                self._boxes.append((signal["low"], signal["high"], base, tip, brush))
                ink = QColor(color) if not faded else QColor(FAINT)
                self._lines([(signal["low"], base - 2 * py), (signal["low"], base - 6 * py), (signal["high"], base - 6 * py),
                             (signal["high"], base - 2 * py)],
                            pg.mkPen(ink, width=2, style=Qt.PenStyle.SolidLine if signal["used"] else Qt.PenStyle.DashLine))
                self._ratio_regions.append((signal, compound))
                hydrogens = f"{signal['hydrogens']:g} H"
                text = (f"{hydrogens} · measuring…" if signal.get("pending") else
                        f"{hydrogens} · {signal['area']:.2f} → {signal['per_hydrogen']:.2f} per H" if signal["used"]
                        else f"{hydrogens} · not used")
                labels.append({"x": (signal["low"] + signal["high"]) / 2, "text": text,
                               "short": "…" if signal.get("pending") else f"{signal['per_hydrogen']:.2f}" if signal["used"] else "",
                               "word": {"color": FAINT if faded else marker_line(index), "size": 10, "paper": True,
                                        "bold": compound["id"] == reference and signal["used"]}})
        # Rows under the chemist's own integral values. Labels whose whole words would touch form a group: a group of
        # up to RATIO_ROWS labels is stacked one per row; a larger one shows each signal's ratio alone, in the first
        # row with room (a label with none is left to hovering).
        def half(label, text):
            return word_length(dict(label["word"], text=text)) / 2 + 4

        groups = []
        for label in sorted(labels, key=lambda label: label["x"]):
            middle = label["x"] / px
            if groups and middle - half(label, label["text"]) < groups[-1][1]:
                groups[-1][0].append(label)
                groups[-1][1] = max(groups[-1][1], middle + half(label, label["text"]))
            else:
                groups.append([[label], middle + half(label, label["text"])])
        for group, _ in groups:
            whole = len(group) <= RATIO_ROWS
            ends = [-np.inf] * RATIO_ROWS
            for label in group:
                text = label["text"] if whole else label["short"]
                if not text:
                    continue
                middle, width = label["x"] / px, half(label, text)
                row = next((row for row, end in enumerate(ends) if middle - width >= end), None)
                if row is not None:
                    ends[row] = middle + width
                    words.append(dict(label["word"], text=text, x=label["x"], y=base - (24 + 15 * row) * py, anchor=(.5, 0)))

    def _ratio_tip(self, point):
        """What hovering an integral of the app's says: the compound, its ratio with its range, the signals it is the
        median of and what this one gave, or why it was left out."""
        active = self._active()
        # a 2D map keeps the 1H trace's regions until its next draw, and has no line height to hover under
        if active is None or active.dimension != 1 or not self._ratio_regions:
            return ""
        px, py = self.canvas.view.viewPixelSize()
        base = self._offset(active)
        if not base - (24 + 15 * RATIO_ROWS) * py <= point.y() <= self._height(active, point.x()) + 4 * py:
            return ""
        under = [(signal, compound) for signal, compound in self._ratio_regions
                 if signal["low"] - 2 * px <= point.x() <= signal["high"] + 2 * px]
        if not under:
            return ""
        signal, compound = min(under, key=lambda pair: (pair[1]["id"] != self.structure_id, not pair[0]["used"]))
        evidence = self._evidence_for(active.id)
        reference = evidence["reference"]
        name = self._names.get(compound["id"]) or "Unnamed structure"
        if compound["id"] == reference.get("id"):
            head = f"{name}: the compound whose ratio is 1 ({REFERENCE_BY.get(reference.get('by'), 'set to 1')})."
        else:
            spread_text = f" ({compound['low']:.2f} to {compound['high']:.2f})" if compound["high"] - compound["low"] >= .01 else ""
            head = (f"{name}: ratio {compound['ratio']:.2f}{spread_text}, against "
                    f"{self._names.get(reference.get('id')) or 'the compound set to 1'} = 1.")
        used = [item for item in compound["signals"] if item["used"]]
        lines = [head, (f"The median per hydrogen of {len(used)} signals: " if len(used) > 1 else "From one signal: ")
                 + ", ".join(f"{item['ppm']:.2f} ppm ({item['per_hydrogen']:.2f})" for item in used) + "."]
        if compound["flagged"]:
            lines.append("These signals disagree by more than 15%: one is probably overlapped.")
        lines.append(f"This signal, {signal['low']:.2f} to {signal['high']:.2f} ppm, {signal['hydrogens']:g} H: integral "
                     f"{signal['area']:.2f} H → {signal['per_hydrogen']:.2f} per H"
                     + ("." if signal["used"] else f"; not used: {signal['why']}."))
        lines.append(("Integrated over the window you drew (right-click: Use the app's window). " if signal.get("chemist") else
                      "Integrated by the app; drag either end of the window to change it. ")
                     + "Integrals in hydrogens of the compound set to 1. Ratios are not yields.")
        return "\n".join(lines)

    def _draw_2d(self, active):
        px, py = self.canvas.view.viewPixelSize()
        spots, words, links, stems = [], [], {}, {}
        assigned = {tuple(sorted(mark["atom_ids"])): mark["peak"] for mark in self.marks
                    if mark["kind"] == "assignment" and mark["candidate_id"] == self.structure_id and mark["atom_ids"]}
        predicted = np.array([place for mark in self.marks if mark["kind"] == "predicted"
                              for place in self._places(mark["peak"])], dtype=float).reshape(-1, 2) / (px, py)
        groups = []   # assignments on one cross-peak, or on cross-peaks within 12 pixels: [[(mark, x, y), ...], ...]
        for mark in sorted((mark for mark in self.marks if mark["kind"] == "assignment"),
                           key=lambda mark: (mark["state"] != "lit", mark["by"] != "chemist", mark["state"] == "other")):
            mark["at"] = []
            for x, y in self._places(mark["peak"]):
                near = next((group for group in groups if np.hypot((group[0][1] - x) / px, (group[0][2] - y) / py) <= 12), None)
                groups.append([(mark, x, y)]) if near is None else near.append((mark, x, y))
        centres = np.array([group[0][1:] for group in groups], dtype=float).reshape(-1, 2) / (px, py)
        for group, centre in zip(groups, centres):
            alone = len(group) == 1 and int((np.hypot(*(centres - centre).T) < 24).sum()) == 1
            if alone:   # with room: the marker and its numbers stand off the cross-peak, which stays in sight
                mark, x, y = group[0]
                glyph = self._glyph(mark)
                stems.setdefault((glyph["leader"], mark["by"] != "chemist"), []).append((x, y))
                spots.append(dict(glyph, x=x, y=y, shift=(13, -13)))
                mark["at"].append((x, y, 13, -13))
                if mark["state"] == "lit":
                    spots.append({"x": x, "y": y, "size": 24, "symbol": "o",
                                  "color": glyph["leader"], "fill": glyph["leader"] + "38", "width": 2})
                continue
            # Crowded: small markers side by side just above the cross-peak; numbers come back when zoomed in.
            shown = group[:MOST]
            for place, (mark, _, _) in enumerate(shown):
                across = (place - (len(shown) - 1) / 2) * 10
                spots.append(dict(self._glyph(mark), x=group[0][1], y=group[0][2], size=9, number="", ring=False,
                                  shift=(across, -10)))
                mark["at"].append((group[0][1], group[0][2], across, -10))
            if len(group) > MOST:
                words.append({"text": f"+{len(group) - MOST}", "color": MUTED, "size": 11, "x": group[0][1], "y": group[0][2],
                              "shift": (len(shown) * 5 + 3, -10), "paper": True})
        marked = {(x, y) for group in groups for _, x, y in group}
        for mark in self.marks:
            peak, places = mark["peak"], self._places(mark["peak"])
            for x, y in places:
                if mark["kind"] == "predicted":   # the compound's marker, small and dashed, where the cross-peak is predicted
                    glyph = self._glyph(mark)
                    spots.append(dict(glyph, x=x, y=y))
                    mark.setdefault("at", []).append((x, y, 0, 0))
                    if (mark["state"] == "own" and mark["atom_ids"]
                            and int((np.hypot(*(predicted - (x / px, y / py)).T) < 16).sum()) == 1):   # its atoms, where there is room
                        words.append({"text": marker_number(mark["atom_ids"]), "color": glyph["leader"], "size": 11,
                                      "x": x, "y": y, "shift": (9, 0), "paper": True})
                elif mark["kind"] == "pick":
                    spots.append({"x": x, "y": y, "size": 9, "symbol": "+", "color": CHEMIST, "width": 2})
                    mark.setdefault("at", []).append((x, y, 0, 0))
                elif mark["kind"] == "asked":   # a "?" up and left of the cross-peak, clear of the markers set to its right
                    words.append({"text": "?", "color": FAINT if mark["stale"] else ASKED, "size": 14, "bold": True, "x": x, "y": y,
                                  "anchor": (1, 1), "shift": (-6, -6), "paper": True})
                    mark.setdefault("at", []).append((x, y, -11, -13))
                elif mark["kind"] == "selected":
                    spots.append({"x": x, "y": y, "size": 22, "symbol": "square", "color": SELECTED, "width": 2})
                    (left, right), (low, high) = self.canvas.view.viewRange()   # two lines to the axes say where it is
                    self._lines([(x, low), (x, high), (left, y), (right, y)], pg.mkPen(SELECTED + "60", width=1.5))
                    if (x, y) not in marked:   # its shifts, unless a marker stands there
                        words.append({"text": mark["text"], "color": SELECTED, "size": 11, "bold": True, "x": x, "y": y,
                                      "anchor": (0, 1), "shift": (13, -9), "paper": True})
            if mark["kind"] == "predicted" and tuple(sorted(mark["atom_ids"])) in assigned:   # joined to the peak given to these atoms
                found = assigned[tuple(sorted(mark["atom_ids"]))]
                color = self._glyph(mark)["leader"]
                links.setdefault(color, []).extend([(peak["ppm"], peak["ppm2"]), (found["ppm"], found["ppm2"])])
            if mark["kind"] == "selected" and peak.get("range") and peak.get("range2"):
                (x0, x1), (y0, y1) = peak["range"], peak["range2"]
                self._lines([(x0, y0), (x1, y0), (x1, y0), (x1, y1), (x1, y1), (x0, y1), (x0, y1), (x0, y0)],
                            pg.mkPen(SELECTED, width=1, style=Qt.PenStyle.DashLine))
        for color, points in links.items():
            self._lines(points, pg.mkPen(color, width=1))
        for (color, dashed), places in stems.items():   # from a cross-peak to its marker: solid the chemist's, dashed the app's
            ends = [end for x, y in places for end in ((x, y), (x - 9 * px, y - 9 * py))]
            self._lines(ends, pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
        for ends in self.distances:
            self._lines(ends, pg.mkPen(CHEMIST, width=1.5))
            (x0, y0), (x1, y1) = ends
            words.append({"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "anchor": (0, 1), "shift": (8, -8), "color": CHEMIST,
                          "size": 11, "paper": True, "text": self._distance_text(ends)})
        self._show_marks(words, spots)
        self._draw_2d_margin_bands(active)

    def _draw_2d_margin_bands(self, active):
        """Project translucent bands for the selected or hovered (lit) 2D cross-peak onto the 1D top and left margins."""
        bands = getattr(self, "_margin_bands", None)
        if bands is None:
            bands = self._margin_bands = {}
        for key in ("sel_top", "sel_side", "lit_top", "lit_side"):
            if key in bands:
                bands[key].hide()

        def _show_band(key, plot, orientation, span, color_hex, alpha=45):
            item = bands.get(key)
            tint = QColor(color_hex)
            fill = QColor(tint)
            fill.setAlpha(alpha)
            edge = QColor(tint)
            edge.setAlpha(min(200, alpha * 3))
            if item is None:
                item = pg.LinearRegionItem(values=span, orientation=orientation, movable=False,
                                           brush=pg.mkBrush(fill), pen=pg.mkPen(edge, width=1))
                item.setZValue(-4)
                plot.addItem(item, ignoreBounds=True)
                bands[key] = item
            else:
                item.setRegion(span)
                item.setBrush(pg.mkBrush(fill))
                for line in item.lines:
                    line.setPen(pg.mkPen(edge, width=1))
            item.show()

        if self.selected and self.selected[0] == active.id and self.selected[1].get("ppm") is not None and self.selected[1].get("ppm2") is not None:
            pk = self.selected[1]
            x, y = float(pk["ppm"]), float(pk["ppm2"])
            r1 = pk.get("range") or [x - 0.035, x + 0.035]
            r2 = pk.get("range2") or [y - 0.6, y + 0.6]
            _show_band("sel_top", self.canvas.top, "vertical", r1, SELECTED, alpha=40)
            _show_band("sel_side", self.canvas.side, "horizontal", r2, SELECTED, alpha=40)

        lit_mark = next((m for m in self.marks if m.get("kind") == "assignment" and m.get("state") == "lit"), None)
        if lit_mark is not None:
            pk = lit_mark["peak"]
            if pk.get("ppm") is not None and pk.get("ppm2") is not None:
                x, y = float(pk["ppm"]), float(pk["ppm2"])
                col = self._glyph(lit_mark)["leader"]
                _show_band("lit_top", self.canvas.top, "vertical", [x - 0.04, x + 0.04], col, alpha=50)
                _show_band("lit_side", self.canvas.side, "horizontal", [y - 0.7, y + 0.7], col, alpha=50)

    def _bring_in(self, band):
        """A newly selected peak's band comes in over PRESS_MS. The marks are drawn again at once after a selection
        (the bank answers with atoms to light), so a fade under way carries on in the new band where it stood."""
        running = getattr(self, "_motion", None)
        if self._banded != self.selected:
            self._banded = self.selected
            animate(band, b"opacity", 0., 1., PRESS_MS, owner=self)
        elif running is not None and running.state() == QAbstractAnimation.State.Running:
            animate(band, b"opacity", running.currentValue(), 1., max(1, running.duration() - running.currentTime()), owner=self)

    def _lines(self, points, pen):
        """Separate straight lines, each from one point to the next of a pair, drawn by the marks' one item."""
        self._segments.append((points, pen))
