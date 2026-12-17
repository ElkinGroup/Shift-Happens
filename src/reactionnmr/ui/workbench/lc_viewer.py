"""The LC-MS viewer of the workbench: chromatograms with their integration, the spectra of a peak or a moment, the
diode-array run as a map, and the peak table.

It reads through the session (``experiments``, ``spectrum``, ``structures``, ``assignments``, ``setting``) and writes
what is selected (``select_peak``, ``select_structure``), the chemist's integration of each trace and the peaks they
pick (``add_lc_peaks``). Peaks, ions and what counts as a mass seen come from ``reactionnmr.lcms``; the integration and
its rules from ``reactionnmr.lc_integration``. Mouse and keys are those of ``lc_plot``, and the row of tools above the
plots the NMR viewer's (``viewer_tools``).
"""
from __future__ import annotations

import re
from html import escape

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLocale, QPointF, QRectF, QSettings, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QIcon, QPainterPath, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGraphicsItem, QGraphicsPathItem, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMenu, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

from ... import APP_NAME, lc_integration, lc_table, lcms
from ...ions import family
from ...lc_table import matches
from .. import theme
from . import consult_widgets
from .lc_plot import GesturePlotWidget
from .nmr_icons import line_icon
from .nmr_plot import CHEMIST, Marks, WrapLayout, marker_line, nearest_peak, noise_level, peaks_between, word_length
from .peak_table import CELL_PAD
from .viewer_tools import FullScreen, gap, icon_button, show_tool, tool_buttons

INK, QUIET, CONTEXT, RULE, PAPER, SELECTED = (theme.COLORS[name] for name in (
    "grey_800", "grey_600", "grey_400", "grey_200", "grey_0", "brand_deep"))   # deep blue is what the user selected, in every piece of the window
# A colour means one thing in a viewer. A compound's marker colour (theme.marker; its line shade for thin lines) is its peaks' and its ion traces';
# traces that are no compound's take these three, which no marker uses; timepoints differ in grey and line.
TRACE_COLOURS = tuple(theme.COLORS[name] for name in ("teal", "purple", "blue"))
# A peak the language model says a structure accounts for, until the app's own mass rule agrees and the structure is kept:
# the structure's marker, its name in the model's purple box (the structure bank's "The model's suggestion" box).
PROPOSED_INK, PROPOSED_FILL = theme.COLORS["purple_dark"], theme.COLORS["purple_tint"]
PROPOSED = "proposed by the language model"
LINES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine, Qt.PenStyle.DashDotLine, Qt.PenStyle.DashDotDotLine)
TIMEPOINT_PENS = ((INK, LINES[0]), (QUIET, LINES[1]), (CONTEXT, LINES[0]), (QUIET, LINES[2]))
MARK_PX, MARK_SELECTED_PX, TICK_PX = 13, 18, 9    # a compound's marker over its peak, larger while it is selected in the bank; a peak no compound has
SYMBOL_SHARE = .42   # pyqtgraph draws a symbol inside a square centred on the point; the marker takes this share of it, above the centre
AXIS_WIDTH = 64            # every plot's left axis, so that stacked plots share one time axis to the pixel
MOST_TRACES = 5            # extracted-ion traces drawn for a structure or a peak, tallest first
DRAWN_COUNTS, LABELLED_COUNTS = 5e3, 2e3   # display only: a drawn ion trace reaches this many counts, a labelled spectrum this
MOST_STICKS, MOST_LABELS = 60, 8   # ions drawn in a mass spectrum; words written over them, its compounds' ions first
GLYPH_PX, MOST_GLYPHS = 11, 3       # a compound's marker on an ion it names; markers stacked on one ion at most
MOST_NAMES = 8             # compounds named over their peaks in one ion trace (each keeps its marker)
LABEL_GAP_PX, LABEL_PX = 4, 14     # between a marker and its words; the height of a line of words, in pixels
FOLD_KEY = "lc_ion_traces_folded"  # the user's last choice: the polarities ("+", "-") whose ion traces are folded to a line
MOST_REFERENCES = 4        # measured spectra of the bank's compounds laid over a UV spectrum, best match first
HANDLE_PX = 8              # a baseline point is grabbed within this many pixels of the pointer
TRACE_PX = 12              # a click this close to the trace, while editing, adds a baseline point there
COLUMNS = ("Start", "Apex", "End", "Area", "Area %", "Baseline", "Structure", "Mass", "Ions +", "Ions −", "Chromophore")
START, APEX, END, AREA, SHARE, BASE, STRUCTURE, MASS, IONS_PLUS, IONS_MINUS, SHAPE = range(len(COLUMNS))
HEADER_TIPS = {
    AREA: "The area between the trace and the peak's baseline, in mAU x s, on the UV trace shown.",
    SHARE: "The peak's share of all peak areas on the UV trace shown, outside the injection and the column wash. "
           "Compounds differ in absorbance, so a share is not an amount.",
    BASE: "How the peak's baseline was drawn: baseline to baseline (on its own), valley to valley, drop line (two "
          "peaks on one baseline, parted by a perpendicular) or tangent skim (a small peak riding on a larger one). "
          "'By you' when you set or moved one of its points.",
    STRUCTURE: "The structure in the bank this peak is, with its marker: the one you assigned, else the one whose mass is seen "
               "here. A reagent that fits only as an adduct, dimer or fragment is named last and in gray. Click it to "
               "select that structure.",
    MASS: "The compound's neutral mass, read from the ions of one adduct family that peak together (how many, in the tooltip), "
          "its metal or halogen isotope pattern, or \"doesn't ionize\" for a UV peak with no ion.",
    SHAPE: "Peaks with one letter have UV spectra of the same shape (match factor 990 of 1000 or more from 210 nm up, local "
           "background subtracted): the same chromophore, not necessarily the same compound. The number is the "
           "absorbance maximum.",
}
HINT = ("Drag or wheel: zoom · Shift + drag: select · Click: select · Right-button drag: pick peaks · Right-click: integration · "
        "Double-click: fit")
EDIT_HINT = ("Drag across a stretch to integrate it · drag a baseline point to move it · click the trace to add one · "
             "right-click for the rest")
TOOLS = (   # the NMR viewer's tools, keys and icons (``viewer_tools``), said for a run
    ("zoom", "Zoom", f"Drag to zoom to a stretch. On the traces the wheel zooms the time about the pointer, the height "
                     f"fitting what is shown, and {theme.CTRL} + wheel changes the height; on a spectrum the wheel "
                     f"changes the height and {theme.CTRL} + wheel zooms across. Double-click shows the whole run. (Z)"),
    ("pan", "Pan", "Drag to move the traces; so does Space + drag with any tool. (P)"),
    ("select", "Select", "Click a peak or drag across a stretch to see its spectra; so does Shift + drag. (S)"),
    ("pick", "Pick peaks", "Click a peak to mark its top, or drag across several to mark them all; a right-button drag "
                           "does the same with any tool. On a mass spectrum, click an ion. Right-click a mark to remove "
                           "it, or click it and press Delete. (K)"),
    ("integrate", "Integrate", "Drag across a stretch of the UV trace to integrate it. Its baseline points show: drag one "
                               "to move it, click the trace to add one. Right-click a peak for the rest. (I)"),
    ("measure", "Measure", "Drag from one peak to another to read the time between them; on a mass spectrum, the m/z "
                           "between two ions. (M)"),
)
REACH = 7     # pixels within which a click finds a peak top or a picked mark


def sticks(labels, spectrum, most=MOST_STICKS, least=.02):
    """(m/z, heights) of the tallest ions of a spectrum on a fine m/z grid, tallest first.

    On a 0.1 Da grid an ion's m/z scatters over neighbouring cells from scan to scan, so the cells within 0.2 Da of a
    taller one are added to it and its m/z is their weighted mean. Ions under ``least`` of the tallest are left out.
    """
    labels, spectrum = np.asarray(labels, dtype=float), np.clip(np.asarray(spectrum, dtype=float), 0, None)
    if not len(spectrum) or spectrum.max() <= 0:
        return np.array([]), np.array([])
    step = float(np.median(np.diff(labels))) if len(labels) > 1 else 1.
    reach = int(round(.2 / step)) if step < .5 else 0
    taken, found, top = np.zeros(len(spectrum), dtype=bool), [], float(spectrum.max())
    for cell in np.argsort(spectrum)[::-1][:8 * most]:
        if taken[cell] or spectrum[cell] < least * top or len(found) == most:
            continue
        low, high = max(0, cell - reach), min(len(spectrum), cell + reach + 1)
        part = spectrum[low:high] * ~taken[low:high]
        found.append((float((labels[low:high] * part).sum() / part.sum()), float(part.sum())))
        taken[low:high] = True
    return np.array([mz for mz, _ in found]), np.array([height for _, height in found])


def typed_masses(text, decimal_comma=None):
    """The m/z values in what a chemist typed: numbers separated by commas, semicolons or spaces. Where the computer
    writes decimals with a comma (``decimal_comma``; None asks the system), a comma between two digits is the decimal
    mark ("241,1" is one mass) and a comma before a space still separates."""
    if decimal_comma is None:
        decimal_comma = QLocale.system().decimalPoint() == ","
    return [float(number.replace(",", ".")) for number in re.findall(r"\d+(?:[.,]\d+)?" if decimal_comma else r"\d+(?:\.\d+)?", text)]


def _minutes(value):
    return f"{value:.2f}"


def _settings():
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


def free(box, taken):
    """Whether a box (left, top, right, bottom, in pixels) overlaps none of the boxes ``taken``."""
    return all(box[2] <= other[0] or box[0] >= other[2] or box[3] <= other[1] or box[1] >= other[3] for other in taken)


def beside(centre, half, width, bounds, taken):
    """Where words ``width`` pixels long go beside a mark ``2 * half`` pixels wide centred at ``centre`` (pixels from the
    plot's top left): (1 on its right or -1 on its left, how many pixels below the mark's middle, their box). The right
    first, as ``PeakLabel`` places a name, then the left, then both a line lower; None when all cross the plot's edge
    (``bounds``: its width and height) or cover a box ``taken``."""
    x, y = centre
    for drop in (0, LABEL_PX):
        for side in (1, -1):
            near, far = x + side * (half + LABEL_GAP_PX), x + side * (half + LABEL_GAP_PX + width)
            box = (min(near, far), y + drop - LABEL_PX / 2, max(near, far), y + drop + LABEL_PX / 2)
            if box[0] >= 0 and box[2] <= bounds[0] and box[1] >= 0 and box[3] <= bounds[1] and free(box, taken):
                return side, drop, box
    return None


def _wrapped(text="", role="muted"):
    """A line of text that wraps in a narrow window instead of setting the viewer's width or being cut."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", role)
    return label


def compounds(run):
    """(every real ``lcms.components`` of a run, each with ``listed``, and its background ions as (nominal m/z, mode)), or
    (None, []) for a run the components cannot be read from (kept without its traces, or typed in): the table then lists
    the run's peaks. No Qt."""
    if not any(detector["kind"] == "MS" and len(detector["time_min"]) for detector in run.get("detectors") or ()):
        return None, []   # no ion traces: no S/N, so every ion would fall under the components' noise floor
    try:
        return lcms.components(run, listed=False), sorted(lcms._background(run["peaks"], (), run.get("detectors") or ())[0], key=str)
    except Exception:
        return None, []


def measured(spectra, listed, timepoints, structures, assigned, tolerance, polarity, known, app=True):
    """{structure id: measured UV spectra} from every run of the experiment: each UV peak the chemist assigned to the
    structure, or whose mass is that structure's (not a reagent's adduct), its local background subtracted. A clean
    starting-material timepoint's spectrum is preferred to a crude's. ``known`` holds (fits, chosen) of runs already
    matched; ``app`` as ``lc_table.matches`` takes it. No Qt: run anywhere."""
    found = {}
    for item in listed:
        run = spectra.get(item["id"])
        array = run.get("array") if run else None
        if array is None:
            continue
        fits, chosen, _ = known.get(item["id"]) or matches(run, structures, assigned.get(item["id"], []), tolerance, polarity, app=app)
        labels = np.asarray(array["labels"], dtype=float)
        usable = labels >= lcms.MATCH_FROM_NM
        timepoint = timepoints.get(item["timepoint_id"], {})
        for peak in run["peaks"]:
            if peak.get("uv") is None or peak.get("zone"):
                continue
            mine = [identifier for minutes, identifier in chosen if abs(minutes - peak["retention_time_min"]) <= .05]
            peak_fits = fits.get(round(peak["retention_time_min"], 4), [])
            identifier = mine[0] if mine else peak_fits[0]["id"] if peak_fits and not peak_fits[0]["reagent_adduct"] else None
            if identifier is None:
                continue
            spectrum = lcms.stretch_spectrum(array["time_min"], array["data"], *lcms.peak_stretch(peak))[0]
            found.setdefault(identifier, []).append({
                "run": item["id"], "time": round(peak["retention_time_min"], 4), "spectrum": spectrum,
                "strength": float(spectrum[usable].max()) if usable.any() else 0.,
                "clean": timepoint.get("role") == "starting material",
                "where": f"{timepoint.get('name', item['name'])}, {peak['retention_time_min']:.2f} min"})
    return found


class PeakLabel(pg.TextItem):
    """A structure's name beside its marker over a peak, kept inside the plot by ``place``: on the marker's right, on its
    left where the right would cross the plot's edge, hidden while its peak is out of view. A proposal of the language
    model has its name in the model's purple box."""

    GAP_PX = 16   # between the marker and the name, on either side

    def __init__(self, name, colour, proposed):
        self.key = (name, colour, proposed)
        if proposed:
            super().__init__(html=f'<span style="color: {PROPOSED_INK}; background-color: {PROPOSED_FILL};">&nbsp;{escape(name)} '
                                  f'· <i>proposed</i>&nbsp;</span>', anchor=(0., 1.))
        else:
            super().__init__(name, color=colour, anchor=(0., 1.))
        self.setFont(QFont("Arial", 8))
        self.setZValue(15)
        # Drawn once as a picture and copied while the trace moves under it (a pan only shifts it): laying out its text
        # anew took a part of every frame of a pan.
        self.textItem.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def left(self) -> bool:
        return self.anchor[0] > .5

    def updateTextPos(self):
        super().updateTextPos()
        self.textItem.setPos(self.textItem.pos() + QPointF(-self.GAP_PX if self.left() else self.GAP_PX, 0))

    def place(self, low, high, per_pixel):
        """Show the label while its peak is between ``low`` and ``high`` minutes, on the side where it fits."""
        minutes = self.pos().x()
        self.setVisible(bool(low <= minutes <= high))   # a range as numpy floats gives a numpy bool, which Qt refuses
        wide = (self.textItem.boundingRect().width() + self.GAP_PX) * per_pixel
        left = minutes + wide > high and minutes - wide >= low
        if left != self.left():
            self.setAnchor((1., 1.) if left else (0., 1.))


def name_in_legend(legend, curves):
    """A plot's legend naming ``curves``: the same curves keep their entries, only words that changed are written
    again (a new entry, made at every click, cost more than drawing the curve)."""
    if [sample.item for sample, _ in legend.items] != curves:
        legend.clear()
        for curve in curves:
            legend.addItem(curve, curve.name())
        return
    changed = [(label, curve.name()) for (_, label), curve in zip(legend.items, curves) if label.text != curve.name()]
    for label, name in changed:
        label.setText(name)
    if changed:
        legend.updateSize()


def colour_scale(array):
    """(low, high) of the isoabsorbance map's colours: the 1st and 99.5th percentile from 210 nm up, to 0.1 mAU."""
    labels = np.asarray(array["labels"], dtype=float)
    compared = array["data"][:, labels >= lcms.MATCH_FROM_NM] if (labels >= lcms.MATCH_FROM_NM).sum() > 1 else array["data"]
    low, high = (float(value) + 0. for value in np.round(np.percentile(compared, (1., 99.5)), 1))   # + 0. turns -0.0 into 0.0
    return low, max(high, low + .1)


class LCViewer(FullScreen, QWidget):
    """One LC-MS run at a time, with the same trace of the other shown timepoints overlaid or stacked on request.

    It is built empty and filled when its runs have been read on a worker thread (``busy`` until then), and so again
    whenever the runs to show change; matching the structures to the peaks is redone on a worker thread too.
    """

    question_shown = Signal(object)   # the window of a question about peaks it opened, for the workbench's panel
    arrived = Signal(object)   # (what, request, what to do with it, result) from a worker thread, delivered on the viewer's

    def __init__(self, session):
        super().__init__()
        self.session = session
        self._jobs, self._requests, self.loading = 0, {}, None   # work running; the latest request of each kind; the run being read
        self.iso_scale = None
        self.experiment_id, self.run, self.runs = "", None, []     # the run in the table; every run drawn: (timepoint name, run)
        self.rows, self.fits, self.groups = [], {}, []             # table rows; fits by lcms peak time; chromophores by lcms peak
        self.chosen = []                                           # the chemist's assignments in this run: (minutes, structure id)
        self.told = []                                             # the peaks an analysis gave a structure: (minutes, structure id, which analysis)
        self.opened = {}                                           # peaks no listed structure explains, by lcms peak time
        self.components, self.background_ions = None, []             # lcms.components of the run in the table (None: not read), background ions
        self.claims, self.kept = [], set()                         # the model's LC-MS claims in this run: (structure id, claim); kept structures
        self.timepoint_id = None                                   # the timepoint of the run in the table
        self.stretch, self.peak = None, None                       # the selected (start, end) in minutes and its row
        self.waiting = set()   # "selection", "rematch": what a hidden panel draws once it is shown
        self.selected_id = session.selected_structure()            # the structure selected in the bank,
        self.structure_id, self.shown = "", set()                  # the same when it is shown (else ""), and the ids of the shown ones
        self.run_ids = []                                          # the runs drawn, the one in the table first
        self.following = False                                     # True while the session's own selection is being shown
        self.tolerance, self.trace = .3, None                      # the m/z tolerance in Da; the UV trace drawn: (time, signal, channel)
        self.names, self.smiles, self.marker_index = {}, {}, {}    # structure id -> name, -> SMILES, -> number of its marker (theme.marker)
        self.integration, self.integrated = None, []               # the integration of the trace shown and its peaks
        self.dragged = None                                        # the integration as it was when a baseline point was grabbed
        self._outlined, self._outlines = None, {}                  # the peaks whose outlines are kept, and those outlines by peak
        self.items, self.references = [], None                     # what is drawn for the integration; measured spectra by structure
        self._sums = {}                                            # ion traces worked out, by (detector, m/z, tolerance)
        self.ion_drawn = {"+": [], "-": []}                        # the selected run's ion traces: (name, time, counts, drawn divided by)
        self.picked, self.measured = None, None                    # the picked peak selected (its id); the distance measured: (plot, x0, x1, y)
        self.pick_marks, self.shown_picks = {}, {}                 # by plot: its ``Marks``, and the picks drawn on it as (pick, x, y)
        self._marks_given = {}                                     # by plot: what its ``Marks`` were last given
        self._picks = []                                           # the run's picked peaks, as last read (``draw_picks``)
        self._marks_at = {}                                        # by plot: (bottom, top, height in pixels) its marks were placed for
        self._cells_shown, self._bold, self._widths = [], [], {}   # the table's cells as written, which rows are bold, widths of texts
        self.plot_in_use = None                                    # the plot the pointer was over last: Previous view and Reset zoom act on it
        self._integrating = False                                  # the Integrate tool was chosen when the plots were last drawn
        self.ion_marks = {"+": [], "-": []}                        # per polarity: compounds over their ion peaks, (minutes, height, id, proposed)
        self.spectrum_entries = {"+": [], "-": []}                 # per polarity: the mass spectrum's ions to label, in order of need
        self.mz_numbered = {"+": [], "-": []}                      # the m/z written over their ions in each mass spectrum, as placed last
        self.label_marks, self._labels_given = {}, {}              # by plot: the ``Marks`` of its labels, and what they were last given
        self._placers = {}                                         # by plot: what lays its labels out again when its view moves
        tick = QPainterPath(QPointF(0, -.08 - SYMBOL_SHARE))
        tick.lineTo(0, -.08)
        self.symbols = {"": tick, **{shape: theme.marker_path(shape, SYMBOL_SHARE).translated(0, -.23)   # so that it stands on the apex
                                     for shape in theme.MARKER_SHAPES}}
        self.setObjectName("lcViewer")
        pg.setConfigOptions(antialias=True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.heading = _wrapped()                   # the run's name, then what was read from it; the rest of what it states is the tooltip
        self.heading.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.heading)
        # One row of controls that wraps in a narrow viewer: the NMR viewer's tools, the views, then the run's own.
        row = QWidget()
        bar = WrapLayout(row, gap=theme.GAP_SMALL)
        self.tool_buttons, group = tool_buttons(TOOLS, self)
        group.idClicked.connect(self._tool_clicked)
        for button in self.tool_buttons.values():
            bar.addWidget(button)
        bar.addWidget(gap())
        self.back_button = icon_button("Previous view", "The zoom before this one, in the plot the pointer was over last. "
                                       "(Shift + Left)", "back")
        self.forward_button = icon_button("Next view", "The zoom after this one. (Shift + Right)", "forward")
        self.reset_zoom = icon_button("Reset zoom", "Show the whole run at its first height, or the whole spectrum the "
                                      "pointer was over last. (F or double-click)", "fit")
        for button, act in ((self.back_button, self.go_back), (self.forward_button, self.go_forward), (self.reset_zoom, self.zoom_out)):
            button.clicked.connect(act)
            bar.addWidget(button)
        full_place = bar.count()   # the full-screen button follows once the plot it gives the keys to is made
        bar.addWidget(gap())
        self.channel = QComboBox()
        self.channel.setAccessibleName("UV wavelength")
        self.channel.setEditable(True)
        self.channel.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.channel.setToolTip("A recorded channel, or type any wavelength in nm to draw it from the diode-array spectra.")
        self.channel.currentIndexChanged.connect(self.channel_changed)
        self.channel.lineEdit().editingFinished.connect(self.wavelength_typed)
        bar.addWidget(self.channel)
        # More UV traces at once: a check box for every trace the menu beside offers but the one it shows, which
        # stays the one integrated; a checked trace is laid over it in a colour of its own. The check boxes sit in a
        # drop-down, so the bar keeps its width and several can be ticked without it closing. Its one short word never
        # changes (the bar's least width is the frame's limit); the button reads as checked while any is ticked.
        self.also = QToolButton()
        self.also.setText("Traces")
        self.also.setProperty("role", "segment")
        self.also.setCheckable(True)
        self.also.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.also.setToolTip("Lay other UV traces over the one integrated.")
        self.also.setMenu(QMenu(self.also))
        self.also_boxes = {}      # the menu's data, ("channel", name) or ("array", nm) -> its check box
        self.also_checked = set() # labels of the traces checked, kept while runs change
        bar.addWidget(self.also)
        self.masses = QLineEdit()
        self.masses.setAccessibleName("m/z to extract")
        self.masses.setPlaceholderText("Ions: m/z, e.g. 163.1")
        self.masses.setClearButtonEnabled(True)
        self.masses.setMinimumWidth(min(170, self.masses.fontMetrics().horizontalAdvance(self.masses.placeholderText()) + 32))
        self.masses.setMaximumWidth(170)
        self.masses.setToolTip("Draw the extracted-ion traces of these m/z values. Empty: the ions of the structure selected "
                               "in the bank, else of the selected peak.")
        self.masses.editingFinished.connect(self.draw_ion_traces)
        bar.addWidget(self.masses)
        self.superimpose = QPushButton("Superimpose")
        self.superimpose.setProperty("role", "segment")
        self.superimpose.setCheckable(True)
        self.superimpose.setToolTip("Lay the timepoints over each other instead of stacking them.")
        self.superimpose.toggled.connect(self.draw_chromatograms)
        bar.addWidget(self.superimpose)
        self.reset = QPushButton("Reset")
        self.reset.setProperty("role", "ghost")
        self.reset.setToolTip("Go back to the app's own integration of this trace.")
        self.reset.clicked.connect(self.reset_integration)
        bar.addWidget(self.reset)
        layout.addWidget(row)

        self.uv_plot = self._plot("UV (mAU)")
        self.ion_plots = {"+": self._plot("+ ions"), "-": self._plot("− ions")}
        self.chromatograms = [self.uv_plot, *self.ion_plots.values()]
        self.keep_full_screen(self.uv_plot, "Shift Happens: LC-MS run", "run")
        bar.insertWidget(full_place, self.full_button)
        self.ion_panels = {mode: self._foldable(mode, plot) for mode, plot in self.ion_plots.items()}
        traces = self.traces = QSplitter(Qt.Orientation.Vertical)
        for plot in self.chromatograms:
            plot.partners = [other.getViewBox() for other in self.chromatograms if other is not plot]
            plot.getViewBox().tools = ("zoom", "pan", "select", "pick", "measure")
            plot.getViewBox().follows = True   # the wheel zooms the time, and the height follows it (``lc_plot.follow``)
            if plot is not self.uv_plot:
                plot.setXLink(self.uv_plot.getViewBox())
                plot.addLegend(offset=(-8, 4), labelTextSize="8pt", labelTextColor=QUIET)
            plot.getViewBox().range_selected.connect(self.select_stretch)
            plot.scene().sigMouseMoved.connect(lambda where, plot=plot: self.read_out(plot, where))
            traces.addWidget(plot if plot is self.uv_plot else self.ion_panels["+" if plot is self.ion_plots["+"] else "-"])
        traces.setSizes([300, 170, 170])
        for mode, plot in self.ion_plots.items():
            self._placers[plot] = lambda mode=mode: self.place_ion_marks(mode)
            plot.getViewBox().sigResized.connect(self._range_moved)
        for mode in str(_settings().value(FOLD_KEY, "") or ""):
            if mode in self.ion_panels:
                self.fold_ions(mode, True)
        self._label_time()
        view = self.uv_plot.getViewBox()
        view.tools = tuple(tool for tool, _, _ in TOOLS)   # the integration is the UV trace's
        view.grabber, view.mover = self.grab_point, self.drag_point
        view.sigRangeChanged.connect(lambda *_: self.place_labels())   # a label never crosses the plot's edge
        view.sigResized.connect(lambda *_: self.place_labels())
        self.uv_plot.addLegend(offset=(-8, 4), labelTextSize="8pt", labelTextColor=QUIET)
        self.markers = pg.ScatterPlotItem(hoverable=True, tip=lambda x, y, data: self.marker_tip(data))
        self.markers.sigClicked.connect(self.marker_clicked)
        self.bands = [pg.LinearRegionItem(movable=False, brush=pg.mkBrush(*QColor(SELECTED).getRgb()[:3], 30), pen=pg.mkPen(None))   # lies over the traces
                      for _ in self.chromatograms]
        self.cursors = [pg.InfiniteLine(angle=90, pen=pg.mkPen(SELECTED, width=1.2)) for _ in self.chromatograms]

        self.iso = self._plot("nm", dimension=2)
        self.iso.setLabel("bottom", "min")
        self.iso.setXLink(view)
        self.iso.getViewBox().tools = ("zoom", "pan")
        self.iso_image = pg.ImageItem()
        self.iso_image.setColorMap(pg.colormap.get("viridis"))
        self.iso.addItem(self.iso_image)
        # The wavelength line can be dragged up and down: the chromatogram follows it when it is let go.
        self.iso_lines = (pg.InfiniteLine(angle=90, pen=pg.mkPen(PAPER, width=1.2)),
                          pg.InfiniteLine(angle=0, movable=True, pen=pg.mkPen(PAPER, width=1.2),
                                          hoverPen=pg.mkPen(PAPER, width=2.5)))
        self.iso_lines[1].setToolTip("Drag to draw the chromatogram at another wavelength.")
        self.iso_lines[1].sigPositionChangeFinished.connect(self.iso_line_moved)
        for line in self.iso_lines:
            self.iso.addItem(line, ignoreBounds=True)
        self.iso.scene().sigMouseMoved.connect(self.iso_read_out)
        iso_page = QWidget()
        iso_layout = QVBoxLayout(iso_page)
        iso_layout.setContentsMargins(0, 0, 0, 0)
        # Beside the map, its colour levels, made when the tab is first opened (``_levels``): the first one built
        # in a process takes 1.5 s, three times what the whole viewer may take to appear.
        self.iso_levels = None
        self.iso_row = QHBoxLayout()
        self.iso_row.setContentsMargins(0, 0, 0, 0)
        self.iso_row.setSpacing(0)
        self.iso_row.addWidget(self.iso, 1)
        iso_layout.addLayout(self.iso_row, 1)
        self.iso_caption = theme.Elided()           # one line: the colour scale; the whole sentence is its tooltip
        self.iso_caption.setProperty("role", "muted")
        iso_layout.addWidget(self.iso_caption)
        self.views = QTabWidget()
        self.views.setDocumentMode(True)
        self.views.addTab(traces, "Chromatograms")
        self.views.addTab(iso_page, "Isoabsorbance")
        self.views.setTabToolTip(1, "Every diode-array spectrum of the run: time across, wavelength up, absorbance as color.")
        self.views.currentChanged.connect(self._tab_changed)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(4)
        self.caption = theme.Elided()               # one short line; the whole sentence is its tooltip
        self.caption.setAccessibleName("Spectra shown")
        side_layout.addWidget(self.caption)
        self.background = QCheckBox("Subtract the background")
        self.background.setChecked(True)
        self.background.setToolTip("Under an integrated peak: the spectra at its two baseline points, drawn between them as "
                                   f"its baseline is. Elsewhere, over a stretch: the mean of the {lcms.FLANK_MIN:.2f} min "
                                   "before and after it.")
        self.background.toggled.connect(self.draw_spectra)
        side_layout.addWidget(self.background)
        self.spectrum_plots = {"+": self._plot("+ ions"), "-": self._plot("− ions")}
        self.spectrum_plots["-"].setLabel("bottom", "m/z")
        self.spectrum_plots["-"].setXLink(self.spectrum_plots["+"].getViewBox())
        self.uv_spectrum = self._plot("UV (mAU)")
        self.uv_spectrum.setLabel("bottom", "nm")
        self.uv_spectrum.addLegend(offset=(-8, 4), labelTextSize="8pt", labelTextColor=QUIET)
        spectra = self.spectra = QSplitter(Qt.Orientation.Vertical)
        for mode, plot in self.spectrum_plots.items():
            plot.getViewBox().tools = ("zoom", "pan", "pick", "measure")
            plot.scene().sigMouseMoved.connect(lambda where, plot=plot: self.read_out(plot, where, "m/z {:.1f}"))
            self._placers[plot] = lambda mode=mode: self.place_spectrum_labels(mode)
            plot.getViewBox().sigResized.connect(self._range_moved)
            spectra.addWidget(plot)
        self.uv_spectrum.getViewBox().tools = ("zoom", "pan", "measure")
        self.uv_spectrum.scene().sigMouseMoved.connect(lambda where: self.read_out(self.uv_spectrum, where, "{:.0f} nm"))
        spectra.addWidget(self.uv_spectrum)
        side_layout.addWidget(spectra, 1)
        side_layout.addStretch()   # takes the room while nothing is selected and the spectra plots are hidden
        self.shown_sticks = {"+": (np.array([]), np.array([])), "-": (np.array([]), np.array([]))}
        # What the spectra plots hold is made once and given new data at each selection: new items cost a second paint
        # (a text item places itself at its first paint) and most of a click's time. Per mode: the ions, those the
        # shown compounds' (each in its colour), and their words in one ``Marks`` (``place_spectrum_labels``).
        self.bars = {mode: [pg.BarGraphItem(x=[0.], height=[0.], width=.6) for _ in range(2)] for mode in "+-"}
        for mode, plot in self.spectrum_plots.items():
            for bar in self.bars[mode]:
                bar.setVisible(False)
                plot.addItem(bar)
        self.ion_curves = {mode: [] for mode in "+-"}       # the traces of each ion plot, given new data at each change
        self.overlay_curves = []                            # the measured spectra laid over the UV spectrum
        self.uv_curve = pg.PlotDataItem(pen=pg.mkPen(TRACE_COLOURS[0], width=1.6), name="this selection")
        self.uv_curve.setZValue(1)   # over the measured spectra laid beside it
        self.uv_spectrum.addItem(self.uv_curve)
        self.uv_spectrum.addItem(pg.InfiniteLine(lcms.MATCH_FROM_NM, angle=90, pen=pg.mkPen(RULE, style=Qt.PenStyle.DashLine)), ignoreBounds=True)

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.views)
        top.addWidget(side)
        top.setStretchFactor(0, 3)
        top.setStretchFactor(1, 2)
        top.setSizes([600, 400])   # three fifths to the chromatograms at any width, not what the size hints give

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setAccessibleName("LC-MS peaks")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        for column, tip in HEADER_TIPS.items():
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setIconSize(QSize(18, 18))
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self.row_selected)
        self.table.cellClicked.connect(self.cell_clicked)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)   # ask about a peak from its row
        self.table.customContextMenuRequested.connect(self.table_menu)
        whole = QSplitter(Qt.Orientation.Vertical)
        whole.addWidget(top)
        whole.addWidget(self.table)
        self.table.setMinimumHeight(64)
        whole.setSizes([640, 250])
        layout.addWidget(whole, 1)
        foot = QHBoxLayout()
        self.reading = theme.Elided(HINT)          # one line: what lies under the pointer, else how to use the plots (whole in its tooltip)
        self.reading.setProperty("role", "muted")
        self.reading.setAccessibleName("Under the pointer")
        foot.addWidget(self.reading, 1)
        self.small = QCheckBox("Every ion peak")
        self.small.setToolTip("List every UV peak and ion group of the run's peak list, one row each, instead of one row per "
                              "compound (its adducts, isotopes and fragments together, background left out).")
        self.small.toggled.connect(self.fill_table)
        foot.addWidget(self.small)
        layout.addLayout(foot)

        self.arrived.connect(self._deliver)
        session.changed.connect(self.session_changed)
        session.spectrum_selected.connect(self.spectrum_selected)
        session.timepoint_selected.connect(self.reload)
        session.structure_selected.connect(self.structure_selected)
        session.peak_selected.connect(self.peak_selected)
        session.selection_cleared.connect(self._selection_cleared)   # Esc anywhere in the workbench
        session.finished.connect(self.rematch)   # the consultation's record, and the LC-MS peaks it claims, are kept after its structures
        self.plot_in_use = self.uv_plot
        self._sync_navigation()
        self.reload()

    def busy(self) -> bool:
        """Whether runs are still being read or structures matched: the frame keeps its "Opening ..." page up until
        this is False."""
        return self._jobs > 0

    def _background(self, kind, work, done):
        """Do ``work`` on another thread and hand its result to ``done`` here; a later request of the same kind
        makes an earlier one's result go unused."""
        token = self._requests[kind] = self._requests.get(kind, 0) + 1
        self._jobs += 1

        def run():
            try:
                result = work()
            except Exception as error:   # said under the plots; nothing here may take the window down
                result = error
            try:
                self.arrived.emit((kind, token, done, result))
            except RuntimeError:         # the viewer was closed meanwhile
                pass
        QThreadPool.globalInstance().start(run)

    def _deliver(self, item):
        kind, token, done, result = item
        self._jobs -= 1
        if token != self._requests.get(kind):
            return
        if isinstance(result, Exception):
            self.loading = None
            self.reading.setText(f"The LC-MS run could not be read: {result}")
            return
        done(result)

    def _plot(self, left, dimension=1):
        plot = GesturePlotWidget(dimension=dimension, background=PAPER)
        plot.setMinimumSize(120, 46)
        plot.setLabel("left", left)
        for name in ("left", "bottom"):
            axis = plot.getAxis(name)
            axis.setPen(pg.mkPen(RULE))
            axis.setTextPen(pg.mkPen(QUIET))
            axis.setStyle(tickFont=QFont("Arial", 8))
            axis.label.setFont(QFont("Arial", 8))
        plot.getAxis("left").setWidth(AXIS_WIDTH)
        plot.getAxis("left").enableAutoSIPrefix(False)
        plot.escaped.connect(self.clear_selected)
        plot.deleted.connect(self.delete_pick)
        view = plot.getViewBox()   # methods, not lambdas: Qt drops these connections when the viewer goes
        view.clicked.connect(self._clicked)
        view.context.connect(self._context)
        view.dragged.connect(self._dragged)
        view.tool_changed.connect(self._tool_changed)
        view.navigation_changed.connect(self._sync_navigation)
        view.sigRangeChanged.connect(self._range_moved)
        return plot

    def _plots(self):
        return [*self.chromatograms, *self.spectrum_plots.values(), self.uv_spectrum, self.iso]

    @staticmethod
    def _plot_of(view):
        return getattr(view, "plot_widget", None)

    def _foldable(self, mode, plot):
        """The ion traces of one polarity in a panel the user can fold to one line:
        a chevron in the plot's top left corner folds it, and the line left in its place opens it again."""
        panel, words = QWidget(), "+ ion traces" if mode == "+" else "− ion traces"
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        panel.opener = theme.set_role(QToolButton(), "ghost")
        panel.opener.setText(words)
        panel.opener.setIcon(line_icon("unfold"))
        panel.opener.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        panel.opener.setToolTip(f"Show the {words} again.")
        panel.opener.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        panel.opener.clicked.connect(lambda: self.fold_ions(mode, False))
        panel.opener.hide()
        panel.fold = theme.set_role(icon_button(f"Fold the {words}", "Fold them to one line, to give the other traces the "
                                                "room; the line left opens them again.", "fold"), "ghost")
        panel.fold.setParent(plot)
        panel.fold.move(2, 2)
        panel.fold.clicked.connect(lambda: self.fold_ions(mode, True))
        panel.opened = 170   # the height the panel takes again when opened, in pixels
        layout.addWidget(panel.opener)
        layout.addWidget(plot)
        return panel

    def fold_ions(self, mode, folded):
        """Fold the ion traces of one polarity to one line, or open them again with the height they had; the choice is
        kept for this user (``FOLD_KEY``) and every run opens so."""
        panel, plot = self.ion_panels[mode], self.ion_plots[mode]
        if plot.isHidden() == folded:
            return
        sizes, place = self.traces.sizes(), self.traces.indexOf(panel)
        if folded and sizes[place] > 0:
            panel.opened = sizes[place]
        plot.setVisible(not folded)
        panel.opener.setVisible(folded)
        panel.setMaximumHeight(panel.opener.sizeHint().height() if folded else 16777215)   # Qt's QWIDGETSIZE_MAX
        if not folded:   # the room it gives back comes from the UV trace
            sizes[0], sizes[place] = max(sizes[0] - (panel.opened - sizes[place]), 0), panel.opened
            self.traces.setSizes(sizes)
            view = plot.getViewBox()
            view.catch_up()   # the time it missed while folded; its height fitted to it
            view.follow()
            self.place_ion_marks(mode)
        chosen = "".join(each for each in "+-" if self.ion_plots[each].isHidden())
        if str(_settings().value(FOLD_KEY, "") or "") != chosen:
            _settings().setValue(FOLD_KEY, chosen)
        self._label_time()

    def _label_time(self):
        """The time axis's "min" under the lowest chromatogram shown."""
        shown = [plot for plot in self.chromatograms if not plot.isHidden()
                 and not any(plot is self.ion_plots[mode] and self.ion_panels[mode].isHidden() for mode in "+-")]
        for plot in self.chromatograms:
            plot.setLabel("bottom", "min" if shown and plot is shown[-1] else "")

    # ---- the tools and the views (the NMR viewer's row) -------------------------------------------------------------

    def set_tool(self, tool):
        """Choose the tool of every plot, as its button does: Zoom or Pan chosen again moves on to its next mode."""
        self.uv_plot.getViewBox().set_tool(tool)   # the other plots take it (``_tool_changed``)

    def _tool_clicked(self, place):
        self.set_tool(TOOLS[place][0])

    def _integrating_now(self) -> bool:
        return self.uv_plot.getViewBox().tool == "integrate"

    def _tool_changed(self):
        """A plot's tool changed (a button, or a key in that plot): every plot takes it, the buttons say it, and the
        baseline points show while integrating."""
        source = self.sender()
        if source is not None:
            for plot in self._plots():
                plot.getViewBox().take_tool(source)
        view = self.uv_plot.getViewBox()
        show_tool(self.tool_buttons, TOOLS, view.tool, view.zoom_mode, view.pan_axis)
        if self._integrating != self._integrating_now():
            self._integrating = self._integrating_now()
            self.reading.setText(EDIT_HINT if self._integrating else HINT)
            self.draw_integration()

    def _sync_navigation(self):
        view = (self.plot_in_use or self.uv_plot).getViewBox()
        self.back_button.setEnabled(view.history_index > 0)
        self.forward_button.setEnabled(view.history_index < len(view.history) - 1)

    def go_back(self):
        (self.plot_in_use or self.uv_plot).getViewBox().back()

    def go_forward(self):
        (self.plot_in_use or self.uv_plot).getViewBox().forward()

    def zoom_out(self):
        """Reset zoom: the whole run in every chromatogram, or the whole of the spectrum the pointer was over last."""
        plot = self.plot_in_use or self.uv_plot
        if plot in self.chromatograms:
            self.fit()
        else:
            plot.getViewBox().fit_spectrum()

    def _use(self, plot):
        if plot is not self.plot_in_use:
            self.plot_in_use = plot
            self._sync_navigation()

    def _clicked(self, x, y):
        """A left click in any plot: a picked mark there is selected; with Pick peaks a peak top is picked; then what a
        click does in that plot (select a time, add a baseline point, draw an ion's trace or a wavelength's)."""
        plot = self._plot_of(self.sender())
        near = self._pick_near(plot, x, y)
        if near or self.picked:
            self.picked = near["id"] if near else None
            self.draw_picks()
        picking = plot.getViewBox().tool == "pick" and "pick" in plot.getViewBox().tools
        if picking and not near:
            self.pick_at(plot, x, y)
        if plot is self.uv_plot:
            self.uv_clicked(x, y)
        elif plot in self.chromatograms:
            self.select_time(x)
        elif plot in self.spectrum_plots.values():
            if not picking:
                self.extract_clicked("+" if plot is self.spectrum_plots["+"] else "-", x)
        elif plot is self.uv_spectrum:
            self.show_wavelength(x)
        elif plot is self.iso:
            self.iso_clicked(x, y)

    def _context(self, x, y, where):
        self.show_menu(x, y, where, self._plot_of(self.sender()))

    def _dragged(self, tool, x0, y0, x1, y1, finished):
        plot = self._plot_of(self.sender())
        if tool == "measure":
            self.show_measure(plot, x0, x1, finished, y0)
        elif finished and tool == "pick":
            self.pick_between(plot, min(x0, x1), max(x0, x1), x0, y0)
        elif finished and tool == "integrate" and plot is self.uv_plot:
            self.integrate_stretch(min(x0, x1), max(x0, x1))

    def _range_moved(self, view, *_):
        """Marks keep their size on screen and stay inside the plot: placed again on the plot that moved, when its
        heights moved (a pan or zoom across moves each mark with its trace as it is placed). Labels are laid out again
        for any move or size: which fit beside which depends on both."""
        plot = self._plot_of(view)
        place = self._placers.get(plot)
        if place is not None:
            place()
        if self.shown_picks.get(plot) or (self.measured and self.measured[0] is plot):
            if self._marks_at.get(plot) != (*view.viewRange()[1], view.height()):
                self.draw_picks(plot)

    # ---- peaks the chemist picks, and a measured distance -----------------------------------------------------------

    def _curves_at(self, plot):
        """What a pick or a measure on ``plot`` can take, of the run in the table: [(trace name as ``lc_peaks`` keeps it,
        x, values as recorded, drawn divided by)]. A mass spectrum's x and values are its ions (``sticks``)."""
        if plot is self.uv_plot:
            return [(self._channel_key(), self.trace[0], self.trace[1], 1.)] if self.trace is not None else []
        for mode in "+-":
            if plot is self.ion_plots[mode]:
                return self.ion_drawn[mode]
            if plot is self.spectrum_plots[mode]:
                mz, heights = self.shown_sticks[mode]
                return [(f"{mode} mass spectrum", mz, heights, 1.)] if len(mz) else []
        if plot is self.uv_spectrum and self.uv_curve.xData is not None:
            return [("UV spectrum", self.uv_curve.xData, self.uv_curve.yData, 1.)]
        return []

    def _curve_near(self, plot, x, y):
        """Of ``_curves_at``, the trace drawn nearest to (x, y), or None."""
        curves = self._curves_at(plot)
        if len(curves) > 1 and y is not None:
            return min(curves, key=lambda curve: abs(float(np.interp(x, curve[1], curve[2])) / curve[3] - y))
        return curves[0] if curves else None

    def _top(self, plot, x, y=None):
        """(trace, minutes or m/z, value as recorded) of the peak top a click at (x, y) means on ``plot``, or None: on a
        trace, the top within ``REACH`` pixels, climbed to its summit; on a mass spectrum, the ion within reach."""
        curve = self._curve_near(plot, x, y)
        if curve is None:
            return None
        name, xs, values, _ = curve
        across = plot.getViewBox().viewPixelSize()[0]
        if name.endswith("mass spectrum"):
            near = int(np.argmin(np.abs(xs - x)))
            return (name, float(xs[near]), float(values[near])) if abs(xs[near] - x) <= max(REACH * across, 1.) else None
        place = int(np.clip(np.searchsorted(xs, x), 0, len(xs) - 1))
        step = float(np.median(np.diff(xs))) if len(xs) > 1 else 1.
        top = nearest_peak(np.asarray(values, dtype=float), place, max(2, int(REACH * across / step)), 0.)
        return name, float(xs[top]), float(values[top])

    def _as_pick(self, name, where, value):
        """A picked peak as ``add_lc_peaks`` keeps it: a mass spectrum's at the time selected."""
        if name.endswith("mass spectrum"):
            minutes = self.peak["time"] if self.peak else sum(self.stretch) / 2
            return {"trace": name, "minutes": float(minutes), "height": value, "mz": where}
        return {"trace": name, "minutes": where, "height": value, "mz": None}

    def _add_picks(self, picks):
        """Keep the picks not picked already (the same trace, time and m/z); returns their ids."""
        def key(pick):
            return pick["trace"], round(pick["minutes"], 4), None if pick["mz"] is None else round(pick["mz"], 2)
        known = {key(pick) for pick in self.session.lc_peaks(self.experiment_id)}
        new = [pick for pick in picks if key(pick) not in known]
        return self.session.add_lc_peaks(self.experiment_id, new) if new and self.run else []

    def pick_at(self, plot, x, y=None):
        """Pick the peak top a click at (x, y) means on ``plot``; it becomes the selected pick."""
        top = self._top(plot, x, y)
        made = self._add_picks([self._as_pick(*top)]) if top else []
        if made:
            self.picked = made[-1]
            self.draw_picks()

    def pick_between(self, plot, low, high, x=None, y=None):
        """Pick every peak top between ``low`` and ``high`` on the trace nearest (x, y): those standing out by six times the
        noise and 2 % of the tallest in the stretch (``peaks_between``), or on a mass spectrum every ion of at least 5 %
        of the tallest there."""
        curve = self._curve_near(plot, (low + high) / 2 if x is None else x, y)
        if curve is None:
            return
        name, xs, values, _ = curve
        values = np.asarray(values, dtype=float)
        if name.endswith("mass spectrum"):
            inside = np.flatnonzero((xs >= low) & (xs <= high))
            tops = [int(i) for i in inside if values[i] >= .05 * values[inside].max()] if len(inside) else []
        else:
            tops = peaks_between(np.asarray(xs, dtype=float), values, low, high, noise_level(values))
        self._add_picks([self._as_pick(name, float(xs[i]), float(values[i])) for i in tops])

    def delete_pick(self):
        """Delete: remove the selected picked peak."""
        if self.picked:
            gone, self.picked = self.picked, None
            self.session.remove_lc_peaks([gone])

    def _pick_near(self, plot, x, y=None):
        """The picked peak whose mark stands within reach of (x, y) on ``plot``, or None."""
        shown = self.shown_picks.get(plot) or []
        if not shown:
            return None
        across, up = plot.getViewBox().viewPixelSize()
        apart = [(abs(place - x) / across, pick) for pick, place, top in shown
                 if y is None or -REACH <= (y - top) / up <= 6 * REACH]   # the mark and its words stand over the top
        near = min(apart, key=lambda item: item[0], default=None)
        return near[1] if near and near[0] <= REACH else None

    def show_measure(self, plot, x0, x1, finished, y=None):
        """Measure: a line from ``x0`` to ``x1`` at height ``y`` with the distance over it; once let go, each end on the
        peak top nearest it."""
        if finished:
            x0, x1 = ((self._top(plot, x, y) or (None, x))[1] for x in (x0, x1))
        before = self.measured[0] if self.measured else plot
        self.measured = (plot, x0, x1, sum(plot.getViewBox().viewRange()[1]) / 2 if y is None else y)
        for each in {before, plot}:   # per mouse move: the plots it was and is on, from the picks read last
            self.draw_picks(each)

    def _distance_text(self, plot, apart):
        if plot in self.spectrum_plots.values():
            return f"Δ m/z {apart:.2f}"
        if plot is self.uv_spectrum:
            return f"Δ {apart:.0f} nm"
        return f"Δ {apart:.3f} min = {60 * apart:.1f} s"

    def draw_picks(self, plot=None):
        """The chemist's picked peaks, each over the top of the trace it was picked on (a mass spectrum's while the time it
        was picked at is selected), and the distance measured last; on every plot, or (``plot``) on one whose view
        moved, from the picks read last. A mark with no room over its top stands lower, its words beside it."""
        if plot is None:
            self._picks = self.session.lc_peaks(self.experiment_id) if self.run else []
        for plot in [plot] if plot is not None else (*self.chromatograms, *self.spectrum_plots.values(), self.uv_spectrum):
            view = plot.getViewBox()
            curves = {name: (xs, values, factor) for name, xs, values, factor in self._curves_at(plot)}
            up, ceiling = view.viewPixelSize()[1], view.viewRange()[1][1]
            self._marks_at[plot] = (*view.viewRange()[1], view.height())
            spots, words, lines, shown = [], [], [], []
            for pick in self._picks:
                if pick["trace"] not in curves:
                    continue
                xs, values, factor = curves[pick["trace"]]
                if pick["mz"] is not None:   # a mass spectrum's: while its time is selected, on its ion as now drawn
                    if self.stretch is None or not self.stretch[0] - .005 <= pick["minutes"] <= self.stretch[1] + .005:
                        continue
                    x, near = pick["mz"], np.abs(xs - pick["mz"])
                    top = float(values[int(np.argmin(near))]) if near.min() <= self.tolerance else pick["height"]
                    numbered = any(abs(mz - x) <= self.tolerance for mz in self.mz_numbered[pick["trace"][0]])
                    rise, text = 16, "" if numbered else f"{x:.1f}"   # over the ion's own number, which says its m/z
                else:
                    x, top, rise, text = pick["minutes"], pick["height"] / factor, 0, _minutes(pick["minutes"])
                top = min(top, ceiling - (rise + 12) * up)
                colour = SELECTED if pick["id"] == self.picked else CHEMIST
                word = {"x": x, "y": top, "text": text, "color": colour if colour == SELECTED else QUIET, "size": 11, "paper": True}
                if (ceiling - top) / up >= rise + 16 + word_length(word):
                    word.update(vertical=True, shift=(0, -13 - rise))
                else:
                    word.update(anchor=(0, .5), shift=(6, -7 - rise))
                spots.append({"x": x, "y": top, "size": 7, "symbol": "t", "color": colour, "fill": colour, "shift": (0, -7 - rise)})
                if text:
                    words.append(word)
                shown.append((pick, x, top))
            if self.measured and self.measured[0] is plot:
                _, x0, x1, y = self.measured
                lines.append(([(x0, y - 6 * up), (x0, y + 6 * up), (x0, y), (x1, y), (x1, y - 6 * up), (x1, y + 6 * up)],
                              pg.mkPen(CHEMIST, width=1.5)))
                words.append({"x": (x0 + x1) / 2, "y": y, "anchor": (.5, 1), "shift": (0, -8), "color": CHEMIST, "size": 11,
                              "paper": True, "text": self._distance_text(plot, abs(x1 - x0))})
            self.shown_picks[plot] = shown
            marks = self.pick_marks.get(plot)
            if marks is None:
                marks = self.pick_marks[plot] = Marks()
                marks.setZValue(25)
            if marks.scene() is None:   # a plot cleared to be drawn again lets it go
                plot.addItem(marks, ignoreBounds=True)
            if self._marks_given.get(plot) != (words, spots, lines):   # unchanged, the plot is not painted again for them
                self._marks_given[plot] = (words, spots, lines)
                marks.show_marks(words, spots, lines)

    # ---- what to show ---------------------------------------------------------------------------------------------

    def session_changed(self, kind):
        """Read again what changed. A compound ticked in the bank ("shown structures") leaves the runs as they are, so the
        view and the selection stay; "shown" (the timepoints stacked) reads the runs again only when they changed."""
        if kind in ("spectra", "timepoints") or (kind == "shown" and [item["id"] for item in self._runs_wanted()] != self.run_ids):
            self.reload()
        elif kind == "shown structures" and self._tucked():
            self.waiting.add("rematch")   # matched again when the panel is shown
        elif kind in ("structures", "assignments", "shown", "shown structures"):
            self.rematch()
        elif kind == "results":
            self.show_heading()   # analyzed from LC-MS only, or not
        elif kind == "questions" and self.run is not None:
            self.fill_table()     # a peak asked about carries its "?"
        elif kind == "lc peaks":
            self.draw_picks()

    def spectrum_selected(self, experiment_id):
        if any(item["id"] == experiment_id for item in self._runs_listed()):
            self.reload()

    def _runs_listed(self):
        return [item for item in self.session.experiments() if item["kind"] == "LC-MS"]

    def _runs_wanted(self):
        """The runs to draw: the selected run, else the selected timepoint's, then the run of every other shown timepoint."""
        listed = self._runs_listed()
        mine = [item for item in listed if item["timepoint_id"] == self.session.selected_timepoint()]
        current = next((item for item in listed if item["id"] == self.session.selected_spectrum()), None) or (mine or listed or [None])[0]
        if current is None:
            return []
        beside = [next((item for item in listed if item["timepoint_id"] == timepoint and item is not current), None)
                  for timepoint in self.session.shown_timepoints() if timepoint != current["timepoint_id"]]
        return [current] + [item for item in beside if item]

    def reload(self):
        """Read the runs to draw on a worker thread, and show them when they are read; the first is the one whose peaks
        the table lists. What the store holds (lists, structures, assignments, settings) is read here, the arrays there."""
        wanted, listed = self._runs_wanted(), self._runs_listed()
        timepoints = {item["id"]: item for item in self.session.timepoints()}
        structures = self.session.structures()
        assigned = {item["id"]: self.session.assignments(item["id"]) for item in listed}
        tolerance, polarity = float(self.session.setting("mz_tolerance_da", .3)), self.session.setting("ms_polarity", "+")
        app = self.session.app_marks_shown()
        self.loading = wanted[0]["name"] if wanted else None
        if wanted:
            self.heading.setText(f'<b style="color: {INK}">{escape(self.loading)}</b> · reading the run…')
        session = self.session

        def read():
            spectra = {item["id"]: session.spectrum(item["id"]) for item in listed}
            current = spectra.get(wanted[0]["id"]) if wanted else None
            known = {wanted[0]["id"]: matches(current, structures, assigned.get(wanted[0]["id"], []), tolerance, polarity,
                                              session.store, wanted[0]["timepoint_id"], app)} if current else {}
            if current and lc_table.default_key(current):   # the app's integration of the trace shown first, kept by lc_table
                lc_table.automatic(wanted[0]["id"], lc_table.default_key(current), current)
            parts = compounds(current) if current else (None, [])
            return {"wanted": wanted, "spectra": spectra, "structures": structures, "known": known, "tolerance": tolerance, "parts": parts,
                    "groups": lcms.chromophores(current["peaks"], current.get("array")) if current else [],
                    "scale": colour_scale(current["array"]) if current and current.get("array") is not None else None,
                    "references": measured(spectra, listed, timepoints, structures, assigned, tolerance, polarity, known, app),
                    "names": {key: item["name"] for key, item in timepoints.items()}}
        self._background("runs", read, self._show_read)

    def _show_read(self, read):
        """The runs have been read: show them."""
        wanted, spectra = read["wanted"], read["spectra"]
        self.loading = None
        self.run_ids = [item["id"] for item in wanted]
        self.experiment_id = self.run_ids[0] if wanted else ""
        self.run = spectra.get(self.experiment_id) if wanted else None
        self.timepoint_id = wanted[0]["timepoint_id"] if wanted else None
        self.runs = [(read["names"].get(item["timepoint_id"], item["name"]), spectra[item["id"]]) for item in wanted]
        self._sums = {}   # ion traces of these runs (``_ion_sum``)
        self.stretch, self.peak = None, None
        self.tolerance, self.references, self.iso_scale = read["tolerance"], read["references"], read["scale"]
        self.superimpose.setVisible(len(self.runs) > 1)
        self._take_structures(read["structures"], *(read["known"].get(self.experiment_id) or ({}, [], {})))
        self.groups = read["groups"]
        self.components, self.background_ions = read["parts"]
        self.show_run()

    def show_run(self):
        run = self.run
        self.picked, self.measured = None, None
        self.channel.blockSignals(True)
        self.channel.clear()
        if run:   # the traces and the one opened on, as lc_table gives them to the report too
            for key, label in lc_table.choices(run):
                if key.startswith("array "):
                    self._add_wavelength(float(key.split()[1]))
                else:
                    self.channel.addItem(label, ("channel", key))
            first = lc_table.default_key(run)
            self.channel.setCurrentIndex(max(0, self.channel.findData(("array", float(first.split()[1])) if first and first.startswith("array ")
                                                                      else ("channel", first))))
        self.channel.lineEdit().setReadOnly(not run or run.get("array") is None)
        self.channel.blockSignals(False)
        negative = bool(run) and self._detector(run, mode="-") is not None
        self.ion_panels["-"].setVisible(negative)
        self.spectrum_plots["-"].setVisible(negative)
        self._label_time()
        self.spectrum_plots["+"].setLabel("bottom", "" if negative else "m/z")
        self.draw_iso()
        self.draw_ion_traces()
        self.channel_changed()
        self.fit()

    def show_heading(self):
        """The run's name and what was read from it, wrapped; the rest of what the run states is behind the "i"."""
        run = self.run
        if self.loading:
            return   # the heading says the run is being read
        if not run:
            self.heading.setText(f'<b style="color: {INK}">No LC-MS run</b> · add a run folder (.rslt or .D) to this experiment '
                                 "to see its chromatograms.")
            self.heading.setToolTip("")
            return
        modes = {detector.get("polarity") for detector in run["detectors"] if detector["kind"] == "MS"}
        words = [f"{len([row for row in self.rows if row['peak'] is not None and not row['zone']])} peaks integrated",
                 "both polarities" if modes == {"+", "-"} else {"+": "positive mode", "-": "negative mode"}.get(
                     next(iter(modes), None), "polarity not recorded: read as positive") if modes else "no mass spectra"]
        if self.integration and self.integration["edited"]:
            words.append("integration edited by you")
        headline = self.session.lcms_headline(self.timepoint_id)
        if headline:   # no NMR spectrum at this timepoint: the analysis read masses alone
            words.append("analyzed from LC-MS only")
        self.heading.setText(f'<b style="color: {INK}">{escape(run["source"] or "LC-MS")}</b> · ' + escape(" · ".join(words)))
        notes = ["UV traces are drawn as recorded; an area lies between the trace and the peak's baseline, in mAU x s."]
        if run["run"].get("delay_min") is not None and modes:
            notes.append(f"Ion traces are moved back {60 * run['run']['delay_min']:.1f} s, the mass spectrometer's delay "
                         f"({run['run'].get('delay_from', 'estimated')}).")
        if headline:
            notes.insert(0, "A" + headline.removeprefix("Finished, a") + " Masses say which compounds may be present, "
                         "not how much of each.")
        self.heading.setToolTip(" ".join(notes))

    def _take_structures(self, structures, fits, chosen, opened):
        """Take the bank's structures, which of them is seen at which peak (``lcms.combine``'s rule, worked out on a
        worker thread), a reagent's adducts last, and the peaks none of them explains."""
        # Marks are drawn for the compounds ticked as shown in the bank; until structures() says which, all are.
        self.shown = {item["id"] for item in structures if item.get("shown", True)}
        self.structure_id = self.selected_id if self.selected_id in self.shown else ""
        self.names, self.smiles = ({item["id"]: item[key] for item in structures} for key in ("name", "smiles"))
        # The marker's number is the session's; until structures() carries it, the place in the list.
        self.marker_index = {item["id"]: item["marker"] if isinstance(item.get("marker"), int) else place
                             for place, item in enumerate(structures)}
        self.fits, self.chosen, self.opened = (fits, chosen, opened) if self.run else ({}, [], {})
        # the peaks a Quick or Full analysis gave a structure: they lead the app's own mass match (``lc_table.compound``)
        self.told = lc_table.told_of(self.session.assignments(self.experiment_id)) if self.run and self.session.app_marks_shown() else []
        self.kept = {item["id"] for item in structures if item["kept"]}
        self.claims = lc_table.model_claims(self.session.store, self.timepoint_id) if self.run else []

    def rematch(self):
        """The bank's structures, their ticks or the chemist's assignments changed: match again on a worker thread, then
        redraw what depends on it. The runs, the view and the selection stay."""
        if not self.run or self.loading:
            if not self.loading:
                self._take_structures(self.session.structures(), {}, [], {})
            return
        run, listed, structures = self.run, self._runs_listed(), self.session.structures()
        timepoints = {item["id"]: item for item in self.session.timepoints()}
        assigned = {item["id"]: self.session.assignments(item["id"]) for item in listed}
        tolerance, polarity, current, timepoint = self.tolerance, self.session.setting("ms_polarity", "+"), self.experiment_id, self.timepoint_id
        store, app = self.session.store, self.session.app_marks_shown()
        spectra = {item["id"]: self.run if item["id"] == current else self.session.spectrum(item["id"]) for item in listed}

        def match():
            known = {current: matches(run, structures, assigned.get(current, []), tolerance, polarity, store, timepoint, app)}
            return structures, known, measured(spectra, listed, timepoints, structures, assigned, tolerance, polarity, known, app)
        self._background("structures", match, self._show_matched)

    def _show_matched(self, found):
        structures, known, references = found
        self._take_structures(structures, *known[self.experiment_id])
        self.references = references
        self.fill_table(markers=False)   # drawn by what follows
        self.draw_integration()
        if self.structure_id:   # the ion traces are a structure's only while one is selected; else they do not change
            self.draw_ion_traces()
        self.draw_spectra()

    @staticmethod
    def _detector(run, name=None, mode=None):
        """A run's detector by name, or its mass spectra of one mode (a run that records no polarity is read as positive)."""
        for detector in run["detectors"]:
            if name is not None and detector["name"] == name:
                return detector
            if name is None and detector["kind"] == "MS" and (detector.get("polarity") or "+") == mode:
                return detector
        return None

    @staticmethod
    def _delay(run):
        return float(run["run"].get("delay_min") or 0.)

    def _uv(self, run, data=None):
        """(time, signal as recorded, name of the channel or None) of the chosen UV trace in one run (or of the menu's
        entry ``data``)."""
        kind, which = data or self.channel.currentData() or (None, None)
        detector = self._detector(run, which) if kind == "channel" else None
        if detector is None and kind == "channel" and run is not self.run and run is not None:   # another timepoint: the same wavelength
            wanted = self._detector(self.run, which)
            detector = next((other for other in run["detectors"] if other["kind"] == wanted["kind"]
                             and other["labels"][0] == wanted["labels"][0]), None) if wanted else None
        if detector is not None:
            return detector["time_min"], detector["data"][:, 0].astype(float), detector["name"]
        if kind == "array" and run.get("array") is not None:
            time, signal = lcms.wavelength_trace(run["array"], which)
            return time, signal, None
        return None

    def _wavelength(self):
        """The wavelength of the UV trace shown, in nm, or None."""
        kind, which = self.channel.currentData() or (None, None)
        if kind == "array":
            return float(which)
        detector = self._detector(self.run, which) if self.run and kind == "channel" else None
        return float(detector["labels"][0]) if detector is not None and detector["kind"] == "UV" else None

    def fill_also(self):
        """One check box for each trace of the menu but the one shown; the checked ones are drawn too."""
        entries = [(self.channel.itemText(place), self.channel.itemData(place)) for place in range(self.channel.count())]
        wanted = [(label, data) for label, data in entries if data and data != self.channel.currentData()]
        if [(box.text(), data) for data, box in self.also_boxes.items()] != wanted:
            menu = self.also.menu()
            menu.clear()   # deletes the check boxes with their actions
            self.also_boxes = {}
            for label, data in wanted:
                box = self.also_boxes[data] = QCheckBox(label)
                box.setChecked(label in self.also_checked)
                box.setToolTip(f"Lay the {label} trace over the one integrated; it is drawn, not integrated.")
                box.setContentsMargins(8, 2, 8, 2)
                box.toggled.connect(self._also_toggled)
                held = QWidgetAction(menu)
                held.setDefaultWidget(box)
                menu.addAction(held)
        self.also.setVisible(bool(wanted))
        self._also_said()

    def _also_toggled(self):
        self.also_checked = {box.text() for box in self.also_boxes.values() if box.isChecked()} | (
            self.also_checked - {box.text() for box in self.also_boxes.values()})
        self._also_said()
        self.draw_chromatograms(ions=False)

    def _also_said(self):
        """The Traces button is checked while any trace is ticked, and its tooltip names them."""
        ticked = [box.text() for box in self.also_boxes.values() if box.isChecked()]
        self.also.setChecked(bool(ticked))
        self.also.setToolTip("Lay other UV traces over the one integrated." + (f" Shown too: {', '.join(ticked)}." if ticked else ""))

    def also_traces(self):
        """The checked traces of the run in the table: [(label, time, signal)]."""
        found = []
        for data, box in self.also_boxes.items():
            trace = self._uv(self.run, data) if box.isChecked() and self.run else None
            if trace is not None:
                found.append((box.text(), trace[0], trace[1]))
        return found

    def _channel_key(self):
        return lc_table.trace_key(*(self.channel.currentData() or (None, None)))

    def channel_changed(self):
        """Another UV trace: its integration (worked out on a worker thread when it is not known yet), the table on it,
        and the drawing."""
        self.trace = self._uv(self.run) if self.run else None
        self.fill_also()
        self.load_integration()
        self.fill_table(markers=False)   # drawn by what follows
        self.show_heading()
        self.draw_chromatograms(ions=False)   # the ion traces do not follow the UV trace
        self.update_crosshair()
        self.draw_spectra()

    # ---- the integration of the trace shown -------------------------------------------------------------------------

    def _zones(self):
        return self.run["run"].get("zones") if self.run else None

    def _stored(self):
        """The chemist's integration of this trace, or None."""
        return self.session.lc_integration(self.experiment_id, self._channel_key())

    def _save(self, state):
        """Keep the chemist's integration of this trace with the experiment (None: drop it and go back to the app's)."""
        self.session.set_lc_integration(self.experiment_id, self._channel_key(), state)

    def load_integration(self):
        """The chemist's integration of this trace if there is one, else the app's: known already, or worked out on a
        worker thread and shown when it arrives (``busy`` until then)."""
        self.integration, self.integrated = None, []
        if self.trace is None:
            self.reset.setVisible(False)
            return
        stored, key, run = self._stored(), (self.experiment_id, self._channel_key()), self.run
        self.reset.setVisible(bool(stored))
        known = stored or lc_table.cached(*key, run)
        if known:
            self.integration = known
            self.integrated = lc_integration.peaks(self.trace[0], self.trace[1], self.integration, self._zones())
            return
        self._background("integration", lambda: (key, lc_table.automatic(*key, run)), self._show_automatic)

    def _show_automatic(self, found):
        """The app's integration of a trace has been worked out: show it if that trace is still the one shown."""
        key, state = found
        if key == (self.experiment_id, self._channel_key()) and self.integration is None and self.trace is not None:
            self.integration = state
            self.integrated = lc_integration.peaks(self.trace[0], self.trace[1], state, self._zones())
            self.fill_table(markers=False)   # drawn by what follows
            self.show_heading()
            self.draw_integration()
            self.draw_spectra()

    def set_integration(self, state, keep=True):
        """Show an edited integration at once; ``keep`` stores it with the experiment (a drag stores only when it ends)."""
        self.integration = state
        self.integrated = lc_integration.peaks(self.trace[0], self.trace[1], state, self._zones())
        if keep:
            self._save(state)
            self.reset.setVisible(True)
            self.fill_table(markers=False)   # drawn by what follows
            self.show_heading()
            self.draw_spectra()
        self.draw_integration()

    def reset_integration(self):
        if self.trace is None:
            return
        self._save(None)
        self.load_integration()
        self.fill_table(markers=False)   # drawn by what follows
        self.show_heading()
        self.draw_integration()
        self.draw_spectra()

    def edit_integration(self, change, *arguments):
        """Apply one edit of ``lc_integration`` to this trace; a refusal is said under the plots and changes nothing."""
        if self.integration is None:
            return
        try:
            state = change(self.integration, *arguments)
        except ValueError as refusal:
            self.reading.setText(str(refusal))
            return
        self.set_integration(state)

    def _peak_at(self, minutes):
        """The integrated peak at a time (a skimmed rider before the peak it rides on), or None."""
        holding = [peak for peak in self.integrated if peak["start"] <= minutes <= peak["end"]]
        return min(holding, key=lambda peak: peak["end"] - peak["start"], default=None)

    def _signal_at(self, minutes):
        """The LC-MS peak a right-click means, as "Ask about this signal…" takes it (``{minutes, mz, start, end}``): the
        integrated peak under the pointer, else the selected stretch when it holds the pointer; None otherwise."""
        peak = self._peak_at(minutes)
        start, end = (peak["start"], peak["end"]) if peak else self.stretch or (None, None)
        if start is None or not start <= minutes <= end:
            return None
        row = self.peak if self.peak and start <= self.peak["time"] <= end else None
        ions = ((row or {}).get("lc") or {}).get("ions") or []
        tallest = max(ions, key=lambda ion: ion.get("height", 0.), default=None)
        return {"minutes": float(peak["apex"]) if peak else (start + end) / 2, "mz": tallest["mz"] if tallest else None,
                "start": float(start), "end": float(end)}

    def _point_near(self, minutes, value):
        """The index of the baseline point within ``HANDLE_PX`` of (minutes, value), or None."""
        if not self.integration or not self.integration["anchors"]:
            return None
        across, up = self.uv_plot.getViewBox().viewPixelSize()
        distances = [np.hypot((anchor["t"] - minutes) / across, (anchor["y"] - value) / up) for anchor in self.integration["anchors"]]
        nearest = int(np.argmin(distances))
        return nearest if distances[nearest] <= HANDLE_PX else None

    def grab_point(self, point):
        """With Integrate, a press on a baseline point takes it for dragging."""
        if not self._integrating_now() or self.integration is None:
            return None
        index = self._point_near(point.x(), point.y())
        if index is not None:
            self.dragged = self.integration
        return index

    def drag_point(self, index, point, finished):
        """Move the grabbed point with the pointer; the areas follow at once and are kept when it is let go."""
        self.set_integration(lc_integration.move_point(self.dragged, index, point.x(), point.y()), keep=finished)

    def uv_clicked(self, minutes, value):
        """A click on the UV trace: with Integrate and on the trace, a baseline point there; else the peak or moment there."""
        if self._integrating_now() and self.trace is not None:
            across, up = self.uv_plot.getViewBox().viewPixelSize()
            if abs(float(np.interp(minutes, self.trace[0], self.trace[1])) - value) / up <= TRACE_PX:
                self.edit_integration(lc_integration.add_point, self.trace[0], self.trace[1], minutes)
                return
        self.select_time(minutes)

    def integrate_stretch(self, start, end):
        """A drag with Integrate across the UV trace: integrate that stretch by hand."""
        if self.trace is not None:
            self.edit_integration(lc_integration.integrate, self.trace[0], self.trace[1], start, end)

    def integration_actions(self, minutes, value):
        """What the right-click menu offers at a place on the UV trace: [(words, function or None, checked or None)]."""
        if self.trace is None or self.integration is None:
            return []
        time, signal = self.trace[0], self.trace[1]
        actions, peak = [], self._peak_at(minutes)
        point = self._point_near(minutes, value)
        if peak is not None:
            actions.append((f"Peak at {_minutes(peak['apex'])} min · {lc_integration.RULES[peak['rule']]}", None, None))
        actions.append(("Add a baseline point here", lambda: self.edit_integration(lc_integration.add_point, time, signal, minutes), None))
        if point is not None and lc_integration.can_delete_point(self.integration, point):
            actions.append(("Delete this baseline point", lambda: self.edit_integration(lc_integration.delete_point, point), None))
        if peak is not None:
            if peak["rule"] != "skim":
                actions.append(("Split the peak here", lambda: self.edit_integration(lc_integration.split, minutes), None))
            for where in lc_integration.boundaries(self.integration):
                if not peak["start"] - lc_integration.NEAR_MIN <= where["t"] <= peak["end"] + lc_integration.NEAR_MIN:
                    continue
                side = "next" if abs(where["t"] - peak["end"]) <= abs(where["t"] - peak["start"]) else "previous"
                actions.append((f"Merge with the {side} peak", lambda t=where["t"]: self.edit_integration(lc_integration.merge, t), None))
                for rule in ("drop", "valley", "skim"):
                    actions.append((f"Part from the {side} peak by {lc_integration.RULES[rule]}",
                                    lambda t=where["t"], rule=rule: self.edit_integration(lc_integration.set_rule, time, signal, t, rule),
                                    where["kind"] == rule))
            actions.append(("Delete this peak's integration", lambda: self.edit_integration(lc_integration.delete_peak, minutes), None))
        actions.append(("Integrate a stretch by hand: drag across it with Integrate (I)", None, None))
        if self.integration["edited"]:
            actions.append(("Reset this trace to the app's integration", self.reset_integration, None))
        return actions

    def row_signal(self, row) -> dict:
        """A table row's peak as a question takes it (``{minutes, mz, start, end}``): its apex, its bounds and its tallest
        ion's m/z (None for a UV peak with no ion)."""
        ions = (row.get("lc") or {}).get("ions") or []
        tallest = max(ions, key=lambda ion: ion.get("height", 0.), default=None)
        return {"minutes": float(row["time"]), "mz": tallest["mz"] if tallest else None, "start": float(row["start"]), "end": float(row["end"])}

    def _asked_at(self, row, asked=None) -> list[dict]:
        """The kept questions that asked about a row's peak (``Session.asked_peaks``, or ``asked`` when read already)."""
        if not self.experiment_id:
            return []
        asked = self.session.asked_peaks(self.experiment_id) if asked is None else asked
        return [item for item in asked if row["start"] <= item["minutes"] <= row["end"]]

    def ask_actions(self, row=None, signal=None) -> list[tuple[str, object]]:
        """[(words, function)] for a peak: ask about it (or add it to the question being built), and show the answer of
        each kept question about it. "Peak", not "signal", for LC."""
        signal = signal or (self.row_signal(row) if row is not None else None)
        if signal is None:
            return []
        is_region = row is None and signal.get("end") is not None and signal.get("start") is not None and signal["end"] > signal["start"]
        words = ("Add to the question about signals" if consult_widgets.asking(self.session)
                 else ("Ask about this region…" if is_region else "Ask about this peak…"))
        actions = [(words, lambda: self.question_shown.emit(consult_widgets.ask_about(self.session, self.experiment_id, signal,
                                                                                         self.window())))]
        for item in self._asked_at(row) if row is not None else []:
            actions.append(("Show the answer" + (" (from before a change)" if item["stale"] else ""),
                            lambda record=item["record_id"]: self.session.open_question(record)))
        return actions

    def peak_actions(self, minutes) -> list[tuple[str, object]]:
        """What a right-click on a trace offers to ask: the table's peak there (in the UV or an ion trace), else a
        selected stretch that holds the pointer; nothing outside them."""
        number = self._row_at(minutes)
        if number is not None:
            return self.ask_actions(row=self.rows[number])
        return self.ask_actions(signal=self._signal_at(minutes))

    def table_actions(self, number) -> list[tuple[str, object]]:
        """What a right-click on the table's row ``number`` offers; it selects the row, so the plots show the peak."""
        if not 0 <= number < len(self.rows):
            return []
        self.table.selectRow(number)
        return self.ask_actions(row=self.rows[number])

    def table_menu(self, place):
        actions = self.table_actions(self.table.rowAt(place.y()))
        if actions:
            menu = QMenu(self)
            for words, act in actions:
                menu.addAction(words).triggered.connect(lambda _=False, act=act: act())
            menu.exec(self.table.viewport().mapToGlobal(place))

    def show_menu(self, minutes, value, where, plot):
        """The right-click menu at a place of ``plot``: remove the picked peak there; on the UV trace, the integration;
        on a trace, asking about the peak."""
        menu = QMenu(self)
        near = self._pick_near(plot, minutes, value)
        if near:
            menu.addAction("Remove picked peak").triggered.connect(lambda _=False, gone=near["id"]: self.session.remove_lc_peaks([gone]))
        for words, act, checked in (self.integration_actions(minutes, value) if plot is self.uv_plot else []):
            action = menu.addAction(words)
            action.setEnabled(act is not None)
            if checked is not None:
                action.setCheckable(True)
                action.setChecked(checked)
            if act is not None:
                action.triggered.connect(lambda _=False, act=act: act())
        asked = self.peak_actions(minutes) if plot in self.chromatograms else []
        if asked and not menu.isEmpty():
            menu.addSeparator()
        for words, act in asked:
            menu.addAction(words).triggered.connect(lambda _=False, act=act: act())
        if not menu.isEmpty():
            menu.exec(where.toPoint() if hasattr(where, "toPoint") else where)

    # ---- the peak table -------------------------------------------------------------------------------------------

    def _rows(self):
        """The rows of the table (``lc_table.rows``): one per compound of the run (``lcms.components``), or with "Every
        ion peak" (or a run whose components could not be read) every integrated peak, then the run's other listed peaks."""
        peaks = self.run["peaks"] if self.run else []
        if self.components is not None and not self.small.isChecked():   # the listed compounds, and any a structure's mass is seen in
            return [row for row in lc_table.rows(peaks, self.integrated, components=self.components)
                    if (row.get("component") or {}).get("listed", True) or self._row_fits(row) or self._row_chosen(row)]
        listed = [peak for peak in peaks if peak["ions"] or peak.get("uv") is not None] if self.small.isChecked() else lcms.main_peaks(peaks)
        return lc_table.rows(peaks, self.integrated, listed)

    def _row_fits(self, row):
        return lc_table.row_fits(row, self.fits)

    def _row_chosen(self, row):
        return lc_table.row_chosen(row, self.chosen)

    def _compound(self, row):
        """The structure a row's peak is marked as (``lc_table.compound``), when it is shown in the bank; else None."""
        found = lc_table.compound(row, self.fits, self.chosen, self.marker_index, self.told)
        return found if found in self.shown else None

    def _proposal(self, row):
        """The language model's claim drawn on a row's peak (``lc_table.proposal``): (structure id, claim), or None."""
        return lc_table.proposal(row, self.claims, self.fits, self.kept, self.shown, self._compound(row))

    def _marked(self, row):
        """The structure whose marker stands over a row's peak: the model's proposal there, else the row's own; None for none."""
        proposed = self._proposal(row)
        return proposed[0] if proposed else self._compound(row)

    def _mass_text(self, row):
        """What the mass spectrometer says of the row's structure there (``lc_table.mass_text``)."""
        return lc_table.mass_text(row, self.fits, self.chosen)

    def _fits_structure(self, row):
        """Whether the structure selected in the bank is seen at a row's peak, or was assigned to it by the chemist."""
        return (self.structure_id in self._row_chosen(row) or any(fit["id"] == self.structure_id for fit in self._row_fits(row))
                or any(identifier == self.structure_id for identifier, _ in lc_table.row_told(row, self.told)))

    def fill_table(self, *_, markers=True):
        """The table's rows for the run and trace shown, and (``markers``) the markers over their peaks; a caller that
        draws the integration next leaves the markers to it, as each drawing of them costs a frame of a click. Only
        the cells that changed are written again, and the columns are sized from the font's measure of their words:
        writing every cell and Qt's own sizing were most of an integration's click."""
        selected = self.peak["time"] if self.peak else None
        self.rows = self._rows()
        places = {id(peak): place for place, peak in enumerate(self.run["peaks"])} if self.run else {}
        background = self.background_ions if self.components is not None and not self.small.isChecked() else []
        kept = self.session.asked_peaks(self.experiment_id) if self.experiment_id else []   # read once, not per row
        shown = [self._row_cells(row, places, kept) for row in self.rows]
        if background:   # the background ions folded under one row, after the compounds
            words, sentence = lc_table.background_text(background)
            shown.append(tuple((words, sentence, QUIET, None) if column == STRUCTURE else ("", "", QUIET, None)
                               for column in range(len(COLUMNS))))
        self.table.blockSignals(True)
        self._bold = self._bold[:min(self.table.rowCount(), len(shown))]   # rows made anew are not bold
        self.table.setRowCount(len(shown))
        before = self._cells_shown
        for number, cells in enumerate(shown):
            for column, cell in enumerate(cells):
                item = self.table.item(number, column)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignRight if column <= SHARE else Qt.AlignmentFlag.AlignLeft))
                    self.table.setItem(number, column, item)
                    old = None
                else:
                    old = before[number][column] if number < len(before) else None
                if cell == old:
                    continue
                text, tip, colour, marker = cell
                item.setText(text)
                item.setToolTip(tip)
                item.setData(Qt.ItemDataRole.UserRole, colour)   # its own colour, when not marked
                item.setForeground(QBrush(QColor(colour)) if colour else QBrush())
                if old is None or old[3] != marker:
                    item.setIcon(QIcon(theme.marker_pixmap(marker, "", 13., self.devicePixelRatioF())) if marker is not None else QIcon())
        self._cells_shown = shown
        self._fit_columns()
        self.peak = None
        if selected is not None:   # the same peak stays selected through an edit or a refill
            again = self._row_at(selected)
            if again is not None:
                self.peak = self.rows[again]
                self.table.setCurrentCell(again, 0)
                self.table.selectRow(again)
        self.table.blockSignals(False)
        self.mark_structure()
        if markers:
            self.draw_markers()

    def _row_cells(self, row, places, kept) -> tuple:
        """A row's cells: (text, tooltip, its own colour or None, the number of the marker beside the text or None) each."""
        fits, found, lc, component = self._row_fits(row), row["peak"], row["lc"], row.get("component")
        best = fits[0] if fits else None
        yours = [self.names.get(identifier, "a removed structure") for identifier in self._row_chosen(row)]
        said = [(self.names[identifier], source) for identifier, source in lc_table.row_told(row, self.told)
                if identifier in self.names and self.names[identifier] not in yours]
        structure = "; ".join([f"{name} (assigned by you)" for name in yours] + [f"{name} (assigned by the {source})" for name, source in said])
        yours = yours + [name for name, _ in said]   # the app's best match follows only when it is another structure
        if best and not (yours and best["name"] in yours):
            structure += ("; " if yours else "") + best["name"] + (": only as a reagent's adduct" if best["reagent_adduct"] else
                                                                   ": in other ions here" if component and lc_table.in_other_ions(best, component) else "")
            structure += lc_table.more_text(fits)
        proposed, mass = self._proposal(row), self._mass_text(row)
        open_words, open_sentence = lc_table.open_text(row, self.opened, self.fits, self.chosen)
        if component and not component["ionizes"] and not structure and not proposed and not open_words:
            open_words, open_sentence = "Not assigned", "A UV peak with no ion: there is no mass to match a structure by."
        if component and component["contaminant"] and not structure and not proposed:
            open_words = f"Common contaminant: {component['contaminant']}"
            open_sentence = f"Its ions fit {component['contaminant']}, a common contaminant of LC-MS runs. No listed structure's mass explains them."
        if open_words and not proposed:
            structure = f"{structure}; {open_words}" if structure else open_words
        mass_sentence = ""
        if component and not proposed:   # the compound's own mass; what a listed structure's ions say goes behind it
            words, said = lc_table.component_mass(component)
            mass_sentence = "\n".join(part for part in (said, mass) if part)
            mass = f"{mass} ({words})" if mass == "mass not seen here" else words   # the assigned structure's own mass is not this
        if proposed:   # the model's claim, until the structure is kept and the app sees its mass here
            structure = f"{self.names.get(proposed[0], '')} ({PROPOSED})"
            mass = mass or f"m/z {proposed[1]['mz']:.1f} {proposed[1]['adduct']}, by the model"
        group = self.groups[places[id(lc)]] if lc is not None and id(lc) in places and self.groups else None
        shape = "no UV peak" if lc is not None and lc.get("uv") is None and found is None else ""
        if group:
            maximum = f"{group['maximum_nm']:.0f} nm" if group["maximum_nm"] is not None else f"no band above {lcms.BAND_FROM_NM:.0f} nm"
            shape = f"{group['group']} · {maximum}" if group["group"] else maximum
        zone = {"injection": "injection", "wash": "column wash"}.get(row["zone"])
        texts = [_minutes(row["start"]) if found else "", _minutes(row["time"]), _minutes(row["end"]) if found else "",
                 f"{found['area']:.1f}" if found else "",
                 (f"{100 * found['share']:.1f}" if found and found["share"] is not None else zone or ("not on this trace" if lc and lc.get("uv") else "")),
                 (lc_integration.RULES[found["rule"]] + (" · by you" if found["by"] == "chemist" else "")) if found else "",
                 structure, mass, *(self._component_ions(component, mode) if component else self._ions(lc, mode) for mode in "+-"), shape]
        marked = self._marked(row)
        cells = []
        for column, text in enumerate(texts):
            tip, colour = "", None
            if component and column in (IONS_PLUS, IONS_MINUS):   # a smaller compound's ions eluting here: not this row's
                others = [ion["mz"] for ion in component["ions"] if ion.get("other") and (ion.get("polarity") or "+") == "+-"[column == IONS_MINUS]]
                if others:
                    tip = "Other ions here, of a smaller compound eluting with this one: m/z " + ", ".join(f"{mz:.1f}" for mz in sorted(others)) + "."
            if row["zone"] or (column == STRUCTURE and best and best["reagent_adduct"] and not yours) or (column == SHAPE and not group):
                colour = CONTEXT if row["zone"] else QUIET
            if column in (STRUCTURE, MASS) and proposed:
                colour = PROPOSED_INK
            if column == MASS and mass_sentence:
                tip = mass_sentence
            if column == STRUCTURE and (fits or proposed or open_words):
                tip = "\n".join(([f"{self.names.get(proposed[0], '')}: " + lc_table.proposal_text(proposed[1])] if proposed else [])
                                + ([open_sentence] if open_words and not proposed else [])
                                + [f"{fit['name']}: {', '.join(fit['ions'])} at m/z {', '.join(f'{mz:.1f}' for mz in fit['mz'])}; "
                                   f"{fit['together']} of its ions peak together"
                                   + (" (a reagent, and only as an adduct, dimer or fragment)" if fit["reagent_adduct"] else "")
                                   for fit in fits])
            cells.append((text, tip, colour, self.marker_index[marked] if column == STRUCTURE and marked is not None else None))
        asked = self._asked_at(row, kept)   # a peak a kept question asked about: "?" by its apex, the answer a right-click away
        if asked:
            cells[1] = (f"{texts[1]}  ?", "You asked: " + "; ".join(item["text"] for item in asked) + ". Right-click: Show the answer.",
                        *cells[1][2:])
        return tuple(cells)

    def _fit_columns(self):
        """Each column but the structure's (which takes the room left) as wide as its title or its widest words, bold
        or not: the font's measure of each text, kept between fills. Qt's own sizing asked the style about every cell."""
        header, plain = self.table.horizontalHeader(), self.table.font()
        heavy = QFont(plain)
        heavy.setBold(True)
        measures = (QFontMetrics(plain), QFontMetrics(heavy))
        for column in range(len(COLUMNS)):
            if column == STRUCTURE:
                continue
            widest = 0
            for cells in self._cells_shown:
                key = (plain.key(), cells[column][0])
                if key not in self._widths:
                    self._widths[key] = max(metrics.horizontalAdvance(key[1]) for metrics in measures)
                widest = max(widest, self._widths[key])
            width = max(header.sectionSizeHint(column), widest + CELL_PAD)
            if header.sectionSize(column) != width:
                header.resizeSection(column, width)
        if header.sectionResizeMode(STRUCTURE) != QHeaderView.ResizeMode.Stretch:
            header.setSectionResizeMode(STRUCTURE, QHeaderView.ResizeMode.Stretch)

    @staticmethod
    def _component_ions(component, mode):
        """A component's own ions of one mode (its adducts, isotope partners and fragments); the other ions here are in the
        cell's tooltip."""
        return ", ".join(f"{ion['mz']:.1f}" for ion in component["ions"] if (ion.get("polarity") or "+") == mode and not ion.get("other"))

    @staticmethod
    def _ions(peak, mode):
        if peak is None:
            return ""
        ions = sorted((ion for ion in peak["ions"] if (ion.get("polarity") or "+") == mode), key=lambda ion: -ion.get("height", 0.))
        return ", ".join(f"{ion['mz']:.1f}" for ion in ions)

    def mark_structure(self):
        """Write in bold the rows of the peaks at which the structure selected in the bank is seen; only a row whose
        boldness changed is written again."""
        bold = [bool(self.structure_id) and self._fits_structure(row) for row in self.rows]
        bold += [False] * (self.table.rowCount() - len(bold))   # the background ions' row
        for number, mine in enumerate(bold):
            if number < len(self._bold) and self._bold[number] == mine:
                continue
            for column in range(self.table.columnCount()):
                item = self.table.item(number, column)
                font = item.font()
                font.setBold(mine)
                item.setFont(font)
        self._bold = bold

    # ---- chromatograms --------------------------------------------------------------------------------------------

    def draw_chromatograms(self, *_, ions=True):
        """The UV traces with their integration and markers, and (``ions``) the ion traces, which do not depend on the
        UV trace chosen."""
        self.uv_plot.clear()
        self.uv_plot.plotItem.legend.clear()
        self.items = []
        stacked = len(self.runs) > 1 and not self.superimpose.isChecked()
        drawn = [(name, run, self.trace if run is self.run else self._uv(run)) for name, run in self.runs]
        spans = [float(np.ptp(trace[1])) for _, _, trace in drawn if trace is not None and len(trace[1])]
        step = 1.1 * max(spans, default=0.) if stacked else 0.
        also = self.also_traces()
        for number, (name, run, trace) in enumerate(drawn):
            if trace is not None:
                label = name if len(self.runs) > 1 else (self.channel.currentText() if also else None)
                self.uv_plot.plot(trace[0], trace[1] + number * step, name=label, pen=self._timepoint_pen(number))
        for place, (label, time, signal) in enumerate(also):   # over the run in the table, which stands lowest
            self.uv_plot.plot(time, signal, name=label, pen=pg.mkPen(TRACE_COLOURS[place % len(TRACE_COLOURS)], width=1.))
            drawn.append((label, self.run, (time, signal, None)))
        zones = self._zones() or {}
        if self.trace is not None:
            time = self.trace[0]
            for low, high in ((time[0], zones.get("injection_until_min")), (zones.get("wash_from_min"), time[-1])):
                if low is not None and high is not None and high > low:
                    self.uv_plot.addItem(pg.LinearRegionItem((low, high), movable=False, brush=pg.mkBrush(0, 0, 0, 14), pen=pg.mkPen(None)))
        self.uv_plot.setVisible(self.trace is not None or not self.run)
        tops = [(float(trace[1].min()), float(trace[1].max()) + (number * step if number < len(self.runs) else 0.))
                for number, (_, _, trace) in enumerate(drawn) if trace is not None]
        view = self.uv_plot.getViewBox()
        if tops and view.full_range is not None:   # another wavelength, or stacked instead of superimposed: fit the height, keep the time window
            low, high = min(low for low, _ in tops), max(high for _, high in tops)
            view.full_range[1] = [low - .03 * (high - low), high + .1 * (high - low)]
            self._fit_height(view)
        self.uv_plot.addItem(self.markers)
        self.draw_integration()
        if ions:
            self.draw_ion_traces()
        self.show_selection()
        self.draw_picks()

    @staticmethod
    def _timepoint_pen(number):
        """The pen of the number-th shown timepoint's traces: the selected run's in ink, the others in greys and broken lines."""
        colour, line = TIMEPOINT_PENS[number % len(TIMEPOINT_PENS)]
        return pg.mkPen(colour, width=1.2 if number == 0 else 1., style=line)

    def draw_integration(self, *_, markers=True):
        """Each integrated peak filled down to its baseline (in its structure's colour when that is shown), the baselines,
        the drop lines and, while editing, the baseline points to drag. Then (``markers``) the markers over the peaks,
        which a new selection leaves as they are."""
        # The fills by colour and the baselines are given new paths, not made anew, at a click (a new item costs the plot
        # more than its drawing); the labels are draw_markers' to reuse.
        old, self.items = self.items, [item for item in self.items if isinstance(item, PeakLabel)]
        if self.integration is None or self.trace is None:
            for item in old:
                if not isinstance(item, PeakLabel):
                    self.uv_plot.removeItem(item)
            if markers:
                self.draw_markers()
            return
        fill_items = {item.key: item for item in old if isinstance(item, QGraphicsPathItem)}
        lines = next((item for item in old if isinstance(item, pg.PlotDataItem)), None)
        kept = [lines]
        selected = self.peak["peak"] if self.peak else None
        # A peak the language model claims is not the structure's until the app agrees: it keeps the grey of a peak no structure has
        compounds = {id(row["peak"]): None if self._proposal(row) else self._compound(row) for row in self.rows if row["peak"] is not None}
        fills = {}
        if self._outlined is not self.integrated:   # each peak's outline is made once per integration, not at every click
            self._outlined, self._outlines = self.integrated, {}
        for peak in self.integrated:
            compound = compounds.get(id(peak))
            colour, alpha = ((SELECTED, 70) if peak is selected else (theme.marker(self.marker_index[compound]).colour, 70) if compound
                             else (CONTEXT, 40) if peak["zone"] else (RULE, 150))
            outline = self._outlines.get(id(peak))
            if outline is None:
                outline = [QPointF(t, y) for t, y in zip(peak["times"], peak["upper"])]
                outline += [QPointF(peak["base"][1]["t"], peak["base"][1]["y"]), QPointF(peak["base"][0]["t"], peak["base"][0]["y"])]
                outline = self._outlines[id(peak)] = QPolygonF(outline)
            fills.setdefault((colour, alpha), QPainterPath()).addPolygon(outline)
        for (colour, alpha), path in fills.items():
            item = fill_items.pop((colour, alpha), None)
            if item is None:
                item = QGraphicsPathItem()
                item.key = (colour, alpha)
                item.setBrush(pg.mkBrush(*QColor(colour).getRgb()[:3], alpha))
                item.setPen(pg.mkPen(None))
                item.setZValue(-10)
                self.uv_plot.addItem(item, ignoreBounds=True)
            else:
                kept.append(item)
            item.setPath(path)
            self.items.append(item)
        for item in old:   # what is not drawn again: colours no peak has now, the baseline points to drag
            if not isinstance(item, PeakLabel) and item not in kept:
                self.uv_plot.removeItem(item)
        state, time, signal = self.integration, self.trace[0], self.trace[1]
        anchors, xs, ys = state["anchors"], [], []
        for index, integrated in enumerate(state["spans"]):
            if integrated:
                xs += [anchors[index]["t"], anchors[index + 1]["t"]]
                ys += [anchors[index]["y"], anchors[index + 1]["y"]]
        for skim in state["skims"]:
            xs += [skim["a"]["t"], skim["b"]["t"]]
            ys += [skim["a"]["y"], skim["b"]["y"]]
        for drop in state["drops"]:
            index = next((place for place in range(len(state["spans"])) if anchors[place]["t"] < drop["t"] < anchors[place + 1]["t"]), None)
            if index is not None:
                xs += [drop["t"], drop["t"]]
                ys += [float(lc_integration._line(anchors[index], anchors[index + 1], drop["t"])), float(np.interp(drop["t"], time, signal))]
        if lines is None:
            lines = pg.PlotDataItem(connect="pairs", pen=pg.mkPen(QUIET, width=1.))
            self.uv_plot.addItem(lines, ignoreBounds=True)
        lines.setData(xs, ys)
        self.items.append(lines)
        if self._integrating_now():
            handles = pg.ScatterPlotItem([anchor["t"] for anchor in anchors], [anchor["y"] for anchor in anchors], symbol="s", size=8,
                                         pen=pg.mkPen(SELECTED, width=1.5), brush=pg.mkBrush(PAPER))
            handles.setZValue(20)
            self.uv_plot.addItem(handles, ignoreBounds=True)
            self.items.append(handles)
        if markers:
            self.draw_markers()

    def draw_markers(self):
        """Over every row's peak, its structure's marker and name (the marker larger while that structure is selected in
        the bank), or a grey tick when no listed structure has the peak. A structure the language model says the peak
        is, and the app has not confirmed (``_proposal``), has its name in the model's purple box. The ion traces are
        marked to match (``draw_ion_marks``)."""
        old = [item for item in self.items if isinstance(item, PeakLabel)]
        self.items = [item for item in self.items if not isinstance(item, PeakLabel)]
        spare = {}   # the labels drawn before, by what they say: reused, as a new text item took about a millisecond
        for item in old:
            spare.setdefault(item.key, []).append(item)
        spots = []
        for number, row in enumerate(self.rows):
            height = float(np.interp(row["time"], self.trace[0], self.trace[1])) if self.trace is not None else 0.
            proposed = self._proposal(row)
            compound = proposed[0] if proposed else self._compound(row)
            if compound is None:
                grey = RULE if row["zone"] else CONTEXT if row["peak"] is None else QUIET
                look = {"symbol": self.symbols[""], "size": TICK_PX / SYMBOL_SHARE, "pen": pg.mkPen(grey, width=1.5), "brush": pg.mkBrush(None)}
            else:
                mark = theme.marker(self.marker_index[compound])   # as the theme draws it: solid with a darker edge, or a band of the colour round white
                size = MARK_SELECTED_PX if compound == self.structure_id else MARK_PX
                look = {"symbol": self.symbols[mark.shape], "size": size / SYMBOL_SHARE,
                        "pen": pg.mkPen(mark.edge, width=1.5) if mark.filled else pg.mkPen(mark.colour, width=3.),
                        "brush": pg.mkBrush(mark.colour if mark.filled else PAPER)}
                if self.trace is not None:
                    key = (self.names.get(compound, ""), mark.line, proposed is not None)
                    label = spare[key].pop() if spare.get(key) else PeakLabel(*key)
                    label.setPos(row["time"], height)
                    if label.scene() is None:
                        self.uv_plot.addItem(label, ignoreBounds=True)
                    self.items.append(label)
            spots.append({"pos": (row["time"], height), "data": number, **look})
        for labels in spare.values():
            for label in labels:
                self.uv_plot.removeItem(label)
        self.markers.setData(spots)
        self.place_labels()
        self.draw_ion_marks()

    def place_labels(self):
        """Keep every peak's label inside the UV plot as it is zoomed or resized (``PeakLabel.place``)."""
        view = self.uv_plot.getViewBox()
        if view.width() <= 0:
            return
        (low, high), _ = view.viewRange()
        per_pixel = view.viewPixelSize()[0]
        for label in self.items:
            if isinstance(label, PeakLabel):
                label.place(low, high, per_pixel)

    def marker_clicked(self, _, points):
        """A click on a marker selects its peak, and its structure in the bank."""
        if not len(points):
            return
        number = points[0].data()
        if number is not None and 0 <= number < len(self.rows):
            self.table.selectRow(number)
            compound = self._marked(self.rows[number])
            if compound:
                self.session.select_structure(compound)

    def marker_tip(self, number) -> str:
        """The hover of a marker: the structure's name and what the mass spectrometer, or the language model, says of it there."""
        if number is None or not 0 <= number < len(self.rows):
            return ""
        row = self.rows[number]
        proposed = self._proposal(row)
        if proposed:
            return f"{self.names.get(proposed[0], '')}: {lc_table.proposal_text(proposed[1])}"
        compound = self._compound(row)
        return f"{self.names.get(compound, '')}: {self._mass_text(row) or 'assigned by you'}" if compound else ""

    def wanted_ions(self, mode):
        """(label, m/z) of the traces to extract in one mode: the typed masses, else the selected structure's ions, else the selected peak's."""
        typed = typed_masses(self.masses.text())
        if typed:
            return [("m/z", mz) for mz in typed], True
        smiles = self.smiles.get(self.structure_id, "")
        if smiles:
            return [(ion["ion"], ion["mz"]) for ion in family(smiles, mode)], False
        lc = self.peak["lc"] if self.run and self.peak is not None else None
        return [("m/z", ion["mz"]) for ion in (lc["ions"] if lc else ()) if (ion.get("polarity") or "+") == mode], False

    def draw_ion_traces(self):
        """Per mode: the total ion current, with the extracted-ion traces asked for drawn over it."""
        stacked = len(self.runs) > 1 and not self.superimpose.isChecked()
        several = len(self.runs) > 1
        for mode, plot in self.ion_plots.items():
            wanted, asked = self.wanted_ions(mode)
            drawn = []   # (name, pen, time, signal)
            self.ion_drawn[mode] = []
            mine = self.marker_index.get(self.structure_id) if not asked else None   # the selected compound, when the traces are its ions
            for number, (name, run) in enumerate(self.runs):
                detector = self._detector(run, mode=mode)
                if detector is None:
                    continue
                time = detector["time_min"] - self._delay(run)
                traces = [(label, mz, self._ion_sum(detector, mz)) for label, mz in wanted]
                if not asked:   # a structure's or a peak's ions: those that rise above the background, tallest first
                    traces = sorted((item for item in traces if item[2].max(initial=0.) >= DRAWN_COUNTS), key=lambda item: -item[2].max())
                traces = traces[:MOST_TRACES]
                total = self._ion_sum(detector)
                if number == 0:   # the run in the table, drawn at its own height: what a pick or a measure can take
                    self.ion_drawn[mode] = [(f"{mode} m/z {mz:.1f}", time, trace, 1.) for _, mz, trace in traces]
                if several:
                    drawn += [(f"{name} · {label} {mz:.1f}", self._timepoint_pen(number), time, trace) for label, mz, trace in traces] or [
                        (f"{name} · total ion current", self._timepoint_pen(number), time, total)]
                    if number == 0 and not traces:
                        self.ion_drawn[mode] = [(f"{mode} total ion current", time, total, 1.)]
                    continue
                tallest = max((float(trace.max()) for _, _, trace in traces), default=0.)
                # Drawn smaller by a whole number, said in the legend, when a real extracted trace would be lost under it.
                shrink = int(np.ceil(total.max() / tallest)) if tallest >= LABELLED_COUNTS and total.max() >= 2 * tallest else 1
                drawn.append(("total ion current" + (f" ÷ {shrink}" if shrink > 1 else ""), pg.mkPen(CONTEXT, width=1.), time, total / shrink))
                self.ion_drawn[mode].insert(0, (f"{mode} total ion current", time, total, shrink))
                # A compound's ions share its colour and differ in line; other traces take the colours no compound has.
                # A broken line is 1 px: Qt strokes a wider one by outlining it, 30-80 ms per noisy trace at each click
                # (a solid one is drawn as segments, ``lc_plot._segments``), and its dashes read better thin.
                drawn += [(f"{label} {mz:.1f}", pg.mkPen(TRACE_COLOURS[place % 3] if mine is None else theme.marker(mine).line,
                                                         width=1.4 if line == Qt.PenStyle.SolidLine else 1., style=line), time, trace)
                          for place, (label, mz, trace) in enumerate(traces)
                          for line in [LINES[(place // 3 if mine is None else place) % len(LINES)]]]
            step = 1.1 * max((float(signal.max()) for _, _, _, signal in drawn), default=0.) if stacked else 0.
            names = list(dict.fromkeys(name.split(" · ")[0] for name, *_ in drawn)) if several else []
            top, curves = 0., self.ion_curves[mode]   # given new data, not made anew: new items cost a click a second paint
            for curve in curves[len(drawn):]:
                plot.removeItem(curve)
            del curves[len(drawn):]
            for place, (name, pen, time, signal) in enumerate(drawn):
                offset = step * names.index(name.split(" · ")[0]) if several else 0.
                if place == len(curves):
                    curves.append(pg.PlotDataItem())
                    plot.addItem(curves[-1])
                curves[place].setData(time, signal + offset, pen=pen, name=name)
                top = max(top, float(signal.max()) + offset)
            name_in_legend(plot.plotItem.legend, curves)
            view = plot.getViewBox()
            if top > 0 and view.full_range is not None:   # the traces changed: fit their height, keep the time window
                view.full_range[1] = [-.03 * top, 1.1 * top]
                self._fit_height(view)
        self.show_selection()
        self.draw_picks()
        self.draw_ion_marks()

    @staticmethod
    def _fit_height(view):
        """A chromatogram's height once its traces changed: the whole run's while it shows the whole run, else fitted to
        the time shown (``follow``), as a zoom across fits it."""
        if np.allclose(view.viewRange()[0], view.full_range[0], rtol=0., atol=1e-6 * abs(view.full_range[0][1] - view.full_range[0][0])):
            view.setYRange(*view.full_range[1], padding=0)
        else:
            view.follow()

    def _ion_modes(self, row, compound, proposed):
        """The polarities in which a row's compound is seen at its peak: of its ions the app sees there, or of the ion the
        language model claims; none for a structure the chemist assigned whose mass is not seen there."""
        labels = [proposed[1]["adduct"]] if proposed else next((fit["ions"] for fit in self._row_fits(row) if fit["id"] == compound), [])
        return {"-" if label.rstrip().endswith(("-", "−")) else "+" for label in labels}

    def _ion_top(self, mode, row):
        """The top of the drawn ion traces of one polarity over a row's peak (as drawn: a total ion current divided), or None."""
        low, high = (row["start"], row["end"]) if row["end"] > row["start"] else (row["time"] - .02, row["time"] + .02)
        tops = []
        for _, time, values, factor in self.ion_drawn[mode]:
            inside = values[(time >= low) & (time <= high)]
            if len(inside):
                tops.append(float(inside.max()) / factor)
        return max(tops, default=None)

    def draw_ion_marks(self):
        """Over each compound's peak in the + and − ion traces, its marker and name, as over the UV trace (``draw_markers``):
        the same compound per peak, in each polarity in which its ions are seen there (``_ion_modes``)."""
        for mode in "+-":
            found = []
            for row in self.rows:
                proposed = self._proposal(row)
                compound = proposed[0] if proposed else self._compound(row)
                if compound is None or row["zone"] or mode not in self._ion_modes(row, compound, proposed):
                    continue
                height = self._ion_top(mode, row)
                if height is not None:
                    found.append((float(row["time"]), height, compound, proposed is not None))
            self.ion_marks[mode] = found
            self.place_ion_marks(mode)

    def place_ion_marks(self, mode):
        """Lay out one ion trace's compound marks for its view: each marker on its peak's top (under the plot's top when the
        top is out of view), and its name beside it as ``PeakLabel`` places a name, on the right unless that crosses the
        plot's edge, else a line lower (``beside``). A name with no room is left out (its marker stays): the structure
        selected in the bank first, then the selected peak's, then the tallest peaks', at most ``MOST_NAMES``."""
        plot = self.ion_plots[mode]
        view = plot.getViewBox()
        words, spots = [], []
        if view.width() > 0 and view.height() > 0:
            (low, high), (_, ceiling) = view.viewRange()
            across, up = view.viewPixelSize()
            placed, taken = [], []
            selected = self.peak["time"] if self.peak else None
            for minutes, height, compound, proposed in sorted(self.ion_marks[mode], key=lambda mark: (
                    mark[2] != self.structure_id, selected is None or abs(mark[0] - selected) > 1e-6, -mark[1])):
                if not low <= minutes <= high:
                    continue
                size = MARK_SELECTED_PX if compound == self.structure_id else MARK_PX
                y = min(height, ceiling - (size + 2) * up)
                centre = ((minutes - low) / across, (ceiling - y) / up - 1 - size / 2)
                spots.append({"x": minutes, "y": y, "marker": self.marker_index[compound], "size": size, "shift": (0, -1 - size / 2)})
                taken.append((centre[0] - size / 2, centre[1] - size / 2, centre[0] + size / 2, centre[1] + size / 2))
                placed.append((minutes, y, compound, proposed, size, centre))
            for minutes, y, compound, proposed, size, centre in placed:
                if len(words) == MOST_NAMES:
                    break
                word = {"x": minutes, "y": y, "size": 11, "paper": True,
                        "text": self.names.get(compound, "") + (" · proposed" if proposed else ""),
                        "color": PROPOSED_INK if proposed else marker_line(self.marker_index[compound])}
                found = beside(centre, size / 2, word_length(word) + 4, (view.width(), view.height()), taken)
                if found is not None:
                    side, drop, box = found
                    taken.append(box)
                    words.append(dict(word, anchor=(0. if side > 0 else 1., .5), shift=(side * (size / 2 + LABEL_GAP_PX), drop - 1 - size / 2)))
        self._show_labels(plot, words, spots)

    def _show_labels(self, plot, words, spots):
        """Give a plot's labels (one ``Marks``, made once) what to draw; unchanged, the plot is not painted again for them."""
        marks = self.label_marks.get(plot)
        if marks is None:
            marks = self.label_marks[plot] = Marks()
            marks.setZValue(15)
        if marks.scene() is None:   # a plot cleared to be drawn again lets it go
            plot.addItem(marks, ignoreBounds=True)
        if self._labels_given.get(plot) != (words, spots):
            self._labels_given[plot] = (words, spots)
            marks.show_marks(words, spots)

    def _ion_sum(self, detector, mz=None):
        """An extracted-ion trace of a detector (``lcms.ion_trace``), or its total ion current when ``mz`` is None,
        worked out once per run read: summing a run's mass spectra took most of a click on a peak."""
        key = (id(detector), mz, self.tolerance)
        if key not in self._sums:
            self._sums[key] = (detector["data"].sum(axis=1, dtype=np.float64) if mz is None
                               else lcms.ion_trace(detector, mz, self.tolerance)[1])
        return self._sums[key]

    def fit(self):
        """Show the whole run in every chromatogram and make that the view a later fit returns to."""
        if not self.run:
            return
        times = [detector["time_min"] for _, run in self.runs for detector in run["detectors"] if len(detector["time_min"])]
        if not times:
            return   # peaks typed in or kept without their traces: nothing drawn to fit
        low, high = min(float(time[0]) for time in times), max(float(time[-1]) for time in times)
        for plot in self.chromatograms:
            data = [item.yData for item in plot.listDataItems() if isinstance(item, pg.PlotDataItem) and item.yData is not None and len(item.yData)]
            bottom, top = (min(float(values.min()) for values in data), max(float(values.max()) for values in data)) if data else (0., 1.)
            bottom = min(bottom, 0.) if plot is not self.uv_plot else bottom
            reach = (top - bottom) or 1.
            plot.getViewBox().setRange(xRange=(low, high), yRange=(bottom - .03 * reach, top + .1 * reach), padding=0)
            plot.getViewBox().reset_navigation()
        array = self.run.get("array")
        if array is not None:
            self.iso.getViewBox().setYRange(float(array["labels"][0]), float(array["labels"][-1]), padding=0)
            self.iso.getViewBox().reset_navigation()

    def read_out(self, plot, where, form="{:.3f} min"):
        if plot.sceneBoundingRect().contains(where):
            self._use(plot)
            point = plot.getViewBox().mapSceneToView(where)
            self.reading.setText(form.format(point.x()) + f" · {point.y():.3g}")

    # ---- selecting ------------------------------------------------------------------------------------------------

    def _row_at(self, minutes):
        """The row whose peak holds this time, the nearest apex first, or None."""
        holding = [(abs(row["time"] - minutes), number) for number, row in enumerate(self.rows) if row["start"] <= minutes <= row["end"]]
        return min(holding)[1] if holding else None

    def row_selected(self):
        number = self.table.currentRow()
        if 0 <= number < len(self.rows) and self.table.selectedItems():
            row = self.rows[number]
            self._select(row["start"], row["end"], row)

    def cell_clicked(self, number, column):
        """A click on a row's structure selects that structure in the bank."""
        if column == STRUCTURE and 0 <= number < len(self.rows):
            compound = self._compound(self.rows[number]) or next(iter(self._row_chosen(self.rows[number])), None)
            if compound is None and self._row_fits(self.rows[number]):
                compound = self._row_fits(self.rows[number])[0]["id"]
            if compound:
                self.session.select_structure(compound)

    def select_time(self, minutes):
        """Select the row whose peak holds this time, the nearest apex first; else the moment itself."""
        if not self.run:
            return
        number = self._row_at(minutes)
        if number is not None:
            self.table.selectRow(number)
            if self.peak is not self.rows[number]:   # the row was selected already: the selection is shown again
                self._select(self.rows[number]["start"], self.rows[number]["end"], self.rows[number])
        else:
            self.select_stretch(minutes, minutes)

    def select_stretch(self, start, end):
        """Select a stretch of the run that is not a listed peak: a dragged range, or one moment."""
        if self.run:
            self.table.blockSignals(True)
            self.table.clearSelection()
            self.table.setCurrentCell(-1, -1)
            self.table.blockSignals(False)
            self._select(start, end, None)

    def _update_ask_stretch_button(self):
        """Show a floating pill on the UV chromatogram when a time stretch is dragged."""
        btn = getattr(self, "ask_stretch_button", None)
        if btn is None:
            btn = self.ask_stretch_button = QPushButton(self.uv_plot)
            btn.setObjectName("ask_stretch_button")
            btn.setStyleSheet(
                "QPushButton#ask_stretch_button {"
                " background-color: #2563eb; color: white; border: none; border-radius: 12px;"
                " padding: 4px 12px; font-size: 11px; font-weight: 600; }"
                "QPushButton#ask_stretch_button:hover { background-color: #1d4ed8; }"
            )
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(self._ask_selected_stretch)
            btn.hide()
        if not self.stretch or self.peak is not None:
            btn.hide()
            return
        start, end = sorted(self.stretch)
        if end - start <= 1e-4:
            btn.hide()
            return
        prefix = "Add " if consult_widgets.asking(self.session) else "Ask about "
        suffix = " to question" if consult_widgets.asking(self.session) else "…"
        btn.setText(f"{prefix}{start:.2f}–{end:.2f} min{suffix}")
        btn.adjustSize()
        btn.move(12, 10)
        btn.raise_()
        btn.show()

    def _ask_selected_stretch(self):
        if self.stretch and self.peak is None:
            start, end = sorted(self.stretch)
            if end > start:
                sig = self._signal_at((start + end) / 2)
                if sig:
                    self.question_shown.emit(consult_widgets.ask_about(self.session, self.experiment_id, sig, self.window()))
                    self._update_ask_stretch_button()

    def _select(self, start, end, row):
        self.stretch, self.peak = (float(start), float(end)), row
        self.show_selection()
        self._update_ask_stretch_button()
        self.draw_integration(markers=False)
        self.draw_spectra()
        self.update_crosshair()
        if not typed_masses(self.masses.text()) and not self.structure_id:
            self.draw_ion_traces()   # the traces follow the selected peak's ions
        else:
            for mode in "+-":   # the selected peak's compound is named first
                self.place_ion_marks(mode)
        if not self.following:
            lc = row["lc"] if row else None
            tallest = max(lc["ions"], key=lambda ion: ion.get("height", 0.), default=None) if lc else None
            self.following = True
            try:
                self.session.select_peak(self.experiment_id, {"minutes": row["time"] if row else (start + end) / 2,
                                                              "mz": tallest["mz"] if tallest else None})
            finally:
                self.following = False

    def peak_selected(self, experiment_id, peak):
        """Follow a peak selected elsewhere in the workbench."""
        if self.following or experiment_id != self.experiment_id:
            return
        minutes = peak.get("minutes") if peak.get("minutes") is not None else peak.get("rt")
        if minutes is None and peak.get("mz") is not None and self.run:
            minutes = lc_table.time_of_mass(self.run, float(peak["mz"]))
        if minutes is None:
            return
        minutes = float(minutes)
        self.following = True
        try:
            self.select_time(minutes)
        finally:
            self.following = False
        if peak.get("zoom"):
            view = self.uv_plot.getViewBox()
            first, last = view.full_range[0] if view.full_range else (max(0.0, minutes - 1.0), minutes + 1.0)
            half = 0.6
            low = max(first, minutes - half)
            high = min(last, minutes + half)
            if high > low:
                with view.moving_time("zoom"):
                    view.setXRange(low, high, padding=0)
                view.remember()
            if self.table.selectedItems():
                self.table.scrollToItem(self.table.item(self.table.currentRow(), 0))
        else:
            self.bring_into_view(minutes)

    def bring_into_view(self, minutes):
        """Move the time window, keeping its width, so that this time is on screen (the heights follow as after a pan),
        and scroll the table to the selected row."""
        view = self.uv_plot.getViewBox()
        low, high = view.viewRange()[0]
        width = high - low
        if not low + .1 * width <= minutes <= high - .1 * width:   # outside the middle four fifths of what is shown
            first, last = view.full_range[0] if view.full_range else (low, high)
            start = min(max(minutes - width / 2, first), max(first, last - width))
            with view.moving_time("pan"):
                view.setXRange(start, start + width, padding=0)
            view.remember()
        if self.table.selectedItems():
            self.table.scrollToItem(self.table.item(self.table.currentRow(), 0))

    def _tucked(self) -> bool:
        """Whether the panel is a hidden tab of a shown window (behind the spectra): a click in the structure bank then
        draws nothing here. Redrawing the ion traces of a hidden run held a selection there 40-250 ms."""
        return not self.isVisible() and self.window().isVisible()

    def showEvent(self, event):
        super().showEvent(event)
        waiting, self.waiting = self.waiting, set()
        if "rematch" in waiting:
            self.rematch()
        if "selection" in waiting:
            self.structure_selected(self.selected_id)

    def structure_selected(self, candidate_id):
        self.selected_id = candidate_id
        self.structure_id = candidate_id if candidate_id in self.shown else ""
        if self.run and self._tucked():
            self.waiting.add("selection")
        elif self.run:
            self.mark_structure()
            self.draw_markers()
            self.draw_ion_traces()
            self.draw_spectra()

    def clear_selected(self):
        """Esc in a plot: nothing is selected anywhere in the workbench (the bank drops the atoms it lit or
        picked for it, and this viewer its peak and stretch through ``_selection_cleared``)."""
        self.session.clear_selection()

    def _selection_cleared(self):
        """Esc, wherever the keys were in the workbench: no peak, stretch or picked peak is selected here, and a measured
        distance goes."""
        self.stretch, self.peak, self.picked, self.measured = None, None, None, None
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self.show_selection()
        self.update_crosshair()
        self.draw_spectra()

    def show_selection(self):
        for plot, band, cursor in zip(self.chromatograms, self.bands, self.cursors):
            for item in (band, cursor):
                if item.scene() is None or item not in plot.items():
                    plot.addItem(item, ignoreBounds=True)
                item.setVisible(self.stretch is not None)
            if self.stretch is not None:
                band.setRegion(self.stretch)
                band.setVisible(self.stretch[1] > self.stretch[0])
                cursor.setPos(self.peak["time"] if self.peak else sum(self.stretch) / 2)

    # ---- the isoabsorbance map ------------------------------------------------------------------------------------

    def draw_iso(self):
        """The diode-array run as a map: time across, wavelength up, absorbance as colour."""
        array = self.run.get("array") if self.run else None
        self.views.setTabEnabled(1, array is not None)
        if array is None:
            self.iso_image.clear()
            self.iso_caption.setText("This run holds no diode-array spectra." if self.run else "")
            self.iso_caption.setToolTip(self.iso_caption.text())
            if self.views.currentIndex() == 1:
                self.views.setCurrentIndex(0)
            return
        data, labels, time = array["data"], np.asarray(array["labels"], dtype=float), np.asarray(array["time_min"], dtype=float)
        low, high = self.iso_scale or colour_scale(array)   # worked out on the worker thread with the read
        self.iso_image.setImage(np.asarray(data, dtype=np.float32), autoLevels=False, levels=(low, high))
        self.iso_image.setRect(QRectF(float(time[0]), float(labels[0]), float(time[-1] - time[0]), float(labels[-1] - labels[0])))
        if self.iso_levels is not None:
            self.iso_levels.item.setHistogramRange(float(np.min(data)), float(np.max(data)), padding=.02)
            self.iso_levels.item.setLevels(low, high)
        self.iso_levels_changed()

    def _tab_changed(self, index):
        if index == 1:
            self._levels()

    def _levels(self):
        """The map's colour levels: pyqtgraph's histogram of the absorbances with two lines to drag up and down, the
        lowest absorbance coloured (dark) and the one where colour stops rising (yellow)."""
        if self.iso_levels is not None:
            return self.iso_levels
        levels = self.iso_levels = pg.HistogramLUTWidget(image=self.iso_image, background=PAPER)
        levels.item.gradient.setColorMap(pg.colormap.get("viridis"))
        levels.item.gradient.showTicks(False)   # the colours are fixed; only the levels move
        levels.item.axis.setPen(pg.mkPen(INK))
        levels.item.axis.setTextPen(pg.mkPen(INK))
        levels.setToolTip("Drag the two lines to change the absorbances the colors span: the lower one hides weak "
                          "absorbance, the upper one brings it up.")
        self.iso_row.addWidget(levels)
        array = self.run.get("array") if self.run else None
        if array is not None:
            low, high = self.iso_image.getLevels()
            levels.item.setHistogramRange(float(np.min(array["data"])), float(np.max(array["data"])), padding=.02)
            levels.item.setLevels(low, high)
        levels.item.sigLevelsChanged.connect(self.iso_levels_changed)
        return levels

    def iso_levels_changed(self, *_):
        """The colour levels moved (by dragging, or for a new run): the caption follows the image."""
        found = self.iso_image.getLevels()
        if found is None:
            return
        low, high = (round(float(value), 1) + 0. for value in found)   # + 0. turns -0.0 into 0.0
        first = self.iso_scale or ((low, high) if self.run is None or self.run.get("array") is None else colour_scale(self.run["array"]))
        set_by = ("the 1st to the 99.5th percentile from "
                  f"{lcms.MATCH_FROM_NM:.0f} nm up" if np.allclose((low, high), first, atol=.05) else "as you set them")
        self.iso_caption.setText(f"{low:.1f} mAU (dark) to {high:.1f} mAU (yellow) · drag the levels at the right · "
                                 "click: spectrum and chromatogram there")
        self.iso_caption.setToolTip(f"Color: absorbance as recorded, from {low:.1f} mAU (dark) to {high:.1f} mAU (yellow), "
                                    f"{set_by}. Drag the two lines beside the map to change them, and the white "
                                    "wavelength line to draw another chromatogram. Click to show the spectrum at that time "
                                    "and the chromatogram at that wavelength.")

    def iso_line_moved(self, line):
        """The wavelength line was dragged and let go: the chromatogram at its wavelength."""
        array = self.run.get("array") if self.run else None
        if array is not None:
            self.show_wavelength(float(np.clip(line.value(), array["labels"][0], array["labels"][-1])))

    def update_crosshair(self):
        """The map's cross: the selected time, and the wavelength of the UV trace shown."""
        when = (self.peak["time"] if self.peak else sum(self.stretch) / 2) if self.stretch is not None else None
        nm = self._wavelength()
        self.iso_lines[0].setVisible(when is not None)
        self.iso_lines[1].setVisible(nm is not None)
        if when is not None:
            self.iso_lines[0].setPos(when)
        if nm is not None:
            self.iso_lines[1].setPos(nm)

    def iso_clicked(self, minutes, nm):
        """A click on the map: the chromatogram at that wavelength, and the spectrum at that time."""
        array = self.run.get("array") if self.run else None
        if array is None:
            return
        self.show_wavelength(float(np.clip(nm, array["labels"][0], array["labels"][-1])))
        self.select_time(minutes)

    def iso_read_out(self, where):
        array = self.run.get("array") if self.run else None
        if array is None or not self.iso.sceneBoundingRect().contains(where):
            return
        self._use(self.iso)
        point = self.iso.getViewBox().mapSceneToView(where)
        row = int(np.abs(np.asarray(array["time_min"]) - point.x()).argmin())
        column = int(np.abs(np.asarray(array["labels"]) - point.y()).argmin())
        self.reading.setText(f"{point.x():.3f} min · {array['labels'][column]:.0f} nm · {float(array['data'][row, column]):.2f} mAU")

    # ---- the spectra of the selection ------------------------------------------------------------------------------

    def _under(self):
        """The integrated peak whose baseline the UV spectrum is taken against: the selected row's, or the one holding the
        selected moment; None elsewhere."""
        if self.peak is not None and self.peak["peak"] is not None:
            return self.peak["peak"]
        if self.stretch is not None and self.stretch[1] <= self.stretch[0]:
            return self._peak_at(self.stretch[0])
        return None

    def draw_spectra(self):
        """The mass spectrum of each mode and the UV spectrum of the selection, and a line saying what they are. The ions
        of the compounds there (``_ion_names``) are drawn in their colours and named with their markers, as the NMR
        viewer marks a compound's signals; the tallest of the others carry their m/z."""
        for item in [*self.bars["+"], *self.bars["-"]]:
            item.setVisible(False)
        self.shown_sticks = {"+": (np.array([]), np.array([])), "-": (np.array([]), np.array([]))}
        self.spectrum_entries = {"+": [], "-": []}
        self.spectra.setVisible(bool(self.run) and self.stretch is not None)
        if self.measured and self.measured[0] in (*self.spectrum_plots.values(), self.uv_spectrum):
            self.measured = None   # measured on spectra no longer shown
        if not self.run or self.stretch is None:
            for mode in "+-":
                self.place_spectrum_labels(mode)
            self.draw_picks()
            self._say("Click a peak or a moment for its spectra" if self.run else "",
                      "Click a peak or any moment, or Shift + drag over a stretch, to see its spectra." if self.run else "")
            return
        start, end = self.stretch
        subtract, array, delay = self.background.isChecked(), self.run.get("array"), self._delay(self.run)
        counts, every = [], []
        names = self._ion_names()
        for mode, plot in self.spectrum_plots.items():
            detector = self._detector(self.run, mode=mode)
            if detector is None:
                continue
            spectrum, _, used = lcms.stretch_spectrum(detector["time_min"] - delay, detector["data"], start, end, subtract)
            counts.append(used)
            mz, heights = sticks(detector["labels"], spectrum)
            self.shown_sticks[mode] = (mz, heights)
            every += list(mz)
            if not len(mz):
                continue
            owners = [[item for item in names[mode] if abs(value - item[1]) <= self.tolerance] for value in mz]
            mine = np.array([bool(found) for found in owners])
            # A thin line or a word in a compound's colour takes the marker's line shade: amber and sky are too pale on white as they are.
            colours = [marker_line(self.marker_index[found[0][2]]) for found in owners if found]
            other, named = self.bars[mode]
            if (~mine).any():
                grey = CONTEXT if mine.any() else INK
                other.setOpts(x=mz[~mine], height=heights[~mine], brush=grey, pen=pg.mkPen(grey))
                other.setVisible(True)
            if mine.any():
                named.setOpts(x=mz[mine], height=heights[mine], brushes=[pg.mkBrush(each) for each in colours],
                              pens=[pg.mkPen(each) for each in colours])
                named.setVisible(True)
            if heights.max() >= LABELLED_COUNTS:   # a spectrum of background ions alone gets no words; tallest first, named ones before
                for place in sorted(range(len(mz)), key=lambda place: not owners[place]):
                    found = owners[place]
                    compounds = list(dict.fromkeys(identifier for _, _, identifier in found))
                    self.spectrum_entries[mode].append({
                        "mz": float(mz[place]), "height": float(heights[place]),
                        "glyphs": [self.marker_index[identifier] for identifier in compounds[:MOST_GLYPHS]],
                        "text": f"{mz[place]:.1f}" + (f" {found[0][0]}" if found else ""),
                        "colour": marker_line(self.marker_index[compounds[0]]) if found else QUIET})
            plot.getViewBox().setYRange(0, 1.3 * float(heights.max()), padding=0)   # room over the tallest for its words and a pick's mark
        if every:
            self.spectrum_plots["+"].getViewBox().setXRange(max(0., min(every) - 30), max(every) + 30, padding=0)
        for mode, plot in self.spectrum_plots.items():
            plot.getViewBox().reset_navigation()
            self.place_spectrum_labels(mode)
        under = self._under() if subtract else None
        short, how = self._draw_uv_spectrum(array, start, end, subtract, under)
        moment = end <= start
        where = f"{_minutes(start)} min" if moment else f"{_minutes(start)}\u2013{_minutes(end)} min"
        what = (f"{_minutes(start)} min" if moment else f"{_minutes(start)} to {_minutes(end)} min"
                + (f" (the peak at {_minutes(self.peak['time'])})" if self.peak is not None else ""))
        words = [where, short] if array is not None else [where]
        if array is not None:
            what += " · UV: " + how
        if not moment:
            flanks = subtract and max(counts, default=0)
            what += f" · ions: background, the mean of the {lcms.FLANK_MIN:.2f} min before and after" if flanks else " · ions as recorded"
            words.append(f"ions less {lcms.FLANK_MIN:.2f} min either side" if flanks else "ions as recorded")
        if array is None and self.run["detectors"]:
            what += " · This run was saved without its diode-array spectra: add the run again to see UV spectra."
            words.append("no UV spectra kept: add the run again")
        self._say(" · ".join(word for word in words if word), what)
        self.draw_picks()

    def _say(self, short, sentence):
        """The caption over the spectra: a short line, and the whole sentence when the pointer rests on it."""
        self.caption.setText(short)
        self.caption.setToolTip(sentence)
        self.caption.setAccessibleDescription(sentence)

    def _ion_names(self):
        """{polarity: [(words, m/z, structure id)]}, best first: the ions the mass spectra name. Those of the structure
        selected in the bank, then of every structure marked at the selected peak or stretch: each row's own (as over
        the UV trace), the chemist's, and every other one whose mass the app sees there, as far as each is shown in the
        bank. Each one's adducts (``ions.family``: "[M+H]+"), and the fragments of a row's compound (``lcms.components``)
        given to the structure marked there, named by the neutral lost ("−H2O")."""
        start, end = self.stretch
        wanted, fragments = [self.structure_id] if self.structure_id else [], []
        for row in self.rows:
            here = row is self.peak or start <= row["time"] <= end or (end <= start and row["start"] <= start <= row["end"])
            if not here or row["zone"]:
                continue
            marked = self._marked(row)
            wanted += [identifier for identifier in (marked, *self._row_chosen(row),
                                                     *(fit["id"] for fit in self._row_fits(row) if not fit["reagent_adduct"]))
                       if identifier in self.shown]
            component = row.get("component")
            if marked is not None and component:
                polarity = {ion["mz"]: ion.get("polarity") or "+" for ion in component["ions"]}
                fragments += [(polarity.get(item["mz"], "+"), f"−{item['loss_formula'] or format(item['loss'], '.1f')}", item["mz"], marked)
                              for item in component["fragments"]]
        named = {"+": [], "-": []}
        for identifier in dict.fromkeys(wanted):
            smiles = self.smiles.get(identifier, "")
            for mode in named:
                named[mode] += [(ion["ion"], ion["mz"], identifier) for ion in family(smiles, mode)] if smiles else []
        for mode, words, mz, identifier in fragments:
            named[mode].append((words, mz, identifier))
        return named

    def place_spectrum_labels(self, mode):
        """Lay out the words over one mass spectrum's ions for its view, at most ``MOST_LABELS``, best first and none over
        another. A compound's ion has its compound's marker on top (several compounds' stacked) and its m/z and name
        beside it, on the right unless that crosses the plot's edge or covers a label already placed; failing both, the
        marker alone. Any other ion has its m/z centred over it, or nothing where that would cover a label."""
        plot = self.spectrum_plots[mode]
        view = plot.getViewBox()
        words, spots, numbered = [], [], []
        if view.width() > 0 and view.height() > 0:
            (low, _), (_, ceiling) = view.viewRange()
            across, up = view.viewPixelSize()
            bounds, taken = (view.width(), view.height()), []
            for entry in self.spectrum_entries[mode]:
                if len(numbered) == MOST_LABELS:
                    break
                x, tip = (entry["mz"] - low) / across, (ceiling - entry["height"]) / up   # pixels from the plot's top left
                if not 0 <= x <= bounds[0] or tip < 0:
                    continue
                word = {"x": entry["mz"], "y": entry["height"], "text": entry["text"], "color": entry["colour"], "size": 11, "paper": True}
                width = word_length(word) + 4
                if entry["glyphs"]:
                    stack = [(x - GLYPH_PX / 2, tip - 1 - (rank + 1) * (GLYPH_PX + 1), x + GLYPH_PX / 2, tip - 1 - rank * (GLYPH_PX + 1))
                             for rank in range(len(entry["glyphs"]))]
                    if any(box[1] < 0 for box in stack) or not all(free(box, taken) for box in stack):
                        continue
                    taken += stack
                    spots += [{"x": entry["mz"], "y": entry["height"], "marker": index, "size": GLYPH_PX,
                               "shift": (0, -1 - GLYPH_PX / 2 - rank * (GLYPH_PX + 1))} for rank, index in enumerate(entry["glyphs"])]
                    found = beside((x, tip - 1 - GLYPH_PX / 2), GLYPH_PX / 2, width, bounds, taken)
                    if found is None:
                        continue
                    side, drop, box = found
                    word.update(anchor=(0. if side > 0 else 1., .5), shift=(side * (GLYPH_PX / 2 + LABEL_GAP_PX), drop - 1 - GLYPH_PX / 2))
                else:
                    box = (x - width / 2, tip - 2 - LABEL_PX, x + width / 2, tip - 2)
                    if box[0] < 0 or box[2] > bounds[0] or box[1] < 0 or not free(box, taken):
                        continue
                    word.update(anchor=(.5, 1.), shift=(0, -2))
                taken.append(box)
                words.append(word)
                numbered.append(entry["mz"])
        self.mz_numbered[mode] = numbered
        self._show_labels(plot, words, spots)

    def _draw_uv_spectrum(self, array, start, end, subtract, under):
        """Draw the UV spectrum of the selection with the measured spectra of the bank's shown structures over it; returns
        (a few words, a sentence) for what background was taken."""
        self.uv_spectrum.setVisible(array is not None)
        if array is None:
            return "", ""
        time, data, labels = array["time_min"], array["data"], np.asarray(array["labels"], dtype=float)
        if under is not None:
            base = under["ends"]
            spectrum, _ = lcms.baseline_spectrum(time, data, start, end, base)
            how = f"background, the spectra at the peak's baseline points ({_minutes(base[0])} and {_minutes(base[1])} min), drawn between them"
            short = "UV less the peak's baseline"
        elif subtract and end > start:
            spectrum, _, used = lcms.stretch_spectrum(time, data, start, end, True)
            how = f"background, the mean of the {lcms.FLANK_MIN:.2f} min before and after" if used else "as recorded"
            short = f"UV less {lcms.FLANK_MIN:.2f} min either side" if used else "UV as recorded"
        else:
            spectrum = lcms.stretch_spectrum(time, data, start, end, False)[0]
            how = "as recorded" + (", outside any integrated peak" if subtract else "")
            short = "UV as recorded"
        usable = labels >= lcms.MATCH_FROM_NM
        top = float(spectrum[usable].max()) if usable.any() else float(spectrum.max())
        overlays = self._overlays(spectrum, usable)
        for curve in self.overlay_curves[len(overlays):]:
            self.uv_spectrum.removeItem(curve)
        del self.overlay_curves[len(overlays):]
        for place, (name, where, theirs, colour, factor) in enumerate(overlays):
            if place == len(self.overlay_curves):
                self.overlay_curves.append(pg.PlotDataItem())
                self.uv_spectrum.addItem(self.overlay_curves[-1])
            scale = top / float(theirs[usable].max()) if theirs[usable].max() > 0 else 0.
            self.overlay_curves[place].setData(labels, theirs * scale, pen=pg.mkPen(colour, width=1.2, style=Qt.PenStyle.DashLine),
                                               name=f"{name}: {where} · match {factor:.0f}")
        self.uv_curve.setData(labels, spectrum)
        name_in_legend(self.uv_spectrum.plotItem.legend, [*self.overlay_curves, self.uv_curve])
        low, high = float(min(spectrum.min(), 0.)), float(max(spectrum.max(), 1e-9))
        self.uv_spectrum.getViewBox().setRange(xRange=(float(labels[0]), float(labels[-1])),
                                               yRange=(low - .05 * (high - low), high + .12 * (high - low)), padding=0)
        self.uv_spectrum.getViewBox().reset_navigation()
        return short, how

    def _overlays(self, spectrum, usable):
        """(name, where measured, spectrum, colour, match factor) of the measured spectra of the bank's shown structures,
        best match first. A structure's own spectrum at the selected peak is left out."""
        found = []
        here = (self.experiment_id, round(self.peak["lc"]["retention_time_min"], 4)) if self.peak and self.peak["lc"] else None
        for identifier, candidates in self._references().items():
            if identifier not in self.shown:
                continue
            others = [candidate for candidate in candidates if (candidate["run"], candidate["time"]) != here]
            if not others:
                continue
            best = max(others, key=lambda candidate: (candidate["clean"], candidate["strength"]))
            factor = lcms.match_factor(spectrum[usable], best["spectrum"][usable]) if usable.sum() > 2 else 0.
            found.append((self.names.get(identifier, ""), best["where"], best["spectrum"], theme.marker(self.marker_index[identifier]).line, factor))
        return sorted(found, key=lambda item: -item[4])[:MOST_REFERENCES]

    def _references(self):
        """The measured spectra of the bank's structures, as the last read or match on a worker thread found them."""
        return self.references or {}

    def extract_clicked(self, mode, mz):
        """A click on an ion in a mass spectrum draws that ion's trace."""
        masses, _ = self.shown_sticks[mode]
        if len(masses) and np.abs(masses - mz).min() <= 1.:
            self.masses.setText(f"{masses[np.abs(masses - mz).argmin()]:.1f}")
            self.draw_ion_traces()

    def show_wavelength(self, nm):
        """A click in the UV spectrum or on the map draws the chromatogram at that wavelength."""
        self.channel.setEditText(f"{nm:.0f}")
        self.wavelength_typed()

    def wavelength_typed(self):
        """Draw the UV trace at a typed wavelength from the diode-array spectra, or pick the channel recorded there."""
        array = self.run.get("array") if self.run else None
        typed = re.search(r"\d+(?:\.\d+)?", self.channel.currentText())
        if array is None or not typed or self.channel.findText(self.channel.currentText()) >= 0:
            return
        nm = float(np.clip(float(typed.group()), array["labels"][0], array["labels"][-1]))
        place = self.channel.findText(f"{nm:.0f} nm")
        self.channel.setCurrentIndex(place if place >= 0 else self._add_wavelength(nm))

    def _add_wavelength(self, nm):
        """A wavelength drawn from the diode-array spectra, listed beside the recorded channels; returns its place."""
        self.channel.addItem(f"{nm:.0f} nm", ("array", float(nm)))
        place = self.channel.count() - 1
        if not self.channel.signalsBlocked():   # while the menu is filled with a run, the check boxes follow once it is whole
            self.fill_also()
        self.channel.setItemData(place, "Drawn from the diode-array spectra: the mean over 4 nm, no reference wavelength.",
                                 Qt.ItemDataRole.ToolTipRole)
        return place
