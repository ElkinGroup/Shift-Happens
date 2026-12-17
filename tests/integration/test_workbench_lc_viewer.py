"""The workbench's LC-MS viewer on made-up result sets, read through a real session: traces and their integration, spectra,
the isoabsorbance map, the peak table, timepoints."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, QMetaMethod, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTabWidget, QVBoxLayout, QWidget

import made_up_result_set
from reactionnmr import lc_integration, lc_table, lcms
from reactionnmr.ions import family
from reactionnmr.ui import theme
from reactionnmr.ui.workbench import lc_plot, lc_viewer
from reactionnmr.ui.workbench.lc_plot import GesturePlotWidget
from reactionnmr.ui.workbench.lc_viewer import APEX, AREA, BASE, LCViewer, MASS, SHARE, START, STRUCTURE
from reactionnmr.ui.workbench.nmr_plot import ShiftAxis
from reactionnmr.ui.workbench.session import LCMS_ID, Session

ALDEHYDE, CINNAMATE, ACID, DIPEA = "O=Cc1ccccc1", "COC(=O)/C=C/c1ccccc1", "OC(=O)/C=C/c1ccccc1", "CCN(C(C)C)C(C)C"
SIGMA_MIN = .014   # the width of a made-up peak


def ions_of(smiles, heights):
    found = {"+": {}, "-": {}}
    for ion in family(smiles):
        if ion["ion"] in heights:
            found[ion["polarity"]][ion["mz"]] = heights[ion["ion"]]
    return found


def compounds(aldehyde=30.):
    """A made-up crude: starting aldehyde, product and its acid (one chromophore), the base, and an unlisted compound
    whose ion at m/z 276.3 fits the base's [2M+NH4]+ by chance."""
    return [
        {"rt": 1.35, "uv": aldehyde, "uv_210": 60., "uv_max": 248., "ions": ions_of(ALDEHYDE, {"[M+H]+": 6e4})},
        {"rt": 2.0, "uv": 120., "uv_210": 300., "uv_max": 277., "ions": ions_of(CINNAMATE, {"[M+H]+": 4e5, "[M+Na]+": 1.2e5})},
        {"rt": 2.6, "uv": 40., "uv_210": 90., "uv_max": 277., "ions": ions_of(ACID, {"[M-H]-": 2e5, "[M+H]+": 5e4})},
        {"rt": 3.1, "uv": 0., "uv_210": 0., "ions": ions_of(DIPEA, {"[M+H]+": 5e5})},
        {"rt": 3.5, "uv": 25., "uv_210": 40., "uv_max": 230., "ions": {"+": {276.3: 3e5, 298.3: 6e4}}},
        {"rt": 5.6, "uv": 60., "uv_210": 60., "uv_max": 260., "ions": {"+": {412.2: 2e5}}},
    ]


def area(height):
    """The area of a made-up peak of this height at 254 nm, in mAU x s."""
    return height * SIGMA_MIN * np.sqrt(2 * np.pi) * 60


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app)   # the controls' real sizes, as in the window
    return app


def forget_integrations(session):
    """Back to the app's own integration of every trace."""
    for record in session.store.list("lc-integration"):
        session.set_lc_integration(record["experiment_id"], record["channel"], None)


@pytest.fixture(scope="module")
def session(app, tmp_path_factory):
    """One experiment with a scheme, four listed structures and an LC-MS run at each of two timepoints."""
    folder = tmp_path_factory.mktemp("lc-viewer")
    crude = made_up_result_set.write(folder, "crude 30 min", compounds(), gradient_back_min=5.2)
    later = made_up_result_set.write(folder, "after workup", compounds(aldehyde=9.)[:3], gradient_back_min=5.2, seed=3)
    session = Session(folder / "made-up.rnmr")
    session.controller.import_scheme(text=f"{ALDEHYDE}>{DIPEA}>{CINNAMATE}")
    for smiles, name in ((ALDEHYDE, "Benzaldehyde"), (CINNAMATE, "Methyl cinnamate"), (ACID, "Cinnamic acid"), (DIPEA, "DIPEA")):
        session.controller.add_structure(smiles, name)
    session.controller.import_path(crude)
    session.controller.import_path(later, sample_id=session.add_timepoint("After workup", "after workup"))
    session._changed("spectra", "structures")
    yield session
    session.close()


@pytest.fixture
def viewer(app, session):
    session.show_timepoints([])
    session.select_timepoint(session.controller.analysis["sample_id"])
    session.select_structure("")
    forget_integrations(session)   # every test starts from the app's own integration
    viewer = LCViewer(session)
    viewer.resize(1400, 900)
    viewer.show()
    ready(app, viewer)
    yield viewer


@pytest.fixture(autouse=True)
def viewers_deleted(app):
    """Every viewer a test made is deleted after it, as its workbench deletes it. One only closed stays for the whole
    run: its plots' connections hold it, it reads the runs again at every timepoint a later test selects, and each
    plot's menus are windows of their own (1,860 windows were left after this file, which held a later file's timers up)."""
    yield
    for widget in app.topLevelWidgets():
        if isinstance(widget, LCViewer):
            widget.close()
            widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def ready(app, viewer, seconds=30):
    """Run the event loop until the viewer has read its runs and matched its structures on its worker thread."""
    deadline = time.monotonic() + seconds
    app.processEvents()
    while viewer.busy():
        assert time.monotonic() < deadline, "the viewer's background work did not finish"
        app.processEvents()
        time.sleep(.005)
    app.processEvents()
    return viewer


def cells(viewer, row):
    return [viewer.table.item(row, column).text() for column in range(viewer.table.columnCount())]


def curves(viewer, plot):
    """The traces of a plot, without what the integration draws."""
    return [item for item in plot.listDataItems() if isinstance(item, pg.PlotDataItem) and item not in viewer.items]


def traces(viewer, plot):
    return [item.name() for item in curves(viewer, plot)]


def identifier(session, name):
    return next(item["id"] for item in session.structures() if item["name"] == name)


def action(viewer, minutes, words):
    """Run one entry of the right-click menu at a time on the UV trace, given the start of its words."""
    value = float(np.interp(minutes, viewer.trace[0], viewer.trace[1]))
    entry = next(item for item in viewer.integration_actions(minutes, value) if item[0].startswith(words))
    entry[1]()


def test_a_run_opens_in_a_few_seconds_integrated_with_its_peaks_and_structures(app, session):
    session.show_timepoints([])
    forget_integrations(session)
    started = time.perf_counter()
    viewer = LCViewer(session)
    built = time.perf_counter() - started
    assert viewer.busy() and "reading the run" in viewer.heading.text()   # built empty: the run is read on a worker thread
    viewer.show()
    ready(app, viewer)
    assert built < .5 and time.perf_counter() - started < 3. and not viewer.busy()
    try:
        assert viewer.experiment_id == LCMS_ID
        assert viewer.heading.text() == '<b style="color: #333333">crude 30 min.rslt</b> · 4 peaks integrated · both polarities'
        assert viewer.heading.wordWrap() and "moved back 1.0 s, the mass spectrometer's delay" in viewer.heading.toolTip()
        smallest = viewer.minimumSizeHint()
        assert smallest.width() <= 480 and smallest.height() <= 380   # the frame's viewer column is 480 px wide
        assert [viewer.channel.itemText(place) for place in range(viewer.channel.count())] == ["254 nm", "210 nm"]
        assert viewer.channel.currentText() == "254 nm" and not viewer.superimpose.isVisible() and not viewer.reset.isVisible()
        assert traces(viewer, viewer.ion_plots["+"]) == ["total ion current"]
        assert [viewer.table.horizontalHeaderItem(column).text() for column in range(len(lc_viewer.COLUMNS))] == list(lc_viewer.COLUMNS)
        rows = [cells(viewer, row) for row in range(viewer.table.rowCount())]
        assert [row[1] for row in rows] == ["1.35", "2.00", "2.60", "3.11", "3.50", "5.60"]
        assert [row[START] for row in rows] == ["1.30", "1.95", "2.55", "", "3.45", "5.55"]                 # an ion-only peak has no area
        assert [float(row[AREA]) for row in rows if row[AREA]] == pytest.approx([area(30.), area(120.), area(40.), area(25.), area(60.)], rel=.03)
        assert [row[SHARE] for row in rows] == ["14.0", "55.8", "18.6", "", "11.6", "column wash"]
        assert {row[BASE] for row in rows if row[BASE]} == {"baseline to baseline"}
        # One peak per compound: DIPEA's own [M+H]+ holds it, so it is not marked again as an adduct at 3.5 min.
        assert [row[STRUCTURE] for row in rows] == ["Benzaldehyde", "Methyl cinnamate", "Cinnamic acid", "DIPEA", "Not assigned", ""]   # the wash: no word
        # One row per compound (lcms.components): its neutral mass, how many ions it was read from behind it, then the
        # listed structure's own ion. The made-up writer puts ions on a coarse m/z grid, hence 106.0 for benzaldehyde.
        assert [row[MASS] for row in rows] == ["M 106.0", "M 162.1", "M 148.0", "M 129.2", "M 275.3", ""]
        assert viewer.table.item(1, MASS).toolTip() == ("Neutral mass 162.1, from 2 ions: [M+H]+ 163.1, [M+Na]+ 185.1.\n"
                                                        "m/z 163.1 [M+H]+ seen, 2 ions together")
        assert [row[lc_viewer.IONS_PLUS] for row in rows][:2] == ["107.0", "163.1, 185.1"]
        assert [row[-1] for row in rows] == ["248 nm", "A · 277 nm", "A · 277 nm", "no UV peak", "230 nm", "260 nm"]
        assert viewer.table.item(4, STRUCTURE).toolTip().startswith("Peak, not assigned: 3.50 min, m/z 276.4")   # no structure claimed there (DIPEA is at its own peak)
        fills = [item for item in viewer.items if isinstance(item, lc_viewer.QGraphicsPathItem)]
        assert len(fills) == 5   # one colour each: three structures, the unmatched peak, the column wash (lighter)
        assert viewer.caption.toolTip() == "Click a peak or any moment, or Shift + drag over a stretch, to see its spectra."
    finally:
        viewer.close()


def listeners(session):
    """How many slots hear each signal of the session."""
    meta = session.metaObject()
    signals = [meta.method(place) for place in range(meta.methodCount())]
    return {bytes(signal.name()).decode(): session.receivers(SIGNAL(bytes(signal.methodSignature()).decode()))
            for signal in signals if signal.methodType() == QMetaMethod.MethodType.Signal}


def test_a_deleted_viewer_no_longer_hears_its_session(app, session, monkeypatch):
    """Connected by a lambda, a deleted viewer still heard each timepoint selected: "Internal C++ object
    (PySide6.QtWidgets.QLabel) already deleted", and the viewer and its run stayed in memory with the session."""
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    before = listeners(session)
    viewer = ready(app, LCViewer(session))
    assert listeners(session)["timepoint_selected"] == before["timepoint_selected"] + 1
    viewer.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert listeners(session) == before
    session.timepoint_selected.emit(session.selected_timepoint())
    assert not raised


def test_a_peak_or_a_moment_shows_its_uv_spectrum_against_its_baseline_and_the_session_hears_of_it(viewer, session):
    heard = []
    session.peak_selected.connect(lambda experiment, peak: heard.append((experiment, peak)))
    viewer.select_time(2.01)                                   # a click inside the peak's bounds selects the peak
    assert viewer.table.currentRow() == 1 and viewer.stretch == pytest.approx((1.95, 2.05), abs=.01)
    assert heard == [(LCMS_ID, {"minutes": pytest.approx(2.0, abs=.01), "mz": pytest.approx(163.1, abs=.06)})]
    assert viewer.caption.toolTip() == ("1.95 to 2.05 min (the peak at 2.00) · UV: background, the spectra at the peak's baseline points "
                                        "(1.95 and 2.05 min), drawn between them · ions: background, the mean of the 0.03 min before and after")
    assert viewer.caption.text() == "1.95\u20132.05 min · UV less the peak's baseline · ions less 0.03 min either side"   # on screen, short
    masses, heights = viewer.shown_sticks["+"]
    assert masses[:2] == pytest.approx([163.1, 185.1], abs=.11) and heights[0] > 3 * heights[1] > 0
    curve = next(item for item in viewer.uv_spectrum.listDataItems() if item.name() == "this selection")
    assert curve.xData[curve.yData.argmax()] == pytest.approx(277, abs=1)
    assert abs(curve.yData[curve.xData == 190.][0]) < 1.       # the solvent under the peak is gone with its baseline
    # The bank's shown structures, measured elsewhere in the experiment, laid over it with their match.
    laid = [item.name() for item in viewer.uv_spectrum.listDataItems() if item is not curve]
    assert laid[:2] == ["Methyl cinnamate: After workup, 2.00 min · match 1000", "Cinnamic acid: Reaction mixture, 2.60 min · match 1000"]
    assert laid[2].startswith("Benzaldehyde: Reaction mixture, 1.35 min · match") and float(laid[2].rsplit(" ", 1)[1]) < 900
    viewer.background.setChecked(False)
    assert "UV: as recorded" in viewer.caption.toolTip() and viewer.caption.text().endswith("UV as recorded · ions as recorded")
    viewer.background.setChecked(True)
    viewer.select_time(4.4)                                    # a moment between peaks: as recorded
    assert viewer.caption.toolTip().startswith("4.40 min · UV: as recorded, outside any integrated peak") and viewer.stretch == (4.4, 4.4)
    viewer.select_stretch(2.6, 2.6)                            # a moment on a peak: against that peak's baseline
    assert viewer.caption.toolTip().startswith("2.60 min · UV: background, the spectra at the peak's baseline points (2.55 and 2.65 min)")
    viewer.select_stretch(3.0, 3.2)                            # a dragged stretch that is no peak: its flanks
    assert viewer.table.selectedItems() == [] and viewer.peak is None
    assert viewer.caption.toolTip().startswith("3.00 to 3.20 min · UV: background, the mean of the 0.03 min before and after")
    count = len(heard)
    session.select_peak(LCMS_ID, {"minutes": 2.6, "mz": None})   # a peak selected elsewhere is followed and not announced again
    assert viewer.table.currentRow() == 2 and len(heard) == count + 1
    session.select_peak("another-spectrum", {"ppm": 7.2, "ppm2": None})
    assert viewer.table.currentRow() == 2


def test_integration_edits_redraw_at_once_are_kept_with_the_experiment_and_can_be_reset(viewer, session, app):
    viewer.set_tool("integrate")   # the baseline points show
    assert viewer.reading.text() == lc_viewer.EDIT_HINT and len(viewer.integration["anchors"]) >= 8
    before = float(cells(viewer, 1)[AREA])
    action(viewer, 2.01, "Split the peak here")                # right-click on the product's peak
    rows = [cells(viewer, row) for row in range(viewer.table.rowCount())]
    assert [row[BASE] for row in rows[1:3]] == ["drop line · by you", "drop line · by you"]
    assert float(rows[1][AREA]) + float(rows[2][AREA]) == pytest.approx(before, rel=1e-3)
    assert viewer.reset.isVisible() and viewer.heading.text().endswith("integration edited by you")
    menu = viewer.integration_actions(2.03, float(np.interp(2.03, viewer.trace[0], viewer.trace[1])))
    assert [(words, checked) for words, _, checked in menu if words.startswith("Part from")] == [
        ("Part from the previous peak by drop line", True), ("Part from the previous peak by valley to valley", False),
        ("Part from the previous peak by tangent skim", False)]
    action(viewer, 2.03, "Part from the previous peak by tangent skim")
    assert cells(viewer, 2)[BASE] == "tangent skim · by you"
    # Kept with the experiment: a new viewer on the same run shows the chemist's integration, not the app's.
    again = ready(app, LCViewer(session))
    try:
        assert cells(again, 2)[BASE] == "tangent skim · by you" and not again.reset.isHidden()
    finally:
        again.close()
    viewer.reset_integration()
    assert cells(viewer, 1)[BASE] == "baseline to baseline" and float(cells(viewer, 1)[AREA]) == pytest.approx(before)
    assert not viewer.reset.isVisible() and viewer.table.rowCount() == 6
    # A click on the trace adds a baseline point there; dragging it changes the area as it moves and keeps it when let go.
    view = viewer.uv_plot.getViewBox()
    view.setRange(xRange=(1.8, 2.2), padding=0)
    app.processEvents()
    viewer.uv_clicked(2.02, float(np.interp(2.02, viewer.trace[0], viewer.trace[1])))
    assert [cells(viewer, row)[BASE] for row in (1, 2)] == ["valley to valley · by you", "valley to valley · by you"]
    index = next(place for place, anchor in enumerate(viewer.integration["anchors"]) if abs(anchor["t"] - 2.02) < .001)
    anchor = viewer.integration["anchors"][index]
    grabbed = viewer.grab_point(QPointF(anchor["t"], anchor["y"]))
    assert grabbed == index
    viewer.drag_point(grabbed, QPointF(anchor["t"] + .01, anchor["y"]), False)        # on the move: drawn, not yet kept
    assert not (session.lc_integration(LCMS_ID, "DAD1E") or {}).get("anchors", [None] * 99)[index:index + 1] == [
        viewer.integration["anchors"][index]]
    viewer.drag_point(grabbed, QPointF(anchor["t"] + .01, anchor["y"]), True)         # let go: kept
    kept = session.lc_integration(LCMS_ID, "DAD1E")
    assert kept["anchors"][index]["t"] == pytest.approx(2.03, abs=.001) and kept["anchors"][index]["by"] == "chemist"
    assert viewer.grab_point(QPointF(1.9, 200.)) is None                            # nowhere near a point: a drag zooms as usual
    # A drag with Integrate integrates a stretch by hand; a refusal is said under the plots and changes nothing.
    view.mouseDragEvent(drag(at(view, 3.0, 50.), at(view, 3.2, 50.)))
    assert any(cells(viewer, row)[START] == "3.00" for row in range(viewer.table.rowCount()))
    held = viewer.integration
    viewer.edit_integration(lc_integration.split, 4.4)
    assert viewer.reading.text() == "No integrated peak here to split." and viewer.integration is held
    viewer.set_tool("zoom")
    viewer.uv_clicked(2.6, float(np.interp(2.6, viewer.trace[0], viewer.trace[1])))  # not editing: a click selects
    assert viewer.peak["time"] == pytest.approx(2.6, abs=.01)
    viewer.reset_integration()


def test_an_edit_writes_again_only_the_cells_it_changed_and_the_columns_fit_their_words(viewer, session, app):
    """The release of an Integrate drag wrote every cell anew and had Qt size every column: the table keeps
    its cells, writes the changed ones, and reads as a table filled from scratch does."""
    def shown(table_viewer):
        return [[(item.text(), item.toolTip(), item.foreground().color().name(), item.icon().isNull(), item.font().bold())
                 for item in (table_viewer.table.item(row, column) for column in range(table_viewer.table.columnCount()))]
                for row in range(table_viewer.table.rowCount())]
    items = [[viewer.table.item(row, column) for column in range(viewer.table.columnCount())] for row in range(viewer.table.rowCount())]
    before = shown(viewer)
    viewer.edit_integration(lc_integration.split, 2.01)
    after = shown(viewer)
    assert [[viewer.table.item(row, column) for column in range(viewer.table.columnCount())] for row in range(len(items))] == items
    assert after[1][AREA] != before[1][AREA] and after[0] == before[0]
    again = ready(app, LCViewer(session))   # the edit is kept: a viewer filled from scratch
    try:
        assert shown(again) == after
    finally:
        again.close()
    metrics, header = viewer.table.fontMetrics(), viewer.table.horizontalHeader()
    for column in range(viewer.table.columnCount()):
        if column != STRUCTURE:
            assert header.sectionSize(column) >= max(metrics.horizontalAdvance(row[column][0]) for row in after)
    assert header.sectionResizeMode(STRUCTURE) == lc_viewer.QHeaderView.ResizeMode.Stretch
    viewer.reset_integration()
    assert shown(viewer) == before


def test_a_structure_is_picked_from_its_row_or_its_marker_and_assigned_peaks_are_named_first(viewer, session, app):
    viewer.cell_clicked(2, STRUCTURE)
    assert session.selected_structure() == identifier(session, "Cinnamic acid")
    acid = theme.marker(viewer.marker_index[identifier(session, "Cinnamic acid")])
    assert [viewer.table.item(row, STRUCTURE).font().bold() for row in range(viewer.table.rowCount())] == [False, False, True, False, False, False]
    spots = viewer.markers.points()
    heights = [round(spot.size() * lc_viewer.SYMBOL_SHARE) for spot in spots]
    assert heights == [lc_viewer.MARK_PX, lc_viewer.MARK_PX, lc_viewer.MARK_SELECTED_PX, lc_viewer.MARK_PX, lc_viewer.TICK_PX, lc_viewer.TICK_PX]
    assert spots[2].brush().color().name().upper() == acid.colour.upper() and spots[2].symbol() is viewer.symbols[acid.shape]
    names = [item.toPlainText().strip() for item in viewer.items if isinstance(item, pg.TextItem)]
    assert names == ["Benzaldehyde", "Methyl cinnamate", "Cinnamic acid", "DIPEA"]   # on the trace, beside each marker
    drawn = {item.name(): item.opts["pen"] for plot in viewer.ion_plots.values() for item in plot.listDataItems()}
    assert drawn["[M+H]+ 149.1"].color().name().upper() == acid.line.upper()
    viewer.marker_clicked(None, [SimpleNamespace(data=lambda: 0)])   # the benzaldehyde marker: its peak and its structure
    assert viewer.table.currentRow() == 0 and session.selected_structure() == identifier(session, "Benzaldehyde")
    assigned = session.assign(LCMS_ID, {"minutes": 3.5, "mz": 276.3}, identifier(session, "Benzaldehyde"), [])
    ready(app, viewer)                                         # matched again on the worker thread
    try:
        assert cells(viewer, 4)[STRUCTURE] == "Benzaldehyde (assigned by you)"   # DIPEA is at its own peak (one peak per compound)
        assert cells(viewer, 4)[MASS] == "mass not seen here (M 275.3)"   # the assigned structure's mass is not the compound's
        assert not viewer.table.item(4, STRUCTURE).icon().isNull()
    finally:
        session.unassign(assigned)
    ready(app, viewer)
    assert cells(viewer, 4)[STRUCTURE] == "Not assigned"   # unassigned again; DIPEA stays at its own peak


def test_the_apps_mass_matches_are_drawn_only_once_quick_or_full_analysis_ran(viewer, session, app, app_marks_shown, monkeypatch):
    """The app's own analysis draws nothing on the traces until the user runs an analysis mode.
    Before one, no structure is named, colored or marked at a peak by its mass; the chemist's assignment is."""
    monkeypatch.setattr(Session, "app_marks_shown", app_marks_shown)   # the rule itself: no consultation here
    viewer.rematch()
    ready(app, viewer)
    assert viewer.fits == {} and viewer.opened == {}
    assert {round(spot.size() * lc_viewer.SYMBOL_SHARE) for spot in viewer.markers.points()} == {lc_viewer.TICK_PX}   # grey ticks only
    assert [item for item in viewer.items if isinstance(item, pg.TextItem)] == []
    assert cells(viewer, 2)[STRUCTURE] == ""
    assigned = session.assign(LCMS_ID, {"minutes": 3.5, "mz": 276.3}, identifier(session, "Benzaldehyde"), [])
    ready(app, viewer)
    try:
        assert [item.toPlainText().strip() for item in viewer.items if isinstance(item, pg.TextItem)] == ["Benzaldehyde"]
        assert [cells(viewer, row)[STRUCTURE] for row in range(viewer.table.rowCount()) if cells(viewer, row)[STRUCTURE]] == [
            "Benzaldehyde (assigned by you)"]
    finally:
        session.unassign(assigned)
    ready(app, viewer)


def test_typed_masses_and_a_clicked_ion_choose_the_ion_traces(viewer):
    viewer.select_time(2.0)
    assert traces(viewer, viewer.ion_plots["+"]) == ["total ion current", "m/z 163.1", "m/z 185.1"]   # the selected peak's ions
    plain = [item.opts["pen"].color().name().upper() for item in curves(viewer, viewer.ion_plots["+"])][1:]
    assert plain == [colour.upper() for colour in lc_viewer.TRACE_COLOURS[:2]]                        # in colours no marker has
    assert not set(lc_viewer.TRACE_COLOURS) & set(theme.MARKER_COLOURS)
    viewer.masses.setText("276.3; 298.3")
    viewer.draw_ion_traces()
    assert traces(viewer, viewer.ion_plots["-"])[1:] == ["m/z 276.3", "m/z 298.3"]                  # asked for: drawn even where flat
    viewer.extract_clicked("+", 185.3)
    assert viewer.masses.text() == "185.1" and traces(viewer, viewer.ion_plots["+"])[1:] == ["m/z 185.1"]


def test_any_wavelength_and_the_isoabsorbance_map(viewer, app):
    assert viewer.views.isTabEnabled(1) and viewer.iso_image.image.shape == (1800, 211)
    assert "from 210 nm up" in viewer.iso_caption.toolTip() and viewer.iso_caption.text().endswith("click: spectrum and chromatogram there")
    viewer.views.setCurrentIndex(1)
    viewer.iso_clicked(3.5, 230.4)                             # a click on the map: that wavelength, that time
    ready(app, viewer)                                         # its integration is worked out on the worker thread
    viewer.iso_clicked(3.5, 230.4)
    assert viewer.channel.currentText() == "230 nm" and viewer.channel.currentData() == ("array", 230.)
    assert viewer.peak["time"] == pytest.approx(3.5, abs=.01)
    assert (viewer.iso_lines[0].value(), viewer.iso_lines[1].value()) == (pytest.approx(3.5, abs=.01), 230.)
    time_min, signal, channel = viewer.trace
    assert channel is None and time_min[np.argmax(signal)] == pytest.approx(2.0, abs=.01)
    at = lambda minutes: float(np.interp(minutes, time_min, signal))   # noqa: E731
    assert at(3.5) / at(1.35) > 1.5 * 25 / 30                  # the 230 nm chromophore gains on the 248 nm one
    assert float(cells(viewer, 4)[SHARE]) > 11.6               # area shares are on the trace shown
    viewer.channel.setEditText("210")
    viewer.wavelength_typed()
    ready(app, viewer)
    assert viewer.channel.currentText() == "210 nm" and viewer.trace[2] == "DAD1B"   # a recorded channel is used as recorded
    assert viewer.iso_lines[1].value() == 210.
    viewer.small.setChecked(True)
    assert viewer.table.rowCount() >= 6


def test_the_shown_timepoints_are_stacked_or_superimposed_on_one_time_axis(viewer, session, app):
    order = [item["id"] for item in session.timepoints()]
    session.show_timepoints(order)
    ready(app, viewer)
    assert viewer.superimpose.isVisible() and viewer.experiment_id == LCMS_ID and viewer.table.rowCount() == 6
    assert sorted(traces(viewer, viewer.uv_plot)) == ["After workup", "Reaction mixture"]
    drawn = {item.name(): item for item in curves(viewer, viewer.uv_plot)}
    assert drawn["After workup"].yData.min() > drawn["Reaction mixture"].yData.max()        # stacked: one above the other
    pens = {name: (curve.opts["pen"].color().name().upper(), curve.opts["pen"].style()) for name, curve in drawn.items()}
    assert pens == {"Reaction mixture": (lc_viewer.INK.upper(), Qt.PenStyle.SolidLine),       # greys and lines: colours are compounds'
                    "After workup": (lc_viewer.QUIET.upper(), Qt.PenStyle.DashLine)}
    viewer.masses.setText("163.1")
    viewer.draw_ion_traces()
    assert sorted(traces(viewer, viewer.ion_plots["+"])) == ["After workup · m/z 163.1", "Reaction mixture · m/z 163.1"]
    viewer.superimpose.setChecked(True)
    drawn = {item.name(): item for item in curves(viewer, viewer.uv_plot)}
    at = lambda name, minutes: float(np.interp(minutes, drawn[name].xData, drawn[name].yData))   # noqa: E731
    assert at("After workup", 2.0) == pytest.approx(at("Reaction mixture", 2.0), rel=.05)
    assert at("After workup", 1.35) == pytest.approx(.3 * at("Reaction mixture", 1.35), rel=.1)   # the aldehyde went in the workup
    session.select_timepoint(order[-1] if order[0] == session.selected_timepoint() else order[0])
    ready(app, viewer)
    assert "after workup.rslt" in viewer.heading.text() and viewer.table.rowCount() == 3
    session.show_timepoints([])
    ready(app, viewer)
    assert not viewer.superimpose.isVisible() and traces(viewer, viewer.uv_plot) == [None]


def test_only_compounds_shown_in_the_bank_are_marked_and_a_peak_selected_elsewhere_comes_into_view(viewer, session, monkeypatch, app):
    acid, listed = identifier(session, "Cinnamic acid"), session.structures
    monkeypatch.setattr(session, "structures", lambda: [dict(row, shown=row["id"] != acid) for row in listed()])
    viewer.select_time(2.0)
    view = viewer.uv_plot.getViewBox()
    view.setXRange(1.5, 2.5, padding=0)
    session.changed.emit("shown structures")                   # the chemist unticks one compound in the bank
    ready(app, viewer)
    assert view.viewRange()[0] == pytest.approx([1.5, 2.5], abs=.01) and viewer.table.currentRow() == 1   # view and selection stay
    assert cells(viewer, 2)[STRUCTURE] == "Cinnamic acid"                                        # still named in words
    assert [viewer.table.item(row, STRUCTURE).icon().isNull() for row in range(6)] == [False, False, True, False, True, True]
    session.select_structure(acid)                             # selected, but not shown: nothing of it is drawn
    assert viewer.structure_id == "" and not viewer.table.item(2, STRUCTURE).font().bold()
    monkeypatch.setattr(session, "structures", lambda: [dict(row, shown=True) for row in listed()])
    session.changed.emit("shown structures")
    ready(app, viewer)
    assert viewer.structure_id == acid and viewer.table.item(2, STRUCTURE).font().bold()
    session.select_peak(LCMS_ID, {"minutes": 3.5, "mz": 276.3})   # outside the window: the window moves, keeping its width
    low, high = view.viewRange()[0]
    assert viewer.table.currentRow() == 4 and high - low == pytest.approx(1., abs=.01) and low + .1 <= 3.5 <= high - .1
    session.show_timepoints([item["id"] for item in session.timepoints()])   # a change of runs reads them again
    ready(app, viewer)
    assert len(viewer.runs) == 2 and viewer.stretch is None


def test_a_hidden_panel_draws_a_selection_or_a_tick_when_it_is_shown(viewer, session, app, monkeypatch):
    """Behind the spectra's tab, a click in the structure bank drew the run's ion traces (40-250 ms held on a 30-compound
    crude); the panel draws them once it is shown, as they are then."""
    holder = QTabWidget()
    holder.addTab(QWidget(), "spectra")
    holder.addTab(viewer, "LC-MS")
    holder.show()
    ready(app, viewer)
    cinnamate = identifier(session, "Methyl cinnamate")
    drawn, matched = [], []
    monkeypatch.setattr(viewer, "draw_ion_traces", lambda: drawn.append(viewer.structure_id))
    monkeypatch.setattr(viewer, "rematch", lambda: matched.append(True))
    session.select_structure(cinnamate)
    session.changed.emit("shown structures")
    assert not drawn and not matched and viewer.selected_id == cinnamate
    holder.setCurrentIndex(1)
    app.processEvents()
    assert matched == [True] and drawn == [viewer.structure_id]
    session.select_structure("")   # shown: drawn at once
    assert len(drawn) == 2 and drawn[-1] == ""
    holder.removeTab(1)
    viewer.setParent(None)   # the fixture closes it
    holder.close()


def test_the_injection_and_wash_come_last_and_a_run_without_array_spectra_says_so(app, tmp_path):
    session = Session(tmp_path / "bare.rnmr")
    try:
        viewer = ready(app, LCViewer(session))
        assert viewer.heading.text().startswith('<b style="color: #333333">No LC-MS run</b>') and viewer.table.rowCount() == 0
        viewer.select_time(1.0)                                # nothing to select: no error
        assert viewer.integration_actions(1., 0.) == []
        viewer.close()
        early = [{"rt": .3, "uv": 200., "uv_210": 200., "ions": {"+": {150.1: 3e5}}}] + compounds()[:2]
        read = lcms.read_run(made_up_result_set.write(tmp_path, "older", early))
        read["detectors"] = [detector for detector in read["detectors"] if detector["name"] != "DAD1I"]   # as saved before they were kept
        result = lcms.interpret(read)
        assert result["zones"]["injection_until_min"] is not None
        session.set_setting("lcms_source", "older.rslt")
        session.set_setting("lcms_peaks", result["peaks"])
        session.set_setting("lcms_run", {"delay_min": result["delay_min"], "area_channel": result["area_channel"], "zones": result["zones"]})
        session.set_setting("lcms_traces", session.store.write_artifact(lcms.pack(read, result), ".npz"))
        viewer = LCViewer(session)
        viewer.show()
        ready(app, viewer)
        rows = [cells(viewer, row) for row in range(viewer.table.rowCount())]
        assert [row[1] for row in rows] == ["1.35", "2.00", "0.30"] and rows[-1][SHARE] == "injection"   # the injection last
        assert not viewer.views.isTabEnabled(1)
        viewer.select_time(2.0)
        assert viewer.caption.toolTip().endswith("This run was saved without its diode-array spectra: add the run again to see UV spectra.")
        assert not viewer.uv_spectrum.isVisible() and viewer.channel.lineEdit().isReadOnly()
        viewer.close()
    finally:
        session.close()


def drag(start, end, finish=True, shift=False, button=Qt.MouseButton.LeftButton, begin=None):
    """A mouse drag as pyqtgraph hands it to a view box, in the box's own pixels."""
    return SimpleNamespace(button=lambda: button, accept=lambda: None, ignore=lambda: None, isFinish=lambda: finish,
                           isStart=lambda: finish if begin is None else begin,
                           modifiers=lambda: Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier,
                           buttonDownPos=lambda: QPointF(*start), pos=lambda: QPointF(*end), lastPos=lambda: QPointF(*start))


def test_the_gestures_zoom_select_fit_step_back_and_drag_what_a_viewer_lets_go(app):
    plot = GesturePlotWidget()
    plot.resize(600, 300)
    plot.show()
    plot.plot(np.linspace(0, 6, 601), np.ones(601))
    view = plot.getViewBox()
    view.setRange(xRange=(0, 6), yRange=(0, 100), padding=0)
    view.reset_navigation()
    app.processEvents()
    selected, clicked, menus = [], [], []
    view.range_selected.connect(lambda low, high: selected.append((low, high)))
    view.clicked.connect(lambda x, y: clicked.append(x))
    view.context.connect(lambda x, y, where: menus.append(x))
    width = view.boundingRect().width()
    view.mouseDragEvent(drag((width / 3, 20), (2 * width / 3, 60)))             # drag: zoom to the span, height kept
    assert view.viewRange()[0] == pytest.approx([2, 4], abs=.05) and view.viewRange()[1] == pytest.approx([0, 100], abs=.5)
    view.mouseDragEvent(drag((width / 2, 20), (width, 60), shift=True))         # Shift + drag: a range, the view stays
    assert selected == [(pytest.approx(3, abs=.05), pytest.approx(4, abs=.05))] and view.viewRange()[0] == pytest.approx([2, 4], abs=.05)
    wheel = SimpleNamespace(accept=lambda: None, delta=lambda: 120, modifiers=lambda: Qt.KeyboardModifier.NoModifier, pos=lambda: QPointF(width / 2, 50))
    view.wheelEvent(wheel)                                                      # wheel: intensity about the baseline
    assert view.viewRange()[1] == pytest.approx([0, 100 / 1.2], abs=.5) and view.viewRange()[0] == pytest.approx([2, 4], abs=.05)
    wheel.modifiers = lambda: Qt.KeyboardModifier.ControlModifier
    view.wheelEvent(wheel)                                                      # Ctrl + wheel: time, about the pointer
    assert view.viewRange()[0] == pytest.approx([3 - 1 / 1.2, 3 + 1 / 1.2], abs=.05)
    click = SimpleNamespace(button=lambda: Qt.MouseButton.LeftButton, accept=lambda: None, double=lambda: False, pos=lambda: QPointF(width / 2, 50),
                            screenPos=lambda: QPointF(0, 0))
    view.mouseClickEvent(click)                                                 # click: reported, nothing zooms
    assert clicked == [pytest.approx(3, abs=.05)]
    click.button = lambda: Qt.MouseButton.RightButton
    view.mouseClickEvent(click)                                                 # right click: for a menu
    assert menus == [pytest.approx(3, abs=.05)]
    click.button = lambda: Qt.MouseButton.LeftButton
    QTest.keyClick(plot, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)    # the view before
    assert view.viewRange()[0] == pytest.approx([2, 4], abs=.05)
    moved = []
    view.grabber = lambda point: "point" if abs(point.x() - 3) < .1 else None   # something the viewer lets be dragged at 3 min
    view.mover = lambda thing, point, finished: moved.append((thing, round(point.x(), 1), finished))
    view.mouseDragEvent(drag((width / 2, 50), (3 * width / 4, 50), finish=False, begin=True))
    view.mouseDragEvent(drag((width / 2, 50), (3 * width / 4, 50), finish=True, begin=False))
    assert moved == [("point", 3.5, False), ("point", 3.5, True)] and view.viewRange()[0] == pytest.approx([2, 4], abs=.05)   # dragged, not zoomed
    second = GesturePlotWidget()
    other = second.getViewBox()
    plot.partners = [other]
    QTest.keyClick(plot, Qt.Key.Key_Z)                                          # zoom mode changes on every linked plot
    assert (view.zoom_mode, other.zoom_mode) == (1, 1)
    QTest.keyClick(plot, Qt.Key.Key_Escape)
    assert (view.zoom_mode, other.zoom_mode) == (0, 0)
    click.double = lambda: True
    view.mouseClickEvent(click)                                                 # double-click: the whole run
    assert view.viewRange()[0] == pytest.approx([0, 6], abs=.01) and view.viewRange()[1] == pytest.approx([0, 100], abs=.5)
    plot.close()


def test_plots_draw_light_while_the_wheel_or_a_pan_moves_them_and_keep_their_traces_as_pictures_when_still(app):
    """A floor of 60 frames a second on a slow computer: traces thinned to the pixel grid and clipped to the view,
    the NMR viewer's axis, main ticks only and no pictures while moving; a range the viewer sets is no move."""
    plot, other = GesturePlotWidget(), GesturePlotWidget()
    plot.partners = [other.getViewBox()]
    plot.resize(600, 300)
    plot.show()
    curve, theirs = plot.plot(np.linspace(0, 6, 6001), np.ones(6001)), other.plot([0., 6.], [0., 1.])
    view = plot.getViewBox()
    app.processEvents()
    assert curve.opts["autoDownsampleFactor"] == lc_plot.THINNING and curve.opts["clipToView"] and curve.opts["autoDownsample"]
    assert isinstance(plot.getAxis("bottom"), ShiftAxis) and not plot.getAxis("left").autoSIPrefix and not plot.getAxis("top").isVisible()
    still = lc_plot.QGraphicsItem.CacheMode.DeviceCoordinateCache
    view.setXRange(1, 5, padding=0)                                             # the viewer's own range: no move
    assert not plot.moving() and curve.curve.cacheMode() == still and plot.getAxis("bottom").style["maxTickLevel"] == 2
    wheel = SimpleNamespace(accept=lambda: None, delta=lambda: 120, modifiers=lambda: Qt.KeyboardModifier.ControlModifier,
                            pos=lambda: QPointF(300, 100))
    view.wheelEvent(wheel)
    for each, trace in ((plot, curve), (other, theirs)):                       # the partner moves with it
        assert each.moving() and trace.curve.cacheMode() == lc_plot.QGraphicsItem.CacheMode.NoCache
        assert each.getAxis("bottom").style["maxTickLevel"] == 0
    deadline = time.monotonic() + 2
    while plot.moving() and time.monotonic() < deadline:                       # STILL_MS after the last step
        QTest.qWait(20)
    assert not plot.moving() and curve.curve.cacheMode() == still and plot.getAxis("bottom").style["maxTickLevel"] == 2
    plot.close()
    other.close()


def test_a_linked_plot_not_shown_follows_once_shown_and_a_drag_sends_no_hover_events(app, monkeypatch):
    """A plot behind a tab (the isoabsorbance map) took its linked plot's range at every step of a pan; it takes it
    when shown, or when its navigation is reset. Hover events wait for a drag to end."""
    page = QWidget()
    layout = QVBoxLayout(page)
    plot, behind = GesturePlotWidget(), GesturePlotWidget()
    for each in (plot, behind):
        each.plot([0., 6.], [0., 1.])
        layout.addWidget(each)
    behind.setXLink(plot.getViewBox())
    page.resize(600, 600)
    page.show()
    app.processEvents()
    behind.hide()
    plot.getViewBox().setXRange(1, 2, padding=0)
    assert behind.getViewBox().viewRange()[0] != pytest.approx([1, 2], abs=.01)
    behind.getViewBox().reset_navigation()                     # what a fit returns to: the range it follows
    assert behind.getViewBox().full_range[0] == pytest.approx([1, 2], abs=.01)
    plot.getViewBox().setXRange(3, 4, padding=0)
    behind.show()
    assert behind.getViewBox().viewRange()[0] == pytest.approx([3, 4], abs=.01)
    plot.getViewBox().setXRange(2, 5, padding=0)               # shown: at once, as pyqtgraph links
    assert behind.getViewBox().viewRange()[0] == pytest.approx([2, 5], abs=.01)
    plot.hide()                                                # the link goes both ways: the other way at once
    behind.getViewBox().setXRange(1, 3, padding=0)
    assert plot.getViewBox().viewRange()[0] == pytest.approx([1, 3], abs=.01)
    plot.show()
    sent = []
    monkeypatch.setattr(pg.GraphicsScene, "sendHoverEvents", lambda scene, event, exitOnly=False: sent.append(exitOnly))
    scene, move = plot.scene(), SimpleNamespace(type=lambda: lc_plot.QEvent.Type.GraphicsSceneMouseMove)
    scene.dragButtons = [Qt.MouseButton.LeftButton]
    scene.sendHoverEvents(move)
    scene.sendHoverEvents(move, exitOnly=True)
    scene.dragButtons = []
    scene.sendHoverEvents(move)
    assert sent == [True, False]
    page.close()


def test_a_click_gives_the_spectra_plots_new_data_instead_of_new_items_and_sums_each_ion_trace_once(viewer, monkeypatch):
    """New plot items cost a second paint and most of a click's time: what the spectra plots hold, the peaks' labels
    and the ion traces are made once."""
    viewer.select_time(2.01)
    viewer.select_time(2.61)
    def drawn(plot):
        return {item for item in plot.items() if isinstance(item, (pg.PlotDataItem, pg.BarGraphItem, pg.TextItem))}
    held = {plot: drawn(plot) for plot in (*viewer.spectrum_plots.values(), viewer.uv_spectrum)}
    labels = [item for item in viewer.items if isinstance(item, lc_viewer.PeakLabel)]
    summed = []
    monkeypatch.setattr(lc_viewer.lcms, "ion_trace", lambda *a, **k: summed.append(a[1]) or (None, np.zeros(1)))
    viewer.select_time(2.01)
    viewer.select_time(2.61)
    assert viewer.table.currentRow() == 2 and summed == []                     # the traces of both peaks were summed before
    for plot, items in held.items():
        assert drawn(plot) <= items | set(viewer.overlay_curves), plot          # nothing new but the measured spectra laid over
    assert [item for item in viewer.items if isinstance(item, lc_viewer.PeakLabel)] == labels
    assert viewer.mz_numbered["+"]                                              # written by one Marks per spectrum, made once
    assert sum(isinstance(item, lc_viewer.Marks) and item is viewer.label_marks[viewer.spectrum_plots["+"]]
               for item in viewer.spectrum_plots["+"].items()) == 1


def test_sticks_gather_an_ion_scattered_over_neighbouring_cells_and_typed_masses_are_read():
    labels, spectrum = np.round(np.arange(100., 200.05, .1), 1), np.zeros(1001)
    spectrum[[630, 631, 632]] = [2e4, 3e5, 4e4]                # one ion about 163.1
    spectrum[851], spectrum[400] = 9e4, 100.                   # another; and one under 2 % of the tallest
    masses, heights = lc_viewer.sticks(labels, spectrum)
    assert masses == pytest.approx([163.1 + (4e4 - 2e4) * .1 / 3.6e5, 185.1], abs=1e-3) and heights == pytest.approx([3.6e5, 9e4])
    assert lc_viewer.sticks(labels, np.zeros(1001))[0].size == 0
    assert lc_viewer.typed_masses("163.1, 185; 331.25 m/z") == [163.1, 185., 331.25] and lc_viewer.typed_masses("") == []


def test_the_report_gets_the_table_the_viewer_shows_with_the_chemist_s_edits(viewer, session, app):
    """``lc_table.integration_table`` (Qt-free, for the report) gives the integrated rows of the viewer's table: same trace,
    integration, structures and mass sentence, the chemist's edits included; a second call is kept, not worked out again."""
    from reactionnmr import lc_table
    table = lc_table.integration_table(session, LCMS_ID)
    shown = [cells(viewer, row) for row in range(viewer.table.rowCount()) if cells(viewer, row)[START]]   # the integrated rows
    assert (table["trace"], table["channel"], table["edited"]) == ("254 nm", "DAD1E", False)
    assert [f"{row['apex']:.2f}" for row in table["rows"]] == [row[1] for row in shown]
    assert [f"{row['area']:.1f}" for row in table["rows"]] == [row[AREA] for row in shown]
    assert [f"{100 * row['share']:.1f}" if row["share"] is not None else "column wash" for row in table["rows"]] == [row[SHARE] for row in shown]
    assert [row["structure"] for row in table["rows"]] == ["Benzaldehyde", "Methyl cinnamate", "Cinnamic acid", None, None]
    tips = [viewer.table.item(row, MASS).toolTip() for row in range(viewer.table.rowCount()) if cells(viewer, row)[START]]
    assert [row["mass"] for row in table["rows"]] == ["\n".join(tip.split("\n")[1:]) for tip in tips]   # the structure's ion, behind the mass
    assert lc_table.area_shares(table)[identifier(session, "Methyl cinnamate")] == pytest.approx(.558, abs=.001)
    started = time.perf_counter()
    assert lc_table.integration_table(session, LCMS_ID) == table and time.perf_counter() - started < .1   # kept between calls
    viewer.edit_integration(lc_integration.split, 2.01)        # the chemist splits the product's peak
    edited = lc_table.integration_table(session, LCMS_ID)
    assert edited["edited"] and [row["rule"] for row in edited["rows"][1:3]] == ["drop", "drop"]
    assert [row["by"] for row in edited["rows"][1:3]] == ["chemist", "chemist"]
    assert [f"{row['area']:.1f}" for row in edited["rows"]] == [cells(viewer, row)[AREA] for row in range(viewer.table.rowCount()) if cells(viewer, row)[START]]
    assigned = session.assign(LCMS_ID, {"minutes": 3.5, "mz": 276.3}, identifier(session, "Benzaldehyde"), [])
    try:
        row = next(row for row in lc_table.integration_table(session, LCMS_ID)["rows"] if abs(row["apex"] - 3.5) < .02)
        assert (row["structure"], row["assigned_by_chemist"], row["mass"]) == ("Benzaldehyde", True, "mass not seen here")
    finally:
        session.unassign(assigned)
        viewer.reset_integration()
    viewer.show_wavelength(230.4)                              # integrated by hand only at a wavelength from the array
    ready(app, viewer)
    viewer.edit_integration(lc_integration.split, 2.01)
    from_array = lc_table.integration_table(session, LCMS_ID)
    assert (from_array["trace"], from_array["channel"], from_array["edited"]) == ("230 nm", "array 230 nm", True)
    assert [row["rule"] for row in from_array["rows"][1:3]] == ["drop", "drop"]
    viewer.reset_integration()
    assert lc_table.integration_table(session, LCMS_ID)["channel"] == "DAD1E"   # nothing saved: the trace the viewer opens on


AMINE = "CC(C)N(C(C)C)CCOCCOCCOC(C)C"   # made up: [M+H]+ 276.25 and [M+Na]+ 298.24, the ions at 3.50 min no listed structure explains


def test_a_peak_the_language_model_assigns_is_its_proposal_until_the_structure_is_kept_and_the_app_sees_it(viewer, session, app):
    """A recorded-style reply (no call) claims the unexplained peak at 3.50 min for a structure it proposes: the claim is
    checked against the run, kept with the consultation, and drawn in the model's purple until the chemist keeps the
    structure and the app's own mass rule sees it there; then it is an ordinary fit."""
    import json
    from reactionnmr import consult, lc_table
    data = consult.packet(session.store)
    reply = json.dumps({"structures": [{"smiles": AMINE, "name": "Amine ether", "explains": "m/z 276.3", "forms_by": "made up",
                                        "confirm_by": "HSQC", "lc_peaks": [{"timepoint": "T1", "retention_time": 3.5, "mz": 276.3,
                                                                            "adduct": "[M+H]+", "why": "its own ion, with [M+Na]+ beside it"}]}]})
    outcome = consult.pasted(reply, [item["smiles"] for item in data["listed"]], {}, 1, data["lcms"])
    assert [claim["adduct"] for claim in outcome["structures"][0]["lc_peaks"]] == ["[M+H]+"] and outcome["lc_dropped"] == []
    added, = consult.suggest(session, outcome, "question")
    try:
        ready(app, viewer)
        number = next(row for row in range(viewer.table.rowCount()) if cells(viewer, row)[1] == "3.50")
        item = viewer.table.item(number, STRUCTURE)
        assert item.text() == "Amine ether (proposed by the language model)" and item.data(Qt.ItemDataRole.UserRole) == lc_viewer.PROPOSED_INK
        assert "Proposed by the language model" in item.toolTip() and "its own ion, with [M+Na]+ beside it" in item.toolTip()
        tip = viewer.marker_tip(number)
        assert tip.startswith("Amine ether: m/z 276.") and "as [M+H]+: its own ion" in tip
        labels = [label.textItem.toPlainText() for label in viewer.items if isinstance(label, pg.TextItem)]
        assert any("Amine ether · proposed" in text for text in labels)   # the hover and the table say whose proposal it is
        fills = [item for item in viewer.items if isinstance(item, lc_viewer.QGraphicsPathItem)]
        assert theme.marker(viewer.marker_index[added]).colour not in {item.brush().color().name().upper() for item in fills}   # not yet its peak
        row = next(row for row in lc_table.integration_table(session, LCMS_ID)["rows"] if abs(row["apex"] - 3.5) < .02)
        assert row["proposed"]["structure"] == "Amine ether" and row["proposed"]["adduct"] == "[M+H]+"   # what the report prints
        from reactionnmr.ui.workbench import report_document
        printed = report_document._lc_html(dict(lc_table.integration_table(session, LCMS_ID), name="crude"))
        assert "Amine ether <i>(proposed by the language model)</i>" in printed
        assert consult.said(session.store)[added]["lc_text"].startswith("3.50 min (T1), m/z 276.")   # the bank's and the report's line
        session.keep_structure(added)
        ready(app, viewer)
        assert cells(viewer, number)[STRUCTURE].startswith("Amine ether") and "proposed" not in cells(viewer, number)[STRUCTURE]
        assert "Proposed" not in viewer.marker_tip(number) and "m/z 276.4 [M+H]+ seen" in viewer.table.item(number, MASS).toolTip()
        assert next(row for row in lc_table.integration_table(session, LCMS_ID)["rows"] if abs(row["apex"] - 3.5) < .02)["proposed"] is None
    finally:
        session.remove_structure(added)
        ready(app, viewer)


def test_a_kept_structure_stays_the_model_s_proposal_while_the_app_does_not_see_its_mass_there():
    from reactionnmr import lc_table
    row = {"lc": {"retention_time_min": 3.4987}, "start": 3.45, "end": 3.55, "time": 3.5}
    claim = {"retention_time_min": 3.4987, "mz": 276.3, "adduct": "[M+H]+", "why": ""}
    seen = {3.4987: [{"id": "x"}]}
    assert lc_table.proposal(row, [("x", claim)], {}, {"x"}, {"x"}, None) == ("x", claim)   # kept, but the app does not see it here
    assert lc_table.proposal(row, [("x", claim)], seen, set(), {"x"}, "x") == ("x", claim)   # seen, but not kept
    assert lc_table.proposal(row, [("x", claim)], seen, {"x"}, {"x"}, "x") is None           # kept and seen: an ordinary fit
    assert lc_table.proposal(row, [("x", claim)], {}, set(), {"x"}, "y") is None             # another structure marks the peak
    assert lc_table.proposal(row, [("x", claim)], {}, set(), set(), None) is None            # not shown in the bank


def test_several_uv_traces_are_laid_over_the_integrated_one(viewer, app):
    assert viewer.channel.currentText() == "254 nm" and viewer.also.isVisibleTo(viewer)
    assert [box.text() for box in viewer.also_boxes.values()] == ["210 nm"]   # every trace but the one integrated
    before = len(viewer.integrated)
    viewer.also_boxes[("channel", "DAD1B")].setChecked(True)
    app.processEvents()
    assert viewer.also.isChecked() and "Shown too: 210 nm." in viewer.also.toolTip()
    assert set(traces(viewer, viewer.uv_plot)) >= {"254 nm", "210 nm"}
    assert len(viewer.integrated) == before                   # drawn, not integrated: the integration is the 254 nm trace's
    viewer.show_wavelength(230.4)                              # a wavelength from the array joins the menu and the boxes
    app.processEvents()
    assert [box.text() for box in viewer.also_boxes.values()] == ["254 nm", "210 nm"]
    assert viewer.also_boxes[("channel", "DAD1B")].isChecked()   # what was ticked stays ticked
    viewer.also_boxes[("channel", "DAD1B")].setChecked(False)
    app.processEvents()
    assert not viewer.also.isChecked() and "210 nm" not in traces(viewer, viewer.uv_plot)


def test_the_isoabsorbance_levels_and_wavelength_line_can_be_dragged(viewer, app):
    assert viewer.iso_levels is None                          # made when the tab is first opened: it costs 1.5 s once
    viewer.views.setCurrentIndex(1)
    app.processEvents()
    levels = viewer.iso_levels.item
    low, high = levels.getLevels()
    assert (low, high) == pytest.approx(viewer.iso_image.getLevels()) and "percentile" in viewer.iso_caption.toolTip()
    levels.setLevels(low, high / 4)                            # as a drag of the upper line does
    app.processEvents()
    assert viewer.iso_image.getLevels()[1] == pytest.approx(high / 4) and "as you set them" in viewer.iso_caption.toolTip()
    assert f"{high / 4:.1f} mAU (yellow)" in viewer.iso_caption.text()
    line = viewer.iso_lines[1]
    assert line.movable
    line.setValue(230.4)
    line.sigPositionChangeFinished.emit(line)                  # let go after a drag: the chromatogram at that wavelength
    app.processEvents()
    assert viewer.channel.currentText() == "230 nm"


def test_esc_clears_the_selected_peak_here_and_in_the_workbench(viewer, app, session):
    viewer.select_time(2.0)
    app.processEvents()
    assert viewer.stretch is not None and viewer.table.selectedItems()
    cleared = []
    session.selection_cleared.connect(lambda: cleared.append(True))
    QTest.keyClick(viewer.uv_plot, Qt.Key.Key_Escape)
    app.processEvents()
    assert viewer.stretch is None and viewer.peak is None and not viewer.table.selectedItems() and cleared == [True]
    assert not any(band.isVisible() for band in viewer.bands)


def test_a_removed_run_comes_back_whole_for_the_viewers_undo(session):
    """``remove_spectrum`` returns what it deleted and ``restore_spectrum`` puts it back: the reaction timepoint's run
    lives in the settings, another timepoint's in a record of its own; the chemist's integration goes and comes with it."""
    other = next(item["id"] for item in session.experiments() if item["kind"] == "LC-MS" and item["id"] != LCMS_ID)
    for run_id in (LCMS_ID, other):
        session.set_lc_integration(run_id, "DAD1E", {"anchors": [], "edited": True})
        before = {item["id"]: item["name"] for item in session.experiments()}
        saved = session.remove_spectrum(run_id)
        assert run_id not in {item["id"] for item in session.experiments()} and session.lc_integration(run_id, "DAD1E") is None
        session.restore_spectrum(saved)
        assert {item["id"]: item["name"] for item in session.experiments()} == before
        assert session.lc_integration(run_id, "DAD1E") == {"anchors": [], "edited": True}
        assert session.spectrum(run_id)["kind"] == "LC-MS" and session.selected_spectrum() == run_id
        session.set_lc_integration(run_id, "DAD1E", None)


def test_a_run_analyzed_on_its_own_says_so_and_peaks_kept_without_traces_still_open(app, tmp_path):
    """No NMR spectrum at the timepoint: the heading says the analysis read the LC-MS run alone. The made-up run holds
    peaks but no stored traces, which once stopped the viewer in fit()."""
    from made_up_samples import lcms_only_store
    from reactionnmr import headless
    store, controller = lcms_only_store(tmp_path)
    path = store.path
    store.close()
    session = Session(path)
    try:
        viewer = ready(app, LCViewer(session))                 # before Analyze: no claim of an analysis
        assert viewer.run and "LC-MS only" not in viewer.heading.text() and viewer.table.rowCount() == 2
        assert headless.analyse(session.store, session.controller, say=lambda line: None) is None
        session._changed("results")
        assert viewer.heading.text().endswith("analyzed from LC-MS only")
        assert viewer.heading.toolTip().startswith("Analyzed from LC-MS only: 1 mass seen, 2 sharing a mass with another compound, "
                                                   "1 mass not seen. Masses say which compounds may be present, not how much of each.")
        viewer.close()
    finally:
        session.close()


def test_peaks_no_structure_explains_say_so_in_the_structure_column(app, tmp_path):
    """The run's biggest ion was a blank row. A peak
    whose tallest ion no listed structure explains says so; a peak absent from the starting material is a new peak."""
    from made_up_samples import lc_peak
    from reactionnmr import tubes
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.models import new_id
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    with Store(tmp_path / "open.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure(ALDEHYDE, "Benzaldehyde")
        controller.add_structure(CINNAMATE, "Methyl cinnamate")
        start = tubes.new_timepoint(controller, "Starting material", "starting material")
        store.put("lcms-run", {"id": new_id(), "sample_id": start, "lcms_source": "start",
                               "lcms_peaks": [lc_peak(1.0, .8, 107.05), lc_peak(4.0, .2, 412.2)]})
        product = lc_peak(2.1, .3, 163.08, 330.3)
        product["ions"][1]["height"] = 1e7                                   # the run's tallest ion, not the cinnamate's
        store.put("settings", dict(load_settings(store), ms_polarity="+", lcms_trace="254 nm", lcms_source="crude",
                                   lcms_peaks=[lc_peak(1.0, .1, 107.05), product, lc_peak(3.0, .4, 250.1), lc_peak(4.0, .2, 412.2)]))
        path = store.path
    session = Session(path)
    try:
        session.select_timepoint(session.controller.analysis["sample_id"])
        viewer = ready(app, LCViewer(session))
        rows = {cells(viewer, row)[APEX]: viewer.table.item(row, STRUCTURE) for row in range(viewer.table.rowCount())}
        assert rows["1.00"].text() == "Benzaldehyde"
        assert rows["2.10"].text() == "Methyl cinnamate; main ion not explained: m/z 330.3"
        assert rows["2.10"].toolTip().startswith("Main ion not explained: m/z 330.3 at 2.10 min, 30% of the UV area.\nMethyl cinnamate: ")
        assert rows["3.00"].text() == "New peak, not assigned"
        assert rows["3.00"].toolTip() == ("New peak, not assigned: 3.00 min, m/z 250.1, 40% of the UV area. "
                                         "No listed structure's mass explains its ions.")
        assert rows["4.00"].text() == "Not assigned"                         # in the starting material too
        viewer.close()
    finally:
        session.close()


def test_one_row_per_compound_with_its_mass_isotopes_and_the_background_folded_into_one_row(app, tmp_path, monkeypatch):
    """The table lists the run's compounds (lcms.components), each with its neutral mass and how
    many ions it was read from, its isotope pattern, "doesn't ionize" for a UV peak with no ion, a saturated trace as
    lcms.components says (a flat top; one tall scan is not one), and the background ions under one row. "Every ion peak"
    brings the run's peak list back."""
    mixture = compounds()[:2] + [
        {"rt": 3.8, "uv": 50., "uv_210": 50., "ions": {}},                                        # absorbs, never ionizes
        {"rt": 4.4, "uv": 0., "uv_210": 0., "ions": {"+": {200.0: 3e5, 202.0: 1e5, 222.0: 1.5e5, 224.0: 5e4}}},   # one Cl, on two ions
        {"rt": 4.9, "uv": 0., "uv_210": 0., "ions": {"+": {350.2: 8e6}}},                         # the run's tallest ion
        {"rt": 2.1, "uv": 0., "uv_210": 0., "ions": {"+": {300.2: 2e4}}}]                          # a small compound by the cinnamate, clear by S/N
    run = made_up_result_set.write(tmp_path, "crude", mixture, gradient_back_min=5.4)
    session = Session(tmp_path / "components.rnmr")
    for smiles, name in ((ALDEHYDE, "Benzaldehyde"), (CINNAMATE, "Methyl cinnamate")):
        session.controller.add_structure(smiles, name)
    session.controller.import_path(run)
    session._changed("spectra", "structures")
    folded = lcms._background
    monkeypatch.setattr(lcms, "_background", lambda *args: (folded(*args)[0] | {(102, "+"), (158, "+")}, folded(*args)[1]))
    try:
        viewer = ready(app, LCViewer(session))
        rows = {cells(viewer, row)[lc_viewer.APEX]: (cells(viewer, row), row) for row in range(viewer.table.rowCount())}
        assert rows["2.00"][0][STRUCTURE] == "Methyl cinnamate" and rows["2.00"][0][MASS] == "M 162.1"
        assert rows["2.00"][0][lc_viewer.IONS_PLUS] == "163.1, 185.1"
        assert "2.11" not in rows   # S/N 700, so real, but one ion with no UV peak and no structure's mass: not listed
        assert rows["3.80"][0][MASS] == "doesn't ionize" and rows["3.80"][0][lc_viewer.IONS_PLUS] == ""
        assert rows["3.80"][0][STRUCTURE] == "Not assigned"                                     # not a blank row either
        chlorine = rows["4.40"][0]                                                              # m/z jitters by 0.1 from scan to scan
        assert chlorine[MASS].startswith("M 199.") and chlorine[MASS].endswith(" · Cl pattern") and chlorine[STRUCTURE] == "Not assigned"
        tallest = viewer.components[-1]   # the run's tallest ion, alone with no UV peak: real, not listed, so no row
        assert "4.90" not in rows and not tallest["listed"] and abs(tallest["retention_time_min"] - 4.9) < .05
        mass = lc_table.component_mass(tallest)[0]
        assert mass.startswith("M 349.") and "saturated" not in mass                           # one scan high: not clipped
        clipped = dict(tallest, saturated=True)                                                 # as lcms.components marks a flat top
        assert lc_table.component_mass(clipped)[0] == f"{mass} · trace saturated"
        assert "Trace saturated" in lc_table.component_mass(clipped)[1]
        last = viewer.table.rowCount() - 1                                                      # the background, after the compounds
        assert cells(viewer, last)[STRUCTURE] == "Background: 2 ions" and last == len(viewer.rows)
        assert viewer.table.item(last, STRUCTURE).toolTip().startswith("Background ions, in no compound: m/z 102, 158.")
        viewer.select_time(4.4)                                                                 # the rows still select as before
        assert viewer.peak is not None and viewer.peak["component"] is not None
        viewer.small.setChecked(True)                                                           # every peak of the run's list
        assert all(row["component"] is None for row in viewer.rows) and len(viewer.rows) == viewer.table.rowCount()
        assert not any(cells(viewer, row)[MASS].startswith("M ") for row in range(viewer.table.rowCount()))   # the structures' ions again
        assert not any(cells(viewer, row)[STRUCTURE].startswith("Background") for row in range(viewer.table.rowCount()))
        viewer.close()
    finally:
        session.close()


def test_a_peak_is_asked_about_from_its_row_or_any_trace_and_its_answer_is_shown_again(viewer, session, monkeypatch, app):
    """A question about an LC peak is asked by a right-click on the trace or on the peak's row of the table.
    Any row (an ion-only peak too) offers "Ask about this peak…" with its apex, bounds and tallest ion, and selects
    itself; a trace offers the same over any peak the table holds; a peak asked about carries "?" and Show the answer."""
    from reactionnmr.ui.workbench import consult_widgets
    asked, opened = [], []
    monkeypatch.setattr(consult_widgets, "ask_about", lambda session, experiment_id, signal, parent: asked.append((experiment_id, signal)))
    monkeypatch.setattr(consult_widgets, "asking", lambda session: False)
    product = next(number for number, row in enumerate(viewer.rows) if abs(row["time"] - 2.0) < .05)
    base = next(number for number, row in enumerate(viewer.rows) if abs(row["time"] - 3.1) < .05)   # ions, no UV peak
    (words, ask), = viewer.table_actions(product)
    assert words == "Ask about this peak…" and viewer.table.currentRow() == product and viewer.peak is viewer.rows[product]
    ask()
    row = viewer.rows[product]
    tallest = max(row["lc"]["ions"], key=lambda ion: ion.get("height", 0.))["mz"]
    assert asked[-1] == (viewer.experiment_id, {"minutes": row["time"], "mz": tallest, "start": row["start"], "end": row["end"]})
    dict(viewer.table_actions(base))["Ask about this peak…"]()
    assert abs(asked[-1][1]["minutes"] - 3.1) < .05 and asked[-1][1]["mz"] is not None   # an ion-only peak
    assert viewer.row_signal({"time": 1., "start": .9, "end": 1.1, "lc": {"ions": []}})["mz"] is None   # a UV peak with no ion
    assert [words for words, _ in viewer.peak_actions(3.1)] == ["Ask about this peak…"]   # on a trace, not only an integrated UV peak
    assert viewer.peak_actions(4.6) == [] and viewer.table_actions(len(viewer.rows) + 5) == []   # outside any peak, nothing new
    from PySide6.QtCore import QPointF
    menus = []

    class Menu:   # stands in for the menu, which would wait for a choice: what it would offer
        def __init__(self, parent=None):
            self.words = []
            menus.append(self.words)

        def addAction(self, words):
            self.words.append(words)
            return SimpleNamespace(triggered=SimpleNamespace(connect=lambda act: None), setEnabled=lambda on: None,
                                   setCheckable=lambda on: None, setChecked=lambda on: None)

        def addSeparator(self):
            pass

        def isEmpty(self):
            return not self.words

        def exec(self, *where):
            pass

    monkeypatch.setattr(lc_viewer, "QMenu", Menu)
    viewer.ion_plots["+"].getViewBox().context.emit(3.1, 0., QPointF(10, 10))   # a right-click on the + ion trace
    assert menus[-1] == ["Ask about this peak…"]
    monkeypatch.undo()   # the real menu again, and every stand-in of this test removed: set up anew below
    monkeypatch.setattr(consult_widgets, "ask_about", lambda session, experiment_id, signal, parent: asked.append((experiment_id, signal)))
    monkeypatch.setattr(consult_widgets, "asking", lambda session: True)                 # while a question is being built
    assert viewer.table_actions(product)[0][0] == "Add to the question about signals"
    monkeypatch.setattr(consult_widgets, "asking", lambda session: False)
    monkeypatch.setattr(session, "asked_peaks", lambda experiment_id: [
        {"minutes": row["time"], "record_id": "a kept question", "text": "LC-MS 2.00 min: what is this?", "stale": False}])
    monkeypatch.setattr(session, "open_question", opened.append)
    session.changed.emit("questions")
    app.processEvents()
    apex = viewer.table.item(product, APEX)
    assert apex.text().endswith("?") and "You asked: LC-MS 2.00 min: what is this?" in apex.toolTip()
    assert not viewer.table.item(base, APEX).text().endswith("?")
    dict(viewer.table_actions(product))["Show the answer"]()
    assert opened == ["a kept question"]
    assert "Show the answer" in dict(viewer.peak_actions(row["time"]))                  # on the trace too


def at(view, x, y):
    """A place in a view's coordinates as the view box's own pixels, where ``drag`` and ``click`` take it."""
    point = view.mapFromView(QPointF(x, y))
    return point.x(), point.y()


def click(view, x, y, button=Qt.MouseButton.LeftButton):
    """A click as pyqtgraph hands it to a view box, at a place in the view's coordinates."""
    view.mouseClickEvent(SimpleNamespace(button=lambda: button, accept=lambda: None, ignore=lambda: None, double=lambda: False,
                                         pos=lambda: QPointF(*at(view, x, y)), screenPos=lambda: QPointF(0, 0)))


class Menu:
    """A stand-in for the right-click menu that keeps its entries and what each does."""
    made = []

    def __init__(self, parent=None):
        self.entries = []
        Menu.made.append(self)

    def addAction(self, words):
        entry = SimpleNamespace(words=words, act=None, setEnabled=lambda on: None, setCheckable=lambda on: None,
                                setChecked=lambda on: None)
        entry.triggered = SimpleNamespace(connect=lambda act: setattr(entry, "act", act))
        self.entries.append(entry)
        return entry

    def addSeparator(self):
        pass

    def isEmpty(self):
        return not self.entries

    def exec(self, *where):
        pass


def test_the_nmr_viewer_s_tools_drive_every_plot_from_the_row_or_a_key(viewer, app):
    """The chromatography viewer picks peaks by a left click and has the toolbar of the NMR viewer:
    the NMR viewer's tools with their icons and keys, Previous and Next view, Reset zoom and full screen."""
    viewer.select_time(2.0)   # the spectra plots are shown
    app.processEvents()
    assert list(viewer.tool_buttons) == ["zoom", "pan", "select", "pick", "integrate", "measure"]
    assert [button.toolTip()[-3:] for button in viewer.tool_buttons.values()] == ["(Z)", "(P)", "(S)", "(K)", "(I)", "(M)"]
    for button in (*viewer.tool_buttons.values(), viewer.back_button, viewer.forward_button, viewer.reset_zoom, viewer.full_button):
        assert button.isVisible() and not button.icon().isNull()
    views = [plot.getViewBox() for plot in viewer._plots()]
    viewer.tool_buttons["pick"].click()
    assert {view.tool for view in views} == {"pick"} and viewer.tool_buttons["pick"].isChecked()
    QTest.keyClick(viewer.spectrum_plots["+"], Qt.Key.Key_Z)        # a key in any plot: every plot, and the row
    assert {view.tool for view in views} == {"zoom"} and viewer.tool_buttons["zoom"].isChecked()
    viewer.tool_buttons["zoom"].click()                              # Zoom again: the height, as in the NMR viewer
    assert {view.zoom_mode for view in views} == {1} and viewer.tool_buttons["zoom"].text() == "Zoom height"
    QTest.keyClick(viewer.ion_plots["+"], Qt.Key.Key_I)
    assert {view.tool for view in views} == {"integrate"} and viewer.reading.text() == lc_viewer.EDIT_HINT
    QTest.keyClick(viewer.uv_plot, Qt.Key.Key_Escape)
    assert {(view.tool, view.zoom_mode) for view in views} == {("zoom", 0)} and viewer.reading.text() == lc_viewer.HINT
    # Previous and Next view and Reset zoom act on the plot the pointer was over last: the chromatograms until then.
    view = viewer.uv_plot.getViewBox()
    whole = list(view.viewRange()[0])
    view.mouseDragEvent(drag(at(view, 1.8, 50.), at(view, 2.2, 50.)))
    assert view.viewRange()[0] == pytest.approx([1.8, 2.2], abs=.01) and viewer.back_button.isEnabled()
    viewer.back_button.click()
    assert view.viewRange()[0] == pytest.approx(whole, abs=.01) and viewer.forward_button.isEnabled()
    viewer.forward_button.click()
    viewer.reset_zoom.click()
    assert view.viewRange()[0] == pytest.approx(whole, abs=.01)
    viewer.full_button.click()
    assert viewer.is_full_screen() and viewer.full_button.text() == "Leave full screen"
    viewer.full_button.click()
    assert not viewer.is_full_screen()


def test_peaks_are_picked_by_a_right_drag_or_a_click_removed_and_kept_with_the_run(viewer, session, app, monkeypatch):
    view, ions, spectrum = (plot.getViewBox() for plot in (viewer.uv_plot, viewer.ion_plots["+"], viewer.spectrum_plots["+"]))
    shown = view.viewRange()[0]
    for _ in range(2):   # a right-button drag picks every peak top in the span with any tool, and nothing twice; no zoom
        view.mouseDragEvent(drag(at(view, 1.2, 50.), at(view, 2.8, 50.), button=Qt.MouseButton.RightButton))
    assert view.viewRange()[0] == pytest.approx(shown)
    picks = sorted(session.lc_peaks(LCMS_ID), key=lambda pick: pick["minutes"])
    assert [pick["trace"] for pick in picks] == ["DAD1E"] * 3 and [pick["mz"] for pick in picks] == [None] * 3
    assert [pick["minutes"] for pick in picks] == pytest.approx([1.35, 2.0, 2.6], abs=.01)
    assert [pick["height"] for pick in picks] == pytest.approx([float(np.interp(pick["minutes"], *viewer.trace[:2])) for pick in picks])
    assert len(viewer.shown_picks[viewer.uv_plot]) == 3
    placed = []   # a move across moves each mark with its trace: placed again only when the heights move
    viewer.draw_picks()
    monkeypatch.setattr(viewer, "draw_picks", lambda plot=None: placed.append(plot))
    view.setXRange(shown[0] + .1, shown[1] - .1, padding=0)
    assert placed == []
    view.setYRange(*(1.1 * value for value in view.viewRange()[1]), padding=0)
    assert placed == [viewer.uv_plot]
    monkeypatch.undo()
    view.setXRange(*shown, padding=0)
    # With Pick peaks a click picks the top near it, on the trace under the pointer, and selects it; Delete removes it.
    viewer.set_tool("pick")
    click(view, 3.52, float(np.interp(3.52, *viewer.trace[:2])))
    made = next(pick for pick in session.lc_peaks(LCMS_ID) if pick["id"] == viewer.picked)
    assert made["minutes"] == pytest.approx(3.5, abs=.01) and viewer.peak["time"] == pytest.approx(3.5, abs=.02)
    tic = next(curve for curve in viewer.ion_drawn["+"] if curve[0] == "+ total ion current")
    click(ions, 3.12, float(np.interp(3.12, tic[1], tic[2])) / tic[3])
    made = next(pick for pick in session.lc_peaks(LCMS_ID) if pick["id"] == viewer.picked)
    assert made["trace"] == "+ total ion current" and made["minutes"] == pytest.approx(3.1, abs=.02)
    QTest.keyClick(viewer.ion_plots["+"], Qt.Key.Key_Delete)
    assert viewer.picked is None and len(session.lc_peaks(LCMS_ID)) == 4
    # A right-click on a mark offers to remove it.
    monkeypatch.setattr(lc_viewer, "QMenu", Menu)
    view.context.emit(2.0, float(np.interp(2.0, *viewer.trace[:2])), QPointF(10, 10))
    entry = Menu.made[-1].entries[0]
    assert entry.words == "Remove picked peak"
    entry.act()
    monkeypatch.undo()   # the real menu again
    assert sorted(pick["minutes"] for pick in session.lc_peaks(LCMS_ID)) == pytest.approx([1.35, 2.6, 3.5], abs=.02)
    # On a mass spectrum a click picks the ion there instead of drawing its trace; its mark shows while that time is selected.
    viewer.select_time(2.0)
    app.processEvents()
    click(spectrum, 163.3, 1e5)
    made = next(pick for pick in session.lc_peaks(LCMS_ID) if pick["id"] == viewer.picked)
    assert (made["trace"], made["mz"], made["minutes"]) == ("+ mass spectrum", pytest.approx(163.1, abs=.1), pytest.approx(2.0, abs=.01))
    assert viewer.masses.text() == "" and [pick["id"] for pick, *_ in viewer.shown_picks[viewer.spectrum_plots["+"]]] == [made["id"]]
    viewer.select_time(2.6)
    assert viewer.shown_picks[viewer.spectrum_plots["+"]] == []
    # Measure: the distance between the two peak tops nearest the ends, in minutes and seconds; on a spectrum in m/z.
    viewer.set_tool("measure")
    view.mouseDragEvent(drag(at(view, 1.97, 60.), at(view, 2.63, 60.)))
    assert viewer.measured[0] is viewer.uv_plot and viewer.measured[1:3] == (pytest.approx(2.0, abs=.01), pytest.approx(2.6, abs=.01))
    words = viewer.pick_marks[viewer.uv_plot].words[-1]["text"].split()   # "Δ 0.600 min = 36.0 s"
    assert words[0] == "Δ" and float(words[1]) == pytest.approx(.6, abs=.01) and words[2:4] == ["min", "="]
    # Kept with the run: a viewer opened again draws them.
    again = ready(app, LCViewer(session))
    try:
        assert len(again.shown_picks[again.uv_plot]) == 3
        again.select_time(2.0)
        assert len(again.shown_picks[again.spectrum_plots["+"]]) == 1
    finally:
        again.close()
    session.remove_lc_peaks([pick["id"] for pick in session.lc_peaks(LCMS_ID)])
    assert viewer.shown_picks[viewer.uv_plot] == []


def test_the_ion_traces_and_the_mass_spectra_mark_every_compound_seen_there(viewer, session, app, monkeypatch):
    """The peaks of the LC-MS's mass data annotated as the NMR's are. Each compound marked over its UV
    peak is marked over its ion peak too, in each polarity it is seen in; a mass spectrum names the ions of every
    compound at the selection, not only of the structure selected in the bank."""
    def marked(mode):
        return [(round(minutes, 2), viewer.names[compound]) for minutes, _, compound, _ in viewer.ion_marks[mode]]
    acid, cinnamate = (viewer.marker_index[identifier(session, name)] for name in ("Cinnamic acid", "Methyl cinnamate"))
    assert marked("+") == [(1.35, "Benzaldehyde"), (2.0, "Methyl cinnamate"), (2.6, "Cinnamic acid"), (3.11, "DIPEA")]
    assert marked("-") == [(2.6, "Cinnamic acid")]          # its [M-H]-: no other compound is seen in negative mode
    words, spots = viewer._labels_given[viewer.ion_plots["-"]]
    assert [word["text"] for word in words] == ["Cinnamic acid"] and [spot["marker"] for spot in spots] == [acid]
    words, spots = viewer._labels_given[viewer.ion_plots["+"]]
    assert len(spots) == 4 and {word["text"] for word in words} <= set(viewer.names.values())
    viewer.select_time(2.0)                                 # nothing selected in the bank: the peak's compound is named
    app.processEvents()
    plus = viewer.spectrum_plots["+"]
    words, spots = viewer._labels_given[plus]
    assert [word["text"] for word in words][:2] == ["163.1 [M+H]+", "185.1 [M+Na]+"]
    assert [spot["marker"] for spot in spots] == [cinnamate, cinnamate]
    assert [brush.color().name() for brush in viewer.bars["+"][1].opts["brushes"]] == [theme.marker(cinnamate).line.lower()] * 2
    assert viewer.label_marks[plus].boundingRect().contains(QPointF(163.1, 1.))   # painted where the ions are
    # A compound's fragment is named by the neutral it lost, with its marker.
    row = viewer.peak
    component = dict(row["component"], fragments=[{"mz": 131.0, "loss": 32.1, "loss_formula": "CH3OH"}],
                     ions=[*row["component"]["ions"], {"mz": 131.0, "polarity": "+", "role": "fragment"}])
    monkeypatch.setitem(row, "component", component)
    assert ("−CH3OH", 131.0, identifier(session, "Methyl cinnamate")) in viewer._ion_names()["+"]
    monkeypatch.undo()
    viewer.select_time(2.6)
    app.processEvents()
    for mode, text in (("+", "149.1 [M+H]+"), ("-", "146.9 [M-H]-")):
        words, spots = viewer._labels_given[viewer.spectrum_plots[mode]]
        assert words[0]["text"] == text and spots[0]["marker"] == acid
    assert viewer.mz_numbered["-"] == [pytest.approx(146.9, abs=.1)]   # a pick on that ion stands over its words


def test_names_go_beside_their_marker_where_they_cover_nothing():
    """A name beside its marker on the right, on the left at the plot's right edge, a line lower when both sides are
    taken, and left out when nothing fits; boxes are (left, top, right, bottom) in pixels."""
    assert lc_viewer.beside((50, 50), 5, 40, (200, 100), []) == (1, 0, (59, 43, 99, 57))
    assert lc_viewer.beside((180, 50), 5, 40, (200, 100), [])[:2] == (-1, 0)
    taken = [(59, 43, 99, 57), (1, 43, 41, 57)]
    assert lc_viewer.beside((50, 50), 5, 40, (200, 100), taken) == (1, lc_viewer.LABEL_PX, (59, 57, 99, 71))
    assert lc_viewer.beside((50, 50), 5, 40, (200, 60), taken) is None
    assert lc_viewer.free((0, 0, 10, 10), [(10, 0, 20, 10)]) and not lc_viewer.free((0, 0, 11, 10), [(10, 0, 20, 10)])


def test_the_ion_traces_fold_to_a_line_and_stay_so_for_this_user(viewer, session, app):
    """The + and − ion traces can be folded away. A chevron in each ion plot's corner folds it to one line,
    which opens it again; the choice is kept for the user and every run opens so."""
    panel, plot = viewer.ion_panels["-"], viewer.ion_plots["-"]
    opened = viewer.traces.sizes()[2]
    assert not plot.isHidden() and panel.opener.isHidden() and plot.getAxis("bottom").labelText == "min"
    panel.fold.click()
    app.processEvents()
    assert plot.isHidden() and not panel.opener.isHidden() and viewer.traces.sizes()[2] <= panel.opener.sizeHint().height()
    assert viewer.ion_plots["+"].getAxis("bottom").labelText == "min" and plot.getAxis("bottom").labelText == ""
    assert lc_viewer._settings().value(lc_viewer.FOLD_KEY) == "-"
    again = LCViewer(session)
    again.resize(1400, 900)
    again.show()
    ready(app, again)
    try:
        assert again.ion_plots["-"].isHidden() and not again.ion_plots["+"].isHidden()
    finally:
        again.close()
    panel.opener.click()
    app.processEvents()
    assert not plot.isHidden() and panel.opener.isHidden() and viewer.traces.sizes()[2] == pytest.approx(opened, abs=2)
    assert lc_viewer._settings().value(lc_viewer.FOLD_KEY) == "" and plot.getAxis("bottom").labelText == "min"


def test_a_chromatogram_zooms_its_time_at_the_pointer_and_its_baseline_stays_at_the_bottom(app):
    """A chromatogram's baseline can slope, which makes a peak hard to zoom in on. On a chromatogram
    the wheel zooms the time about the pointer and the height fits what is shown, the lowest point at the bottom;
    Ctrl + wheel scales the height about that baseline; a pan keeps the baseline where it was on screen; a plot linked to
    its time fits its own height. The traces are not changed."""
    page = QWidget()
    layout = QVBoxLayout(page)
    time = np.linspace(0, 10, 5001)
    climbing = 20 * time + 50 * np.exp(-((time - 7) / .05) ** 2)   # a baseline rising 20 a minute, a peak at 7 min
    ions = 1e3 + 4e4 * np.exp(-((time - 3) / .05) ** 2) + 2e3 * np.exp(-((time - 7) / .05) ** 2)
    plot, linked = GesturePlotWidget(), GesturePlotWidget()
    for each, signal in ((plot, climbing), (linked, ions)):
        each.plot(time, signal)
        each.getViewBox().follows = True
        layout.addWidget(each)
    linked.setXLink(plot.getViewBox())
    page.resize(600, 600)
    page.show()
    app.processEvents()
    view = plot.getViewBox()
    view.setRange(xRange=(0, 10), yRange=(-8, 260), padding=0)
    view.reset_navigation()

    def wheel(minutes, steps, control=False):
        return SimpleNamespace(accept=lambda: None, delta=lambda: 120 * steps, pos=lambda: QPointF(*at(view, minutes, 100.)),
                               modifiers=lambda: Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.NoModifier)
    view.wheelEvent(wheel(7., 5))                               # the wheel: the time about the pointer
    factor = 1.2 ** -5
    low, high = 7 - 7 * factor, 7 + 3 * factor
    assert view.viewRange()[0] == pytest.approx([low, high], abs=.01)
    reach = 190. - 20 * low                                      # the peak's top less the baseline at the left edge
    assert view.viewRange()[1] == pytest.approx([20 * low - .03 * reach, 190. + .1 * reach], rel=.01)
    assert linked.getViewBox().viewRange()[1][1] == pytest.approx(3e3 + .1 * 2e3, rel=.05)   # its own peak at 7 min
    bottom, top = view.viewRange()[1]
    view.wheelEvent(wheel(7., -1, control=True))               # Ctrl + wheel: the height, about the baseline shown
    base = float(climbing[(time >= view.viewRange()[0][0]) & (time <= view.viewRange()[0][1])].min())
    assert view.viewRange()[1] == pytest.approx([base + (bottom - base) * 1.2, base + (top - base) * 1.2], rel=1e-3)
    bottom, top = view.viewRange()[1]
    view.set_tool("pan")
    width = view.boundingRect().width()
    view.mouseDragEvent(drag((width / 2, 50), (width / 4, 50)))  # a pan across, a quarter of the window later
    later = (high - low) / 4
    assert view.viewRange()[0] == pytest.approx([low + later, high + later], abs=.01)
    assert view.viewRange()[1] == pytest.approx([bottom + 20 * later, top + 20 * later], rel=1e-3)   # the baseline climbed
    QTest.keyClick(plot, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)   # the view before, as it was
    assert view.viewRange()[1] == pytest.approx([bottom, top], rel=1e-6)
    view.set_tool("zoom")
    view.mouseDragEvent(drag(at(view, 2.9, 0.), at(view, 3.1, 0.)))   # a drag zooms to the span; the height fits it too
    assert view.viewRange()[1][0] == pytest.approx(20 * 2.9 - .03 * 4, abs=.5)
    assert linked.getViewBox().viewRange()[1][1] == pytest.approx(4.1e4 + .1 * 4e4, rel=.05)
    assert np.array_equal(plot.listDataItems()[0].yData, climbing)   # only the view moved
    page.close()
