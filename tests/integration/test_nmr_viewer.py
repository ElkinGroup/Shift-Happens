"""The workbench's NMR viewer on made-up spectra: traces and stacking, the mouse, selection and highlighting, tools, maps."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QAbstractAnimation, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeySequence, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox
from rdkit import Chem

from reactionnmr.ui import theme
from reactionnmr.ui.theme import COLORS, apply_theme, marker
from reactionnmr.ui.workbench.nmr_plot import INK, LEVEL_STEP, Marks, peaks_between, word_length
from reactionnmr.ui.workbench.nmr_viewer import AS_FILED, MOST, NMRViewer, atoms_text, marker_number
from reactionnmr.ui.workbench import consult_widgets, timepoint_bar
from reactionnmr.ui.workbench.timepoint_bar import SPECTRUM_MIME
from reactionnmr.ui.workbench.session import Session

MHZ = 400.
J = 7. / MHZ   # a doublet 7 Hz apart, in ppm


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)   # the buttons' real sizes
    return app


def line(x, centre, height, width=.002):
    return height * np.exp(-((x - centre) / width) ** 2)


class Made:
    """An experiment with two timepoints, a 64k-point 1H spectrum in each, an edited HSQC and two listed compounds."""

    def __init__(self, app, folder):
        self.app = app
        self.session = session = Session(folder / "made.rnmr")
        x = np.linspace(12, -1, 65536)   # as instruments store it: high ppm first
        proton = {"isotope": "1H", "frequency_mhz": MHZ, "reference_convention": "TMS"}
        add = session.controller.add_experiment
        crude = line(x, 7.26, 1.) + line(x, 2.1 + J / 2, 3.) + line(x, 2.1 - J / 2, 3.) + line(x, 1.2, 2.) - line(x, 9.5, .5)
        self.crude = add({"kind": "1H", "name": "Crude 1H", "solvent": "CDCl3", "axes": [dict(proton, values=x)], "data": crude})["id"]
        h, c = np.linspace(8, 0, 512), np.linspace(160, 0, 256)
        cross = np.exp(-((h[None, :] - 3.6) / .03) ** 2 - ((c[:, None] - 50.) / .8) ** 2) \
            - np.exp(-((h[None, :] - 1.2) / .03) ** 2 - ((c[:, None] - 20.) / .8) ** 2)
        self.hsqc = add({"kind": "HSQC", "name": "Crude HSQC", "solvent": "CDCl3", "data": cross, "axes": [
            dict(proton, values=h), {"isotope": "13C", "values": c, "frequency_mhz": 100., "reference_convention": "TMS"}]})["id"]
        self.own = session.selected_timepoint()
        self.start = session.add_timepoint("Starting material", "starting material")
        self.before = add({"kind": "1H", "name": "Start 1H", "solvent": "CDCl3", "axes": [dict(proton, values=x)],
                           "data": line(x, 3.6, 1.) + line(x, 1.2, 4.), "sample_id": self.start}, allow_related=True)["id"]
        self.earlier_map = add({"kind": "HSQC", "name": "Start HSQC", "solvent": "CDCl3", "data": cross[::-1], "sample_id": self.start,
                                "axes": [dict(proton, values=h), {"isotope": "13C", "values": c, "frequency_mhz": 100.,
                                                                  "reference_convention": "TMS"}]}, allow_related=True)["id"]
        self.methanol = self.listed("CO", "Methanol", proton_ppm=3.6, carbon_ppm=50.)
        self.ethane = self.listed("CC", "Ethane", proton_ppm=1.2, carbon_ppm=20.)
        self.viewer = NMRViewer(session)
        self.viewer.resize(800, 600)   # the offscreen display is 800 wide, and a mouse event beyond it is lost
        self.viewer.show()
        self.view = self.viewer.canvas.view

    def listed(self, smiles, name, proton_ppm, carbon_ppm):
        """A compound with a prediction for its first carbon and that carbon's hydrogens."""
        candidate = self.session.add_structure(smiles, name)
        store = self.session.store
        molecule = store.get("molecule", store.get("candidate", candidate)["molecule_id"])
        expanded = Chem.AddHs(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))
        hydrogens = [a.GetIdx() for a in expanded.GetAtoms() if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetIdx() == 0]
        store.put("prediction", {"candidate_id": candidate, "molecule_id": molecule["id"], "status": "completed",
                                 "provider": "Made up", "bundle": {"accepted_solvent": "chloroform", "resonances": {
                                     "1H": [{"shift_ppm": proton_ppm, "atom_ids": [f"atom-0:generated-H-{i}" for i in hydrogens]}],
                                     "13C": [{"shift_ppm": carbon_ppm, "atom_ids": ["atom-0"]}]}}})
        return candidate

    def settle(self):
        """Wait until everything read on other threads has been drawn."""
        viewer, end = self.viewer, time.monotonic() + 30
        while time.monotonic() < end:
            self.app.processEvents()
            if not viewer.busy() and not any(timer.isActive() for timer in (viewer._marks_timer, viewer._clear_timer)):
                return
            time.sleep(.005)
        raise AssertionError("The viewer did not settle.")

    def show(self, experiment_id):
        self.session.select_spectrum(experiment_id)
        self.settle()

    def at(self, x, y):
        """Where a place of the spectrum is on the canvas, in pixels."""
        return self.viewer.canvas.mapFromScene(self.view.mapViewToScene(QPointF(x, y)))

    def drag(self, start, end, modifier=Qt.KeyboardModifier.NoModifier, button=Qt.MouseButton.LeftButton):
        widget = self.viewer.canvas.viewport()
        start, end = self.at(*start), self.at(*end)
        QTest.mousePress(widget, button, modifier, pos=start)
        for fraction in (.25, .5, .75, 1):
            time.sleep(.012)   # pyqtgraph drops mouse moves that come faster than a hundred a second
            point = QPointF(start) + (QPointF(end) - QPointF(start)) * fraction
            QApplication.sendEvent(widget, QMouseEvent(QEvent.Type.MouseMove, point, widget.mapToGlobal(point.toPoint()),
                                                       Qt.MouseButton.NoButton, button, modifier))
        QTest.mouseRelease(widget, button, modifier, pos=end)
        self.settle()

    def click(self, x, y):
        """A real click; the scene tells a click from the start of a double-click only after its waiting time."""
        QTest.mouseClick(self.viewer.canvas.viewport(), Qt.MouseButton.LeftButton, pos=self.at(x, y))
        self.settle()

    def wheel(self, x, y, modifier=Qt.KeyboardModifier.NoModifier):
        widget, point = self.viewer.canvas.viewport(), self.at(x, y)
        QApplication.sendEvent(widget, QWheelEvent(QPointF(point), widget.mapToGlobal(point), QPoint(), QPoint(0, 120),
                                                   Qt.MouseButton.NoButton, modifier, Qt.ScrollPhase.NoScrollPhase, False))
        self.settle()

    def marks(self, kind):
        return [mark for mark in self.viewer.marks if mark["kind"] == kind]

    def suggest(self, monkeypatch, experiment_id, peak, candidate_id, atom_ids):
        """Have the session report an assignment made by the app, as it does after an analysis (those are not stored)."""
        stored = self.session.assignments
        row = {"id": f"app-{candidate_id}-{atom_ids}-{peak['ppm']}", "experiment_id": experiment_id, "peak": peak,
               "candidate_id": candidate_id, "atom_ids": atom_ids, "by": "app"}
        monkeypatch.setattr(self.session, "assignments", lambda experiment_id=None, candidate_id=None: stored(
            experiment_id, candidate_id) + [row] * (experiment_id in (None, row["experiment_id"])))
        self.session.changed.emit("assignments")
        self.settle()

    def drawn(self):
        """The item that paints the markers and words on the spectrum."""
        return next(item for item in self.viewer._mark_items if isinstance(item, Marks))


@pytest.fixture
def made(app, tmp_path):
    made = Made(app, tmp_path)
    yield made
    made.settle()
    made.viewer.close()
    made.session.close()


def heights(curve):
    """A 1D trace's points as drawn: its intensities, placed and scaled by the curve's transform."""
    placing = curve.transform()
    return curve.yData * placing.m22() + placing.dy()


def heard(signal):
    calls = []
    signal.connect(lambda *args: calls.append(args))
    return calls


def test_the_selected_spectrum_is_drawn_whole_and_another_kind_of_run_leaves_it_alone(made):
    viewer = made.viewer
    assert viewer.traces == [] and viewer.caption.text() == "Add a spectrum to see it here."
    made.show(made.crude)
    (trace,) = viewer.traces
    assert trace.id == viewer.active_id == made.crude and trace.color == INK and trace.name == "Crude 1H"
    assert trace.x.size == 65536 and trace.x[0] < trace.x[-1] and trace.frequencies == [MHZ]
    assert viewer.caption.text() == "Crude 1H" and viewer.canvas.dimension == 1
    assert viewer.width() == 800 and viewer.minimumSizeHint().width() <= 800   # fits beside the bank on a laptop; a long name does not widen it
    row = [*viewer.spectrum_buttons.values(), *viewer.tool_buttons.values(), viewer.back_button,
           viewer.forward_button, viewer.predicted_button]
    lowest = max(button.mapTo(viewer, button.rect().bottomLeft()).y() for button in row)
    assert viewer.canvas.y() <= lowest + 8                   # nothing but the tools above the plot, and nothing under it
    assert viewer.canvas.geometry().bottom() == viewer.height() - 1
    np.testing.assert_allclose(made.view.viewRange()[0], [-1, 12], atol=.001)
    assert made.view.xInverted() and viewer.superimpose_button.isHidden()
    curve = viewer._curves[made.crude][0]
    assert abs(heights(curve).max() - 1.) < 1e-9 and abs(heights(curve).min() + .5 / 3) < .01   # its tallest line is one unit
    low, high = made.view.viewRange()[1]
    assert low < -.5 / 3 and high > 1                        # the negative line and the tallest one are both inside

    made.session.select_spectrum("no such run")              # an LC-MS run or an unknown id belongs to another viewer
    made.settle()
    assert viewer.active_id == made.crude
    made.session.select_spectrum("")
    assert viewer.traces == [] and viewer.caption.text() == "Add a spectrum to see it here."


def test_a_long_spectrum_is_drawn_with_about_as_many_points_as_the_plot_has_pixels(made):
    # pyqtgraph's addItem gives a curve the plot's downsampling and clipping; set on the curve before, they were lost
    # and all 65,536 points were stroked on every frame of a zoom or pan.
    made.show(made.crude)
    item = made.viewer._curves[made.crude][0]
    assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak" and item.opts["clipToView"]
    made.settle()
    assert item.curve.xData.size < 65536 / 4
    made.view.setXRange(3, 4, padding=0)
    made.settle()
    shown = item.curve.xData
    assert shown.size < 65536 / 4 and shown.min() > 2.9 and shown.max() < 4.1   # only what is in view


def test_shown_timepoints_are_stacked_or_superimposed_with_one_active_trace(made):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    made.view.setXRange(1, 4, padding=0)
    session.show_timepoints([made.start, made.own])
    made.settle()
    assert [(trace.name, trace.id) for trace in viewer.traces] == [("Starting material", made.before), ("Reaction mixture", made.crude)]
    assert viewer.active_id == made.crude and len({trace.color for trace in viewer.traces}) == 2
    np.testing.assert_allclose(made.view.viewRange()[0], [1, 4])                  # stacking keeps the ppm window
    lower, upper = (heights(viewer._curves[trace.id][0]) for trace in viewer.traces)
    assert abs(lower.max() - 1.) < 1e-9 and abs(np.median(upper) - 1.) < 1e-6      # baselines one unit apart
    assert made.view.viewRange()[1][1] > 2 and not viewer.superimpose_button.isHidden()

    made.click(3.0, .3)                                      # a click on the lower trace makes it the active one
    assert session.selected_spectrum() == viewer.active_id == made.before
    np.testing.assert_allclose(made.view.viewRange()[0], [1, 4])
    made.view.setXRange(1.0, 1.4, padding=0)
    made.wheel(1.3, .3)
    made.wheel(1.3, .3)                                      # its tallest line now reaches into the trace above
    peaks = heard(session.peak_selected)
    made.click(1.2, 1.3)                                     # a click inside that line still means the lower trace
    assert viewer.active_id == made.before and len(peaks) == 1 and abs(peaks[0][1]["ppm"] - 1.2) < .001
    made.view.setXRange(1, 4, padding=0)
    viewer._key("up")
    made.settle()
    assert viewer.active_id == made.crude
    viewer._key("up")                                        # there is none above
    assert session.selected_spectrum() == made.crude

    viewer.superimpose_button.setChecked(True)
    made.settle()
    assert all(abs(np.median(heights(viewer._curves[trace.id][0]))) < 1e-6 for trace in viewer.traces)
    assert made.view.viewRange()[1][1] < 1.5
    session.show_timepoints([made.own])
    made.settle()
    assert [trace.id for trace in viewer.traces] == [made.crude] and viewer.superimpose_button.isHidden()


def test_the_mouse_zooms_scales_and_fits_as_in_mestrenova(made):
    viewer, view = made.viewer, made.view
    made.show(made.crude)
    whole = view.viewRange()
    made.drag((8, .5), (6, .2))
    np.testing.assert_allclose(view.viewRange()[0], [6, 8], atol=.03)
    np.testing.assert_allclose(view.viewRange()[1], whole[1])                     # a drag zooms the ppm axis only
    assert viewer.back_button.isEnabled() and not viewer.forward_button.isEnabled()
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    np.testing.assert_allclose(view.viewRange(), whole)
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    zoomed = view.viewRange()
    np.testing.assert_allclose(zoomed[0], [6, 8], atol=.03)

    made.wheel(7, .5)                                        # the wheel raises the lines; baseline and window stay
    curve = viewer._curves[made.crude][0]
    assert abs(viewer.gain - 1.2) < 1e-9 and abs(heights(curve).max() - 1.2) < 1e-9 and abs(np.median(heights(curve))) < 1e-9
    np.testing.assert_allclose(view.viewRange(), zoomed)
    made.wheel(7, .5, Qt.KeyboardModifier.ShiftModifier)     # with Shift only the active trace
    assert abs(viewer.gain - 1.2) < 1e-9 and abs(heights(curve).max() - 1.44) < 1e-9
    made.wheel(7, .5, Qt.KeyboardModifier.ControlModifier)   # with Ctrl the ppm window about the pointer
    np.testing.assert_allclose(view.viewRange()[0], [7 - 1 / 1.2, 7 + 1 / 1.2], atol=.03)

    viewer._moved(view.mapViewToScene(QPointF(7.125, .5)))   # the pointer's shift is read where the cross-hair meets the axis
    assert viewer._cross[0].label.toPlainText() == "7.125" and abs(viewer._cross[0].value() - 7.125) < 1e-9 and viewer._cross[0].isVisible()
    viewer._moved(view.mapViewToScene(QPointF(99., .5)))   # outside the plot the cross-hair goes
    assert not viewer._cross[0].isVisible() and "Drag to zoom." in viewer.tool_buttons["zoom"].toolTip()

    QTest.keyClick(viewer.canvas, Qt.Key.Key_Z)              # zoom again: now the height
    assert view.zoom_mode == 1 and viewer.tool_buttons["zoom"].text() == "Zoom height"
    QTest.keyClick(viewer.canvas, Qt.Key.Key_M)
    assert view.tool == "measure" and viewer.tool_buttons["measure"].isChecked() and "distance" in viewer.tool_buttons["measure"].toolTip()
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Escape)
    assert view.tool == "zoom" and view.zoom_mode == 0 and viewer.tool_buttons["zoom"].isChecked()

    QTest.keyClick(viewer.canvas, Qt.Key.Key_F)              # fit: everything, at the first height
    made.settle()
    np.testing.assert_allclose(view.viewRange(), whole)
    assert viewer.gain == 1. and abs(heights(curve).max() - 1.) < 1e-9

    made.drag((8, .5), (6, .2))                              # the same kind of spectrum keeps the window
    window = view.viewRange()[0]
    QTest.keyClick(viewer.canvas, Qt.Key.Key_P)              # a tool chosen here is not left on the next spectrum
    assert view.tool == "pan"
    made.show(made.before)
    np.testing.assert_allclose(view.viewRange()[0], window)
    assert view.tool == "zoom" and view.zoom_mode == 0 and viewer.tool_buttons["zoom"].isChecked()
    height = view.viewRange()[1]
    made.drag((7.5, .5), (6.5, .2))                          # so a drag zooms to the ppm it spans
    np.testing.assert_allclose(view.viewRange()[0], [6.5, 7.5], atol=.03)
    np.testing.assert_allclose(view.viewRange()[1], height)
    view.setRange(xRange=window, padding=0)
    made.show(made.hsqc)                                     # another kind opens on its own, and the first is remembered
    assert viewer.canvas.dimension == 2
    made.show(made.crude)
    np.testing.assert_allclose(view.viewRange()[0], window)


def test_a_peak_carries_its_compounds_marker_and_a_click_selects_it(made, monkeypatch):
    assert not made.viewer.predicted_button.isChecked()   # predicted signals are off until asked for
    made.viewer.predicted_button.setChecked(True)
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    top = float(viewer.traces[0].x[np.argmax(line(viewer.traces[0].x, 1.2, 1.))])
    mine = session.assign(made.crude, {"ppm": top, "ppm2": None}, made.ethane, [0, 1])
    made.suggest(monkeypatch, made.crude, {"ppm": 7.26, "ppm2": None}, made.methanol, [0])
    assert sorted((mark["text"], mark["by"], mark["state"]) for mark in made.marks("assignment")) == [
        ("1", "app", "own"), ("1, 2", "chemist", "own")]                           # atom numbers, never names
    by = {mark["by"]: mark for mark in made.marks("assignment")}
    ethane, methanol = viewer._markers[made.ethane], viewer._markers[made.methanol]
    assert methanol != ethane                                 # the session numbers the compounds
    chemist, suggested = viewer._glyph(by["chemist"]), viewer._glyph(by["app"])
    assert (chemist["marker"], chemist["number"], chemist["ring"]) == (ethane, "1+", True)       # ringed: the chemist's own
    assert (suggested["marker"], suggested["number"], suggested["ring"]) == (methanol, "1", False)   # plain: the app's
    assert chemist["leader"] == marker(ethane).line and chemist["size"] == suggested["size"] == 16
    assert viewer.tip_text(by["chemist"]) == "Ethane, atoms 1, 2: 1.20 ppm, assigned by you"
    assert viewer.tip_text(by["app"]) == "Methanol, atom 1: 7.26 ppm, matched by the app"

    x, y, *_ = by["app"]["at"][0]                             # the pointer on a marker names its compound
    viewer._moved(made.view.mapViewToScene(QPointF(x, y)))
    assert viewer._tip == "Methanol, atom 1: 7.26 ppm, matched by the app"          # in a tooltip beside the pointer
    viewer._moved(made.view.mapViewToScene(QPointF(5., .5)))
    assert viewer._tip == ""
    peaks = heard(session.peak_selected)
    made.click(x, y)                                         # a click on a marker means its peak, and says whose it is
    app_row = {"id": f"app-{made.methanol}-[0]-7.26", "candidate_id": made.methanol, "atom_ids": [0], "by": "app"}
    assert peaks == [(made.crude, {"ppm": 7.26, "ppm2": None, "assigned": [app_row]})]

    made.view.setXRange(1.0, 1.4, padding=0)
    made.click(1.2 + .004, .3)                               # on the flank of a line, well below its top
    chosen = {"ppm": top, "ppm2": None, "assigned": [{"id": mine, "candidate_id": made.ethane, "atom_ids": [0, 1], "by": "chemist"}]}
    assert peaks[-1] == (made.crude, chosen)
    assert viewer.selected == (made.crude, chosen) and made.marks("selected")[0]["text"] == "1.20"
    ring = next(spot for spot in made.drawn().spots if spot.get("symbol") == "circle")
    assert ring["color"] == COLORS["brand_deep"]             # the theme's colour for what is selected


    def band():
        return next(item for item in viewer._mark_items if isinstance(item, pg.LinearRegionItem))

    monkeypatch.setattr(theme, "system_animations_off", lambda: False)   # whatever this machine's own setting
    session.select_peak(made.crude, {"ppm": 7.26, "ppm2": None})   # a newly selected peak's band comes in over PRESS_MS
    assert viewer._motion.targetObject() is band() and viewer._motion.state() == QAbstractAnimation.State.Running
    assert band().opacity() < 1.
    made.settle()
    end = time.monotonic() + 2   # until the fade has run its course (not a fixed wait: drawing got faster than it)
    while viewer._motion.state() == QAbstractAnimation.State.Running and time.monotonic() < end:
        made.app.processEvents()
        time.sleep(.01)
    assert band().opacity() == 1.
    viewer._wheeled(1.2, False)                              # drawn again for another height: no second fade
    made.settle()
    assert band().opacity() == 1. and viewer._motion.state() != QAbstractAnimation.State.Running
    theme.set_reduced_motion(True)                           # with motion off it is there at once
    try:
        session.select_peak(made.crude, chosen)
        assert band().opacity() == 1.
    finally:
        theme.set_reduced_motion(False)
    made.settle()
    session.highlight_atoms(made.ethane, [1])                # the bank's answer: the atoms this peak is assigned to
    (lit,) = [mark for mark in made.marks("assignment") if mark["candidate_id"] == made.ethane]
    assert lit["state"] == "lit" and viewer._glyph(lit)["size"] == viewer._glyph(dict(lit, state="own"))["size"] + 4   # larger
    QTest.mouseClick(viewer.canvas.viewport(), Qt.MouseButton.LeftButton, pos=made.at(1.3, .3))   # empty baseline, and
    made.view.fit()                                          # the second half of a double-click: everything is shown
    made.settle()
    assert peaks[-1] == (made.crude, chosen) and viewer.selected == (made.crude, chosen)   # and the selection stays
    made.view.setXRange(1.0, 1.4, padding=0)
    made.click(1.3, .3)                                      # empty baseline: no peak is selected any more
    assert peaks[-1] == (made.crude, {}) and viewer.selected is None and made.marks("selected") == []

    made.view.fit()
    session.assign(made.crude, {"ppm": 7.26, "ppm2": None}, made.ethane, [1])    # a second compound on the same peak
    session.set_shown(made.methanol, False)                  # a compound whose markers are not drawn is still found
    made.settle()
    assert {mark["candidate_id"] for mark in made.marks("assignment")} == {made.ethane}
    made.click(7.26, .2)
    assert peaks[-1][1]["ppm"] == 7.26
    assert sorted((row["candidate_id"], row["by"]) for row in peaks[-1][1]["assigned"]) == sorted(
        [(made.methanol, "app"), (made.ethane, "chemist")])
    session.set_shown(made.methanol, True)
    session.unassign(next(row["id"] for row in peaks[-1][1]["assigned"] if row["by"] == "chemist"))
    made.settle()
    made.click(4.5, .3)                                      # a peak nobody is assigned to: selected, with no structure
    made.click(2.1 + J / 2, .2)
    assert abs(peaks[-1][1]["ppm"] - (2.1 + J / 2)) < .001 and peaks[-1][1]["assigned"] == []
    assert peaks[-2] == (made.crude, {})

    session.select_structure(made.methanol)                  # the other compounds' markers step back
    session.highlight_atoms(made.methanol, [0])
    marks = {mark["candidate_id"]: mark for mark in made.marks("assignment")}
    assert {key: mark["state"] for key, mark in marks.items()} == {made.methanol: "lit", made.ethane: "other"}
    assert viewer._glyph(marks[made.ethane])["opacity"] == .4 and viewer._glyph(marks[made.methanol])["opacity"] == 1.
    session.highlight_atoms(made.methanol, [])
    assert {mark["candidate_id"]: mark["state"] for mark in made.marks("assignment")}[made.methanol] == "own"
    (predicted,) = made.marks("predicted")                   # the selected compound's predicted shift, and only its
    assert predicted["peak"] == {"ppm": 3.6, "ppm2": None} and predicted["text"] == "1" and predicted["state"] == "own"
    glyph = viewer._glyph(predicted)
    assert glyph["marker"] == methanol and glyph["size"] < 16 and "number" not in glyph   # the marker alone, small
    assert viewer.tip_text(predicted) == "Methanol, atom 1: predicted at 3.60 ppm"
    viewer.predicted_button.setChecked(False)
    assert made.marks("predicted") == []
    session.unassign(mine)
    made.settle()
    assert [mark["candidate_id"] for mark in made.marks("assignment")] == [made.methanol]


def test_markers_of_crowded_peaks_stand_in_a_stack_inside_the_plot(made, monkeypatch):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    trace = viewer.traces[0]
    tallest = float(trace.x[np.argmax(trace.data)])
    session.assign(made.crude, {"ppm": 7.26, "ppm2": None}, made.methanol, [0])     # a peak by itself
    for atom in range(8):                                    # eight matches on the line that reaches the top of the plot
        made.suggest(monkeypatch, made.crude, {"ppm": tallest, "ppm2": None}, made.ethane if atom % 2 else made.methanol, [atom])
    session.assign(made.crude, {"ppm": tallest, "ppm2": None}, made.ethane, [1])    # and the chemist's own
    made.settle()
    drawn = made.drawn()
    py, top = made.view.viewPixelSize()[1], made.view.viewRange()[1][1]
    alone = next(spot for spot in drawn.spots if "number" in spot and abs(spot["x"] - 7.26) < .01)
    assert abs(alone["y"] - (viewer._height(trace, 7.26) + 20 * py)) < 1e-9          # with room: 20 pixels above its peak
    stack = sorted((spot for spot in drawn.spots if "number" in spot and abs(spot["x"] - tallest) < .01), key=lambda spot: spot["y"])
    assert len(stack) == MOST and len({spot["x"] for spot in stack}) == 1          # one column, no more than six
    assert stack[0]["ring"] and not any(spot["ring"] for spot in stack[1:])         # the chemist's own stands lowest
    gaps = np.diff([spot["y"] for spot in stack]) / py
    assert (gaps >= 16).all() and (gaps <= 26).all()                                # one above the other, not overlapping
    assert all(spot["y"] + spot["size"] / 2 * py <= top for spot in drawn.spots)    # all of it under the top of the plot
    (more,) = [word for word in drawn.words if word["text"].startswith("+")]
    assert more["text"] == "+3" and more["y"] > stack[-1]["y"] and more["y"] + word_length(more) * py <= top
    hidden = [mark for mark in made.marks("assignment") if "at" not in mark]
    assert len(hidden) == 3 and all(mark["by"] == "app" for mark in hidden)         # counted, and drawn when zoomed apart


def test_a_marker_holds_one_atom_number_and_says_when_there_are_more():
    assert atoms_text([0, 2, 1]) == "1, 2, 3" and atoms_text(["atom-7", 2]) == "3, 8"   # in words, for the hover line
    assert marker_number([4]) == "5" and marker_number([6, 2]) == "3+" and marker_number([12, 11]) == "12+"
    assert marker_number([120, 99]) == "100"                  # a marker holds three characters


def test_only_shown_compounds_and_the_selected_one_are_marked(made, monkeypatch):
    made.viewer.predicted_button.setChecked(True)
    session = made.session
    made.show(made.crude)
    made.suggest(monkeypatch, made.crude, {"ppm": 7.26, "ppm2": None}, made.methanol, [0])
    session.assign(made.crude, {"ppm": 1.2, "ppm2": None}, made.methanol, [0])
    session.assign(made.crude, {"ppm": 2.1 + J / 2, "ppm2": None}, made.ethane, [0])
    made.settle()

    def marked(kind):
        return {mark["candidate_id"] for mark in made.marks(kind)}

    assert marked("assignment") == {made.methanol, made.ethane}          # before an analysis the session shows every compound
    assert marked("predicted") == set()                      # where peaks are assigned, predictions wait for a selection
    session.set_shown(made.methanol, False)                  # the bank's tick is taken off methanol
    made.settle()
    assert marked("assignment") == {made.ethane}             # its own assignment goes too
    session.select_structure(made.methanol)                  # the selected compound is drawn whatever its tick
    assert marked("assignment") == {made.methanol, made.ethane} and marked("predicted") == {made.methanol}
    assert {mark["by"] for mark in made.marks("assignment") if mark["candidate_id"] == made.methanol} == {"app", "chemist"}
    session.select_structure("")
    assert marked("assignment") == {made.ethane}
    made.show(made.hsqc)                                     # a map with nothing assigned: the shown compounds' predictions
    assert marked("assignment") == set() and marked("predicted") == {made.ethane}
    made.show(made.crude)
    session.set_shown(made.methanol, True)
    made.settle()
    assert marked("assignment") == {made.methanol, made.ethane}


def test_predicted_cosy_cross_peaks_are_drawn_on_both_sides_of_the_diagonal(made):
    made.viewer.predicted_button.setChecked(True)
    viewer, session = made.viewer, made.session
    h = np.linspace(8, 0, 256)

    def spot(across, down):
        return np.exp(-((h[None, :] - across) / .04) ** 2 - ((h[:, None] - down) / .04) ** 2)

    proton = {"isotope": "1H", "frequency_mhz": MHZ, "reference_convention": "TMS"}
    cosy = session.controller.add_experiment({
        "kind": "COSY", "name": "Crude COSY", "solvent": "CDCl3", "data": spot(3.7, 1.2) + spot(1.2, 3.7) + spot(3.7, 3.7) + spot(1.2, 1.2),
        "axes": [dict(proton, values=h), dict(proton, values=h)]})["id"]
    ethanol = session.add_structure("CCO", "Ethanol")        # CH3 at 1.2 ppm next to CH2 at 3.7 ppm
    store = session.store
    molecule = store.get("molecule", store.get("candidate", ethanol)["molecule_id"])
    expanded = Chem.AddHs(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))
    rows = [{"shift_ppm": ppm, "atom_ids": [f"atom-{carbon}:generated-H-{atom.GetIdx()}" for atom in expanded.GetAtoms()
                                            if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() == carbon]}
            for carbon, ppm in ((0, 1.2), (1, 3.7))]
    store.put("prediction", {"candidate_id": ethanol, "molecule_id": molecule["id"], "status": "completed", "provider": "Made up",
                             "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": rows}}})
    session._changed("spectra", "structures")
    made.show(cosy)
    assert viewer.canvas.dimension == 2
    (mark,) = [mark for mark in made.marks("predicted") if mark["candidate_id"] == ethanol]
    assert mark["peak"] == {"ppm": 3.7, "ppm2": 1.2} and mark["state"] == "shown"   # nothing is assigned on a COSY map, so
    assert {mark["candidate_id"] for mark in made.marks("predicted")} == {ethanol}   # the shown compounds' cross-peaks are drawn
    drawn = [(spot["x"], spot["y"]) for spot in made.drawn().spots if spot.get("marker") == viewer._markers[ethanol]]
    assert sorted(drawn) == [(1.2, 3.7), (3.7, 1.2)]         # the compound's marker on both sides of the diagonal
    assert viewer.tip_text(mark) == "Ethanol, atoms 1, 2: predicted at 3.70, 1.20 ppm"
    viewer._moved(made.view.mapViewToScene(QPointF(1.2, 3.7)))                    # either one names the compound
    assert viewer._tip == "Ethanol, atoms 1, 2: predicted at 3.70, 1.20 ppm"
    session.select_structure(ethanol)                        # selected: its cross-peaks alone
    assert [(mark["candidate_id"], mark["state"]) for mark in made.marks("predicted")] == [(ethanol, "own")]
    viewer.predicted_button.setChecked(False)
    assert made.marks("predicted") == []


def test_assignments_on_one_cross_peak_stand_side_by_side(made, monkeypatch):
    made.show(made.hsqc)
    QTest.keyClick(made.viewer.canvas, Qt.Key.Key_F)
    made.suggest(monkeypatch, made.hsqc, {"ppm": 1.2, "ppm2": 20.}, made.ethane, [0])    # a cross-peak with one assignment
    made.suggest(monkeypatch, made.hsqc, {"ppm": 3.6, "ppm2": 50.}, made.methanol, [0])  # and one that three share
    made.suggest(monkeypatch, made.hsqc, {"ppm": 3.6, "ppm2": 50.}, made.ethane, [0])
    made.suggest(monkeypatch, made.hsqc, {"ppm": 3.6, "ppm2": 50.}, made.ethane, [1])
    spots = [spot for spot in made.drawn().spots if "number" in spot]   # assignments; a prediction's marker has no number
    alone = [spot for spot in spots if spot["x"] == 1.2]
    assert [(spot["shift"], spot["number"], spot["size"]) for spot in alone] == [((13, -13), "1", 16)]         # off the peak, numbered
    shared = sorted((spot for spot in spots if spot["x"] == 3.6), key=lambda spot: spot["shift"][0])
    assert [spot["shift"] for spot in shared] == [(-10., -10), (0., -10), (10., -10)]                          # small, in a row above it
    assert all(spot["size"] == 9 and spot["number"] == "" for spot in shared)
    marks = [mark for mark in made.marks("assignment") if mark["peak"]["ppm"] == 3.6]
    assert sorted(mark["at"][0][2] for mark in marks) == [-10., 0., 10.]                                      # each can be hovered
    made.view.setRange(xRange=(3.5, 3.7), yRange=(48, 52), padding=0)                                          # zoomed in they stay a group,
    made.settle()
    assert sum(spot["size"] == 9 for spot in made.drawn().spots if "number" in spot) == 3                      # sharing one cross-peak


def test_every_spectrum_of_the_timepoint_has_a_chip_that_shows_it(made):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    chips = viewer.spectrum_buttons
    assert list(chips) == [made.crude, made.hsqc] and [chip.text() for chip in chips.values()] == ["¹H", "HSQC"]
    assert chips[made.crude].isChecked() and not chips[made.hsqc].isChecked()
    assert chips[made.hsqc].toolTip().startswith("Crude HSQC · CDCl3\n") and not chips[made.hsqc].isHidden()
    row = [*chips.values(), viewer.tool_buttons["zoom"]]      # first in the row of tools
    centres = [chip.geometry().center().y() for chip in row]
    assert max(centres) - min(centres) <= 1 and chips[made.hsqc].x() < viewer.tool_buttons["zoom"].x()
    carried = chips[made.hsqc].mime()                        # a drag onto another timepoint carries the bar's own type
    assert carried.formats() == [SPECTRUM_MIME] and bytes(carried.data(SPECTRUM_MIME)).decode("utf-8") == made.hsqc
    chips[made.hsqc].click()
    made.settle()
    assert session.selected_spectrum() == made.hsqc and viewer.canvas.dimension == 2
    assert chips[made.hsqc].isChecked() and not chips[made.crude].isChecked()

    session.select_timepoint(made.start)                     # another timepoint: its own spectra
    made.settle()
    assert list(viewer.spectrum_buttons) == [made.before, made.earlier_map]
    assert viewer.spectrum_buttons[viewer.active_id].isChecked()
    x = np.linspace(12, -1, 4096)
    session.controller.add_experiment({"kind": "1H", "name": "Start 1H again", "solvent": "CDCl3", "data": line(x, 2., 1., .01),
                                       "axes": [{"isotope": "1H", "values": x, "frequency_mhz": MHZ, "reference_convention": "TMS"}],
                                       "sample_id": made.start}, allow_related=True)
    session.changed.emit("spectra")
    made.settle()
    assert [chip.text() for chip in viewer.spectrum_buttons.values()] == ["¹H", "¹H 2", "HSQC"]   # two of a kind are numbered


def test_a_31p_spectrum_has_its_own_chip_and_axis(made):
    x = np.linspace(80, -160, 32768)
    phosphorus = made.session.controller.add_experiment({
        "kind": "31P", "name": "Crude 31P", "solvent": "CDCl3", "data": line(x, 29.1, 1., .02) + line(x, -5.4, .5, .02),
        "axes": [{"isotope": "31P", "values": x, "frequency_mhz": 162., "reference_convention": "H3PO4"}]})["id"]
    made.session.changed.emit("spectra")
    made.settle()
    chips = made.viewer.spectrum_buttons
    assert list(chips) == [made.crude, phosphorus, made.hsqc] and chips[phosphorus].text() == "³¹P"   # after 1H, before the maps
    chips[phosphorus].click()
    made.settle()
    assert made.viewer.active_id == phosphorus and made.viewer.canvas.dimension == 1
    assert made.viewer.canvas.plot.getAxis("bottom").labelText == "³¹P (ppm)"
    np.testing.assert_allclose(made.view.viewRange()[0], [-160, 80], atol=.01)


def test_a_right_click_on_a_chip_removes_its_spectrum_after_one_question(made, monkeypatch):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    chip = viewer.spectrum_buttons[made.crude]
    assert [action.text() for action in chip.menu.actions()] == ["Remove this spectrum…"]
    asked = []
    monkeypatch.setattr(timepoint_bar, "confirm_remove_spectrum", lambda parent, label: asked.append(label) or False)
    chip.menu.actions()[0].trigger()                         # Cancel: nothing goes
    assert asked == ["¹H · Crude 1H"] and made.crude in {item["id"] for item in session.experiments()}
    monkeypatch.setattr(timepoint_bar, "confirm_remove_spectrum", lambda parent, label: True)
    chip.menu.actions()[0].trigger()                         # Remove: it goes, and the session's neighbour is shown
    made.settle()
    assert made.crude not in {item["id"] for item in session.experiments()}
    assert viewer.active_id == session.selected_spectrum() == made.hsqc and list(viewer.spectrum_buttons) == [made.hsqc]
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, words: warned.append(words))
    viewer.spectrum_buttons[made.hsqc].menu.actions()[0].trigger()   # the reaction timepoint's only spectrum: refused
    assert warned and warned[0].startswith("This is the reaction timepoint's only spectrum")
    assert made.hsqc in {item["id"] for item in session.experiments()}


def test_a_narrow_viewer_wraps_its_buttons_and_cuts_none_of_its_own_words(made):
    from reactionnmr.ui.workbench.window import clipped_text   # the frame's check of every label and button
    viewer, session = made.viewer, made.session
    session.show_timepoints([made.own, made.start])
    made.show(made.crude)
    assert viewer.width() == 800 and clipped_text(viewer) == []
    viewer.resize(viewer.minimumSizeHint().width(), 600)     # as narrow as it lets a window make it
    made.settle()
    assert clipped_text(viewer) == []
    buttons = [*viewer.spectrum_buttons.values(), *viewer.tool_buttons.values(), viewer.back_button,
               viewer.forward_button, viewer.superimpose_button, viewer.predicted_button, viewer.solvent_button]
    assert viewer.width() < 800 and all(not button.isHidden() for button in buttons)
    assert len({button.y() for button in buttons[:-1]}) > 1  # the chips and tools in more than one row
    for button in buttons:                                   # each at its full size, inside the viewer
        assert button.width() >= button.sizeHint().width() and button.mapTo(viewer, button.rect().topRight()).x() < viewer.width()
    long = "A spectrum with a name far too long for the corner under the plot"
    viewer.caption.say(long)                                 # a name that cannot fit is whole in the tooltip
    assert viewer.caption.width() >= 80 and viewer.caption.toolTip() == viewer.caption.text() == long
    assert viewer.minimumSizeHint().width() == viewer.width()                # and it does not widen the viewer
    viewer.grab()                                            # painted: shortened with an ellipsis, not clipped


def test_a_dragged_region_is_selected_and_a_peak_chosen_elsewhere_is_brought_into_view(made):
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.crude)
    peaks = heard(session.peak_selected)
    view.setXRange(1.9, 2.3, padding=0)
    made.drag((2.15, .5), (2.05, .2), Qt.KeyboardModifier.ShiftModifier)          # Shift + drag selects instead of zooming
    np.testing.assert_allclose(view.viewRange()[0], [1.9, 2.3])
    (experiment_id, peak), = peaks
    assert experiment_id == made.crude and min(abs(peak["ppm"] - 2.1 - J / 2), abs(peak["ppm"] - 2.1 + J / 2)) < .0003
    np.testing.assert_allclose(peak["range"], [2.05, 2.15], atol=.003)
    assert made.marks("selected")[0]["peak"] == peak

    view.setXRange(6, 8, padding=0)
    view.remember()
    session.select_peak(made.crude, {"ppm": 1.2, "ppm2": None})                   # a signal chosen in a compound's details
    np.testing.assert_allclose(view.viewRange()[0], [.2, 2.2])                    # brought into view at the same width
    (band,) = [item for item in viewer._mark_items if isinstance(item, pg.LinearRegionItem)]
    low, high = band.getRegion()
    assert low < 1.2 < high and high - low < .1                                   # and marked by a band down the plot
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    np.testing.assert_allclose(view.viewRange()[0], [6, 8])                       # Back returns to the chemist's place
    view.setXRange(0, 9, padding=0)
    session.select_peak(made.crude, {"ppm": 7.26, "ppm2": None})                  # one that is in view already moves nothing
    np.testing.assert_allclose(view.viewRange()[0], [0, 9])
    session.select_peak("lcms", {"minutes": 2.5, "mz": None})                     # not a peak of a spectrum
    assert viewer.selected == (made.crude, {"ppm": 7.26, "ppm2": None})

    session.select_peak(made.hsqc, {"ppm": 3.6, "ppm2": 50.})                     # a signal of another spectrum: that one is shown
    made.settle()
    assert viewer.active_id == session.selected_spectrum() == made.hsqc and viewer.canvas.dimension == 2
    (x0, x1), (y0, y1) = view.viewRange()
    assert x0 < 3.6 < x1 and y0 < 50. < y1 and made.marks("selected")[0]["peak"] == {"ppm": 3.6, "ppm2": 50.}


def test_peaks_are_picked_integrated_and_measured(made):
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.crude)
    view.set_tool("pick")
    view.setXRange(1.0, 1.4, padding=0)
    made.click(1.2 - .004, .3)
    made.click(1.2 + .003, .3)                               # the same peak is not picked twice
    (picked,) = session.peaks(made.crude)
    assert abs(picked["peak"]["ppm"] - 1.2) < .0002 and made.marks("pick")[0]["text"] == "1.20"
    view.setXRange(1.9, 2.3, padding=0)
    made.drag((2.2, .5), (2.0, .2))                          # every peak top in a dragged region
    assert [round(item["peak"]["ppm"], 3) for item in session.peaks(made.crude)[1:]] == [round(2.1 - J / 2, 3), round(2.1 + J / 2, 3)]
    def hertz():
        return [float(re.search(r"= ([\d.]+) Hz", word["text"]).group(1)) for word in made.drawn().words if "Hz" in word["text"]]
    (apart,) = hertz()                                       # two picked peaks in the drag: their distance, as Measure reads it
    assert abs(apart - 7.) < .15
    view.setXRange(0.9, 2.4, padding=0)
    made.drag((2.3, .5), (1.0, .2))                          # three: one readout per neighboring pair, the J and the gap to 1.2
    found = sorted(hertz())
    assert len(session.peaks(made.crude)) == 3 and len(found) == 2 and abs(found[0] - 7.) < .15
    assert abs(found[1] - (2.1 - J / 2 - 1.2) * MHZ) < 1.
    view.setXRange(1.0, 1.4, padding=0)
    made.settle()
    (ask, _), (words, remove), (look, _) = viewer.menu_actions(1.2, .3)   # asking comes first
    assert words == "Remove picked peak" and ask == "Ask about this peak…" and look == "Look for a peak near 1.20 ppm"
    remove()
    made.settle()
    assert len(session.peaks(made.crude)) == 2

    view.set_tool("integrate")
    view.setXRange(0, 9, padding=0)
    made.drag((7.4, .5), (7.1, .2))
    made.drag((1.3, .5), (1.1, .2))
    assert viewer.integral_value(made.crude, 0) == 1. and abs(viewer.integral_value(made.crude, 1) - 2.) < .01
    offered = viewer.menu_actions(1.2, .5)
    assert [words for words, _ in offered] == ["Ask about this peak…", "Set to 1 H", "Set to 2 H", "Set to 3 H", "Set to…",
                                               "Remove integral", "Look for a peak near 1.20 ppm"]
    offered[3][1]()                                          # the line at 1.2 ppm is a methyl group
    assert abs(viewer.integral_value(made.crude, 0) - 1.5) < .01 and abs(viewer.integral_value(made.crude, 1) - 3.) < 1e-9
    offered[5][1]()
    assert len(viewer.integrals[made.crude]["regions"]) == 1
    (ask, asked), _ = offered = viewer.menu_actions(1.2, .5)   # the line under the pointer can be asked about
    assert [words for words, _ in offered] == ["Ask about this peak…", "Look for a peak near 1.20 ppm"]
    asked()
    dialog = consult_widgets.ask_about(session, made.crude, {"ppm": 1.2, "ppm2": None})   # the window already open
    assert [dialog.chosen[0]["experiment_id"], round(dialog.chosen[0]["signal"]["ppm"], 2)] == [made.crude, 1.2]
    assert viewer.menu_actions(1.2, .5)[0][0] == "Add to the question about signals"
    dialog.reject()

    view.set_tool("measure")
    view.setXRange(1.9, 2.3, padding=0)
    made.drag((2.1 + J / 2 + .002, .5), (2.1 - J / 2 - .002, .5))                # from near one line of the doublet to near the other
    (words,) = [word["text"] for word in made.drawn().words if "Hz" in word["text"]]   # written beside the measured line
    assert abs(float(re.search(r"= ([\d.]+) Hz", words).group(1)) - 7.) < .15 and "ppm" in words
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Escape)
    assert viewer.distances == [] and view.tool == "zoom"

    made.click(2.1 + J / 2, .5)                              # Delete removes the selected peak when the chemist picked it
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Delete)
    made.settle()
    assert [round(item["peak"]["ppm"], 3) for item in session.peaks(made.crude)] == [round(2.1 - J / 2, 3)]


def test_a_right_drag_picks_peaks_and_an_integrals_end_is_dragged_with_any_tool(made):
    """Only a drag with the right button picks peaks, and an integral's end is dragged to change it, whatever tool
    is chosen."""
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.crude)
    view.setXRange(1.9, 2.3, padding=0)
    made.drag((2.2, .5), (2.0, .2), button=Qt.MouseButton.RightButton)   # the doublet's two lines, the view unmoved
    assert len(session.peaks(made.crude)) == 2 and view.tool == "zoom"
    assert view.viewRange()[0] == pytest.approx([1.9, 2.3], abs=1e-6)
    view.set_tool("integrate")
    view.setXRange(6.9, 7.6, padding=0)
    made.drag((7.4, .5), (7.1, .2))
    view.home_tool()
    assert viewer._edge_at(7.1, .5) == {"kind": "integral", "index": 0, "side": "low"}
    made.drag((7.1, .5), (7.0, .5))                          # with the zoom tool: its low end moves, the view stays
    (region,) = viewer.integrals[made.crude]["regions"]
    assert region["low"] == pytest.approx(7.0, abs=.01) and region["high"] == pytest.approx(7.4, abs=.01)
    assert session.nmr_integrals(made.crude)["regions"][0]["low"] == pytest.approx(7.0, abs=.01)
    assert view.viewRange()[0] == pytest.approx([6.9, 7.6], abs=1e-6)
    made.drag((7.4, .5), (6.8, .5))                          # an end never passes the other one
    (region,) = viewer.integrals[made.crude]["regions"]
    assert region["low"] < region["high"] < 7.01
    viewer.undo()
    viewer.undo()
    assert viewer.integrals[made.crude]["regions"][0]["low"] == pytest.approx(7.1, abs=.01)


def test_a_map_has_contours_traces_on_its_axes_and_selectable_cross_peaks(made, monkeypatch):
    made.viewer.predicted_button.setChecked(True)
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.hsqc)
    (trace,) = viewer.traces
    assert viewer.canvas.dimension == 2 and trace.isotopes == ["1H", "13C"] and trace.data.shape == (256, 512)
    assert len(trace.contours[1]) > 50 and len(trace.contours[-1]) > 50           # the edited map's two signs
    assert trace.sides["top"][0].size == 65536 and trace.sides["side"][0].size == 256   # its 1H spectrum; no 13C, so the projection
    assert view.yInverted() and view.zoom_mode == 2 and not viewer.tool_buttons["integrate"].isEnabled()
    assert "on a map, the lowest contour" in viewer.tool_buttons["zoom"].toolTip()
    (x0, x1), (y0, y1) = view.viewRange()                    # it opens where the signal is; Fit shows all of it
    assert 0 < x0 < 1.2 and 3.6 < x1 < 8 and 0 < y0 < 20 and 50 < y1 < 160
    QTest.keyClick(viewer.canvas, Qt.Key.Key_F)
    np.testing.assert_allclose(view.viewRange(), [[0, 8], [0, 160]], atol=1e-3)   # the map takes its 1D spectrum's (tiny) offset

    peaks = heard(session.peak_selected)
    made.click(3.62, 51.)                                    # beside the top of the positive cross-peak
    made.click(1.19, 19.5)                                   # and of the negative one
    assert viewer.selected[1] == peaks[-1][1] and len(made.marks("selected")) == 1
    made.click(6., 120.)                                     # nothing there: no cross-peak is selected any more
    assert peaks.pop() == (made.hsqc, {}) and viewer.selected is None and made.marks("selected") == []
    assert [experiment_id for experiment_id, _ in peaks] == [made.hsqc, made.hsqc]
    np.testing.assert_allclose([[peak["ppm"], peak["ppm2"]] for _, peak in peaks], [[3.6, 50.], [1.2, 20.]], atol=.4)
    np.testing.assert_allclose([peak["ppm"] for _, peak in peaks], [3.6, 1.2], atol=.01)

    made.drag((3.9, 44.), (3.3, 56.), Qt.KeyboardModifier.ShiftModifier)          # a box holds its tallest point and its bounds
    peak = peaks[-1][1]
    np.testing.assert_allclose([peak["ppm"], peak["ppm2"]], [3.6, 50.], atol=.4)
    np.testing.assert_allclose([peak["range"], peak["range2"]], [[3.3, 3.9], [44., 56.]], atol=.6)

    viewer._moved(view.mapViewToScene(QPointF(3.5, 40.)))
    assert (viewer._cross[0].label.toPlainText(), viewer._cross[1].label.toPlainText()) == ("3.500", "40.00")
    assert abs(viewer._cross[1].value() - 40.) < 1e-9 and viewer._cross[1].isVisible()

    session.select_structure(made.methanol)
    predicted = next(mark for mark in made.marks("predicted") if mark["candidate_id"] == made.methanol)
    assert predicted["peak"] == {"ppm": 3.6, "ppm2": 50.} and predicted["text"] == "1" and predicted["state"] == "own"
    made.suggest(monkeypatch, made.hsqc, peaks[0][1], made.methanol, [0])
    assert made.marks("assignment")[0]["state"] == "own" and made.marks("assignment")[0]["text"] == "1"

    points = len(trace.contours[1])
    made.wheel(3.6, 50.)                                     # the wheel lowers the first contour level
    assert abs(viewer.level - 1 / LEVEL_STEP) < 1e-9 and len(trace.contours[1]) > points
    np.testing.assert_allclose(view.viewRange(), [[0, 8], [0, 160]], atol=1e-3)
    before = view.viewRange()
    made.wheel(3.6, 50., Qt.KeyboardModifier.ControlModifier)                     # with Ctrl it zooms about the pointer
    (x0, x1), (y0, y1) = view.viewRange()
    assert x1 - x0 < before[0][1] - before[0][0] and y1 - y0 < before[1][1] - before[1][0] and x0 < 3.6 < x1 and y0 < 50 < y1
    QTest.keyClick(viewer.canvas, Qt.Key.Key_F)
    made.settle()
    assert viewer.level == 1. and len(trace.contours[1]) == points


def test_another_spectrum_replaces_only_the_traces_and_a_still_trace_is_kept_as_a_picture(made):
    viewer, plot = made.viewer, made.viewer.canvas.plot
    made.show(made.crude)
    cross, marks = list(viewer._cross), [item for pool in viewer._pools.values() for item in pool]
    proton = viewer._curves[made.crude][0]
    assert proton.curve.cacheMode() == proton.curve.CacheMode.DeviceCoordinateCache   # still: a click on a mark repaints from it
    viewer._wheeled(1.2, False)                              # the height moves: stroked each frame meanwhile
    assert proton.curve.cacheMode() == proton.curve.CacheMode.NoCache
    made.settle()
    made.show(made.hsqc)
    assert viewer._cross == cross and (viewer._cross[0].label.format, viewer._cross[1].label.format) == ("{value:.3f}", "{value:.2f}")
    assert proton not in plot.items and all(item in plot.items for item in marks)   # the marks' items are kept for the map
    assert sum(isinstance(item, pg.PlotDataItem) for item in plot.items) == 0
    made.show(made.crude)
    assert viewer._cross == cross and not any(curve in plot.items for curve in viewer._side_curves)
    assert [item for item in plot.items if isinstance(item, (pg.PlotDataItem, pg.PlotCurveItem)) and item in
            [curve for curves in viewer._curves.values() for curve in curves]] == viewer._curves[made.crude]


def test_maps_of_shown_timepoints_are_laid_over_each_other_in_their_colours(made):
    viewer, session = made.viewer, made.session
    made.show(made.hsqc)
    session.show_timepoints([made.start, made.own])
    made.settle()
    assert [trace.id for trace in viewer.traces] == [made.earlier_map, made.hsqc] and viewer.active_id == made.hsqc
    first, second = viewer.traces
    assert first.color != second.color and all(len(trace.contours[1]) for trace in viewer.traces)
    assert viewer.caption.parts == [("Starting material", first.color, False), ("Reaction mixture", second.color, True)]
    assert viewer.caption.text() == viewer.caption.toolTip() == "Starting material   Reaction mixture"   # in their colours
    assert viewer.superimpose_button.isHidden()              # maps are always laid over each other
    peaks = heard(session.peak_selected)
    made.click(3.6, 50.)                                     # cross-peaks are those of the active map
    assert peaks[0][0] == made.hsqc


def test_a_spectrum_transformed_from_its_fid_is_phased_live_about_a_pivot(made):
    viewer, session, strip = made.viewer, made.session, made.viewer.phase_strip
    made.show(made.crude)
    assert viewer.phase_button.isHidden() and strip.isHidden()          # a spectrum read as processed has no second part
    x = np.linspace(12, -1, 8192)
    true = 1 / (1 + 1j * (x - 7.26) / .004) + 3 / (1 + 1j * (x - 2.) / .004)   # two lines in pure absorption
    stored = true * np.exp(-1j * np.deg2rad(60.))                              # as a transform 60 degrees off leaves them
    fid = session.controller.add_experiment({
        "kind": "1H", "name": "From a FID", "solvent": "CDCl3", "data": stored.real, "imaginary": stored.imag,
        "axes": [{"isotope": "1H", "values": x, "frequency_mhz": MHZ, "reference_convention": "TMS"}]})["id"]
    session.changed.emit("spectra")
    made.show(fid)
    curve = viewer._curves[fid][0]
    assert not viewer.phase_button.isHidden() and heights(curve).min() < -.2      # out of phase: it dips well below the baseline

    viewer.phase_button.click()
    assert strip.isVisibleTo(viewer) and (strip.zero.value(), strip.first.value()) == (0., 0.)
    assert strip.pivot_label.text() == "Pivot at 2.00 ppm. Click the spectrum to move it."   # it starts on the tallest signal
    strip.zero.setValue(60.)                                            # tried on the trace at once
    assert heights(curve).min() > -.01 and abs(heights(curve).max() - viewer._factor(viewer.traces[0]) * 3.) < .05
    strip.first.setValue(90.)
    tried = heights(curve)
    peaks = heard_peaks = heard(session.peak_selected)
    made.click(7.26, .3)                                                # a click moves the pivot and selects nothing
    assert peaks == [] and heard_peaks == [] and strip.pivot_label.text().startswith("Pivot at 7.2")
    assert abs(float(strip.pivot_label.text().split()[2]) - 7.26) < .02      # where the click was, to the pixel (0.017 ppm here)
    np.testing.assert_allclose(heights(curve), tried, atol=2e-3)           # the trace stays (the box rounds to 0.1 degree); the zero order is said at the new pivot
    assert abs(strip.zero.value() - 60.) > 5 and strip.first.value() == 90.
    np.testing.assert_allclose(strip.stored(), (60., 90.), atol=.06)    # the same phase, as the processing counts it

    strip.reset_button.click()
    assert (strip.zero.value(), strip.first.value()) == (0., 0.) and strip.pivot_label.text().startswith("Pivot at 2.00 ppm")
    strip.zero.setValue(60.)
    strip.apply_button.click()
    made.settle()
    kept_phase = session.phase(fid)
    assert (kept_phase["zero"], kept_phase["first"]) == (60., 0.) and strip.isHidden() and not viewer.phase_button.isChecked()
    kept = viewer.traces[0].data
    assert kept.min() > -.02 * kept.max()                               # the spectrum as the session now gives it
    viewer.phase_button.click()
    assert strip.zero.value() == 60.                                    # opened again, it shows what was kept
    strip.zero.setValue(-30.)
    strip.close_button.click()                                          # closed without Apply: nothing is kept
    assert strip.isHidden() and session.phase(fid)["zero"] == 60. and heights(viewer._curves[fid][0]).min() > -.02


def test_the_solvent_of_a_spectrum_is_shown_and_can_be_corrected(made):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    button = viewer.solvent_button
    assert not button.isHidden() and button.text() == "CDCl3" and viewer.caption.text() == "Crude 1H"
    assert button.property("role") == "ghost" and "Choose another if the file names the wrong one" in button.toolTip()

    def menu():
        return {action.text(): action for action in button.menu().actions() if action.text()}

    def checked():
        return [name for name, action in menu().items() if action.isChecked()]

    assert list(menu()) == [*session.solvent(made.crude)["choices"], AS_FILED] and checked() == ["CDCl3"]
    assert not menu()[AS_FILED].isEnabled()                  # nothing of the chemist's to drop yet
    menu()["DMSO-d6"].trigger()                              # the file named the wrong solvent
    made.settle()
    held = {item["id"]: item["solvent"] for item in session.experiments()}
    assert held[made.crude] == "DMSO-d6" and held[made.hsqc] == "CDCl3"            # this spectrum only
    assert button.text() == "DMSO-d6" and checked() == ["DMSO-d6"] and viewer.traces[0].id == made.crude
    assert button.toolTip() == "Set by you. The file says CDCl3." and menu()[AS_FILED].isEnabled()
    menu()[AS_FILED].trigger()
    made.settle()
    assert button.text() == "CDCl3" and checked() == ["CDCl3"]
    session.set_solvent(made.crude, "toluene-d8")            # a solvent the menu does not list is shown all the same
    made.settle()
    assert button.text() == "toluene-d8" and checked() == ["toluene-d8"]
    session.set_solvent(made.crude, "cdcl3")                 # as some files spell it: shown as the menu does
    made.settle()
    assert button.text() == "CDCl3" and checked() == ["CDCl3"]


def test_a_spectrum_whose_file_and_name_disagree_on_the_solvent_asks_for_it(made):
    viewer, session = made.viewer, made.session
    x = np.linspace(12, -1, 4096)
    unsure = session.controller.add_experiment({
        "kind": "1H", "name": "Crude in DMSO-d6 1H", "solvent": "CDCl3", "data": line(x, 2.5, 1., .01),
        "axes": [{"isotope": "1H", "values": x, "frequency_mhz": MHZ, "reference_convention": "TMS"}]})["id"]
    session.changed.emit("spectra")
    made.show(unsure)
    button = viewer.solvent_button
    assert session.solvent(unsure)["conflict"]               # the session will not compare it as it stands
    assert button.text() == "CDCl3?" and button.property("role") == "warning"
    assert "until then this spectrum is not compared" in button.toolTip()
    next(action for action in button.menu().actions() if action.text() == "DMSO-d6").trigger()
    made.settle()
    assert button.text() == "DMSO-d6" and button.property("role") == "ghost" and not session.solvent(unsure)["conflict"]


def test_a_cross_peak_between_like_nuclei_is_kept_larger_shift_first(made):
    made.show(made.hsqc)
    cosy = type("Trace", (), {"isotopes": ["1H", "1H"]})
    assert NMRViewer._map_peak(cosy, 1.2, 3.6) == {"ppm": 3.6, "ppm2": 1.2}
    assert NMRViewer._map_peak(cosy, 3.6, 1.2) == {"ppm": 3.6, "ppm2": 1.2}
    assert NMRViewer._map_peak(made.viewer.traces[0], 1.2, 3.6) == {"ppm": 1.2, "ppm2": 3.6}   # 1H against 13C: as it is


def test_a_spectrum_that_cannot_be_read_says_so_and_new_spectra_are_read_again(made, monkeypatch):
    viewer, session = made.viewer, made.session
    made.show(made.crude)
    first = viewer.traces[0].data
    real = session.spectrum

    def refuse(experiment_id):
        if experiment_id == made.before:
            raise ValueError("This spectrum could not be referenced.")
        return real(experiment_id)
    monkeypatch.setattr(session, "spectrum", refuse)
    made.show(made.before)
    assert viewer.caption.text() == "This spectrum could not be referenced." and not viewer.busy()
    assert viewer.traces[0].id == made.crude                 # what was shown stays

    monkeypatch.setattr(session, "spectrum", real)
    session.select_spectrum(made.crude)
    session.changed.emit("spectra")                          # an import: everything is read afresh
    made.settle()
    assert viewer.traces[0].id == made.crude and viewer.traces[0].data is not first
    assert viewer.caption.text() == "Crude 1H"


COLLECTED = """
import gc, sys
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox
from reactionnmr.ui.workbench.nmr_viewer import NMRViewer
from reactionnmr.ui.workbench.session import Session
app = QApplication([])
session = Session(sys.argv[1])
viewer = NMRViewer(session)
viewer.show()
app.processEvents()
viewer.close()
del viewer
gc.collect()
app.processEvents()
session.close()
"""


def test_a_viewer_that_is_thrown_away_leaves_the_app_whole(tmp_path):
    """The view box must not call into a viewer that is being taken down.

    It did, through a lambda on its range signal, and about half the runs then ended with corrupted memory
    (Windows exit code 0xc0000374) although every test had passed. Four runs miss such a fault one time in sixteen.
    """
    source = str(Path(__file__).resolve().parents[2] / "src")   # this checkout, however the suite was started
    for run in range(4):
        ended = subprocess.run([sys.executable, "-c", COLLECTED, str(tmp_path / f"thrown-away-{run}.rnmr")],
                               capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONPATH=source))
        assert ended.returncode == 0, ended.stderr[-500:]


def noisy_spectrum(made):
    """A 1H spectrum with noise (sd .01) and one small line at 4.0 ppm, 3 times the noise point by point: under the
    five times a click needs and the six times the Pick tool needs, found by a search, which smooths first."""
    x = np.linspace(12, -1, 65536)
    noise = np.random.default_rng(7).normal(0, .01, x.size)
    data = line(x, 1.2, 1.) + line(x, 4.0, .03, width=.004) + noise
    proton = {"isotope": "1H", "frequency_mhz": MHZ, "reference_convention": "TMS"}
    return made.session.controller.add_experiment({"kind": "1H", "name": "Noisy 1H", "solvent": "CDCl3",
                                                    "axes": [dict(proton, values=x)], "data": data}, allow_related=True)["id"]


def test_a_peak_the_chemist_names_is_searched_at_a_lower_threshold_and_picked(made):
    viewer, session = made.viewer, made.session
    noisy = noisy_spectrum(made)
    made.show(noisy)
    trace = viewer._active()
    assert peaks_between(trace.x, trace.data, 3.95, 4.05, trace.noise) == []   # the Pick tool finds nothing there
    assert viewer.search(5.0) is None and session.peaks(noisy) == []           # nothing there: said, nothing added
    assert viewer.notice.isVisibleTo(viewer) and viewer.notice.text().startswith("No peak 4 times the noise near 5.000 ppm")
    viewer.search_field.setText("4.02")
    viewer._search_typed()                                   # the field: one shift for a 1D spectrum
    made.settle()
    (found,) = session.peaks(noisy)
    peak = found["peak"]
    assert abs(peak["ppm"] - 4.0) < .002 and peak["searched"] and peak["snr"] >= 4
    assert peak["nucleus"] == "1H" and .02 < peak["height"] < .06 and len(peak["reference_ppm"]) == 2   # as the rule reads it
    assert viewer.selected[1]["ppm"] == peak["ppm"] and viewer.notice.text().startswith("Found a peak at 4.00 ppm")
    (mark,) = made.marks("pick")
    assert viewer.tip_text(mark).startswith("Found by search at 4.00 ppm")
    viewer.search(4.0)                                       # the same peak is not picked twice
    made.settle()
    assert len(session.peaks(noisy)) == 1
    viewer.search_field.setText("4.0, 50")
    viewer._search_typed()                                   # two numbers on a 1D spectrum: said, not searched
    assert viewer.notice.text().startswith("Type one shift")
    look = dict(viewer.menu_actions(2.5, .5))["Look for a peak near 2.50 ppm"]
    look()                                                   # the right-click offers a search where it was made
    assert viewer.notice.text().startswith("No peak 4 times the noise near 2.500 ppm")


def test_a_cross_peak_the_chemist_names_is_searched_in_a_box(made):
    viewer, session = made.viewer, made.session
    made.show(made.hsqc)
    # The made-up map has no noise; a little is added so that three times the noise means something.
    trace = viewer._active()
    trace.data = trace.data + np.random.default_rng(3).normal(0, 1e-3, trace.data.shape)
    peak = viewer.search(3.62, 50.3)
    assert peak and abs(peak["ppm"] - 3.6) < .02 and abs(peak["ppm2"] - 50.) < .7 and peak["searched"]
    (kept,) = session.peaks(made.hsqc)
    assert kept["peak"]["nucleus"] == "HSQC" and kept["peak"]["height"] > .5
    assert viewer.search(6.0, 120.) is None and len(session.peaks(made.hsqc)) == 1


def test_integrals_are_kept_with_the_experiment_and_set_against_a_chosen_one(made, monkeypatch):
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.crude)
    view.set_tool("integrate")
    view.setXRange(0, 9, padding=0)
    made.drag((7.4, .5), (7.1, .2))
    made.drag((1.3, .5), (1.1, .2))
    kept = session.nmr_integrals(made.crude)
    assert len(kept["regions"]) == 2 and kept["reference"] == 0 and kept["value"] == 1.
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *args: (6., True))
    dict(viewer.menu_actions(1.2, .5))["Set to…"]()          # any number of H, typed
    made.settle()
    assert abs(viewer.integral_value(made.crude, 1) - 6.) < 1e-9 and abs(viewer.integral_value(made.crude, 0) - 3.) < .03
    texts = [word["text"] for word in made.drawn().words if word.get("bold")]
    assert "6.00" in texts                                   # the integral the others are counted from is bold
    curves = [item for item in viewer._mark_items if isinstance(item, pg.PlotCurveItem) and item.opts["connect"] == "finite"]
    assert curves                                            # each integral's running sum is drawn over its signal

    again = NMRViewer(session)                               # a viewer opened later shows them as they were kept
    end = time.monotonic() + 10
    while (again.busy() or not again.traces) and time.monotonic() < end:
        made.app.processEvents()
        time.sleep(.005)
    assert again.integrals[made.crude] == session.nmr_integrals(made.crude)
    assert abs(again.integral_value(made.crude, 1) - 6.) < 1e-9
    again.close()
    again.deleteLater()


def test_ctrl_z_takes_back_views_integrals_marks_and_a_removed_spectrum(made, monkeypatch):
    viewer, session, view = made.viewer, made.session, made.view
    made.show(made.crude)
    opened = [list(axis) for axis in view.viewRange()]
    assert viewer._undo == []                                # opening a spectrum is not a step
    made.drag((7.5, .5), (7.0, .5))                          # a zoom
    zoomed = [list(axis) for axis in view.viewRange()]
    assert zoomed[0] != opened[0] and viewer.reset_button.isVisibleTo(viewer)
    view.set_tool("integrate")
    made.drag((7.4, .5), (7.1, .2))
    assert len(session.nmr_integrals(made.crude)["regions"]) == 1
    top = float(viewer.traces[0].x[np.argmax(line(viewer.traces[0].x, 1.2, 1.))])
    session.assign(made.crude, {"ppm": top, "ppm2": None}, made.ethane, [0])   # made in the bank: still a step here
    session.add_peak(made.crude, {"ppm": 2.1, "ppm2": None})
    made.settle()
    assert [step["kind"] for step in viewer._undo] == ["view", "integrals", "marks", "marks"]

    def keys(sequence):
        QTest.keySequence(viewer.canvas, QKeySequence(sequence))
        made.settle()

    keys(QKeySequence.StandardKey.Undo)                      # the picked peak
    assert session.peaks(made.crude) == []
    keys(QKeySequence.StandardKey.Undo)                      # the assignment
    assert [row for row in session.assignments(made.crude) if row["by"] == "chemist"] == []
    keys(QKeySequence.StandardKey.Undo)                      # the integral
    assert session.nmr_integrals(made.crude) is None and made.crude not in viewer.integrals
    keys(QKeySequence.StandardKey.Undo)                      # the zoom
    assert np.allclose(view.viewRange(), opened)
    keys("Ctrl+Shift+Z")                                     # and again: the zoom, then the integral, the assignment
    assert np.allclose(view.viewRange(), zoomed)
    keys("Ctrl+Shift+Z")
    keys("Ctrl+Shift+Z")
    assert len(session.nmr_integrals(made.crude)["regions"]) == 1
    (row,) = [row for row in session.assignments(made.crude) if row["by"] == "chemist"]
    assert row["candidate_id"] == made.ethane and abs(row["peak"]["ppm"] - top) < 1e-9

    monkeypatch.setattr(timepoint_bar, "confirm_remove_spectrum", lambda parent, label: True)
    viewer.spectrum_buttons[made.crude].menu.actions()[0].trigger()
    made.settle()
    assert made.crude not in {item["id"] for item in session.experiments()} and viewer._undo[-1]["kind"] == "spectrum"
    viewer.undo()                                            # the spectrum comes back with what rested on it
    made.settle()
    assert made.crude in {item["id"] for item in session.experiments()} and viewer.active_id == made.crude
    assert len(session.nmr_integrals(made.crude)["regions"]) == 1 and len(
        [row for row in session.assignments(made.crude) if row["by"] == "chemist"]) == 1
    assert viewer._redo[-1]["kind"] == "spectrum" and not viewer._undo[-1]["kind"] == "spectrum"
    viewer.redo()                                            # and goes again
    made.settle()
    assert made.crude not in {item["id"] for item in session.experiments()}
    assert [step["kind"] for step in viewer._undo][-1] == "spectrum"   # what went with it is not a step of its own


def test_the_spectrum_takes_the_whole_screen_and_esc_brings_it_back(made):
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    viewer = made.viewer
    holder = QWidget()                                       # the viewer inside a window, as in the workbench
    QVBoxLayout(holder).addWidget(viewer)
    holder.resize(800, 600)
    holder.show()
    made.show(made.crude)
    assert not viewer.isWindow() and not viewer.is_full_screen()
    viewer.full_button.click()
    made.settle()
    assert viewer.isWindow() and viewer.is_full_screen() and viewer.full_button.text() == "Leave full screen"
    QTest.keyClick(viewer.canvas, Qt.Key.Key_Escape)         # Esc returns
    made.settle()
    assert not viewer.isWindow() and viewer.parentWidget() is holder and viewer.isVisible()
    assert holder.layout().indexOf(viewer) == 0 and viewer.full_button.text() == "Full screen"
    holder.activateWindow()                                  # offscreen, the window that had the keys is gone
    viewer.canvas.setFocus()
    made.settle()
    QTest.keyClick(viewer.canvas, Qt.Key.Key_F11)
    made.settle()
    assert viewer.is_full_screen()
    QTest.keyClick(viewer.canvas, Qt.Key.Key_F11)
    made.settle()
    assert not viewer.isWindow()
    viewer.setParent(None)
    holder.deleteLater()


# ---- the app's integrals behind the ratios: where each ratio comes from


@pytest.fixture
def measured(app, tmp_path):
    """A viewer on the tarragon example's ¹H spectrum, which ships with its amounts measured."""
    from reactionnmr.example import example_path
    session = Session(example_path(tmp_path, "tarragon"))
    viewer = NMRViewer(session)
    viewer.resize(800, 600)   # the offscreen display is 800 wide
    viewer.show()
    proton = next(item for item in session.experiments() if item["dimension"] == 1 and item["isotopes"] == ["1H"])
    session.select_spectrum(proton["id"])
    holder = type("Holder", (), {"viewer": viewer, "app": app, "session": session})()
    Made.settle(holder)
    assert not viewer.show_ratios and not viewer._ratio_regions   # the app's integrals start hidden
    viewer.ratios_button.click()                                 # "Show integrations"
    Made.settle(holder)
    yield viewer, session, session.ratio_evidence(proton["id"])
    viewer.close()
    session.close()


def drawn_words(viewer):
    return [word for item in viewer._mark_items if isinstance(item, Marks) for word in item.words]


def settled(viewer):
    Made.settle(type("Holder", (), {"viewer": viewer, "app": QApplication.instance()})())


def test_each_ratio_shows_the_signals_it_was_measured_from_with_their_integrals_per_hydrogen(measured):
    viewer, session, evidence = measured
    names = {row["id"]: row["name"] for row in session.structures()}
    dmc2 = next(item for item in evidence["compounds"] if names[item["id"]].startswith("DMC-2"))
    aromatic = next(signal for signal in dmc2["signals"] if 6.8 < signal["ppm"] < 6.85)
    assert aromatic["used"] and aromatic["hydrogens"] == 2
    assert aromatic["per_hydrogen"] == pytest.approx(aromatic["area"] / 2)
    viewer._shown = {item["id"] for item in evidence["compounds"]}     # every measured compound ticked in the bank
    viewer._draw_marks()
    used = sum(signal["used"] for item in evidence["compounds"] for signal in item["signals"])
    assert len(viewer._ratio_regions) == used                          # each signal a ratio used, and only those
    whole = viewer.canvas.view.viewRange()[0]
    viewer.canvas.view.setXRange(6.6, 6.9, padding=0)                  # close enough that the labels are written out whole
    settled(viewer)
    texts = {word["text"]: word for word in drawn_words(viewer)}
    label = f"2 H · {aromatic['area']:.2f} → {aromatic['per_hydrogen']:.2f} per H"
    assert label in texts and texts[label]["color"] == viewer_line(viewer, dmc2["id"])
    reference = evidence["reference"]["id"]
    assert all(word["bold"] for word in texts.values() if word["color"] == viewer_line(viewer, reference))   # the compound set to 1
    viewer.canvas.view.setXRange(*whole, padding=0)
    settled(viewer)
    bottom = viewer.canvas.view.full_range[1][0]
    assert viewer.ratios_button.isVisibleTo(viewer) and viewer.ratios_button.parentWidget() is viewer.corner
    viewer.ratios_button.click()                                       # Show integrations off: gone, and the room under the baseline too
    settled(viewer)
    assert not viewer._ratio_regions and label not in {word["text"] for word in drawn_words(viewer)}
    assert viewer.canvas.view.full_range[1][0] > bottom
    viewer.ratios_button.click()
    settled(viewer)
    assert viewer.canvas.view.full_range[1][0] == pytest.approx(bottom) and viewer._ratio_regions


def viewer_line(viewer, candidate_id):
    from reactionnmr.ui.workbench.nmr_plot import marker_line
    return marker_line(viewer._markers[candidate_id])


def test_selecting_a_compound_brings_its_integrals_forward_with_the_signals_it_left_out_and_hover_says_why(measured):
    viewer, session, evidence = measured
    names = {row["id"]: row["name"] for row in session.structures()}
    dmc1 = next(item for item in evidence["compounds"] if names[item["id"]].startswith("DMC-1"))
    left_out = [signal for signal in dmc1["signals"] if not signal["used"]]
    assert left_out                                                    # the HSQC set some of its signals aside
    session.select_structure(dmc1["id"])                               # as a click on its card or its ratio does
    settled(viewer)
    regions = [(signal, compound["id"]) for signal, compound in viewer._ratio_regions]
    assert {(signal["low"], signal["high"]) for signal, owner in regions if owner == dmc1["id"]} >= {
        (signal["low"], signal["high"]) for signal in left_out}
    assert all(signal["used"] for signal, owner in regions if owner != dmc1["id"])   # others only where they were used
    assert any(word["text"].endswith("not used") for word in drawn_words(viewer))
    used = next(signal for signal in dmc1["signals"] if signal["used"])
    middle, base = (used["low"] + used["high"]) / 2, viewer._offset(viewer._active())
    tip = viewer._ratio_tip(QPointF(middle, base))
    assert tip.startswith(names[dmc1["id"]] + ": ratio ")
    assert f"{dmc1['low']:.2f} to {dmc1['high']:.2f}" in tip and f"{used['per_hydrogen']:.2f} per H" in tip
    out = next(signal for signal in left_out if not any(other["used"] and other["low"] <= (signal["low"] + signal["high"]) / 2 <= other["high"]
                                                        for item in evidence["compounds"] for other in item["signals"]))
    tip = viewer._ratio_tip(QPointF((out["low"] + out["high"]) / 2, base))
    assert f"not used: {out['why']}." in tip
    assert viewer._ratio_tip(QPointF(middle, viewer.canvas.view.viewRange()[1][1])) == ""   # high above the signal: nothing
    map_2d = next(trace for trace in viewer.traces if trace.id == viewer.active_id)
    map_2d.dimension = 2                                               # hovering a 2D map with the 1H regions still set:
    assert viewer._ratio_tip(QPointF(middle, base)) == ""                # no tip, and no IndexError from the map's rows
    map_2d.dimension = 1


def test_a_signal_a_kept_question_asked_about_has_a_mark_that_opens_the_answer_again(made, monkeypatch):
    """A question asked about signals is kept where it is easily opened again. Each signal a kept question
    asked about carries a "?" on the spectrum and the map; hovering says what was asked, a click on it or "Show the
    answer" in the peak's menu opens the answer (``Session.open_question``); one from before a change is grey."""
    from reactionnmr import consult
    from reactionnmr.ui.workbench.nmr_plot import FAINT
    from reactionnmr.ui.workbench.nmr_viewer import ASKED
    viewer, session, view = made.viewer, made.session, made.view
    chosen = [{"experiment_id": made.crude, "signal": {"ppm": 1.2}}, {"experiment_id": made.hsqc, "signal": {"ppm": 3.6, "ppm2": 50.}}]
    outcome = consult.pasted_signals('{"answer": "a methyl on carbon", "signals": [{"signal": "Q1", "likely": "CH3", "listed": [], '
                                     '"confirm_by": "HSQC", "structures": []}]}', chosen)
    consult.keep_signals(session.controller, outcome, "the question", chosen, "what is this?", [], "paste")
    (record,) = session.questions_asked()
    opened, kept = [], session.asked_marks
    monkeypatch.setattr(session, "open_question", opened.append)
    monkeypatch.setattr(session, "asked_marks", lambda experiment_id: [dict(item, stale=False) for item in kept(experiment_id)])
    session.changed.emit("results")
    made.show(made.crude)
    view.setXRange(1.0, 1.4, padding=0)
    made.settle()
    (mark,) = made.marks("asked")
    assert mark["record_id"] == record["id"] and abs(mark["peak"]["ppm"] - 1.2) < 1e-9
    assert viewer.tip_text(mark) == f"You asked: {record['line']}\nClick to show the answer."
    assert any(word["text"] == "?" and word["color"] == ASKED for word in made.drawn().words)
    (x, y, _across, _down), = mark["at"]
    made.click(x, y)                                           # on the "?": the answer opens, nothing is picked or selected
    assert opened == [record["id"]] and session.peaks(made.crude) == []
    offered = viewer.menu_actions(1.2, .3)
    assert offered[0][0] in ("Ask about this peak…", "Add to the question about signals")   # asking first
    words, show = offered[1]                                   # then the kept answer
    assert words == "Show the answer"
    show()
    assert opened == [record["id"]] * 2
    viewer.only_open = True                                    # the open signals alone: the question's mark stays
    viewer._draw_marks()
    assert made.marks("asked")
    viewer.only_open = False
    made.show(made.hsqc)                                       # on the map, beside its cross-peak
    view.setRange(xRange=(3.3, 3.9), yRange=(45, 55), padding=0)
    made.settle()
    (mark,) = made.marks("asked")
    assert (mark["peak"]["ppm"], mark["peak"]["ppm2"]) == (3.6, 50.) and len(mark["at"]) == 1
    monkeypatch.setattr(session, "asked_marks", kept)           # this made experiment was never analyzed: the question is stale
    viewer._draw_marks()
    (mark,) = made.marks("asked")
    assert mark["stale"] and "have changed since" in viewer.tip_text(mark)
    assert any(word["text"] == "?" and word["color"] == FAINT for word in made.drawn().words)


def test_marks_follow_a_moving_view_without_asking_the_session_and_slow_ones_land_when_it_stops(made, monkeypatch):
    viewer, view = made.viewer, made.view
    made.show(made.crude)
    made.session.add_peak(made.crude, {"ppm": 2.1, "ppm2": None})
    made.settle()
    asked = []
    stored = made.session.assignments
    monkeypatch.setattr(made.session, "assignments", lambda *args, **kwargs: asked.append(1) or stored(*args, **kwargs))

    def spots():
        return [(round(spot["x"], 9), round(spot["y"], 9)) for spot in made.drawn().spots]

    view.setRange(xRange=[1.5, 3.], yRange=[-.2, 1.2], padding=0)   # a zoom: the marks are placed again at once
    moved = spots()
    axis = viewer.canvas.plot.getAxis("bottom")
    assert not asked and viewer.marks and not viewer._settle_timer.isActive()
    assert axis.style["maxTickLevel"] == 0 and viewer.busy()           # the main ticks only while the view moves
    made.settle()
    assert axis.style["maxTickLevel"] == 2                              # the finer ones back once it stands still
    viewer._draw_marks()                                              # what a full drawing gives at that view
    assert spots() == moved and asked

    drawn = []
    monkeypatch.setattr(viewer, "_draw_marks", lambda moved=False, plain=viewer._draw_marks: drawn.append(moved) or plain(moved))
    for shift in (.01, .02, .03):   # a pan straight across: placed once, then the marks move with the spectrum
        view.setXRange(1.5 + shift, 3. + shift, padding=0)
    assert drawn == [True]
    monkeypatch.undo()
    monkeypatch.setattr(made.session, "assignments", lambda *args, **kwargs: asked.append(1) or stored(*args, **kwargs))
    viewer._draw_marks()
    moved = spots()

    viewer._slow_marks = True   # a placement too slow for a frame waits until the view stands still
    view.setRange(xRange=[1.8, 2.4], yRange=[-.1, .8], padding=0)
    assert spots() == moved and viewer._settle_timer.isActive()
    made.settle()
    after = spots()
    viewer._draw_marks()
    assert after != moved and spots() == after and made.drawn().words


def test_owner_colours_follow_the_ticks_and_the_selection(made):
    """With nothing ticked or selected no colours (the medium's grey kept); a ticked compound's
    colour on; the clicked one's highlighted; red only with "Only open"."""
    viewer = made.viewer
    mine, other = {"kind": "compound", "owner": "a"}, {"kind": "compound", "owner": "b"}
    grey, red = {"kind": "medium", "owner": None}, {"kind": "open", "owner": None}
    viewer._shown, viewer.structure_id, viewer.only_open = set(), "", False
    assert [viewer._visible_owner(item) for item in (mine, other, grey, red)] == [False, False, True, False]
    viewer._shown = {"b"}
    assert [viewer._visible_owner(item) for item in (mine, other)] == [False, True]
    viewer.structure_id = "a"                                    # the selected compound is drawn, ticked or not
    assert viewer._visible_owner(mine)
    viewer.only_open = True
    assert [viewer._visible_owner(item) for item in (mine, other, grey, red)] == [False, False, False, True]


def test_coloured_stretches_are_one_pixel_wide_while_the_view_moves_and_their_own_width_once_it_stands_still(measured):
    """Stroked at 1.8 px they were about half of each frame of the wheel (2026-12-02), which a touchpad sends
    by the hundred."""
    from reactionnmr.ui.workbench import nmr_plot
    viewer, session, _ = measured
    viewer._shown = {row["id"] for row in session.structures()}
    viewer._draw_marks()
    settled(viewer)
    wide = [item for item in viewer._owner_items if getattr(item, "still_pen", None) is not None]
    assert wide and all(item.opts["pen"].widthF() == item.still_pen.widthF() > 1 for item in wide)
    viewer._wheeled(1.2, False)   # a wheel step: the traces grow, the stretches are drawn again
    assert viewer.canvas.moving()
    stretches = [item for item in viewer._owner_items if getattr(item, "still_pen", None) is not None]
    assert stretches and all(item.opts["pen"].widthF() == 1 for item in stretches)
    assert {item.opts["pen"].color().name() for item in stretches} == {item.still_pen.color().name() for item in stretches}
    QTest.qWait(nmr_plot.STILL_MS + 100)
    assert not viewer.canvas.moving() and all(item.opts["pen"].widthF() == item.still_pen.widthF() > 1 for item in stretches)
