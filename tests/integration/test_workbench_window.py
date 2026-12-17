"""The window's frame: the two pages, the panels, the throbber over the bank and the hand-over after it."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from math import comb
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QWheelEvent
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMainWindow, QPushButton, QScrollArea, QToolButton, QWidget

from reactionnmr.ui import theme
from reactionnmr.ui.workbench import runs, throbber, window as frame


class FakeSession(QObject):
    """The session's signals and the reads the frame uses, over plain lists."""
    changed = Signal(str)
    timepoint_selected = Signal(str)
    spectrum_selected = Signal(str)
    structure_selected = Signal(str)
    atoms_highlighted = Signal(str, list)
    peak_selected = Signal(str, dict)
    progress = Signal(str, float)
    finished = Signal()
    failed = Signal(str)
    proposed = Signal(list)

    def __init__(self, name="Wittig 12 Nov", kinds=("1D",)):
        super().__init__()
        self.name, self.path, self.analysing = name, Path(f"C:/experiments/{name}.rnmr"), False
        self.settings, self.calls, self.rows, self.said, self.cleared = {}, [], [], [], []
        self.drawn = {"reactants": ["O=Cc1ccccc1"], "reagents": [], "solvents": [], "products": ["COC(=O)/C=C/c1ccccc1"],
                      "source": ""}
        self.spectra = [{"id": f"experiment-{index}", "kind": kind, "name": kind} for index, kind in enumerate(kinds)]

    def experiments(self, timepoint_id=None):
        return self.spectra

    def structures(self):
        return self.rows

    def scheme(self):
        return self.drawn

    def remarks(self):
        return self.said

    def setting(self, name, default=None):
        return self.settings.get(name, default)

    def import_note(self):
        return ""

    def set_setting(self, name, value):
        self.settings[name] = value

    def notes(self):
        return self.settings.get("notes", "")

    def set_notes(self, text):
        self.settings["notes"] = text

    def set_structure_role(self, candidate_id, role):
        self.calls.append(f"{candidate_id} is the {role}")

    def analyse(self, consult=True, later=False):
        self.calls.append(("analyse" if consult else "analyse without consulting") + (", search after" if later else ""))

    def analysis_recorded(self):
        self.calls.append("analysis recorded")

    def cancel(self):
        self.calls.append("cancel")

    def can_clear(self):
        return not self.analysing and self.settings.get("analyzed", False)

    def can_undo_clear(self):
        return not self.analysing and self.settings.get("cleared", False)

    def clear_analysis(self):
        self.calls.append("clear")
        self.settings.update(analyzed=False, cleared=True)

    def undo_clear(self):
        self.calls.append("undo clear")
        self.settings.update(analyzed=True, cleared=False)

    def cleared_spectra(self):
        return self.cleared

    def restore_app_peaks(self, experiment_id):
        self.calls.append(f"include {experiment_id}")
        self.cleared = [item for item in self.cleared if item["id"] != experiment_id]

    def import_paths(self, paths, timepoint_id=None, role=None):
        self.calls.append(("import", list(paths)))

    def close(self):
        self.calls.append("close")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(frame, "system_animations_off", lambda: False)
    monkeypatch.setattr(frame, "FADE_MS", 60)
    return QApplication.instance() or QApplication([])


@pytest.fixture
def pieces(monkeypatch):
    """The frame alone: every slot is a placeholder unless a test puts a stand-in module here by name."""
    stand_ins = {}
    monkeypatch.setattr(frame, "_module", stand_ins.get)
    return stand_ins


@pytest.fixture
def opened(app, pieces):
    window = frame.Workbench()
    yield window
    if window.bench is not None:
        window.bench.running = False
    runs.registry().runs.clear()    # a stand-in analysis a test left going would make closing ask "Quit and stop them?"
    window.close()
    app.processEvents()


def wait_until(app, condition, seconds=5):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert condition()


@pytest.mark.parametrize("reason", [None, "The prediction program stopped before it answered a test molecule."])
def test_a_failed_prediction_check_warns_above_both_pages_and_a_working_one_shows_nothing(app, pieces, monkeypatch, reason):
    from reactionnmr.adapters import csp5
    monkeypatch.setattr(csp5, "self_check", lambda: reason)
    monkeypatch.setattr(frame, "PREDICTION_CHECK_DELAY", 0)
    window = frame.Workbench()
    answers = []
    window.prediction_check.answered.connect(answers.append)
    window.show()
    deadline = time.monotonic() + 5
    while not answers and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert answers == [reason]
    note = window.prediction_note
    assert not window.pages.isAncestorOf(note)      # above the pages, so the start screen and the workbench both show it
    assert note.isVisible() == bool(reason)
    if reason:
        assert note.text() == f"{frame.PREDICTION_BROKEN}\n{reason}" and note.property("role") == "warning"
    window.show_session(FakeSession())
    assert window.pages.currentWidget() is window.bench and note.isVisible() == bool(reason)
    window.bench.running = False
    window.close()


class Piece(QWidget):
    """A band piece that asks for a height."""
    asks = 160

    def __init__(self, session):
        super().__init__()

    def sizeHint(self):
        return QSize(400, self.asks)


class Strip(QWidget):
    """The scheme's stand-in: a fixed height (it sits whole over the flask; the band's growth is tested on another piece)."""

    def __init__(self, session):
        super().__init__()

    def sizeHint(self):
        return QSize(400, 120)


def band_shown(opened, app, pieces, name="Wittig 12 Nov"):
    pieces["scheme_strip"] = SimpleNamespace(SchemeStrip=Strip)
    pieces["next_steps"] = SimpleNamespace(NextSteps=Piece)
    opened.show_session(FakeSession(name))
    opened.resize(1440, 1000)
    opened.show()
    wait_until(app, lambda: opened.bench._sized)
    app.processEvents()
    return opened.bench


def test_every_panel_has_one_switch_and_no_view_menu_or_tabs(opened, app, pieces):
    """Each panel has one switch, in the toolbar: no View menu and no row of tabs over a panel's title repeat it."""
    bench = band_shown(opened, app, pieces)
    assert list(bench.panel_buttons) == ["structures", "spectra", "lcms", "peaks", "ask", "scheme", "overview"]
    actions = [bench.docks[name].toggleViewAction() for name in bench.panel_buttons]
    assert [action.text() for action in actions] == ["Structures", "Spectra", "Chromatography", "Peaks", "Ask the LLM",
                                                     "Reaction scheme", "Overview"]
    assert [action.isChecked() for action in actions] == [True, True, False, False, False, False, False]   # the start
    assert not any(button.text() == "View" for button in bench.header_bar.findChildren(QToolButton))
    assert "Reset panel layout" in [action.text() for action in bench.options.actions()]
    assert not bench.panels.dockOptions() & QMainWindow.DockOption.AllowTabbedDocks
    structures = bench.docks["structures"]
    bench.panel_buttons["structures"].click()                               # closed
    app.processEvents()
    assert not structures.isVisible()
    bench.panel_buttons["structures"].click()                               # and back
    app.processEvents()
    assert structures.isVisible() and actions[0].isChecked()
    for name in ("lcms", "peaks", "ask", "scheme", "overview"):             # every panel open: none behind another
        bench.panel_buttons[name].click()
    app.processEvents()
    assert not any(bench.panels.tabifiedDockWidgets(dock) for dock in bench.docks.values())
    bench.docks["lcms"].setFloating(True)                                   # out of the window: a size to read it at
    app.processEvents()
    assert bench.docks["lcms"].width() >= frame.FLOAT_LEAST.width() and bench.docks["lcms"].height() >= frame.FLOAT_LEAST.height()


def test_a_panel_out_of_the_window_keeps_its_button_pointing_back_in(opened, app, pieces):
    """A panel out of the window keeps its button, the arrow pointing the other way, to put it back in the
    window; Qt's own bar gives a panel out of the window the system's frame, without the button."""
    bench = band_shown(opened, app, pieces)
    dock = bench.docks["spectra"]
    button = dock.titleBarWidget().move_button
    assert button.isVisible() and button.toolTip() == "Move Spectra into a window of its own"
    button.click()
    app.processEvents()
    assert dock.isFloating() and button.isVisible() and button.toolTip() == "Put Spectra back in the window"
    assert button.icon().cacheKey() == dock.titleBarWidget().icons[True].cacheKey()     # the arrow into the box
    button.click()
    app.processEvents()
    assert not dock.isFloating() and bench.panels.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert button.toolTip() == "Move Spectra into a window of its own"


def test_a_panel_closed_out_of_the_window_opens_again_in_it(opened, app, pieces):
    """A panel closed with its X while out of the window opens again in the main window."""
    bench = band_shown(opened, app, pieces)
    for name, reopen in (("lcms", lambda: bench.docks["lcms"].toggleViewAction().trigger()),
                         ("overview", lambda: bench.show_panel("overview"))):
        dock = bench.docks[name]
        bench.show_panel(name)
        dock.setFloating(True)
        app.processEvents()
        dock.titleBarWidget().close_button.click()                         # its X
        app.processEvents()
        assert not dock.isVisible()
        reopen()
        app.processEvents()
        assert dock.isVisible() and not dock.isFloating()
        assert bench.panels.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea   # where it was


def test_the_structures_go_back_to_the_left_whatever_place_they_had(opened, app, pieces):
    """The structures can always be put back on the left, and closed and opened again they come back there, not
    along the top. A layout saved by an earlier version could hold them along the top."""
    bench = band_shown(opened, app, pieces)
    Area = Qt.DockWidgetArea
    dock = bench.docks["structures"]
    assert dock.allowedAreas() == Area.LeftDockWidgetArea
    assert not any(other.isAreaAllowed(Area.TopDockWidgetArea) for other in bench.docks.values())
    bench.frame.addDockWidget(Area.TopDockWidgetArea, dock)                 # where a drop near the upper left left it
    app.processEvents()
    dock.titleBarWidget().move_button.click()                              # out
    app.processEvents()
    dock.titleBarWidget().move_button.click()                              # and back: on the left
    app.processEvents()
    assert not dock.isFloating() and bench.frame.dockWidgetArea(dock) == Area.LeftDockWidgetArea
    bench.frame.addDockWidget(Area.TopDockWidgetArea, dock)
    dock.setFloating(True)
    app.processEvents()
    dock.titleBarWidget().close_button.click()                             # closed out of the window
    app.processEvents()
    bench.panel_buttons["structures"].click()                              # opened again: on the left
    app.processEvents()
    assert dock.isVisible() and not dock.isFloating() and bench.frame.dockWidgetArea(dock) == Area.LeftDockWidgetArea


def test_the_structures_open_fitted_to_their_cards_and_come_back_fitted_after_a_close(opened, app, pieces):
    """The structures panel opens fitted to the width of its cards. The chemist can drag it wider; closed and
    opened again, it comes back fitted."""
    bench = band_shown(opened, app, pieces)
    dock = bench.docks["structures"]
    fitted = dock.minimumSizeHint().width()
    assert dock.width() == fitted

    def widened():
        bench._resize_dock(dock, fitted + 150, Qt.Orientation.Horizontal)    # as a dragged separator leaves it
        app.processEvents()
        assert dock.width() == fitted + 150

    def settled():
        for _ in range(3):
            app.processEvents()
        return dock.width()

    widened()
    opened.hide()                                                          # the window away and back: the chemist's width
    opened.show()
    assert settled() == fitted + 150
    dock.titleBarWidget().close_button.click()                             # its X, then its switch
    app.processEvents()
    bench.panel_buttons["structures"].click()
    assert settled() == fitted
    widened()
    bench.panel_buttons["structures"].click()                              # its switch, off and on
    app.processEvents()
    bench.panel_buttons["structures"].click()
    assert settled() == fitted
    widened()
    dock.titleBarWidget().move_button.click()                              # out of the window and back
    app.processEvents()
    dock.titleBarWidget().move_button.click()
    assert settled() == fitted


def test_a_panel_put_back_again_and_again_takes_its_place_each_time(opened, app, pieces):
    """From the second time a panel came back, Qt kept its window's size and place, out of the layout (a chemist's
    Structures ended stacked above the spectra, 2026-12-01)."""
    bench = band_shown(opened, app, pieces)
    dock = bench.docks["structures"]
    placed = dock.geometry()
    for _ in range(3):
        dock.titleBarWidget().move_button.click()                          # out
        app.processEvents()
        assert dock.isFloating()
        dock.titleBarWidget().move_button.click()                          # and back
        app.processEvents()
        assert not dock.isFloating() and dock.geometry().topLeft() == placed.topLeft()
        assert dock.geometry().height() == placed.height()


def test_the_layout_is_kept_for_the_next_experiment_and_reset_brings_back_the_start(opened, app, pieces):
    bench = band_shown(opened, app, pieces)
    Area = Qt.DockWidgetArea
    bench.show_panel("overview")
    bench.show_panel("ask")
    bench.panels.addDockWidget(Area.BottomDockWidgetArea, bench.docks["overview"])   # the overview under the stack
    bench.panels.addDockWidget(Area.LeftDockWidgetArea, bench.docks["spectra"])   # the spectra on the stack's left
    bench.docks["ask"].close()
    app.processEvents()
    bench = band_shown(opened, app, pieces, "Borylation")                   # another experiment, the chemist's layout
    assert bench.panels.dockWidgetArea(bench.docks["overview"]) == Area.BottomDockWidgetArea
    assert bench.panels.dockWidgetArea(bench.docks["spectra"]) == Area.LeftDockWidgetArea
    assert not bench.docks["ask"].isVisible() and bench.docks["overview"].isVisible()
    [reset] = [action for action in bench.options.actions() if action.text() == "Reset panel layout"]
    reset.trigger()
    wait_until(app, lambda: bench._sized)
    assert bench.panels.dockWidgetArea(bench.docks["overview"]) == Area.RightDockWidgetArea   # in the stack
    assert bench.panels.dockWidgetArea(bench.docks["spectra"]) == Area.RightDockWidgetArea
    assert bench.frame.dockWidgetArea(bench.docks["structures"]) == Area.LeftDockWidgetArea
    assert not bench.docks["overview"].isVisible() and not bench.docks["ask"].isVisible()   # closed again, in their places
    assert bench.docks["structures"].width() == bench.docks["structures"].minimumSizeHint().width()   # fitted
    frame._user_settings().setValue(frame.LAYOUT_KEY, b"not a layout")     # one the window cannot read: the start
    bench = band_shown(opened, app, pieces, "Suzuki")
    assert bench.frame.dockWidgetArea(bench.docks["structures"]) == Area.LeftDockWidgetArea


def stack_order(bench):
    """The open panels of the stack beside the structures, from the top."""
    docks = {name: dock for name, dock in bench.docks.items()
             if name != "structures" and not dock.isHidden() and not dock.isFloating()}
    return sorted(docks, key=lambda name: docks[name].y())


def test_a_panel_that_opens_goes_on_top_of_the_stack_whatever_opened_it(opened, app, pieces):
    """A panel that opens, whatever opened it, goes on top of the stack to the right of the structures and pushes
    the others down."""
    bench = band_shown(opened, app, pieces)
    session, Area = bench.session, Qt.DockWidgetArea
    assert stack_order(bench) == ["spectra"]
    bench.panel_buttons["peaks"].click()                                    # its switch
    app.processEvents()
    assert stack_order(bench) == ["peaks", "spectra"]
    bench.docks["scheme"].toggleViewAction().trigger()                      # the switch's action, as a menu triggers it
    app.processEvents()
    assert stack_order(bench) == ["scheme", "peaks", "spectra"]
    bench.show_panel("overview")                                            # the app itself: the tour, an opened run
    app.processEvents()
    assert stack_order(bench) == ["overview", "scheme", "peaks", "spectra"]
    bench.show_question(QDialog())                                          # a question asked anywhere
    app.processEvents()
    assert stack_order(bench) == ["ask", "overview", "scheme", "peaks", "spectra"]
    session.spectra.append({"id": "run-1", "kind": "LC-MS", "name": "LC-MS"})
    session.spectrum_selected.emit("run-1")                                 # a run chosen in the timepoint bar
    app.processEvents()
    order = ["lcms", "ask", "overview", "scheme", "peaks", "spectra"]
    assert stack_order(bench) == order and bench.docks["lcms"].y() == 0
    assert all(bench.panels.dockWidgetArea(bench.docks[name]) == Area.RightDockWidgetArea for name in order)
    assert bench.frame.dockWidgetArea(bench.docks["structures"]) == Area.LeftDockWidgetArea
    bench.show_panel("peaks")                                               # open already: each stays where it is
    session.spectrum_selected.emit("experiment-0")
    app.processEvents()
    assert stack_order(bench) == order
    bench.panels.addDockWidget(Area.BottomDockWidgetArea, bench.docks["peaks"])   # dragged under the stack, closed there
    bench.docks["peaks"].close()
    bench.show_panel("ask")                                                 # scrolled to, as its title bar is when clicked
    app.processEvents()
    bench.docks["ask"].titleBarWidget().move_button.click()                 # and one closed out of the window
    app.processEvents()
    bench.docks["ask"].titleBarWidget().close_button.click()
    app.processEvents()
    bench.panel_buttons["peaks"].click()
    bench.panel_buttons["ask"].click()
    app.processEvents()
    order = ["ask", "peaks", "lcms", "overview", "scheme", "spectra"]
    assert stack_order(bench) == order and not bench.docks["ask"].isFloating()
    assert bench.panels.dockWidgetArea(bench.docks["peaks"]) == Area.RightDockWidgetArea
    bench = band_shown(opened, app, pieces, "Borylation")                   # the next experiment: the stack as it was left
    assert stack_order(bench) == order


class Plot(QWidget):
    """The viewer's stand-in: it takes the wheel for itself, as a plot that zooms does."""

    def __init__(self, session):
        super().__init__()
        self.turns = 0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        self.turns += 1
        event.accept()


def wheel(app, widget, place=None, notches=-1):
    """The wheel turned one notch towards the chemist (or ``notches``; away is positive), the pointer over ``place`` in
    ``widget`` (its middle). Qt offers the mouse's own wheel to the widget under the pointer and then to each widget it
    is in until one takes it, but does not pass on a wheel event a program sends: it is passed on here."""
    place = QPointF(widget.rect().center() if place is None else place)
    while widget is not None:
        event = QWheelEvent(place, widget.mapToGlobal(place), QPoint(), QPoint(0, 120 * notches), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        event.ignore()
        if QApplication.sendEvent(widget, event) and event.isAccepted() or widget.isWindow():
            break
        place, widget = place + QPointF(widget.pos()), widget.parentWidget()
    app.processEvents()


def test_a_stack_higher_than_the_window_scrolls_beside_the_structures(opened, app, pieces):
    """A stack that runs off the page scrolls. Without the scrolling, with every panel open the
    window had grown to 1334 px, past a laptop's screen, around panels squeezed to their title bars (95 to 177 px)."""
    pieces["nmr_viewer"] = SimpleNamespace(NMRViewer=Plot)
    bench = band_shown(opened, app, pieces)
    opened.resize(1280, 700)
    bar, view = bench.scroll.verticalScrollBar(), bench.scroll.viewport()
    wait_until(app, lambda: view.height() < 600 and not bench._stills)
    assert bar.maximum() == 0 and not bar.isVisible()                       # two panels fit: nothing to scroll
    stack = ("lcms", "peaks", "ask", "scheme", "overview")
    for name in stack:
        bench.panel_buttons[name].click()
        app.processEvents()
    wait_until(app, lambda: bar.maximum() > 0)
    assert opened.height() == 700 and opened.minimumSizeHint().height() <= 700    # the window stays on the screen
    assert bar.isVisible() and bar.value() == 0
    assert all(bench.docks[name].widget().height() >= frame.PANEL_LEAST for name in (*stack, "spectra"))
    assert bench.panels.height() == bar.maximum() + view.height() and bench.panels.width() == view.width()
    structures = bench.docks["structures"]
    assert structures.height() == bench.scroll.height()         # beside the page, not in it: as high as what is seen

    wheel(app, bench.docks["overview"].titleBarWidget())                    # over a title bar: the page scrolls
    down = bar.value()
    assert down > 0
    between = bench.docks["overview"].geometry().bottomLeft() + QPoint(40, 4)
    assert bench.panels.childAt(between) is None                            # the gap between two panels
    wheel(app, bench.panels, between)
    assert bar.value() > down
    bar.setValue(bar.maximum())                                             # the spectra, open the longest, at the foot
    app.processEvents()
    assert bench.nmr.visibleRegion().boundingRect().height() == bench.nmr.height()
    wheel(app, bench.nmr, notches=1)                    # over the plot, the way the page could go: the plot's own
    assert bench.nmr.turns == 1 and bar.value() == bar.maximum()
    wheel(app, bench.docks["spectra"].titleBarWidget(), notches=1)          # the same turn over its title: the page
    assert bench.nmr.turns == 1 and bar.value() < bar.maximum()
    bar.setValue(bar.maximum())
    assert structures.isVisible() and structures.visibleRegion().boundingRect().height() == structures.height()
    bench.nmr.setFocus()
    bench._hold_still()                                 # the panels as pictures, as while a separator is dragged
    assert QApplication.focusWidget() is not bench.nmr  # hidden under its picture, the plot loses the keys
    wait_until(app, lambda: not bench._stills)
    assert bar.value() == bar.maximum()                 # and the page did not follow them to another panel

    bench.docks["ask"].close()
    app.processEvents()
    bar.setValue(bar.maximum())
    bench.show_question(QDialog())                                          # the app opens a panel: on top, and in view
    app.processEvents()
    assert stack_order(bench)[0] == "ask" and bar.value() == 0
    bar.setValue(bar.maximum())
    bench.show_panel("ask")                                                 # open, but scrolled away: brought into view
    app.processEvents()
    ask = bench.docks["ask"]
    assert bar.value() <= ask.y() and ask.geometry().bottom() < bar.value() + view.height()
    for name in ("lcms", "peaks", "ask", "scheme", "overview"):             # closed again: the page fits, the bar goes
        bench.docks[name].close()
    wait_until(app, lambda: bar.maximum() == 0 and not bar.isVisible())
    assert bench.docks["spectra"].height() == view.height()


def test_a_selected_lcms_run_or_spectrum_opens_its_panel(opened, app):
    session = FakeSession(kinds=("1D",))
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    assert not hasattr(bench, "switch")                                    # no NMR / LC-MS / Both switch: the panels
    assert bench.docks["spectra"].isVisible()
    session.spectra.append({"id": "run-1", "kind": "LC-MS", "name": "LC-MS"})
    session.changed.emit("spectra")
    session.spectrum_selected.emit("run-1")
    app.processEvents()
    assert bench.docks["lcms"].isVisible()
    session.spectrum_selected.emit("experiment-0")
    app.processEvents()
    assert bench.docks["spectra"].isVisible()
    bench.docks["lcms"].close()                                            # a closed panel opens again to show it
    session.spectrum_selected.emit("run-1")
    app.processEvents()
    assert bench.docks["lcms"].isVisible()


def test_an_experiment_with_only_an_lcms_run_opens_the_lc_panel(opened, app):
    opened.show_session(FakeSession(kinds=("LC-MS",)))
    opened.show()
    app.processEvents()
    assert opened.bench.docks["lcms"].isVisible()


def test_a_closed_panel_is_built_when_first_shown(opened, app, pieces):
    """Built on first open: the chromatography viewer, the peaks and the overview start closed and
    were built at every opening, 0.3-1 s each on a large crude. Each is built the first time its panel is shown; one
    open in the layout the chemist left is built with the rest, before the window shows."""
    bench = band_shown(opened, app, pieces)
    assert bench.lc is None and bench.peak_table is None and bench.next_steps is None and "overview" not in bench.tabs
    bench.show_panel("lcms")
    bench.panel_buttons["overview"].click()
    app.processEvents()
    assert bench.lc is not None and bench.lc.isVisible() and bench.peak_table is None
    assert bench.next_steps is not None and "overview" in bench.tabs
    bench.save_layout()
    reopened = frame.Bench(FakeSession())                                    # not shown
    assert reopened.lc is not None and reopened.next_steps is not None and reopened.peak_table is None
    reopened.deleteLater()


def test_the_line_above_the_bank_closes_and_comes_back_with_a_new_step_or_an_analysis(opened, app):
    session = FakeSession()
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    assert bench.notice.isVisible() and bench.notice.close_button.isVisible()
    bench.notice.close_button.click()
    assert not bench.notice.isVisible()
    session.changed.emit("structures")                                     # the same step: stays closed
    assert not bench.notice.isVisible()
    session.spectra = []                                                   # another step: said again
    session.changed.emit("spectra")
    assert bench.notice.isVisible() and bench.notice.text().startswith("Add the spectra")
    bench.notice.close_button.click()
    bench.analyse.click()
    session.finished.emit()                                                # an analysis ends: said again
    assert bench.notice.isVisible() and bench.notice.text().startswith("Finished")


def test_analysing_covers_the_bank_with_the_throbber_and_hands_over_with_a_sentence_and_a_fade(opened, app):
    session = FakeSession()
    opened.show_session(session)
    opened.show()
    bench = opened.bench

    def rows(*described):
        from reactionnmr.result_text import WORDS
        return [{"id": name, "origin": origin, "result": state and {"word": WORDS[state], "state": state}} for name, origin, state in described]

    earlier = [("a", "scheme", "found"), ("b", "scheme", "found"), ("c", "suggested by the app", "tentative")]
    session.rows = rows(*earlier)                                    # listed before the analysis, one of them suggested
    bench.analyse.click()
    assert session.calls == ["analyse"] and bench.running
    assert bench.cover.isVisible() and not bench.bank_column.isEnabled()
    assert not bench.analyse.isEnabled() and not bench.report.isEnabled() and bench.cancel.isEnabled()
    assert bench.throbber._frames.isActive()
    # at a screen's rate from a precise timer: a coarse 33 ms one fired 21 times a second on Windows
    assert bench.throbber._frames.interval() <= 17 and bench.throbber._frames.timerType() == Qt.TimerType.PreciseTimer
    session.progress.emit("Predicting the spectra of 12 structures", .4)
    assert bench.throbber.sentence.text() == "Predicting the spectra of 12 structures" and bench.throbber.canvas.fraction == .4
    session.progress.emit("Asking about what is still unexplained", -1.)     # a later stage that cannot say how far it is
    assert bench.throbber.sentence.text() == "Asking about what is still unexplained" and bench.throbber.canvas.fraction == .4
    session.progress.emit("Comparing the 2 structures it suggested", .2)     # or that starts its own count
    assert bench.throbber.canvas.fraction == .4
    session.progress.emit("Measuring the amounts", .9)
    assert bench.throbber.canvas.fraction == .9
    session.rows = rows(*earlier, ("d", "suggested by the app", "not_found"),
                        ("e", "suggested by the consultation", "apart"), ("f", "drawn", None))
    session.said = ["The COSY spectrum was left out: its solvent is not known."]
    session.finished.emit()
    assert bench.notice.text() == (
        "Finished: 2 found, 2 possibly there. 2 suggested structures were added: keep the ones you "
        "believe, dismiss the rest.\nThe COSY spectrum was left out: its solvent is not known.\n" + frame.FLASK_WHERE)
    assert bench.docks["overview"].isHidden()                         # said where the results are, not opened
    assert bench.notice.isVisible() and bench.notice.property("role") == "subject"
    assert bench.bank_column.isEnabled() and bench.analyse.isEnabled() and not bench.running
    assert bench.cover.isVisible()                                   # fading, not gone at once
    wait_until(app, lambda: not bench.cover.isVisible())
    assert not bench.throbber._frames.isActive()                    # nothing is drawn once it is off screen

    bench.analyse.click()                                            # a second run starts from a clean bank side
    assert bench.cover.isVisible() and bench.throbber.sentence.text() == "Starting"
    assert bench.cover.geometry().contains(bench.notice.geometry())           # the line stays, under the throbber
    assert bench.throbber.canvas.fraction == -1                      # the axis starts empty again
    bench.cancel.click()
    assert session.calls[-1] == "cancel" and not bench.cancel.isEnabled() and bench.throbber.sentence.text() == "Stopping"
    session.said = []
    session.failed.emit("The analysis was stopped.")
    assert bench.notice.text() == "The analysis was stopped." and bench.notice.property("role") == "note"
    wait_until(app, lambda: not bench.cover.isVisible())
    bench.analyse.click()
    session.failed.emit("No structure could be predicted.")
    assert bench.notice.text() == "No structure could be predicted." and bench.notice.property("role") == "warning"


def test_an_analysis_from_lc_ms_only_says_so_in_the_finished_line(opened, app):
    session = FakeSession()
    session.lcms_headline = lambda: "Finished, analyzed from LC-MS only: 1 mass seen, 1 mass not seen."
    opened.show_session(session)
    opened.show()
    opened.bench.analyse.click()
    session.finished.emit()
    assert opened.bench.notice.text() == ("Finished, analyzed from LC-MS only: 1 mass seen, 1 mass not seen.\n"
                                          + frame.FLASK_WHERE)


def test_print_report_shows_the_report_in_the_window_and_leads_back(opened, app):
    opened.show_session(FakeSession())
    opened.show()
    bench = opened.bench
    bench.report.click()
    assert bench.report.text() == "Back to the spectra" and not bench.analyse.isEnabled()      # at once, on the click
    wait_until(app, lambda: bench.body.currentWidget() is bench.report_view)
    bench.report.click()
    assert bench.body.currentWidget() is bench.work and bench.report.text() == "Print report" and bench.analyse.isEnabled()


def test_the_report_is_shown_only_once_it_is_laid_out_so_it_never_flashes_empty(opened, app, pieces):
    state = {"busy": True, "refreshed": 0}

    class Report(QWidget):
        def __init__(self, session):
            super().__init__()

        def refresh(self):
            state["refreshed"] += 1

        def busy(self):
            return state["busy"]

    pieces["report_view"] = SimpleNamespace(ReportView=Report)
    opened.show_session(FakeSession())
    opened.show()
    bench = opened.bench
    bench.report.click()
    for _ in range(10):
        app.processEvents()
        time.sleep(.01)
    # Laid out at its real size under the spectra, which are still what is on screen.
    report = bench.report_view
    assert report.isVisible() and bench.body.currentWidget() is bench.work and bench.work.isVisible()
    assert report.geometry() == bench.work.geometry() and bench.work.testAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    assert bench.report.text() == "Back to the spectra"
    state["busy"] = False
    wait_until(app, lambda: bench.body.currentWidget() is report)
    assert not bench.work.isVisible()
    bench.report.click()                                      # back
    assert bench.body.currentWidget() is bench.work and not report.isVisible()
    state["busy"] = True
    bench.report.click()
    bench.report.click()                                      # back again before it came to the front
    state["busy"] = False
    for _ in range(10):
        app.processEvents()
        time.sleep(.02)
    assert bench.body.currentWidget() is bench.work and not report.isVisible()
    assert bench.report.text() == "Print report"


def test_consult_shows_for_copy_and_paste_only_and_analyses_what_a_reply_added(opened, app, pieces):
    shown = []

    class Dialog(QObject):
        suggested = Signal(list)

        def __init__(self, session):
            super().__init__()

        def exec(self):
            shown.append(self)
            self.suggested.emit(["candidate-9"])

        def setAttribute(self, *_):
            pass

        def show(self):                                      # opened by itself: not modal, and answered later
            shown.append(self)

    widgets = pieces["consult_widgets"] = SimpleNamespace(
        mode=lambda: "key", chosen=lambda: "key", stored_key=lambda: "a key", ConsultDialog=Dialog,
        CHOICES=(("key", "API key"), ("paste", "Copy and paste")),
        route_line=lambda: "Consultation: with the LLM")
    session = FakeSession()
    opened.show_session(session)
    opened.show()
    assert not opened.bench.consult.isVisible()              # with a key the consultation runs inside the analysis
    widgets.mode = lambda: "paste"
    opened.show_start()
    opened.open_experiment(session.path)                     # back from the start screen, where the choice is made
    assert opened.bench.consult.isVisible()
    opened.bench.consult.click()
    # the pasted reply is kept at once, and what it added is compared without asking again
    assert session.calls == ["analysis recorded", "analyse without consulting, search after"]
    assert opened.bench.running and not opened.bench.consult.isEnabled()
    widgets.chosen = lambda: "paste"
    session.finished.emit()                                  # the analysis the reply started: not asked again
    app.processEvents()
    assert len(shown) == 1
    opened.bench.analyse.click()                             # Quick analysis by copy and paste opens the question
    session.finished.emit()
    app.processEvents()
    assert len(shown) == 2


def test_the_line_above_the_bank_says_the_next_step_and_goes_once_the_analysis_is_up_to_date(opened, app):
    session = FakeSession(kinds=())
    session.drawn = None
    opened.show_session(session)
    opened.show()
    bench = opened.bench

    def said(change="structures"):
        session.changed.emit(change)
        return bench.notice.text() if bench.notice.isVisible() else ""

    assert said() == "Add the spectra: drop the sample's folder on the window."
    session.spectra = [{"id": "experiment-0", "kind": "1D", "name": "1H"}]
    assert said("spectra") == frame.NO_SCHEME_WARNING + " Click Quick analysis to see what is in the mixture."
    assert bench.notice.property("role") == "warning"                       # analyzing is allowed, under a warning
    session.rows = [{"id": "a", "origin": "drawn", "result": None}]          # a drawn structure: still no scheme
    assert said().startswith(frame.NO_SCHEME_WARNING)
    session.drawn = {"reactants": ["CCO"], "reagents": [], "solvents": [], "products": ["CC=O"], "source": ""}
    assert said() == "Nothing is analyzed yet. Click Quick analysis to see what is in the mixture."

    bench.show_panel("overview")                                             # opened by the chemist
    bench.analyse.click()                                                    # while it runs the line waits under the throbber
    session.rows = [{"id": "a", "origin": "drawn", "result": {"word": "Found", "state": "found", "stale": False}}]
    assert said("results") == "Nothing is analyzed yet. Click Quick analysis to see what is in the mixture."
    session.finished.emit()
    assert bench.docks["overview"].isVisible()                 # an open overview stays open, and needs no pointer
    assert bench.notice.text() == "Finished: 1 found." and bench.notice.property("role") == "subject"
    assert said("assignments") == "Finished: 1 found." == said("structures")      # up to date: what it ended with stays
    session.rows.append({"id": "b", "origin": "drawn", "result": {"word": "Not checked", "state": "not_checked", "stale": True}})
    session.rows[0]["result"]["stale"] = True                                # a structure was added since
    assert said() == "The structures or spectra have changed since the analysis. Analyze again to update the results."
    assert bench.notice.height() < 3 * bench.notice.label.fontMetrics().height()   # one slim line, not a two-line box
    for row in session.rows:
        row["result"]["stale"] = False
    # Nothing left to do: the line goes, and takes no room at the top.
    assert said("results") == "" and bench.notice.isHidden()


def test_the_consultation_route_is_a_labelled_menu_and_the_sentence_after_an_analysis_says_what_it_did(
        opened, app, pieces, monkeypatch):
    class Setting(QWidget):
        changed = Signal(str)

    state = {"chosen": "paste", "key": None, "dialogs": 0, "consulted": 0}
    words = {"key": "with the LLM", "paste": "by copy and paste"}

    def mode():
        return "paste" if state["chosen"] == "key" and not state["key"] else state["chosen"]

    def route_line():
        return "Consultation: " + ("no key stored" if (state["chosen"], mode()) == ("key", "paste") else words[mode()])

    pieces["consult_widgets"] = SimpleNamespace(
        CHOICES=(("key", "API key"), ("paste", "Copy and paste")),
        chosen=lambda: state["chosen"], mode=mode, stored_key=lambda: state["key"], ConsultSetting=Setting,
        choose=lambda route: state.update(chosen=route), route_line=route_line, over_limit=lambda: False,
        ConsultDialog=lambda session: SimpleNamespace(suggested=SimpleNamespace(connect=lambda slot: None), setAttribute=lambda *_: None,
                                                      show=lambda: state.update(consulted=state["consulted"] + 1)))
    monkeypatch.setattr(frame.QDialog, "exec", lambda dialog: state.update(dialogs=state["dialogs"] + 1))
    session = FakeSession()
    opened.show_session(session)
    opened.show()
    bench = opened.bench

    def analysed(*remarks):
        """The line above the bank after one analysis that ended with these remarks."""
        session.said = list(remarks)
        bench.analyse.click()
        assert not bench.route.isEnabled()                           # the route cannot change under a running analysis
        session.finished.emit()
        return [line for line in bench.notice.text().split("\n")[1:] if line != frame.FLASK_WHERE]

    def picked(route):
        bench.routes[route].trigger()                                # the chemist chooses it in the menu
        assert bench.route.toolTip().startswith(route_line())               # the whole line in the tooltip
        return bench.route.toolTip().splitlines()[0], [name for name, action in bench.routes.items() if action.isChecked()]

    assert bench.route.isVisible() and bench.route.text() == "Copy and paste" and bench.routes["paste"].isChecked()
    assert bench.route.toolTip().startswith("Consultation: by copy and paste")
    assert [action.text() for action in bench.route.menu().actions() if not action.isSeparator()] == [
        "API key", "Copy and paste", "Key and what is sent…"]   # only these two
    assert picked("key") == ("Consultation: no key stored", ["key"]) and state["dialogs"] == 1     # shown where the key goes
    assert analysed() == ["The consultation was not used: no API key is stored."]
    assert picked("paste") == ("Consultation: by copy and paste", ["paste"]) and bench.consult.isVisible()
    assert bench.route.text() == "Copy and paste"
    assert analysed("9 of 9 compounds predicted.") == [
        "9 of 9 compounds predicted.", "The consultation is by copy and paste: Consult shows the question to copy."]
    app.processEvents()
    assert state["consulted"] == 2   # the question to copy is opened at once: also after the key route without a key
    state["key"] = "a stored key"
    assert picked("key") == ("Consultation: with the LLM", ["key"]) and state["dialogs"] == 1
    assert not bench.consult.isVisible() and bench.route.text() == "API key"
    from reactionnmr import ai_services
    ai_services.choose("parley")                                  # another service is named on the button
    picked("key")
    assert bench.route.text() == "API key: Parley"
    ai_services.choose("anthropic")
    picked("key")
    answered = "The LLM answered: 2 structures it suggested were added."
    assert analysed(answered) == [answered]                          # the analysis says it itself; nothing is added
    bench.route.menu().actions()[-1].trigger()                       # "Key and what is sent…" shows the setting
    assert state["dialogs"] == 2


def test_opening_an_experiment_shows_the_throbber_until_every_piece_has_its_data(opened, app, pieces, tmp_path):
    from reactionnmr.example import example_path
    state = {"busy": True}

    class Viewer(QWidget):                                       # a viewer still reading its spectra
        def __init__(self, session):
            super().__init__()

        def busy(self):
            return state["busy"]

    pieces["nmr_viewer"] = SimpleNamespace(NMRViewer=Viewer)
    opened.show()
    opened.open_experiment(example_path(tmp_path / "examples"))
    assert opened.pages.currentWidget() is opened.opening and opened.bench is not None
    assert opened.opening_throbber.sentence.text() == f"Opening {opened.session.name}…"       # as the header names it
    assert opened.session.name != opened.session.path.stem                       # not the folder's internal name
    for _ in range(20):
        app.processEvents()
        time.sleep(.01)
    assert opened.pages.currentWidget() is opened.opening            # it waits while a piece is busy
    state["busy"] = False
    wait_until(app, lambda: opened.pages.currentWidget() is opened.bench)
    opened.open_experiment(opened.session.path)                      # the open one again: straight to it
    assert opened.pages.currentWidget() is opened.bench


def test_after_an_analysis_lists_structures_the_comparison_runs_with_its_search_after_the_result(opened, app, pieces):
    """The Analysis listed structures: the app's own comparison judges them with no model asked, and its search for
    structures runs after the result is shown (``later``), not before it as in a whole analysis (73 of a crude's 174 s)."""
    pieces["consult_widgets"] = SimpleNamespace(mode=lambda: "key", chosen=lambda: "key")
    session = FakeSession()
    opened.show_session(session)
    opened.bench._detailed_kept({"added": ["candidate-1"]})
    assert session.calls[-2:] == ["analysis recorded", "analyse without consulting, search after"]
    assert opened.bench.running


def test_over_the_monthly_limit_the_frame_asks_before_an_analysis_spends_anything(opened, app, pieces):
    asked, estimated = [], []
    state = {"over": False, "yes": False}
    pieces["consult_widgets"] = SimpleNamespace(
        CHOICES=(("key", "API key"), ("paste", "Copy and paste")),
        mode=lambda: "key", chosen=lambda: "key", stored_key=lambda: "a key", route_line=lambda: "Consultation: with the LLM",
        over_limit=lambda: state["over"],
        analysis_estimate=lambda store: estimated.append(True) or {"words": "about 4–19 cents"},
        confirm_spend=lambda parent, words: asked.append(words) or state["yes"])
    session = FakeSession()
    session.store = "the experiment's store"
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    bench.analyse.click()                                    # under the limit: straight on, nothing estimated
    assert bench.running and not asked and not estimated
    session.finished.emit()
    state["over"] = True
    bench.analyse.click()                                    # over it, and the chemist says no: analyzed without
    assert asked == ["about 4–19 cents"] and bench.running
    assert session.calls[-1] == "analyse without consulting"
    session.finished.emit()
    assert "past the monthly limit" in bench.notice.text()
    state["yes"] = True
    bench.analyse.click()                                    # and yes
    assert bench.running and len(asked) == 2 and session.calls[-1] == "analyse"


def test_the_route_control_shows_what_an_analysis_with_the_key_would_cost(opened, app, pieces, monkeypatch, tmp_path):
    import threading

    from reactionnmr.store import Store
    from reactionnmr.ui.workbench import runner
    Store(tmp_path).close()   # an experiment, whose revision keys the kept estimate
    threads, mode = [], {"now": "key"}
    def estimate(folder):     # the process of its own the estimate is worked out in
        threads.append(threading.current_thread() is threading.main_thread())
        return {"words": "about 4–19 cents", "basis": "First look: 4 cents"}
    monkeypatch.setattr(runner, "estimate", estimate)
    pieces["consult_widgets"] = SimpleNamespace(
        CHOICES=(("key", "API key"), ("paste", "Copy and paste")),
        mode=lambda: mode["now"], chosen=lambda: mode["now"], stored_key=lambda: "a key", choose=lambda route: mode.update(now=route),
        route_line=lambda: "Consultation: with the LLM")
    session = FakeSession()
    session.path = tmp_path
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    wait_until(app, lambda: " · about 4–19 cents" in bench.route.toolTip())
    assert threads and not any(threads) and "First look: 4 cents" in bench.route.toolTip()     # worked out off the window's thread
    frame.estimates().ready.emit("another experiment", {"words": "$9", "basis": ""})   # a late answer for another one
    app.processEvents()
    assert "4–19 cents" in bench.route.toolTip().splitlines()[0]
    asked = len(threads)
    done = []
    frame.estimates().ready.connect(lambda folder, found: done.append(found))
    frame.estimates().request(str(tmp_path))                  # the experiment unchanged: the kept answer, no process
    wait_until(app, lambda: done)
    assert len(threads) == asked and done[-1]["words"] == "about 4–19 cents"
    (tmp_path / "analysis.sqlite").unlink()                   # the experiment is gone
    bench._ask_cost()                                         # an estimate that fails takes the amount away
    wait_until(app, lambda: bench.route.toolTip().splitlines()[0] == "Consultation: with the LLM")
    bench.pick_route("paste")                                # nothing is spent by copy and paste: no amount
    assert bench.route.toolTip().splitlines()[0] == "Consultation: with the LLM" and bench.route.text() == "Copy and paste"


def test_files_handed_to_the_workbench_reach_the_session(opened, app):
    session = FakeSession()
    opened.show_session(session)
    opened.bench.take_paths(["C:/data/crude", "C:/data/scheme.cdxml"])
    assert session.calls == [("import", ["C:/data/crude", "C:/data/scheme.cdxml"])]


def test_the_shipped_example_opens_in_the_frame_with_every_piece_that_is_built(app, tmp_path, monkeypatch):
    """The one test on the real session and the real pieces: a piece that does not fit its slot fails here."""
    from reactionnmr.ui.workbench.session import example
    monkeypatch.setattr(frame, "REPORT_PATIENCE_MS", 60_000)   # the example's report takes longer to lay out than the app waits
    window = frame.Workbench()
    try:
        window.show_session(example(tmp_path / "example"))
        window.show()
        app.processEvents()
        bench = window.bench
        assert window.pages.currentWidget() is bench and bench.title.text() == window.session.name
        assert bench.docks["spectra"].isVisible()
        assert bench.bank.isVisible() and bench.timepoints.isVisible()
        bench.report.click()
        wait_until(app, lambda: bench.body.currentWidget() is bench.report_view, 60)
        assert not bench.report_view.busy()                  # in front once laid out, not empty
        bench.report.click()
        assert bench.nmr.isVisible()
        # a selected switch is underlined and has a light shading behind its text: the switch of an open panel
        # against that of a closed one, beside the text
        drawn = bench.grab().toImage()
        switches = [button for button in bench.findChildren(QToolButton) if button.property("role") == "tab" and button.isVisible()]
        beside = {button.isChecked(): drawn.pixelColor(button.mapTo(bench, QPoint(5, button.height() // 2))) for button in switches}
        assert beside[True].lightness() < beside[False].lightness() and beside[True].lightness() > 215       # light
        # and a clear arrow leads back to the start screen: first in the header, with a key
        assert bench.back.x() < bench.experiments.x() and bench.back.text() == "Start screen" and not bench.back.icon().isNull()
        assert bench.back.shortcut().toString() == "Alt+Left"
        bench.back.click()
        assert window.pages.currentWidget() is window.start and window.session is not None
    finally:
        window.close()
        app.processEvents()
    assert window.session is None


def test_esc_clears_every_mark_of_the_selection_wherever_the_keys_are(app, tmp_path):
    """A selected peak's band, circle and shift, the cross-hair's readout, a search's line, lit
    atoms and atoms picked for an assignment all go at Esc, with the keys in the bank, on the spectrum, on the
    timepoint bar or nowhere at all."""
    from PySide6.QtTest import QTest
    from reactionnmr.ui.workbench.session import example
    window = frame.Workbench()
    try:
        window.show_session(example(tmp_path / "example"))
        window.show()
        window.activateWindow()
        wait_until(app, lambda: not window._busy_pieces())
        session, bench = window.session, window.bench
        viewer, bank = bench.nmr, bench.bank
        wait_until(app, bank.scroll.isVisible, 30)   # the list is handed over after the throbber; hidden, it takes no keys
        compound = session.structures()[0]["id"]

        def draw_everything():
            viewer.show_spectrum(session.selected_spectrum())
            session.select_peak(viewer.active_id, {"ppm": 7.26})   # the band, its circle and its bold shift
            session.highlight_atoms(compound, [0])                 # atoms lit in the bank and on the spectrum
            bank.picked = (compound, [0])                          # atoms picked for an assignment
            for line in viewer._cross:
                line.show()                                        # the pointer's readout at the axis
            viewer._say("A peak at 7.26 ppm. Analyze to include it.")
            app.processEvents()
            assert viewer.selected and viewer.highlight[1] and any(line.isVisible() for line in viewer._cross)
            assert not viewer.notice.isHidden() and bank.picked[1]
            assert any(type(item).__name__ == "LinearRegionItem" for item in viewer._mark_items)

        def everything_gone():
            app.processEvents()
            assert viewer.selected is None and viewer.highlight == ("", frozenset()) and viewer.distances == []
            assert not any(line.isVisible() for line in viewer._cross) and viewer.notice.isHidden()
            assert not any(type(item).__name__ == "LinearRegionItem" for item in viewer._mark_items)
            assert bank.picked == ("", []) and bank.peak == ("", None)

        for where in (bank.scroll, viewer.canvas, bench.timepoints, None):
            draw_everything()
            if where is None:
                focused = QApplication.focusWidget()
                if focused is not None:
                    focused.clearFocus()
                QTest.keyClick(window, Qt.Key.Key_Escape)
            else:
                def keys_are_there():   # offscreen, the window is left inactive when the amounts measured in the
                    window.activateWindow()   # background arrive and the list is put again; a desktop gives it back
                    where.setFocus()
                    app.processEvents()
                    return QApplication.focusWidget() is where or where.isAncestorOf(QApplication.focusWidget())
                wait_until(app, keys_are_there, 60)
                QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
            everything_gone()
    finally:
        window.close()
        app.processEvents()


def test_the_app_opens_the_workbench_and_its_smoke_report_names_every_piece(app, tmp_path):
    """The packaged check reads this report: no placeholder, the example's counts, and an experiment left as it was."""
    import json
    from reactionnmr.app import main
    from reactionnmr.example import unpack_example
    from reactionnmr.store import Store
    project = unpack_example(tmp_path / "example.rnmr")
    with Store(project) as store:
        revision = store.revision
    assert main([str(project), "--smoke-test", "--smoke-output", str(tmp_path / "opened.json")]) == 0
    report = json.loads((tmp_path / "opened.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2 and report["page"] == "workbench" and report["placeholders"] == []
    assert (report["structure_count"], report["spectrum_count"], report["timepoint_count"]) == (33, 9, 4)
    assert report["buttons"][0] == "Quick analysis" and report["buttons"][-1] == "Print report"
    assert report["options"] == ["Reduce motion", "Clear the analysis…", "Undo clear", "Observed masses…", "Residual-solvent peak…",
                                 "Setup diagnostics…", "Reset panel layout", "About Shift Happens…", "Interactive tour…", "User guide…", "Acknowledgements…"]
    assert report["revision"] == revision and report["data_integrity"]["missing"] == []
    assert (tmp_path / "opened.png").is_file()
    assert main(["--smoke-test", "--smoke-output", str(tmp_path / "start.json")]) == 0
    report = json.loads((tmp_path / "start.json").read_text(encoding="utf-8"))
    assert report["page"] == "start" and report["placeholders"] == [] and "structure_count" not in report


def test_options_take_typed_masses_and_the_residual_solvent_peak_and_wait_while_an_analysis_runs(opened, app, monkeypatch):
    from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QLineEdit, QRadioButton
    from reactionnmr.ui.workbench import options
    session = FakeSession()
    session.picked = []
    session.selected_spectrum = lambda: "experiment-0"
    session.solvent_peak = lambda experiment_id: {"ppm": 7.26, "by": "app", "expected_ppm": 7.26, "choices": [
        {"ppm": 7.26, "lines": 1, "snr": 80., "offset_ppm": 0.}, {"ppm": 7.31, "lines": 1, "snr": 40., "offset_ppm": -.05}]}
    session.set_solvent_peak = lambda experiment_id, ppm: session.picked.append((experiment_id, ppm))
    opened.show_session(session)
    opened.show()
    bench = opened.bench

    def typed(dialog):                                              # the chemist types two masses and a tighter tolerance
        dialog.findChild(QLineEdit).setText("163.1, 185.08 and 347")
        dialog.findChild(QDoubleSpinBox).setValue(.01)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(options.QDialog, "exec", typed)
    options.observed_masses(bench, session)
    assert session.settings == {"observed_mz": [163.1, 185.08, 347.0], "mz_tolerance_da": .01, "ms_polarity": "+"}
    session.spectra.append({"id": "run-1", "kind": "LC-MS", "name": "LC-MS"})       # with a run, its masses are not typed over
    monkeypatch.setattr(options.QDialog, "exec", lambda dialog: (dialog.findChild(QLineEdit).isReadOnly()
                                                                 and QDialog.DialogCode.Accepted))
    session.settings["observed_mz"] = [107.0]
    options.observed_masses(bench, session)
    assert session.settings["observed_mz"] == [107.0]

    def other(dialog):                                              # the second signal is the solvent
        dialog.findChildren(QRadioButton)[1].setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(options.QDialog, "exec", other)
    options.solvent_peak(bench, session)
    assert session.picked == [("experiment-0", 7.31)]

    named = {action.text(): action for action in bench.options.actions()}
    bench.analyse.click()
    assert not named["Observed masses…"].isEnabled() and not named["Setup diagnostics…"].isEnabled()
    assert named["Reduce motion"].isEnabled()
    session.finished.emit()
    assert named["Observed masses…"].isEnabled()


def test_an_experiment_is_exported_from_the_experiments_menu_and_an_exported_one_opened_from_it(app, tmp_path, monkeypatch, isolated_settings):
    from PySide6.QtWidgets import QFileDialog
    from reactionnmr.ui.workbench import release
    from reactionnmr.ui.workbench.session import example
    archive = tmp_path / "handed on" / "Tarragon"                       # the suffix is added
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda parent, title, *a, **k: asked.append(title) or (str(archive), "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(archive) + ".shexp", "")))
    monkeypatch.setattr(release, "build_commit", lambda: "1a2b3c")
    window = frame.Workbench()
    try:
        window.show_session(example(tmp_path / "example", "tarragon"))
        window.show()
        first = window.session.path
        named = {action.text(): action for action in window.bench.experiments_menu.actions()}
        assert [text for text in named if text] == ["Export experiment…", "Export interactive HTML…", "Open an exported experiment…",
                                                    "Start screen"]
        named["Export experiment…"].trigger()
        assert re.fullmatch(r"Export “Tarragon extract fraction \(published\)”: \d+ MB, the file is this size or smaller", asked[0])
        wait_until(app, lambda: (tmp_path / "handed on" / "Tarragon.shexp").is_file(), 30)
        monkeypatch.setattr(release, "build_commit", lambda: "4d5e6f")   # opened by a later build
        named["Open an exported experiment…"].trigger()                # opens what it unpacked
        wait_until(app, lambda: window.session.path != first, 30)
        assert window.session.path == (isolated_settings / "analyses" / "Tarragon.rnmr").resolve()
        wait_until(app, lambda: window.pages.currentWidget() is window.bench)          # after the opening page
        assert len(window.session.structures()) == 5
        assert window.bench.notice.text() == ("Tarragon.shexp was analyzed with build 1a2b3c of Shift Happens; this is build "
                                              "4d5e6f. Quick analysis redoes the analysis with this build.")
    finally:
        window.close()
        app.processEvents()


def test_the_throbber_draws_the_exact_spectrum_of_each_spin_system(monkeypatch):
    """The throbber's spectra are physically exact, the roofing of coupled signals included."""
    def spectrum(system, shares=(1.,), within=None):
        """The lines in order of frequency, those closer than 1e-6 Hz as one: [(Hz, intensity)]."""
        frequencies, intensities = system.lines(shares)
        keep = intensities > 1e-9
        if within is not None:
            keep &= np.abs(frequencies) < within
        merged = []
        for at in np.argsort(frequencies[keep]):
            if merged and frequencies[keep][at] - merged[-1][0] < 1e-3:
                merged[-1][1] += intensities[keep][at]
            else:
                merged.append([frequencies[keep][at], intensities[keep][at]])
        return np.array(merged)

    # two coupled protons against the closed form, from first order (shifts 29 J apart) to nearly equal shifts: lines
    # at the middle +- (C +- J) / 2 with C = sqrt(difference^2 + J^2), the inner pair (1 + J / C) / 2, the outer
    # (1 - J / C) / 2 each
    for apart, j in ((200., 7.), (30., 12.), (10., 16.), (2., 16.), (.5, 8.)):
        got, c = spectrum(throbber.SpinSystem([0., apart], [(0, 1, j, 0)], 1)), np.hypot(apart, j)
        assert got[:, 0] == pytest.approx(apart / 2 + np.array([-(c + j), -(c - j), c - j, c + j]) / 2, abs=1e-9)
        assert got[:, 1] == pytest.approx(np.array([1 - j / c, 1 + j / c, 1 + j / c, 1 - j / c]) / 2, abs=1e-9)
    # protons at one shift show one line, whatever couples them
    assert spectrum(throbber.SpinSystem([0., 0., 0.], [(0, 1, -12., 0), (0, 2, -12., 0), (1, 2, -12., 0)], 1)) == pytest.approx(np.array([[0., 3.]]), abs=1e-9)
    # partners a megahertz away: n + 1 lines J apart, heights from Pascal's triangle, together one proton
    for partners, j in ((1, 7.), (3, 7.1), (6, 6.9)):
        far = throbber.SpinSystem([0.] + [1e6] * partners, [(0, other, j, 0) for other in range(1, partners + 1)], 1)
        got = spectrum(far, within=100)
        assert got[:, 0] == pytest.approx((np.arange(partners + 1) - partners / 2) * j, abs=1e-3)
        assert got[:, 1] == pytest.approx([comb(partners, k) / 2 ** partners for k in range(partners + 1)], abs=1e-4)
    for name in throbber.SEQUENCE:
        assert len(throbber.SPIN_SYSTEMS[name]) == len(throbber.TYPICAL_J[name])        # a spin system for every J set
        for choice, (protons, shift, partners, *_) in enumerate(throbber.SPIN_SYSTEMS[name]):
            system = throbber.spin_system(name, choice)
            assert system.count <= 7                                                    # 35 states a block at most
            for shares in (0., .37, 1.):       # however far the couplings are open: every proton's intensity is drawn
                frequencies, intensities = system.lines([shares] * len(partners))
                assert intensities.sum() == pytest.approx(system.count, abs=1e-9)
            # closed, the signal is one line of all its protons at its own shift
            closed = spectrum(system, [0.] * len(partners), within=1e-6)
            assert closed == pytest.approx(np.array([[0., protons]]), abs=1e-9)
            # open, with every partner at one side: the outer line at that side is the taller one, the roof. (With
            # partners at both sides each splitting leans its own way, and the nearer partner decides the outer lines.)
            sides = {place > shift for group in partners for _, place in (group if isinstance(group, tuple) else ((1, group),))}
            if len(sides) == 1:
                y = throbber._multiplet(throbber._X, throbber._STARTS[throbber.SEQUENCE.index(name)]
                                        + throbber.STEP * (len(partners) + .5), choice)
                tops = [float(y[i]) for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > .01]
                toward, away = tops[::1 if sides.pop() else -1][::len(tops) - 1]         # higher shifts are to the left
                assert toward > away * 1.005, (name, choice)
    # the roof as a chemist reads it: the doublet of a ring proton 0.17 ppm from its neighbour (68 Hz, J = 8.5 Hz)
    d = throbber._multiplet(throbber._X, throbber._STARTS[0] + throbber.STEP * 1.5, 2)
    tops = [float(d[i]) for i in range(1, len(d) - 1) if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > .01]
    assert tops == pytest.approx([(1 - 8.5 / np.hypot(68, 8.5)) / (1 + 8.5 / np.hypot(68, 8.5)), 1], abs=.005)
    monkeypatch.setitem(throbber.SPIN_SYSTEMS, "t", ((3, 1.26, (((1, 4.12),),)),))   # a triplet from one partner
    with pytest.raises(ValueError):
        throbber.spin_system.__wrapped__("t")


def test_the_throbber_runs_through_named_multiplets_and_stands_still_on_request(app):
    x, step = throbber._X, throbber.STEP

    def lines(moment, choice=0):
        """Positions and heights of the local maxima of the drawing at that moment, with that J set."""
        y = throbber._multiplet(x, moment, choice)
        tops = [i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > .01]
        return [float(x[i]) for i in tops], [float(y[i]) for i in tops]

    assert len(throbber.PHRASES) == 4 and throbber.SEQUENCE[-1] == "ddq"    # a set pattern, not a random order
    for phrase in throbber.PHRASES:
        counts = [throbber.line_count(name) for name in phrase]
        assert counts == sorted(counts)                                      # each grows to its end
    assert "s" not in throbber.SEQUENCE                                     # a named singlet would read as a stutter
    assert step == pytest.approx(1.1 / .85)                                  # a step of 1.1 slowed by 15 %
    for name, start in zip(throbber.SEQUENCE, throbber._STARTS):
        groups = throbber.couplings(name)                                    # every name parses
        for choice in range(len(throbber.TYPICAL_J[name])):                 # every common J set of the name
            js = [j for _, j in throbber.couplings(name, choice)]
            assert js == sorted(js, reverse=True)                            # largest J first
            positions, heights = lines(start + step * (len(groups) + .5), choice)   # fully open
            assert len(positions) == throbber.line_count(name), (name, choice)      # every line resolved
            assert .1 <= positions[0] and positions[-1] <= .9                # inside the axis, clear of the name
            assert max(heights) == pytest.approx(1)                          # the tallest line fills the drawing
        assert throbber.label(start + .01) == throbber.label(start + throbber.CYCLE + .01) == name
        assert lines(start + step * (len(groups) + 2) - .01)[0] == [.5]      # decoupled again
        shown = [throbber._opened(len(groups), since)[0] for since in (0, step * .3, step * (len(groups) + 1.7))]
        assert shown[0] == shown[2] == 0 < shown[1]                         # the name and J values: never on a singlet
    q, dd = (throbber._STARTS[throbber.SEQUENCE.index(name)] for name in ("q", "dd"))
    assert lines(q + step * .5)[1] == pytest.approx([1 / 3, 1, 1, 1 / 3], abs=.04)   # q is 1:3:3:1, but for the roof
    assert len(lines(dd + step * .9)[0]) == 2 and len(lines(dd + step * 1.9)[0]) == 4      # one group at a time
    assert throbber.label(throbber.STILL) == "ddq"
    with pytest.raises(ValueError):
        throbber.couplings("dx")
    # one J set drawn at random each time a name plays, and each run starts on a phrase drawn at random
    dt = throbber._STARTS[throbber.SEQUENCE.index("dt")]
    assert throbber._choice(dt + .01, None) == 0                             # the still drawing and tests: the first
    held = {throbber._choice(dt + since, 7) for since in (.01, step * 2, step * 4 - .01)}
    assert len(held) == 1                                                    # one set while the dt plays
    passes = {throbber._choice(dt + .01 + k * throbber.CYCLE, seed) for k in range(4) for seed in range(8)}
    assert passes == {0, 1, 2}                                               # all three dt sets come up
    assert [throbber.label(start + .01) for start in throbber.PHRASE_STARTS] == [phrase[0] for phrase in throbber.PHRASES]
    restarted, starts = throbber.Throbber(), set()                          # one widget, restarted as a new analysis would
    for _ in range(40):
        restarted.restart()
        starts.add(restarted._start)
    assert starts == set(throbber.PHRASE_STARTS)                             # every phrase can come first

    moving = throbber.Throbber()
    moving.resize(300, 200)
    moving.show()
    assert moving._frames.isActive()
    frames = []
    for moment in (1.0, 3.3, 8.2):
        moving.canvas.t = moment
        frames.append(moving.canvas.grab().toImage())
    assert frames[0] != frames[1] and frames[1] != frames[2]
    moving.set_still(True)
    assert not moving._frames.isActive() and moving.canvas.t == throbber.STILL
    moving.hide()
    assert not moving._seconds.isActive()


def test_clipped_text_names_words_that_do_not_fit_or_lie_outside_what_holds_them(app):
    root = QWidget()
    root.resize(300, 200)
    QLabel("fits", root).move(10, 10)
    QLabel("words that need more room than this", root).setGeometry(10, 40, 60, 20)
    QPushButton("outside", root).move(260, 70)                        # runs past the right edge of what holds it
    theme.Elided("a name of any length at all", root).setGeometry(10, 100, 60, 20)       # shortens itself: not counted
    whole = theme.Elided("XY-3-112 crude 1H.fid", root)                      # unless it must be read whole
    whole.setProperty("whole", True)
    whole.setGeometry(80, 100, 40, 20)
    QLabel("not shown", root).hide()
    areas = []
    for policy, where in ((Qt.ScrollBarPolicy.ScrollBarAsNeeded, 130), (Qt.ScrollBarPolicy.ScrollBarAlwaysOff, 165)):
        area, inside = QScrollArea(root), QWidget()
        area.setHorizontalScrollBarPolicy(policy)
        area.setGeometry(150, where, 140, 34)
        inside.setFixedSize(400, 20)
        QLabel("far to the right" if policy == Qt.ScrollBarPolicy.ScrollBarAsNeeded else "out of reach", inside).move(120, 0)
        area.setWidget(inside)
        areas.append(area)
    root.show()
    app.processEvents()
    found = frame.clipped_text(root)
    assert [(kind, words) for kind, words, _wrong in found] == [
        ("QLabel", "words that need more room than this"), ("QPushButton", "outside"),
        ("Elided", "XY-3-112 crude 1H.fid"), ("QLabel", "far to the right"),
        ("QLabel", "out of reach")]                                   # scrolling sideways cuts, as chips were once cut
    assert "60 x 20" in found[0][2] and "outside the QWidget" in found[1][2] and "ellipsis" in found[2][2]
    assert "outside the QScrollArea" in found[3][2]
    areas[0].setProperty("scrollsSideways", True)                      # a strip meant to scroll sideways
    app.processEvents()
    assert "far to the right" not in [words for _kind, words, _wrong in frame.clipped_text(root)]
    areas[0].setProperty("scrollsSideways", None)
    areas[0].setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    areas[0].widget().setFixedSize(130, 80)
    label = areas[0].widget().findChild(QLabel)
    label.setText("below")                                            # short enough for its parent in any font
    label.adjustSize()
    label.move(0, 80 - label.height())                                # out of view downwards: a list to scroll, not cut
    app.processEvents()
    assert "below" not in [words for _kind, words, _wrong in frame.clipped_text(root)]
    root.close()


@pytest.mark.parametrize("size", ((1, 1), (1600, 930)))
def test_no_word_is_cut_off_on_an_experiment_of_a_chemists_size(app, tmp_path, size):
    """Made-up, but the size of real experiments: five NMR spectra with 2D maps, an LC-MS run and 19 compounds."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from made_up_samples import big_experiment
    window = frame.Workbench()
    window.open_experiment(big_experiment(tmp_path))
    window.show()
    wait_until(app, lambda: window.pages.currentWidget() is window.bench, seconds=30)
    window.resize(*size)
    for _ in range(60):
        app.processEvents()
        time.sleep(.01)
    assert len(window.session.structures()) == 19 and {"HSQC", "HMBC", "COSY", "LC-MS"} <= {
        item.get("kind") for item in window.session.experiments()}
    assert frame.clipped_text(window) == []
    window.close()


def test_motion_is_short_and_off_entirely_with_reduced_motion(app, monkeypatch):
    """Small animations; nothing may last over about 250 ms or wait to do what a click asks."""
    assert max(theme.PRESS_MS, theme.PANEL_MS, theme.FADE_MS, frame.FADE_MS) <= 250
    monkeypatch.setattr(theme, "system_animations_off", lambda: False)
    widget = QWidget()
    widget.show()
    theme.set_reduced_motion(True)
    try:
        ended = []
        assert theme.fade(widget, False, done=lambda: ended.append(True)) is None       # at once, no animation
        assert widget.isHidden() and ended == [True] and widget.graphicsEffect() is None
        assert theme.animate(widget, b"minimumHeight", 0, 40) is None and widget.minimumHeight() == 40
    finally:
        theme.set_reduced_motion(False)
    moving = theme.fade(widget, True)
    assert moving is not None and widget.isVisible()                            # shown at once, the fade only shows it
    wait_until(app, lambda: not widget.graphicsEffect().isEnabled())            # and its effect is off when it ends
    widget.close()


def test_the_stall_watchdog_writes_where_the_window_was_held(app, tmp_path):
    from reactionnmr.ui.watchdog import StallWatchdog
    log = tmp_path / "stalls.log"
    watchdog = StallWatchdog(log, threshold_ms=150)

    def hold_the_window():                       # a click handler that does slow work on the window's thread
        time.sleep(.5)

    try:
        for _ in range(10):
            app.processEvents()
            time.sleep(.01)
        assert not log.exists()                  # nothing held, nothing written
        hold_the_window()
        for _ in range(20):
            app.processEvents()
            time.sleep(.01)
        written = log.read_text(encoding="utf-8")
        assert "the window was held" in written and "hold_the_window" in written    # with the code that held it
        assert "; memory free " in written and " MB of " in written                 # and what was free of the memory
        held = int(written.split("held ")[1].split(" ms")[0])
        assert 400 <= held <= 2000
    finally:
        watchdog.stop()


def test_no_state_of_a_control_changes_its_font(app):
    """Qt sizes a control for its regular font; words made bold by :checked or :hover are drawn into that width and
    cut at both ends (the "Reaction scheme" button was)."""
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", theme.STYLESHEET):
        if re.search(r":(checked|hover|pressed|focus|disabled|selected|on|off)\b", selector):
            assert "font" not in body, selector.strip()


@pytest.mark.parametrize("role", ("secondary", "primary", "accent", "ghost", "link", "chip", "segment", "tool", "tab", "danger"))
def test_a_pressed_button_sinks_a_pixel_and_keeps_its_size(app, role):
    """The pressed state moves the words 1 px down by its padding: the button must not change size (the layout would
    move its neighbours) and the words must move."""
    theme.apply_theme(app)
    resting, pressed = theme.set_role(QPushButton("Keep"), role), theme.set_role(QPushButton("Keep"), role)
    for button in (resting, pressed):
        button.setCheckable(True)
        button.resize(button.sizeHint())
        button.show()
    pressed.setDown(True)
    app.processEvents()
    assert resting.size() == pressed.size()
    pressed.setDown(False)       # a fresh size asked for while down is the same too
    pressed.setDown(True)
    assert pressed.sizeHint() == resting.sizeHint()

    def ink_top(button):
        grabbed = button.grab().toImage()
        image = QImage(grabbed.size(), QImage.Format.Format_RGB32)     # on white, as on a card: a state's fill is partly clear
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.drawImage(0, 0, grabbed)
        painter.end()
        background = image.pixelColor(image.width() // 2, 3)      # inside the 2 px border, above the words
        return next(y for y in range(3, image.height()) if any(
            sum(abs(a - b) for a, b in zip(image.pixelColor(x, y).getRgb(), background.getRgb())) > 200
            for x in range(image.width() // 3, 2 * image.width() // 3)))
    assert ink_top(pressed) > ink_top(resting)


def test_what_can_be_clicked_shows_the_pointing_hand(app):
    theme.apply_theme(app)
    button, chosen = QPushButton("Go"), QPushButton("Own")
    chosen.setCursor(Qt.CursorShape.ArrowCursor)
    for widget in (button, chosen):
        widget.show()
    assert button.cursor().shape() == Qt.CursorShape.PointingHandCursor
    assert chosen.cursor().shape() == Qt.CursorShape.ArrowCursor          # a widget's own choice stands


@pytest.mark.parametrize("room, fills", (((1440, 852), True), ((2560, 1392), False)))
def test_the_window_fills_a_screen_that_has_no_room_for_its_own_size(app, monkeypatch, room, fills):
    """1440 x 852 is what a 2880 x 1800 laptop at 200 % leaves beside the taskbar; the window asks for 1440 x 900."""
    monkeypatch.setattr(frame.Workbench, "screen", lambda self: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, *room)))
    window = frame.Workbench()
    try:
        window.show_fitted()
        assert window.isVisible() and window.isMaximized() == fills
    finally:
        window.close()


def test_twelve_compound_markers_differ_without_colour_and_keep_clear_of_the_result_words(app):
    first = [theme.marker(index) for index in range(12)]
    for index, one in enumerate(first):
        for other in first[index + 1:]:
            assert one.shape != other.shape or one.filled != other.filled      # never by colour alone
    assert len({theme.marker(index) for index in range(36)}) == 36 and theme.marker(36) == theme.marker(0)
    for index in range(6):                                           # one shape, solid then outlined: the colour differs too
        assert theme.marker(index).shape == theme.marker(index + 6).shape
        assert theme.marker(index).colour != theme.marker(index + 6).colour
    result_colours = {colour.lower() for colours in theme.RESULT_COLORS.values() for colour in colours}
    assert not {colour.lower() for colour in theme.MARKER_COLOURS} & result_colours
    assert {colour.lower() for colour in theme.MARKER_COLOURS} <= {colour.lower() for colour in theme.COLORS.values()}

    for index in range(12):
        picture = theme.marker_pixmap(index, "12", size=18, ratio=2).toImage()
        assert picture.width() == 50 and picture.devicePixelRatio() == 2
        colours = {picture.pixelColor(x, y).name() for x in range(0, 50, 2) for y in range(0, 50, 2)
                   if picture.pixelColor(x, y).alpha() == 255}
        assert theme.marker(index).colour.lower() in colours and "#ffffff" in colours     # the shape and its number
        assert picture.pixelColor(0, 0).alpha() == 0                                       # nothing outside the shape
        path = theme.marker_path(theme.marker(index).shape, 18)
        assert path.boundingRect().height() <= 18 * 1.3 and path.boundingRect().width() <= 18 * 1.35


def test_an_unticked_check_box_can_be_seen_on_a_white_card(app):
    theme.apply_theme(app)
    from PySide6.QtWidgets import QCheckBox
    card = theme.set_role(QWidget(), "card")
    box = QCheckBox(card)
    box.move(8, 8)
    card.resize(40, 40)
    card.show()
    app.processEvents()
    image = card.grab().toImage()

    def luminance(colour):
        parts = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
                 for value in (colour.redF(), colour.greenF(), colour.blueF())]
        return .2126 * parts[0] + .7152 * parts[1] + .0722 * parts[2]

    darkest = min(luminance(image.pixelColor(x, y)) for x in range(image.width()) for y in range(image.height()))
    assert 1.05 / (darkest + .05) >= 3            # the box's edge against white, as a control's edge should be
    card.close()


def test_no_widget_flashes_up_as_a_window_of_its_own_while_the_app_is_used(app, tmp_path):
    """Windows flashed open. A widget shown before it has a parent is a window of its own for a moment (a
    piece that called setVisible(True) in its constructor flashed a bare 720 x 140 window), so from the start screen
    through opening the example and using it, only the window, dialogs, menus, tooltips and popups may be windows."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QDialog, QMenu
    from reactionnmr.ui.workbench.session import example
    allowed = (Qt.WindowType.ToolTip, Qt.WindowType.Popup)
    flashed = []

    class Watch(QObject):
        def eventFilter(self, watched, event):
            if (event.type() == QEvent.Type.Show and isinstance(watched, QWidget) and watched.isWindow()
                    and not isinstance(watched, (frame.Workbench, QDialog, QMenu))
                    and watched.windowType() not in allowed):
                flashed.append(f"{type(watched).__name__} {watched.width()}x{watched.height()}")
            return False

    watch = Watch()
    app.installEventFilter(watch)
    try:
        window = frame.Workbench()
        window.resize(1600, 930)
        window.show()
        app.processEvents()
        window.open_experiment(example(tmp_path / "example").path)
        wait_until(app, lambda: window.pages.currentWidget() is window.bench, seconds=30)
        bench, session = window.bench, window.session
        for name in ("overview", "ask", "lcms", "spectra"):
            bench.show_panel(name)
            app.processEvents()
        bench.toggle_report()
        wait_until(app, lambda: bench.report_view is not None)
        bench.toggle_report()
        suggested = next(item for item in session.structures() if item["origin"].startswith("suggested"))
        session.remove_structure(suggested["id"])
        for _ in range(60):
            app.processEvents()
            time.sleep(.01)
    finally:
        app.removeEventFilter(watch)
    assert flashed == []
    window.close()


def test_shortcuts_are_written_the_computers_way_and_the_mac_motion_setting_is_read_safely(app, monkeypatch):
    from PySide6.QtGui import QKeySequence
    assert theme.shortcut_words(QKeySequence.StandardKey.Paste) == ("⌘V" if sys.platform == "darwin" else "Ctrl+V")
    assert theme.shortcut_words("Ctrl+Shift+Z") in ("Ctrl+Shift+Z", "⇧⌘Z")
    assert isinstance(theme.system_animations_off(), bool)
    if sys.platform != "darwin":                  # where the Objective-C runtime is missing, motion stays on, no error
        theme._mac_reduce_motion.cache_clear()
        monkeypatch.setattr(sys, "platform", "darwin")
        try:
            assert theme.system_animations_off() is False
        finally:
            monkeypatch.undo()
            theme._mac_reduce_motion.cache_clear()


def test_the_band_shows_an_analysiss_results_in_one_change_not_in_steps(opened, app):
    session = FakeSession()
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    session.changed.emit("structures")
    assert bench.docks["overview"].updatesEnabled()                           # a change with no analysis running shows at once
    bench.analyse.click()
    session.analysing = True
    session.changed.emit("structures")                           # compounds listed while it runs: held already
    assert not bench.docks["overview"].updatesEnabled()
    session.analysing = False
    session.finished.emit()
    assert not bench.docks["overview"].updatesEnabled()                       # held as the results arrive
    start = time.monotonic()
    while time.monotonic() - start < frame.BAND_QUIET_MS / 1000 * .6:
        app.processEvents()
    session.changed.emit("amounts")                              # a later step keeps it held
    wait_until(app, lambda: bench.docks["overview"].updatesEnabled(), seconds=2)
    assert time.monotonic() - start >= frame.BAND_QUIET_MS / 1000 * 1.4
    bench.analyse.click()
    session.finished.emit()
    start = time.monotonic()
    while not bench.docks["overview"].updatesEnabled() and time.monotonic() - start < 2:     # changes that never stop: let go
        session.changed.emit("results")
        app.processEvents()
        time.sleep(.01)
    # let go after the hold, well before the loop's 2 s; a loaded cluster node took 1.16 s against the old 0.3 s margin
    assert bench.docks["overview"].updatesEnabled() and time.monotonic() - start < frame.BAND_HOLD_MS / 1000 + .8


def test_clear_the_analysis_is_in_the_options_menu_asks_first_and_can_be_undone(opened, app, monkeypatch):
    asked = []

    def answer(yes):
        monkeypatch.setattr(frame.QMessageBox, "question", lambda parent, title, text, *rest: asked.append(text) or (
            frame.QMessageBox.StandardButton.Yes if yes else frame.QMessageBox.StandardButton.No))

    session = FakeSession()
    session.settings["analyzed"] = True
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    assert [action.text() for action in bench.options.actions()][2:4] == ["Clear the analysis…", "Undo clear"]
    bench.options.aboutToShow.emit()
    assert bench.clear.isEnabled() and not bench.undo_clear.isEnabled()
    answer(False)
    bench.clear.trigger()
    assert "clear" not in session.calls and "Goes:" in asked[-1] and "Stays:" in asked[-1]   # says what goes and what stays
    answer(True)
    bench.clear.trigger()
    assert session.calls == ["clear"]
    assert bench.notice.text().split("\n") == [
        "The analysis is cleared. Options > Undo clear brings it back until the next analysis.",
        "Nothing is analyzed yet. Click Quick analysis to see what is in the mixture."]
    bench.options.aboutToShow.emit()
    assert not bench.clear.isEnabled() and bench.undo_clear.isEnabled()
    bench.undo_clear.trigger()
    assert session.calls == ["clear", "undo clear"] and bench.notice.text().startswith("The cleared analysis is back.")
    bench.analyse.click()                                               # nothing is cleared while an analysis runs
    bench.options.aboutToShow.emit()
    assert not bench.clear.isEnabled() and not bench.undo_clear.isEnabled()
    bench.clear.trigger()
    assert session.calls == ["clear", "undo clear", "analyse"]
    session.finished.emit()


def test_after_an_analysis_the_chemist_is_asked_once_whether_to_widen_the_tolerance(opened, app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    session = FakeSession()
    session.answers, session.asked = [], [{"experiment_ids": ["experiment-0"], "text": "Widen the tolerance?"}]
    session.tolerance_question = lambda: session.asked.pop() if session.asked else None
    session.answer_tolerance = session.answers.append
    questions = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda parent, title, text, *args: questions.append(text) or QMessageBox.StandardButton.Yes))
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    bench.analyse.click()
    session.finished.emit()
    wait_until(app, lambda: session.answers)
    assert questions == ["Widen the tolerance?"] and session.answers == [True]
    assert session.calls == ["analyse", "analyse"]                  # a yes analyzes again with it
    session.finished.emit()
    app.processEvents()
    assert questions == ["Widen the tolerance?"]                   # asked once


def test_while_a_full_analysis_runs_the_line_above_the_bank_says_so_and_the_question_waits(opened, app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    session = FakeSession()
    question = {"experiment_ids": ["experiment-0"], "text": "Widen the tolerance?"}
    session.tolerance_question, session.answer_tolerance = lambda: question, lambda yes: None
    questions = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda parent, title, text, *args: questions.append(text) or QMessageBox.StandardButton.No))

    class Going:   # the Full analysis's window, as the workbench reads it
        lines = ["Full analysis running · Turn 3 · 2 min · about $0.40", "The rows below are the app's own until its report arrives."]

        def running(self):
            return bool(self.lines)

        def standing(self):
            return list(self.lines)

    opened.show_session(session)
    opened.show()
    bench, shown = opened.bench, []
    monkeypatch.setattr(bench, "open_detailed", lambda: shown.append("progress"))
    bench.analyse.click()                      # the app's own analysis, the run's first step
    bench.detailed_dialog = going = Going()
    session.finished.emit()
    app.processEvents()
    # not "Finished: ...", and no question: the line says the run goes on and whose the rows are, with a way to its progress
    assert bench.notice.text() == "\n".join(going.lines) and not bench.notice.isHidden() and questions == [] and not bench.running
    assert bench.notice.action.text() == "Show progress" and not bench.notice.action.isHidden()
    bench.notice.action.click()
    assert shown == ["progress"]
    going.lines[0] = "Full analysis running · Turn 4 · 3 min · about $0.60"
    bench._tell_detailed()
    assert bench.notice.text().startswith("Full analysis running · Turn 4")
    session.changed.emit("structures")         # a change meanwhile does not take the line for the next step
    app.processEvents()
    assert bench.notice.text().startswith("Full analysis running · Turn 4")
    bench.notice.dismiss()                     # closed by the chemist: it stays closed while the run goes on
    going.lines[0] = "Full analysis running · Turn 5 · 4 min · about $0.80"
    bench._tell_detailed()
    assert bench.notice.isHidden()
    going.lines = []
    bench._detailed_ended()
    assert not bench._detailed_clock.isActive()
    session.finished.emit()                    # a later analysis, none running beside it: the question is asked then
    wait_until(app, lambda: questions)
    assert questions == ["Widen the tolerance?"] and bench.notice.text().startswith("Finished") and bench.notice.action.isHidden()


def test_a_long_line_above_the_bank_starts_folded_to_its_counts_and_the_choice_is_kept(opened, app):
    session = FakeSession()
    opened.show_session(session)
    opened.resize(1440, 900)
    opened.show()
    bench = opened.bench
    banner = bench.notice
    assert not banner.fold.isVisible()                               # one line: nothing to fold
    session.rows = [{"id": "a", "origin": "drawn", "result": {"word": "Possibly", "state": "tentative"}}]
    session.said = [f"Remark {number}: a sentence of what the analysis or the consultation said." for number in range(8)]
    bench.analyse.click()
    session.finished.emit()
    wait_until(app, lambda: not bench.cover.isVisible())
    assert banner.fold.isVisible() and banner.close_button.isVisible()
    assert banner.label.text() == "Finished: 1 possibly there." and banner.text().count("\n") == 9    # folded: the counts
    folded_height = banner.height()
    banner.fold.click()                                              # opened, and kept open for the next analysis
    app.processEvents()
    assert banner.label.text() == banner.text() and banner.height() > folded_height + 60
    bench.analyse.click()
    session.finished.emit()
    wait_until(app, lambda: not bench.cover.isVisible())
    assert banner.label.text() == banner.text()
    banner.fold.click()                                              # folded again: kept too
    bench.analyse.click()
    session.finished.emit()
    wait_until(app, lambda: not bench.cover.isVisible())
    assert banner.label.text() == "Finished: 1 possibly there." and frame._user_settings().value(frame.BANNER_KEY) in (True, "true")


def test_the_cost_is_worked_out_once_changes_settle_and_never_while_an_analysis_runs(opened, app, pieces, monkeypatch, tmp_path):
    """Each estimate builds the whole question; asked on every change, it kept a thread picking peaks through a
    whole analysis of a chemist's experiment and the window stalled ("strobing")."""
    asked = []
    monkeypatch.setattr(frame.estimates(), "request", asked.append)
    pieces["consult_widgets"] = SimpleNamespace(
        CHOICES=(("key", "API key"), ("paste", "Copy and paste")), mode=lambda: "key", chosen=lambda: "key",
        stored_key=lambda: "a key", route_line=lambda: "Consultation: with the LLM")
    session = FakeSession()
    session.path = tmp_path
    opened.show_session(session)
    opened.show()
    wait_until(app, lambda: len(asked) == 1)
    for _ in range(5):                                               # a burst of changes: one estimate, after it
        session.changed.emit("structures")
        app.processEvents()
    assert len(asked) == 1
    wait_until(app, lambda: len(asked) == 2, seconds=3)
    session.analysing = True                                         # nothing while an analysis runs
    session.changed.emit("results")
    deadline = time.monotonic() + frame.COST_SETTLE_MS / 1000 + .5
    while time.monotonic() < deadline:
        app.processEvents()
    assert len(asked) == 2
    session.analysing = False
    session.finished.emit()                                          # its end asks again
    wait_until(app, lambda: len(asked) == 3, seconds=3)


def test_quick_analysis_of_a_spectrum_whose_app_peaks_were_cleared_asks_first(opened, app, monkeypatch):
    """An analysis of the chemist's picks alone says so first and asks whether to include
    everything; "Include everything" brings the app's peaks back and analyzes."""
    session = FakeSession()
    session.cleared = [{"id": "experiment-0", "name": "1H", "picks": 2}]
    opened.show_session(session)
    opened.show()
    asked, answer = [], {"button": None}

    def answered(box):
        asked.append(box.text())
        if answer["button"]:
            next(button for button in box.buttons() if button.text().replace("&", "") == answer["button"]).click()

    monkeypatch.setattr(frame.QMessageBox, "exec", answered)
    opened.bench.analyse.click()
    assert asked == ["Only your 2 picked peaks on 1H will be analyzed. Include everything instead?"] and session.calls == []
    answer["button"] = "Analyze my peaks"
    opened.bench.analyse.click()
    assert session.calls == ["analyse"] and session.cleared
    runs.registry().runs.clear()      # the stand-in analysis never ends
    opened.bench._set_running(False)
    answer["button"] = "Include everything"
    opened.bench.analyse.click()
    assert session.calls[1:] == ["include experiment-0", "analyse"] and not session.cleared


def test_a_scheme_without_a_product_is_asked_about_once_before_its_first_analysis(opened, app, monkeypatch):
    """The product may be left blank: a question says that drawing one helps and makes sure the blank is meant.
    The question says what a product changes; "Analyze without one" is kept with the experiment."""
    from reactionnmr.ui.workbench import structure_editor
    session = FakeSession()
    session.drawn = dict(session.drawn, products=[])
    opened.show_session(session)
    opened.show()
    asked, answer = [], {"button": "Cancel"}

    def answered(box):
        asked.append(box.text())
        next(button for button in box.buttons() if button.text().replace("&", "") == answer["button"]).click()

    class Editor:      # the structure editor, as the chemist draws the product in it
        def __init__(self, session, parent):
            self.added = ["drawn-1"]

        def setWindowTitle(self, title):
            self.title = title

        def exec(self):
            return 1

    monkeypatch.setattr(frame.QMessageBox, "exec", answered)
    monkeypatch.setattr(structure_editor, "StructureEditor", Editor)
    opened.bench.analyse.click()
    assert asked == [frame.NO_PRODUCT_QUESTION] and session.calls == []          # Cancel: nothing happens
    answer["button"] = "Add a product"
    opened.bench.analyse.click()
    assert session.calls == ["drawn-1 is the product"]                          # drawn and made the product; not analyzed
    answer["button"] = "Analyze without one"
    opened.bench.analyse.click()
    assert session.calls[-1] == "analyse" and session.settings[frame.NO_PRODUCT_KEY] is True
    opened.bench.running = False
    opened.bench.analyse.click()                                                # asked once only
    assert len(asked) == 3 and session.calls[-1] == "analyse"
    assert "intended product is found" in frame.NO_PRODUCT_QUESTION              # the words name what a product changes


def test_a_question_about_peaks_is_a_tab_of_its_panel_and_leaves_it_when_closed(opened, app):
    """Each question about a peak is a tab of a panel of the main window, switched on and off beside Spectra."""
    opened.show_session(FakeSession())
    opened.show()
    bench = opened.bench
    first, second = QDialog(), QDialog()
    bench.show_question(first)
    bench.show_question(second)
    assert bench.questions.count() == 2 and bench.questions.currentWidget() is second and not first.isWindow()
    assert not bench.docks["ask"].isHidden() and bench.panel_buttons["ask"].isChecked()
    bench.show_question(first)                                             # the same window again: brought to the front
    assert bench.questions.count() == 2 and bench.questions.currentWidget() is first
    first.reject()
    assert bench.questions.count() == 1 and bench.questions.widget(0) is second


def test_a_new_tab_of_the_pane_is_a_chat_with_a_key_and_the_single_question_without(opened, app, pieces):
    """The pane works as a chat; without a key it keeps its question by copy and paste."""
    class Question(QDialog):
        def __init__(self, session, parent=None, about=None):
            super().__init__(parent)
            self.about = about

    class Chat(Question):
        def title(self):
            return "New chat"

    opened.show_session(FakeSession())
    opened.show()
    bench, route = opened.bench, ["paste"]
    pieces["consult_widgets"] = SimpleNamespace(mode=lambda: route[0], SignalsDialog=Question)   # once the window is up: only the pane asks them
    pieces["chat_view"] = SimpleNamespace(ChatTab=Chat)
    first = bench.new_question()
    assert type(first) is Question and bench.new_question_button.text() == "New question" and bench.questions.tabText(0) == "Question 1"
    route[0] = "key"
    second = bench.new_question({"kind": "compound", "name": "Benzaldehyde", "title": "Benzaldehyde (1)"})
    assert type(second) is Chat and second.about["name"] == "Benzaldehyde" and bench.new_question_button.text() == "New chat"
    assert bench.questions.currentWidget() is second and bench.questions.tabText(1) == "New chat" and not second.isWindow()
    second.reject()
    assert bench.questions.count() == 1


def test_spectra_added_after_a_review_ungrey_both_modes_under_the_new_information_names(app, tmp_path):
    """When an experiment already analyzed gains spectra, both buttons go back to full color and read "Brief
    analysis of new information" and "Full analysis of new information"."""
    from reactionnmr.ui.workbench.session import example
    window = frame.Workbench()
    try:
        session = example(tmp_path / "example")
        for kind in ("consultation", "detailed-analysis"):           # the example ships reviewed, after its spectra were stored
            for record in session.store.list(kind):
                session.store.delete(kind, record["id"])
        window.show_session(session)
        bench = window.bench
        assert (bench.analyse.text(), bench.detailed.text()) == ("Quick analysis", "Full analysis") and bench.new_information() == []
        session.store.put("consultation", {"id": "review", "created_at": "2000-01-01T00:00:00+00:00", "by_candidate": {}})
        bench._show_done()                                           # its spectra are stored after that review
        assert (bench.analyse.text(), bench.detailed.text()) == (frame.NAMES_NEW["analyse"], frame.NAMES_NEW["detailed"])
        assert bench.new_information() and bench.analyse.graphicsEffect() is None and bench.detailed.graphicsEffect() is None
        session.store.delete("consultation", "review")
        bench._show_done()
        assert bench.analyse.text() == "Quick analysis"
    finally:
        window.close()
        app.processEvents()


def test_a_question_opened_on_a_signal_fits_a_laptop_screen_and_takes_the_keys(app, tmp_path, no_stored_credentials, isolated_settings):
    """On a laptop the window's bottom was cut off with the Ask Claude pane open (the window could not
    be lower than 987 px), and typing went to the spectrum, which switched on Pan, instead of the question."""
    from reactionnmr.ui.workbench import consult_widgets
    from reactionnmr.ui.workbench.session import example
    consult_widgets.choose("paste")
    window = frame.Workbench()
    try:
        window.resize(1280, 720)
        window.show()
        session = example(tmp_path / "example")
        window.show_session(session)
        bench = window.bench
        bench.nmr.setFocus()
        spectrum = next(item["id"] for item in session.experiments() if item.get("kind") != "LC-MS")
        dialog = consult_widgets.ask_about(session, spectrum, {"ppm": 7.4}, bench.nmr)   # as the viewer's right-click
        bench.show_question(dialog)
        wait_until(app, lambda: stack_order(bench) == ["ask", "spectra"] and bench.docks["spectra"].y() > 0)
        assert bench.docks["ask"].widget().height() >= frame.PANEL_LEAST       # room to read the question in
        assert window.minimumSizeHint().height() <= 720 and window.height() <= 720
        # The route's button says two words and Clear analysis is in Options,
        # so the window fits a 1280 px wide laptop screen (it could not be narrower than 1,375 px)
        assert window.minimumSizeHint().width() <= 1280
        assert window.focusWidget() is dialog.typed
    finally:
        window.close()
        app.processEvents()



def test_the_scheme_is_a_panel_with_its_edits_in_view_and_notes_that_are_kept(opened, app, isolated_settings):
    """The reaction scheme is a panel of its own, with the ways to edit it in view and a box that makes clear
    where notes go; the notes are kept."""
    session = FakeSession()
    opened.show_session(session)
    opened.resize(1200, 800)
    opened.show()
    bench = opened.bench
    bench.panel_buttons["scheme"].click()
    app.processEvents()
    dock = bench.docks["scheme"]
    assert dock.isVisible() and bench.panels.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert stack_order(bench) == ["scheme", "spectra"]
    words = [button.text() for button in dock.findChildren(QPushButton)]
    assert {"Edit scheme and conditions…", "Draw…", "From a picture…"} <= set(words)
    assert "sent to the LLM" in bench.notes.placeholderText()
    bench.notes.setPlainText("Turned brown after 1 h; gas evolved.")
    wait_until(app, lambda: session.settings.get("notes") == "Turned brown after 1 h; gas evolved.")


def test_an_experiment_without_a_scheme_can_be_analyzed_under_a_warning(opened, app, isolated_settings):
    """Spectra can be analyzed with no scheme, under a clear warning."""
    session = FakeSession(kinds=("1D",))
    session.drawn = None
    opened.show_session(session)
    opened.show()
    bench = opened.bench
    app.processEvents()
    assert bench.notice.isVisible() and bench.notice.text().startswith(frame.NO_SCHEME_WARNING)
    assert bench.notice.property("role") == "warning" and bench.analyse.isEnabled()


def _drag_separator(bench, app, span):
    """A separator dragged between the structures and the spectra as Qt's main window receives it: press, moves, release."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    left, page = bench.docks["structures"].geometry(), bench.scroll.geometry()
    x0, y = (left.right() + page.left()) / 2, left.center().y()
    held = Qt.MouseButton.LeftButton

    def send(kind, x, button, buttons):
        QApplication.sendEvent(bench.frame, QMouseEvent(kind, QPointF(x, y), bench.frame.mapToGlobal(QPointF(x, y)),
                                                        button, buttons, Qt.KeyboardModifier.NoModifier))
    send(QEvent.Type.MouseButtonPress, x0, held, held)
    for step in range(1, 11):
        send(QEvent.Type.MouseMove, x0 + span * step / 10, Qt.MouseButton.NoButton, held)
        app.processEvents()
    moving = {dock: dock.widget().isVisible() for dock in bench._stills}
    send(QEvent.Type.MouseButtonRelease, x0 + span, held, Qt.MouseButton.NoButton)
    return moving


def test_panels_moving_show_pictures_and_end_where_live_moving_ends(opened, app, monkeypatch):
    """While a separator is dragged or the window resized, the panels' contents are pictures (not laid out and
    painted at each step: 30-50 ms a frame on the big crude); once still, the contents are back, at the sizes the
    live drag gives and at the sizes one resize to the final size gives."""
    opened.show_session(FakeSession())
    opened.resize(1400, 900)
    opened.show()
    bench = opened.bench
    wait_until(app, lambda: bench._sized)

    def widths():
        return [bench.docks[name].geometry().getRect() for name in ("structures", "spectra")]
    start = widths()

    moving = _drag_separator(bench, app, 120)
    assert moving and not any(moving.values())          # the contents were hidden under their pictures
    wait_until(app, lambda: not bench._stills)
    app.processEvents()
    held = widths()
    assert held != start
    assert all(bench.docks[name].widget().isVisible() for name in ("structures", "spectra"))

    bench.reset_layout()
    opened.resize(1401, 900)          # back to the start sizes (a resize sets them again), then live, without pictures
    opened.resize(1400, 900)
    wait_until(app, lambda: not bench._stills)
    monkeypatch.setattr(bench, "_hold_still", lambda whole=False: None)
    bench._start_sizes()
    app.processEvents()
    assert widths() == start
    _drag_separator(bench, app, 120)
    app.processEvents()
    assert widths() == held

    monkeypatch.undo()
    bench._start_sizes()
    assert widths() == start
    for width in range(1390, 1200, -20):     # the window resized in steps, with pictures
        opened.resize(width, 860)
        app.processEvents()
    assert bench._stills[bench].isVisible() and not bench.docks["spectra"].widget().isVisible()
    wait_until(app, lambda: not bench._stills)
    app.processEvents()
    stepped = widths()
    assert bench.body.isVisible() and bench.header_bar.isVisible()
    opened.resize(1400, 900)
    wait_until(app, lambda: not bench._stills)
    monkeypatch.setattr(bench, "_hold_still", lambda whole=False: None)
    bench._start_sizes()
    assert widths() == start
    opened.resize(1210, 860)          # one live resize to the same final size
    app.processEvents()
    assert widths() == stepped


def test_a_press_in_a_panels_content_is_not_taken_for_a_separator(opened, app, isolated_settings):
    """The spectrum's plot passes its presses on to the panels' main window; taken for a separator, they hid the plot
    under its picture while the button was down (the zoom band was gone, a double-click no longer
    showed everything). Only a press with no widget under it (a separator) holds the panels still."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    opened.show_session(FakeSession())
    opened.resize(1400, 900)
    opened.show()
    bench = opened.bench
    wait_until(app, lambda: bench._sized)
    content = bench.docks["spectra"].widget()
    held = Qt.MouseButton.LeftButton
    for holder in (bench.panels, bench.frame):          # the press reaches the stack's main window, then the frame's
        inside = holder.mapFromGlobal(content.mapToGlobal(content.rect().center()))
        QApplication.sendEvent(holder, QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(inside), holder.mapToGlobal(QPointF(inside)),
                                                   held, held, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    assert not bench._stills and not bench._separator_held and content.isVisible()
    moving = _drag_separator(bench, app, 80)                   # a real separator still holds them still
    assert moving and not any(moving.values())


def test_a_piece_is_not_imported_while_the_start_screens_import_thread_runs(monkeypatch):
    """Two threads' first imports of one package can meet it half done, and a failed package import leaves its finished
    submodules behind (scipy without `_lib` after that); so the window's own imports wait for that thread."""
    import importlib
    import threading
    gate, order, real = threading.Event(), [], importlib.import_module

    def held(name, package=None):
        if threading.current_thread().name == "import pieces":
            gate.wait(5)
            order.append("thread")
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", held)
    monkeypatch.setattr(frame, "PIECE_MODULES", ("options",))
    monkeypatch.setattr(frame, "DEFERRED_MODULES", ())
    frame.Workbench._start_importing_pieces(None)
    window = threading.Thread(target=lambda: order.append(frame._module("options") and "window"))
    window.start()
    window.join(.3)
    assert window.is_alive() and order == []             # held until the thread's imports are done
    gate.set()
    window.join(5)
    assert order == ["thread", "window"] and frame.PIECES_IMPORTED.is_set()


def test_experiments_of_before_packing_are_handed_to_the_background_pass_and_packed_ones_are_not(app, opened, tmp_path, monkeypatch):
    """After the window is up, the experiments a build from before 0.4.24 wrote (the list's and a batch's) go to the
    process that packs them; one that is packed already is not opened again."""
    from reactionnmr import compaction
    from reactionnmr.example import unpack_example
    from reactionnmr.ui.workbench import experiments_menu, runner
    old, in_batch, done = (unpack_example(tmp_path / f"{name}.rnmr") for name in ("Old", "In a batch", "Done"))
    assert compaction.compact(done)["finished"]
    monkeypatch.setattr(experiments_menu, "known_experiments", lambda: [done, old])
    monkeypatch.setattr(experiments_menu, "batch_groups", lambda: [{"reactions": [{"path": in_batch}]}])
    handed = []
    monkeypatch.setattr(runner, "save_space", handed.append)
    opened.save_space()
    wait_until(app, lambda: handed)
    assert handed == [[old, in_batch]]
