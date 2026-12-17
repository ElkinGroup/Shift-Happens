"""Runs that outlive their experiment's window: the chemist can go to other reactions while an analysis runs, and
a blinking blue mark near the top says that one does. A stand-in analysis waits until the test
lets it end and leaves a mark in its own experiment's store; nothing is predicted and no model is asked."""
import gc
import os
import threading
import time
import weakref
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, QMetaMethod
from PySide6.QtWidgets import QApplication, QMessageBox

from reactionnmr.ui import theme
from reactionnmr.ui.workbench import experiments_menu, runner, runs
from reactionnmr.ui.workbench import window as frame


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app)
    return app


@pytest.fixture
def gates(monkeypatch):
    """The stand-in analysis: one gate per experiment folder, opened by the test; it then writes ``marked`` into the
    experiment's settings, as a real analysis writes its results into its own store."""
    class Gates(dict):   # one gate per experiment, and the experiments whose analysis started, in order
        started = None

    gates, started = Gates(), []

    def chain(store, controller, progress=None, cancelled=None, say=print, **_):
        name = Path(store.path).stem
        started.append(name)
        progress("Predicting the spectra", .5)
        gate = gates.setdefault(name, threading.Event())
        while not gate.wait(.05):
            if cancelled.is_set():
                from reactionnmr.headless import Cancelled
                raise Cancelled()
        from reactionnmr.providers import load_settings
        with controller.lock, store.transaction():
            store.put("settings", dict(load_settings(store), marked=name))
        return None

    monkeypatch.setattr(runner, "analyse", chain)
    from reactionnmr.ui.workbench import consult_widgets
    monkeypatch.setattr(consult_widgets, "chosen", lambda: "paste")   # the route is the test's, not this computer's
    monkeypatch.setattr(frame, "system_animations_off", lambda: True)
    gates.started = started
    return gates


@pytest.fixture
def window(app, gates):
    made = frame.Workbench()
    made.resize(1440, 900)
    made.show()
    yield made
    for run in runs.registry().runs:
        if run.active:
            runs.registry().stop(run)
    for gate in gates.values():
        gate.set()
    wait(app, lambda: not any(run.active for run in runs.registry().runs))
    made.close()
    made.deleteLater()   # one only closed lives on, and a later collection empties it while Qt still sends it events
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait(app, condition, seconds=10):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert condition()


def experiment(tmp_path, name):
    """A new experiment holding the shipped example's data, in its own folder ``<name>.rnmr``."""
    from reactionnmr.example import unpack_example
    return unpack_example(tmp_path / f"{name}.rnmr")


def test_leave_during_an_analysis_and_return_to_its_result(app, window, gates, tmp_path):
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    bench = window.bench
    assert bench.counts["analyse"].count() == 1 and bench.counts["detailed"].count() == 0    # the number, in the button clicked
    assert bench.analyses.isVisible() and bench.analyses.text() == "1 analysis running…"
    kept = window.session
    window.open_experiment(second)                                    # no question: the analysis goes on
    run, = runs.registry().runs
    assert run.state == "running" and run.name == kept.name and window.session is not kept and not kept.store._closed
    assert window.start_runs.toolTip() == "1 analysis running" and window.start_runs.accessibleName() == "1 analysis running"
    assert window.bench.counts["analyse"].count() == 0                 # another experiment's: not in this one's button
    assert window.bench.analyses.text() == "1 analysis running…"       # but in the Experiments menu, which opens the list
    gates["first"].set()
    wait(app, lambda: run.state == "done")
    wait(app, lambda: kept.store._closed)                              # closed once its run ended
    assert window.bench.analyses.text() == "1 analysis finished…" and run.line.startswith("Finished")
    window.open_experiment(first)                                     # back: its result, read from its store
    assert window.session.setting("marked") == "first" and runs.registry().runs == []
    assert not window.bench.analyses.isVisible() and window.start_runs.isHidden()   # seen: the line and the mark go


def test_a_second_analysis_waits_for_the_first_and_says_so(app, window, gates, tmp_path):
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started == ["first"])
    first_name = window.session.name
    window.open_experiment(second)
    window.bench.analyse.click()
    queued = runs.registry().runs[-1]
    assert queued.state == "queued" and queued.line == f"Waiting for the analysis of {first_name} to end"
    assert window.bench.throbber.sentence.text() == queued.line and window.bench.running
    assert window.bench.analyses.text() == "2 analyses: 1 running, 1 queued…" and window.bench.counts["analyse"].count() == 2
    assert runs.registry().analyse(window.session) == f"{window.session.name} is being analyzed already."
    gates["first"].set()
    wait(app, lambda: gates.started == ["first", "second"] and queued.state == "running")
    gates["second"].set()
    wait(app, lambda: queued.state == "done")
    assert window.bench.notice.text().startswith("Finished") and window.session.setting("marked") == "second"


def test_stop_from_the_panel_stops_a_running_one_and_takes_a_queued_one_out(app, window, gates, tmp_path):
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    window.open_experiment(second)
    window.bench.analyse.click()
    running, queued = runs.registry().runs
    window.bench.analyses.trigger()
    panel = window.bench.runs_panel
    assert panel.isVisible() and [run.name for run in panel.buttons] == [running.name, queued.name]
    panel.buttons[queued][1].click()                                  # the queued one: out of the queue, and its window told
    assert queued.state == "stopped" and not window.bench.running and gates.started == ["first"]
    panel.buttons[running][1].click()                                 # the running one: its own stop
    wait(app, lambda: running.state == "stopped")
    assert running.line == runner.STOPPED and gates.started == ["first"]
    panel.clear.click()
    assert runs.registry().runs == [] and not window.bench.analyses.isVisible()


def test_the_mark_blinks_while_a_run_goes_and_is_steady_with_reduce_motion(app, window, gates, tmp_path):
    window.open_experiment(experiment(tmp_path, "first"))
    window.bench.analyse.click()
    plain = window.bench.counts["analyse"].icon.cacheKey()
    for mark in (window.start_runs, window.bench.counts["analyse"]):   # on the start screen, and in the button clicked
        assert mark._blink.isActive()
        window.bench.reduce_motion.setChecked(True)
        mark.refresh()
        assert not mark._blink.isActive() and mark._blink.lit          # steady, with its count
        window.bench.reduce_motion.setChecked(False)
        mark.refresh()
    assert window.start_runs.toolTip() == "1 analysis running" and window.bench.analyse.icon().cacheKey() != plain
    gates["first"].set()
    wait(app, lambda: not runs.registry().active(window.session))
    assert window.bench.analyse.icon().cacheKey() == plain             # the button's own icon is back


def test_quitting_with_a_run_going_asks_once_naming_it(app, window, gates, tmp_path, monkeypatch):
    window.open_experiment(experiment(tmp_path, "first"))
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    asked, answer = [], {"is": QMessageBox.StandardButton.No}
    monkeypatch.setattr(frame.QMessageBox, "question", lambda parent, title, text, *rest: asked.append(text) or answer["is"])
    window.close()
    assert window.isVisible() and len(asked) == 1 and f"· {window.session.name}: quick analysis, running" in asked[0]
    answer["is"] = QMessageBox.StandardButton.Yes
    window.close()
    assert not window.isVisible() and len(asked) == 2
    run, = runs.registry().runs
    assert run.state == "stopped"


def test_an_experiment_being_analyzed_cannot_be_deleted(app, window, gates, tmp_path, monkeypatch):
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    window.open_experiment(second)
    panel = experiments_menu.ExperimentsPanel()
    monkeypatch.setattr(experiments_menu, "confirm_delete", lambda parent, name: pytest.fail("asked to delete"))
    panel.delete(str(first))
    assert first.is_dir() and "is being analyzed. Stop its analysis first" in panel.message.text()


def test_open_in_the_panel_shows_an_analysis_of_the_experiment_already_open(app, window, gates, tmp_path):
    """Open on the experiment already open did nothing: it now brings its Analysis's window forward,
    and the panel's clock no longer remakes the buttons, which could swallow a click between its press and release."""
    window.open_experiment(experiment(tmp_path, "first"))
    run = runs.Run(window.session, runs.DETAILED)
    run.state, run.line = "running", "Turn 6"
    registry = runs.registry()
    registry.runs.append(run)
    try:
        registry.changed.emit()
        window.bench.analyses.trigger()
        panel = window.bench.runs_panel
        opening = panel.buttons[run][0]
        panel.fill()                                                  # a tick of its clock: the same button, its words new
        assert panel.buttons[run][0] is opening
        opening.click()
        dialog = window.bench.detailed_dialog
        assert not panel.isVisible() and dialog is not None and dialog.isVisible()
    finally:
        run.state, run.ended = "stopped", time.monotonic()
        registry.runs.remove(run)
        registry.changed.emit()


def test_an_analysis_asked_for_replaces_the_one_running_by_itself(app, window, gates, tmp_path):
    """The analysis that runs by itself after a change yields to a click: it stops at once, says no
    failure, and the one asked for runs; asked for again meanwhile, the one running by itself is refused."""
    window.open_experiment(experiment(tmp_path, "first"))
    session = window.session
    failures = []
    session.failed.connect(failures.append)
    assert runs.registry().analyse(session, consult=False, background=True) == ""
    wait(app, lambda: gates.started == ["first"])
    background, = runs.registry().active(session)
    assert background.background and runs.registry().analyse(session, consult=False, background=True)
    assert runs.registry().analyse(session, consult=False) == ""
    wait(app, lambda: background.state == "stopped" and gates.started == ["first", "first"])
    asked = runs.registry().active(session)[0]
    assert not asked.background and asked.state == "running" and failures == []
    gates["first"].set()
    wait(app, lambda: asked.state == "done")
    assert background.heard == [] and asked.heard == []   # an ended run no longer hears the session (each kept listening)


def test_a_change_to_the_spectra_stops_the_analysis_running_by_itself_and_waits_for_it(app, window, gates, tmp_path):
    """Spectra can be deleted just after an experiment opens, while the analysis that runs by itself is at work,
    with no error that an analysis is running. The analysis that runs by itself is stopped, its end waited for without a click
    taken meanwhile, and the change made; one the chemist asked for still refuses it."""
    window.open_experiment(experiment(tmp_path, "first"))
    session = window.session
    failures = []
    session.failed.connect(failures.append)
    later = session.add_timepoint("After workup", "after workup")
    assert runs.registry().analyse(session, consult=False, background=True) == ""
    wait(app, lambda: gates.started == ["first"])
    background, = runs.registry().active(session)
    session.remove_timepoint(later)
    assert not session.analysing and background.state == "stopped" and failures == []
    assert later not in [item["id"] for item in session.timepoints()]
    assert runs.registry().analyse(session, consult=False) == ""
    wait(app, lambda: gates.started == ["first", "first"])
    other = session.add_timepoint("Second crude", "reaction")
    with pytest.raises(ValueError, match="Stop the analysis, or wait for it, before removing a timepoint."):
        session.remove_timepoint(other)
    gates["first"].set()
    wait(app, lambda: not runs.registry().active(session))


def test_what_a_kept_session_s_search_proposes_never_reaches_the_workbench_it_left(app, window, gates, tmp_path, monkeypatch):
    """On a Mac, 0.4.12: "Internal C++ object (PySide6.QtWidgets.QLabel) already deleted" when the search after
    the result of an analysis ended in an experiment the chemist had left."""
    import sys
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    kept = window.session
    window.open_experiment(second)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)   # the workbench of ``first`` is deleted
    kept.proposed.emit(["Two structures were proposed."])
    assert not raised
    assert "proposed" not in window.bench.notice.text()               # nor said in the other experiment


def test_every_signal_of_a_kept_session_is_cut_from_the_workbench_it_left(app, window, gates, tmp_path):
    """The signals to cut were a list of names, and "another timepoint is selected" was not in it: the chemist back
    in the experiment before its analysis ended, the first timepoint selected called into the panels of the workbench
    left before."""
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    window.bench.analyse.click()
    wait(app, lambda: gates.started)
    kept = window.session
    window.open_experiment(second)                                    # its workbench is not deleted yet
    meta = kept.metaObject()
    signals = [meta.method(place) for place in range(meta.methodCount())]
    heard = {bytes(signal.name()).decode() for signal in signals if signal.methodType() == QMetaMethod.MethodType.Signal
             and kept.receivers(SIGNAL(bytes(signal.methodSignature()).decode()))}
    # of the session's own signals (not QObject's): the runs' list hears its run, and ``_post`` is the session's own
    assert heard & set(vars(type(kept))) == {"progress", "finished", "failed", "_post"}


def test_an_experiment_left_is_let_go_of(app, window, gates, tmp_path):
    """Every experiment opened stayed in memory until the app closed, with its panels and the hidden menus of their
    plots (70 windows each): lambdas connected to the session's signals held the panels, and the panels the session."""
    first, second = experiment(tmp_path, "first"), experiment(tmp_path, "second")
    window.open_experiment(first)
    for name in ("lcms", "peaks", "overview"):
        window.bench.built(name)
    bench = window.bench
    left = [weakref.ref(piece) for piece in (window.session, bench, bench.nmr, bench.lc, bench.bank, bench.next_steps)]
    del bench
    window.open_experiment(second)

    def gone():
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)   # the workbench of ``first`` is deleted
        gc.unfreeze()   # as the closing of an experiment does (``collection.thaw``)
        gc.collect()
        return not any(piece() for piece in left)
    wait(app, gone)


def test_a_count_mark_counts_what_its_own_button_started(app, window, gates, tmp_path):
    """After a click on Full analysis only that button blinks. The app's own analysis that a Full analysis starts
    first, with no model asked, does not count on Quick analysis; nor does the one that runs by itself."""
    window.open_experiment(experiment(tmp_path, "first"))
    session, registry, marks = window.session, runs.registry(), window.bench.counts
    said = lambda: (marks["analyse"].count(), marks["detailed"].count())   # noqa: E731
    assert registry.analyse(session, consult=False, background=True) == ""   # by itself: no button was clicked
    wait(app, lambda: gates.started == ["first"])
    assert said() == (0, 0)
    assert registry.analyse(session, consult=False, later=True, early=True, button=runs.DETAILED) == ""   # a Full analysis's first step
    wait(app, lambda: gates.started == ["first", "first"])
    assert said() == (0, 1)
    full = runs.Run(session, runs.DETAILED)   # the Full analysis itself, started beside it
    full.state = "running"
    registry.runs.append(full)
    try:
        registry.changed.emit()
        assert said() == (0, 1)               # one experiment, counted once
    finally:
        full.state, full.ended = "stopped", time.monotonic()
        registry.runs.remove(full)
    gates["first"].set()
    wait(app, lambda: not registry.active(session))
    assert said() == (0, 0)
