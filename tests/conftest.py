"""Automated tests must never start a locally licensed desktop application or read installed model files."""
import shutil
import sys
from pathlib import Path

import pytest

# The checkout lives in a synced folder; don't write __pycache__ into it.
sys.dont_write_bytecode = True


def pytest_sessionfinish(session, exitstatus):
    """A run that passed leaves no files behind. The fixtures below give every test its own settings, data, library,
    scans and costs folders (thousands per run), and pytest keeps a ``--basetemp`` it was given: sessions that each
    named their own had filled 100 GiB of a laptop's temporary folder by 2026-12-04. A failed run keeps its folder to
    look into; pytest empties a given ``--basetemp`` at the start of its next run anyway."""
    basetemp = session.config._tmp_path_factory._basetemp     # None when no test asked for a temporary folder
    if exitstatus == 0 and basetemp is not None:
        shutil.rmtree(basetemp, ignore_errors=True)


@pytest.fixture(autouse=True, scope="session")
def temporary_files_in_the_run(tmp_path_factory):
    """The app's own temporary folders (workspaces, the workspace made ahead, workers' spools), in this process and in
    the processes it starts, go under the run's folder, which a passing run removes, never into this computer's."""
    import tempfile
    folder = str(tmp_path_factory.mktemp("temp"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", folder)
        for name in ("TMP", "TEMP", "TMPDIR"):
            patch.setenv(name, folder)
        yield


@pytest.fixture(autouse=True, scope="session")
def no_automatic_collection():
    """As in the app (``ui.collection``): Python's collector must not run on a worker thread, where it destroys the
    Qt objects of earlier tests and the process dies. One share of the suite crashed that way whenever the order of
    the test files put a collection on a session's reader thread."""
    import gc
    gc.disable()
    yield
    gc.enable()


@pytest.fixture
def guard():
    """The stand-ins these fixtures put in for every test, in a patch of their own: a test's ``monkeypatch.undo()``
    takes back only the test's stand-ins. Sharing the test's ``monkeypatch``, an undo halfway through a test took back
    these too: the window's prediction check then ran for real and showed its warning in the middle of a test of the
    panels' sizes (its flake, 1 run in 2), and the credentials, settings folders and message boxes were the real ones."""
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(autouse=True)
def the_tests_own_mitsunobu_experiment(guard):
    """"The example" in a test is ``tests/fixtures/examples/mitsunobu.rnmr.zip``, not the Mitsunobu example the app
    ships: an analysis of the same reaction whose rows carry every word (Found, Likely, Possibly, Not found, not
    analyzed), a Quick analysis and structures an LLM suggested, which the tests name row by row. The shipped
    examples are built from the paper's deposit and are read where a test says so
    (``test_example``)."""
    from reactionnmr import example
    shipped = example._resolve_archive
    own = Path(__file__).parent / "fixtures" / "examples" / "mitsunobu.rnmr.zip"
    guard.setattr(example, "_resolve_archive", lambda name: (
        (own.name, example.EXAMPLES[name][1], own) if name == "mitsunobu" else shipped(name)))


@pytest.fixture(autouse=True)
def no_analysis_by_itself(guard):
    """The analysis that runs by itself after a change starts a real process: a test asks for its analyses."""
    from reactionnmr.ui.workbench.session import Session
    guard.setattr(Session, "BY_ITSELF_MS", 0)


@pytest.fixture(autouse=True)
def app_marks_shown(guard):
    """The app's marks are drawn on the spectra only once the chemist ran Quick or Full analysis
    (``Session.app_marks_shown``), and the shipped examples were analyzed by the app alone: the tests of what those
    marks show see them. A test of the rule itself puts back the real one, which this fixture returns."""
    from reactionnmr.ui.workbench.session import Session
    real = Session.app_marks_shown
    guard.setattr(Session, "app_marks_shown", lambda self: True)
    return real


@pytest.fixture(autouse=True, scope="session")
def qt_application():
    """One QApplication for the whole run, made before any test, as ``app.main`` makes it before any window.
    Otherwise the first Qt object decides the application's kind: ``spectrum_view`` draws a picture under a
    QGuiApplication of its own, and a QWidget made later in the same process under that QGuiApplication is a Qt
    fatal error that ends pytest with exit code 127 and no traceback, silently skipping every later test."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication
    made = QCoreApplication.instance()
    assert made is None or isinstance(made, QApplication), (
        f"A {type(made).__name__} was made while the tests were collected; a widget made under it would end the process "
        "silently. Make Qt objects inside tests, after this fixture has made the QApplication.")
    yield made or QApplication([])


_tests_since_full = [0]


@pytest.fixture(autouse=True)
def collect_on_the_main_thread():
    """What the app's timer does between events (``ui.collection``): the young generations after each test, which hold
    that test's garbage, and everything after every ``FULL_EVERY``-th, all on the main thread. A full collection walks
    every live object of the process, so one after each test cost about a sixth of the suite's time. What a test's
    window set aside (``collection.settle``) is handed back first: a test's experiment is gone after it."""
    import gc

    from reactionnmr.ui.collection import FULL_EVERY
    yield
    _tests_since_full[0] += 1
    gc.unfreeze()
    gc.collect(2 if _tests_since_full[0] % FULL_EVERY == 0 else 1)


@pytest.fixture(autouse=True)
def disable_native_coupling_runtime(guard):
    from reactionnmr.adapters import native_couplings
    guard.setattr(native_couplings, "runtime_status", lambda settings=None: {
        "available": False, "reason": "Native desktop disabled in automated tests"})


@pytest.fixture(autouse=True)
def no_installed_prediction_files(guard, tmp_path_factory):
    """Tests must give the same result whether or not this computer holds the model files."""
    guard.setenv("SHIFT_HAPPENS_PREDICTION", str(tmp_path_factory.getbasetemp() / "no-prediction-folder"))


@pytest.fixture(autouse=True)
def prediction_check_passes(guard):
    """The window's start-up check of shift prediction finds it working, so its warning stays out of other tests."""
    from reactionnmr.adapters import csp5
    guard.setattr(csp5, "self_check", lambda: None)


@pytest.fixture(autouse=True)
def empty_measured_library(guard, tmp_path_factory):
    """Tests never read or write this computer's library of measured compounds."""
    guard.setenv("SHIFT_HAPPENS_LIBRARY", str(tmp_path_factory.mktemp("library")))


@pytest.fixture(autouse=True)
def no_compound_lookup(guard, isolated_settings):
    """Tests never ask PubChem: the service reads as unreachable unless a test stands in for it, and the first-use
    question counts as answered no (a test of the question removes the answer)."""
    from reactionnmr import known_compounds
    from reactionnmr.ui.workbench import release
    guard.setattr(known_compounds, "fetch", lambda path, timeout=0.: None)
    release.set_lookups(False)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path_factory):
    """Per-user settings and new experiments go to temporary folders, never to the registry or Documents."""
    from PySide6.QtCore import QSettings
    from reactionnmr.ui.workbench import experiments_menu
    folder = tmp_path_factory.mktemp("settings")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))
    experiments_menu.set_experiments_folder(folder / "analyses")
    return folder


@pytest.fixture(autouse=True)
def isolated_data_folder_and_error_hooks(guard, tmp_path_factory):
    """The logs (errors, crashes, stalls) go to a temporary data folder, and the crash handler a test's app.main
    installs is taken down again, so later tests see Python's own error hooks."""
    import threading
    guard.setenv("SHIFT_HAPPENS_SETTINGS", str(tmp_path_factory.mktemp("data")))
    guard.setenv("SHIFT_HAPPENS_SCANS", str(tmp_path_factory.mktemp("scans")))   # 2D scans kept between processes
    guard.setattr(sys, "excepthook", sys.excepthook)
    guard.setattr(threading, "excepthook", threading.excepthook)
    yield
    # Not imported here: a test that set sys.platform to "darwin" is still patched, and release imports urllib.request,
    # which then looks for the Mac's proxy module. A test that installed a handler has imported release already.
    release = sys.modules.get("reactionnmr.ui.workbench.release")
    if release is not None:
        release._handler = None     # pytest's faulthandler is on, so app.main left it alone: crashes print their stacks


@pytest.fixture(autouse=True)
def message_boxes_never_wait(guard):
    """A message box nobody expected is printed, not shown: offscreen there is no one to close it and the run would stall.
    A choice from a list (the section added spectra go in, ``timepoint_bar.ask_section``) takes the one offered first."""
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    for kind in ("information", "warning", "critical"):
        guard.setattr(QMessageBox, kind, staticmethod(
            lambda parent, title, text, *args, kind=kind, **kwargs: print(f"message box ({kind}) {title}: {text}", file=sys.stderr)))
    guard.setattr(QInputDialog, "getItem", staticmethod(lambda parent, title, label, items, current=0, *args, **kwargs: (items[current], True)))


@pytest.fixture(autouse=True)
def no_stored_credentials(guard):
    """Tests never read, write or remove a credential of this computer; ``credentials`` keeps them in memory instead."""
    from reactionnmr.adapters import credentials
    held = {}
    guard.setattr(credentials, "set_credential", lambda provider, token: held.__setitem__(provider.lower(), token))
    guard.setattr(credentials, "get_credential", lambda provider: held.get(provider.lower()))
    guard.setattr(credentials, "delete_credential", lambda provider: held.pop(provider.lower(), None))
    return held


@pytest.fixture(autouse=True)
def no_model_lists(guard):
    """Saving a key lists its service's models over the network: never in a test (one that needs a list writes it)."""
    from reactionnmr.ui.workbench import consult_widgets
    guard.setattr(consult_widgets.ConsultSetting, "list_models", lambda self: None)


@pytest.fixture(autouse=True)
def no_cost_ledger_of_this_computer(guard, tmp_path_factory):
    """Tests never read or add to this computer's record of what consultations cost."""
    guard.setenv("SHIFT_HAPPENS_COSTS", str(tmp_path_factory.mktemp("costs")))


@pytest.fixture(autouse=True)
def fresh_runs(guard):
    """Each test starts with the application's list of runs empty (``ui.workbench.runs.registry``): a run one test left
    going would otherwise queue the next test's analysis behind it."""
    from reactionnmr.ui.workbench import runs
    guard.setattr(runs, "_REGISTRY", None)
