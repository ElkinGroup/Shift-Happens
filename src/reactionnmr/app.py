from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from . import APP_NAME

APP_USER_MODEL_ID = "ElkinLab.ShiftHappens"    # Windows: the installer's shortcut must carry the same ID
LEFT_BEHIND = ("sh-analysis-", "sh-code-", "quick_roesy_", "reactionnmr-backup-", "shift-happens-")   # the app's temporary folders
KEPT = ("shift-happens-ahead", "shift-happens-scans")   # kept between processes on purpose, each trimmed by its owner
IDLE_DAYS = 2   # a prediction worker's spool lives while the app is open, idle for hours; on a Mac nothing locks it


def sweep_temporary(folder=None) -> None:
    """Remove the temporary folders that processes of the app were stopped before removing. A folder is removed in the
    ``finally`` of the code that made it, which never runs in a process that is killed: closing the app mid-analysis,
    a stopped session's harness. By 2026-12-04 a laptop's temporary folder held 21 ``sh-analysis-`` workspaces (up to
    830 MB each) and dozens of prediction folders that way."""
    import os
    import shutil
    import tempfile
    folder = Path(folder or tempfile.gettempdir())
    now = time.time()
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        if (entry.name.startswith(LEFT_BEHIND) and entry.name not in KEPT and entry.is_dir(follow_symlinks=False)
                and _abandoned(Path(entry.path), now)):
            shutil.rmtree(entry.path, ignore_errors=True)   # one still held open (a live worker's log on Windows) stays


def _abandoned(path: Path, now: float) -> bool:
    """True when nothing in ``path`` was written for ``IDLE_DAYS``: far longer than any analysis or prediction runs. The
    newest file counts, not the folder's own time, which changes only when an entry is added or removed directly in it."""
    try:
        newest = max((p.stat().st_mtime for p in path.rglob("*")), default=path.stat().st_mtime)
    except OSError:   # something is removing or writing files there now
        return False
    return now - newest > IDLE_DAYS * 24 * 3600


def main(argv=None):
    started = time.perf_counter()
    argv = sys.argv[1:] if argv is None else list(argv)
    import threading
    from .adapters import credentials
    # Alongside the window's own imports: the start screen reads whether a key is stored, and the store's library takes
    # about half a second to import. Started here, the start screen is built in 145-194 ms instead of 398-425 ms (four
    # interleaved pairs, 2026-11-22).
    threading.Thread(target=credentials.warm, name="credential store", daemon=True).start()
    threading.Thread(target=sweep_temporary, name="temporary leftovers", daemon=True).start()
    parser = argparse.ArgumentParser(description=f"{APP_NAME}: what is in a crude NMR")
    parser.add_argument("project", nargs="?", type=Path, help="An experiment's folder (.rnmr) to open; the start screen shows without one")
    parser.add_argument("--example", type=Path, help="Unpack the example analysis into a new folder and exit")
    parser.add_argument("--add", type=Path, nargs="+", metavar="PATH",
                        help="Without a window: add these scheme files, spectra or LC-MS runs to the analysis")
    parser.add_argument("--analyze", action="store_true",
                        help="Without a window: list the reaction's compounds, predict them and compare them with the spectra")
    parser.add_argument("--export", type=Path, help="Without a window: write the report into this folder")
    parser.add_argument("--restore", type=Path, help="Restore portable archive to a new project directory")
    parser.add_argument("--smoke-test", action="store_true", help="Open GUI briefly, validate, and exit")
    parser.add_argument("--smoke-output", type=Path, help="Write what the smoke test saw of the window")
    parser.add_argument("--smoke-walk", action="store_true",
                        help="With --smoke-test: walk the visible window through one whole analysis (the installed program's check)")
    parser.add_argument("--diagnostics", action="store_true", help="Print local setup diagnostics without network requests")
    parser.add_argument("--diagnose-stalls", action="store_true",
                        help="Write the window thread's stack to stalls.log in the data folder whenever the window is held over 300 ms")
    args = parser.parse_args(argv)
    if args.example:
        from .example import unpack_example
        print(unpack_example(args.example))
        return 0
    if args.diagnostics:
        import json
        from .diagnostics import build_diagnostics
        from .store import Store
        if args.project:
            with Store(args.project) as store:
                report = build_diagnostics(store)
        else:
            report = build_diagnostics()
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return 0
    if args.restore:
        if not args.project:
            parser.error("--restore needs a new project directory")
        from .store import Store
        print(Store.restore_archive(args.restore, args.project))
        return 0
    if args.add or args.analyze or args.export:
        if not args.project:
            parser.error("--add, --analyze and --export need the analysis folder as the first argument")
        from .headless import run
        return run(args.project, args.add or (), args.analyze, args.export)
    import json
    import os
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QTimer
    from PySide6.QtWidgets import QApplication
    from .ui.workbench import experiments_menu
    from .ui.workbench.window import Workbench, smoke_report
    if sys.platform == "win32":     # the taskbar groups and draws the window as this app, not as python.exe
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    # The drawing canvas is started ahead in a view that is shown but not on the screen (structure_editor.preload).
    # Chromium counts such a page as hidden or covered and slows its timers and rendering, most of all on macOS, where
    # the scheme dialog then takes ten times as long or more to open, and sometimes does not open at all.
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(filter(None, (
        os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", ""), "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows")))
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    from .ui.workbench import release
    release.install_crash_handler()     # an unexpected error is logged and shown, not passed over unseen
    from .ui import collection
    collection.on_gui_thread(app)       # a window's leftovers are destroyed on this thread, never on a worker's
    own = os.environ.get("SHIFT_HAPPENS_SETTINGS")
    if own:     # a check of the program keeps its settings and new experiments here, apart from the user's own
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, own)
        experiments_menu.set_experiments_folder(Path(own) / "experiments")
    watchdog = None
    if args.diagnose_stalls or os.environ.get("SHIFT_HAPPENS_DIAGNOSE_STALLS") == "1":
        from .ui.watchdog import StallWatchdog, log_path
        watchdog = StallWatchdog(log_path())
        print(f"Stalls over 300 ms are written to {watchdog.log}", flush=True)
    first = not args.smoke_test and release.first_run()     # asked before the window keeps any setting
    window = Workbench()
    # Qt's browser part (the drawing canvas) starts here, before the window is on screen: its start holds the window
    # thread 1.2-2.5 s, which in the chemist's idle time froze whatever they were watching. Its page loads later.
    from .ui.workbench.structure_editor import start_browser
    start_browser()
    if args.project:
        window.open_experiment(args.project)
    window.show_fitted()
    if not args.smoke_test:         # first-open tutorial, fresh-install welcome, or what stopped an update
        QTimer.singleShot(0, window, lambda: window.greet_on_start(first))
        QTimer.singleShot(5000, window, window.save_space)   # once the window is up: earlier experiments are packed
    if args.smoke_test and args.smoke_walk:
        from .ui.workbench import smoke
        smoke.walk(window, args.smoke_output)
    elif args.smoke_test:
        first_event = {}
        QTimer.singleShot(0, lambda: first_event.update(seconds=time.perf_counter() - started))

        def finish_smoke():
            if args.smoke_output:
                report = dict(smoke_report(window), schema_version=2, qt_platform=app.platformName(),
                              startup_to_smoke_seconds=time.perf_counter() - started,
                              python_entry_to_first_event_seconds=first_event.get("seconds"))
                args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
                args.smoke_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                window.grab().save(str(args.smoke_output.with_suffix(".png")))
            window.close()
            app.quit()
        QTimer.singleShot(2000, finish_smoke)
    result = app.exec()
    if watchdog is not None:
        watchdog.stop()
    window.close_session()
    # The window goes now, with its pieces, before the application does. Left to Python, it waited in a reference cycle
    # (it filters its own pieces' events) for the timed collection, which then cleared it while Qt still sent it
    # events: heap corruption in whatever ran next (the test suite, which calls main twice in one process).
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return result
