"""The analysis process's log reaches the window intact: a failed analysis says the child's own error."""
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from reactionnmr.ui.workbench import runner


def test_a_failed_analysis_says_its_last_log_line_with_a_middle_dot_not_a_decode_error(tmp_path, monkeypatch):
    """Analyze failed with "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb7": on Windows the child wrote its log
    in the ANSI code page, and reading it as UTF-8 to quote the failure raised in place of the failure's message."""
    said = "the analysis process ran out of memory · 3 of 9 compounds compared"
    monkeypatch.setattr(runner, "command", lambda path, stop, job: [
        sys.executable, "-c", f"import sys; print({said!r}, file=sys.stderr); sys.exit(1)"])
    with pytest.raises(RuntimeError) as failure:
        runner._run(SimpleNamespace(path=tmp_path), ["analysis"])
    assert str(failure.value) == f"{said} (the analysis process ended (1))"


def test_a_failed_analysis_says_its_exception_not_the_rdkit_warning_logged_after_it(tmp_path, monkeypatch):
    """The structure search after a result failed with "[23:38:12] WARNING: not removing hydrogen atom without
    neighbors": the log's last line, an RDKit warning written after the traceback."""
    log = ["[23:38:11] WARNING: not removing hydrogen atom without neighbors", "Traceback (most recent call last):",
           '  File "pool.py", line 3, in propose', '    raise KeyError("smiles")', "KeyError: 'smiles'",
           "[23:38:12] WARNING: not removing hydrogen atom without neighbors"]
    script = f"import sys\nfor line in {log!r}:\n    print(line, file=sys.stderr)\nsys.exit(1)\n"
    monkeypatch.setattr(runner, "command", lambda path, stop, job: [sys.executable, "-c", script])
    with pytest.raises(RuntimeError) as failure:
        runner._run(SimpleNamespace(path=tmp_path), ["pool"])
    assert str(failure.value) == "KeyError: 'smiles' (the analysis process ended (1))"
    assert runner.failure("[23:38:12] WARNING: chatter\n", -11) == "the analysis process ended (-11)"


# A stand-in child: waits for its go file (the job's last word) or its stop file, then reports as the real one does.
WAITS = """import json, os, sys, time
go, stop = sys.argv[1], sys.argv[2]
while not os.path.exists(go):
    if os.path.exists(stop):
        print(json.dumps({"cancelled": True}), flush=True)
        sys.exit(0)
    time.sleep(.02)
print(json.dumps({"progress": ["Comparing", .5]}), flush=True)
print(json.dumps({"done": None}), flush=True)
"""


def test_a_child_is_given_time_to_stop_but_ended_at_once_when_the_session_closes(tmp_path, monkeypatch):
    """Closing a large crude waited 15.6 s on the window's thread for the structure search, which checks its
    stop only between prediction batches. A stop gives the child 20 s; ``Stop.now`` (the session closing) ends it."""
    import time
    from reactionnmr.headless import Cancelled
    monkeypatch.setattr(runner, "command", lambda path, stop, job: [sys.executable, "-c", "import time; time.sleep(60)"])
    stop, ended = runner.Stop(), []

    def run():
        try:
            runner._run(SimpleNamespace(path=tmp_path), ["pool"], cancelled=stop)
        except Cancelled:
            ended.append(time.monotonic())
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    stop.set()
    thread.join(1.5)
    assert thread.is_alive()   # a stop alone: the child has its time to stop
    asked = time.monotonic()
    stop.now = True
    thread.join(5)
    assert not thread.is_alive() and ended and ended[0] - asked < 2


def test_a_re_comparison_started_ahead_waits_for_its_go_then_reports_as_one_started_then(tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(runner, "command", lambda path, stop, job: jobs.append(job) or [sys.executable, "-c", WAITS, job[-1], str(stop)])
    ahead = runner.Ahead(SimpleNamespace(path=tmp_path))
    child = ahead.started[0]
    with pytest.raises(subprocess.TimeoutExpired):
        child.wait(.5)   # still waiting: nothing is compared before the go
    seen = []
    assert ahead.go(progress=lambda *given: seen.append(given)) is None
    assert jobs[0][0] == "again" and jobs[0][1].endswith("go") and seen == [("Comparing", .5)]
    assert child.returncode == 0 and ahead.started is None
    ahead.drop()   # after the go: nothing left to end


def test_every_analysis_process_is_started_below_the_window_s_priority(monkeypatch):
    """On four slow processors an analysis at the window's own priority cost the window a third of its frames."""
    started, behind = [], []

    def popen(command, **options):
        started.append(options)
        return SimpleNamespace(pid=4321, _handle=0)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner, "_background", lambda child: behind.append("idle"))
    monkeypatch.setattr(runner.machine, "behind_the_window", lambda child, background=False: behind.append(background))
    for low in (False, True):
        child, log, folder, stop, keep = runner._start(SimpleNamespace(path="experiment"), ["analysis"], low=low)
        log.close()
        keep.cleanup()
    if os.name == "nt":
        asked, background = (options["creationflags"] for options in started)
        assert asked & subprocess.BELOW_NORMAL_PRIORITY_CLASS and not asked & subprocess.IDLE_PRIORITY_CLASS
        assert background & subprocess.IDLE_PRIORITY_CLASS and not background & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    assert behind == [False, "idle", True]      # both put behind the window; only background work made idle


def test_a_re_comparison_started_ahead_and_not_needed_is_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda path, stop, job: [sys.executable, "-c", WAITS, job[-1], str(stop)])
    ahead = runner.Ahead(SimpleNamespace(path=tmp_path))
    child, folder = ahead.started[0], ahead.started[2]
    ahead.drop()
    assert child.returncode == 0 and not folder.exists()


def test_the_process_started_ahead_keeps_the_predictors_warm_until_the_go(tmp_path, monkeypatch):
    from reactionnmr import providers, workers
    from reactionnmr.adapters import combined
    warmed = []
    monkeypatch.setattr(combined, "warm", lambda solvent: warmed.append(solvent))
    monkeypatch.setattr(providers, "load_settings", lambda store: {"nmr_solvent": "chloroform"})
    monkeypatch.setattr(workers, "IDLE_SECONDS", .2)   # warmed again after half of it
    go = tmp_path / "go"
    threading.Timer(.5, go.touch).start()
    runner._wait(go, None, runner._Flag(tmp_path / "stop"))
    assert len(warmed) >= 3 and set(warmed) == {"chloroform"}
    (tmp_path / "stop").touch()
    with pytest.raises(runner.Cancelled):
        runner._wait(tmp_path / "never", None, runner._Flag(tmp_path / "stop"))


# A parent that starts a child and ends once the child has taken its test of the parent; the child writes "ended"
# when that test turns false. No window, no analysis: only ``runner._parent``.
ORPHAN = """import os, subprocess, sys, time
from pathlib import Path
folder = Path(sys.argv[1])
if sys.argv[2] == "parent":
    subprocess.Popen([sys.executable, __file__, str(folder), "child"], env=dict(os.environ, SHIFT_HAPPENS_STARTED_BY=str(os.getpid())))
    while not (folder / "ready").exists():
        time.sleep(.02)
    os._exit(0)
from reactionnmr.ui.workbench import runner
alive = runner._parent()
(folder / "ready").touch()
while alive():
    time.sleep(.05)
(folder / "ended").touch()
"""


def test_an_analysis_process_sees_the_window_process_that_started_it_end(tmp_path):
    """A window that crashed left its analysis processes running, holding the experiment's database open: the child's
    test of its parent turns false once the parent has ended, so its stop flag is set and it leaves."""
    import os
    from pathlib import Path
    script = tmp_path / "orphan.py"
    script.write_text(ORPHAN)
    source = str(Path(runner.__file__).resolve().parents[3])   # this package's own folder, as runner._start gives its child
    subprocess.run([sys.executable, str(script), str(tmp_path), "parent"], timeout=60, check=True,
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])))
    for _ in range(300):
        if (tmp_path / "ended").exists():
            break
        threading.Event().wait(.05)
    assert (tmp_path / "ended").exists()
    assert runner._Flag(tmp_path / "stop", alive=lambda: False).is_set()
    assert not runner._Flag(tmp_path / "stop").is_set()


def test_experiments_of_before_packing_are_packed_in_a_background_process_one_run_at_a_time(tmp_path, monkeypatch):
    """The real process: ``python -m reactionnmr.compaction`` on the folders, at idle priority, waited for."""
    from reactionnmr import compaction
    from reactionnmr.example import unpack_example
    folders = [unpack_example(tmp_path / f"{name}.rnmr", "tarragon") for name in ("first", "second")]
    assert compaction.pending(folders) == folders
    started = []
    real = subprocess.Popen

    def popen(command, **options):
        started.append((command, options))
        return real(command, **options)

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    runner._saving.acquire()
    try:
        runner.save_space(folders)                                              # another run is at work: nothing
    finally:
        runner._saving.release()
    assert not started and compaction.pending(folders) == folders
    runner.save_space([])
    assert not started
    runner.save_space(folders, at_once=1)
    assert compaction.pending(folders) == []
    assert [command[1:] for command, _options in started] == [["-m", "reactionnmr.compaction", str(folder)] for folder in folders]
    for _command, options in started:
        assert options["env"][runner.STARTED_BY] == str(os.getpid())
        if os.name == "nt":
            assert options["creationflags"] & subprocess.IDLE_PRIORITY_CLASS
