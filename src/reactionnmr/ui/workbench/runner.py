"""The one background thread of "Automatically analyze", and the process the heavy work runs in.

The chain itself is ``headless.analyze`` (no Qt). It runs in a process of its own (this module's function of that name), which this thread
starts and listens to, so the window's thread never waits for the interpreter lock while RDKit and NumPy work. On
one experiment (two runs each, interleaved) the window was held over 100 ms 134 and 144
times during an analysis on a thread, up to 654 ms, and once per analysis in its own process; the analysis took
about 4 s longer. Measuring the amounts again (24.7 s on that experiment) runs the same way (``measure_amounts``).
Each report goes to ``post``, which the session uses to emit its signals on its own thread.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path

from ... import machine
from ...headless import Cancelled

STOPPED = "The analysis was stopped."


def command(path, stop, job):
    """How to start ``job`` (["analysis"], ["claude"], ["again"], ["pool"] or ["amounts", screen id]) on experiment ``path`` in its own
    process; the process stops at its next check once the file ``stop`` exists."""
    return [sys.executable, "-m", __name__, str(path), str(stop), *job]


class _Flag:
    """``cancelled`` for the chain in ``headless``, in the analysis process: set once the file exists, or once the
    window's process that started it has ended (``alive`` false). A file, not a pipe: while a thread of a Windows
    process waits reading a pipe on stdin, a DLL that asks for the standard handles as it loads (SciPy's BLAS) waits
    for ever; the first analysis run this way hung there."""

    def __init__(self, path, alive=None):
        self.path = Path(path)
        self.alive = alive or (lambda: True)

    def is_set(self):
        return self.path.exists() or not self.alive()


ORPHAN_SECONDS = 30   # after its window's process ended, an analysis process that has not stopped by itself leaves


STARTED_BY = "SHIFT_HAPPENS_STARTED_BY"   # the number of the window's process, given to the analysis process


def _parent():
    """Whether the window's process that started this one still runs, as a test to call: a handle to it taken now on
    Windows (exact even when its number is reused later), its number on other systems (a process whose parent ended
    is given another). On Windows the process's own parent is the virtual environment's python.exe launcher, which
    lives as long as this process does, so the window's number comes in ``STARTED_BY``. A window that crashed or was
    killed left its analysis processes running, holding the experiment's database open."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, int(os.environ.get(STARTED_BY) or os.getppid()))   # SYNCHRONIZE
        if not handle:
            return lambda: True
        return lambda: kernel.WaitForSingleObject(handle, 0) != 0     # 0: the process has ended
    first = os.getppid()
    return lambda: os.getppid() == first


def _leave_when_orphaned(alive):
    """In the analysis process, on a thread of its own: once ``alive`` turns false, give the chain ``ORPHAN_SECONDS``
    to stop at its next check (its ``_Flag`` reads ``alive`` too), then end the process."""
    import time
    while alive():
        time.sleep(1)
    time.sleep(ORPHAN_SECONDS)
    os._exit(3)


def analyse(store, controller, progress=None, cancelled=None, say=None, ready=None, again=False, claude=False,
            prepared=None, settled=None, low=False):
    """The chain in ``headless`` for the experiment in ``store``, run in a process of its own; same reports, result,
    ``ready`` and ``again``. ``claude``: an Analyze with Claude (the headless chain with ``pool=False``: the search for
    structures runs after Claude's result). ``prepared`` and ``settled`` (callables taking the chain's dict): the
    chain's data-first stage and its end of scale moves (the headless chain's), for the Analysis to start on; with
    them the chain runs as with ``claude``. ``low``: the process runs below normal priority (the analysis that runs by
    itself). Raises ``Cancelled`` when stopped and ``RuntimeError`` with the process's own error when it failed."""
    job = "again" if again else "early" if prepared or settled else "claude" if claude else "analysis"
    return _relay(_start(store, [job], low=low), progress, cancelled, say, ready, prepared, settled).get("done")


_ANALYSE = analyse


def propose(store, cancelled=None, say=None) -> None:
    """``headless.pool_job`` in a process of its own: the search for structures that explain what is left, after an
    Analyze with Claude showed its result. Raises as the headless chain does."""
    _run(store, ["pool"], cancelled=cancelled, say=say)


def ahead(store, cancelled=None) -> None:
    """``workspace.build_ahead`` in a process of its own, below normal priority: the next Analysis's workspace and
    Quick analysis's first question, made once an analysis ended."""
    _relay(_start(store, ["ahead"], low=True), None, cancelled, None, None)


def up_to_date(store) -> bool:
    """``headless.up_to_date`` in a process of its own, below normal priority: its reads of the comparisons' inputs
    took seconds of the interpreter, which on the window's process cost frames."""
    return bool(_relay(_start(store, ["current"], low=True), None, None, None, None).get("done"))


def estimate(folder) -> dict:
    """``consult.analysis_estimate`` of the experiment in ``folder``, worked out in a process of its own: building
    the question to price it (the packet, the comparison's inputs, their hash) ran on a thread of the window's
    process and held the interpreter lock in pieces of up to 0.6 s, so the window stalled through and after every
    analysis and used a third of a core while idle (offscreen probe on a cluster node). A folder that
    holds no experiment raises ``FileNotFoundError`` and is not made."""
    if not (Path(folder) / "analysis.sqlite").is_file():
        raise FileNotFoundError(f"No experiment is kept in {folder}.")
    from types import SimpleNamespace
    return _run(SimpleNamespace(path=Path(folder)), ["estimate"]).get("done")


def measure_amounts(store, screen_id=None) -> None:
    """``tubes.compute`` in a process of its own, from the comparison ``screen_id`` (the one the window shows; the
    saved one is looked up when None). Raises ``RuntimeError`` when it failed."""
    _run(store, ["amounts", screen_id or ""])


AHEAD_SECONDS = 1800   # a process started ahead that hears no go (the window was closed) leaves after this long


class Ahead:
    """The re-comparison's process (the comparison run again) started before Claude's answer: while Claude writes, it
    imports and warms the predictors, then waits for ``go``. Its own predictors' start was most of the 3.9 to 10.2 s of
    predicting in a re-comparison that predicts 2 to 9 new structures (four replayed Quick runs); the
    window's warm workers are of no use to it, being another process's. ``drop`` ends it unused."""

    def __init__(self, store):
        self.started = _start(store, ["again"], ahead=True)

    def go(self, progress=None, cancelled=None, say=None):
        (self.started[2] / "go").touch()
        try:
            return _relay(self.started, progress, cancelled, say, None).get("done")
        finally:
            self.started = None

    def drop(self):
        if self.started is not None:
            child, log, folder, stop, keep = self.started
            self.started = None
            stop.touch()
            try:
                child.wait(20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdout.close()
            log.close()
            keep.cleanup()


def _background(child) -> None:
    """Make ``child`` background work, as it starts: on Windows idle priority (given when it is made) and EcoQoS, the
    efficiency cores; elsewhere nice 19 and ``SCHED_IDLE``, a share of the processor only when it is otherwise idle.
    What it starts inherits this. Set from here rather than in the child before it runs: that needs a fork of the
    window's large process, which stalled the window thread. At nice 10 / below normal the analysis by itself still
    cost the window frames of 40-140 ms while it ran. Nothing where the system refuses."""
    if os.name != "nt":
        try:
            os.setpriority(os.PRIO_PROCESS, child.pid, 19)
            os.sched_setscheduler(child.pid, os.SCHED_IDLE, os.sched_param(0))
        except (AttributeError, OSError):   # a system without SCHED_IDLE keeps nice 19
            pass
        return
    import ctypes
    from ctypes import wintypes

    class Throttle(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    kernel = ctypes.WinDLL("kernel32")
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = Throttle(1, 1, 1)   # PROCESS_POWER_THROTTLING_CURRENT_VERSION, EXECUTION_SPEED on
    kernel.SetProcessInformation(wintypes.HANDLE(int(child._handle)), 4, ctypes.byref(state), ctypes.sizeof(state))   # ProcessPowerThrottling


_saving = threading.Lock()   # held while ``save_space`` runs: one at a time


def save_space(folders, at_once: int = 100) -> None:
    """``compaction.compact`` of each experiment in ``folders``, in a process of its own as background work
    (``_background``: idle priority, the efficiency cores, its memory given up before the window's), ``at_once``
    experiments to a process so that no command line grows too long. Waits for it: call this on a thread. It shows
    nothing and needs no answer: an experiment is as readable while and after it is packed as before, and a process
    that is stopped (the window closed, the computer shut down) leaves what it did; the next start goes on. Nothing
    while another call is at work."""
    folders = [str(folder) for folder in folders]
    if not folders or not _saving.acquire(blocking=False):
        return
    try:
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
        source = str(Path(__file__).resolve().parents[3])
        options["env"] = dict(os.environ, **{STARTED_BY: str(os.getpid())},
                              PYTHONPATH=os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])]))
        for first in range(0, len(folders), at_once):
            child = subprocess.Popen([sys.executable, "-m", "reactionnmr.compaction", *folders[first:first + at_once]], **options)
            _background(child)
            machine.behind_the_window(child, background=True)
            child.wait()
    finally:
        _saving.release()


def _start(store, job, ahead=False, low=False):
    """Start ``job`` in the child process: ``(child, log, folder, stop file, folder's owner)`` for ``_relay``. ``ahead``:
    the child waits for a file ``go`` in that folder before it starts (``Ahead``). ``low``: as background work (``_background``), and
    so are the processes it starts (the predictors, the line fits): work the chemist did not ask for yet never takes
    the processor from the window."""
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "text": True, "encoding": "utf-8", "errors": "replace", "bufsize": 1}
    if os.name == "nt":
        # the analysis the chemist asked for is made below the window's priority (``machine.behind_the_window`` says
        # why); idle priority, which background work has, was no smoother for the window and the analysis slower
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | (
            subprocess.IDLE_PRIORITY_CLASS if low else subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    source = str(Path(__file__).resolve().parents[3])
    # The child writes its log (its standard error, where its standard output goes too) in UTF-8, as this side reads it:
    # on Windows a stream sent to a file is otherwise written in the ANSI code page, and the first "·" of a progress line
    # (0xb7) made reading the log of a failed analysis raise UnicodeDecodeError in place of the failure's own message
    options["env"] = dict(os.environ, PYTHONIOENCODING="utf-8", **{STARTED_BY: str(os.getpid())},
                          PYTHONPATH=os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])]))
    log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    keep = tempfile.TemporaryDirectory(prefix="shift-happens-run-")
    folder = Path(keep.name)
    stop = folder / "stop"
    try:
        child = subprocess.Popen(command(store.path, stop, [*job, str(folder / "go")] if ahead else job), stderr=log, **options)
        if low:
            _background(child)
        machine.behind_the_window(child, background=low)   # when memory is short, its pages go before the window's
    except BaseException:
        log.close()
        keep.cleanup()
        raise
    return child, log, folder, stop, keep


def _run(store, job, progress=None, cancelled=None, say=None, ready=None, prepared=None, settled=None) -> dict:
    """Run ``job`` in the child process and relay its reports; returns its last report.

    The process writes one JSON line per report; ``cancelled`` set makes the stop file (it stops at its next check)
    and it is killed if it has not stopped 20 s later, or at once when ``cancelled`` is a ``Stop`` with ``now`` set. The child is given this package's own folder first on its path,
    so it runs the same code as the window.
    """
    return _relay(_start(store, job), progress, cancelled, say, ready, prepared, settled)


def _relay(started, progress, cancelled, say, ready, prepared=None, settled=None) -> dict:
    """Relay the reports of the child ``_start`` started until it ends; returns its last report (see ``_run``)."""
    child, log, folder, stop, keep = started
    with log, keep:
        stopped = threading.Event()

        def watch():   # passes a stop on, without the reading below having to poll
            while not stopped.wait(.2):
                if cancelled is not None and cancelled.is_set():
                    stop.touch()
                    grace = 100   # 20 s in steps of .2 s; none when the session is closing (``Stop.now``)
                    while not stopped.wait(.2):
                        grace -= 1
                        if getattr(cancelled, "now", False) or grace <= 0:
                            child.kill()
                            return
                    return

        threading.Thread(target=watch, name="analyse-stop", daemon=True).start()
        outcome = None
        try:
            for line in child.stdout:
                try:
                    report = json.loads(line)
                except ValueError:   # not a report: the child sends nothing else here, but one stray line must not end the analysis
                    print(f"Not a report from the analysis process: {line[:200]!r}", file=sys.stderr)
                    continue
                if "progress" in report and progress:
                    progress(*report["progress"])
                elif "say" in report and say:
                    say(report["say"])
                elif "ready" in report:
                    if ready:
                        ready()
                elif "prepared" in report:
                    if prepared:
                        prepared(report["prepared"])
                elif "settled" in report:
                    if settled:
                        settled(report["settled"])
                else:
                    outcome = report
        finally:
            stopped.set()
            child.wait()
        if outcome is None or "error" in outcome:
            if cancelled is not None and cancelled.is_set():
                raise Cancelled()
            log.seek(0)
            raise RuntimeError((outcome or {}).get("error") or failure(log.read(), child.returncode))
        if outcome.get("cancelled"):
            raise Cancelled()
        return outcome


NOISE = re.compile(r"^\[\d\d:\d\d:\d\d\] (WARNING|INFO|DEBUG)")   # RDKit's own lines in the log, never the failure


def failure(log: str, returncode) -> str:
    """Why the analysis process ended without a result, from its log: the exception of its last traceback, else its
    last line that is not RDKit's chatter, with the exit code. The last line alone was once an RDKit warning ("not
    removing hydrogen atom without neighbors"), which said nothing of what had gone wrong."""
    lines = [line for line in log.splitlines() if line.strip()]
    ended = f"the analysis process ended ({returncode})"
    starts = [index for index, line in enumerate(lines) if line.startswith("Traceback (most recent call last)")]
    if starts:
        error = next((line for line in lines[starts[-1] + 1:] if not line.startswith((" ", "\t"))), "")
        if error:
            return f"{error.strip()} ({ended})"
    said = [line for line in lines if not NOISE.match(line)]
    return f"{said[-1].strip()} ({ended})" if said else ended


def reports():
    """The stream the analysis process sends its reports on: a copy of its standard output. The standard output
    itself then goes to the log (standard error), at the level of the operating system, so that whatever else writes
    there (a compiled library, a program the analysis starts without its own output) cannot put a line among the
    reports. Before, only Python's own ``print`` was turned aside, and one such line ended a chemist's analysis with
    "JSONDecodeError: Expecting value" after every compound had been compared."""
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _wait(go, store, cancelled):
    """In a process started ahead: warm the predictors, again before they would leave for want of work
    (``workers.IDLE_SECONDS``), until the file ``go`` exists. Raises ``Cancelled`` when stopped or never told to go."""
    import time
    from ... import workers
    from ...adapters.combined import warm
    from ...providers import load_settings
    solvent = load_settings(store).get("nmr_solvent")
    start = warmed = time.monotonic()
    warm(solvent)
    while not go.exists():
        if cancelled.is_set() or time.monotonic() - start > AHEAD_SECONDS:
            raise Cancelled()
        if time.monotonic() - warmed > workers.IDLE_SECONDS / 2:
            warmed = time.monotonic()
            warm(solvent)
        time.sleep(.05)


def child(argv) -> int:
    """The analysis process: ``argv`` is the experiment's folder, the stop file and the job ("analysis", "claude",
    "early" (as "claude", with the "prepared" and "settled" reports), "again", "pool", or "amounts" and a comparison's
    id); after "again", the go file of a process started ahead
    (``Ahead``). Reports go to stdout, one JSON line each."""
    from ... import tubes
    from ...analysis import AnalysisController
    from ...headless import analyse as chain, pool_job
    from ...screening_workflow import saved_screen
    from ...store import Store
    alive = _parent()
    threading.Thread(target=_leave_when_orphaned, args=(alive,), name="orphan-watch", daemon=True).start()
    cancelled = _Flag(argv[1], alive)
    out = reports()

    def send(report):
        out.write(json.dumps(report) + "\n")
        out.flush()

    store = Store(Path(argv[0]))
    try:
        if argv[2] == "amounts":
            screen = (store.list("spectral-screen", id=argv[3]) or [None])[-1] if argv[3:4] != [""] else saved_screen(store)
            tubes.compute(store, screen)
            send({"done": None})
        elif argv[2] == "estimate":
            from ...consult import analysis_estimate
            send({"done": analysis_estimate(argv[0])})
        elif argv[2] == "pool":
            pool_job(store, AnalysisController(store), cancelled=cancelled, say=lambda line: send({"say": line}))
            send({"done": None})
        elif argv[2] == "current":
            from ...headless import up_to_date
            send({"done": up_to_date(store)})
        elif argv[2] == "ahead":
            from ...workspace import build_ahead
            build_ahead(store)
            send({"done": None})
        else:
            if argv[3:]:   # started ahead (``Ahead``)
                _wait(Path(argv[3]), store, cancelled)
            early = argv[2] == "early"   # the Analysis starts on the headless chain's data-first stage (its ``prepared``)
            problem = chain(store, AnalysisController(store), progress=lambda sentence, fraction: send({"progress": [sentence, fraction]}),
                            cancelled=cancelled, say=lambda line: send({"say": line}), ready=lambda: send({"ready": True}),
                            again=argv[2] == "again", pool=argv[2] not in ("claude", "early"),
                            prepared=(lambda info: send({"prepared": info})) if early else None,
                            settled=(lambda info: send({"settled": info})) if early else None)
            send({"done": problem})
    except Cancelled:
        send({"cancelled": True})
    except Exception as error:
        traceback.print_exc()
        send({"error": f"{type(error).__name__}: {error}"})
    finally:
        store.close()
    return 0


class Consulting:
    """Claude's analysis beside one analysis by the app (``consult.two_pass``), in the form ``Runner`` takes."""

    def __init__(self, session, key):
        self.session, self.key, self.status = session, key, None
        self.analysed, self.stopped = threading.Event(), threading.Event()   # the app's own analysis has ended; stop asking
        self.asking, self.kept = None, None

    def start(self):
        """Start the calls on a thread of their own and return at once. ``Runner`` calls it once the comparison,
        amounts, balance and quality are saved; the question is built once the app's own analysis has ended
        (``consult.two_pass``), so the app's suggestions are in it."""
        from ... import consult
        if self.asking is not None:
            return

        def ask():
            try:
                self.kept = consult.two_pass(self.session.controller, self.key, session=self.session, analysed=self.analysed,
                                             cancelled=self.stopped.is_set)
            except Exception as error:   # said by follow_up, on the runner's thread
                traceback.print_exc()
                self.kept = error

        self.asking = threading.Thread(target=ask, name="quick analysis", daemon=True)
        self.asking.start()

    def follow_up(self, cancelled):
        """Once the app's own analysis has ended: the LLM's analysis in one call, a second where its reply asks for
        measurements (the app makes them between the two); the structures it adds are listed through the session.
        Returns the sentence and the ids added; None when it was stopped."""
        from ... import consult
        self.analysed.set()
        self.start()
        while self.asking.is_alive():
            if cancelled.is_set():
                self.cancel()
            self.asking.join(.2)
        kept = self.kept
        if isinstance(kept, Exception):
            raise kept
        if kept is None:
            return None
        self.status = "answered" if all(status == "answered" for status in kept["statuses"]) else next(
            status for status in kept["statuses"] if status != "answered")
        calls = "one call" if len(kept["statuses"]) == 1 else "two calls"   # a second where the first asked for measurements
        from ... import ai_services
        who = ai_services.first(ai_services.name())   # "The LLM", or the model chosen on another service
        said = {"answered": f"{who} analyzed in {calls} in {kept['seconds']:.0f} s",
                "timed out": f"{who}'s analysis reached its time limit",
                "cut off": f"{who}'s reply was cut off at its length limit",
                "declined": f"{who} declined the analysis"}.get(self.status, f"{who}'s analysis failed")
        cost = f", about {consult.money(kept['dollars'])}" if kept.get("dollars") else ""
        changed = (f" {len(kept['changed'])} earlier word{'' if len(kept['changed']) == 1 else 's'} changed"
                   + (f" ({', '.join(kept['changed'])})." if kept["changed"] else ".") if "changed" in kept else "")
        return (f"{said}{cost}: {len(kept['added'])} structure{'' if len(kept['added']) == 1 else 's'} added."
                + changed), kept["added"]

    def cancel(self):
        self.stopped.set()


class Stop(threading.Event):
    """The runner's stop. ``now``: the session is closing, so its children are ended at once instead of being given
    20 s to stop at their next check: what they would report is dropped (``Session.close``). A search for structures
    checks only between prediction batches, so closing a large crude waited 15.6 s on the window's thread."""
    now = False


class Runner(threading.Thread):
    """``report(kind, *values)`` is called on this thread with ("progress", sentence, fraction), then once with
    ("finished", remarks) or ("failed", sentence, remarks); ``remarks`` are the sentences a chemist should see.

    ``consultation`` (``Consulting``) is Claude's analysis: ``consultation.start()`` is called once the app's analysis
    has saved the comparison, amounts, balance and quality, and must return at once. Once the app's analysis has ended, ``consultation.follow_up(cancelled)``
    returns ``(sentence, ids of the structures it added)``, or None when it was stopped; ``consultation.cancel()``
    stops it. Added structures are predicted, and everything compared and measured again, by
    the headless chain with ``again=True``, which lists and proposes nothing. The search for structures that explain what is
    left then runs on the thread ``pool`` after ``finished`` (``propose``), which reports ("proposed", remarks) when it
    ends; ``after``: the previous analysis's ``pool``, waited for before this one starts. ``later``: the same order with no
    consultation, for the analysis an Analysis waits for (the search took 73 of a crude's 174 s, and the Analysis reads only
    its suggestions, in the app's guess). ``prepared`` and ``settled``, with ``later``: called on this thread with the
    chain's data-first stage and its end of scale moves (this module's chain), for the Analysis to start on.
    """

    def __init__(self, controller, report, consultation=None, read=None, analysed=False, after=None, later=False,
                 prepared=None, settled=None, background=False, idle=None):
        super().__init__(name="analyse", daemon=True)
        self.background = background   # the analysis that runs by itself: below normal priority, stopped at once
        self.idle = idle   # with ``background``: ``idle(cancelled)`` returns once the chemist has paused (``Session._wait_idle``)
        self.controller, self.report, self.consultation, self.read, self.later = controller, report, consultation, read, later
        self.prepared, self.settled = prepared, settled
        self.analysed = analysed   # the app's own analysis was made already (a batch makes every reaction's first): begin at the consultation
        self.ready = {}   # what ``read()`` returned: reads made here, after the analysis, for the window to keep
        self.cancelled = Stop()
        self.after, self.pool = after, None
        self.ahead = None   # ``Ahead``: the re-comparison's process, started while Claude writes

    def cancel(self, now=False):
        """Stop at the next step; ``now`` (and always for the analysis that runs by itself, which a click replaces):
        end the child processes at once (``Stop``)."""
        self.cancelled.now = self.cancelled.now or now or self.background
        self.cancelled.set()
        if self.consultation:
            self.consultation.cancel()

    def chain(self, remarks, again=False):
        """The app's analysis (``again``: after the list changed); then, after a consultation listed proposals,
        ``consult.guard``: a proposal with no NMR signal of its own that lowered a Found or Tentative compound's word
        is taken out and everything is compared again."""
        from ... import consult

        def once(again):
            if again and self.ahead is not None:   # the process started while Claude wrote
                ahead, self.ahead = self.ahead, None
                return ahead.go(progress=lambda sentence, fraction: self.report("progress", sentence, fraction),
                                cancelled=self.cancelled, say=remarks.append)
            early = {key: value for key, value in (("prepared", self.prepared), ("settled", self.settled)) if value}
            options = ({"again": True} if again else {"ready": self.consultation.start, "claude": True}
                       if self.consultation else {"claude": True, **early} if self.later else {})
            if self.background:
                options["low"] = True
            return analyse(self.controller.store, self.controller, progress=lambda sentence, fraction: self.report("progress", sentence, fraction),
                           cancelled=self.cancelled, say=remarks.append, **options)

        problem = once(again)
        moved = [] if problem else consult.guard(self.controller.store)
        if moved:
            del remarks[:]   # the next pass says them again
            problem = once(True)
            remarks.append("Kept out of the comparison, as an alternative that shares the signals of a compound and has no "
                           "NMR signal of its own: " + "; ".join(f"{entry['name']} (shares those of {entry['of_name']})" for entry in moved) + ".")
        return problem

    def run(self):
        remarks = []
        if self.after is not None:   # the last analysis's search, stopped: it must not write beside this one
            self.after.join()
        try:
            problem = None if self.analysed else self.chain(remarks)
            if self.consultation and not problem:
                self.report("progress", "Waiting for the LLM's analysis", -1.)
                # a stand-in chain (the tests') has no process to start ahead; a small computer has no memory for
                # one that waits with its predictors loaded
                if analyse is _ANALYSE and machine.works_ahead():
                    try:
                        self.ahead = Ahead(self.controller.store)
                    except OSError:   # the re-comparison then starts its own process, as before
                        traceback.print_exc()
                answer = self.consultation.follow_up(self.cancelled)
                if self.cancelled.is_set():
                    raise Cancelled()
                if answer is not None:
                    sentence, added = answer
                    if added:
                        del remarks[:]   # the next pass says them again
                        problem = self.chain(remarks, again=True)
                    remarks.append(sentence)
        except Cancelled:
            problem = STOPPED
        except Exception as error:   # the window must hear of it: a thread that dies silently leaves the throbber turning
            traceback.print_exc()
            problem = f"The analysis failed ({type(error).__name__}: {error})."
        if self.ahead is not None:   # not used: Claude added nothing, or the analysis stopped or failed
            self.ahead.drop()
            self.ahead = None
        if problem and self.consultation:   # started early, it keeps nothing of an analysis that did not end
            self.consultation.cancel()
        if self.background and self.idle is not None and problem != STOPPED:   # its reads and the window's update wait
            self.idle(self.cancelled)   # for a pause in the chemist's work: they held the window 40-140 ms mid-pan
        if self.read is not None and problem != STOPPED:
            try:   # on this thread, so the window does not reread the comparison when it hears the analysis end
                self.ready = self.read()
            except Exception:
                traceback.print_exc()
        if problem:
            self.report("failed", problem, remarks)
            return
        self.report("finished", remarks)
        if self.cancelled.is_set():
            return
        # the result first, then the search, then the next Analysis's workspace (``ahead``); a new
        # analysis stops this thread first, as ``pool``
        search = (self.consultation or self.later) and not self.analysed
        self.pool = threading.Thread(target=self._propose if search else self._ahead, name="pool", daemon=True)
        self.pool.start()

    def _propose(self):
        remarks = []
        try:
            propose(self.controller.store, cancelled=self.cancelled, say=remarks.append)
        except Cancelled:
            return
        except Exception as error:   # the result stands; the chemist is told the search failed
            traceback.print_exc()
            remarks.append(f"No structures were proposed ({type(error).__name__}: {error}).")
        if self.background and self.idle is not None:
            self.idle(self.cancelled)
        self.report("proposed", remarks)
        self._ahead()

    def _ahead(self):
        # a stand-in chain (the tests') has no process to make it in; on a small computer the next Analysis builds
        # its workspace when it is asked for (``machine.works_ahead``)
        if analyse is not _ANALYSE or self.cancelled.is_set() or not machine.works_ahead():
            return
        class Now:   # a stop ends the process at once: what it was making is of no use, and a new analysis waits for it
            now = True
            is_set = self.cancelled.is_set
        try:
            ahead(self.controller.store, cancelled=Now())
        except Cancelled:
            pass
        except Exception:   # the next Analysis builds its workspace itself
            traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(child(sys.argv[1:]))
