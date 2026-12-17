"""Prediction workers: separate processes, so the window never loads PyTorch.

The application drops one request at a time into a worker's spool folder and waits for the receipt.
A worker stays alive between requests, because starting Python and loading the models takes about ten
times as long as predicting one compound, and leaves once it has had no work for ``IDLE_SECONDS``.

A process of the app has its own NMRNet and nmrshiftdb2 workers, which it starts and ends. The CSP5 worker is shared
by every process of the app on the computer (the window, each analysis, a batch): its spool has a fixed place, and
it holds an operating-system lock on a file there for as long as it lives (``_served``). Whether it lives is read
from that lock alone, never from a process id kept in a file, and no process ends it by such an id: a worker stuck
in a request ends itself (``serve``).
"""
from __future__ import annotations

import argparse
import atexit
import collections
import faulthandler
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from .. import machine

NAMES = ("csp5", "nmrnet", "shiftdb")
# How long a worker stays loaded after its last request, by the computer's memory (``machine.worker_idle_seconds``):
# half an hour where memory is roomy, across long analyses and runs of many samples. With a minute, a later
# prediction in a run started the worker again (7 s; 136 s once while file opens were slow).
IDLE_SECONDS = machine.worker_idle_seconds()
STOP_SECONDS = 15
LOCK = "serving.lock"   # in a shared worker's spool: locked by the worker that serves it, for as long as it lives
_LOCKS = {name: threading.Lock() for name in NAMES}
_LIVE = {}      # name -> (process, spool folder, root it was started with): this process's own workers
_STARTED = {}   # name -> (process, spool folder): the shared worker this process started, which may outlive it
# Where the predictors take turns (``machine.predictors_by_turns``): the requests waiting for or held by each
# worker, the worker whose turn it is, and the shared worker's spool, to ask it to leave.
_TURN = threading.Condition()
_ASKED = collections.Counter()
_STATE = {"turn": None, "shared": {}}


MIRROR_ONLY = "Predicted as one enantiomer; both give the same spectrum in an achiral solvent."


def one_enantiomer(mol):
    """``mol`` with its open stereo decided, when what is left open is only a choice between mirror images: one
    stereocentre, or several whose two choices are enantiomers, with nothing else specified (a specified centre would
    make the other choice a diastereomer). Both mirror images give the same NMR spectrum in an achiral solvent, so
    either may be predicted; the one with the first canonical SMILES is taken, so the choice is repeatable. Atom
    order is kept. When the open stereo leaves no real choice (one stereoisomer), that one is returned.

    None when the choice includes a diastereomer or a double bond's geometry, or the molecule has stereo groups:
    those are predicted only once the chemist decides."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    if mol.GetStereoGroups():
        return None
    left = open_stereo(mol)
    if not left or any(element.type != Chem.StereoType.Atom_Tetrahedral for element in left):
        return None
    options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, tryEmbedding=False)
    isomers = list(EnumerateStereoisomers(Chem.Mol(mol), options=options))

    def smiles(item):
        return Chem.MolToSmiles(Chem.RemoveHs(item))

    if len(isomers) == 1:
        return isomers[0]
    if len(isomers) > 2:
        if len(left) <= 5 and len(isomers) <= 32:
            from ..diastereomers import buildable
            isomers = [item for item in isomers if buildable(smiles(item))]
            if len(isomers) == 1:
                return isomers[0]
        if len(isomers) != 2:
            return None
    mirror = Chem.Mol(isomers[0])
    for atom in mirror.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    if smiles(mirror) != smiles(isomers[1]):
        return None
    return min(isomers, key=smiles)


def submitted_smiles(text: str) -> str:
    """The SMILES a structure is predicted as: ``text`` itself, or, when its open stereo is only a choice between
    mirror images, the enantiomer ``one_enantiomer`` picks (so a batch and the check of its answer agree)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(text)
    if mol is None or not open_stereo(mol):
        return text
    chosen = one_enantiomer(mol)
    return Chem.MolToSmiles(chosen) if chosen is not None else text


def open_stereo(mol) -> list:
    """The stereo elements of a molecule that are left open and that a 3D structure needs decided.

    RDKit also reports a double bond to a linear atom (C=N+=N- of a diazo compound, N=N+=N- of an azide, N=C=O,
    N=C=N, C=C=C): there is no cis or trans there, so those are left out. A chain of an odd number of cumulated
    double bonds (one: an alkene; three: a butatriene) does have the two geometries and stays in.
    """
    from rdkit import Chem

    def cumulated(bond):
        """How many double bonds stand in one unbranched row with this one, itself included."""
        count, seen = 1, {bond.GetIdx()}
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            while True:
                onward = [other for other in atom.GetBonds() if other.GetBondType() == Chem.BondType.DOUBLE and other.GetIdx() not in seen]
                if len(onward) != 1 or atom.GetDegree() != 2:
                    break
                seen.add(onward[0].GetIdx())
                count += 1
                atom = onward[0].GetOtherAtom(atom)
        return count

    return [element for element in Chem.FindPotentialStereo(mol)
            if element.specified != Chem.StereoSpecified.Specified
            and not (element.type == Chem.StereoType.Bond_Double and cumulated(mol.GetBondWithIdx(element.centeredOn)) % 2 == 0)]


class WorkerError(RuntimeError):
    """A failure with a sentence fit to show the user; never carries a traceback or log text."""

    def __init__(self, message, code="calculation_failed"):
        super().__init__(message)
        self.code = code


class WorkerCancelled(WorkerError):
    pass


def runtime_root():
    """The folder that holds the model files: the one the environment variable SHIFT_HAPPENS_PREDICTION names when set
    (the installed program's launcher sets it to the program folder's ``prediction``; a worktree or a test points it at
    another checkout's models), otherwise ``.local/prediction`` of the checkout.
    """
    if os.environ.get("SHIFT_HAPPENS_PREDICTION"):
        candidates = [Path(os.environ["SHIFT_HAPPENS_PREDICTION"])]
    else:
        candidates = [parent / ".local" / "prediction" for parent in Path(__file__).resolve().parents]
    for folder in candidates:
        if folder.is_dir():
            return folder
    raise WorkerError("The prediction files were not found. Reinstall Shift Happens.", "runtime_missing")


def manifest(path) -> dict:
    """The JSON object in a prediction folder's manifest; ``WorkerError`` when the file is missing, over 2 MB or
    holds anything else."""
    try:
        if Path(path).stat().st_size > 2_000_000:
            raise ValueError
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (OSError, ValueError, UnicodeError):
        raise WorkerError("The prediction files were not found. Reinstall Shift Happens.", "runtime_missing") from None


def is_digest(value) -> bool:
    """Whether ``value`` is written as a SHA-256, the form in which a manifest pins a file."""
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def setting(config, name, default, lower, upper, integer=False):
    """``config[name]``, or ``default``, as a number from ``lower`` to ``upper``; ``WorkerError`` when it is not one."""
    value = config.get(name, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not lower <= value <= upper or integer and int(value) != value):
        raise WorkerError(f"The prediction setting {name} is not valid.", "runtime_missing")
    return int(value) if integer else float(value)


def digest_file(path, cancelled) -> str:
    """The SHA-256 of a file, read a megabyte at a time so that a cancellation is noticed (``WorkerCancelled``)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if cancelled.is_set():
                raise WorkerCancelled("Prediction cancelled.", "cancelled")
            digest.update(chunk)
    return digest.hexdigest()


def command(name):
    """How to start worker ``name``: the environment's Python on this package."""
    return [sys.executable, "-m", __name__, name]


# ---- application side ---------------------------------------------------------------------------------

def _stop(name):
    process, spool, _ = _LIVE.pop(name)
    if process.poll() is None:
        process.kill()
        process.wait(timeout=5)
    shutil.rmtree(spool, ignore_errors=True)


def stop_idle(name):
    """Let worker ``name`` go when this process started it and none of this process's requests is using it: the
    start-up check leaves no model in memory. This process's own worker is ended. The shared one, which another
    process of the app may have begun to use meanwhile, is asked to leave once it has no request (``serve``); a
    shared worker that another process started is left as it is."""
    if _LOCKS[name].acquire(blocking=False):
        try:
            if name in _LIVE:
                _stop(name)
            elif name in _STARTED and _STARTED[name][0].poll() is None:
                try:
                    (_STARTED[name][1] / "leave").touch()
                except OSError:
                    pass
        finally:
            _LOCKS[name].release()


def _wait_for_turn(name, cancelled):
    """Wait until no request is waiting for or held by the worker whose turn it is and, of the workers then asked
    for, ``name`` comes first in ``NAMES``: nmrshiftdb2, which every compound needs after its main predictor, is
    last, so in an analysis each predictor is loaded once. The worker whose turn ends is let go: its own process
    is ended, and the shared one, which another process of the app may be using, is asked to leave once it has
    no request (``serve``)."""
    with _TURN:
        _ASKED[name] += 1
        try:
            while _STATE["turn"] != name:
                last = _STATE["turn"]
                if not _ASKED[last] and name == next(kind for kind in (*NAMES, *_ASKED) if _ASKED[kind]):
                    if last in _LIVE and _LOCKS[last].acquire(blocking=False):
                        try:
                            _stop(last)
                        except subprocess.TimeoutExpired:   # it was killed; the system has yet to say so
                            pass
                        finally:
                            _LOCKS[last].release()
                    elif last in _STATE["shared"]:
                        try:
                            (_STATE["shared"][last] / "leave").touch()
                        except OSError:
                            pass
                    _STATE["turn"] = name
                    break
                if cancelled.is_set():
                    raise WorkerCancelled("Prediction cancelled.", "cancelled")
                _TURN.wait(.05)
        except BaseException:
            _ASKED[name] -= 1
            _TURN.notify_all()
            raise


def _turn_done(name):
    with _TURN:
        _ASKED[name] -= 1
        _TURN.notify_all()


@atexit.register
def _stop_all():
    for name in list(_LIVE):
        _stop(name)


def _use_shared_worker(name: str) -> bool:
    return name == "csp5" and "PYTEST_CURRENT_TEST" not in os.environ and os.environ.get("SH_PRIVATE_WORKERS") != "1"


def _shared_spool(name: str, root) -> Path:
    import hashlib
    tag = hashlib.sha1(f"{sys.executable}|{Path(root).resolve()}".encode("utf-8")).hexdigest()[:12]
    spool = Path(tempfile.gettempdir()) / f"sh-shared-worker-v2-{name}-{tag}"
    spool.mkdir(parents=True, exist_ok=True)
    return spool


def _lock(path):
    """A descriptor of the file ``path`` with the file locked for this process, or None when another process holds
    the lock. The system takes the lock back when the descriptor is closed or the process ends, however it ends, so
    a held lock says its holder lives. A process id kept in a file says no such thing: the system gives the id of
    a process that has ended to the next program."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        return None
    return descriptor


def _served(spool) -> bool:
    """Whether a shared worker serves ``spool`` now: it holds the spool's lock from its start to its end."""
    try:
        descriptor = _lock(Path(spool) / LOCK)
    except FileNotFoundError:   # the folder is gone, and with it any worker of it
        return False
    except OSError:             # the file refused to open for a moment: no sign that a worker has left
        return True
    if descriptor is None:
        return True
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    os.close(descriptor)
    return False


def _shared_alive(name, spool) -> bool:
    """Whether a shared worker serves ``spool``, or the one this process started is on its way to (it takes the lock
    once its Python has started)."""
    started = _STARTED.get(name)
    return _served(spool) or bool(started and started[1] == spool and started[0].poll() is None)


def _taken_back(job) -> bool:
    """Take a request out of a shared spool again; False when the worker has it (it removes what it reads)."""
    try:
        job.unlink()
    except OSError:
        return False
    return True


def _end_unserving(name, spool):
    """End the shared worker this process started if it runs without serving its spool, after a request has waited
    its whole time limit for it: it never came to serve. It is this process's own child and is ended by its handle;
    the next request starts another."""
    started = _STARTED.get(name)
    if started and started[1] == spool and started[0].poll() is None and not _served(spool):
        started[0].kill()
        del _STARTED[name]


def _live(name, root):
    """The running worker for ``name`` as ``(process, spool)``, started if there is none or it has left; the process
    is None for the shared worker, which may be another process's and outlives this one."""
    if _use_shared_worker(name):
        spool = _shared_spool(name, root)
        if not _shared_alive(name, spool):
            options = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT, "shell": False}
            if os.name == "nt":
                # not DETACHED_PROCESS: with it Windows ignores CREATE_NO_WINDOW, and an environment's python.exe (a
                # launcher that starts the real Python) then opened a console window for as long as the worker ran
                options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                options["start_new_session"] = True
            try:
                (spool / "leave").unlink(missing_ok=True)   # asked of a worker that had left already
                with (spool / "worker.log").open("ab") as log:
                    process = subprocess.Popen([*command(name), "--root", str(root), "--spool", str(spool)],
                                               stdout=log, **options)
            except OSError:
                raise WorkerError("The prediction program could not start. Reinstall Shift Happens.", "runtime_missing") from None
            machine.behind_the_window(process)
            _STARTED[name] = (process, spool)
        return None, spool
    if name in _LIVE and (_LIVE[name][0].poll() is not None or _LIVE[name][2] != str(root)):
        _stop(name)
    if name not in _LIVE:
        spool = Path(tempfile.mkdtemp(prefix=f"shift-happens-{name}-"))
        options = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT, "shell": False}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            with (spool / "worker.log").open("wb") as log:
                process = subprocess.Popen([*command(name), "--root", str(root), "--spool", str(spool),
                                            "--owner", str(os.getpid())], stdout=log, **options)
        except OSError:
            shutil.rmtree(spool, ignore_errors=True)
            raise WorkerError("The prediction program could not start. Reinstall Shift Happens.", "runtime_missing") from None
        machine.behind_the_window(process)
        _LIVE[name] = (process, spool, str(root))
    return _LIVE[name][:2]


def read_json(path, patience=2.):
    """The JSON that another process has just put at ``path``.

    On Windows a file renamed into place a moment ago can refuse to open ("Access is denied", while something
    else still holds it): 39 of 3,300 such reads failed on the development laptop. A refused read is therefore
    tried again for ``patience`` seconds before it counts as a failure.
    """
    deadline = time.monotonic() + patience
    while True:
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.01)


class _Stages:
    """Report the fixed stage lines a worker prints; nothing else from its log reaches the user."""

    def __init__(self, path, stages, callback):
        self.path, self.stages, self.callback = path, stages or {}, callback
        self.offset = path.stat().st_size if path.is_file() else 0
        self.pending = b""

    def poll(self):
        if not self.callback or not self.stages:
            return
        try:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                chunk = handle.read(64 * 1024)
                self.offset = handle.tell()
        except OSError:
            return
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        self.pending = self.pending[-256:]
        for line in lines:
            stage = self.stages.get(line.rstrip(b"\r").decode("utf-8", "replace"))
            if stage:
                self.callback(stage)


def run(name, root, request, directory, cancelled, timeout_seconds, stages=None, progress=None):
    """Have worker ``name`` answer one request and return its receipt.

    ``stages`` maps the worker's printed stage lines to the text shown as progress. A request that is
    cancelled or runs past ``timeout_seconds`` is asked to stop; a worker that has not answered
    fifteen seconds later is ended, and the next request starts a new one. A worker that left without
    reading the request (its idle time ran out as the request came) is replaced once, and the new one
    answers.

    The shared worker may be busy for another process, so it is not ended from here. A request it has yet to read
    when it is cancelled or its time is up is taken back out of the spool; one it holds without an answer is left
    to the worker, which ends itself once it has had the request for the time limit and twice the fifteen seconds
    (``serve``), and the next request then starts a new one.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {key: directory / f"{key}.{suffix}" for key, suffix in (("input", "json"), ("output", "json"), ("cancel", "flag"))}
    if any(path.exists() for path in paths.values()):
        raise WorkerError("Use a new folder for each prediction request.", "invalid_request")
    paths["input"].write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
    by_turns = machine.predictors_by_turns()
    if by_turns:
        _wait_for_turn(name, cancelled)
    while not _LOCKS[name].acquire(timeout=.1):
        if cancelled.is_set():
            if by_turns:
                _turn_done(name)
            raise WorkerCancelled("Prediction cancelled.", "cancelled")

    def hand_over():
        """The request, dropped into the spool of the running worker (started if there is none), with the age at
        which a worker still on it is to end itself."""
        process, spool = _live(name, root)
        if process is None:
            _STATE["shared"][name] = spool
        job = spool / f"{time.monotonic_ns()}-{os.getpid()}.job"
        job.with_suffix(".new").write_text(json.dumps({**{key: str(path) for key, path in paths.items()},
                                                       "seconds": timeout_seconds + 2 * STOP_SECONDS}), encoding="utf-8")
        job.with_suffix(".new").replace(job)
        return process, spool, job, _Stages(spool / "worker.log", stages, progress)

    try:
        process, spool, job, watcher = hand_over()
        deadline, stopping_at, timed_out, replaced = time.monotonic() + timeout_seconds, None, False, False
        while not paths["output"].is_file():
            watcher.poll()
            dead = process.poll() is not None if process else not _shared_alive(name, spool)
            if dead:
                unread = job.exists()   # asked before ``_stop`` removes the worker's own spool
                if process:
                    _stop(name)
                if unread and not replaced:
                    # The worker left for want of work between being found alive and the request's arrival: it
                    # never read the request, so a new one may take it. With half an hour of idle time this
                    # was rare; on a small computer a worker leaves after 20 s (``machine``). Once only: a
                    # worker that cannot start is reported the second time.
                    replaced = True
                    job.unlink(missing_ok=True)
                    process, spool, job, watcher = hand_over()
                    continue
                raise WorkerError("The prediction program stopped before it answered. Try again.", "runtime_failed")
            timed_out = timed_out or time.monotonic() >= deadline
            if cancelled.is_set() or timed_out:
                if stopping_at is None:
                    paths["cancel"].write_text("cancel\n", encoding="ascii")
                    stopping_at = time.monotonic()
                    if process is None and _taken_back(job):
                        if timed_out:
                            _end_unserving(name, spool)
                        break
                elif time.monotonic() - stopping_at > STOP_SECONDS:
                    if process:
                        _stop(name)
                    break
            time.sleep(.02)
        watcher.poll()
    finally:
        _LOCKS[name].release()
        if by_turns:
            _turn_done(name)
    if timed_out:
        raise WorkerError("The prediction took longer than its time limit and was stopped.", "timeout")
    if cancelled.is_set():
        raise WorkerCancelled("Prediction cancelled.", "cancelled")
    try:
        if paths["output"].stat().st_size > 4_000_000:
            raise ValueError
        result = read_json(paths["output"])
        if not isinstance(result, dict):
            raise ValueError
    except (OSError, ValueError, UnicodeError):
        raise WorkerError("The prediction program returned an unreadable answer.", "invalid_receipt") from None
    if result.get("status") == "cancelled":
        raise WorkerCancelled("Prediction cancelled.", "cancelled")
    if result.get("status") != "completed":
        message, code = result.get("error"), str(result.get("error_code", "runtime_failed"))[:80]
        if not isinstance(message, str) or len(message) > 1500:
            message = "The prediction failed."
        raise WorkerError(message, code)
    return result


# ---- worker side --------------------------------------------------------------------------------------

def owner_alive(pid):
    """Whether the process that started this worker still runs, as a test to call. On Windows a handle to process
    ``pid`` taken now: exact even when the number is given to another process later, and needed because this
    process's own parent there can be the virtual environment's python.exe launcher, which lives as long as this
    process does. On other systems this process's parent: a process whose parent ended is given another. A
    process that cannot be asked about counts as running, and the worker then leaves by its idle time."""
    if os.name != "nt":
        first = os.getppid()
        return lambda: os.getppid() == first
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    handle = kernel.OpenProcess(0x00100000, False, int(pid))   # SYNCHRONIZE
    if not handle:
        return lambda: True
    return lambda: kernel.WaitForSingleObject(handle, 0) != 0     # 0: the process has ended


def _alone(spool):
    """The spool's lock for this worker, kept until the descriptor returned is closed or the process ends; None when
    another worker holds it. Tried for two seconds: a request's look at the lock (``_served``) holds it for an
    instant, and a worker that has just ended may not have given it back yet."""
    until = time.monotonic() + 2
    while True:
        descriptor = _lock(Path(spool) / LOCK)
        if descriptor is not None or time.monotonic() >= until:
            return descriptor
        time.sleep(.05)


def serve(answer, spool, idle_seconds=IDLE_SECONDS, owner=None):
    """Answer the requests dropped into ``spool`` with ``answer(request, cancel_file)`` until none comes for
    ``idle_seconds``, or until a file ``leave`` is found there while no request waits (a process whose predictors
    take turns asks so; a request that comes as the worker leaves is taken by a new one, ``run``), or until
    ``owner()``, asked once a second between requests, says the process that started this worker has ended. That
    process stops its workers as it exits, but only an exit that runs its exit handlers does: the program ends
    without them (``__main__``), so does an analysis process whose window is gone, and a killed process runs
    nothing. Their predictors then stayed, models loaded, until the idle time ran out.

    A worker without an owner is the shared one. It serves under the spool's lock, which says to every process of
    the app that it lives (``_served``), and returns without serving when another worker holds the lock.

    A request names the age, in seconds from its being read, at which its requester has long stopped waiting
    (``run``). A worker still on the request then is stuck in it and ends itself, so the next request starts
    another: nothing outside would know which process to end. The timer is faulthandler's own thread, which runs
    while the stuck call keeps the interpreter to itself (a Python thread would wait for it), and it writes where
    the worker was to the worker's log.

    A request whose requester has gone, with its folder, is passed over: neither a request taken back out of the
    spool nor an answer that can no longer be written ends the worker."""
    spool = Path(spool)
    lock = None
    if owner is None:
        lock = _alone(spool)
        if lock is None:
            return
    try:
        last = asked = time.monotonic()
        while time.monotonic() - last < idle_seconds:
            jobs = sorted(spool.glob("*.job"))
            if not jobs:
                if (spool / "leave").exists():
                    (spool / "leave").unlink(missing_ok=True)
                    break
                if owner and time.monotonic() - asked >= 1:
                    asked = time.monotonic()
                    if not owner():
                        break
                time.sleep(.02)
                continue
            try:
                paths = read_json(jobs[0])
                jobs[0].unlink()
            except OSError:   # its requester took it back as this worker reached for it
                time.sleep(.02)
                continue
            output = Path(paths["output"])
            if not Path(paths["input"]).is_file():
                continue
            seconds = paths.get("seconds")
            timed = isinstance(seconds, (int, float)) and seconds > 0
            if timed:
                try:
                    faulthandler.dump_traceback_later(seconds, exit=True)
                except (AttributeError, OSError, RuntimeError, ValueError):   # no error stream to write to: no timer
                    timed = False
            try:
                if Path(paths["input"]).stat().st_size > 2_000_000:
                    raise WorkerError("Prediction request is too large.", "invalid_request")
                result = answer(read_json(paths["input"]), paths["cancel"])
            except WorkerError as error:
                result = {"status": "cancelled" if error.code == "cancelled" else "failed", "error": str(error), "error_code": error.code}
            except Exception:   # the receipt carries a fixed sentence; details stay in the worker's own log
                import traceback
                traceback.print_exc()
                result = {"status": "failed", "error": "The prediction program could not complete this compound.", "error_code": "runtime_failed"}
            finally:
                if timed:
                    faulthandler.cancel_dump_traceback_later()
            try:
                output.with_suffix(".new").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
                output.with_suffix(".new").replace(output)
            except OSError:   # its requester stopped waiting and removed the folder: nobody reads this answer
                pass
            last = time.monotonic()
    finally:
        if lock is not None:
            os.close(lock)


def main(argv):
    parser = argparse.ArgumentParser(description="Shift Happens prediction worker")
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--owner", type=int, help="the process this worker is for; without it, a worker shared by all")
    options = parser.parse_args(argv)
    module = import_module(f"{__name__}.{options.name}")
    serve(lambda request, cancel_file: module.predict(request, options.root, cancel_file), options.spool,
          owner=owner_alive(options.owner) if options.owner else None)
    return 0
