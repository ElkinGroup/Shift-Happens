"""The worker runner with a stand-in worker: one live process answers several requests, stops when asked."""
import collections
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import pytest

from reactionnmr import workers

# A worker that needs no model: it echoes the request, sleeps when told to, and honours the cancel file.
STAND_IN = '''
import os, sys, time
from pathlib import Path
from reactionnmr import workers

def answer(request, cancel_file):
    print("stage one", flush=True)
    if request.get("fail"):
        raise workers.WorkerError("No model for this element.", "unsupported_elements")
    if request.get("crash"):
        os._exit(3)
    if request.get("empty"):   # an answer file that is there but empty, as a receipt caught while it is written
        (Path(cancel_file).parent / "output.json").write_text("")
        time.sleep(1)
    until = time.monotonic() + request.get("sleep", 0)
    while time.monotonic() < until:
        if Path(cancel_file).exists() and not request.get("deaf"):
            raise workers.WorkerError("cancelled", "cancelled")
        time.sleep(.01)
    return {"status": "completed", "echo": request["value"], "pid": os.getpid()}

workers.serve(answer, sys.argv[sys.argv.index("--spool") + 1], idle_seconds=float(sys.argv[1]),
              owner=workers.owner_alive(int(sys.argv[sys.argv.index("--owner") + 1])) if "--owner" in sys.argv else None)
'''


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """Point the runner at the stand-in; yields a function that sets how long the worker waits for work."""
    monkeypatch.setattr(workers, "_LOCKS", {"stand-in": threading.Lock()})
    monkeypatch.setattr(workers, "_LIVE", {})
    monkeypatch.setenv("PYTHONPATH", str(next(path for path in sys.path if path.endswith("src"))))

    def use(idle_seconds=30):
        monkeypatch.setattr(workers, "command", lambda name: [sys.executable, "-c", STAND_IN, str(idle_seconds)])
    use()
    yield use
    workers._stop_all()


def ask(tmp_path, label, request, cancelled=None, timeout=20, progress=None):
    return workers.run("stand-in", tmp_path, request, tmp_path / label, cancelled or threading.Event(), timeout,
                       {"stage one": "First stage"}, progress)


def test_one_process_answers_consecutive_requests_and_reports_its_stages(stand_in, tmp_path):
    stages = []
    first = ask(tmp_path, "a", {"value": 1}, progress=stages.append)
    second = ask(tmp_path, "b", {"value": 2}, progress=stages.append)
    assert (first["echo"], second["echo"]) == (1, 2) and first["pid"] == second["pid"]
    assert stages == ["First stage", "First stage"]
    with pytest.raises(workers.WorkerError, match="new folder"):
        ask(tmp_path, "a", {"value": 3})


def test_a_failure_keeps_its_sentence_and_code_and_the_worker_stays_usable(stand_in, tmp_path):
    with pytest.raises(workers.WorkerError, match="No model for this element") as failure:
        ask(tmp_path, "a", {"value": 1, "fail": True})
    assert failure.value.code == "unsupported_elements"
    assert ask(tmp_path, "b", {"value": 2})["echo"] == 2


def test_an_empty_answer_is_a_failure_of_that_request_alone(stand_in, tmp_path):
    with pytest.raises(workers.WorkerError, match="unreadable answer") as failure:
        ask(tmp_path, "a", {"value": 1, "empty": True})
    assert failure.value.code == "invalid_receipt"
    assert ask(tmp_path, "b", {"value": 2})["echo"] == 2


def test_a_cancelled_request_stops_and_the_same_process_takes_the_next(stand_in, tmp_path):
    first = ask(tmp_path, "a", {"value": 1})
    cancelled = threading.Event()
    threading.Timer(.3, cancelled.set).start()
    started = time.monotonic()
    with pytest.raises(workers.WorkerCancelled):
        ask(tmp_path, "b", {"value": 2, "sleep": 30}, cancelled)
    assert time.monotonic() - started < 10
    assert ask(tmp_path, "c", {"value": 3})["pid"] == first["pid"]


def test_a_request_past_its_time_limit_is_stopped(stand_in, tmp_path):
    with pytest.raises(workers.WorkerError, match="time limit") as failure:
        ask(tmp_path, "a", {"value": 1, "sleep": 30}, timeout=.3)
    assert failure.value.code == "timeout"


def test_a_worker_that_ignores_the_stop_request_is_ended_and_replaced(stand_in, tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "STOP_SECONDS", .3)
    first = ask(tmp_path, "a", {"value": 1})
    cancelled = threading.Event()
    threading.Timer(.2, cancelled.set).start()
    with pytest.raises(workers.WorkerCancelled):
        ask(tmp_path, "b", {"value": 2, "sleep": 30, "deaf": True}, cancelled)
    assert ask(tmp_path, "c", {"value": 3})["pid"] != first["pid"]


def test_a_worker_that_dies_is_reported_and_the_next_request_starts_another(stand_in, tmp_path):
    with pytest.raises(workers.WorkerError, match="stopped before it answered"):
        ask(tmp_path, "a", {"value": 1, "crash": True})
    assert ask(tmp_path, "b", {"value": 2})["echo"] == 2


def test_an_idle_worker_leaves_and_a_later_request_starts_a_new_one(stand_in, tmp_path):
    stand_in(idle_seconds=.3)
    first = ask(tmp_path, "a", {"value": 1})
    process = workers._LIVE["stand-in"][0]
    process.wait(timeout=10)
    assert ask(tmp_path, "b", {"value": 2})["pid"] != first["pid"]


def test_a_request_that_reaches_a_worker_as_it_leaves_is_answered_by_a_new_one(stand_in, tmp_path, monkeypatch):
    started = []

    def command(name):   # the first worker leaves without a look at its spool, as one whose idle time has just run out
        started.append(name)
        return [sys.executable, "-c", STAND_IN, "0" if len(started) == 1 else "30"]
    monkeypatch.setattr(workers, "command", command)
    assert ask(tmp_path, "a", {"value": 1})["echo"] == 1 and len(started) == 2
    assert ask(tmp_path, "b", {"value": 2})["echo"] == 2 and len(started) == 2      # the new worker stays


def test_a_worker_that_leaves_unread_twice_is_reported(stand_in, tmp_path):
    stand_in(idle_seconds=0)
    with pytest.raises(workers.WorkerError, match="stopped before it answered"):
        ask(tmp_path, "a", {"value": 1})


@pytest.fixture
def by_turns(monkeypatch):
    """A small computer with two predictors, "first" and "second"; yields the names of the workers started and,
    for each, the workers that were alive as it was started."""
    monkeypatch.setenv("SHIFT_HAPPENS_MEMORY_MB", "3900")
    monkeypatch.setenv("PYTHONPATH", str(next(path for path in sys.path if path.endswith("src"))))
    monkeypatch.setattr(workers, "NAMES", ("first", "second"))
    monkeypatch.setattr(workers, "_LOCKS", {"first": threading.Lock(), "second": threading.Lock()})
    monkeypatch.setattr(workers, "_LIVE", {})
    monkeypatch.setattr(workers, "_ASKED", collections.Counter())
    monkeypatch.setattr(workers, "_STATE", {"turn": None, "shared": {}})
    started, beside = [], []

    def command(name):
        started.append(name)
        beside.append(sorted(workers._LIVE))
        return [sys.executable, "-c", STAND_IN, "30"]
    monkeypatch.setattr(workers, "command", command)
    yield started, beside
    workers._stop_all()


def test_on_a_small_computer_each_predictor_is_loaded_once_and_let_go_before_the_next(by_turns, tmp_path):
    """Three compounds on threads, as an analysis runs them: each through "first", then through "second"."""
    started, beside = by_turns
    echoed, failed = [], []

    def compound(index):
        try:
            for name in ("first", "second"):
                answer = workers.run(name, tmp_path, {"value": index, "sleep": .2}, tmp_path / f"{name}-{index}", threading.Event(), 30)
                echoed.append((name, answer["echo"]))
        except Exception as error:
            failed.append(error)
    threads = [threading.Thread(target=compound, args=(index,)) for index in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not failed and sorted(echoed) == [(name, index) for name in ("first", "second") for index in range(3)]
    assert started == ["first", "second"]      # every compound went through "first" before any reached "second"
    assert beside == [[], []]                    # and "first" had been ended when "second" was started


def test_a_request_that_waits_for_its_turn_can_be_cancelled(by_turns, tmp_path):
    started, _ = by_turns
    busy = threading.Thread(target=workers.run, args=("first", tmp_path, {"value": 1, "sleep": 1.5}, tmp_path / "a", threading.Event(), 30))
    busy.start()
    until = time.monotonic() + 20
    while not started and time.monotonic() < until:
        time.sleep(.01)
    stopped = threading.Event()
    stopped.set()
    with pytest.raises(workers.WorkerCancelled):
        workers.run("second", tmp_path, {"value": 2}, tmp_path / "b", stopped, 30)
    assert started == ["first"] and not workers._ASKED["second"]
    busy.join(30)
    assert workers.run("second", tmp_path, {"value": 3}, tmp_path / "c", threading.Event(), 30)["echo"] == 3


def test_a_worker_asked_to_leave_does_so_once_it_has_no_request(stand_in, tmp_path):
    first = ask(tmp_path, "a", {"value": 1})
    process, spool, _ = workers._LIVE["stand-in"]
    (spool / "leave").touch()
    process.wait(timeout=10)
    assert not (spool / "leave").exists()
    assert ask(tmp_path, "b", {"value": 2})["pid"] != first["pid"]


OWNER = '''
import os, sys, threading
from reactionnmr import workers
workers.command = lambda name: [sys.executable, "-c", sys.argv[3], "60"]
answer = workers.run("shiftdb", sys.argv[1], {"value": 1}, sys.argv[2], threading.Event(), 30)
print(answer["pid"], flush=True)
os._exit(0)      # as the program ends: no exit handler stops the worker
'''


def running(pid):
    """Whether the process this test has just been told of still runs."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_a_worker_leaves_when_the_process_that_started_it_ends_without_stopping_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(next(path for path in sys.path if path.endswith("src"))))
    done = subprocess.run([sys.executable, "-c", OWNER, str(tmp_path), str(tmp_path / "a"), STAND_IN],
                          capture_output=True, text=True, timeout=60)
    worker = int(done.stdout.split()[-1])      # the worker answered and has a minute of idle time ahead
    until = time.monotonic() + 15
    while running(worker) and time.monotonic() < until:
        time.sleep(.1)
    assert not running(worker)


def test_a_worker_serves_on_while_its_owner_runs_and_no_longer(tmp_path):
    asked = []

    def owner():
        asked.append(time.monotonic())
        return len(asked) < 2
    began = time.monotonic()
    workers.serve(lambda request, cancel_file: {}, tmp_path, idle_seconds=60, owner=owner)
    assert len(asked) == 2 and 1.5 < time.monotonic() - began < 10      # asked once a second, gone at the second no


@pytest.mark.skipif(os.name != "nt", reason="the handle to the owner's process is Windows's way")
def test_on_windows_the_owner_is_the_process_named_not_the_parent(tmp_path):
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        alive = workers.owner_alive(owner.pid)
        assert alive()
    finally:
        owner.kill()
        owner.wait(timeout=10)
    assert not alive()


@pytest.mark.skipif(os.name == "nt", reason="a process whose parent ended is given another parent: not on Windows")
def test_elsewhere_the_owner_is_the_parent_this_process_started_with(monkeypatch):
    alive = workers.owner_alive(0)
    assert alive()
    monkeypatch.setattr(os, "getppid", lambda: 1)
    assert not alive()


def test_a_worker_is_the_environment_s_python_on_the_workers_package():
    assert workers.command("csp5") == [sys.executable, "-m", "reactionnmr.workers", "csp5"]


def test_the_models_are_where_the_variable_says_or_in_the_checkout(monkeypatch, tmp_path):
    named, checkout = tmp_path / "named", tmp_path / "checkout"
    for folder in (named, checkout / ".local" / "prediction"):
        folder.mkdir(parents=True)
    monkeypatch.setattr(workers, "__file__", str(checkout / "src" / "reactionnmr" / "workers" / "__init__.py"))
    monkeypatch.delenv("SHIFT_HAPPENS_PREDICTION", raising=False)
    assert workers.runtime_root() == checkout / ".local" / "prediction"
    monkeypatch.setenv("SHIFT_HAPPENS_PREDICTION", str(named))
    assert workers.runtime_root() == named
    monkeypatch.setenv("SHIFT_HAPPENS_PREDICTION", str(tmp_path / "absent"))    # a wrong name is an error, not a fallback
    with pytest.raises(workers.WorkerError, match="not found"):
        workers.runtime_root()


def test_the_receipt_of_a_failed_request_never_carries_a_traceback(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    paths = {key: str(tmp_path / f"{key}.json") for key in ("input", "output", "cancel")}
    (tmp_path / "input.json").write_text(json.dumps({"secret": "CCO"}), encoding="utf-8")
    (spool / "1.job").write_text(json.dumps(paths), encoding="utf-8")

    def answer(request, cancel_file):
        raise KeyError(request["secret"])

    workers.serve(answer, spool, idle_seconds=.2)
    receipt = json.loads((tmp_path / "output.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed" and "CCO" not in json.dumps(receipt)


def test_a_receipt_that_refuses_to_open_for_a_moment_is_read_all_the_same(tmp_path, monkeypatch):
    """Windows can refuse a file for an instant after another process renamed it into place; that is not a bad receipt."""
    receipt = tmp_path / "output.json"
    receipt.write_text('{"status": "completed"}', encoding="utf-8")
    read, refusals = Path.read_text, []

    def refuse_twice(self, *args, **kwargs):
        if self == receipt and len(refusals) < 2:
            refusals.append(self)
            raise PermissionError(13, "Permission denied")
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse_twice)
    assert workers.read_json(receipt) == {"status": "completed"} and len(refusals) == 2
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    with pytest.raises(PermissionError):         # a file that stays refused still fails, after its patience
        workers.read_json(receipt, patience=.05)


# ---- the worker every process of the app shares ----------------------------------------------------------

@pytest.fixture
def shared(stand_in, monkeypatch, tmp_path):
    """The stand-in as the shared worker, with its spool: started without an owner, found by the spool's lock."""
    spool = tmp_path / "shared"
    spool.mkdir()
    monkeypatch.setattr(workers, "_use_shared_worker", lambda name: True)
    monkeypatch.setattr(workers, "_shared_spool", lambda name, root: spool)
    monkeypatch.setattr(workers, "_STARTED", {})
    monkeypatch.setattr(workers, "_STATE", {"turn": None, "shared": {}})
    monkeypatch.setattr(workers, "STOP_SECONDS", .3)
    yield spool
    for process, _spool in workers._STARTED.values():
        process.kill()
        process.wait(timeout=10)


def as_another_process():
    """What a second process of the app knows of the shared worker: it started none."""
    workers._STARTED.clear()


@pytest.fixture
def bystander(shared):
    """Another program of the user, whose process id a file in the spool names: a worker that is gone had that id,
    and the system has given it out again."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    (shared / "daemon.json").write_text(json.dumps({"pid": process.pid}), encoding="utf-8")
    yield process
    process.kill()
    process.wait(timeout=10)


def test_the_stop_after_the_start_up_check_ends_no_process_named_in_a_file(bystander, tmp_path, monkeypatch):
    monkeypatch.setenv("SHIFT_HAPPENS_PREDICTION", str(tmp_path))
    workers.stop_idle("stand-in")
    time.sleep(1.5)
    assert bystander.poll() is None


def test_a_process_named_in_a_file_is_not_taken_for_the_worker(bystander, tmp_path):
    assert ask(tmp_path, "a", {"value": 1}, timeout=5)["echo"] == 1     # no worker held the spool's lock: one was started


def test_the_stop_after_the_start_up_check_asks_only_a_worker_this_process_started_to_leave(shared, tmp_path):
    first = ask(tmp_path, "a", {"value": 1})
    process = workers._STARTED["stand-in"][0]
    as_another_process()
    workers.stop_idle("stand-in")                        # another window's check: the worker in use stays
    assert not (shared / "leave").exists() and ask(tmp_path, "b", {"value": 2})["pid"] == first["pid"]
    workers._STARTED["stand-in"] = (process, shared)
    workers.stop_idle("stand-in")                        # the check that started it: it leaves once it has no request
    process.wait(timeout=10)
    assert ask(tmp_path, "c", {"value": 3})["pid"] != first["pid"]


def test_a_shared_worker_stuck_past_its_time_ends_itself_and_the_next_request_starts_another(shared, tmp_path):
    first = ask(tmp_path, "a", {"value": 1})
    with pytest.raises(workers.WorkerError, match="time limit"):
        ask(tmp_path, "b", {"value": 2, "sleep": 30, "deaf": True}, timeout=.5)
    as_another_process()                                 # whoever asks next, the process that started it or not
    assert ask(tmp_path, "c", {"value": 3}, timeout=6)["pid"] != first["pid"]
    assert "Timeout" in (shared / "worker.log").read_text(encoding="utf-8", errors="replace")   # where it was stuck


def test_a_request_the_shared_worker_has_not_read_is_taken_back_and_the_worker_goes_on(shared, tmp_path):
    first = ask(tmp_path, "a", {"value": 1})
    other = tmp_path / "of another process"              # its request keeps the worker busy for two seconds
    other.mkdir()
    paths = {key: str(other / name) for key, name in (("input", "input.json"), ("output", "output.json"), ("cancel", "cancel.flag"))}
    (other / "input.json").write_text(json.dumps({"value": 7, "sleep": 2}), encoding="utf-8")
    (shared / "0.job").write_text(json.dumps(paths), encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(workers.WorkerError, match="time limit"):
        ask(tmp_path, "b", {"value": 2}, timeout=.5)
    assert time.monotonic() - started < 1.5 and not list(shared.glob("*.job"))
    until = time.monotonic() + 10
    while not (other / "output.json").exists() and time.monotonic() < until:
        time.sleep(.05)
    assert json.loads((other / "output.json").read_text(encoding="utf-8"))["echo"] == 7      # the other request was not disturbed
    assert ask(tmp_path, "c", {"value": 3})["pid"] == first["pid"]


def test_requests_whose_folder_is_gone_do_not_end_the_worker(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()

    def job(number, folder):
        paths = {key: str(folder / f"{key}.json") for key in ("input", "output", "cancel")}
        (spool / f"{number}.job").write_text(json.dumps(paths), encoding="utf-8")

    job(1, tmp_path / "removed before it was read")
    for number, name in ((2, "removed while it was answered"), (3, "kept")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "input.json").write_text(json.dumps({"remove": number == 2}), encoding="utf-8")
        job(number, tmp_path / name)

    def answer(request, cancel_file):
        if request["remove"]:
            shutil.rmtree(Path(cancel_file).parent)
        return {"status": "completed"}

    workers.serve(answer, spool, idle_seconds=.2)
    assert json.loads((tmp_path / "kept" / "output.json").read_text(encoding="utf-8")) == {"status": "completed"}
    assert not list(spool.glob("*.job"))
