"""The computer's memory and processors, and the choices made by them (``reactionnmr.machine``)."""
import os
import subprocess
import sys

import pytest

import reactionnmr
from reactionnmr import machine


@pytest.fixture
def computer(monkeypatch):
    """Stand in for a computer with this much memory (GB) and this many processors."""
    def stand_in(memory_gb, processors=8):
        monkeypatch.setenv("SHIFT_HAPPENS_MEMORY_MB", str(int(memory_gb * 1024)))
        monkeypatch.setenv("SHIFT_HAPPENS_CORES", str(processors))
    return stand_in


def test_the_computers_own_memory_and_processors_are_read(monkeypatch):
    monkeypatch.delenv("SHIFT_HAPPENS_MEMORY_MB", raising=False)
    monkeypatch.delenv("SHIFT_HAPPENS_CORES", raising=False)
    assert 256 < machine.memory_mb() < 64 * 1024 * 1024      # a real figure, not the fallback's sentinel or bytes
    assert machine.memory_mb() != machine.SMALL_MB - 1
    assert 1 <= machine.cores() <= (os.cpu_count() or 1)
    free = machine.available_mb()
    assert free is None or 0 < free <= machine.memory_mb()


@pytest.mark.parametrize("stated", ["", "0", "-4", "four", "4.5"])
def test_a_stand_in_that_is_no_whole_number_is_not_taken(monkeypatch, stated):
    monkeypatch.setenv("SHIFT_HAPPENS_MEMORY_MB", stated)
    monkeypatch.setenv("SHIFT_HAPPENS_CORES", stated)
    assert machine.memory_mb() > 256 and machine.cores() >= 1


# what a computer reports is a little under what it is sold as: 3.9 of 4, 7.8 of 8, 15.8 of 16
@pytest.mark.parametrize("memory_gb, small, roomy, idle, editor, ahead", [
    (3.9, True, False, 20, False, False), (5.8, True, False, 20, False, False),
    (7.8, False, False, 120, False, True), (11.7, False, False, 120, False, True),
    (15.8, False, True, 1800, True, True), (31.6, False, True, 1800, True, True)])
def test_the_choices_follow_the_memory(computer, memory_gb, small, roomy, idle, editor, ahead):
    computer(memory_gb)
    assert (machine.small(), machine.roomy()) == (small, roomy)
    assert machine.worker_idle_seconds() == idle
    assert machine.starts_editor_ahead() is editor
    assert machine.works_ahead() is ahead
    assert machine.predictors_by_turns() is small


@pytest.mark.parametrize("memory_gb, processors, expected", [
    (31.6, 22, 4), (31.6, 4, 4), (31.6, 2, 2), (31.6, 1, 1), (7.8, 8, 4), (3.9, 8, 2), (3.9, 4, 2), (3.9, 1, 1)])
def test_lines_are_fitted_in_no_more_processes_than_the_computer_can_hold(computer, memory_gb, processors, expected):
    computer(memory_gb, processors)
    assert machine.fit_processes() == expected


def test_where_the_system_does_not_say_the_computer_is_taken_for_a_small_one(monkeypatch):
    monkeypatch.delenv("SHIFT_HAPPENS_MEMORY_MB", raising=False)

    def refuse(*arguments, **options):
        raise OSError("no such figure")
    monkeypatch.setattr(machine, "_windows_memory", refuse)
    monkeypatch.setattr(os, "sysconf", refuse, raising=False)
    assert machine.small()      # Windows and Linux have no third place to ask
    monkeypatch.setattr(sys, "platform", "darwin")
    told = subprocess.CompletedProcess([], 0, stdout="17179869184\n")      # macOS's sysctl, asked last
    monkeypatch.setattr(machine.subprocess, "run", lambda *arguments, **options: told)
    assert machine.memory_mb() == 16384 and machine.roomy()
    monkeypatch.setattr(machine.subprocess, "run", refuse)
    assert machine.small() and machine.worker_idle_seconds() == 20
    assert machine.available_mb() is None or machine.available_mb() > 0      # Linux reads a file of its own


def test_the_summary_says_the_memory_and_the_choices(computer):
    computer(3.9, 4)
    said = machine.summary()
    assert said["memory_mb"] == int(3.9 * 1024) and said["processors"] == 4 and said["size"] == "small"
    assert (said["worker_idle_seconds"], said["fit_processes"], said["starts_editor_ahead"], said["works_ahead"]) == (20, 2, False, False)
    computer(15.8, 8)
    assert machine.summary()["size"] == "roomy"
    computer(7.8, 8)
    assert machine.summary()["size"] == "medium"


def test_a_started_process_is_put_behind_the_window_without_harm():
    """It gives way to the window for the processor (below normal on Windows, nice 10 elsewhere), and on Windows its
    memory priority goes below the ordinary 5, lower for background work."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        machine.behind_the_window(child)
        if os.name != "nt":
            assert os.getpriority(os.PRIO_PROCESS, child.pid) >= 10
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]

            def priority():
                value = wintypes.ULONG()
                assert kernel.GetProcessInformation(wintypes.HANDLE(int(child._handle)), 0, ctypes.byref(value), ctypes.sizeof(value))
                return value.value
            kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
            assert priority() == 3 and kernel.GetPriorityClass(wintypes.HANDLE(int(child._handle))) == 0x4000   # below normal
            machine.behind_the_window(child, background=True)
            assert priority() == 2
            idle = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], creationflags=subprocess.IDLE_PRIORITY_CLASS)
            try:
                machine.behind_the_window(idle)
                assert kernel.GetPriorityClass(wintypes.HANDLE(int(idle._handle))) == 0x40      # idle stays idle: never raised
            finally:
                idle.kill()
                idle.wait()
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


def test_linear_algebra_takes_one_thread_unless_the_environment_says_otherwise():
    """Set as the package is first imported, before numpy is: each further thread reserves 32 MB per library."""
    code = "import os, reactionnmr; print(os.environ['OPENBLAS_NUM_THREADS'])"
    plain = {name: value for name, value in os.environ.items() if name != "OPENBLAS_NUM_THREADS"}
    plain["PYTHONPATH"] = os.path.dirname(os.path.dirname(reactionnmr.__file__))

    def said(environment):
        return subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True).stdout.strip()
    assert said(plain) == "1"
    assert said(dict(plain, OPENBLAS_NUM_THREADS="6")) == "6"      # a cluster job's own setting stays


def test_the_drawing_editor_s_browser_is_started_ahead_only_where_memory_is_roomy(computer, monkeypatch):
    from PySide6.QtGui import QGuiApplication
    from reactionnmr.ui.workbench import structure_editor
    started = []
    monkeypatch.setattr(structure_editor, "can_draw", lambda: True)
    monkeypatch.setattr(structure_editor, "_profile", lambda: started.append("browser"))
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "windows"))
    monkeypatch.setattr(structure_editor, "_held", {})
    computer(7.8)
    structure_editor.start_browser()
    structure_editor.preload()
    assert not started and "spare" not in structure_editor._held
    computer(15.8)
    structure_editor.start_browser()
    assert started == ["browser"]
