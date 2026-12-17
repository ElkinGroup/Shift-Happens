"""This computer's memory and processors, and the choices the app makes by them.

The app was built and timed on a laptop with 32 GB of memory. There it paid to keep a predictor's model loaded for
half an hour after its last request, to start the drawing editor's browser before anyone asked for it, and to fit
lines in four processes at once: memory was free and seconds were not. On the shipped example one analysis then held
4.0 GB of memory in 31 processes. A computer with 4 or 8 GB has less than that to spare:
it pages, and the window stops answering. So every choice that buys seconds with memory is made here, by the memory
this computer has.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

SMALL_MB = 6_000    # under this the computer is small: 4 GB (a computer reports a little less than it has)
ROOMY_MB = 12_000   # from this it is roomy: 16 GB and more. Between the two: 8 GB.


def _stated(name: str) -> int | None:
    text = os.environ.get(name, "")
    return int(text) if text.isdigit() and int(text) > 0 else None


def memory_mb() -> int:
    """The computer's physical memory, in MB. ``SHIFT_HAPPENS_MEMORY_MB`` stands in for it: a check of what a small
    computer does, run on a large one (the processes the app starts read the same variable). Where the system does
    not say, the computer is taken for a small one."""
    stated = _stated("SHIFT_HAPPENS_MEMORY_MB")
    if stated:
        return stated
    try:
        if os.name == "nt":
            return _windows_memory()["total"]
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >> 20
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "darwin":   # macOS's own figure, should its Python not give the two above
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) >> 20
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return SMALL_MB - 1


def cores() -> int:
    """The processors this process may use (``SHIFT_HAPPENS_CORES`` stands in, as for the memory)."""
    return _stated("SHIFT_HAPPENS_CORES") or getattr(os, "process_cpu_count", os.cpu_count)() or 1


def small() -> bool:
    return memory_mb() < SMALL_MB


def roomy() -> bool:
    return memory_mb() >= ROOMY_MB


# ---- the choices -------------------------------------------------------------------------------------------

def worker_idle_seconds() -> int:
    """How long a predictor's process stays loaded after its last request. Starting one again costs 7 to 17 s, and
    loaded, CSP5 holds 0.3 GB, also after the app is closed: half an hour where memory is roomy, two minutes on 8 GB,
    and on a small computer only as long as bridges the compounds of one analysis."""
    return 1800 if roomy() else 20 if small() else 120


def fit_processes() -> int:
    """The processes a long spectrum's lines are fitted in at once: up to four, no more than there are processors,
    and two on a small computer (each holds 50 MB, beside the predictors still loaded)."""
    return max(1, min(4, cores(), 2 if small() else 4))


def starts_editor_ahead() -> bool:
    """Whether the drawing editor's browser is started before the chemist asks for the editor. It spares the first
    opening 1.2 to 2.5 s and holds 0.25 GB in a process of its own for as long as the app is open, so only where
    memory is roomy."""
    return roomy()


def works_ahead() -> bool:
    """Whether the app does work nobody has asked for yet: the next Analysis's workspace, built in a process of its
    own once an analysis ends (it spares that Analysis 5 to 19 s, and loads the predictors again to do so: 1.2 GB
    for half a minute on the shipped example), and the re-comparison's process, started with warm predictors while
    Claude writes. Not on a small computer: there each is made when it is needed."""
    return not small()


def predictors_by_turns() -> bool:
    """Whether the predictors are loaded one at a time: every compound of an analysis through its main predictor
    first (CSP5, or NMRNet for a boron compound), then every compound through nmrshiftdb2, each predictor let go
    before the next is loaded (``workers.run``). Loaded together they hold 1.5 GB (0.3, 0.5 and 0.7 GB); by turns,
    the largest alone: an analysis's peak fell from 2.2 to 1.3 GB. Every stored result is the same; a cold analysis
    took 3.4 s longer (medians of three cold runs each, interleaved, each with its own predictors: 28.9 s by turns,
    25.5 s together). On a small computer only: elsewhere a predictor stays loaded for the next
    analysis."""
    return small()


# ---- the window before the work it started ------------------------------------------------------------------

def behind_the_window(process, background: bool = False) -> None:
    """Tell the system that ``process`` (a ``subprocess.Popen``: an analysis, a predictor) gives way to the window,
    for the processor and for memory; the processes it starts afterwards inherit both.

    The processor: below-normal priority on Windows, nice 10 elsewhere, never raised (background work keeps its idle
    priority). Such a process still takes every processor the window leaves, but the window's thread no longer
    waits its turn behind it. With an analysis running on four efficiency cores the window drew 62 to 85 % of the
    time within a sixtieth of a second at the window's own priority, and 97 % with the analysis below it.

    Memory, Windows only: its memory priority, 5 for an ordinary program, lowered to 3 for work the chemist asked
    for and to 2 for work the app does by itself (``background``), never raised: a predictor started by a background
    analysis keeps that analysis's 2. Windows gives a process started at idle priority the ordinary memory priority
    still (measured). Nothing where the system has no such order (macOS, Linux) or refuses."""
    if os.name != "nt":
        try:
            if os.getpriority(os.PRIO_PROCESS, process.pid) < 10:
                os.setpriority(os.PRIO_PROCESS, process.pid, 10)
        except (AttributeError, OSError):
            pass
        return
    import ctypes
    from ctypes import wintypes
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        if kernel.GetPriorityClass(wintypes.HANDLE(int(process._handle))) in (0x20, 0x8000, 0x80):   # normal, above, high
            kernel.SetPriorityClass(wintypes.HANDLE(int(process._handle)), 0x4000)                  # below normal
        arguments = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]   # the second: 0, ProcessMemoryPriority
        kernel.GetProcessInformation.argtypes = kernel.SetProcessInformation.argtypes = arguments
        handle, priority = wintypes.HANDLE(int(process._handle)), wintypes.ULONG()
        if kernel.GetProcessInformation(handle, 0, ctypes.byref(priority), ctypes.sizeof(priority)):
            priority = wintypes.ULONG(min(priority.value, 2 if background else 3))
            kernel.SetProcessInformation(handle, 0, ctypes.byref(priority), ctypes.sizeof(priority))
    except (AttributeError, OSError, ValueError):
        pass


# ---- for the diagnostics -------------------------------------------------------------------------------------

def _windows_memory() -> dict:
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), *((name, ctypes.c_uint64) for name in (
            "total", "available", "commit_limit", "commit_available", "virtual", "virtual_available", "extended"))]
    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {name: getattr(status, name) >> 20 for name in ("total", "available", "commit_limit", "commit_available")}


def available_mb() -> int | None:
    """Memory free for programs now, in MB; None where the system does not say."""
    try:
        if os.name == "nt":
            return _windows_memory()["available"]
        if os.path.exists("/proc/meminfo"):   # Linux
            with open("/proc/meminfo", encoding="ascii") as table:
                return next(int(line.split()[1]) for line in table if line.startswith("MemAvailable:")) >> 10
        if sys.platform != "darwin":
            return None
        # macOS: the pages a program can be given without another program's being written out first
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+) bytes", text).group(1))
        pages = sum(int(re.search(rf"Pages {kind}:\s+(\d+)", text).group(1)) for kind in ("free", "inactive", "speculative"))
        return pages * page >> 20
    except (AttributeError, OSError, StopIteration, ValueError, subprocess.SubprocessError):
        return None


def summary() -> dict:
    """What the diagnostics say of this computer: its memory, what is free of it now, its processors, and the
    choices made by them. On Windows also the limit on reserved memory (memory plus page file) and what is left of
    it: a program's reservations count against it whether or not they are used."""
    facts = {"memory_mb": memory_mb(), "available_mb": available_mb(), "processors": cores(),
             "size": "small" if small() else "roomy" if roomy() else "medium",
             "worker_idle_seconds": worker_idle_seconds(), "fit_processes": fit_processes(),
             "starts_editor_ahead": starts_editor_ahead(), "works_ahead": works_ahead()}
    if os.name == "nt":
        try:
            system = _windows_memory()
            facts.update(commit_limit_mb=system["commit_limit"], commit_available_mb=system["commit_available"])
        except OSError:
            pass
    return facts
