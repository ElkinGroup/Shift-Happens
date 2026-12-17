"""A watchdog for stalls of the window's thread: when it is held longer than a threshold, the Python stack at that
moment goes to a log, so a freeze a chemist reports comes with evidence of where the time went.

Started by ``reactionnmr --diagnose-stalls`` (or with the environment variable ``SHIFT_HAPPENS_DIAGNOSE_STALLS=1``);
the log is ``stalls.log`` in the user's data folder (``log_path()``). A timer on the window's thread beats every
50 ms; a thread of its own watches the beat. When the beat is older than the threshold it records the window
thread's stack, again at one and three seconds if the stall lasts; when the beat comes back it writes one entry with
the stall's length and those stacks. It costs a timer and a sleeping thread.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from PySide6.QtCore import QObject, QStandardPaths, QTimer

from .. import machine

BEAT_MS = 50
THRESHOLD_MS = 300
LATER_S = (1., 3.)      # a stall that lasts is sampled again at these ages


def log_path() -> Path:
    """``stalls.log`` in the user's data folder (the settings folder a check of the program was given, if any)."""
    own = os.environ.get("SHIFT_HAPPENS_SETTINGS")
    folder = Path(own) if own else Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "stalls.log"


class StallWatchdog(QObject):
    def __init__(self, log: Path, threshold_ms: int = THRESHOLD_MS, parent=None):
        super().__init__(parent)
        self.log, self.threshold = Path(log), threshold_ms / 1000
        self.main = threading.main_thread().ident
        self._beat = time.perf_counter()
        self._stacks = []           # (age, stack text) of the stall in progress
        self._lock = threading.Lock()
        self._running = True
        self.timer = QTimer(self, interval=BEAT_MS, timeout=self._beat_now)
        self.timer.start()
        self._thread = threading.Thread(target=self._watch, name="stall-watchdog", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self.timer.stop()

    def _beat_now(self):
        now = time.perf_counter()
        with self._lock:
            stacks, self._stacks = self._stacks, []
            held = now - self._beat
            self._beat = now
        if stacks:
            self._write(held, stacks)

    def _watch(self):
        while self._running:
            time.sleep(BEAT_MS / 2000)
            with self._lock:
                age = time.perf_counter() - self._beat
                due = [self.threshold, *LATER_S]
                if len(self._stacks) < len(due) and age > due[len(self._stacks)]:
                    frame = sys._current_frames().get(self.main)
                    if frame is not None:
                        self._stacks.append((age, "".join(traceback.format_stack(frame))))

    def _write(self, held, stacks):
        # with the memory free now: a window held while little is free was waiting for pages, not for its own work
        lines = [f"{datetime.now():%Y-%m-%d %H:%M:%S}  the window was held {held * 1000:.0f} ms; "
                 f"memory free {machine.available_mb()} MB of {machine.memory_mb()}"]
        for age, stack in stacks:
            lines += [f"  stack at {age * 1000:.0f} ms:", *("    " + line for line in stack.rstrip().splitlines())]
        with self.log.open("a", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n\n")
