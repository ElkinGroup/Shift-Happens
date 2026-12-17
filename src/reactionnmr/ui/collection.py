"""Python's garbage collection on the thread that owns the windows.

A Qt object must be destroyed on the thread it lives on. Python's cyclic collector runs on whichever thread happens
to allocate when a threshold is passed: a session's reader thread building a list of compounds collected the leftovers
of a closed window and the process died (a segmentation fault with "Garbage-collecting" on that thread; on the same
code, the same tests passed with automatic collection off and one collection on the main thread after each test).
So the app turns automatic collection off and collects from a timer of the application, which fires on
the main thread: the young generations every ``EVERY_MS``, everything every ``FULL_EVERY`` of those.

A full collection walks every object the program holds: with a large crude open it held the window 200-300 ms twice
a minute. So each full collection, and the opening of an experiment (``settle``), sets what survives
aside (``gc.freeze``) and the next full collection looks only at what came since; the experiment's closing hands
it all back to the collector (``thaw``), so what the closed experiment leaves is collected.
"""
from __future__ import annotations

import gc

EVERY_MS = 2000    # a collection of the young generations this often
FULL_EVERY = 15    # and a full one every this many: twice a minute


def settle():
    """Collect everything, then set what survives aside: later full collections skip it."""
    gc.collect()
    gc.freeze()


def thaw():
    """Hand what ``settle`` set aside back to the collector (an experiment closes: its leftovers are to be collected)."""
    gc.unfreeze()


def on_gui_thread(app):
    """Turn automatic collection off and collect from a timer of ``app`` (returned; it lives as long as ``app``)."""
    from PySide6.QtCore import QTimer

    gc.disable()
    ticks = [0]

    def collect():
        ticks[0] += 1
        if ticks[0] % FULL_EVERY == 0:
            settle()
        else:
            gc.collect(1)

    timer = QTimer(app)
    timer.setInterval(EVERY_MS)
    timer.timeout.connect(collect)
    timer.start()
    return timer
