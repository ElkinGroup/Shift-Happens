"""The runs of the application: every Automatically analyze and Detailed analysis, whichever experiment is open.

The chemist can go to other experiments while an analysis runs; an icon near the top of the window opens the list of
runs and their progress.

A run belongs to its experiment's ``Session``, which owns the experiment's store, its controller and the analysis's own
thread and process. When the chemist leaves an experiment whose run is going, the window hands the session here
(``keep``) instead of closing it: the run writes into its own store as before, nothing it reports reaches a widget of
the window (the window's connections to the session are cut), and the session is closed once its runs end. Coming back
takes the same session again (``session_for``), so an experiment never has two owners of its store.

Only one Automatically analyze runs at a time (each takes about 2 GB at its peak, and the shift
predictors share the processor); a second waits in a queue and says so. A Detailed analysis waits on the network
and runs beside it. ``RunsButton`` is the mark on the start screen, ``CountMark`` the number in an analysis's own button, ``RunsPanel``
the list of them.
"""
from __future__ import annotations

import threading
import time
import warnings
from collections import Counter

from PySide6.QtCore import QObject, QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

from .. import theme
from ..theme import GAP, PAD, set_role

ANALYZE, DETAILED = "Quick analysis", "Full analysis"   # the kinds, as the list says them
ACTIVE, ENDED = ("queued", "running"), ("done", "failed", "stopped")
BLINK_MS = 900          # the icon's slow blink while something runs, each half
POLL_MS = 500           # how often a detailed analysis's progress is read (as its own window does)

def finished_words(structures) -> str:
    """What an analysis ended with, as the line above the bank says it: "Finished: 2 found, 1 possibly there."."""
    from ...result_text import counted
    counts = counted(Counter((structure.get("result") or {}).get("state") for structure in structures))
    return f"Finished: {', '.join(counts)}." if counts else "Finished: no structure was found."


class Run:
    """One run: ``kind`` (``ANALYZE`` or ``DETAILED``), ``state`` ("queued", "running", "done", "failed",
    "stopped"), ``line`` the latest progress sentence the run itself gave, or what it ended with. A plain object,
    not a Qt one: a detailed analysis's thread holds it, and a Qt object's last reference must not go on a worker."""

    def __init__(self, session, kind):
        self.session, self.kind, self.path, self.name = session, kind, str(session.path), session.name
        self.state, self.line, self.started, self.ended, self.seen = "queued", "", time.monotonic(), None, False
        self.consult = True                  # an Automatically analyze: whether it may ask the consultation
        self.later = False                   # and whether its search for structures runs after its result
        self.early = False                   # and whether it says its data-first stage, for an Analysis to start on
        self.background = False              # and whether it runs by itself (``Session._analyse_by_itself``): a click replaces it
        self.button = kind                   # the kind of the button whose click started it (``CountMark``); None: no click did
        self.thread = self.progress = self.summary = None    # a detailed analysis: its thread, latest progress, result
        self.stopping = threading.Event()
        self.heard = []                      # an Automatically analyze: (session signal, slot) it listens with while active

    @property
    def active(self) -> bool:
        return self.state in ACTIVE

    def elapsed(self) -> float:
        return (self.ended or time.monotonic()) - self.started


class Runs(QObject):
    """The application's runs (``registry()``). ``changed`` is said whenever one starts, moves on, ends or is cleared;
    ``open_requested(path, kind)`` when the chemist asks to go to a run: its experiment, and an Analysis's window."""

    changed = Signal()
    open_requested = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.runs = []
        self.shown = None             # the session the window shows, if any
        self._kept = {}               # path -> a session the window let go while its runs went on
        self._timer = QTimer(self, interval=POLL_MS)
        self._timer.timeout.connect(self._poll)

    # ---- the experiments' sessions
    def session_for(self, path):
        """The session of a run of the experiment in ``path`` that the window let go, taken back; None when there is none."""
        return self._kept.pop(_key(path), None)

    def show(self, session):
        """The window shows ``session``: its runs that ended are seen."""
        self.shown = session
        for run in self.runs:
            if run.path == str(session.path) and not run.active:
                run.seen = True
        self._tidy()

    def keep(self, session) -> bool:
        """The window lets ``session`` go: True when a run of it is going, so it stays open here (its connections to the
        window cut) and is closed when its runs end; False when the window closes it itself."""
        if self.shown is session:
            self.shown = None
        if not self.active(session):
            return False
        for name, signal in vars(type(session)).items():   # every signal a window can hear (``_private`` ones are the session's own)
            if not isinstance(signal, Signal) or name.startswith("_"):
                continue
            try:
                with warnings.catch_warnings():   # PySide warns, too, when nothing was connected
                    warnings.simplefilter("ignore", RuntimeWarning)
                    getattr(session, name).disconnect()
            except (RuntimeError, TypeError):   # nothing was connected
                pass
        for run in self.runs:
            if run.session is session and run.active and run.kind == ANALYZE:
                self._listen(run)
        self._kept[_key(session.path)] = session
        return True

    def active(self, session_or_path, kind=None) -> list:
        """The runs of an experiment (its session or its folder) that are queued or running, of ``kind`` if given."""
        path = str(getattr(session_or_path, "path", session_or_path))
        return [run for run in self.runs if run.active and _key(run.path) == _key(path) and kind in (None, run.kind)]

    def latest(self, session, kind):
        """The newest run of ``kind`` of this experiment, going or ended; None for none."""
        return next((run for run in reversed(self.runs) if run.kind == kind and _key(run.path) == _key(session.path)), None)

    # ---- Automatically analyze, one at a time
    def analyse(self, session, consult=True, later=False, early=False, background=False, button=ANALYZE) -> str:
        """Start the app's own analysis (Automatically analyze) of ``session``'s experiment, or queue it behind the one
        running; returns "" or the reason it was refused (this experiment is being analyzed already). ``later``,
        ``early`` and ``background``: the session's own options of those names. An analysis that runs by itself is
        stopped by any other asked for the same experiment, which then follows it. ``button``: the kind of the button
        whose click asked for it (``DETAILED`` for the analysis a Full analysis starts first, and for the comparison
        of the compounds it listed); one that runs by itself has none."""
        going = self.active(session, ANALYZE)   # a detailed analysis beside it is no reason: its compounds are compared so
        if going and (background or not all(run.background for run in going)):
            return f"{session.name} is being analyzed already."
        run = Run(session, ANALYZE)
        run.consult, run.later, run.early, run.background = consult, later, early, background
        run.button = None if background else button
        self.runs.append(run)
        self._listen(run)
        for other in going:   # the one running by itself ends at once; ``_ended`` then starts this one
            self.stop(other)
            if other.state == "running":
                run.line = "Waiting for the analysis of this experiment to stop"
                session.progress.emit(run.line, -1.)
                self.changed.emit()
                return ""
        running = next((other for other in self.runs if other.kind == ANALYZE and other.state == "running"), None)
        if running is None:
            self._start(run)
        else:
            run.line = f"Waiting for the analysis of {running.name} to end"
            session.progress.emit(run.line, -1.)
        self.changed.emit()
        return ""

    def replaced(self, session):
        """The analysis that ran by itself for ``session`` stopped because another was asked for, or to let the chemist
        change the spectra (``Session._make_way``): it ends without a failure said to the window, and the one asked
        for starts."""
        for run in self.runs:
            if run.session is session and run.background and run.state == "running":
                self._ended(run, "stopped", "Stopped: another analysis or a change to the spectra took its place")

    def _listen(self, run):
        """Hear the session's progress and end for ``run`` until it ends (``_tidy`` lets go): kept connected, every run
        an experiment ever had answered each later progress line and end, and each end read the structures again
        for every earlier run (the analysis that runs by itself starts one per pause in the chemist's changes)."""
        session = run.session
        run.heard = [(session.progress, lambda sentence, _fraction: self._said(run, sentence)),
                     (session.finished, lambda: self._ended(run, "done", finished_words(run.session.structures()))),
                     (session.failed, lambda reason: self._ended(run, "stopped" if reason == _stopped() else "failed", reason))]
        for signal, slot in run.heard:
            signal.connect(slot)

    def _start(self, run):
        run.state, run.started = "running", time.monotonic()
        run.session.analyse(consult=run.consult, **({"later": True} if run.later else {}), **({"early": True} if run.early else {}),
                            **({"background": True} if run.background else {}))

    def _said(self, run, sentence):
        if run.state == "running" and sentence:
            run.line = sentence
            self.changed.emit()

    def _ended(self, run, state, line):
        if run.state != "running":
            return
        run.state, run.line, run.ended = state, line, time.monotonic()
        run.seen = run.session is self.shown
        follow = next((other for other in self.runs if other.kind == ANALYZE and other.state == "queued"), None)
        if follow is not None:
            self._start(follow)
        self._tidy()

    # ---- Detailed analysis, beside it
    def detailed(self, session, work) -> Run:
        """Run ``work(run)`` (``detailed.run`` with the run's ``stopping`` as its stop) on a thread of its own; it sets
        ``run.progress`` as it goes and ``run.summary`` when it ends (``detailed.run``'s summary)."""
        run = Run(session, DETAILED)
        run.state = "running"

        def go():
            try:
                run.summary = work(run)
            except Exception as error:   # said in the run's line; nothing waits for ever
                run.summary = {"status": "failed", "record_id": None, "added": [],
                               "message": f"The full analysis failed ({type(error).__name__}: {error})."}

        run.thread = threading.Thread(target=go, name="detailed analysis", daemon=True)
        self.runs.append(run)
        run.thread.start()
        self._timer.start()
        self.changed.emit()
        return run

    def _poll(self):
        going = False
        for run in self.runs:
            if run.kind != DETAILED or run.state != "running":
                continue
            if run.summary is None:
                going = True
                if run.progress and run.line != run.progress.get("words"):
                    run.line = run.progress["words"]
                    self.changed.emit()
                continue
            run.thread.join()
            run.state = ("stopped" if run.stopping.is_set() else "failed" if run.summary.get("status") == "failed" else "done")
            run.line, run.ended, run.seen = run.summary.get("message") or run.line, time.monotonic(), run.session is self.shown
            if run.summary.get("added") and run.session is not self.shown:   # the app's own comparison judges them
                self.analyse(run.session, consult=False)
            self._tidy()
        if not going:
            self._timer.stop()

    # ---- stopping, clearing, ending
    def stop(self, run):
        """The run's own stop: it keeps what it found, as its own Stop does."""
        if run.state == "queued":
            run.state, run.line, run.ended = "stopped", "Stopped before it started.", time.monotonic()
            run.seen = run.session is self.shown
            run.session.failed.emit(_stopped())   # a window waiting on it ends its wait, as after any stop
            self._tidy()
        elif run.state == "running":
            run.stopping.set()
            if run.kind == ANALYZE:
                run.session.cancel()

    def clear(self):
        """Forget every run that ended."""
        for run in self.runs:
            if not run.active:
                run.seen = True
        self._tidy()

    def shutdown(self):
        """The application closes: every run stops, keeping what it found, and every session kept here is closed."""
        for run in self.runs:
            if run.state == "queued":
                run.state = "stopped"
            elif run.active:
                self.stop(run)
        for run in self.runs:
            if run.thread is not None:
                run.thread.join()
        for session in list(self._kept.values()):
            session.close()
        self._kept.clear()
        for run in self.runs:   # their own word that they stopped would come through an event loop that no longer turns
            if run.active:
                run.state, run.ended = "stopped", time.monotonic()

    def _tidy(self):
        """Close the sessions kept here whose runs all ended, and forget runs that ended and were seen."""
        for run in self.runs:
            if not run.active:
                for signal, slot in run.heard:
                    signal.disconnect(slot)
                run.heard = []
        for path, session in list(self._kept.items()):
            if not self.active(session):
                del self._kept[path]
                QTimer.singleShot(0, session.close)   # after the session has finished saying it ended
        self.runs = [run for run in self.runs if run.active or not run.seen]
        self.changed.emit()

    # ---- what the icon says
    def counts(self) -> dict:
        return dict(Counter("ended" if run.state in ENDED else run.state for run in self.runs))

    def words(self) -> str:
        """"2 analyses running", "3 analyses: 2 running, 1 queued", "1 analysis finished": the icon's tooltip and
        accessible name; "" when there is no run."""
        counts = self.counts()
        total = sum(counts.values())
        said = [(counts[state], "finished" if state == "ended" else state) for state in ("running", "queued", "ended") if counts.get(state)]
        noun = "analysis" if total == 1 else "analyses"
        if len(said) == 1:
            return f"{total} {noun} {said[0][1]}"
        return f"{total} {noun}: " + ", ".join(f"{number} {state}" for number, state in said) if said else ""


def _stopped():
    from .runner import STOPPED
    return STOPPED


def _key(path) -> str:
    from pathlib import Path
    return str(Path(path).resolve()).lower()


_REGISTRY = None


def registry() -> Runs:
    """The application's one list of runs."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = Runs()
    return _REGISTRY


# ---- the icon and its list -------------------------------------------------------------------------------------

def _mark(size, count, fill, ink, ratio, font) -> QPixmap:
    """A disc of ``size`` px in ``fill`` with ``count`` in ``ink``: the runs' mark, wherever it is drawn."""
    picture = QPixmap(round(size * ratio), round(size * ratio))
    picture.setDevicePixelRatio(ratio)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill)
    painter.drawEllipse(QRectF(1, 1, size - 2, size - 2))
    font = QFont(font)
    font.setBold(True)
    font.setPixelSize(round(size / 2) if size > 20 else 11)
    painter.setFont(font)
    painter.setPen(ink)
    painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, str(count))
    painter.end()
    return picture


class _Blink(QTimer):
    """The slow blink of a mark: ``lit`` flips every ``BLINK_MS`` while something goes; steady and lit when nothing
    goes, and always with Reduce motion. Its owner draws at ``timeout``, connected after this timer is made, so it
    sees the new ``lit``. The timer keeps nothing of its owner: holding the owner's drawing method here made a
    reference cycle between the timer and its parent, and when a closed workbench was collected
    the collector broke the cycle while Qt deleted the window, which corrupted the heap (a crash in the
    tests on Windows and Linux)."""

    def __init__(self, parent):
        super().__init__(parent, interval=BLINK_MS)
        self.lit = True
        self.timeout.connect(self._tick)

    def set_going(self, going):
        if going and not theme.motion_off():
            if not self.isActive():
                self.start()
        else:
            self.stop()
            self.lit = True

    def _tick(self):
        if theme.motion_off():
            self.stop()
            self.lit = True
        else:
            self.lit = not self.lit


class RunsButton(QToolButton):
    """A round blue mark with the number of runs, in the start screen's top corner: shown while a run is queued or
    running or has ended unseen; it blinks slowly while one runs and is steady once all have ended (always steady
    with Reduce motion). A click opens ``RunsPanel``."""

    SIZE = 26

    def __init__(self, parent=None):
        super().__init__(parent)
        self.runs = registry()
        self.setAutoRaise(True)
        self.setIconSize(QSize(self.SIZE, self.SIZE))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._blink = _Blink(self)
        self._blink.timeout.connect(self._paint)
        self.clicked.connect(self.open_panel)
        self.runs.changed.connect(self.refresh)
        self.panel = None
        self.refresh()

    def refresh(self):
        counts = self.runs.counts()
        self.setVisible(bool(counts))
        said = self.runs.words()
        self.setToolTip(said)
        self.setAccessibleName(said or "No analyses")
        self._blink.set_going(bool(counts.get("running") or counts.get("queued")))
        self._paint()

    def _paint(self):
        lit = self._blink.lit
        self.setIcon(_mark(self.SIZE, sum(self.runs.counts().values()), QColor(theme.COLORS["brand_deep" if lit else "brand_rule"]),
                           QColor("white" if lit else theme.COLORS["brand_deep"]), self.devicePixelRatioF(), self.font()))

    def open_panel(self):
        if self.panel is None:
            self.panel = RunsPanel(self)
        self.panel.open_under(self)


class CountMark(QObject):
    """The number of experiments with an analysis this button started queued or running, drawn in the button in place
    of its icon while this experiment is among them, so that the number is part of the button
    that was clicked. It blinks as the start screen's mark does, and the button's own icon is back once the run ends.
    The number counts every experiment's: 2 on Quick analysis says one of the two waits for the other.

    A run counts for the button whose click started it (``Run.button``), not for its kind: the app's own analysis
    that a Full analysis starts first is a run of the Quick analysis's kind with no model asked, and counted by its kind
    it would blink a 1 on Quick analysis beside the Full analysis's after a click on Full analysis alone; the analysis
    that runs by itself after a change would blink one with no click at all."""

    def __init__(self, button, kind, session, icon):
        super().__init__(button)
        self.button, self.kind, self.key, self.icon = button, kind, _key(session.path), icon
        self.runs = registry()
        self._blink = _Blink(self)
        self._blink.timeout.connect(self._paint)
        self.runs.changed.connect(self.refresh)
        self.refresh()

    def count(self) -> int:
        going = {_key(run.path) for run in self.runs.runs if run.active and run.button == self.kind}
        return len(going) if self.key in going else 0

    def refresh(self):
        self._blink.set_going(bool(self.count()))
        self._paint()

    def _paint(self):
        count = self.count()
        if not count:
            self.button.setIcon(self.icon)
            return
        lit, size, ratio, font = self._blink.lit, self.button.iconSize().width(), self.button.devicePixelRatioF(), self.button.font()
        white, deep = QColor(theme.COLORS["grey_0"]), QColor(theme.COLORS["brand_deep"])
        faint = QColor(white)
        faint.setAlphaF(.3)
        icon = QIcon()   # on the button's blue a white disc; on its pale fill while it is off, the start screen's blue one
        icon.addPixmap(_mark(size, count, white if lit else faint, deep if lit else white, ratio, font), QIcon.Mode.Normal)
        icon.addPixmap(_mark(size, count, deep if lit else QColor(theme.COLORS["brand_rule"]), white if lit else deep, ratio, font),
                       QIcon.Mode.Disabled)
        self.button.setIcon(icon)


class RunsPanel(QFrame):
    """One row per run: the experiment, the kind, the state, the latest line, the time it has taken, Open and Stop.
    Ended runs stay until their experiment is opened or Clear is pressed."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        set_role(self, "popup")
        self.runs = registry()
        self.setMinimumWidth(460)
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(PAD, PAD, PAD, PAD)
        self.column.setSpacing(GAP)
        self.rows = QWidget()
        self.grid = QGridLayout(self.rows)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.column.addWidget(self.rows)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.clear = QPushButton("Clear finished")
        self.clear.clicked.connect(self.runs.clear)
        foot.addWidget(self.clear)
        self.column.addLayout(foot)
        self.buttons, self.labels = {}, {}
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self.fill)
        self.runs.changed.connect(self._changed)

    def _changed(self):
        if self.isVisible():
            self.fill()

    def open_under(self, widget, right=True):
        """Show the list under ``widget``, their right edges level, or their left ones."""
        self.fill()
        self.adjustSize()
        corner = widget.mapToGlobal(QPoint(widget.width() - self.width() if right else 0, widget.height() + 4))
        self.move(max(0, corner.x()), corner.y())
        self.show()

    def showEvent(self, event):
        self._clock.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self._clock.stop()
        super().hideEvent(event)

    def fill(self):
        """The rows, made again only when the runs listed change; the clock's tick only rewrites their words, so a
        click is never lost to a button taken away between its press and its release."""
        if self.runs.runs and list(self.buttons) == list(self.runs.runs):
            for run, (said, line) in self.labels.items():
                said.setText(f"{run.kind} · {run.state} · {_minutes(run.elapsed())}")
                line.setText(run.line)
                self.buttons[run][1].setEnabled(run.active and not run.stopping.is_set())
            self.clear.setVisible(any(not run.active for run in self.runs.runs))
            return
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self.buttons, self.labels = {}, {}
        for place, run in enumerate(self.runs.runs):
            name = set_role(QLabel(run.name), "cardTitle")
            said = set_role(QLabel(f"{run.kind} · {run.state} · {_minutes(run.elapsed())}"), "caption")
            line = set_role(QLabel(run.line), "muted")
            line.setWordWrap(True)
            opening = QPushButton("Open")
            opening.setAccessibleName(f"Open {run.name}")
            opening.clicked.connect(lambda _=False, run=run: (self.hide(), self.runs.open_requested.emit(run.path, run.kind)))
            stopping = QPushButton("Stop")
            stopping.setAccessibleName(f"Stop the {run.kind.lower()} of {run.name}")
            stopping.setToolTip("Stops it; what it found so far is kept")
            stopping.setEnabled(run.active and not run.stopping.is_set())
            stopping.clicked.connect(lambda _=False, run=run: self.runs.stop(run))
            row = 3 * place
            self.grid.addWidget(name, row, 0)
            self.grid.addWidget(opening, row, 1)
            self.grid.addWidget(stopping, row, 2)
            self.grid.addWidget(said, row + 1, 0, 1, 3)
            self.grid.addWidget(line, row + 2, 0, 1, 3)
            self.buttons[run] = (opening, stopping)
            self.labels[run] = (said, line)
        self.grid.setColumnStretch(0, 1)
        self.clear.setVisible(any(not run.active for run in self.runs.runs))
        if not self.runs.runs:
            self.hide()


def _minutes(seconds) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"
