"""The detailed analysis in the window (``detailed``): what will be sent and the likely cost and time before it
starts; the turn, what it is looking at, the cost so far and Stop while it runs; its report when it ends.

One window for the three: it is not modal, so the spectra stay in reach through a run of an hour, and closing it
leaves the run going (the workbench's button shows it again). The run is ``detailed.run``, the entry point a batch
uses too, on a thread the application's runs hold (``runs.Runs.detailed``), so it goes on when the chemist opens
another experiment; a window made later for the same experiment shows it again. When it ends, its compounds are
listed as proposals and its report is saved with the experiment; ``kept`` then says so, and the workbench has the
app's own comparison judge them.
"""
from __future__ import annotations

import threading
from datetime import datetime
from html import escape

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QStackedWidget,
                               QTextBrowser, QVBoxLayout, QWidget)

from ... import ai_services, consult, consult_tools, detailed
from ..theme import GAP_LARGE, GUTTER, PAD, Callout, set_role, show_if
from . import consult_widgets, report_document, runs
from .peak_table import focus_settled

POLL_MS = 500
SCREEN_SCALE = 1.45      # the report's print sizes (9 px text) times this in the window
WHAT = ("The app prepares the data (referenced spectra, picked peaks, the C-H table, LC-MS components, the scheme's "
        "compounds) and the model works through them as a chemist does with the raw data, measuring with its own Python and "
        "the app's readers. It writes one report: what the sample holds with amounts and evidence, an owner for every signal, "
        "a verdict for every listed compound, where the data contradict the scheme, and what would settle the open points. "
        "Its compounds are listed as proposals, and the app's own comparison judges each.")
HOW_LONG = ("A run is one conversation that ends in the report. The app checks each report and asks about signals "
            "left without an owner; the run ends when nothing is left open or a round answers none of them. No cost or "
            "time limit stops it: a run typically takes 11 to 21 minutes and costs about US$5 to 6 a sample. You can stop it at any time and keep "
            "what it has found, and you can close this window while it runs.")
# Whether the model may run its own Python on the spectra (run_python). The Full analysis measures with code, its
# main instrument, so it cannot start without it.
CODE_SETTING = "analysis_runs_code"
CODE = "Let the model write and run its own Python on copies of the spectra"
CODE_TIP = ("The full analysis measures with code: the model writes Python that reads copies of the spectra with the app's "
            f"readers. The code runs on this computer as you, in a separate process stopped after {consult_tools.CODE_SECONDS:g} s, "
            "without your API key; it is not otherwise fenced in (it could read your files or reach the internet).")
NEEDS_CODE = "The full analysis needs the code tool: tick the box above to start."
NO_KEY = ("No API key is stored. Full analysis needs one: click Set up API key below, or use the "
          "API key / Copy and paste button in the top bar.")
# The hover tip makes the difference clear: the first line says it against
# Quick analysis's (``window.QUICK_TIP``). The times and costs are HOW_LONG's.
TIP = ("Full analysis — typically about US$5 to 6 and 11 to 21 minutes a sample: a model works through every signal itself, with its own code, and writes "
       "a report.\n"
       "1. Measures the spectra and LC-MS runs with Python it writes, using the app's readers.\n"
       "2. Gives every signal an owner and every listed compound a verdict, and says where the data contradict the scheme.\n"
       "3. Its compounds are listed as proposals; the app's own comparison then checks each.\n"
       "No cost or time limit stops a run; you can stop it at any time "
       "and keep what it found.")
NO_KEY_TIP = f"Needs an API key: store one under {consult_widgets.WHERE_KEY} beside this one."
MEASURING = ("Spectra were added or compounds changed since the app last analyzed this experiment, so the app measures "
             "them first (no model is asked). The full analysis starts once the spectra are referenced and their signals "
             "listed; the app's own comparison is added to its workspace when it ends.")


def _sentence(text, role="muted") -> QLabel:
    label = set_role(QLabel(text), role)
    label.setWordWrap(True)
    return label


class DetailedDialog(QDialog):
    """Before, during and after one detailed analysis of the session's experiment. ``client``: a stand-in for
    Anthropic's client (tests); without one the stored key is used."""

    started = Signal()         # a run began
    ended = Signal()           # it ended, whatever came of it
    kept = Signal(dict)        # after ``ended``: the record saved with the experiment, its compounds listed
    measuring = Signal()       # before a run: the app's own analysis was started first; the workbench shows it running
    print_requested = Signal()   # "Print report": the workbench shows its report page with Full details

    def __init__(self, session, parent: QWidget | None = None, client=None):
        super().__init__(parent)
        self.session, self._client, self.record, self._shown = session, client, None, 0
        self.run = None    # the run this window shows (``runs.Run``): its progress, its summary once it ended
        self._waiting = False   # Start was clicked and the app's own analysis runs first (``begin``)
        self._unsettled = False   # and its data-first stage left a scale that a move from predictions may change
        session.finished.connect(self._measured)
        session.failed.connect(self._not_measured)
        session.prepared.connect(self._prepared)
        session.settled.connect(self._settled)
        self.setWindowTitle("Full analysis")
        self.resize(760, 620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(GUTTER, GUTTER, GUTTER, PAD)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        self.pages.addWidget(self._before())
        self.pages.addWidget(self._running())
        self.pages.addWidget(self._after())
        self._timer = QTimer(self, interval=POLL_MS)
        self._timer.timeout.connect(self._poll)
        going = runs.registry().active(session, runs.DETAILED)
        record = detailed.latest(session.store)
        if going:              # started from an earlier window of this experiment, and still going
            self.run = going[-1]
            self.status.setText(self.run.line or "Starting")
            self.stop_button.setEnabled(not self.run.stopping.is_set())
            self.pages.setCurrentIndex(1)
            self._timer.start()
        elif record is not None:
            self._show_report(record)
        else:
            self.show_before()

    # ---- before: what is sent, what it may cost
    def _before(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP_LARGE)
        column.addWidget(_sentence(WHAT, "caption"))
        self.no_key = Callout(NO_KEY, "warning")
        column.addWidget(self.no_key)
        self.no_frontier = Callout("", "warning")   # said, never a reason to refuse the run
        column.addWidget(self.no_frontier)
        self.setup_key_button = set_role(QPushButton("Set up API key…"), "primary")
        self.setup_key_button.clicked.connect(self._setup_key)
        column.addWidget(self.setup_key_button, 0, Qt.AlignmentFlag.AlignLeft)
        column.addWidget(set_role(QLabel("What is sent"), "cardTitle"))
        column.addWidget(_sentence(detailed.SENT))
        column.addWidget(set_role(QLabel("What it costs"), "cardTitle"))
        self.cost = _sentence("")
        column.addWidget(self.cost)
        self.code = QCheckBox(CODE)
        self.code.setToolTip(CODE_TIP)
        self.code.setChecked(consult_widgets._settings().value(CODE_SETTING, True, bool))
        self.code.toggled.connect(lambda _on: self._say_start())
        column.addWidget(self.code)
        self.needs_code = _sentence(NEEDS_CODE)
        column.addWidget(self.needs_code)
        self.spent = _sentence("")
        column.addWidget(self.spent)
        column.addWidget(_sentence(HOW_LONG + " " + detailed.IF_DECLINED))
        column.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.back = QPushButton("Back to the report")
        self.back.clicked.connect(lambda: self._show_report(self.record))
        buttons.addWidget(self.back)
        self.start = set_role(QPushButton("Start"), "primary")
        self.start.clicked.connect(self.begin)
        buttons.addWidget(self.start)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        column.addLayout(buttons)
        return page

    def _say_cost(self):
        cost = detailed.estimate()
        self.cost.setText(f"A run is likely to cost {cost['words']}; no cap stops it.")
        self.cost.setToolTip(cost["basis"])

    def _setup_key(self):
        """Open API key settings directly from the no-key warning and refresh Start availability."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Set up API key")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(GUTTER, GUTTER, GUTTER, PAD)
        layout.setSpacing(PAD)
        setting = consult_widgets.ConsultSetting()
        layout.addWidget(setting)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.exec()
        self.show_before()

    def _say_start(self):
        """Start only with a key and the code tool, and the line or tooltip that says what is missing."""
        key = bool(consult_widgets.stored_key()) or self._client is not None
        show_if(self.no_key, not key)
        full = ai_services.pick("full", "")
        self.no_frontier.setText(ai_services.NO_FRONTIER.format(model=full["model"]))
        show_if(self.no_frontier, key and not full["frontier"])
        show_if(self.setup_key_button, not key)
        show_if(self.needs_code, not self.code.isChecked())
        self.start.setEnabled(key and self.code.isChecked())
        self.start.setToolTip(NO_KEY_TIP if not key else "" if self.code.isChecked() else NEEDS_CODE)

    def show_before(self):
        """The first page, as things stand now: whether a key is stored and the code tool on, the estimate, this
        month's spending."""
        self._say_start()
        show_if(self.back, self.record is not None)
        self._say_cost()
        self.spent.setText(consult.spent()["words"] + ".")
        self.spent.setToolTip(consult_widgets.spending_line())
        self.pages.setCurrentIndex(0)

    # ---- during: the turn, what it is looking at, the cost so far, Stop
    def _running(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP_LARGE)
        self.status = set_role(QLabel(""), "cardTitle")
        self.status.setWordWrap(True)
        column.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setAccessibleName("What the analysis has looked at and recorded")
        column.addWidget(self.log, 1)
        column.addWidget(_sentence("Each line is a step of the run or a remark of the model. You can close this "
                                   "window; the run goes on, and Full analysis shows it again."))
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.stop_button = QPushButton("Stop and keep what it found")
        self.stop_button.clicked.connect(self.stop)
        buttons.addWidget(self.stop_button)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        column.addLayout(buttons)
        return page

    def running(self) -> bool:
        return self.run is not None or self._waiting

    def standing(self) -> list[str]:
        """While it runs, what the workbench says above its structures, a line each: where the run is, and whose the rows
        are until its report arrives; [] when none runs. After a run whose first step (the app's own
        analysis) ended with "Finished", a question and the rows of an earlier report, it was hard to tell that
        the full analysis was running."""
        if not self.running():
            return []
        where = "the app's own measurements first" if self.run is None else (self.run.progress or {}).get("words") or "starting"
        record = detailed.latest(self.session.store)
        if record is None:
            rows = "The rows below are the app's own until its report arrives."
        else:
            try:
                made = datetime.fromisoformat(record.get("created_at") or "").astimezone()
                earlier = f"the Full analysis of {made.day} {made:%b %Y}"
            except ValueError:
                earlier = "an earlier Full analysis"
            rows = f"The rows and marks below are from {earlier} until this run's report replaces them."
        return [f"Full analysis running · {where}", rows]

    def begin(self):
        """Start a run; past the monthly limit the chemist set, ask first.

        When spectra were added or compounds changed since the app's own analysis (``Session.out_of_date``), that
        analysis runs first, with no model asked: in a live test a sample added after the first Analysis
        reached the model unreferenced (0.022 ppm off) and without a signal list. The run starts on its data-first stage
        (``prepared``: referenced, the medium fitted, the maps scanned, the signals listed), and the comparison, amounts
        and balance go into its workspace when they are saved. When that stage left a
        spectrum whose scale a move from the found compounds' predictions may still change, the run waits for the last
        comparison (``settled``) instead."""
        if (self.running() or not self.code.isChecked() or not focus_settled(self, self.session)
                or not consult_widgets.confirm_spend(self, detailed.estimate()["words"])):
            return
        consult_widgets._settings().setValue(CODE_SETTING, self.code.isChecked())
        self.log.clear()
        self._shown = 0
        if self.session.out_of_date():
            # its search for structures runs beside the Analysis, after the comparison it reads
            refused = runs.registry().analyse(self.session, consult=False, later=True, early=True, button=runs.DETAILED)
            if refused:
                self.cost.setText(refused)
                return
            self._waiting, self._unsettled = True, False
            self.stop_button.setEnabled(False)   # the workbench's own Cancel stops the analysis, and with it this start
            self.status.setText(MEASURING)
            self.pages.setCurrentIndex(1)
            self.measuring.emit()
            return
        self._start()

    def _prepared(self, stage):
        if self._waiting:
            if stage.get("unsettled"):
                self._unsettled = True   # wait for ``settled``
            else:
                self._waiting = False
                self._start(early=True)

    def _settled(self, _stage):
        if self._waiting and self._unsettled:
            self._waiting = False
            self._start(early=True)

    def _measured(self):   # the whole analysis ended before either stage started the run
        if self._waiting:
            self._waiting = False
            self._start()

    def _not_measured(self, reason):
        if self._waiting:
            self._waiting = False
            self.show_before()
            self.cost.setText(f"The full analysis was not started, because the app's own analysis did not end: {reason}")
            self.ended.emit()

    def _start(self, early=False):
        """Start the run; ``early``: the app's own analysis is still going, and its comparison is added to the run's
        workspace once saved (``Session.when_compared``), by whichever of the run's start and that saving comes second."""
        code = self.code.isChecked()
        self.stop_button.setEnabled(True)
        key, client, session = consult_widgets.stored_key(), self._client, self.session
        lock, late = threading.Lock(), {"handle": None, "compared": False}

        def add(handle):
            threading.Thread(target=handle.add_comparison, name="comparison into the workspace", daemon=True).start()

        def started(handle):   # on the run's thread
            with lock:
                late["handle"] = handle
                if late["compared"]:
                    add(handle)

        def compared():   # on the analysis's thread
            with lock:
                late["compared"] = True
                if late["handle"] is not None:
                    add(late["handle"])

        def work(run):   # on the run's thread; a fault of the app's own is said by the runs, which never wait for ever
            return detailed.run(session.controller, key, progress=lambda said: setattr(run, "progress", said),
                                cancelled=run.stopping.is_set, client=client, list_structures=session.add_structures,
                                code=code, started=started if early else None)

        if early:
            session.when_compared(compared)
        self.run = runs.registry().detailed(self.session, work)
        self.status.setText("Starting")
        self.pages.setCurrentIndex(1)
        self._timer.start()
        self.started.emit()

    def stop(self):
        """Stop the run; what it recorded is kept as the report."""
        if self.running():
            self.stop_button.setEnabled(False)
            self.status.setText("Stopping")
            runs.registry().stop(self.run)

    def _poll(self):
        if self.run is None:
            return self._timer.stop()
        progress = self.run.progress
        if progress:
            for line in progress["lines"][self._shown:]:
                self.log.appendPlainText(line)
            self._shown = len(progress["lines"])
            if self.stop_button.isEnabled() and not self.run.stopping.is_set():
                self.status.setText(progress["words"])
        if self.run.summary is not None:
            self._finish()

    def _finish(self):
        """The run has ended: show its report, or why there is none, and say so to the workbench."""
        self._timer.stop()
        said, self.run = self.run.summary, None
        if said["record_id"] is None:   # nothing was sent and nothing recorded: no report was kept
            self.show_before()
            self.cost.setText(said["message"])
            self.ended.emit()
            return
        record = self.session.store.get(detailed.KIND, said["record_id"])
        self._show_report(record)
        if said["status"] != record.get("status") and said["message"]:   # the report shown is the first pass's
            self.message.setText(f"{self.message.text()} A second pass on what it left open did not finish: {said['message']}")
        self.ended.emit()
        self.kept.emit(record)

    # ---- after: the report
    def _after(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(GAP_LARGE)
        self.message = _sentence("", "caption")
        column.addWidget(self.message)
        self.report = QTextBrowser()
        self.report.setOpenLinks(False)
        self.report.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)   # the tables wrap to the width
        self.report.setAccessibleName("The analysis's report")
        column.addWidget(self.report, 1)
        buttons = QHBoxLayout()
        again = QPushButton("Run again…")
        again.setToolTip("A new run replaces this report as the one shown; this one stays with the experiment.")
        again.clicked.connect(self.show_before)
        buttons.addWidget(again)
        buttons.addStretch(1)
        printing = QPushButton("Print report")
        printing.setToolTip("The app's report with Full details, which prints this analysis with it")
        printing.clicked.connect(self.print_requested.emit)
        buttons.addWidget(printing)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        column.addLayout(buttons)
        return page

    def _show_report(self, record):
        self.record = record
        added = len(record.get("added") or [])
        self.message.setText(" ".join(filter(None, [
            record.get("message") or "",
            f"{added} compound{' was' if added == 1 else 's were'} listed as proposal{'' if added == 1 else 's'}, for the app's own "
            "comparison to judge." if added else "",
            f"Not listed, as the app could not read {'its structure' if len(record['refused']) == 1 else 'their structures'}: "
            + ", ".join(escape(name) for name in record["refused"]) + "." if record.get("refused") else ""])))
        self.refresh_report()
        self.pages.setCurrentIndex(2)

    def refresh_report(self):
        """Draw the report again: the app's check of each compound changes when an analysis has compared it."""
        if self.record is not None and not self.running():
            section = report_document.detailed_section(self.session.store, self.session.structures())
            self.report.setHtml(report_document.detailed_page(section, SCREEN_SCALE))
