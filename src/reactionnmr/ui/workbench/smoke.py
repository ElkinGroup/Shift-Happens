"""The walk a check asks the installed program to make through its own window.

Only code inside the program can drive its window, so the walk ships with it; a check (the Windows Sandbox run of the
install kit) starts the program on a copy of the example with ``--smoke-test --smoke-walk --smoke-output FILE`` and
reads the file. The walk opens the shipped example when no experiment is open, adds two compounds no saved prediction covers, clicks "Automatically
analyze", shows the report and writes its PDF, and opens the drawing editor until its canvas says it is ready.
It also builds the consultation's client without a request, so a program that lacks the package fails here, and
looks up two compounds by name and CAS number, which needs the shipped name table.
It refuses to analyze unless the consultation's route is copy and paste, so a check never sends anything.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

ADDED = (("O=Cc1ccc(C)cc1", "4-Methylbenzaldehyde"), ("OB(O)c1ccccc1", "Phenylboronic acid"))   # CSP5; NMRNet (boron)
ANALYSIS_LIMIT_S, REPORT_LIMIT_S, CANVAS_LIMIT_S, SDK_LIMIT_S = 900, 120, 90, 120


class Walk:
    def __init__(self, window, output):
        self.window, self.output = window, Path(output)
        self.record = {"schema_version": 2, "qt_platform": QApplication.instance().platformName(),
                       "device_pixel_ratio": window.devicePixelRatioF(), "steps": []}
        self.editor = None
        self.started = time.perf_counter()

    # ---- the steps, each ending by calling the next ---------------------------------------------------------

    def start(self):
        from . import consult_widgets
        from .session import example
        if self.window.session is None:
            self.window.show_session(example())
        session = self.window.session
        self.record["experiment"] = session.name
        self.record["route"] = route = consult_widgets.mode()
        if route != "paste":
            return self.end(f'The consultation\'s route is "{route}", not copy and paste; the walk sends nothing, so it stops.')
        from .window import clipped_text
        from . import release
        licences = release._beside_program("licenses")
        self.step("opened", structures=len(session.structures()), spectra=len(session.experiments()),
                  panels=[name for name, dock in self.window.bench.docks.items() if not dock.isHidden()],   # open at the start
                  clipped_text=[list(found) for found in clipped_text(self.window)],   # words cut off in the real font
                  # what About shows: the build's commit and the licence folder it links to
                  build=release.build_commit(), licenses=str(licences) if licences else None)
        # The consultation's package must be in the program; nothing is sent. It is loaded on a thread of its own, as the
        # app loads it, so that the stall watchdog's record is the app's and not the walk's.
        loaded = {}

        def load():
            try:
                import anthropic
                client = anthropic.Anthropic(api_key="placeholder", max_retries=0)
                client.messages.stream             # the call the consultation makes can be reached
                client.close()
                loaded["version"] = anthropic.__version__
            except Exception as error:      # reported as the walk's failure below
                loaded["error"] = f"{type(error).__name__}: {error}"

        threading.Thread(target=load, name="walk-sdk", daemon=True).start()
        self.wait(lambda: loaded, SDK_LIMIT_S, lambda: self.listed(loaded), "The consultation's package did not load")

    def listed(self, loaded):
        if "error" in loaded:
            return self.end(f"The consultation's package did not load: {loaded['error']}")
        self.step("sdk", anthropic=loaded["version"])
        session = self.window.session
        from .name_search import named_compounds, search      # the name table is package data; without it 62 remain
        found = {typed: [compound["names"][0] for compound in search(typed, 3)] for typed in ("HATU", "75-09-2")}
        self.step("names", compounds=len(named_compounds()), found=found)
        for smiles, name in ADDED:
            session.add_structure(smiles, name)
        session.finished.connect(self.analysed)
        session.failed.connect(lambda sentence: self.end(f"The analysis failed: {sentence}"))
        self.limit(ANALYSIS_LIMIT_S, "analysed", "The analysis did not finish")
        self.window.bench.analyse.click()

    def analysed(self):
        session, store = self.window.session, self.window.session.store
        predicted = store.list("prediction", status="completed")
        listed = [row for row in session.structures() if row.get("listed", True)]
        self.step("analysed", structures=len(listed), remarks=session.remarks(),
                  results=[[row["name"], (row["result"] or {}).get("word")] for row in listed],
                  providers=sorted({record["provider"] for record in predicted}),
                  unpredicted=sorted(row["name"] for row in listed
                                     if row["id"] not in {record["candidate_id"] for record in predicted}),
                  consultation_records=len(store.list("consultation")))
        self.window.bench.report.click()
        self.wait(lambda: getattr(self.window.bench.report_view, "document", None) is not None,
                  REPORT_LIMIT_S, self.reported, "The report was not drawn")

    def reported(self):
        from . import report_document
        view, pdf = self.window.bench.report_view, self.output.with_suffix(".pdf")
        report_document.save_pdf(view.document, pdf)
        self.window.grab().save(str(self.output.with_name(self.output.stem + "-report.png")))
        self.step("reported", pages=view.document.pageCount(), pdf=pdf.name, pdf_bytes=pdf.stat().st_size,
                  pdf_header=pdf.read_bytes()[:5].decode("ascii", "replace"))
        self.window.bench.report.click()      # back to the spectra
        from .structure_editor import StructureEditor
        self.editor = StructureEditor(self.window.session, self.window.bench)
        if self.editor.canvas is None:
            return self.end("The drawing editor has no Draw tab: Ketcher's files are not in this program.")
        self.editor.show()
        self.wait(lambda: self.editor.canvas.status.isHidden(), CANVAS_LIMIT_S, self.drawn,
                  "The drawing canvas did not report ready")

    def drawn(self):
        from PySide6.QtWebEngineCore import qWebEngineChromiumVersion, qWebEngineVersion
        self.editor.grab().save(str(self.output.with_name(self.output.stem + "-editor.png")))
        self.step("editor", web_engine=qWebEngineVersion(), chromium=qWebEngineChromiumVersion())
        self.end()

    # ---- plumbing ------------------------------------------------------------------------------------------

    def step(self, name, **facts):
        self.record["steps"].append(dict(facts, step=name, seconds=round(time.perf_counter() - self.started, 1)))
        self.started = time.perf_counter()

    def limit(self, seconds, step, sentence):
        QTimer.singleShot(seconds * 1000, lambda: self.end(f"{sentence} in {seconds} s.")
                          if step not in [done["step"] for done in self.record["steps"]] else None)

    def wait(self, ready, seconds, then, sentence):
        deadline = time.monotonic() + seconds

        def look():
            if "failed" in self.record:
                return
            if ready():
                then()
            elif time.monotonic() > deadline:
                self.end(f"{sentence} in {seconds} s.")
            else:
                QTimer.singleShot(200, look)
        look()

    def end(self, failure=""):
        if "passed" in self.record:
            return
        self.record["passed"] = not failure
        if failure:
            self.record["failed"] = failure
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(self.record, indent=2), encoding="utf-8")
        self.window.grab().save(str(self.output.with_suffix(".png")))
        # The editor is left open on purpose: the application must close it, and its web view, on the way out.
        QTimer.singleShot(0, lambda: QApplication.instance().exit(1 if failure else 0))


def walk(window, output):
    """Start the walk once the window is up; the event loop ends with 0 when every step passed, else 1."""
    window.smoke_walk = Walk(window, output)     # kept alive by the window
    QTimer.singleShot(1500, window.smoke_walk.start)
