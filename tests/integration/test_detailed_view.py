"""The detailed analysis in the window: its dialog before, during and after a run, its section of the printed report,
its line in the bank and its button in the header. The model is a stand-in: no request leaves this computer."""
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr import consult, detailed
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import consult_widgets, detailed_view, report_document, runs
from reactionnmr.ui.workbench import window as frame
from reactionnmr.ui.workbench.session import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detailed_stand_in import COMPOUND, REPORT, SUMMARY, Client, Turn, ask, block, submits  # noqa: E402


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)   # offscreen Qt has no fonts of its own
    return app


@pytest.fixture
def example(app, tmp_path):
    """The tarragon example: analyzed by the app, with no full analysis on record."""
    session = Session.example(tmp_path, "tarragon")
    yield session
    session.close()


@pytest.fixture
def key(no_stored_credentials):
    no_stored_credentials["anthropic"] = "sk-ant-test"
    consult_widgets.choose("key")


PROPOSED = dict(COMPOUND, name="Benzyl alcohol", smiles="OCc1ccccc1", role="side product")   # not listed in the example


def wait(app, done, seconds=30):
    pause = threading.Event()
    for _ in range(int(seconds / .02)):
        app.processEvents()
        if done():
            return
        pause.wait(.02)
    raise AssertionError("waited too long")


REPORTED = dict(REPORT, compounds=[PROPOSED], next_experiments=[{"experiment": "A NOESY", "settles": "whether the Z isomer is there"}])


def a_run():
    """A turn of code, then the report."""
    return Client([Turn([block("text", text="The ester first."), ask("a", "run_python", code="print(1)")], "tool_use"),
                   submits("report", **REPORTED)], then=lambda request: submits("again", **REPORTED))


def test_without_a_key_the_dialog_says_so_and_nothing_can_be_started(app, example):
    dialog = detailed_view.DetailedDialog(example)
    assert dialog.pages.currentIndex() == 0 and not dialog.start.isEnabled() and dialog.start.toolTip() == detailed_view.NO_KEY_TIP
    assert not dialog.no_key.isHidden() and "No API key is stored" in dialog.no_key.label.text()
    assert dialog.back.isHidden() and not dialog.running()


def test_without_a_frontier_model_the_dialog_warns_and_still_starts(app, example, key, isolated_settings):
    """With no frontier model available, a warning shows clearly and the full analysis can still be started."""
    import json
    from reactionnmr import ai_services
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    dialog.show_before()
    assert dialog.no_frontier.isHidden() and dialog.start.isEnabled()          # Fable 5.2 on Anthropic
    consult_widgets._settings().setValue(ai_services.PREFIX + "listed/anthropic", json.dumps(["claude-opus-5-5", "claude-sonnet-5-5"]))
    dialog.show_before()
    assert not dialog.no_frontier.isHidden() and "runs on claude-opus-5-5" in dialog.no_frontier.text()
    assert dialog.start.isEnabled()                                            # warned, never refused
    dialog.close()


def test_the_dialog_says_what_is_sent_and_the_cost_runs_and_shows_the_report(app, example, key, isolated_settings):
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    kept = []
    dialog.kept.connect(kept.append)
    said = " ".join(label.text() for label in dialog.pages.widget(0).findChildren(type(dialog.cost)))
    assert "Sends to your LLM provider, under your key: the reaction scheme, its conditions and your notes" in said and "what the model's own code prints as it works" in said
    assert "You can stop it at any time and keep what it has found" in said and dialog.no_key.isHidden() and dialog.start.isEnabled()
    # the time and price caps were removed from the analysis mode: no cap or minutes field, the cost as information
    assert not hasattr(dialog, "cap") and not hasattr(dialog, "minutes") and "No cost or time limit stops it" in said
    assert dialog.cost.text() == "A run is likely to cost about $5.00–6.00; no cap stops it."
    assert dialog.cost.toolTip().startswith(detailed.MEASURED) and dialog.spent.text() == "This month: 0 calls, $0.00."
    assert dialog.code.isChecked() and dialog.needs_code.isHidden()   # the Analysis measures with code: on by default
    listed = {item["id"] for item in example.structures()}
    assert dialog.standing() == []   # nothing runs: the workbench has nothing to say of it
    dialog.start.click()
    assert dialog.running() and dialog.pages.currentIndex() == 1
    first, rows = dialog.standing()   # what the workbench says above its structures meanwhile
    assert first.startswith("Full analysis running · ") and rows == "The rows below are the app's own until its report arrives."
    wait(app, lambda: dialog.pages.currentIndex() == 2)
    # while it ran, the log took what it said and did; at its end the report is shown and the compound is a proposal
    said = dialog.log.toPlainText().splitlines()
    assert said[:3] == ["Preparing the workspace: spectra, signal table, C-H table, LC-MS runs, scheme", "The ester first.",
                        "Running its own Python on the spectra"]
    # the first report is kept and answered with the app's checks (closing); the next one answers none of them: final
    # (four compounds: the run's one, and the app's own water, residual solvent and grease, which the report left out)
    assert said[3] == "Report taken: 4 compounds." and said[4].startswith("The app checked the report: ")
    assert said[-1] == "Report taken: 4 compounds."
    record, = kept
    added, = record["added"]
    new = next(item for item in example.structures() if item["id"] not in listed)
    # the row defers to the Analysis: its word leads, the app's own beside it until the comparison has run
    assert new["id"] == added and new["origin"] == detailed.ORIGIN and not new["kept"]
    assert (new["result"]["word"], new["result"]["source"], new["result"]["rule_word"]) == ("Found", consult.SOURCE_ANALYSIS, "Not checked")
    assert not dialog.running() and detailed.latest(example.store)["id"] == record["id"] and dialog.standing() == []
    dialog._waiting = True   # a second run, waiting for the app's own analysis: the rows are the first report's until then
    first, rows = dialog.standing()
    assert first == "Full analysis running · the app's own measurements first"
    assert rows.startswith("The rows and marks below are from the Full analysis of ") and rows.endswith(" until this run's report replaces them.")
    dialog._waiting = False
    first = dialog._client.requests[0]["messages"][0]["content"]   # the brief's text, with the overview picture when one was drawn
    text = first if isinstance(first, str) else next(block["text"] for block in first if block["type"] == "text")
    assert "cap" not in record and text.startswith("THE SAMPLE. ")
    assert dialog.message.text().startswith("The LLM worked ") and " ran its own code 1 time and made 0 other data requests" in dialog.message.text()
    assert "1 compound was listed as proposal, for the app's own comparison to judge." in dialog.message.text()
    text = dialog.report.toPlainText()
    assert "Full analysis" in text and SUMMARY in text and "Benzyl alcohol" in text and "mol per mol of C2" in text
    assert "asserted by the full analysis, not yet compared by the app" in text   # never a word the app did not give
    assert "A NOESY: whether the Z isomer is there" in text and "Left from the column." in text
    assert consult.spent()["by_kind"]["detailed analysis"]["calls"] == 1 and consult_widgets.spending_line().endswith(" · 1 full analysis")
    consult._record_cost({"request_id": "req", "input_tokens": 10, "output_tokens": 10, "model": consult.MODEL}, "", "detailed analysis")
    assert consult_widgets.spending_line().endswith(" · 2 full analyses")
    # opened again, the experiment's report is what is shown, and another run can be started from it
    again = detailed_view.DetailedDialog(example)
    assert again.pages.currentIndex() == 2 and SUMMARY in again.report.toPlainText()
    again.show_before()
    assert again.pages.currentIndex() == 0 and not again.back.isHidden()


def test_without_the_code_tool_the_analysis_cannot_start_and_says_why(app, example, key, isolated_settings):
    """The Full analysis measures with code, its main instrument, so the box that takes run_python
    away also takes Start away, and one line says so."""
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    assert dialog.start.isEnabled() and dialog.needs_code.isHidden()
    dialog.code.setChecked(False)
    assert not dialog.start.isEnabled() and not dialog.needs_code.isHidden() and dialog.start.toolTip() == detailed_view.NEEDS_CODE
    assert dialog.needs_code.text() == "The full analysis needs the code tool: tick the box above to start."
    dialog.begin()                                        # a call that goes round the disabled button starts nothing either
    assert not dialog.running() and dialog.pages.currentIndex() == 0 and not dialog._client.requests
    dialog.code.setChecked(True)
    assert dialog.start.isEnabled() and dialog.needs_code.isHidden() and dialog.start.toolTip() == ""


def test_the_dialog_describes_one_conversation_that_ends_in_a_report(app, example, key):
    dialog = detailed_view.DetailedDialog(example)
    said = " ".join(" ".join(label.text() for label in dialog.pages.widget(0).findChildren(QLabel)).split())
    assert "It writes one report" in said and "one conversation that ends in the report" in said and "asks about signals left without an owner" in said
    assert "Python" in detailed_view.CODE_TIP and "open item" not in said and "closing reply" not in said


def test_an_experiment_changed_since_the_apps_analysis_is_measured_before_the_run_starts(app, example, key, monkeypatch):
    """Live test of 2026-11-25: a sample added after the first Analysis reached the model unreferenced (0.022 ppm off)
    and without a signal list, because the button did not run the app's own analysis first."""
    assert not example.out_of_date()                      # the example is shipped analyzed
    example.add_structure("CCO", "Ethanol")
    assert example.out_of_date()                          # a compound no comparison has seen
    asked, shown = [], []
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: asked.append(consult) or searched.append((later, early)))
    searched = []
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    dialog.measuring.connect(lambda: shown.append(True))
    dialog.begin()
    assert asked == [False] and shown == [True]           # the app's own analysis, no model asked
    assert searched == [(True, True)]                     # its search after its result, its data-first stage said
    assert dialog.running() and dialog.status.text() == detailed_view.MEASURING and not dialog.stop_button.isEnabled()
    assert dialog.pages.currentIndex() == 1 and not runs.registry().active(example, runs.DETAILED)   # nothing is sent yet
    dialog.begin()                                        # a second click while it measures starts nothing more
    assert asked == [False] and not dialog._client.requests
    example.finished.emit()                               # the analysis ended: now the run starts
    assert dialog.running() and dialog.stop_button.isEnabled()
    wait(app, lambda: dialog.pages.currentIndex() == 2 and not runs.registry().active(example, runs.DETAILED))
    assert dialog._client.requests and detailed.latest(example.store)["status"] == "finished"
    assert asked == [False, False]                        # and the app compares what the run proposed, as after any run
    runs.registry().runs.clear()                          # the stand-in analysis never ends


def test_an_analysis_of_the_chemists_picks_alone_says_so_before_it_starts(app, example, key, isolated_settings, monkeypatch):
    """With the app's peaks cleared on a spectrum the Analysis reads only the chemist's picks there,
    and asks first; closing the question starts nothing, "Include everything" brings the app's peaks back."""
    from PySide6.QtWidgets import QMessageBox
    from reactionnmr.ui.workbench import peak_table
    spectrum = example.selected_spectrum()
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    example.clear_app_peaks(spectrum)
    asked, answer = [], {"button": None}

    def answered(box):
        asked.append(box.text())
        if answer["button"]:
            next(item for item in box.buttons() if item.text() == answer["button"]).click()

    monkeypatch.setattr(QMessageBox, "exec", answered)
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: started.append(consult))
    started = []
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    dialog.begin()
    assert len(asked) == 1 and not dialog.running() and not started
    answer["button"] = peak_table.INCLUDE_ALL
    dialog.begin()                                        # the app's peaks are back: its own analysis runs first
    assert len(asked) == 2 and not example.app_peaks_cleared(spectrum) and started == [False] and dialog.running()
    runs.registry().runs.clear()                          # the stand-in analysis never ends


def test_the_run_starts_on_the_data_first_stage_and_takes_the_comparison_when_it_is_saved(app, example, key, monkeypatch):
    """The run starts once the spectra are prepared, not when the whole analysis
    ends; the comparison saved later goes into its workspace on a thread that is not the window's."""
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: None)
    monkeypatch.setattr(example, "out_of_date", lambda: True)
    added, holding = [], Turn([], "end_turn", wait=True)
    monkeypatch.setattr(detailed.DetailedAnalysis, "add_comparison", lambda handle: added.append(threading.current_thread().name))
    dialog = detailed_view.DetailedDialog(example, client=Client([holding]))
    dialog.begin()
    assert not runs.registry().active(example, runs.DETAILED)
    example.prepared.emit({"unsettled": []})              # nothing left whose scale may move: the run starts now
    run, = runs.registry().active(example, runs.DETAILED)
    wait(app, lambda: dialog._client.requests)
    calls = list(example._compared)
    assert len(calls) == 1 and not added
    saving = threading.Thread(target=calls[0], name="analyse")   # the analysis's thread, as Session.analyse calls it
    saving.start()
    saving.join()
    wait(app, lambda: added)
    assert added == ["comparison into the workspace"]     # not the window's thread, and once
    example.finished.emit()                               # the analysis's end starts nothing more
    assert runs.registry().active(example, runs.DETAILED) == [run]
    dialog.stop()
    holding.closed.wait(10)
    wait(app, lambda: not runs.registry().active(example, runs.DETAILED))


def test_a_scale_that_may_still_move_holds_the_run_until_the_last_comparison(app, example, key, monkeypatch):
    """A spectrum a move from the found compounds' predictions may still shift
    waits for the comparison."""
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: None)
    monkeypatch.setattr(example, "out_of_date", lambda: True)
    holding = Turn([], "end_turn", wait=True)
    dialog = detailed_view.DetailedDialog(example, client=Client([holding]))
    dialog.begin()
    example.prepared.emit({"unsettled": ["experiment-1"]})
    assert dialog.running() and not runs.registry().active(example, runs.DETAILED)
    example.settled.emit({"moved": []})                   # the last comparison is made: the run starts
    assert runs.registry().active(example, runs.DETAILED)
    dialog.stop()
    holding.closed.wait(10)
    wait(app, lambda: not runs.registry().active(example, runs.DETAILED))


def test_the_run_is_not_started_when_the_apps_analysis_does_not_end(app, example, key, monkeypatch):
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: None)
    monkeypatch.setattr(example, "out_of_date", lambda: True)
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    dialog.begin()
    example.failed.emit("The analysis was stopped.")
    assert not dialog.running() and dialog.pages.currentIndex() == 0 and not dialog._client.requests
    assert dialog.cost.text() == "The full analysis was not started, because the app's own analysis did not end: The analysis was stopped."
    assert detailed.latest(example.store) is None


def test_a_run_outlives_its_window_and_a_later_window_shows_it_and_stops_it(app, example, key, monkeypatch):
    """The chemist may go to other reactions while a detailed analysis runs. The run belongs to the
    application's runs, so its window can go; a window made later for the experiment shows it again. Ended while no
    window shows the experiment, its compound is compared by the app (a stand-in analysis here)."""
    asked = []
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: asked.append(consult))
    waiting = Turn([], "end_turn", wait=True)
    dialog = detailed_view.DetailedDialog(example, client=Client([Turn([ask("a", "run_python", code="print(1)")], "tool_use"), waiting]))
    dialog.begin()
    wait(app, lambda: "Running its own Python on the spectra" in dialog.log.toPlainText() and len(dialog._client.requests) == 2)
    dialog.close()
    dialog.deleteLater()
    app.processEvents()
    run, = runs.registry().active(example, runs.DETAILED)
    wait(app, lambda: run.line.startswith("Turn 2 · "))   # the line follows the second request by a queued signal
    assert run.state == "running" and not waiting.closed.is_set()
    again = detailed_view.DetailedDialog(example)
    assert again.running() and again.pages.currentIndex() == 1 and again.status.text().startswith("Turn 2 · ")
    again.stop_button.click()
    # the window shows the report as soon as the run has its summary; the application's runs mark it stopped at their own
    # next look, which may come a moment later (it did once on the cluster)
    wait(app, lambda: again.pages.currentIndex() == 2 and not runs.registry().active(example, runs.DETAILED))
    assert waiting.closed.is_set() and run.state == "stopped"
    assert asked == []                          # stopped before a report: nothing was listed, so nothing is compared again
    assert detailed.latest(example.store)["status"] == "cancelled" and detailed.latest(example.store)["cost"] is not None


def test_the_printed_report_carries_the_analysis_with_the_apps_check_beside_each_compound(app, example, key):
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    dialog.begin()
    wait(app, lambda: dialog.pages.currentIndex() == 2)
    short = report_document.collect(example, full=False)
    assert "A full analysis of this experiment is on record; Full details prints it." in report_document.html(short)
    assert "<h2>Full analysis</h2>" not in report_document.html(short)   # the short report stays one page
    full = report_document.collect(example, full=True)
    text = report_document.html(full)
    assert "<h2>Full analysis</h2>" in text and text.index("<h2>Full analysis</h2>") < text.index("<h2>Results</h2>")
    assert "The app's check" in text.replace("&#x27;", "'").upper().replace("THE APP'S CHECK", "The app's check")
    compound = next(item for item in full["detailed"]["compounds"] if item["name"] == PROPOSED["name"])
    assert compound["check"] == detailed.NOT_COMPARED and compound["amount_basis"] == COMPOUND["amount_basis"]
    # once the app has compared it, the app's word stands beside the model's confidence, and a compound it cannot
    # support is said to be asserted, not confirmed
    added, = detailed.latest(example.store)["added"]
    structures = [dict(item, result={"word": "Not found", "state": "not_found", "stale": False}) if item["id"] == added else item for item in example.structures()]
    section = report_document.detailed_section(example.store, structures)
    assert section["compounds"][0]["check"] == "asserted by the full analysis, not confirmed by the app's check (Not found)"
    found = [dict(item, result={"word": "Found", "state": "found", "stale": False}) if item["id"] == added else item for item in example.structures()]
    assert report_document.detailed_section(example.store, found)["compounds"][0]["check"] == "Found by the app's check"
    shared = [dict(item, result={"word": "Possibly", "state": "apart", "stale": False}) if item["id"] == added else item for item in example.structures()]
    assert report_document.detailed_section(example.store, shared)["compounds"][0]["check"].startswith(detailed.NOT_CONFIRMED)   # the state, not the word
    page = report_document.detailed_page(section)
    assert "not confirmed by the app" in page and "certain" in page and "<style>" in page


def test_the_header_offers_it_with_a_key_and_has_the_apps_comparison_judge_its_compounds(app, example, no_stored_credentials, monkeypatch):
    monkeypatch.setattr(frame, "system_animations_off", lambda: True)
    window = frame.Workbench()
    window.show_session(example)
    window.resize(960, 600)   # the smallest the window goes
    window.show()
    app.processEvents()
    bench = window.bench
    assert bench.detailed.isVisible() and not bench.detailed.isEnabled() and bench.detailed.toolTip() == detailed_view.TIP + "\n" + detailed_view.NO_KEY_TIP
    for button in (bench.analyse, bench.detailed, bench.report):   # no header button loses its words to the new one
        assert button.width() >= button.sizeHint().width(), button.text()
    no_stored_credentials["anthropic"] = "sk-ant-test"
    consult_widgets.choose("key")
    bench._show_route()
    assert bench.detailed.isEnabled() and bench.detailed.toolTip() == detailed_view.TIP
    bench._set_running(True)
    assert not bench.detailed.isEnabled()   # not started while an analysis runs
    bench._hand_over("Done.", "note")
    assert bench.detailed.isEnabled()
    monkeypatch.setattr(detailed_view.DetailedDialog, "show", lambda dialog: None)
    bench.detailed.click()
    dialog = bench.detailed_dialog
    assert dialog is not None and dialog.pages.currentIndex() == 0 and dialog.start.isEnabled()
    asked = []
    monkeypatch.setattr(example, "analyse", lambda consult=True, later=False, early=False: asked.append(consult))
    dialog._client = a_run()
    dialog.begin()
    assert bench.detailed.isEnabled() and not bench.analyse.isEnabled()   # the run can be looked at; no analysis is started under it
    wait(app, lambda: dialog.pages.currentIndex() == 2)
    assert asked == [False] and bench.running   # the app compares the new proposal; no model is asked again for it
    bench._hand_over("Done.", "note")
    # the bank's details of the proposal lead with what the app's check makes of it
    added, = detailed.latest(example.store)["added"]
    example.select_structure(added)
    wait(app, lambda: any("not yet compared by the app" in label.text() for label in bench.bank.findChildren(QLabel)))
    # leaving the experiment does not stop a run: it goes on in the application's runs, and Stop there keeps what it found
    runs.registry().runs.clear()      # the stand-in analysis above never ends
    bench.running = False
    waiting = Turn([], "end_turn", wait=True)
    dialog._client = Client([waiting])
    dialog.show_before()
    dialog.begin()
    assert dialog.status.text() == detailed_view.MEASURING and bench.running   # the proposal above was never compared
    example.finished.emit()           # the stand-in analysis ends: the run starts
    wait(app, lambda: dialog.running() and len(dialog._client.requests) == 1)
    window.close_session()
    run, = runs.registry().active(example, runs.DETAILED)
    assert run.state == "running" and not waiting.closed.is_set()
    runs.registry().stop(run)
    wait(app, lambda: not runs.registry().active(example, runs.DETAILED))
    assert waiting.closed.is_set() and run.state == "stopped"
    runs.registry().runs.clear()
    window.close()


def test_the_rows_and_the_flask_take_an_analysis_s_words_and_amounts_and_swap_their_unit(app, example):
    """The Analysis's amounts are part of the flask's own rows, not a table beside them: the rows defer to the
    Analysis, isomers it cannot split are one row with their sum, and the unit is easy to swap, by default the
    compound that looks like a standard."""
    from reactionnmr.ui.workbench import scheme_strip
    from reactionnmr.ui.workbench import flask_panel
    from reactionnmr.ui.workbench.flask_panel import FlaskPanel
    first, second, third, fourth, *others = [row for row in example.structures() if row["listed"] and row["result"]]

    def compound(row, amount, confidence, **more):
        return dict({"name": f"{row['name']} (as the run named it)", "smiles": detailed._canonical(row["smiles"]), "role": "side product",
                     "amount": amount, "amount_basis": "set to 1" if amount == "1.00" else "mol per mol of the first", "confidence": confidence,
                     "reason": "its signals are there", "forms_by": "", "evidence": []}, **more)

    report = {"summary": "Three quarters has reacted. The rest follows.", "ledger": [],
              "compounds": [compound(first, "1.00", "certain"), compound(second, "0.50 to 0.60", "probable", set="the esters", set_amount="0.90"),
                            compound(third, "0.50 to 0.60", "possible", set="the esters", set_amount="0.90"),   # the same estimate: not told apart
                            {"name": "n-Hexane (from the column)", "smiles": "CCCCCC", "role": detailed.MEDIUM_ROLE, "amount": "0.20",
                             "amount_basis": "mol per mol of the first", "confidence": "probable", "reason": "", "forms_by": "", "evidence": []}],
              "verdicts": {"C1": {"candidate_id": fourth["id"], "name": fourth["name"], "verdict": "absent", "basis": "no signal of its own"}}}
    with example.controller.lock, example.store.transaction():
        example.store.put(detailed.KIND, {"id": "run", "created_at": "2099-01-01T00:00:00+00:00", "report": report, "by_candidate": {}, "added": []})
    example.analysis_recorded()
    rows = {row["id"]: row["result"] for row in example.structures()}
    assert (rows[first["id"]]["word"], rows[first["id"]]["source"], rows[first["id"]]["ratio"]) == ("Found", consult.SOURCE_ANALYSIS, 1.)
    assert (rows[second["id"]]["word"], rows[second["id"]]["low"], rows[second["id"]]["high"]) == ("Likely", .5, .6)
    assert rows[second["id"]]["rule_word"] == second["result"]["word"] and rows[second["id"]]["ratio"] == pytest.approx(.55)
    assert rows[third["id"]]["word"] == "Possibly" and rows[third["id"]]["shared"]["ratio"] == pytest.approx(.9)
    assert rows[fourth["id"]]["word"] == "Not found" and rows[fourth["id"]]["reason"].startswith("The full analysis (absent): no signal of its own")
    for other in others:      # not judged by the Analysis: the app's own word, and no amount in another unit beside the Analysis's
        assert rows[other["id"]]["word"] == other["result"]["word"] and rows[other["id"]]["ratio"] is None
    assert example.ratio_standard()["analysis_id"] == first["id"]
    flask = example.composition()
    assert flask["basis"]["short"] == f"per {first['name']}" and "as the full analysis measured them" in flask["basis"]["sentence"]
    assert flask["analysis"]["summary"].startswith("Three quarters") and fourth["name"] in flask["not_found"]
    top, esters = flask["rows"][0], next(row for row in flask["rows"] if row["name"] == "the esters")
    assert (top["id"], top["amount"], top["by"]) == (first["id"], 1., "Analysis")
    assert (esters["amount"], esters["word"], [form["name"] for form in esters["forms"]]) == (.9, "Likely", [second["name"], third["name"]])
    # the flask has no table while an Analysis leads (the structures stand with their amounts and any explanation
    # under them, and the one table of compounds is the structure bank's): the compounds are the strip's tiles, the
    # panel under them is text
    panel = FlaskPanel(example)
    panel.show()                                       # the flask is read while the panel is on screen
    assert not panel.explained.isHidden()
    assert panel.explained.text() == 'Three quarters has reacted. The rest follows. <a href="report">Read the full analysis</a>'
    lines = flask_panel.summary_html("No amide is left.\nMain compound: the acid, set to 1.\nDo the integrals add up? Within 15 %.\n"
                                     "Still unexplained: a singlet at 4.10 ppm.\nNot assigned: the NH.")
    assert lines.count("<p ") == 4 and "<b>No amide is left.</b>" in lines and "<b>Main compound:</b> the acid, set to 1." in lines
    assert "<b>Still unexplained:</b>" in lines and "integrals" not in lines and "Not assigned" not in lines   # those two: in the report
    assert lines.endswith('<a href="report">Read the full analysis</a></p>')   # a paragraph per line, then the link
    # a solvent the Analysis recorded stands in the medium's line though the app lists no structure for it; what was
    # looked for and is not there has a line of its own
    assert panel.medium.text() == f"Solvents and medium, per {first['name']}: n-Hexane 0.2"
    assert "Looked for and not found: " in panel.shares.text() and fourth["name"] in panel.shares.text()
    assert panel.open_line.text().startswith(('Still open: <a href="0">', "No signal is left open."))
    wanted = []
    panel.report_wanted.connect(lambda: wanted.append(True))
    panel.explained.linkActivated.emit("report")
    assert wanted == [True]
    strip = scheme_strip.SchemeStrip(example)
    strip.refresh()
    tiles = {tile.item["caption"][0]: tile for tile in strip.tiles}
    assert list(tiles)[0] == first["name"] and fourth["name"] not in tiles     # the unit first; what is not found has no tile
    assert tiles[first["name"]].ratio.text() == scheme_strip.breakable("1.00 \u00b7 set to 1") and tiles[first["name"]].word.text() == "Found"
    # structures that share one amount stand in one frame, with the amount said as theirs together, which
    # makes it clear that they share it
    esters = tiles["the esters"]
    assert (esters.ratio.text(), esters.word.text()) == (scheme_strip.breakable("0.90 in total · split not measured"), "Likely")
    assert isinstance(esters._made, scheme_strip.Together) and len(esters._made) == 2      # each structure drawn, as it is listed
    assert [share["smiles"] for share in esters.item["shares"]] == [second["smiles"], third["smiles"]] and esters._made.labels == ("", "")   # no number of its own under a structure of a set: only the sum is known
    assert esters._made.width > sum(one.width for one in esters._made) and not isinstance(tiles[first["name"]]._made, scheme_strip.Together)
    assert f"Counted with it, not told apart: {second['name']}, {third['name']}." in tiles["the esters"].item["tip"]
    assert all(key[0] != "left" and key != ("arrow",) for key in strip.parts)      # the Analysis's compounds only
    strip.deleteLater()
    # the unit is swapped where it always was: "Amounts relative to"
    example.set_ratio_standard(second["id"])
    rows = {row["id"]: row["result"] for row in example.structures()}
    assert rows[second["id"]]["ratio"] == pytest.approx(1.) and rows[first["id"]]["ratio"] == pytest.approx(1 / .55)
    flask = example.composition()
    assert flask["basis"]["short"] == f"per {second['name']}" and flask["basis"]["by"] == "chosen"
    assert next(row for row in flask["rows"] if row["name"] == "the esters")["amount"] == pytest.approx(.9 / .55)
    panel.deleteLater()


def test_every_run_is_asked_for_full_assignments_and_for_cross_peaks_only_with_a_2d_map(app, example, key, isolated_settings):
    """The full analysis assigns in full, the 2D maps included, the compounds it holds certain or probable only,
    and without being asked to: no box on the page; the cross-peak passage only with a 2D map."""
    assert detailed.method().endswith(detailed.ASSIGN_METHOD) and detailed.method(maps=True).endswith(detailed.MAPS_METHOD)
    assert "certain or probable, and only" in detailed.ASSIGN_METHOD and "atom_numbers" in detailed.ASSIGN_METHOD
    dialog = detailed_view.DetailedDialog(example, client=a_run())
    assert not hasattr(dialog, "assign")
    dialog.start.click()
    wait(app, lambda: dialog.pages.currentIndex() == 2)
    sent = [request["system"][0]["text"] for request in dialog._client.requests]
    assert sent and all(detailed.ASSIGN_METHOD in text and detailed.MAPS_METHOD in text for text in sent)   # the example has an HSQC and an HMBC
