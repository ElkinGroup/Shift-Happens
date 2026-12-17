"""The Analysis (detailed: its one conversation, its report read back; its tools in consult_tools), driven by a stub client: no request leaves this
computer. The tools are tried on the shipped tarragon example and on a made-up experiment with every kind of data."""
import json
import re
import sys
from pathlib import Path

from types import SimpleNamespace

import pytest

from reactionnmr import analysis_report, consult, consult_tools, detailed, evidence
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detailed_stand_in import COMPOUND, REPORT, SUMMARY, Client, Turn, ask, block, closes, submits  # noqa: E402


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


@pytest.fixture
def report(monkeypatch):
    """The report module as the run calls it: ``keep`` is the real one, with what it was given in ``report.kept``."""
    from reactionnmr import analysis_report
    real, seen = analysis_report.keep, SimpleNamespace(kept=[])
    monkeypatch.setattr(analysis_report, "keep", lambda controller, given, listing=None: seen.kept.append(given) or real(controller, given, listing))
    return seen


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """The tarragon example's workspace, built once: each run copies it into its own temporary folder."""
    from reactionnmr import workspace
    folder = tmp_path_factory.mktemp("prepared")
    with Store(unpack_example(folder / "tarragon.rnmr", "tarragon")) as store:
        return workspace.build(store, folder / "workspace")


@pytest.fixture
def built(prepared, monkeypatch):
    """``workspace.build`` copies the prepared workspace; ``built.folders`` holds each run's folder."""
    import shutil

    from reactionnmr import workspace

    def build(store, folder):
        shutil.copytree(prepared["folder"], folder, dirs_exist_ok=True)
        build.folders.append(Path(folder))
        return dict(prepared, folder=Path(folder))
    build.folders = []
    monkeypatch.setattr(workspace, "build", build)
    return build


@pytest.fixture(autouse=True)
def checked(monkeypatch):
    """``closing.checks`` as the run calls it: each call answers ``checked.digest`` and the next list of
    ``checked.rounds`` ([] once they run out; an exception there is raised), and keeps the report it was given, report.json as it then stood in the
    workspace and what it was told was said in ``checked.asked``."""
    from reactionnmr import closing
    seen = SimpleNamespace(digest="The app's checks of report.json: none.", rounds=[], asked=[])

    def checks(folder, report, store, data=None, said=()):
        seen.asked.append({"report": report, "file": json.loads((Path(folder) / "report.json").read_text(encoding="utf-8")), "said": set(said)})
        found = seen.rounds.pop(0) if seen.rounds else []
        if isinstance(found, Exception):
            raise found
        return seen.digest, found
    monkeypatch.setattr(closing, "checks", checks)
    return seen


def answered(request):
    """The first tool result of the request's last user turn (an effort message may follow it)."""
    return next(message for message in reversed(request["messages"]) if message["role"] == "user")["content"][0]


def analyze(store, turns, then=closes, **options):
    client = Client(turns, then=then)
    return detailed.DetailedAnalysis(AnalysisController(store), "key", client=client, **options), client


def test_one_conversation_from_the_brief_to_the_report_with_code_in_the_workspace(tarragon, report, monkeypatch):
    """The design: during the run, one conversation with the model in charge and code as its main instrument;
    after it, the report is the result. The workspace is built for real here; the run deletes it when it ends."""
    from reactionnmr import workspace
    folders, made = [], workspace.build
    monkeypatch.setattr(workspace, "build", lambda store, folder: folders.append(Path(folder)) or made(store, folder))
    packets = []
    monkeypatch.setitem(consult_tools.RUN, "predict_shifts", lambda store, data, smiles: packets.append(data) or "1H: 4.12 (2 H)")
    code = "import os, json\nprint(sorted(os.listdir('.'))[:40], len(json.load(open('spectra.json'))['spectra']))\nopen('kept.txt', 'w').write('1')"
    first = Turn([block("text", text="The data first."), ask("a", "run_python", code=code), ask("b", "predict_shifts", smiles="CCOC(C)=O")],
                 "tool_use", (300, 100, 9000, 0))
    second = Turn([ask("c", "run_python", code="print(open('kept.txt').read())")], "tool_use", (400, 200, 3000, 9000))
    handle, client = analyze(tarragon, [first, second, submits()])
    outcome = handle.result(120)
    folder, = folders
    assert outcome["status"] == "finished" and len(client.requests) == 3 and not folder.exists()   # gone when the run ended
    # the first message is the workspace's brief, the system text the method, the tools run_python, the predictor and the report
    asked = client.requests[0]
    first = asked["messages"][0]["content"]   # the brief, with the overview picture where the workspace drew one
    assert (first if isinstance(first, str) else first[0]["text"]) == handle.question and handle.question.startswith("THE SAMPLE. ")
    assert asked["system"][0]["text"] == detailed.method(False, maps=True)   # the tarragon example has 2D maps and no LC-MS run
    assert all([tool["name"] for tool in request["tools"]] == ["run_python", "predict_shifts", "assign", "submit_report"] for request in client.requests)
    # the code ran in the workspace, which held its files from one call to the next
    said = [item["answer"] for item in outcome["requests"] if item["name"] == "run_python"]
    assert not any(item["error"] for item in outcome["requests"]) and "'spectra.json'" in said[0] and said[1].endswith("1")
    assert packets and packets[0] is handle._built["data"]   # the predictor reads the packet the workspace was built from
    results = client.requests[1]["messages"][2]["content"]
    assert [item["tool_use_id"] for item in results] == ["a", "b"] and results[1]["content"] == "1H: 4.12 (2 H)"
    # the report is kept as it comes, each time, and once more with the run's own fields when it ends, under one run id
    assert [entry["run"]["ended"] for entry in report.kept] == [False, True] and report.kept[0]["mass_balance"] == SUMMARY == report.kept[1]["mass_balance"]
    assert len({entry["run"]["run_id"] for entry in report.kept}) == 1 and report.kept[1]["run"]["turns"] == 3
    assert report.kept[0]["run"]["dollars"] == pytest.approx(outcome["dollars"]) and "question" not in report.kept[0]["run"]
    record = detailed.latest(tarragon)
    assert record["report"]["summary"] == SUMMARY and record["status"] == "finished" and record["cost"] == pytest.approx(outcome["dollars"])
    assert consult.spent()["by_kind"]["detailed analysis"]["calls"] == 1   # the cost goes into the ledger once, when the run ends
    assert outcome["message"].endswith("ran its own code 2 times and made 1 other data request in 0 min, about "
                                       f"{consult.money(outcome['dollars'])}. Its report is kept.")
    assert handle.progress()["words"].endswith(" · report kept") and handle.progress()["lines"][:3] == [
        "Preparing the workspace: spectra, signal table, C-H table, LC-MS runs, scheme", "The data first.", "Running its own Python on the spectra"]


def test_the_first_report_kept_is_kept_as_report_json_and_answered_with_the_apps_checks(tarragon, built, checked):
    """Whatever arrives through submit_report is report.json in the workspace, and every
    answer ends with how to change it; the first report kept is kept at once and answered with the app's checks."""
    handle, client = analyze(tarragon, [submits("first")])
    outcome = handle.result(60)
    assert len(client.requests) == 1 and outcome["status"] == "finished"   # the checks held nothing open: first submission is final
    assert checked.asked[0]["file"] == REPORT and checked.asked[0]["report"] == REPORT   # typed into the call, kept as the file
    record = detailed.latest(tarragon)
    assert record["report"]["summary"] == SUMMARY and len(tarragon.list(detailed.KIND)) == 1 and record["status"] == "finished"
    assert outcome["kept"]["record_id"] == record["id"] and len(outcome["kept"]["added"]) == 1 and not built.folders[0].exists()
    assert outcome["message"].endswith("Its report is kept.") and [item["final"] for item in outcome["submissions"]] == [True]
    # the report as a file the run's code wrote, submitted by its name
    code = f"import json; json.dump({REPORT!r}, open('draft.json', 'w'))"
    handle, client = analyze(tarragon, [Turn([ask("a", "run_python", code=code)], "tool_use"), submits("named", file="draft.json")])
    assert handle.result(60)["status"] == "finished" and detailed.latest(tarragon)["report"]["summary"] == SUMMARY
    assert checked.asked[-1]["file"] == REPORT   # under another name it is report.json too
    handle, client = analyze(tarragon, [submits("none", file="missing.json"), submits("good")])
    assert handle.result(60)["status"] == "finished" and len(client.requests) == 2
    said = answered(client.requests[1])["content"]
    assert said.startswith("There is no file missing.json in the workspace") and said.endswith(analysis_report.EDIT_REPORT)
    # a report the app cannot read is refused with the reason, kept as the file to put right, and submitted again
    wrong = dict(REPORT, compounds=[dict(COMPOUND, role="a catalyst")])
    code = "import json; print(json.load(open('report.json'))['compounds'][0]['role'])"
    handle, client = analyze(tarragon, [submits("bad", **wrong), Turn([ask("a", "run_python", code=code)], "tool_use"), submits("good")])
    outcome = handle.result(60)
    assert outcome["status"] == "finished" and len(client.requests) == 3
    refused = answered(client.requests[1])
    assert refused["tool_use_id"] == "bad" and refused["is_error"] and refused["content"].startswith("The report was not saved: Ethyl acetate: role is one of")
    assert refused["content"].endswith(analysis_report.EDIT_REPORT) and outcome["requests"][0]["answer"].endswith("printed:\na catalyst")


def test_the_run_goes_on_while_the_checks_hold_items_and_ends_when_a_round_answers_none(tarragon, built, checked):
    """An item about a signal from 50x the noise or 2 % of the free 1H area holds the run until it
    is answered; a compound's flag is said once and holds nothing; a round that answers none ends the run."""
    region = {"id": "unused 1.315", "kind": "unused", "ppm": [1.304, 1.323], "size": 6112., "share": .001, "text": "1.315"}
    moved = dict(region, id="unused 1.316", ppm=[1.305, 1.323])   # the same region, its top one point over
    small = {"id": "unused 0.900", "kind": "unused", "ppm": [.88, .92], "size": 12., "share": .01, "text": "0.900"}
    flank = {"id": "hsqc 7.26/77.0", "kind": "hsqc", "ppm": [7.26, 7.26], "size": 900., "text": "carbon"}
    word = {"id": "word Ethyl acetate", "kind": "word", "ppm": None, "size": None, "text": "word"}
    checked.rounds = [[region, flank, small, word], [moved, small], [moved, small]]
    handle, client = analyze(tarragon, [submits("first"), submits("second"), submits("third"), submits("fourth")])
    outcome = handle.result(60)
    # round 2 answered the HSQC flag and left the region (moved by a point, still the same); round 3 answered none: final
    assert outcome["status"] == "finished" and len(client.requests) == 3 and len(checked.asked) == 3
    assert [item["final"] for item in outcome["submissions"]] == [False, False, True]
    assert [(item["open"], item["answered"]) for item in outcome["submissions"]] == [(2, None), (1, 1), (1, 0)]
    assert checked.asked[0]["said"] == set() and checked.asked[1]["said"] == {"unused 0.900", "word Ethyl acetate"}   # said once
    assert answered(client.requests[2])["content"].endswith(analysis_report.EDIT_REPORT) and len(tarragon.list(detailed.KIND)) == 1
    assert "The app checked the report: 2 items to answer" in handle.progress()["lines"]
    # a check that fails beside the report never loses it: the model is told once, and its next submission is final
    checked.rounds = [RuntimeError("broken"), RuntimeError("broken again")]
    handle, client = analyze(tarragon, [submits("first"), submits("second")])
    outcome = handle.result(60)
    assert outcome["status"] == "finished" and len(client.requests) == 2 and detailed.latest(tarragon)["status"] == "finished"
    assert "\n\nThe app's checks of the report failed (broken); the report is kept." in answered(client.requests[1])["content"]
    assert [item["final"] for item in outcome["submissions"]] == [False, True] and outcome["submissions"][0]["checks_error"] == "broken"
    assert [call["thinking_blocks"] for call in outcome["calls"]] == [0, 0]


def test_every_request_is_at_high_effort_with_summarized_thinking_kept_in_the_record(tarragon, built, tmp_path, monkeypatch):
    """High effort throughout: no effort switch in any form; each call's summarized
    thinking is in the run's record and never in the window."""
    import base64

    from reactionnmr import workspace
    picture = tmp_path / "overview.png"
    picture.write_bytes(b"made-up overview")
    made = workspace.build
    monkeypatch.setattr(workspace, "build", lambda store, folder: dict(made(store, folder), overview=str(picture)))
    thought = block("thinking", thinking="Weighing the singlet at 1.32 against the standard.", signature="s")
    turns = [Turn([thought, ask("a", "run_python", code="print(1)")], "tool_use"),
             Turn([ask("b", "run_python", code="import app; print(app.coverage('report.json'))")], "tool_use"), submits()]
    handle, client = analyze(tarragon, turns)
    outcome = handle.result(60)
    assert outcome["status"] == "finished" and [call["effort"] for call in outcome["calls"]] == ["medium"] * 3
    assert all(request["output_config"] == {"effort": "medium"} and request["thinking"] == {"type": "adaptive", "display": "summarized"}
               and request["betas"] == [detailed.FALLBACK_BETA] for request in client.requests)
    assert not any(message["role"] == "system" for request in client.requests for message in request["messages"])
    assert [call["thinking"] for call in outcome["calls"]] == ["Weighing the singlet at 1.32 against the standard.", "", ""]
    assert detailed.latest(tarragon)["calls"][0]["thinking"] == outcome["calls"][0]["thinking"]
    assert not any("Weighing" in line for line in handle.progress()["lines"])
    assert [item["turn"] for item in outcome["submissions"]] == [3] and outcome["submissions"][0]["final"]
    assert detailed.latest(tarragon)["submissions"] == outcome["submissions"]   # kept in the run's record
    text, image = client.requests[0]["messages"][0]["content"]
    assert text == {"type": "text", "text": handle.question} and base64.b64decode(image["source"]["data"]) == picture.read_bytes()


def test_past_the_turn_limit_only_the_report_can_be_submitted_and_no_cost_or_time_stops_a_run(tarragon, report, built):
    report.unowned = [[{"id": "M3", "ppm": 3.79}]]
    code = Turn([ask("a", "run_python", code="print(1)")], "tool_use")
    late = Turn([ask("b", "run_python", code="print(2)")], "tool_use")   # code asked for after the limit: not run
    client = Client([code, late, submits()], then=closes)
    handle = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=client, turns=detailed.LAST_CHANCES + 1)
    outcome = handle.result(60)
    # the tools list stays as offered (a thinking block is bound to it; a shorter list was refused with HTTP 400)
    assert client.requests[1]["tools"] == client.requests[0]["tools"] == client.requests[2]["tools"]
    assert client.requests[1]["messages"][-1]["content"][-1] == {"type": "text", "text": detailed.LAST_TURN}
    refused = client.requests[2]["messages"][-1]["content"][0]
    assert refused["content"] == detailed.ONLY_REPORT and refused["is_error"]
    assert len(client.requests) == 3
    assert outcome["status"] == "stopped" and "; it reached its limit of 4 turns and was asked for its report. Its report is kept." in outcome["message"]
    assert "The run reached its limit of 4 turns: writing the report" in handle.progress()["lines"]
    # the analysis mode has no time or price cap: a costly run goes on measuring
    expensive = Turn([ask("a", "run_python", code="print(1)")], "tool_use", (10_000, 400_000, 0, 0))   # far more than a usual run
    handle, client = analyze(tarragon, [expensive, Turn([ask("b", "run_python", code="print(2)")], "tool_use"), submits()])
    outcome = handle.result(60)
    assert outcome["status"] == "finished" and outcome["dollars"] > 10 and "cap" not in outcome
    assert not any(detailed.LAST_TURN in str(request["messages"][-1]["content"]) for request in client.requests)


def test_a_run_that_ends_without_a_report_is_asked_once_and_keeps_its_own_record(tarragon, report, built):
    words = Turn([block("text", text="The sample holds the ether.")], "end_turn")
    handle, client = analyze(tarragon, [words, words])
    outcome = handle.result(60)
    assert len(client.requests) == 2 and client.requests[1]["tools"] == client.requests[0]["tools"]
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": detailed.NO_REPORT}
    assert outcome["status"] == "finished" and outcome["message"].endswith("It submitted no report.")
    kept, = report.kept   # no report: the run's own fields alone, so its cost and status are on record
    assert set(kept) == {"run"} and kept["run"]["ended"] and outcome["kept"]["record_id"] == detailed.latest(tarragon)["id"]
    assert detailed.latest(tarragon)["report"]["compounds"] == [] and detailed.latest(tarragon)["cost"] is not None


def test_cancelled_the_run_deletes_its_workspace_and_with_the_setting_off_it_fails_at_once(tarragon, report, built):
    controller = AnalysisController(tarragon)
    waiting = Turn([], "end_turn", wait=True)
    client = Client([Turn([ask("a", "run_python", code="print(1)")], "tool_use"), waiting])
    seen = []

    def cancelled():
        if len(client.requests) == 2:
            seen.append(built.folders[0].exists())
            return True
        return False
    said = detailed.run(controller, "key", cancelled=cancelled, client=client)
    assert said["status"] == "cancelled" and waiting.closed.is_set() and seen == [True] and not built.folders[0].exists()
    assert said["record_id"] == detailed.latest(tarragon)["id"] and detailed.latest(tarragon)["status"] == "cancelled"   # the stop keeps its record
    assert said["message"].startswith("The full analysis was cancelled. ") and said["message"].endswith("It submitted no report.")
    # the Analysis works through its code: with the chemist's setting off nothing is built or sent
    client = Client([submits()])
    off = detailed.run(controller, "key", client=client, code=False)
    assert off == {"status": "failed", "message": detailed.CODE_NEEDED, "error": None, "dollars": None, "turns": 0, "seconds": 0.,
                   "record_id": None, "added": [], "refused": [], "compounds": 0, "unexplained": 0}
    assert client.requests == [] and len(built.folders) == 1
    # without a key nothing is sent and nothing is kept
    nothing = detailed.run(controller, "")
    assert nothing["status"] == "failed" and nothing["record_id"] is None and nothing["message"].startswith("No API key is stored")
    assert "No request was answered" in nothing["message"] and len(built.folders) == 1


def test_one_entry_point_runs_keeps_and_says_how_far_it_is(tarragon, report, built):
    heard = []
    client = Client([Turn([ask("a", "run_python", code="print(1)")], "tool_use")], then=closes)
    said = detailed.run(AnalysisController(tarragon), "key", progress=heard.append, client=client)
    record = detailed.latest(tarragon)
    added, = record["added"]   # ethyl acetate, which the example does not list
    # its compounds: ethyl acetate, and the app's own rows the report left out (water, residual methanol, grease)
    assert said == {"status": "finished", "message": record["message"], "error": None, "dollars": pytest.approx(consult.price(1000, 200)),
                    "turns": 2, "seconds": said["seconds"], "record_id": record["id"], "added": [added], "refused": [], "compounds": 4, "unexplained": 0}
    assert tarragon.get("candidate", added)["origin"] == detailed.ORIGIN
    assert heard and heard[-1]["words"].startswith("Turn 2 · ") and heard[-1]["words"].endswith(" · report kept")
    assert "cap" not in report.kept[-1]["run"] and report.kept[-1]["run"]["status"] == "finished"
    assert " of at most " not in heard[-1]["words"]


def test_a_report_with_open_questions_gets_a_second_pass_at_high_effort_whose_report_replaces_it(tarragon, report, built):
    """The analysis at medium effort, then high effort on what its report left open."""
    from reactionnmr import signal_table
    signal = signal_table.table(tarragon, tarragon.list("analysis")[-1]["sample_id"])["spectra"][0]["items"][0]["id"]
    unknown = {"name": "Unknown: an ethyl ester", "fragment": "an OCH2CH3 group on a carbonyl", "signals": [signal], "amount": "0.05",
               "amount_basis": "its OCH2 quartet against the unit", "tried": "ethyl propionate: no CH2 quartet near 2.3", "named_by": None,
               "candidates": [{"smiles": "CCOC(=O)CC", "settles": "the CH2 quartet of a propionate near 2.3"}]}
    assert detailed.open_questions(REPORT) == {"unknowns": [], "sets": []} == detailed.open_questions(None)
    assert detailed.open_questions(dict(REPORT, unknowns=[unknown, dict(unknown, candidates=[])])) == {"unknowns": [unknown], "sets": []}
    client = Client([submits("first", (1000, 200, 0, 0), **dict(REPORT, unknowns=[unknown])), submits("second", (2000, 400, 0, 0))])
    heard = []
    said = detailed.run(AnalysisController(tarragon), "key", client=client, progress=heard.append)
    first, second = client.requests
    assert (first["output_config"], second["output_config"]) == ({"effort": "medium"}, {"effort": "high"})
    assert first["system"][0]["text"] == detailed.method(False, maps=True) and second["system"][0]["text"] == first["system"][0]["text"] + detailed.SECOND_METHOD
    asked = second["messages"][0]["content"]
    asked = asked if isinstance(asked, str) else asked[0]["text"]
    assert "Open questions left by the first pass:" in asked and "CCOC(=O)CC" in asked and asked.startswith("THE SAMPLE. ")
    record = detailed.latest(tarragon)   # the second pass's report is the one shown; cost, time and turns are both passes'
    assert record["report"]["summary"] == SUMMARY and said["record_id"] == record["id"] and said["status"] == "finished" and said["turns"] == 2
    assert said["dollars"] == pytest.approx(consult.price(1000, 200) + consult.price(2000, 400))
    assert "in a second pass on what the first pass of 1 turn left open" in said["message"] and heard[-1]["words"].endswith(" · report kept")
    assert consult.spent()["by_kind"]["detailed analysis"]["dollars"] == pytest.approx(said["dollars"])   # each pass logged once
    # the two passes are two records; the second names the first, so the pair reads as one run and its cost can be summed
    before = next(item for item in tarragon.list(detailed.KIND) if item["id"] != record["id"])
    assert before["first_pass"] is None and record["first_pass"] == {"record_id": before["id"], "dollars": before["dollars"], "seconds": before["seconds"], "turns": 1}
    assert record["dollars"] + record["first_pass"]["dollars"] == pytest.approx(said["dollars"])
    # a second pass that submits nothing leaves the first report standing
    client = Client([submits("first", **dict(REPORT, unknowns=[unknown])), Turn([], "refusal")])
    said = detailed.run(AnalysisController(tarragon), "key", client=client)
    assert said["status"] == "declined" and detailed.latest(tarragon)["report"]["summary"] == SUMMARY


def test_a_second_pass_that_is_answered_nothing_leaves_the_first_pass_s_record_as_the_run_s(tarragon, built):
    from reactionnmr import signal_table
    pytest.importorskip("anthropic")   # a failed request is put in words by the SDK's error classes
    signal = signal_table.table(tarragon, tarragon.list("analysis")[-1]["sample_id"])["spectra"][0]["items"][0]["id"]
    unknown = {"name": "Unknown: an ethyl ester", "fragment": "an OCH2CH3 group on a carbonyl", "signals": [signal], "amount": "0.05",
               "amount_basis": "its OCH2 quartet against the unit", "tried": "ethyl propionate: no CH2 quartet near 2.3", "named_by": None,
               "candidates": [{"smiles": "CCOC(=O)CC", "settles": "the CH2 quartet of a propionate near 2.3"}]}

    class Broken(Client):
        def stream(self, **request):
            if self.requests:
                raise ConnectionError("the line is down")
            return Client.stream(self, **request)

    said = detailed.run(AnalysisController(tarragon), "key", client=Broken([submits("first", (1000, 200, 0, 0), **dict(REPORT, unknowns=[unknown]))]))
    record, = tarragon.list(detailed.KIND)   # the first pass's: the second pass kept none
    assert said["status"] == "failed" and said["message"].startswith("The connection to Anthropic broke off") and said["turns"] == 1
    assert said["record_id"] == record["id"] and record["status"] == "finished" and record["report"]["summary"] == SUMMARY
    assert said["compounds"] == len(record["report"]["compounds"]) > 0 and said["added"] == record["added"]
    assert said["dollars"] == pytest.approx(consult.price(1000, 200)) == pytest.approx(record["cost"])


def test_a_report_saved_while_the_run_goes_on_says_so(tarragon, built, checked, monkeypatch):
    real, stored = analysis_report.keep, []

    def keep(controller, given, listing=None):
        said = real(controller, given, listing)
        stored.append(controller.store.get(detailed.KIND, said["record_id"]))
        return said
    monkeypatch.setattr(analysis_report, "keep", keep)
    region = {"id": "unused 1.315", "kind": "unused", "ppm": [1.304, 1.323], "size": 6112., "share": .001, "text": "1.315"}
    checked.rounds = [[region]]   # the first submission is kept and the run goes on to answer the item
    handle, client = analyze(tarragon, [submits("first"), submits("second")])
    outcome = handle.result(60)
    assert [record["status"] for record in stored] == ["running", "running", "finished"] and len({record["id"] for record in stored}) == 1
    assert [record["message"] for record in stored[:2]] == [detailed.RUNNING] * 2 and stored[0]["report"]["summary"] == SUMMARY
    assert stored[-1]["message"] == outcome["message"] and outcome["message"].endswith(f"about {consult.money(outcome['dollars'])}. Its report is kept.")


def test_a_run_on_a_model_without_prices_counts_its_turns_and_states_no_cost(tarragon, built, monkeypatch):
    monkeypatch.delitem(consult.PRICES, consult.MODEL)
    handle, client = analyze(tarragon, [submits("first")])
    outcome = handle.result(60)
    assert outcome["status"] == "finished" and outcome["dollars"] is None and outcome["message"].endswith(" in 0 min, cost not known. Its report is kept.")
    assert handle.progress()["dollars"] is None and " · cost not known · " in handle.progress()["words"]
    record = detailed.latest(tarragon)
    assert record["dollars"] is None and record["cost"] is None and record["input_tokens"] == 1000


def test_a_batch_offers_the_other_vials_and_a_refusal_a_cut_reply_and_a_failure_say_so(tarragon, report, built):
    assert [tool["name"] for tool in detailed.tools({"batch": ["vial 2"]})] == [
        "run_python", "predict_shifts", "assign", "sibling", "ion_across_vials", "signal_across_vials", "submit_report"]
    assert [tool["name"] for tool in detailed.tools({"batch": []})] == ["run_python", "predict_shifts", "assign", "submit_report"]
    declined = analyze(tarragon, [Turn([], "refusal")])[0].result(60)
    assert declined["status"] == "declined" and declined["message"].endswith("It submitted no report.")
    cut = analyze(tarragon, [Turn([block("text", text="The sample is"), ask("a", "run_python", code="print(1)")], "max_tokens")])[0].result(60)
    assert cut["status"] == "cut off" and cut["requests"] == []   # a cut request is never run
    pytest.importorskip("anthropic")   # a failed request is put in words by the SDK's error classes

    class Broken(Client):
        def stream(self, **request):
            if self.requests:
                raise ConnectionError("the line is down")
            return Client.stream(self, **request)

    handle = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=Broken([Turn([ask("a", "run_python", code="print(1)")], "tool_use")]))
    failed = handle.result(60)
    assert failed["status"] == "failed" and failed["message"].startswith("The connection to Anthropic broke off (ConnectionError: the line is down).")
    assert failed["error"] == "the line is down" and report.kept[-1]["run"]["status"] == "failed"


def test_a_declined_request_continues_on_the_fallback_model_and_the_run_says_so(tarragon, report, built, monkeypatch):
    monkeypatch.setitem(consult_tools.RUN, "predict_shifts", lambda store, data, smiles: "1H: 4.12 (2 H)")
    attempt = lambda kind, model, tokens: SimpleNamespace(type=kind, model=model, input_tokens=tokens[0], output_tokens=tokens[1],   # noqa: E731
                                                          cache_creation_input_tokens=0, cache_read_input_tokens=0)
    # the first model had thought and asked for data before it was stopped; the fallback then asked for a prediction
    handed = [block("thinking", thinking="", signature="s"), ask("a", "run_python", code="print(1)"), block("fallback"),
              block("text", text="Taking over."), ask("b", "predict_shifts", smiles="CCO")]
    declined = Turn(handed, "tool_use", (4000, 500, 0, 0), model="claude-opus-5", iterations=[
        attempt("message", "claude-fable-5-2", (3000, 100)), attempt("fallback_message", "claude-opus-5", (4000, 500))])
    later = submits(usage=(5000, 300, 0, 0))
    later.final.model = "claude-opus-5"   # served by it from then on
    handle, client = analyze(tarragon, [declined, later])
    outcome = handle.result(60)
    echoed = client.requests[1]["messages"][1]["content"]
    assert [item["type"] for item in echoed] == ["fallback", "text", "tool_use"] and echoed[2]["id"] == "b"   # what came before is not sent back
    results = client.requests[1]["messages"][2]["content"]
    assert [item["tool_use_id"] for item in results] == ["b"] and [item["name"] for item in outcome["requests"]] == ["predict_shifts"]   # nor run
    assert outcome["status"] == "finished" and outcome["fallback"] == "claude-opus-5" and report.kept[-1]["run"]["fallback"] == "claude-opus-5"
    assert "; the LLM declined a request on the way and a fallback model wrote what followed" in outcome["message"]
    assert "The LLM declined a request: a fallback model continues the run." in handle.progress()["lines"]
    # each attempt at the prices of the model that ran it: the declined one at Fable's, the others at Opus's
    assert outcome["dollars"] == pytest.approx((3000 * 8 + 100 * 40 + (4000 + 5000) * 5 + (500 + 300) * 25) / 1e6)


def test_a_figure_of_the_code_goes_back_as_an_image_until_the_run_has_shown_its_pictures(tarragon, report, built, monkeypatch):
    plot = "import matplotlib.pyplot as plt\nplt.plot([0, 1], [1, 0])\nplt.savefig('figure.png', dpi=40)\n"
    monkeypatch.setattr(detailed, "MOST_PICTURES", 1)
    handle, client = analyze(tarragon, [Turn([ask("a", "run_python", code=plot)], "tool_use"), Turn([ask("b", "run_python", code=plot)], "tool_use")])
    assert handle.result(120)["status"] == "finished"
    first, second = answered(client.requests[1]), client.requests[2]["messages"][-1]["content"][0]
    assert [part["type"] for part in first["content"]] == ["text", "image"] and first["content"][1]["source"]["media_type"] == "image/png"
    assert isinstance(second["content"], str) and second["content"].endswith("No picture: this run has shown its 1 pictures; print the numbers instead.")


def test_the_tools_read_the_measured_data_of_the_example(tarragon):
    kept = {}
    tool = lambda name, **given: consult_tools.answer(tarragon.path, name, given, consult_tools.MOST_DETAILED, kept)   # noqa: E731
    said, failed = tool("inventory")
    assert not failed and said.splitlines()[0] == "SPECTRA" and "S1: 1H, 400 MHz, methanol, timepoint T1" in said
    # the CHD2OD quintet stands at 3.310 on the stored axis, its table shift: processing referenced on it, nothing is added
    assert "65536 points (0.11 Hz a point)" in said and "referenced on residual methanol (+0.000 ppm 1H)" in said
    assert "S3: HMBC" in said and said.splitlines()[-2:] == ["LC-MS RUNS", "none"]
    assert len(kept) == 1   # the experiment's packet is built once a run
    said, failed = tool("read_trace", spectrum="S1", low_ppm=6.2, high_ppm=6.26, residual=False)
    values = [float(value) for value in said.splitlines()[-1].split()]
    assert not failed and len(values) == 210 and "210 points 0.00029 ppm apart (0.11 Hz)" in said and max(values) > 300
    wide, _ = tool("read_trace", spectrum="S1", low_ppm=0.5, high_ppm=9., residual=True)
    assert "what is left after the medium was subtracted" in wide and "Each value below is the largest of 50 neighboring points" in wide
    assert len(wide.splitlines()[-1].split()) <= consult_tools.MOST_POINTS
    assert tool("read_trace", spectrum="S2", low_ppm=1, high_ppm=2, residual=False) == ("read_trace failed: S2 is a map: read it with read_map.", True)
    assert tool("read_trace", spectrum="S1", low_ppm=20, high_ppm=30, residual=False)[0].startswith("read_trace failed: S1 has no points between 20 and 30")
    said, failed = tool("integrate", spectrum="S1", windows=[{"low_ppm": 6.2, "high_ppm": 6.28}, {"low_ppm": 3.6, "high_ppm": 3.9}], baseline="flat")
    ratio = float(said.splitlines()[2].split(": ")[1].split()[0])
    assert not failed and "one straight line through the two quietest stretches" in said and 5 < ratio < 8 and "H)" in said
    said, failed = tool("fit_lines", spectrum="S1", low_ppm=6.2, high_ppm=6.28)
    assert not failed and "Lorentzian lines fitted" in said and "Spacings between neighbors, Hz:" in said
    said, failed = tool("list_peaks", spectrum="S1", low_ppm=6., high_ppm=6.6)
    assert not failed and "6.340 (3.8) -> C2" in said and "6.331 (dd, J = 8.8, 2.0;" in said
    assert "7.16 / 129.6 (+) -> C2" in tool("list_peaks", spectrum="S2", low_ppm=6., high_ppm=8.)[0]
    said, failed = tool("read_map", spectrum="S2", f2_low_ppm=6., f2_high_ppm=8., f1_low_ppm=90, f1_high_ppm=140)
    assert not failed and said.splitlines()[1].startswith("7.159 / 129.63: ") and " +, " in said.splitlines()[1] and said.splitlines()[1].endswith(" above its surroundings")
    assert "a ridge or the foot of a taller peak)" in said and len(said.splitlines()) == 1 + consult_tools.MOST_MAXIMA
    assert tool("read_map", spectrum="S1", f2_low_ppm=6, f2_high_ppm=8, f1_low_ppm=90, f1_high_ppm=140)[1]
    assert tool("subtracted", spectrum="S1")[0].startswith("S1 1H: shifts as stored (the app found no reference offset)")
    same, failed = tool("difference", spectrum="S1", minus="S1", scale=1., shift_ppm=0., low_ppm=6.2, high_ppm=6.26)
    assert not failed and set(same.splitlines()[-1].split()) <= {"0.0", "-0.0"}   # a spectrum less itself leaves nothing
    said, failed = tool("amounts")
    assert not failed and said.startswith("T1 (Crude), from S1 (the largest compound = 1") and "  C2: 1.00" in said
    assert "DMC" not in said and "Batch6" not in said   # neither a compound's name nor a file's leaves with the amounts
    assert "Methyl: 3.82 / 55.2 ppm (s; 3 H)" in tool("open_fragments")[0]
    assert tool("explain_mass", neutral_mass=272.1) == ("No sum of the flask's units gives 272.1 within 0.3.", False)
    assert tool("sibling", vial="B", tool="inventory", arguments={}) == (
        "sibling failed: This experiment is not one of a batch: there is no sibling vial to read.", True)
    assert consult_tools.describe("read_map", {"spectrum": "S2", "f2_low_ppm": 6, "f2_high_ppm": 8, "f1_low_ppm": 90, "f1_high_ppm": 140}) == (
        "Reading the map S2 at 8 to 6 by 140 to 90 ppm")
    assert consult_tools.describe("read_trace", '{"spectrum": "S') == "Asking for read_trace"


def test_a_sibling_vial_of_a_batch_is_read_with_the_same_tools(tmp_path):
    here, other, empty = (tmp_path / name for name in ("first.rnmr", "second.rnmr", "third.rnmr"))
    unpack_example(here, "tarragon")
    unpack_example(other, "tarragon")   # the same fraction again
    (tmp_path / "batch.json").write_text(json.dumps({"reactions": [
        {"name": "first", "experiment": str(here), "state": "done"}, {"name": "second", "experiment": str(other), "state": "done"},
        {"name": "third", "experiment": str(empty), "state": "waiting"}]}), encoding="utf-8")
    said, failed = consult_tools.answer(here, "sibling", {"vial": "second", "tool": "inventory", "arguments": {}}, consult_tools.MOST_DETAILED)
    assert not failed and said.startswith("In second (its own labels S1, T1, C1 ...):\nSPECTRA\nS1: 1H, 400 MHz, methanol")
    said, failed = consult_tools.answer(here, "sibling", {"vial": "third", "tool": "inventory", "arguments": {}})
    assert failed and "No sibling vial third; the others of this screen are second." in said and not empty.exists()   # never made by asking
    assert consult_tools.answer(here, "sibling", {"vial": "second", "tool": "sibling", "arguments": {}})[1]
    with Store(here) as store:
        assert ("Other samples of this batch (fractions, washes, duplicates, control vials) whose data the sibling tool reads: second"
                in consult_tools.inventory(store, consult.packet(store)))
        # the sheet says this reaction's open signals and ions beside the other reactions of the batch
        from reactionnmr import sheet
        sample = (store.list("analysis") or [{}])[-1].get("sample_id")
        packet = consult.packet(store)
        across = sheet._across(store, packet, sheet.data(store, sample, packet))
        assert across[0].startswith("The batch: 1 other reaction, each with its starting materials: second: ")
        assert all(line.startswith(("  1H ", "  m/z ")) and line.endswith(("in none of the others", "in every other reaction")) for line in across[1:])
    with Store(other) as store:   # outside a batch folder nothing is said
        pass
    alone = tmp_path / "alone" / "one.rnmr"
    unpack_example(alone, "tarragon")
    with Store(alone) as store:
        from reactionnmr import sheet
        packet = consult.packet(store)
        assert sheet._across(store, packet, {"groups": [], "table": None}) == []


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """A made-up experiment with 1H, 13C, HSQC, HMBC, COSY and an LC-MS run with its diode array."""
    from PySide6.QtWidgets import QApplication

    from made_up_samples import big_experiment
    app = QApplication.instance() or QApplication([])   # the session that reads the files in needs one
    path = big_experiment(tmp_path_factory.mktemp("made-up"))
    assert app is not None
    return path


def test_the_tools_read_every_kind_of_data_of_a_made_up_experiment(made_up):
    kept = {}
    tool = lambda name, **given: consult_tools.answer(made_up, name, given, consult_tools.MOST_DETAILED, kept)   # noqa: E731
    said, failed = tool("inventory")
    assert not failed
    labels = {line.split(": ")[1].split(",")[0]: line.split(":")[0] for line in said.splitlines() if line[:1] == "S" and ": " in line[:5]}
    assert {"1H", "13C", "HSQC", "HMBC", "COSY"} <= set(labels), said
    run_line = next(line for line in said.splitlines() if line.startswith("T"))
    assert "MS + m/z" in run_line and "diode array" in run_line and "the MS detector reads" in run_line
    timepoint = run_line.split(" ")[0]
    carbon, failed = tool("read_trace", spectrum=labels["13C"], low_ppm=3., high_ppm=4.6, residual=False)
    assert not failed and "the tallest is" in carbon and " at 3.8" in carbon
    said, failed = tool("read_map", spectrum=labels["HSQC"], f2_low_ppm=3., f2_high_ppm=4.5, f1_low_ppm=40, f1_high_ppm=60)
    assert not failed and said.splitlines()[1].startswith("3.825 / 51.87: ")   # the made-up cross-peak at 3.8 / 52.0, moved with the tube by its 1H spectrum's reference (+0.026)
    assert not tool("read_map", spectrum=labels["COSY"], f2_low_ppm=0, f2_high_ppm=10, f1_low_ppm=0, f1_high_ppm=10)[1]
    assert not tool("map_partners", spectrum=labels["1H"], ppm=3.8)[1]
    components, failed = tool("list_components", timepoint=timepoint)
    assert not failed and "components (one per compound the run shows" in components and "1.20 min" in components
    said, failed = tool("mass_spectrum", timepoint=timepoint, retention_time_min=1.2, polarity="+", half_width_min=.03)
    assert not failed and "heights with the tallest = 100" in said and "150.0 (100)" in said.splitlines()[-1]
    said, failed = tool("extract_ion_trace", timepoint=timepoint, mz=150., polarity="+")
    assert not failed and "1.2" in said
    said, failed = tool("uv_spectrum", timepoint=timepoint, retention_time_min=1.2, half_width_min=.03)
    assert not failed and said.splitlines()[1].startswith("Maxima: ") and said.splitlines()[2].startswith("nm (absorbance): ")
    said, failed = tool("uv_trace", timepoint=timepoint, wavelength_nm=254)
    assert not failed and "at 254 nm" in said and len(said.splitlines()) >= 9 and "% of the peak area" in said   # the run's eight compounds
    assert not tool("component_spectrum", timepoint=timepoint, retention_time_min=1.2)[1]
    assert tool("mass_spectrum", timepoint="T9", retention_time_min=1.2, polarity="+", half_width_min=.03)[1]
    # what the analysts computed with scripts: areas of an ion's peaks, a pattern against a formula, differences, couplings
    said, failed = tool("extract_ion_trace", timepoint=timepoint, mz=150., polarity="+")
    assert not failed and re.search(r"1\.2\d min \(S/N \d+, area [\d.e+]+\)", said)
    said, failed = tool("isotope_pattern", timepoint=timepoint, retention_time_min=1.2, polarity="+", mz=150., formula="C8H8NO2")
    assert not failed and "heights with M = 100: M+1 " in said and "carbons at 1.08 each" in said
    assert "Expected for C8H8NO2: M+1 9.2, M+2 0.8, M+3 0.0, M+4 0.0. Largest difference: M+" in said
    assert "Expected" not in tool("isotope_pattern", timepoint=timepoint, retention_time_min=1.2, polarity="+", mz=150., formula="")[0]
    said, failed = tool("isotope_pattern", timepoint=timepoint, retention_time_min=1.2, polarity="+", mz=150., formula="C8H8Xx")
    assert failed and "No isotope abundances are tabulated for Xx" in said
    assert consult_tools._pattern({"C": 16, "H": 12, "Cl": 2, "N": 1, "O": 1})[2] == pytest.approx(65.6, abs=.5)   # two chlorines
    said, failed = tool("mass_differences", timepoint=timepoint)
    assert not failed and said.startswith("Differences between the neutral masses of the 8 components") and " = 20.0" in said
    said, failed = tool("uv_trace", timepoint=timepoint, wavelength_nm=254, calibrant_min=1.2, calibrant_amount=.5)
    assert not failed and "Amounts: area times 0.5 over the area of the peak at 1.2" in said and said.splitlines()[1].endswith(", amount 0.5")
    assert tool("uv_trace", timepoint=timepoint, wavelength_nm=254, calibrant_min=9.9, calibrant_amount=.5)[1]   # no peak there
    said, failed = tool("find_coupling", spectrum=labels["1H"], hz=7., tolerance_hz=.5)
    assert not failed and "with a coupling of 7.0 Hz (within 0.5), by the app's line fitting: " in said and "Pairs of picked lines" in said
    assert tool("find_coupling", spectrum=labels["HSQC"], hz=7., tolerance_hz=.5)[1]
    assert tool("ion_across_vials", mz=150., polarity="+") == (
        "ion_across_vials failed: This experiment is not one of a batch: there is no sibling vial to compare with.", True)
    # gaps an emulated run named. Where compounds co-elute, the mass spectrum and the isotope pattern can be had without
    # the background taken off; a signal on a slope or beside a solvent line has an "ends" and a residual integral; and
    # a fitted line's area is in integrate's unit, so lines of different windows can be compared
    said, failed = tool("mass_spectrum", timepoint=timepoint, retention_time_min=1.2, polarity="+", half_width_min=.03, background=False)
    assert not failed and "no background taken" in said and "150.0 (100)" in said.splitlines()[-1]
    assert "no background taken" in tool("isotope_pattern", timepoint=timepoint, retention_time_min=1.2, polarity="+", mz=150., formula="", background=False)[0]
    windows = [{"low_ppm": 3.7, "high_ppm": 3.9}]
    whole, failed = tool("integrate", spectrum=labels["1H"], windows=windows, baseline="local")
    assert not failed, whole
    area = float(re.search(r"The first window's area is ([\d.]+) in units of the noise times Hz", whole).group(1))
    left, failed = tool("integrate", spectrum=labels["1H"], windows=windows, baseline="ends", residual=True)
    assert not failed and "what is left after the medium was subtracted" in left and "through each window's own two ends" in left
    assert tool("integrate", spectrum=labels["1H"], windows=windows, baseline="sloped")[1]
    fitted, failed = tool("fit_lines", spectrum=labels["1H"], low_ppm=3.7, high_ppm=3.9)
    assert not failed and "areas in units of that noise times Hz" in fitted
    # the made-up line is a Gaussian: Lorentzian lines fitted to it hold more than its integral (their feet reach
    # further), and less than the Lorentzian of its height and width, which holds 1.48 times as much
    assert area < sum(float(value) for value in re.findall(r", area ([\d.]+)", fitted)) < 1.48 * area
    # amounts against the standard, the division by hydrogens done by the tool: the same window as 3 H and as 6 H
    line = {"low_ppm": 3.7, "high_ppm": 3.9}
    said, failed = tool("amount", spectrum=labels["1H"], standard=dict(line, hydrogens=3), baseline="local",
                        windows=[dict(line, hydrogens=3), dict(line, hydrogens=6)])
    assert not failed and "mol per mol of the standard, its window 3.9000 to 3.7000 ppm taken as 3 H" in said, said
    assert "3.9000 to 3.7000 ppm as 3 H: 1.0000 ± " in said and "3.9000 to 3.7000 ppm as 6 H: 0.5000 ± " in said
    assert "If these windows are one compound: 0.500 to 1.000, median 0.750." in said
    assert tool("amount", spectrum=labels["1H"], standard=dict(line, hydrogens=0), baseline="local", windows=[])[1]   # a window holds hydrogens


def test_a_structure_that_leaves_its_stereo_open_is_predicted_in_each_form(monkeypatch):
    def predict(smiles, solvent):   # as the app's predictor answers: it builds a geometry and will not guess a double bond's stereo
        text = smiles[0]
        if text == "[Na+]":
            return {"predicted": {}, "failed": {text: "no trained element token for Na"}}
        if "C=C" in text and "/" not in text:
            return {"predicted": {}, "failed": {text: "Specify stereochemistry before geometry prediction."}}
        return {"predicted": {text: {"source": {"bundle": {"resonances": {"1H": [{"shift_ppm": 5.1 if "/C=C(/" in text else 5.3}], "13C": []}}}}}, "failed": {}}

    monkeypatch.setattr(consult, "_predictor", lambda: predict)
    data = {"spectra": [{"solvent": "CDCl3"}]}
    assert consult_tools.predict_shifts(None, data, "CCO").startswith("1H (")   # nothing open: as before
    said = consult_tools.predict_shifts(None, data, "CC(=O)C=C(C)N(C)C")   # an enaminone written without E or Z
    assert said.startswith("The structure leaves its stereo open (a double bond without E or Z, or a centre); the predictor needs it, so each form is predicted:")
    assert said.count("N(C)C:") == 2 and ": 5.10" in said and ": 5.30" in said and "/C=C(" in said
    assert consult_tools.predict_shifts(None, data, "[Na+]") == "The predictor could not predict [Na+]: no trained element token for Na"


def test_one_ion_and_one_signal_are_read_across_every_vial_of_a_screen_in_one_call(made_up, tmp_path):
    import shutil
    here, other = tmp_path / "first.rnmr", tmp_path / "second.rnmr"
    shutil.copytree(made_up, here)
    shutil.copytree(made_up, other)
    (tmp_path / "batch.json").write_text(json.dumps({"reactions": [
        {"name": "first", "experiment": str(here), "state": "done"}, {"name": "second", "experiment": str(other), "state": "done"},
        {"name": "third", "experiment": str(tmp_path / "third.rnmr"), "state": "waiting"}]}), encoding="utf-8")
    kept = {}
    said, failed = consult_tools.answer(here, "ion_across_vials", {"mz": 150., "polarity": "+"}, consult_tools.MOST_DETAILED, kept)
    assert not failed, said
    first, second = said.splitlines()[1:]
    assert first.startswith("this vial: ") and " 1.22 min (S/N " in first and second == first.replace("this vial", "second") and "area " in first   # the same run twice
    said, failed = consult_tools.answer(here, "ion_across_vials", {"mz": 999., "polarity": "+"}, consult_tools.MOST_DETAILED, kept)
    assert not failed and said.splitlines()[1] == "this vial: no peak above S/N 5"   # single counts here and there are no peak
    window = {"low_ppm": 3.7, "high_ppm": 3.9, "reference_low_ppm": 3.7, "reference_high_ppm": 3.9}
    said, failed = consult_tools.answer(here, "signal_across_vials", window, consult_tools.MOST_DETAILED, kept)
    assert not failed and said.startswith("The 1H integral of 3.900 to 3.700 ppm over that of the reference window 3.900 to 3.700 ppm"), said
    first, second = said.splitlines()[1:]   # a window against itself is 1, and the copy stands where this vial does
    assert first.startswith("this vial: 1.0000 of the reference window (its line at 3.74") and "+0.0000 from this vial's" in first   # the example's own ¹H
    assert second == "second" + first[len("this vial"):]
    said, failed = consult_tools.answer(here, "signal_across_vials", dict(window, reference_low_ppm=11., reference_high_ppm=11.5),
                                        consult_tools.MOST_DETAILED, kept)
    assert failed and "to align on" in said


def test_a_structure_listed_under_the_modes_earlier_name_is_read_as_the_same_origin():
    from reactionnmr import composition
    from reactionnmr.ui.workbench import session as window_session
    before = {"smiles": "CCO", "origin": "suggested by the detailed analysis"}
    assert before["origin"] in detailed.ORIGINS and detailed.ORIGIN == "suggested by the Analysis" and evidence.origin(before) == "consultation"
    assert evidence.ORIGIN_RANK["consultation"] > evidence.ORIGIN_RANK["rules"]   # ranked as a consultation's proposal, below the rules
    assert set(detailed.ORIGINS) <= set(window_session.ORIGINS) and {composition.ORIGIN_WORDS[origin] for origin in detailed.ORIGINS} == {"full analysis"}


def test_a_structure_is_assigned_against_the_analyzed_timepoint_not_the_first_listed():
    samples = {"e1": {"sample_id": "earlier"}, "e2": {"sample_id": "analyzed"}, "e3": {}}   # e3 predates sample ids: the analyzed one's
    store = SimpleNamespace(list=lambda kind: [{"sample_id": "analyzed"}] if kind == "analysis" else [],
                            get=lambda kind, record_id: samples[record_id])
    data = {"spectra": [{"label": "S1", "timepoint": "T1 (reaction)", "experiment_id": "e1"},
                        {"label": "S2", "timepoint": "T2 (reaction)", "experiment_id": "e2"},
                        {"label": "S3", "timepoint": "T2 (reaction)", "experiment_id": "e3"}]}
    assert [item["label"] for item in consult_tools._analyzed_spectra(store, data)] == ["S2", "S3"]


def test_the_cost_is_said_before_the_run():
    cost = detailed.estimate()   # information, not a limit (no time or price cap)
    assert cost["words"] == "about $5.00–6.00" and cost["basis"].startswith(detailed.MEASURED) and "cap" not in cost["basis"]
    # a data tool checks its own input: with every tool strict, the first live requests were rejected (too many strict tools)
    assert not any(tool.get("strict") for tool in consult_tools.DETAILED_TOOLS)
    assert all(tool["strict"] for tool in consult_tools.TOOLS)   # the one look's five stay as they were


def test_the_apps_check_beside_a_compound_says_the_comparisons_state_in_the_one_table_of_words():
    from reactionnmr import result_text
    assert detailed.SUPPORTED == ("found", "tentative", "lcms") and set(detailed.SUPPORTED) <= set(result_text.WORDS)
    assert detailed.check_line("found") == f"{result_text.WORDS['found']} by the app's check"
    assert detailed.check_line("not_checked") == detailed.check_line("") == detailed.NOT_COMPARED
    assert detailed.check_line("not_found") == f"{detailed.NOT_CONFIRMED} ({result_text.WORDS['not_found']})"
    # the state decides, not the word: a compound whose every signal is shared may carry the word of a supported one
    assert detailed.check_line("apart") == f"{detailed.NOT_CONFIRMED} ({result_text.WORDS['apart']})"
    assert all(detailed.check_line(state).endswith("by the app's check") == (state in detailed.SUPPORTED)
               for state in result_text.WORDS if state != "not_checked")


def test_a_multiplet_is_fitted_with_each_number_of_couplings_in_one_bounded_call(made_up, monkeypatch):
    monkeypatch.setattr(consult_tools, "FIT_SECONDS", 2.)
    kept = {}
    tool = lambda **given: consult_tools.answer(made_up, "fit_multiplet", given, consult_tools.MOST_DETAILED, kept)   # noqa: E731
    label = [line.split(":")[0] for line in consult_tools.answer(made_up, "inventory", {}, consult_tools.MOST_DETAILED, kept)[0].splitlines()
             if ": 1H," in line][-1]   # the made-up spectrum, listed after the example's own
    said, failed = tool(spectrum=label, low_ppm=3.7, high_ppm=3.9, multiplets=1, fewest_couplings=0, most_couplings=2)
    assert not failed, said
    lines = said.splitlines()
    assert lines[0].startswith(f"{label} 1H, 3.9000 to 3.7000 ppm (") and "Read the number of couplings (the vicinal neighbours) from where the rms" in lines[0]
    assert [line.split(":")[0] for line in lines[1:4]] == ["0 couplings", "1 couplings", "2 couplings"]
    assert " 3.80" in lines[1] or " 3.79" in lines[1] and "a singlet, area " in lines[1]   # the made-up line at 3.8 ppm
    assert lines[-1].startswith("Least rms: ") and lines[-1].endswith(" s.")
    two, failed = tool(spectrum=label, low_ppm=3.7, high_ppm=3.9, multiplets=2, fewest_couplings=0, most_couplings=1)
    assert not failed and two.splitlines()[1].startswith("1 + 1 couplings: rms ") and " | A " in two and " | B " in two   # two multiplets: a coupling each at least
    assert tool(spectrum=label, low_ppm=1., high_ppm=4., multiplets=1, fewest_couplings=0, most_couplings=2)[1]   # too wide for one multiplet
    assert tool(spectrum=label, low_ppm=3.7, high_ppm=3.9, multiplets=3, fewest_couplings=0, most_couplings=2)[1]
    assert consult_tools.describe("fit_multiplet", {"spectrum": "S1", "low_ppm": 2.47, "high_ppm": 2.61, "multiplets": 2, "fewest_couplings": 3,
                                                    "most_couplings": 4}) == "Fitting the multiplet of S1 at 2.61 to 2.47 ppm with 3 to 4 couplings"


def test_a_window_is_counted_against_what_the_listed_compounds_predict_and_bounded_for_what_it_could_hide(tarragon, made_up):
    from reactionnmr import tubes
    path = tarragon.path
    tube = next(tube for tube in tubes.current(tarragon)["tubes"] if tube.get("measured"))
    row = next(row for row in tube["measured"]["rows"] if row.get("amount") and any(signal.get("observed_ppm") for signal in row["signals"]))
    signal = next(signal for signal in row["signals"] if signal.get("observed_ppm"))
    packet = consult.packet(tarragon)
    label = next(item["label"] for item in packet["listed"] if item["id"] == row["id"])
    spectrum = next(item["label"] for item in packet["spectra"] if item["isotopes"] == ["1H"])
    at = signal["observed_ppm"]
    said = consult_tools.hydrogens_in_window(tarragon, packet, spectrum, at - .04, at + .04)
    assert said.startswith(f"{spectrum} 1H, {at + .04:.4f} to {at - .04:.4f} ppm, in hydrogens with one H of C") and " H measured over a straight line" in said
    assert f"{label} {signal['hydrogens']:g} H × {row['amount']:.3g} = " in said and "Measured less predicted: " in said
    empty = consult_tools.hydrogens_in_window(tarragon, packet, spectrum, 11.2, 11.6)   # nothing is predicted there, and nothing stands there
    assert "Predicted here by the listed compounds the app measured an amount for: none." in empty
    bound = consult_tools.upper_bound(tarragon, packet, spectrum, 11.2, 11.6)
    assert "no line stands 5 times the noise above the window's level" in bound and "(from its tallest point, or three times the noise)" in bound
    assert "Upper bound for a compound that would show a singlet of n hydrogens in this window: " in bound and "What the noise alone hides: " in bound
    seen = consult_tools.upper_bound(tarragon, packet, spectrum, at - .04, at + .04)
    assert f"the tallest line stands at {at:.2f}"[:-1] in seen and "(from the tallest line, were it that singlet)" in seen
    # where the app measured no amounts there is no unit to count in: the tool says which tools take a unit of the model's choice
    kept = {}
    made_label = [line.split(":")[0] for line in consult_tools.answer(made_up, "inventory", {}, consult_tools.MOST_DETAILED, kept)[0].splitlines()
                  if ": 1H," in line][-1]   # the made-up spectrum, listed after the example's own
    said, failed = consult_tools.answer(made_up, "hydrogens_in_window", {"spectrum": made_label, "low_ppm": 3.7, "high_ppm": 3.9}, consult_tools.MOST_DETAILED, kept)
    assert failed and "use integrate or amount" in said and str(path) not in said
    assert {"fit_multiplet", "hydrogens_in_window", "upper_bound"} <= {item["name"] for item in consult_tools.DETAILED_TOOLS}


def test_a_view_draws_a_window_and_picks_and_fits_it_again(made_up):
    kept = {}
    labels = {line.split(": ")[1].split(",")[0]: line.split(":")[0]
              for line in consult_tools.answer(made_up, "inventory", {}, consult_tools.MOST_DETAILED, kept)[0].splitlines() if line[:1] == "S" and ": " in line[:5]}
    said, failed = consult_tools.answer(made_up, "view", {"spectrum": labels["1H"], "low_ppm": 3.5, "high_ppm": 4.1, "scale": 5}, consult_tools.MOST_DETAILED, kept)
    picture = consult_tools.take_picture()
    assert not failed and said.startswith(f"A picture of {labels['1H']} 1H, 4.100 to 3.500 ppm, follows (tallest point ") and "vertical scale times 5" in said
    assert picture[:8] == b"\x89PNG\r\n\x1a\n" and len(picture) > 2000 and consult_tools.take_picture() is None   # handed on once
    said, failed = consult_tools.answer(made_up, "view", {"spectrum": labels["HSQC"], "low_ppm": 3., "high_ppm": 4.5, "f1_low_ppm": 40, "f1_high_ppm": 60},
                                        consult_tools.MOST_DETAILED, kept)
    assert not failed and "contours with the app's" in said and consult_tools.take_picture()[:4] == b"\x89PNG"
    said, failed = consult_tools.answer(made_up, "view", {"spectrum": labels["HSQC"], "low_ppm": 3., "high_ppm": 4.5}, consult_tools.MOST_DETAILED, kept)
    assert failed and "give f1_low_ppm and f1_high_ppm" in said and consult_tools.take_picture() is None
    picked, failed = consult_tools.answer(made_up, "pick_window", {"spectrum": labels["1H"], "low_ppm": 3.5, "high_ppm": 4.1, "snr": 10}, consult_tools.MOST_DETAILED, kept)
    assert not failed and "picked again here: " in picked and "3.79" in picked or "3.80" in picked
    refit, failed = consult_tools.answer(made_up, "fit_lines", {"spectrum": labels["1H"], "low_ppm": 3.5, "high_ppm": 4.1, "snr": 30}, consult_tools.MOST_DETAILED, kept)
    assert not failed and "Lorentzian lines fitted" in refit


def test_the_lookup_tool_hands_the_signals_to_the_first_analysiss_lookup(tarragon, monkeypatch):
    from reactionnmr import signal_table
    asked = []
    hit = {"name": "nitrobenzene", "smiles": "O=[N+]([O-])c1ccccc1", "source": "shift index", "score": .081, "agrees": {"shifts": "3 of 3", "pattern": None, "ratio": True}}

    def lookup(ppms, multiplicities, hydrogens, solvent, snr=None):
        asked.append((ppms, multiplicities, hydrogens, solvent, snr))
        return [hit] if len(ppms) == 3 else []

    monkeypatch.setattr(signal_table, "lookup", lookup)
    packet = consult.packet(tarragon)
    signals = [{"ppm": 7.549, "multiplicity": "t", "hydrogens": 2}, {"ppm": 7.699, "multiplicity": "t", "hydrogens": 1}, {"ppm": 8.232, "multiplicity": "d", "hydrogens": 2}]
    answer = consult_tools.lookup_signals(tarragon, packet, signals).splitlines()
    assert asked[-1] == ([7.549, 7.699, 8.232], ["t", "t", "d"], [2, 1, 2], "methanol", None)   # the example is in methanol-d4
    assert answer[0].startswith("Lookup of 7.549 (t, 2 H), 7.699 (t, 1 H), 8.232 (d, 2 H) as one compound in methanol: 1 hit, the best first.")
    assert "it is the weaker of the two" in answer[0] and "never a result" in answer[0]
    assert answer[1] == "nitrobenzene (O=[N+]([O-])c1ccccc1): shift index, score 0.081 (lower is closer); shifts 3 of 3, pattern not checked, ratio agrees"
    lone = consult_tools.lookup_signals(tarragon, packet, [{"ppm": 2.164, "multiplicity": "s"}], snr=1488)
    assert asked[-1] == ([2.164], ["s"], [None], "methanol", 1488.) and lone.splitlines()[-1].startswith("Nothing fits: ")
    assert consult_tools.lookup_signals(tarragon, packet, signals, snr=50) and asked[-1][-1] is None   # snr is a lone line's


def test_a_candidate_is_checked_against_everything_in_one_table(tarragon, monkeypatch):
    packet = consult.packet(tarragon)
    first = packet["listed"][0]
    monkeypatch.setattr(consult_tools, "predict_shifts", lambda store, data, smiles: "1H (methanol): 6.90 (2 H), 3.79 (3 H)\n13C: 159.0, 114.2")
    said = consult_tools.check_candidate(tarragon, packet, first["label"].lower()).splitlines()
    assert said[0] == f"{first['label']} {first['smiles']}: everything the data say of it, in one table"
    assert said[1].startswith(f"The app's word: {first['word'] or 'not compared'}")
    assert "Predicted: 1H (methanol): 6.90 (2 H), 3.79 (3 H) | 13C: 159.0, 114.2" in said
    near = next(line for line in said if line.startswith("Each predicted 1H shift and the nearest measured signal: "))
    assert near.count(";") == 1 and near.split(": ", 1)[1].startswith("6.90: ") and "; 3.79: " in near
    other = consult_tools.check_candidate(tarragon, packet, "CCO")
    assert other.startswith("CCO: everything the data say of it, in one table") and "The app's word" not in other
    said, failed = consult_tools.answer(tarragon.path, "check_candidate", {"compound": "not a structure"}, consult_tools.MOST_DETAILED)
    assert failed and "Give a listed compound's label (C3) or one complete SMILES." in said


class Held:
    """A store's reads over plain lists, for what only reads."""

    def __init__(self, **kinds):
        self.kinds = kinds

    def list(self, kind, **_filters):
        return list(self.kinds.get(kind.replace("-", "_"), []))


def judged():
    """Six listed compounds and an Analysis that set the first to 1, measured two, ruled one out and left one alone."""
    candidates = [{"id": "std", "name": "Candidate 16", "smiles": "Cc1cc(C)cc(C)c1"},
                  {"id": "sm", "name": "Starting material", "smiles": "CC(=O)c1ccccc1"},
                  {"id": "cis", "name": "Product, cis", "smiles": "C[C@H]1CC[C@@H](O)CC1"},
                  {"id": "trans", "name": "Product, trans", "smiles": "C[C@H]1CC[C@H](O)CC1"},
                  {"id": "gas", "name": "Candidate 1", "smiles": "CCC"}, {"id": "other", "name": "Benzene", "smiles": "c1ccccc1"}]

    def compound(name, smiles, amount, basis, confidence, role="intended product", **more):
        return dict({"name": name, "smiles": detailed._canonical(smiles), "amount": amount, "amount_basis": basis, "confidence": confidence,
                     "reason": f"why {name}", "role": role}, **more)

    report = {"summary": "About 73 % has reacted. More follows.\n\nSecond paragraph.",
              "compounds": [compound("Mesitylene (used here as the amount reference)", "Cc1cc(C)cc(C)c1", "1.00", "set to 1 (aryl 3H)", "certain",
                                     detailed.MEDIUM_ROLE),
                            compound("Acetophenone (starting material)", "CC(=O)c1ccccc1", "0.30 to 0.34",
                                     "mol per mol mesitylene", "certain"),
                            compound("4-Methylcyclohexanol (cis and trans not told apart)", "CC1CCC(O)CC1", "0.3 to 0.5",
                                     "mol per mol mesitylene", "probable", set="the two alcohols", set_amount="0.78 to 0.82")],
              "verdicts": {"C5": {"candidate_id": "gas", "name": "Candidate 1", "verdict": "absent", "basis": "no triplet at 0.90"},
                           "C6": {"candidate_id": "other", "name": "Benzene", "verdict": "not examined", "basis": "not looked for"}},
              "ledger": [{"ppm": "6.7800", "state": "explained", "note": "recorded by the run"},
                         {"ppm": "7.3531", "state": "unexplained", "note": "a sharp singlet, perhaps benzene"}]}
    return Held(candidate=candidates, detailed_analysis=[{"id": "run", "created_at": "2026-11-25T22:48:05", "report": report}])


def test_an_amount_is_read_from_how_its_text_starts():
    assert detailed.amount_range("0.30 to 0.34") == (.30, .34) and detailed.amount_range("81") == (81., 81.)
    assert detailed.amount_range("0.04 (0.027 + 0.012)") == (.04, .04) and detailed.amount_range("36 dissolved; 0.3 as separate phase") == (36., 36.)
    assert detailed.amount_range("about 0.25") == (.25, .25) and detailed.amount_range("0.2–0.3") == (.2, .3)
    assert detailed.amount_range("below 0.01") is None and detailed.amount_range("") is None and detailed.amount_range(None) is None
    # hydrogens are no moles: a live run gave a set's sum as hydrogens of its CH3, and the tile read it as a mole ratio
    assert detailed.amount_range("7.7 to 8.8 H of the CH3 per unit") is None and detailed.amount_range("0.026 H") is None
    assert detailed.amount_range("0.5 Hz apart") == (.5, .5)


def test_the_analysis_s_reading_gives_each_listed_compound_its_word_and_amount():
    """Rows defer to the Analysis."""
    assert detailed.reading(Held()) is None
    told = detailed.reading(judged())
    by = told["by"]
    assert told["reference"] == "std" and told["summary"].startswith("About 73 %") and set(by) == {"std", "sm", "cis", "trans", "gas"}
    assert told["unlisted"] == []          # every compound it recorded is a listed structure
    wet = judged()                         # a solvent it recorded is never listed (``keep``): named for the flask's medium line
    wet.kinds["detailed_analysis"][0]["report"]["compounds"].append(
        {"name": "Tetrahydrofuran (reaction solvent)", "smiles": "C1CCOC1", "amount": "3.4", "amount_basis": "mol per mol mesitylene",
         "confidence": "certain", "reason": "", "role": detailed.MEDIUM_ROLE})
    assert detailed.reading(wet)["unlisted"] == [{"name": "Tetrahydrofuran", "amount": (3.4, 3.4), "text": "3.4"}]
    assert (by["std"]["word"], by["std"]["name"], by["std"]["amount"], by["std"]["medium"]) == ("Found", "Mesitylene", (1., 1.), True)
    assert (by["sm"]["word"], by["sm"]["name"], by["sm"]["amount"]) == ("Found", "Acetophenone", (.30, .34))
    # one entry without stereochemistry stands for each listed stereoisomer; its set is what could not be told apart
    for key in ("cis", "trans"):
        assert (by[key]["word"], by[key]["covers"], by[key]["set"], by[key]["set_amount"]) == ("Likely", 2, "the two alcohols", (.78, .82))
    assert (by["gas"]["word"], by["gas"]["why"], by["gas"]["amount"]) == ("Not found", "no triplet at 0.90", None)   # ruled out; "other" not examined
    # a report saved before the verdicts carried ids: by label, while the name still says which compound it is
    older = judged()
    for entry in older.kinds["detailed_analysis"][0]["report"]["verdicts"].values():
        del entry["candidate_id"]
    assert detailed.reading(older)["by"]["gas"]["word"] == "Not found"
    older.kinds["candidate"][4]["name"] = "Propane"
    assert "gas" not in detailed.reading(older)["by"]
    # a report saved before the set fields: two compounds whose amounts state the same sum were measured together
    loose = judged()
    compounds = loose.kinds["detailed_analysis"][0]["report"]["compounds"]
    compounds[2].update(set="", set_amount="", amount="0.3 to 0.5 (sum with the ketone 0.78 to 0.82)")
    compounds[1]["amount"] = "0.3 to 0.5 (sum with the alcohols 0.78 to 0.82)"
    by = detailed.reading(loose)["by"]
    assert {(by[key]["set"], by[key]["set_name"], by[key]["set_amount"]) for key in ("sm", "cis", "trans")} == {("sum 0.78 to 0.82", "", (.78, .82))}
    assert by["sm"]["amount"] == (.3, .5) and by["std"]["set"] == ""
    compounds[1]["amount"] = "0.3 to 0.5 (sum with the alcohols 0.70 to 0.82)"    # another sum: no set of one
    assert detailed.reading(loose)["by"]["cis"]["set"] == ""
    # a set is for compounds nothing tells apart. Members with amounts of their own that differ are separate compounds
    # that share a signal: each stands for itself, and the shared total is a check on them
    # (three such compounds framed as one with their total made no sense)
    apart = judged()
    apart.kinds["detailed_analysis"][0]["report"]["compounds"][1].update(set="the two alcohols", set_amount="0.78 to 0.82")
    told = detailed.reading(apart)
    by = told["by"]
    assert by["sm"]["set"] == by["cis"]["set"] == "" and by["sm"]["set_amount"] is None and by["sm"]["amount"] == (.30, .34)
    assert by["sm"]["check"] == {"total": (.78, .82), "text": "0.78 to 0.82", "with": ["4-Methylcyclohexanol"]}
    assert by["cis"]["check"]["with"] == ["Acetophenone"] and by["std"]["check"] is None
    rule = {"word": "Possibly", "state": "tentative", "reason": "", "ratio": None, "low": None, "high": None, "ratio_signals": [],
            "ratio_text": "", "ratio_reference": None}
    led = detailed.lead_result(rule, by["sm"], detailed.unit(told), {"std": "Mesitylene"}, "sm")
    assert led["ratio"] == pytest.approx(.32) and led["shared"] is None and led["analysis"]["set"] == ""
    assert led["ratio_text"].endswith("It shares a signal with 4-Methylcyclohexanol: together they come to 0.78 to 0.82, a check on their "
                                      "amounts and not the amount of any one of them.")


def test_the_analysis_s_amounts_are_shown_per_the_compound_that_looks_like_a_standard_or_the_chosen_one():
    told = detailed.reading(judged())
    assert detailed.unit(told) == {"id": "std", "factor": 1., "by": "analysis"}            # the compound the Analysis set to 1
    chosen = detailed.unit(told, ["sm"])
    assert chosen["id"] == "sm" and chosen["by"] == "chosen" and chosen["factor"] == pytest.approx(1 / .32)
    assert detailed.unit(told, ["other", "cis"]) == detailed.unit(told)   # one it gave no amount, one it measured with its isomer: its own unit
    rule = {"word": "Possibly", "state": "tentative", "reason": "on the fit.", "ratio": .81, "low": .81, "high": .81, "ratio_signals": [{}],
            "ratio_text": "from 7.20", "ratio_reference": {"id": "sm", "by": "largest found compound"}}
    names = {"std": "Mesitylene", "sm": "Starting material"}
    led = detailed.lead_result(rule, told["by"]["sm"], chosen, names, "sm")
    assert (led["word"], led["state"], led["source"], led["rule_word"], led["rule_ratio"]) == ("Found", "found", "the Analysis", "Possibly", .81)
    assert led["ratio"] == pytest.approx(1.) and (led["low"], led["high"]) == (pytest.approx(.30 / .32), pytest.approx(.34 / .32))
    assert led["reason"].startswith("The full analysis (certain): why Acetophenone") and led["reason"].endswith("From the spectra alone: Possibly, on the fit.")
    assert led["ratio_reference"] == {"id": "sm", "by": "chosen", "source": "analysis"} and led["analysis"]["place"] == 0
    assert led["ratio_text"] == "By the full analysis: 0.30 to 0.34, mol per mol mesitylene; shown here per Starting material."
    standard = detailed.lead_result(rule, told["by"]["std"], chosen, names, "std")
    assert standard["ratio"] == pytest.approx(1 / .32) and standard["analysis"]["place"] == 2      # the medium last, unless it is the unit
    isomer = detailed.lead_result(rule, told["by"]["cis"], detailed.unit(told), names, "cis")
    assert isomer["ratio"] is None and (isomer["analysis"]["low"], isomer["analysis"]["set_high"]) == (.3, .82)   # counted once, in the flask
    assert isomer["ratio_text"].endswith("The amount is for its listed stereoisomers together.")
    assert isomer["shared"] == {"ratio": pytest.approx(.80), "low": .78, "high": .82} and led["shared"] is None   # its set's sum, said as shared
    absent = detailed.lead_result(rule, told["by"]["gas"], detailed.unit(told), names, "gas")
    assert (absent["word"], absent["state"], absent["ratio"], absent["ratio_reference"]) == ("Not found", "not_found", None, None)
    # a compound the Analysis did not judge keeps the app's word, and gives up its amount while the Analysis's unit is shown
    left = detailed.lead_result(rule, None, detailed.unit(told), names, "other")
    assert (left["word"], left["ratio"], left["rule_ratio"]) == ("Possibly", None, .81) and "source" not in left
    assert detailed.lead_result(rule, None, None) is rule and detailed.lead_result(None, told["by"]["sm"], chosen) is None


def test_what_the_analysis_explained_is_no_longer_open():
    ledger = detailed.reading(judged())["ledger"]

    def signal(kind, ppm):
        return {"kind": kind, "experiment_id": "e", "signal": {"ppm": ppm, "ppm2": None}, "text": "no listed compound explains it."}

    kept = detailed.still_open(ledger, [signal("1H", 6.78), signal("1H", 7.35), signal("1H", 2.25), signal("13C", 6.78)])
    assert [(item["kind"], item["signal"]["ppm"]) for item in kept] == [("1H", 7.35), ("1H", 2.25), ("13C", 6.78)]
    assert kept[0]["text"] == "The full analysis: a sharp singlet, perhaps benzene" and kept[1]["text"] == "no listed compound explains it."


def test_stereoisomers_that_share_an_amount_are_each_drawn_with_their_label():
    """Every stereocenter is marked explicitly: stereoisomers that share an amount are each drawn, with their own
    label, and not as one flat drawing for both."""
    from reactionnmr import composition

    def row(identifier, name, smiles, **more):
        told = dict({"name": "4-Methylcyclohexanol", "key": "CC1CCC(O)CC1", "low": .3, "high": .5, "covers": 2, "set": "", "set_name": "",
                     "set_text": "", "text": "0.3 to 0.5", "set_low": None, "set_high": None, "how": "by the Analysis",
                     "place": 1}, **more)
        return {"id": identifier, "name": name, "smiles": smiles, "molblock": "", "marker": 0, "word": "Likely", "state": "tentative",
                "amount": None, "low": None, "high": None, "by": "", "how": "", "marks": {}, "forms": [], "analysis": told}

    made, = composition._by_analysis([row("a", "Product 1 (C7H14O), cis", "C[C@H]1CC[C@@H](O)CC1"),
                                      row("b", "Product 1 (C7H14O), trans", "C[C@H]1CC[C@H](O)CC1")])
    assert (made["name"], made["amount"], made["low"], made["high"]) == ("4-Methylcyclohexanol", pytest.approx(.4), .3, .5)
    assert [(share["label"], share["smiles"]) for share in made["shares"]] == [("cis", "C[C@H]1CC[C@@H](O)CC1"), ("trans", "C[C@H]1CC[C@H](O)CC1")]
    alone, = composition._by_analysis([row("a", "Product 1 (C7H14O), cis", "C[C@H]1CC[C@@H](O)CC1")])
    assert alone["shares"] == []      # one structure shares with no one
    # different compounds no signal tells apart: no number under either and never a piece of a name; a sum the Analysis
    # wrote in hydrogens is shown as written, not as an amount
    together = dict(set="the two", set_name="the two", set_low=None, set_high=None, set_text="7.7 to 8.8 H of their CH3 (two lines)")
    made, = composition._by_analysis([row("a", "Acetophenone, left over", "CC(=O)c1ccccc1", key="CC(=O)c1ccccc1", low=.26, high=.30, **together),
                                      row("b", "Benzyl alcohol", "OCc1ccccc1", key="OCc1ccccc1", low=.12, high=.12, **together)])
    assert [share["label"] for share in made["shares"]] == ["", ""]
    assert (made["name"], made["amount"], made["amount_text"]) == ("the two", None, "7.7 to 8.8 H of their CH3 (two lines)")


def test_a_recorded_name_loses_its_bracketed_notes_and_keeps_the_brackets_of_the_name():
    assert detailed._short("Chloroform (residual CHCl3 of the NMR solvent)") == "Chloroform"
    assert detailed._short("4-Chlorothiophenol (Candidate 1)") == "4-Chlorothiophenol"
    assert detailed._short("Methyl (E)-cinnamate") == "Methyl (E)-cinnamate"
    assert detailed._short("Product 2 (C10H18O), cis") != detailed._short("Product 2 (C10H18O), trans")


def test_the_comparisons_notice_names_what_changed_and_is_empty_when_nothing_did():
    from reactionnmr.detailed import _notice

    line = _notice({"files": ["app_guess.json", "ch_table.json"], "added": [{"label": "C12", "name": "phenol"}],
                    "relabeled": [], "moved": ["1H"]})
    assert "app_guess.json, ch_table.json" in line and "C12 phenol" in line and "1H" in line
    assert "Read these files again" in line and "labels now naming" not in line
    assert _notice({"files": [], "added": [], "relabeled": [], "moved": []}) == ""


@pytest.mark.parametrize("route", ["openai", "parley"])
def test_the_analysis_runs_on_another_service_from_its_first_turn_through_a_tool_call_to_the_report(tarragon, report, built, monkeypatch, route):
    """Any service's key runs every mode. The run's first request, one tool call answered
    and the report, against a stand-in service: OpenAI chat completions, or Parley's own Messages endpoint for Claude."""
    from fake_service import Fake, chunks, messages_reply

    from reactionnmr import ai_services
    code = json.dumps({"code": "print(6 * 7)"})
    if route == "openai":
        fake = Fake([chunks("Measuring.", [("run_python", code)], "tool_calls"),
                     chunks("", [("submit_report", json.dumps(REPORT))], "tool_calls")], then=lambda body: chunks("Done."))
        picked, expected = {"provider": "openai", "name": "OpenAI", "base_url": fake.url}, "gpt-6.2-astra"
    else:
        fake = Fake([messages_reply("Measuring.", [("t1", "run_python", {"code": "print(6 * 7)"})], "tool_use", parley=True),
                     messages_reply("", [("t2", "submit_report", REPORT)], "tool_use", parley=True)],
                    then=lambda body: messages_reply("Done.", parley=True))   # Parley's index -1 signature_delta in every reply
        picked, expected = {"provider": "parley", "name": "MIT Parley", "base_url": fake.url}, "claude-fable-5-2"
    monkeypatch.setattr(ai_services, "current", lambda: picked)
    try:
        outcome = detailed.run(AnalysisController(tarragon), "sk-parley-v1-test")
        assert outcome["status"] == "finished", outcome["message"]
        assert outcome["compounds"] and len(fake.bodies) >= 2
        first, second = fake.bodies[:2]
        assert first["model"] == expected   # the frontier equal of its service, with no list of the key's models yet
        if route == "openai":
            assert fake.paths[0] == "/v1/chat/completions" and second["messages"][-1]["role"] == "tool" and "42" in second["messages"][-1]["content"]
        else:
            assert fake.paths[0] == "/v1/messages" and not {"fallbacks", "betas"} & set(first)
            assert "42" in second["messages"][-1]["content"][0]["content"]
    finally:
        fake.close()


def test_a_drawing_with_open_centres_takes_the_entry_that_sets_them():
    """A compound read Found with no signal marked: the Analysis had recorded it absent with
    every centre set, the listed drawing left some open, and the two were compared to the letter."""
    entries = {"C[C@H](N)[C@H](O)CC": "both set", "CCO": "another"}
    assert detailed.recorded_for(entries, "C[C@H](N)[C@H](O)CC") == "both set"
    assert detailed.recorded_for(entries, detailed._canonical("C[C@H](N)C(O)CC")) == "both set"    # one centre left open
    assert detailed.recorded_for(entries, "CC(N)C(O)CC") == "both set"                              # none drawn
    assert detailed.recorded_for(entries, detailed._canonical("C[C@@H](N)C(O)CC")) is None          # a centre set the other way
    assert detailed.recorded_for({"CC(N)C(O)CC": "flat"}, "C[C@H](N)[C@H](O)CC") == "flat"          # an entry without any: each form
    assert detailed.recorded_for(entries, "CCN") is None and detailed.recorded_for(entries, "not a structure") is None
    store = judged()
    store.kinds["candidate"].append({"id": "open", "name": "Aminopentanol", "smiles": "C[C@H](N)C(O)CC"})
    report = store.kinds["detailed_analysis"][0]["report"]
    report["absent"] = [{"name": "Aminopentanol (as drawn)", "smiles": detailed._canonical("C[C@H](N)[C@H](O)CC"),
                         "amount_basis": "no CH-N multiplet at 3.1", "at_most": .05}]
    # as an earlier version filed it
    report["verdicts"]["C7"] = {"candidate_id": "open", "name": "Aminopentanol", "verdict": "not examined",
                                "basis": "the report recorded no compound of this structure and gave it no verdict"}
    told = detailed.reading(store)["by"]
    assert (told["open"]["word"], told["open"]["why"], told["open"]["at_most"]) == ("Not found", "no CH-N multiplet at 3.1", .05)
    assert "other" not in told   # one the report records nowhere stays not examined: the app's own word
