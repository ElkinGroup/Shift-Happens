"""The parallel Analysis (``parallel``): the lead's delegate call, its workers, their limits, the merge and the calls
refused out of role, driven by a stub client that answers each conversation by its own turns: no request leaves this
computer."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from reactionnmr import analysis_report, consult_tools, detailed, parallel
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detailed_stand_in import COMPOUND, Conversations, Turn, ask, block, closes, submits, task_of  # noqa: E402

BASIS = {"unit": "Ethyl acetate", "unit_integral": "OCH2 quartet 4.12, 1.00 per H, ends baseline", "offsets": "1H 0.00",
         "amounts": "M2 4.12 q 2 H 1.00", "artifacts": "M9 CHCl3", "established": "CDCl3; no standard"}
UNKNOWN = {"name": "Unknown A", "fragment": "CH3-CH2-O, 4.05 q and 1.20 t", "amount": "0.05",
           "amount_basis": "the 4.05 quartet as 2 H"}


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    from reactionnmr import workspace
    folder = tmp_path_factory.mktemp("prepared")
    with Store(unpack_example(folder / "tarragon.rnmr", "tarragon")) as store:
        return workspace.build(store, folder / "workspace")


@pytest.fixture(autouse=True)
def built(prepared, monkeypatch):
    """``workspace.build`` copies the prepared workspace; ``built.folders`` holds each run's folder."""
    import shutil

    from reactionnmr import analysis_helper, workspace

    def build(store, folder):
        shutil.copytree(prepared["folder"], folder, dirs_exist_ok=True)
        build.folders.append(Path(folder))
        return dict(prepared, folder=Path(folder))
    build.folders = []
    monkeypatch.setattr(workspace, "build", build)
    monkeypatch.setattr(analysis_helper, "unused_signal", lambda folder, report: [], raising=False)
    return build


@pytest.fixture(autouse=True)
def app(monkeypatch):
    """``closing.merge`` as the delegate call runs it, with what it was given; ``closing.checks`` says one open item to
    the merge and nothing to the lead's submitted report (its own tests are the closing pass's)."""
    from reactionnmr import closing
    seen, merge = SimpleNamespace(merged=[], checked=[]), closing.merge

    def merging(entries, basis, store):
        seen.merged.append((entries, basis))
        return merge(entries, basis, store)

    def checks(folder, report, store, data=None, said=()):
        if sys._getframe(1).f_code.co_name != "_merged":   # the lead's submit_report: nothing more to answer
            return "", []
        seen.checked.append((Path(folder), report))
        return "Still open: 1.32 ppm singlet, 0.4 H, no owner.", [{"id": "H9", "kind": "unused", "ppm": [1.31, 1.33], "size": .4,
                                                                  "text": "1.32 ppm singlet, 0.4 H, no owner"}]

    monkeypatch.setattr(closing, "merge", merging)
    monkeypatch.setattr(closing, "checks", checks)
    return seen


@pytest.fixture(autouse=True)
def small_tasks(monkeypatch):
    """The stand-in tasks hold two entries: the small-crude cutoff is tested on its own."""
    monkeypatch.setattr(parallel, "FEWEST_ENTRIES", 1)


@pytest.fixture
def predicted(monkeypatch):
    """predict_shifts as the workers call it, answering at once with the structure it was asked about."""
    asked = []
    monkeypatch.setitem(consult_tools.RUN, "predict_shifts", lambda store, data, smiles: asked.append(smiles) or f"1H of {smiles}: 4.12")
    return asked


def analyze(store, lead, workers, then=closes, **options):
    client = Conversations(lead, workers, then=then)
    return detailed.DetailedAnalysis(AnalysisController(store), "key", client=client, parallel=True, **options), client


def group(name, *entries, signals=("M1",)):
    """A task: a group named ``name`` with its entries, each (kind, name)."""
    return {"name": name, "entries": [{"kind": kind, "name": called} for kind, called in entries or [("compound", name)]],
            "signals": list(signals), "question": "Assign and measure."}


TASKS = [group("Ethyl acetate", ("compound", "Ethyl acetate")), group("Unknown A", ("unknown", "Unknown A"), signals=("M4",))]


def delegates(identifier="d", tasks=None, basis=BASIS):
    return Turn([block("text", text="Handing out the groups."), ask(identifier, "delegate", basis=basis, tasks=tasks or TASKS)], "tool_use")


def returns(identifier, *entries, conflicts=()):
    """A worker's return_entry with its entries, each (kind, entry)."""
    return Turn([ask(identifier, "return_entry", entries=[{"kind": kind, "entry": entry} for kind, entry in entries],
                     conflicts=list(conflicts))], "tool_use")


def results(request):
    """The tool results of the request's last user turn."""
    return [item for item in request["messages"][-1]["content"] if item.get("type") == "tool_result"]


def by_worker(client):
    found = {}
    for request in client.requests:
        task, _ = task_of(request)
        if task is not None:
            found.setdefault(task["name"], []).append(request)
    return found


def test_the_lead_delegates_groups_and_each_worker_continues_its_conversation_in_a_folder_of_its_own(tarragon, app):
    """A worker's messages are the lead's history, its delegate call and a tool result holding the worker's group,
    with the lead's system text and tools; it works in a folder of its own and ends with return_entry, which takes
    several entries. The app merges them into report.json and answers the lead with one line per entry and the open
    items."""
    lead = [Turn([ask("a", "run_python", code="open('lead.txt', 'w').write('measured by the lead')")], "tool_use"),
            delegates(),
            Turn([ask("c", "run_python", code="import os, json\nprint(os.path.exists('worker.txt'), sorted(json.load(open('report.json'))))")], "tool_use"),
            submits(file="report.json")]
    ethanol = dict(COMPOUND, name="Ethanol", smiles="CCO", amount="0.02",
                   assignments=[{"atoms": "CH2", "nucleus": "1H", "shift": "3.72 q, J 7.0, 2 H"}])
    workers = {"Ethyl acetate": [Turn([ask("w1", "run_python", code="open('worker.txt', 'w').write('1')\nprint(open('lead.txt').read())")], "tool_use"),
                                 returns("w2", ("compound", COMPOUND), ("compound", ethanol), conflicts=["H7 belongs to the unknown"])],
               "Unknown A": [returns("u1", ("unknown", {"name": "bad"}), ("absent", {"name": "Ethanol amine", "smiles": "NCCO", "at_most": .01,
                                                                                      "amount_basis": "3.0 ppm clear"})),
                             returns("u2", ("unknown", UNKNOWN))]}
    handle, client = analyze(tarragon, lead, workers)
    outcome = handle.result(180)
    assert outcome["status"] == "finished" and outcome["kept"]["compounds"] >= 1, outcome["message"]
    # one system text and one tools list for every request, the lead's and the workers'
    assert len({str(request["system"]) for request in client.requests}) == 1
    assert len({str(request["tools"]) for request in client.requests}) == 1
    assert [tool["name"] for tool in client.requests[0]["tools"]] == ["run_python", "predict_shifts", "assign", "submit_report", "delegate", "return_entry"]
    # a worker continues the lead's conversation: its history and delegate call (with a cache breakpoint), then the task
    asked = by_worker(client)
    after = next(request for request in client.requests if task_of(request)[0] is None and task_of(request)[1] == 2)   # the lead's, after the merge
    for name, requests in asked.items():
        first = requests[0]["messages"]
        assert first[:-2] == after["messages"][:-2]
        call = first[-2]["content"][-1]
        assert call["name"] == "delegate" and call.pop("cache_control") == {"type": "ephemeral"} and call == after["messages"][-2]["content"][-1]
        result, = first[-1]["content"]
        assert result["tool_use_id"] == "d" and f'"name": "{name}"' in result["content"] and "do not redo the overview" in result["content"]
    # the worker's Python ran in its own folder, which held the lead's files; what it wrote stayed there
    said = [item["answer"] for item in outcome["delegations"][0]["workers"][0]["requests"]]
    assert "measured by the lead" in said[0]
    checked = [item["answer"] for item in outcome["requests"] if item["name"] == "run_python"][-1]
    assert "False ['absent', 'app_rows', 'axis_note', 'compounds', 'sets', 'unit', 'unknowns', 'unmerged']" in checked
    # an entry the report's reader refuses goes back to its worker, which sends only that one again; the other is kept
    refused, = results(asked["Unknown A"][1])
    assert refused["is_error"] and refused["content"] == ("Taken: Ethanol amine. Not taken: bad: an unknown needs its fragment, what is "
                                                          "established, with its signals. Call return_entry again with only these, put right.")
    # the merge had every entry and the lead's basis; the lead was told one line per entry and the open items
    entries, basis = app.merged[0]
    assert basis == BASIS and [(item["kind"], item["entry"]["name"]) for item in entries] == [
        ("compound", "Ethyl acetate"), ("compound", "Ethanol"), ("absent", "Ethanol amine"), ("unknown", "Unknown A")]
    assert entries[0]["conflicts"] == ["H7 belongs to the unknown"] and app.checked[0][0] == handle._built["folder"]
    told, = results(after)
    assert told["content"].startswith("4 entries from 2 tasks. report.json in the workspace now holds the merged report with the app's rows")
    assert analysis_report.EDIT_REPORT in told["content"]
    assert "- Ethyl acetate (compound, CCOC(C)=O): certain by the rule; amount 0.31" in told["content"]
    assert "Clashes the workers found between groups" in told["content"] and "- Ethyl acetate: H7 belongs to the unknown" in told["content"]
    assert "- Unknown A (unknown, CH3-CH2-O, 4.05 q and 1.20 t): unknown; amount 0.05" in told["content"]
    assert told["content"].endswith("Open items (* holds the run until answered; submit report.json for the full checks):\n"
                                    "  [H9] 1.32 ppm singlet, 0.4 H, no owner")
    # the record keeps each worker's task, entries, calls, requests and cost; the totals hold them; the folders are gone
    delegation, = outcome["delegations"]
    assert [record["status"] for record in delegation["workers"]] == ["returned", "returned"] and delegation["open_items"] == 1
    assert [len(record["calls"]) for record in delegation["workers"]] == [2, 2] and outcome["turns"] == 4
    assert outcome["input_tokens"] == 1000 * len(client.requests)
    assert not list(handle._built["folder"].parent.glob(handle._built["folder"].name + "-r*"))
    assert detailed.latest(tarragon)["delegations"][0]["workers"][1]["entries"][-1]["entry"] == UNKNOWN
    assert "2 tasks handed to workers" in handle.progress()["lines"]
    assert outcome["delegations"] == handle._delegations and outcome["delegations"] is not handle._delegations   # a copy, for the save
    assert outcome["early"] is None and parallel.TOLD[:20] not in str(client.requests[0]["messages"][0])   # KNOWNS_MODEL None: no knowns worker


def test_one_request_of_no_output_warms_the_cache_of_the_shared_part_before_the_workers(tarragon):
    """The warming request is the workers' prefix (the lead's history to its delegate call, which carries an explicit
    breakpoint) and a placeholder result, with the run's settings but max_tokens 0 and no automatic breakpoint, not
    streamed; its cache write is counted in the run."""
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], workers)
    outcome = handle.result(60)
    warm, = client.warmed
    worker = by_worker(client)["Ethyl acetate"][0]
    assert warm["messages"][:-1] == worker["messages"][:-1] and warm["messages"][-2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert warm["messages"][-1]["content"][0]["content"] == parallel.WARMING
    assert "cache_control" not in warm and "cache_control" in worker
    assert {key: value for key, value in warm.items() if key not in ("messages", "max_tokens")} == {
        key: value for key, value in worker.items() if key not in ("messages", "max_tokens", "cache_control")}
    assert outcome["delegations"][0]["warm"]["cache_write_tokens"] == 500 and outcome["cache_write_tokens"] == 500
    # the lead's own history keeps its delegate call as it came: no breakpoint of its own
    lead = [request for request in client.requests if task_of(request)[0] is None][-1]
    assert "cache_control" not in lead["messages"][1]["content"][-1]


def test_a_refused_warming_request_is_recorded_and_the_workers_go_on(tarragon):
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    client = Conversations([delegates(), submits(file="report.json")], workers, then=closes)
    client.beta.messages.create = lambda **request: (_ for _ in ()).throw(ValueError("max_tokens: 0 is not accepted here"))
    handle = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=client, parallel=True)
    outcome = handle.result(60)
    delegation, = outcome["delegations"]
    assert delegation["warm"]["error"] == "max_tokens: 0 is not accepted here"
    assert [record["status"] for record in delegation["workers"]] == ["returned", "returned"] and outcome["status"] == "finished"


def test_the_hand_back_is_capped_and_holds_every_entry_line_it_can():
    lines = [f"- Compound {number} (compound): certain by the rule; amount 0.{number:02d}" for number in range(300)]
    items = [f"* [unused {number}.000] {number}.000: 60x noise, 0.40 % [M{number}]: no entry names M{number}" for number in range(200)]
    told = parallel._capped("head", lines, "Open items:", items)
    assert len(told) <= parallel.HANDBACK_CHARS
    assert "- Compound 0 (compound)" in told and "more entry lines: read report.json" in told and told.endswith("more items")
    short = parallel._capped("head", lines[:3], "Open items:", items[:2])
    assert short == "\n".join(["head", *lines[:3], "", "Open items:", *items[:2]])


def test_a_worker_at_its_limit_returns_what_it_has_marked_incomplete_or_its_task_is_not_completed(tarragon, predicted, monkeypatch):
    monkeypatch.setattr(parallel, "WORKER_TURNS", 3)   # told after its first turn; two more for its entries
    asks = lambda identifier: Turn([ask(identifier, "predict_shifts", smiles="CCO")], "tool_use")   # noqa: E731
    workers = {"Ethyl acetate": [asks("p1"), asks("p2"), returns("p3", ("compound", COMPOUND))],
               "Unknown A": [asks("q1"), asks("q2"), asks("q3"), asks("q4")]}
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], workers)
    outcome = handle.result(120)
    first, second = outcome["delegations"][0]["workers"]
    assert first["status"] == "returned" and first["entries"][0]["incomplete"] and first["limit"] == "limit of 3 turns"
    assert second["status"] == "not completed" and second["entries"] == [] and len(second["calls"]) == 3
    asked = by_worker(client)
    assert asked["Ethyl acetate"][1]["messages"][-1]["content"][-1]["text"].startswith("Your limit of 3 turns is reached")
    assert results(asked["Ethyl acetate"][2])[0]["content"] == parallel.ONLY_RETURN and predicted == ["CCO", "CCO"]
    told = results(client.requests[-1])[0]["content"]
    assert "1 entries from 2 tasks" in told and "incomplete, returned at its limit" in told
    assert "- Unknown A: no entry (not completed)" in told


def test_a_worker_past_its_time_limit_is_stopped_and_one_rate_limited_waits_and_asks_again(tarragon, monkeypatch):
    monkeypatch.setattr(parallel, "WORKER_LIMIT_S", 0)
    monkeypatch.setattr(parallel, "HARD_GRACE_S", .5)
    monkeypatch.setattr(parallel, "WAIT_S", .01)
    busy = []

    def rate_limited(request):
        if not busy:
            busy.append(1)
            raise type("RateLimitError", (Exception,), {"status_code": 429, "response": None})("rate limited")
        return returns("r", ("compound", COMPOUND))

    stuck = Turn([block("text", text="thinking for ever")], "end_turn", wait=True)
    workers = {"Ethyl acetate": [rate_limited], "Unknown A": [stuck]}
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], workers)
    outcome = handle.result(60)
    first, second = outcome["delegations"][0]["workers"]
    assert first["status"] == "returned" and first["waits"] == 1 and not first["entries"][0]["incomplete"]
    assert second["status"] == "not completed" and "past its time limit" in second["error"] and stuck.closed.is_set()
    assert outcome["status"] == "finished"


def test_calls_out_of_role_are_refused_and_delegate_is_alone_in_its_turn(tarragon, predicted, monkeypatch):
    monkeypatch.setattr(parallel, "MOST_ROUNDS", 1)
    lead = [Turn([ask("x", "return_entry", entries=[{"kind": "compound", "entry": COMPOUND}])], "tool_use"),
            Turn([ask("y", "predict_shifts", smiles="CCO"), ask("z", "delegate", basis=BASIS, tasks=[])], "tool_use"),
            Turn([ask("e", "delegate", basis=BASIS, tasks=[group("A", ("molecule", "X")), group("B")])], "tool_use"),
            delegates(tasks=[group("Ethyl acetate")]),
            delegates(),
            delegates("again"),
            submits(file="report.json")]
    workers = {"Ethyl acetate": [Turn([ask("w1", "delegate", basis=BASIS, tasks=[]), ask("w2", "submit_report", file="report.json")], "tool_use"),
                                 returns("w3", ("compound", COMPOUND))],
               "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    handle, client = analyze(tarragon, lead, workers)
    outcome = handle.result(120)
    lead_requests = [request for request in client.requests if task_of(request)[0] is None]
    assert results(lead_requests[1])[0]["content"] == parallel.LEAD_RETURNS
    shifts, alone = results(lead_requests[2])
    assert shifts["content"] == "1H of CCO: 4.12" and alone["is_error"] and alone["content"] == parallel.NOT_ALONE
    assert results(lead_requests[3])[0]["content"].startswith("Not run: task 1 needs a name and its entries")
    assert results(lead_requests[4])[0]["content"].startswith("Not run: tasks is a list of 2 to 6 groups")
    assert results(lead_requests[6])[0]["content"].startswith("Not run: delegate is called once per run")
    refused = results(by_worker(client)["Ethyl acetate"][1])
    assert [item["content"] for item in refused] == [parallel.WORKER_DELEGATES, parallel.WORKER_SUBMITS]
    assert len(outcome["delegations"]) == 1 and outcome["status"] == "finished"


def test_the_single_conversation_is_the_default_and_offers_no_delegate(tarragon):
    lead = [Turn([ask("z", "delegate", basis=BASIS, tasks=[])], "tool_use"), submits()]
    client = Conversations(lead, {}, then=closes)
    handle = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=client)
    outcome = handle.result(60)
    assert [tool["name"] for tool in client.requests[0]["tools"]] == ["run_python", "predict_shifts", "assign", "submit_report"]
    assert results(client.requests[1])[0]["content"] == "There is no tool delegate." and outcome["delegations"] == []


def test_every_task_has_its_worker_at_once_and_a_cancel_stops_every_one(tarragon):
    tasks = [group(f"C{number}") for number in range(5)]
    waiting = {task["name"]: Turn([block("text", text="...")], "end_turn", wait=True) for task in tasks}
    handle, client = analyze(tarragon, [delegates(tasks=tasks)], {name: [turn] for name, turn in waiting.items()})
    end = time.monotonic() + 30
    while len(by_worker(client)) < 5 and time.monotonic() < end:
        time.sleep(.05)
    assert len(by_worker(client)) == 5
    handle.cancel()
    outcome = handle.result(30)
    assert outcome["status"] == "cancelled" and all(turn.closed.is_set() for turn in waiting.values())
    assert sorted(record["status"] for record in outcome["delegations"][0]["workers"]) == ["cancelled"] * 5
    assert not list(handle._built["folder"].parent.glob(handle._built["folder"].name + "-r*"))


def test_a_run_saved_at_the_hand_off_resumes_from_it_with_the_same_bytes(tarragon, tmp_path):
    """The hook gets the exact request at the hand-off and stops the run there; a run resumed from the saved point
    answers the saved delegate call (the workers run) and its next request starts with the saved messages, byte for
    byte, under the same system text and tools."""
    import json
    import shutil
    saved = {}

    def point(name, request, folder):
        saved[name] = json.loads(json.dumps(request))
        shutil.copytree(folder, tmp_path / name)
        return name == "handoff"
    lead = [Turn([ask("a", "run_python", code="open('lead.txt', 'w').write('measured')")], "tool_use"), delegates()]
    handle, client = analyze(tarragon, lead, {}, points=point)
    outcome = handle.result(60)
    assert outcome["status"] == "cancelled" and list(saved) == ["handoff"] and len(client.requests) == 2
    request = saved["handoff"]["request"]
    assert request["messages"][-1]["content"][-1]["name"] == "delegate" and request["max_tokens"] == detailed.MAX_TOKENS
    assert {key: value for key, value in request.items() if key != "messages"} == {
        key: value for key, value in client.requests[-1].items() if key != "messages"}
    # resumed: the workers run from the saved delegate call, in the saved workspace's files
    workers = {"Ethyl acetate": [Turn([ask("w", "run_python", code="print(open('lead.txt').read())")], "tool_use"),
                                 returns("w2", ("compound", COMPOUND))],
               "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    again = Conversations([None, None, submits(file="report.json")], workers, then=closes)
    resumed = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=again, parallel=True,
                                        resume=dict(saved["handoff"], folder=tmp_path / "handoff"))
    outcome = resumed.result(60)
    assert outcome["status"] == "finished" and "measured" in outcome["delegations"][0]["workers"][0]["requests"][0]["answer"]
    first = again.requests[-1]   # the lead's after the merge
    assert task_of(first)[0] is None
    sent = json.dumps(first["messages"][:len(request["messages"])], sort_keys=True)
    assert sent == json.dumps(request["messages"], sort_keys=True)
    assert first["system"] == request["system"] and first["tools"] == request["tools"]


def test_a_saved_point_from_other_code_is_refused(tarragon):
    import json
    point = {"point": "handoff", "request": {"system": [{"type": "text", "text": "another method"}], "tools": [], "messages": [
        {"role": "user", "content": "brief"}]}}
    handle = detailed.DetailedAnalysis(AnalysisController(tarragon), "key", client=Conversations([], {}), parallel=True,
                                       resume=json.loads(json.dumps(point)))
    outcome = handle.result(60)
    assert outcome["status"] == "failed" and "differ from this code's" in str(handle._error)


def test_an_entry_of_a_second_call_replaces_the_earlier_one_of_its_name():
    earlier = {"mass_balance": "Most of the ester is there.", "unit": "Ethyl acetate", "next_experiments": [{"experiment": "HMBC", "settles": "A"}],
               "compounds": [{"name": "Ethyl acetate"}, {"name": "Ethanol"}], "unknowns": [{"name": "Unknown A"}], "sets": [], "absent": [],
               "unmerged": [{"kind": "compound", "why": "round 1"}]}
    new = {"mass_balance": "", "compounds": [{"name": "unknown a", "smiles": "CCOC=O"}], "unknowns": [], "sets": [], "absent": [{"name": "Ethanol"}],
           "unmerged": [], "app_rows": []}
    merged = parallel._over(earlier, new)
    assert merged["compounds"] == [{"name": "Ethyl acetate"}, {"name": "unknown a", "smiles": "CCOC=O"}]
    assert merged["unknowns"] == [] and merged["absent"] == [{"name": "Ethanol"}]
    assert merged["mass_balance"] == "Most of the ester is there." and merged["next_experiments"] == earlier["next_experiments"]
    assert merged["unmerged"] == [] and merged["app_rows"] == []   # the new round's say what is left, also when nothing is


def test_a_worker_folder_links_the_spectra_arrays_and_copies_the_rest(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "spectra.json").write_text('{"spectra": [{"label": "S1"}]}')
    for name in ("S1.npy", "S1.x.npy", "S1.residual.npy", "scratch.npy"):
        (tmp_path / "a" / name).write_bytes(b"x" * 20)
    (tmp_path / "a" / "report.json").write_text("{}")
    import shutil
    shutil.copytree(tmp_path / "a", tmp_path / "b", copy_function=parallel._linker(tmp_path / "a"))
    links = {path.name: path.stat().st_nlink for path in (tmp_path / "b").iterdir()}
    assert links == {"S1.npy": 2, "S1.x.npy": 2, "S1.residual.npy": 2, "scratch.npy": 1, "report.json": 1, "spectra.json": 1}


def test_a_fault_of_the_merge_puts_the_entries_in_a_file_for_the_lead(tarragon, monkeypatch):
    def broken(entries, basis, store):
        raise KeyError("rests_on")
    from reactionnmr import closing
    monkeypatch.setattr(closing, "merge", broken)
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    lead = [delegates(), Turn([ask("r", "run_python", code=f"import json\nprint([item['entry']['name'] for item in json.load(open('{parallel.ENTRIES_FILE}'))])")], "tool_use"),
            submits()]
    handle, client = analyze(tarragon, lead, workers)
    outcome = handle.result(60)
    told, = results([request for request in client.requests if task_of(request)[0] is None][1])
    assert told["is_error"] and told["content"].startswith("The app could not merge the entries ('rests_on'). The 2 entries")
    assert len(told["content"]) < 600 and "['Ethyl acetate', 'Unknown A']" in outcome["requests"][-1]["answer"]
    assert outcome["delegations"][0]["merge_error"] == "'rests_on'" and outcome["status"] == "finished"


@pytest.mark.parametrize("own", ["", "The lead's own balance."])
def test_the_merge_drafts_the_mass_balance_unless_the_lead_wrote_one(tarragon, monkeypatch, own):
    """report.json's empty mass_balance takes the app's draft (``closing.balance_draft``, of the merged report) and the
    hand-back says it is a draft to edit; a balance the lead already wrote stays, and no draft is made. A draft that
    fails leaves the field to the lead and the merge stands."""
    from reactionnmr import closing
    asked = []
    monkeypatch.setattr(closing, "balance_draft", lambda report, store: asked.append(report["compounds"]) or "App draft: ester units (0.31).")
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    first = [Turn([ask("a", "run_python", code=f"import json\njson.dump({{'mass_balance': {own!r}, 'compounds': []}}, open('report.json', 'w'))")], "tool_use")]
    lead = first + [delegates(), Turn([ask("r", "run_python", code="import json\nprint(json.load(open('report.json'))['mass_balance'])")], "tool_use"),
                    submits(file="report.json")]
    handle, client = analyze(tarragon, lead, workers)
    outcome = handle.result(60)
    told, = results([request for request in client.requests if task_of(request)[0] is None][2])
    assert outcome["requests"][-1]["answer"].endswith(own or "App draft: ester units (0.31).")
    assert ("Its mass_balance is the app's draft" in told["content"]) == (not own)
    assert ("write the mass balance and next experiments" in told["content"]) == bool(own)
    assert [[item["name"] for item in compounds] for compounds in asked] == ([] if own else [["Ethyl acetate"]])
    if not own:   # a draft that fails: the field stays empty, the lead is told to write it
        monkeypatch.setattr(closing, "balance_draft", lambda report, store: 1 / 0)
        handle, client = analyze(tarragon, lead, workers)
        handle.result(60)
        told, = results([request for request in client.requests if task_of(request)[0] is None][2])
        assert "write the mass balance and next experiments" in told["content"] and not told.get("is_error")


def test_a_task_over_the_entry_limit_and_a_second_known_task_are_refused(tarragon):
    """A group of more than MOST_ENTRIES entries is split while fewer than MOST_TASKS tasks are used; at most one task
    is marked known, and a known task holds no unknown."""
    many = group("Large", *[("compound", f"C{number}") for number in range(parallel.MOST_ENTRIES + 1)])
    known_unknown = dict(group("Knowns", ("unknown", "Unknown A")), known=True)
    two_known = [dict(group("A"), known=True), dict(group("B"), known=True)]
    lead = [delegates("d1", tasks=[many, TASKS[1]]), delegates("d2", tasks=[known_unknown, TASKS[0]]),
            delegates("d3", tasks=two_known), submits(file="report.json")]
    handle, client = analyze(tarragon, lead, {})
    handle.result(60)
    lead_requests = [request for request in client.requests if task_of(request)[0] is None]
    told = [results(request)[0]["content"] for request in lead_requests[1:4]]
    assert told[0].startswith(f"Not run: task 1 holds {parallel.MOST_ENTRIES + 1} entries")
    assert told[1] == "Not run: task 1 is marked known and holds an unknown. Move the unknown to another task."
    assert told[2] == "Not run: at most one task is marked known."


def test_the_known_task_runs_on_its_own_model_from_a_fresh_message_with_the_basis(tarragon, monkeypatch):
    """With KNOWNS_MODEL set, the known task's worker asks that model, in a conversation of one first message: the run's
    first message, then the lead's basis and the worker's brief; the other task continues the lead's history."""
    monkeypatch.setattr(parallel, "KNOWNS_MODEL", "claude-opus-5-5")
    monkeypatch.setattr(parallel, "known_task", lambda run: None)   # no listed known: no knowns worker with the lead
    tasks = [dict(TASKS[0], known=True), TASKS[1]]
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    handle, client = analyze(tarragon, [delegates(tasks=tasks), submits(file="report.json")], workers)
    outcome = handle.result(60)
    known, other = by_worker(client)["Ethyl acetate"][0], by_worker(client)["Unknown A"][0]
    assert known["model"] == "claude-opus-5-5" and known["fallbacks"] == "default" and other["model"] != "claude-opus-5-5"
    assert len(known["messages"]) == 1 and known["messages"][0]["role"] == "user"
    last = known["messages"][0]["content"][-1]["text"]
    assert last.startswith("The lead of this Analysis has fixed the overview") and '"unit": "Ethyl acetate"' in last
    assert any(message["role"] == "assistant" for message in other["messages"])   # the lead's history
    assert [record["model"] for record in outcome["delegations"][0]["workers"]] == ["claude-opus-5-5", None]
    assert outcome["delegations"][0]["warm"] is not None   # the other worker reads the shared part


def test_no_warming_request_when_every_worker_runs_on_another_model(tarragon, monkeypatch):
    monkeypatch.setattr(parallel, "KNOWNS_MODEL", "claude-opus-5-5")
    monkeypatch.setattr(parallel, "known_task", lambda run: None)
    monkeypatch.setattr(parallel, "ONLY_TASKS", {1})
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))]}
    handle, client = analyze(tarragon, [delegates(tasks=[dict(TASKS[0], known=True), TASKS[1]]), submits(file="report.json")], workers)
    outcome = handle.result(60)
    assert not client.warmed and outcome["delegations"][0]["warm"] is None


def test_only_the_named_tasks_run_and_nothing_is_merged(tarragon, app, monkeypatch):
    """The development harness's ONLY_TASKS: the named workers run, their records are kept, the merge is not run and
    the run ends."""
    monkeypatch.setattr(parallel, "ONLY_TASKS", {2})
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))]}
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], workers)
    outcome = handle.result(60)
    assert list(by_worker(client)) == ["Unknown A"] and not app.merged
    assert [record["task"]["name"] for record in outcome["delegations"][0]["workers"]] == ["Unknown A"]


def test_a_small_crude_is_assigned_by_the_lead_and_the_count_is_recorded(tarragon, monkeypatch):
    """Below FEWEST_ENTRIES entries in all, delegate is refused and the lead goes on as the one conversation; the run's
    record keeps the count, so the cutoff can be refit from saved runs."""
    monkeypatch.setattr(parallel, "FEWEST_ENTRIES", 3)
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], {})
    outcome = handle.result(60)
    lead_requests = [request for request in client.requests if task_of(request)[0] is None]
    assert results(lead_requests[1])[0]["content"].startswith("Not run: the tasks hold 2 entries, fewer than 3")
    assert not by_worker(client) and outcome["small_crude_entries"] == 2 and outcome["delegations"] == []


METHANOL = dict(COMPOUND, name="Methanol (residual of the NMR solvent)", smiles="CO", role=detailed.MEDIUM_ROLE, amount="0.10",
                assignments=[{"atoms": "CH3", "nucleus": "1H", "shift": "3.31 s, 3 H"}])
KNOWN_LINE = "- Methanol (residual of the NMR solvent) (compound, CO)"


def test_the_knowns_worker_starts_with_the_lead_and_is_merged_before_the_first_report_is_checked(tarragon, app, monkeypatch):
    """With KNOWNS_MODEL set, the app builds the known task from the listing (the example lists the residual of its NMR
    solvent) and starts its worker with the lead's first request, from a fresh message whose basis is what the app
    knows; the lead's first message says so. The lead never delegates: its first submit_report is not kept but answered
    with the worker's entries merged into report.json, and its next one holds both."""
    monkeypatch.setattr(parallel, "KNOWNS_MODEL", "claude-opus-5-5")
    lead = [submits(), submits(file="report.json")]
    handle, client = analyze(tarragon, lead, {parallel.KNOWN_NAME: [returns("k", ("compound", METHANOL))]})
    outcome = handle.result(60)
    assert outcome["status"] == "finished", outcome["message"]
    lead_requests = [request for request in client.requests if task_of(request)[0] is None]
    told = lead_requests[0]["messages"][0]["content"]
    assert told[-1] == {"type": "text", "text": parallel.TOLD.format(names="Methanol (residual of the NMR solvent)")}
    known, = by_worker(client)[parallel.KNOWN_NAME]
    assert known["model"] == "claude-opus-5-5" and len(known["messages"]) == 1
    opening = known["messages"][0]["content"]
    assert opening[:-1] == told[:-1]   # the run's first message, without what the lead was told
    assert opening[-1]["text"].startswith(parallel.EARLY[:40]) and '"unit": ""' in opening[-1]["text"] and "S2 HSQC 1H -0.005, 13C +0.726 on residual methanol" in opening[-1]["text"]
    task = task_of(known)[0]
    assert task["known"] and task["entries"] == [{"kind": "compound", "name": "Methanol (residual of the NMR solvent)", "smiles": "CO"}]
    # merged before the first report was checked: that one is not kept, the next holds the lead's and the worker's entries
    merged, = results(lead_requests[1])
    assert merged["content"].startswith("Not kept yet:") and KNOWN_LINE in merged["content"] and "is_error" not in merged
    early = outcome["early"]
    assert early["merged"] == "at the first report" and early["worker"]["status"] == "returned" and early["at_seconds"] < 5
    assert early["open_items"] == 1 and outcome["delegations"] == []
    assert [(item["final"], item.get("knowns_merged")) for item in outcome["submissions"]] == [(False, True), (True, None)]
    assert [item["name"] for item in outcome["submissions"][1]["report"]["compounds"]] == ["Ethyl acetate", "Methanol (residual of the NMR solvent)"]
    assert early["worker"]["dollars"] > 0 and outcome["input_tokens"] == 1000 * len(client.requests)
    assert not list(handle._built["folder"].parent.glob(handle._built["folder"].name + "-r*"))


def test_with_the_knowns_worker_a_known_task_is_refused_and_its_entries_join_the_round(tarragon, app, monkeypatch):
    monkeypatch.setattr(parallel, "KNOWNS_MODEL", "claude-opus-5-5")
    lead = [delegates("d1", tasks=[dict(TASKS[0], known=True), TASKS[1]]), delegates("d2"), submits(file="report.json")]
    workers = {"Ethyl acetate": [returns("w", ("compound", COMPOUND))], "Unknown A": [returns("u", ("unknown", UNKNOWN))],
               parallel.KNOWN_NAME: [Turn([ask("p", "run_python", code="print(1)")], "tool_use"), returns("k", ("compound", METHANOL))]}
    handle, client = analyze(tarragon, lead, workers)
    outcome = handle.result(60)
    lead_requests = [request for request in client.requests if task_of(request)[0] is None]
    refused, = results(lead_requests[1])
    assert refused["is_error"] and refused["content"] == parallel.KNOWN_STARTED
    entries, basis = app.merged[0]
    assert basis == BASIS and [item["entry"]["name"] for item in entries] == ["Ethyl acetate", "Unknown A", "Methanol (residual of the NMR solvent)"]
    told, = results(lead_requests[2])
    assert KNOWN_LINE in told["content"] and len(app.merged) == 1
    assert outcome["early"]["merged"] == "with the round" and outcome["delegations"][0]["open_items"] == 1
    assert [item["final"] for item in outcome["submissions"]] == [True] and outcome["status"] == "finished"


def test_a_cancel_stops_the_knowns_worker_with_the_lead(tarragon, monkeypatch):
    monkeypatch.setattr(parallel, "KNOWNS_MODEL", "claude-opus-5-5")
    lead, known = Turn([block("text", text="...")], "end_turn", wait=True), Turn([block("text", text="...")], "end_turn", wait=True)
    handle, client = analyze(tarragon, [lead], {parallel.KNOWN_NAME: [known]})
    end = time.monotonic() + 30
    while not by_worker(client) and time.monotonic() < end:
        time.sleep(.05)
    handle.cancel()
    outcome = handle.result(30)
    assert outcome["status"] == "cancelled" and known.closed.is_set() and lead.closed.is_set()
    assert outcome["early"]["worker"]["status"] == "cancelled" and outcome["early"]["merged"] is None
    assert not list(handle._built["folder"].parent.glob(handle._built["folder"].name + "-r*"))


def test_the_saved_record_keeps_the_small_crude_count(tarragon, monkeypatch):
    """small_crude_entries (and the early worker's record) reach the record saved in the store, from which the cutoff
    is refit."""
    monkeypatch.setattr(parallel, "FEWEST_ENTRIES", 3)
    handle, client = analyze(tarragon, [delegates(), submits(file="report.json")], {})
    handle.result(60)
    saved = detailed.latest(tarragon)
    assert saved["small_crude_entries"] == 2 and "early" in saved
