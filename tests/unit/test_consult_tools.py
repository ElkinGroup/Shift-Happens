"""The tools a model's requests run (consult_tools) and Quick analysis (consult.two_pass: one call, a second where
the reply asks for measurements), driven by a stub client: no request leaves this computer."""
import json
import re
from types import SimpleNamespace

import pytest

from reactionnmr import consult, consult_tools
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture
def example(tmp_path, monkeypatch):
    # the tarragon example, with no signal taken for a known's side line by knowns.explained
    monkeypatch.setattr("reactionnmr.knowns.explained", lambda store, sample, screen=None: [])
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


class Turn:
    """One streamed request: its text pieces and its final message."""

    def __init__(self, content, stop_reason, tokens=(1000, 200)):
        self.final = SimpleNamespace(content=content, stop_reason=stop_reason,
                                     usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))
        self.text_stream = [item.text for item in content if item.type == "text"]
        self.request_id = "req"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.final

    def close(self):
        pass


class Client:
    def __init__(self, turns):
        self.requests, self._turns = [], list(turns)
        self.messages = SimpleNamespace(stream=self.stream)

    def stream(self, **request):
        self.requests.append(json.loads(json.dumps(request, default=lambda value: vars(value))))   # as sent then
        return self._turns.pop(0)


ZOOM = {"tool": "zoom_1h", "arguments": {"spectrum": "S1", "low_ppm": 2.1, "high_ppm": 2.25}}


def answer(*compounds, **beside):
    """A Quick analysis reply: its compounds table and what stands beside it."""
    return json.dumps({"findings": "f", "unit": compounds[0]["label"] if compounds else "", "compounds": list(compounds),
                       "ruled_out": [], "ledger": [], "next_experiment": "", **beside})


def said(*replies, tokens=(1000, 200)):
    return Client([Turn([block("text", text=reply)], "end_turn", tokens) for reply in replies])


def test_quick_analysis_is_one_call_with_the_pictures_and_alike_by_key_and_by_paste(example):
    """One call with the spectrum pictures and the peak tables; by key or by copy and paste alike."""
    controller = AnalysisController(example)
    label = consult.packet(example)["listed"][0]["label"]
    reply = answer({"label": label, "word": "Likely", "amount": 1.0, "why": "its 10.0 s"},
                   ledger=[{"signal": "S1 2.17", "is": "a spinning sideband"}], next_experiment="a COSY")
    text = consult.quick_prepare(controller)["text"]   # what the paste route shows
    client = said(reply, tokens=(1500, 300))
    kept = consult.two_pass(controller, "key", client=client)
    only, = client.requests   # exactly one call
    content = only["messages"][0]["content"]
    assert len(content) > 1 and all(part["type"] == "image" for part in content[:-1])   # the pictures, then the question
    assert content[-1] == {"type": "text", "text": text} and kept["questions"] == [text]
    assert only["output_config"] == {"effort": consult.QUICK_EFFORT} and only["model"] == consult.QUICK_MODEL
    # the requests it may add beside its answer, and the tools with the form of their arguments: from "standard" alone
    # a reply passed the standard's label and the request failed
    assert '"more_requests": [{"tool": "...", "arguments": {}, "would_change": "C5' in text and "- fit_multiplet(" in text
    assert "- amount(spectrum, standard: {low_ppm, high_ppm, hydrogens}, windows: [{low_ppm, high_ppm, hydrogens}], baseline, residual?)" in text
    assert "windows: [{low_ppm, high_ppm}]" in text and "signals: [{ppm, multiplicity, hydrogens?}]" in text
    assert kept["more_requests"] == [] and kept["statuses"] == ["answered"]
    assert kept["dollars"] == pytest.approx(consult.price(1500, 300, consult.QUICK_MODEL))
    assert kept["ledger"] == [{"signal": "S1 2.17", "is": "a spinning sideband"}] and kept["next_experiment"] == "a COSY"
    record = example.list("consultation")[-1]
    assert record["judged"][0]["word"] == "Likely" and record["two_pass"]["replies"] == [reply]
    assert consult.quick_apply(controller, reply)["compounds"] == kept["compounds"]   # the pasted reply is kept the same way


def test_a_second_call_comes_only_where_the_reply_names_a_word_a_measurement_may_change(example):
    """The first reply is the answer; the app measures and asks once more only where the reply names
    a measurement that would change a word (asked for more measurements alone, every reply took the extra
    turn). Never a third call."""
    controller = AnalysisController(example)
    label = consult.packet(example)["listed"][0]["label"]
    row = {"label": label, "word": "Likely", "amount": 1.0, "why": "its 2.17"}
    zoom = dict(ZOOM, would_change=f"{label} Likely to Found")
    reply1 = answer(row, next_experiment="a COSY",
                    more_requests=[zoom, {"tool": "erase_everything", "arguments": {}, "would_change": "x"}])
    reply2 = answer(dict(row, word="Found", why="its chain"), next_experiment="an HMBC")
    client = Client([Turn([block("text", text=reply)], "end_turn", (1000 * number, 100)) for number, reply in enumerate((reply1, reply2), 1)])
    pasted = consult.quick_second(controller, reply1)   # the paste route's second text, before a reply is applied
    kept = consult.two_pass(controller, "key", client=client)
    first, second = client.requests   # two calls, one conversation
    assert [message["role"] for message in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][0] == first["messages"][0] and second["messages"][1]["content"] == reply1
    text2 = second["messages"][2]["content"]
    assert text2 == kept["questions"][1] and "R1 zoom_1h" in text2 and "S1 1H, 2.100 to 2.250 ppm:" in text2
    assert "erase_everything" not in text2 and [item["tool"] for item in kept["more_requests"]] == ["zoom_1h"]
    assert kept["statuses"] == ["answered"] * 2 and kept["dollars"] == pytest.approx(consult.price(3000, 200, consult.QUICK_MODEL))
    # the second reply is the one kept; each call is on the record with its question's size, and both replies
    record = example.list("consultation")[-1]
    assert kept["next_experiment"] == "an HMBC" and record["judged"][0]["word"] == "Found"
    assert [line["pass"] for line in record["calls"]] == [1, 2] and record["two_pass"]["replies"] == [reply1, reply2]
    assert [line["input_tokens"] for line in record["calls"]] == [1000, 2000]
    assert [line["asked_chars"] for line in record["calls"]] == [len(question) for question in kept["questions"]]
    assert all(line["prepared_seconds"] >= 0 and line["effort"] == consult.QUICK_EFFORT for line in record["calls"])
    assert pasted == text2   # the same by both routes
    # a second reply that asks again gets no third call; one that holds no answer leaves the first standing
    client = said(reply1, reply1)
    kept = consult.two_pass(controller, "key", client=client)
    assert len(client.requests) == 2 and kept["next_experiment"] == "a COSY"
    consult.two_pass(controller, "key", client=said(reply1, "The results change nothing."))
    assert example.list("consultation")[-1]["judged"][0]["word"] == "Likely"
    # no second call where it names no word; at most MOST_MORE requests are read
    assert consult.more_requests(answer(row, more_requests=[dict(ZOOM, would_change="")])) == []
    assert len(consult.more_requests(answer(row, more_requests=[zoom] * 5))) == consult.MOST_MORE
    assert len(consult.two_pass(controller, "key", client=said(answer(row)))["statuses"]) == 1


def test_a_reply_cannot_make_the_app_run_code(example, tmp_path):
    """Quick analysis by key and by paste: run_python is not on the menu, and a reply that names it has that request
    left out, so no second call is made for it and nothing is run."""
    controller = AnalysisController(example)
    label = consult.packet(example)["listed"][0]["label"]
    marker = tmp_path / "marker.txt"
    code = {"tool": "run_python", "arguments": {"code": f"open(r'{marker}', 'w').write('ran')"}, "would_change": f"{label} Likely to Found"}
    reply = answer({"label": label, "word": "Likely", "amount": 1.0, "why": "its 2.17"}, more_requests=[code])
    assert "run_python" not in consult.quick_prepare(controller)["text"]
    assert consult.more_requests(reply) == [] and "(nothing could be run)" in consult.quick_second(controller, reply)
    client = said(reply)
    assert consult.two_pass(controller, "key", client=client)["statuses"] == ["answered"] and len(client.requests) == 1
    assert not marker.exists()


def test_a_call_that_gives_no_answer_is_recorded_and_changes_no_word(example):
    controller = AnalysisController(example)
    kept = consult.two_pass(controller, "key", client=said("I cannot read these spectra."))
    record = example.list("consultation")[-1]
    assert kept["compounds"] == [] and kept["added"] == [] and record["judged"] == []
    assert "nothing was changed" in record["message"]


def test_a_reply_that_stops_inside_its_table_is_recorded_as_what_it_is_and_changes_no_word(example):
    """A reply cut off at its length limit, declined part-way or pasted in part holds a part of the compounds table.
    The compounds it had not reached are not left out by it, so none of them is called Not found."""
    controller = AnalysisController(example)
    labels = [item["label"] for item in consult.packet(example)["listed"]]
    whole = answer(*({"label": label, "word": "Found", "amount": 1.0, "why": "its signals"} for label in labels))
    part = whole[:whole.index('{"label": "%s"' % labels[1]) + 12]   # it stops inside the second row
    for reason, status in (("max_tokens", "cut off"), ("refusal", "declined")):
        kept = consult.two_pass(controller, "key", client=Client([Turn([block("text", text=part)], reason)]))
        record = example.list("consultation")[-1]
        assert kept["statuses"] == [status] and record["status"] == status
        assert kept["compounds"] == [] and kept["added"] == [] and record["judged"] == []
    consult.quick_apply(controller, part)   # pasted in part
    record = example.list("consultation")[-1]
    assert record["status"] == "unreadable" and "nothing was changed" in record["message"] and record["judged"] == []
    # the whole table, cut off after it closed, is still that of a call that did not end on its own
    consult.two_pass(controller, "key", client=Client([Turn([block("text", text=whole + " The table"), ], "max_tokens")]))
    assert example.list("consultation")[-1]["judged"] == []
    # a second call cut off inside its table leaves the first call's whole answer standing
    row = {"label": labels[0], "word": "Likely", "amount": 1.0, "why": "its 2.17"}
    first = answer(row, more_requests=[dict(ZOOM, would_change=f"{labels[0]} Likely to Found")])
    second = answer(dict(row, word="Found"), {"label": labels[1], "word": "Found", "amount": .5, "why": "its signals"})
    client = Client([Turn([block("text", text=first)], "end_turn"),
                     Turn([block("text", text=second[:second.index('{"label": "%s"' % labels[1]) + 12])], "max_tokens")])
    kept = consult.two_pass(controller, "key", client=client)
    record = example.list("consultation")[-1]
    assert kept["statuses"] == ["answered", "cut off"] and record["judged"][0]["word"] == "Likely"
    # and the whole table of a call that ended on its own gives every row its word
    consult.two_pass(controller, "key", client=said(whole))
    assert [row["word"] for row in example.list("consultation")[-1]["judged"]] == ["Found"] * len(labels)


def test_the_reply_s_word_leads_for_what_it_adds_and_what_it_rules_out_is_not_listed(example, monkeypatch):
    """On a real crude the re-comparison showed Found for a phosphine imide the reply called
    Possibly, and Found for a kept ester the reply put under ruled_out."""
    from reactionnmr import sheet
    from reactionnmr.batch import _or_none
    controller = AnalysisController(example)
    data = consult.packet(example)
    data["suggestions"] = [{"label": "K1", "id": "s1", "name": "Esterification product", "smiles": "CC(=O)OC(C)C", "note": "", "source": ""},
                           {"label": "K2", "id": "s2", "name": "1-butanol", "smiles": "CCCCO", "note": "", "source": ""}]
    asked = []
    monkeypatch.setattr(sheet, "keep_suggestions", lambda controller, labels, session=None, shown=None: asked.extend(labels) or {
        label: _or_none(controller, {"text": {"K1": "CC(=O)OC(C)C", "K2": "CCCCO"}[label], "name": label, "origin": "suggested by the app"})
        for label in labels})
    unit = data["listed"][0]
    reply = answer({"label": unit["label"], "word": "Found", "amount": 1.0, "why": "its 10.0 s"},
                   {"label": "N-tosyl triphenylphosphine imide", "smiles": "Cc1ccc(S(=O)(=O)N=P(c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
                    "name": "N-tosyl triphenylphosphine imide", "word": "Possibly", "amount": .9, "from": "2.315 s (3 H)", "why": "tolyl H 6.99"},
                   {"label": "K2", "word": "Likely", "amount": .1, "why": "its 3.64 t"},
                   {"label": "K1", "word": "Possibly", "amount": .1, "why": "a septet"},
                   {"label": "acetone", "smiles": "CC(C)=O", "name": "acetone", "word": "Possibly", "amount": .1, "why": "2.17 s"},
                   ruled_out=[{"compound": "isopropyl acetate (K1)", "bound": "no septet at 5.00"},
                              {"compound": "acetone", "bound": "no singlet at 2.17"}])
    kept = consult.quick_apply(controller, reply, data=data)
    assert asked == ["K2"] and kept["keep"] == ["K2"]   # the ruled-out suggestion is not kept
    names = {item["id"]: item["name"] for item in example.list("candidate")}
    assert sorted(names[identifier] for identifier in kept["added"]) == ["K2", "N-tosyl triphenylphosphine imide"]   # acetone: ruled out
    imide_id = next(identifier for identifier in kept["added"] if names[identifier] == "N-tosyl triphenylphosphine imide")
    # after the re-comparison (here its result stood in for) the reply's word and amount lead, the rule's on hover
    shown = consult.lead_result(example, imide_id, {"word": "Found", "state": "found", "reason": "its signals"})
    assert shown["word"] == "Possibly" and shown["source"] == consult.SOURCE_REPLY and shown["rule_word"] == "Found"
    assert consult.judged_line(example, imide_id)["amount"] == .9 and consult.judged_line(example, imide_id)["per_id"] == unit["id"]
    assert next(item for item in kept["compounds"] if item["id"] == imide_id)["word"] == "Possibly"
    butanol = next(identifier for identifier in kept["added"] if names[identifier] == "K2")
    assert consult.judged_line(example, butanol)["word"] == "Likely"   # a kept suggestion judged by its K label
    # a ruled-out structure that is listed already reads Not found, the reply its source
    ester = _or_none(controller, {"text": "CC(=O)OC(C)C", "name": "isopropyl acetate", "origin": "drawn"})
    consult.quick_apply(controller, reply)
    line = consult.judged_line(example, ester)
    assert line["word"] == "Not found" and line["why"] == "ruled out: no septet at 5.00"
    assert consult.lead_result(example, ester, {"word": "Found", "state": "found", "reason": ""})["word"] == "Not found"


def test_a_run_after_spectra_were_added_continues_the_earlier_result_and_marks_what_changed(example, monkeypatch):
    """When an experiment already analyzed gains spectra, the next run has the earlier results and continues from
    them. Still one call; the earlier record stays and the new one refers to it."""
    from reactionnmr import sheet
    controller = AnalysisController(example)
    label = consult.packet(example)["listed"][0]["label"]

    def replies(**change):
        return said(answer(dict({"label": label, "word": "Likely", "amount": .3, "why": "its HSQC pair"}, **change), next_experiment="an HMBC"))

    monkeypatch.setattr(sheet, "new_information", lambda store: {"since": "", "added": []}, raising=False)
    consult.two_pass(controller, "key", client=replies())   # the earlier result: nothing new then
    earlier = example.list("consultation")[-1]
    assert "continues" not in earlier["two_pass"]
    monkeypatch.setattr(sheet, "new_information", lambda store: {"since": earlier["id"], "added": [{"kind": "HSQC"}]}, raising=False)
    client = replies(change="changed")
    kept = consult.two_pass(controller, "key", client=client)
    text, = kept["questions"]   # still exactly one call
    assert f"THIS RUN CONTINUES AN EARLIER ANALYSIS of this sample: HSQC was added since the analysis of {earlier['created_at'][:16]}" in text
    assert f"  {label}: Likely, 0.3" in text and '"change": "unchanged" or "changed"' in text   # the earlier conclusions
    assert kept["continues"] == earlier["id"] and kept["changed"] == [label]
    record = example.list("consultation")[-1]
    assert record["id"] != earlier["id"] and record["judged"][0]["change"] == "changed"
    assert example.get("consultation", earlier["id"])["judged"]   # the earlier record stays


def test_the_question_is_built_once_the_app_s_search_has_ended_and_lists_its_suggestions(example):
    """The one question waits for the app's search for structures that explain what is left, so its
    suggestions are in it and are kept by their labels; stopped, nothing is sent or kept."""
    import threading
    import time
    from reactionnmr.headless import SUGGESTION
    from reactionnmr.models import new_id
    controller = AnalysisController(example)
    for record in example.list(SUGGESTION):   # the last analysis's went as this one started
        example.delete(SUGGESTION, record["id"])
    analysed = threading.Event()

    def searched():
        with Store(example.path) as store:
            for smiles in ("CC(C)O", "CCCCO"):
                store.put(SUGGESTION, {"id": new_id(), "smiles": smiles, "name": smiles, "note": "", "source": "candidate pool",
                                       "state": "waiting", "molblock": "", "svg": ""})
        analysed.set()
    threading.Timer(.5, searched).start()
    started = time.monotonic()
    client = said(answer({"label": "K2", "word": "Likely", "amount": .1, "why": "its 3.64 t"}))
    kept = consult.two_pass(controller, "key", client=client, analysed=analysed)
    text, = kept["questions"]
    assert time.monotonic() - started >= .5 and "- K2: CCCCO  SMILES: CCCCO" in text
    butanol = next(item for item in example.list("candidate") if item["smiles"] == "CCCCO")
    assert butanol["id"] in kept["added"] and kept["keep"] == ["K2"] and butanol["origin"] == "suggested by the app"
    records, client = len(example.list("consultation")), said(answer())
    assert consult.two_pass(controller, "key", client=client, analysed=threading.Event(), cancelled=lambda: True) is None
    assert len(example.list("consultation")) == records and client.requests == []   # stopped: nothing sent or kept


def test_a_set_judged_together_by_quick_analysis_gives_its_amount_with_each_member(example):
    controller = AnalysisController(example)
    first, second = (item["label"] for item in consult.packet(example)["listed"][:2])
    kept = consult.quick_apply(controller, answer({"label": f"{first}/{second}", "word": "Likely", "amount": .85, "why": "shared doublets"}))
    assert [(item["word"], item["amount"], item["set"]) for item in kept["compounds"][:2]] == [("Likely", .85, [first, second])] * 2


def test_isomers_no_signal_tells_apart_are_judged_together_with_the_set_s_amount():
    """The rule: no choice between isomers by mechanism; a set shares one word and one amount."""
    reply = json.dumps({"listed_judged": [{"label": "C6/C10", "word": "Likely", "amount": .85, "why": "shared methyl doublets"},
                                          {"label": "C8", "word": "Possibly", "amount": .03, "why": "its own 0.776 d"}]})
    judged = consult.read_judged(reply, ["C6", "C8", "C10"])
    assert [(item["label"], item["word"], item["amount"]) for item in judged] == [("C6", "Likely", None), ("C10", "Likely", None),
                                                                                ("C8", "Possibly", .03)]
    assert judged[0]["set"] == ["C6", "C10"] and judged[0]["set_amount"] == .85 and "together with C6, C10: 0.85" in judged[0]["why"]


def test_each_tool_answers_from_the_experiment_and_a_wrong_call_is_said_to_the_model(example):
    said, failed = consult_tools.answer(example.path, "map_partners", {"spectrum": "S1", "ppm": 8.08})
    assert not failed and said
    said, failed = consult_tools.answer(example.path, "zoom_1h", {"spectrum": "S9", "low_ppm": 1, "high_ppm": 2})
    assert failed and said.startswith("zoom_1h failed: No spectrum S9; the spectra are S1")
    assert consult_tools.answer(example.path, "zoom_1h", {"spectrum": "S1"})[1]   # missing arguments
    assert consult_tools.answer(example.path, "erase_everything", {}) == ("There is no tool erase_everything.", True)
    assert consult_tools.answer(example.path, "zoom_1h", '{"spectrum": "S1", "low_') == (
        "The arguments could not be read as JSON; ask again.", True)


def test_the_whole_map_table_and_a_stack_of_every_1h_spectrum_come_in_one_call_each(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        said, failed = consult_tools.answer(store.path, "map_table", {}, consult_tools.MOST_DETAILED)
        assert not failed and said.startswith("The C-H table of the reaction timepoint (") and "\n  H1 " in said
        said, failed = consult_tools.answer(store.path, "stack_1h", {"low_ppm": 3.2, "high_ppm": 3.9, "reference_low_ppm": .8, "reference_high_ppm": 1.0})
        picture = consult_tools.take_picture()
        assert not failed and said.splitlines()[1].startswith("S1 (") and "; ratio " in said and picture[:4] == b"\x89PNG"


def test_a_component_s_ions_are_read_as_lcms_components_gives_them(example, monkeypatch):
    # every component_spectrum request failed on real runs: the ions are dicts, not [m/z, mode, S/N]
    run = {"timepoint": "T1 (reaction)", "tolerance_da": .3, "components": [{
        "retention_time_min": 4.81, "uv": None, "neutral_mass": 172.1, "ionizes": True, "isotopes": None, "fragments": [],
        "mass_from": [{"mz": 173.1, "ion": "[M+H]+", "snr": 483.}],
        "ions": [{"mz": 173.1, "polarity": "+", "snr": 483., "height": 3.2e4, "signal": "MS +", "role": "family"}]}]}
    monkeypatch.setattr(consult, "_components", lambda store, data: [run])
    data = dict(consult.packet(example), lcms=[{"timepoint": "T1 (reaction)", "tolerance_da": .3}])
    said = consult_tools.component_spectrum(example, data, "T1", 4.8)
    assert said.startswith("4.81 min · no UV peak · neutral mass 172.1") and "ions: 173.1+ (S/N 483)" in said


def test_a_reply_s_looser_arguments_are_read(example):
    """Four deposited anthracene tubes: seven requests failed on the form of their arguments (windows as
    bare pairs, "mult")."""
    reply = answer(more_requests=[
        {"tool": "integrate", "arguments": {"spectrum": "S1", "windows": [[2.1, 2.25], [7.2, 7.6]], "baseline": "local"}, "would_change": "C1 to Found"},
        {"tool": "lookup_signals", "arguments": {"signals": [{"ppm": 2.17, "mult": "dd"}]}, "would_change": "C2 to Likely"}])
    text2 = consult.quick_second(AnalysisController(example), reply)
    assert "2.2500 to 2.1000 ppm: 1.0000" in text2 and "Lookup of 2.170 (dd) as one compound" in text2


def test_a_structure_no_molecule_can_have_is_refused_at_once_and_never_reaches_the_predictor():
    """The predictor tried the photodimer's impossible stereoisomer for 315 s, and every other
    prediction of the analysis waited behind it."""
    sent = []

    class Adapter:
        root = "stand-in"

        def predict_many(self, smiles, solvent, cancelled, progress=None):
            sent.append(list(smiles))
            return {"model": "stand-in", "failed": {}, "predicted": {text: {"source": {}} for text in smiles}}

    consult._kept.clear()
    real = "c1ccc2c(c1)[C@H]1c3ccccc3[C@@H]2[C@H]2c3ccccc3[C@@H]1c1ccccc12"
    impossible = "c1ccc2c(c1)[C@H]1c3ccccc3[C@H]2[C@H]2c3ccccc3[C@H]1c1ccccc12"
    answer = consult._predict_once(Adapter(), [impossible, real], "chloroform")
    assert sent == [[real]] and list(answer["predicted"]) == [real] and answer["failed"] == {impossible: consult.UNBUILDABLE}
    assert consult._predict_once(Adapter(), [impossible], "chloroform")["failed"] == {impossible: consult.UNBUILDABLE} and len(sent) == 1


def test_amount_bounds_gives_the_fit_s_amount_beside_what_the_peaks_allow(example, monkeypatch):
    """Both Claude modes may ask for it (the fit's amount with an honest range beside it)."""
    said, failed = consult_tools.answer(example.path, "amount_bounds", {"spectrum": "S1"})
    assert not failed and said.startswith("S1 1H, ") and consult_tools.BOUNDS_RECORD in said
    lines = {line.split(" ", 1)[0]: line for line in said.splitlines()[1:]}
    major, minor = (next(item for item in consult.packet(example)["listed"] if item["name"].startswith(name)) for name in ("DMC-2", "DMC-1"))
    line = lines[major["label"]]   # the two regioisomers share their peaks: neither must be there
    assert "fit 0." in line and "the peaks allow 0.00 to 1.00" in line and line.endswith(f"trades share with {minor['label']}")
    assert "a peak only it reaches" not in said
    said, failed = consult_tools.answer(example.path, "amount_bounds", {"spectrum": "S1", "unit": minor["label"]})
    assert not failed and f"per mol of {minor['label']}" in said
    from reactionnmr import regions
    real = regions.bounds   # made-up: as if a peak only the major isomer reaches kept it above zero
    monkeypatch.setattr(regions, "bounds", lambda *given, **options: dict(real(*given, **options), forced=[major["id"]]))
    said, failed = consult_tools.answer(example.path, "amount_bounds", {"spectrum": "S1"})
    forced = next(line for line in said.splitlines() if line.startswith(major["label"] + " "))
    assert not failed and ", above zero because a peak only it reaches must be explained" in forced
    assert consult_tools.answer(example.path, "amount_bounds", {"spectrum": "S1", "unit": "C99"})[1]   # said, not raised


def test_quick_analysis_judges_every_listed_compound_and_its_word_leads_where_the_rule_decided_too(example):
    """Like the Analysis: the rule's Found oxanthrone stood, and was the unit, while the reply doubted it."""
    from reactionnmr import tubes
    controller, data = AnalysisController(example), consult.packet(example)
    decided = next(item for item in data["listed"] if item["word"] in ("Found", "Not found"))
    assert "judge every entry" in consult.quick_prepare(controller)["text"]
    other = "Possibly" if decided["word"] == "Found" else "Found"
    kept = consult.quick_apply(controller, answer({"label": decided["label"], "word": other, "amount": None, "why": "its signal is shared"}))
    row = next(item for item in kept["compounds"] if item["id"] == decided["id"])
    assert row["word"] == other and row["source"] == consult.SOURCE_REPLY
    state = "found" if decided["word"] == "Found" else "not_found"
    shown = consult.lead_result(example, decided["id"], {"word": decided["word"], "state": state, "reason": ""})
    assert shown["word"] == other and shown["source"] == consult.SOURCE_REPLY and shown["rule_word"] == decided["word"]
    assert consult.reading(example, decided["id"])["lead"] == "reply"
    assert (decided["id"] in tubes.gather(example)["found"]) == (other == "Found")   # the unit is chosen from the shown words


def test_a_structure_with_boron_is_predicted_by_nmrnet_as_the_app_s_own_pipeline_does(monkeypatch):
    """Two borylation runs: three candidate checks came back "CSP5 has no trained element token for: B"."""
    sent, asked = [], []

    class Adapter:
        root = "stand-in"

        def predict_many(self, smiles, solvent, cancelled, progress=None):
            sent.append(list(smiles))
            return {"model": "stand-in", "failed": {}, "predicted": {text: {"source": {"by": "CSP5"}} for text in smiles}}

    def nmrnet(smiles, solvent):
        asked.append((smiles, solvent))
        if "n" in smiles:   # the pyridyl one
            raise RuntimeError("NMRNet candidate coverage excludes Xx.")
        return {"source": {"by": "NMRNet"}}

    monkeypatch.setattr(consult, "_nmrnet_entry", nmrnet)
    consult._kept.clear()
    ester, pyridyl, plain = "CC1(C)OB(c2ccccc2)OC1(C)C", "CC1(C)OB(c2cccnc2)OC1(C)C", "CC(=O)c1ccccc1"
    answer = consult._predict_once(Adapter(), [ester, plain, pyridyl], "chloroform")
    assert sent == [[plain]] and asked == [(ester, "chloroform"), (pyridyl, "chloroform")]          # boron never reaches CSP5
    assert answer["predicted"] == {ester: {"source": {"by": "NMRNet"}}, plain: {"source": {"by": "CSP5"}}}
    assert answer["failed"] == {pyridyl: "NMRNet candidate coverage excludes Xx."}                 # said for that structure alone
    consult._predict_once(Adapter(), [ester], "chloroform")
    assert len(asked) == 2                                                                         # kept: not predicted a second time


def a_map():
    """A made-up HSQC: a huge peak with its ridge along the row and a foot beside it, a small peak riding on that foot,
    a small peak in the ridge's row far along it, and one of its own in a quiet place."""
    import numpy as np
    x, y = np.linspace(9., 0., 181), np.linspace(150., 0., 151)     # 0.05 ppm by 1 ppm a point
    values = np.random.default_rng(3).normal(0., 1., (len(y), len(x)))
    place = lambda h, c: (int(np.argmin(np.abs(y - c))), int(np.argmin(np.abs(x - h))))   # noqa: E731
    row, column = place(2.0, 21.)
    values[row, :] += 12.                                             # the ridge: the whole row raised
    for step in range(1, 40):
        values[row, column + step] += 150. / step                    # the foot, falling away along the row
        values[row, column - step] += 150. / step
    values[row, column] = 9000.
    values[place(2.3, 21.)] += 80.                                   # a real peak riding on the foot
    values[place(7.0, 21.)] += 90.                                   # a real peak in the ridge's row, away from the foot
    values[place(6.0, 110.)] += 40.                                  # a real peak in a quiet place
    return (x, y), values, 1.


def test_a_cross_peak_is_judged_against_its_row_its_column_and_its_surroundings(monkeypatch):
    """Sixteen crude maps: the earlier label called 12 of 101 real cross-peaks a ridge, because a far taller
    peak stood somewhere in their row; and a peak riding on the foot of a huge one read 36 times the noise where it
    stands 10 above that foot."""
    import numpy as np
    from reactionnmr import map_artifacts
    monkeypatch.setattr(consult, "_arrays", lambda store, experiment_id: a_map())
    monkeypatch.setattr(consult_tools, "_reference", lambda store, found: "as stored")
    data = {"spectra": [{"label": "S4", "kind": "HSQC", "isotopes": ["1H", "13C"], "experiment_id": "e"}]}
    assert map_artifacts.stands_out(36., 4., 2., 1.) and not map_artifacts.stands_out(36., 14., 2., 1.)
    size = np.abs(a_map()[1])
    x, y, _, peaks = consult_tools._map_peaks(None, data["spectra"][0])
    found = {(round(h, 1), round(c)) for h, c, *_ in peaks}
    assert {(2.0, 21), (2.3, 21), (7.0, 21), (6.0, 110)} <= found
    assert not any(abs(c - 21.) < .5 and round(h, 1) not in (2.0, 2.3, 7.0) for h, c, *_ in peaks)   # no maximum of the ridge or the foot
    riding = next(peak for peak in peaks if round(peak[0], 1) == 2.3 and round(peak[1]) == 21)
    assert riding[2] > 105 and 55 < riding[3] < 95        # as read it is the foot's height too; above its surroundings, its own
    said = consult_tools.cross_peak_at(None, data, 7.0, 22.)
    assert "cross-peak 7.000 / 21.00" in said and "% of random places of this map" in said
    assert "no cross-peak" in consult_tools.cross_peak_at(None, data, 4.0, 60.)
    window = consult_tools.read_map(None, data, "S4", 6.5, 8.5, 15., 30.)
    assert "7.000 / 21.00" in window.splitlines()[1] and "above its surroundings" in window.splitlines()[1]      # no longer "likely its ridge"
    assert all("a ridge or the foot of a taller peak" in line for line in window.splitlines()[2:])
    assert map_artifacts.above_surroundings(size, 0, 0) < 5
    # the partner lookup says the same height as the lookup at a place: above the foot, not with it
    (carbon, height, on_ridge), = consult.map_partners(a_map()[0], a_map()[1], 1., 2.3, "1H", False)
    assert round(carbon) == 21 and 55 < height < 95 and not on_ridge


def test_the_pieces_of_one_bond_cleavage_are_offered_as_a_pair_each_checked_by_the_app(monkeypatch):
    pairs = consult_tools.cleavage_pairs("CCOCc1ccccc1")        # benzyl ethyl ether: four bonds outside a ring
    assert ("Cc1ccccc1", "CCO") in pairs and ("COCc1ccccc1", "C") in pairs and len(pairs) == 4
    assert consult_tools.cleavage_pairs("c1ccccc1") == [] and consult_tools.cleavage_pairs("not a structure") == []
    monkeypatch.setattr(consult, "_produced", lambda *given: {"spectra": [{"items": [
        {"id": "M1", "ppm": 2.31, "multiplicity": "s"}, {"id": "M2", "ppm": 2.83, "multiplicity": "s", "owner": {"kind": "known", "name": "x"}}]}]}
        if given[:2] == ("signal_table", "table") else {})
    monkeypatch.setattr(consult_tools, "predict_shifts", lambda store, data, smiles: "1H (chloroform): 2.30, 7.20" if smiles == "Cc1ccccc1" else "1H (chloroform): 2.85")
    monkeypatch.setattr(consult_tools, "_pairs_in_map", lambda store, data, smiles: "")

    class Kept:
        def list(self, kind):
            return [{"sample_id": "s"}]
    data = {"listed": [{"label": "C1", "id": "a", "smiles": "c1ccccc1", "word": "Found"}], "spectra": []}
    said = consult_tools.partners_of(Kept(), data, "CCOCc1ccccc1")
    assert "Cc1ccccc1: 1 of 2 predicted 1H shifts have an unclaimed signal within 0.15 ppm, 1 different signal (2.30 -> 2.310 s)" in said   # the app's own check
    assert "OCc1ccccc1: 0 of 1 predicted" in said                # its 2.83 line is a known's: not unclaimed
    assert "c1ccccc1 = C1 on the list (Found)" in said and "C (too small to look for)" in said
    assert said.splitlines()[-1].startswith("A piece is a proposal, never a result")
    with pytest.raises(ValueError):
        consult_tools.partners_of(Kept(), data, "c1ccccc1")


def test_the_units_of_each_starting_material_are_added_up_and_what_the_steps_released():
    """An imine from benzaldehyde and aniline, and benzyl alcohol beside it: who holds whose group, and the water lost."""
    class Kept:
        def list(self, kind):
            return [{"reactants": ["O=Cc1ccccc1", "Nc1ccccc1"], "products": []}] if kind == "reaction" else []
    data = {"listed": [{"label": "C1", "id": "a", "smiles": "O=Cc1ccccc1", "word": "Found"}, {"label": "C2", "id": "b", "smiles": "Nc1ccccc1", "word": "Found"},
                       {"label": "C3", "id": "c", "smiles": "C(=Nc1ccccc1)c1ccccc1", "word": "Found"}]}
    said = consult_tools.unit_ledger(Kept(), data, [{"compound": "C3", "amount": .5}, {"compound": "c1", "amount": .2}, {"compound": "OCc1ccccc1", "amount": .1}])
    lines = said.splitlines()
    assert lines[1] == "units of C1: C3 0.5 + C1 0.2 + OCc1ccccc1 0.1 = 0.8" and lines[2] == "units of C2: C3 0.5 = 0.5"
    assert "C3 (0.5) lost H2O each: 0.5 of that in all" in said and "OCc1ccccc1 (0.1) gained H2 each: 0.1 of that in all" in said
    assert consult_tools._units_held("c1ccccc1Br", "Brc1ccc(-c2ccc(Br)cc2)cc1", ["c1ccccc1Br"]) == 2      # a biaryl holds the arene twice
    with pytest.raises(ValueError):
        consult_tools.unit_ledger(Kept(), data, [])


def test_a_1h_15n_hmbc_is_read_for_the_claude_modes_and_never_compared(tmp_path):
    """No 15N shift is predicted: the map is listed and read by the tools, and the comparison leaves it out."""
    from reactionnmr.multispectral import hc_kind
    from reactionnmr.screening_workflow import capture_screen_inputs
    from tests.made_up_samples import bruker_2d, bruker_experiment

    sample = tmp_path / "crude"
    bruker_experiment(sample / "1", "1H", peaks=(7.26, 1.45))
    bruker_2d(sample / "2", "15N HMBC", cross_peaks=((1.45, 175.8),))
    with Store(tmp_path / "amide.rnmr") as store:
        added = AnalysisController(store).import_file(sample, notes=[])
        assert [(item["kind"], item["isotopes"]) for item in added] == [("1H", ["1H"]), ("15N HMBC", ["1H", "15N"])]
        assert hc_kind(added[1]) is None
        (left_out,) = [record for record in capture_screen_inputs(store)["coverage"] if record["kind"] == "15N HMBC"]
        assert left_out["status"] == "Excluded" and "no qualified screening method" in left_out["reason"]
        data = consult.packet(store)
        assert [(item["label"], item["kind"]) for item in data["spectra"]] == [("S1", "1H"), ("S2", "15N HMBC")]
        assert data["spectra"][1]["peaks"] == [] and "map_partners" in data["spectra"][1]["columns"]
        top = consult_tools.read_map(store, data, "S2", 1.3, 1.6, 150, 200).splitlines()[1]
        h, n = (float(value) for value in top.split(":")[0].split(" / "))
        assert abs(h - 1.45) < .02 and abs(n - 175.8) < 1.
        assert "S2 15N HMBC: nitrogens 17" in consult_tools.map_partners(store, data, "S1", 1.45)
        assert "\nS2: 15N HMBC, 400 MHz, CDCl3, timepoint T1 (Crude); 1H " in consult_tools.inventory(store, data)
        assert consult_tools.view(store, data, "S2", 1, 2, 150, 200).startswith("A picture of S2 15N HMBC")


def _predicted(smiles, shifts):
    """A prediction as CSP5's predict_many answers: its own molecule with hydrogens (ids "a<n>", a hydrogen
    "a<parent>:generated-H-<n>") and shifts by heavy-atom index of ``smiles`` as written: {"1H": {index: ppm}, "13C": ...}."""
    from rdkit import Chem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = [f"a{atom.GetIdx()}" if atom.GetAtomicNum() != 1 else f"a{atom.GetNeighbors()[0].GetIdx()}:generated-H-{atom.GetIdx()}"
           for atom in mol.GetAtoms()]
    hydrogens = {index: [name for name in ids if name.startswith(f"a{index}:")] for index in shifts["1H"]}
    return {"molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(mol), "atom_ids": ids},
            "source": {"bundle": {"resonances": {
                "1H": [{"shift_ppm": ppm, "atom_ids": [name]} for index, ppm in shifts["1H"].items() for name in hydrogens[index]],
                "13C": [{"shift_ppm": ppm, "atom_ids": [f"a{index}"]} for index, ppm in shifts["13C"].items()]}}}}


def _one_ch(smiles):
    """A prediction of ``smiles`` with one CH's shifts (7.5 / 128), as ``_predicted`` gives one."""
    from rdkit import Chem
    index = next(atom.GetIdx() for atom in Chem.MolFromSmiles(smiles).GetAtoms() if atom.GetSymbol() == "C" and atom.GetTotalNumHs())
    return _predicted(smiles, {"1H": {index: 7.5}, "13C": {index: 128.}})


def test_assign_reads_the_atom_order_of_the_predictor_s_own_molecule_not_of_the_smiles_it_was_given(example, monkeypatch):
    """Pass 1 wrote a structure as Brc1ccc(Cl)c(N)c1 and the canonical Nc1cc(Br)ccc1Cl was predicted
    in the same request, which answered both in the written atom order; assign numbered the atoms as the canonical
    SMILES does, so the shifts fell on other atoms and a carbon with no hydrogen and no 13C shift made it fail."""
    written = "Brc1ccc(Cl)c(N)c1"   # atom 6 is the carbon on N, 8 the CH between C-N and C-Br
    entry = _predicted(written, {"1H": {2: 6.76, 3: 7.07, 7: 4.10, 8: 6.92}, "13C": {1: 120.7, 2: 122.2, 3: 130.9, 4: 118.3, 6: 144.3, 8: 118.0}})
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {smiles[0]: entry}})
    said = consult_tools.assign(example, consult.packet(example), "Nc1cc(Br)ccc1Cl").splitlines()
    on_n = next(line for line in said if "predicted 13C 144.3" in line)
    assert on_n.startswith("C1 C (bonded to ") and "N): predicted 13C 144.3" in on_n   # the C-N carbon, no hydrogen
    between = next(line for line in said if "predicted 13C 118.0" in line)
    assert " CH (bonded to " in between and "1H 6.92" in between
    assert not any("failed" in line or "Wrong arguments" in line for line in said)


def test_a_fault_inside_a_tool_is_not_called_wrong_arguments(example, monkeypatch):
    """A TypeError inside assign reached the model as "Wrong arguments for assign", asking it to fix what was the app's."""
    def broken(store, data, smiles, brief=False):
        return 1. - None
    monkeypatch.setitem(consult_tools.RUN, "assign", broken)
    said, failed = consult_tools.answer(example.path, "assign", {"smiles": "CCO"})
    assert failed and said.startswith("assign failed: unsupported operand")
    said, failed = consult_tools.answer(example.path, "assign", {"smile": "CCO"})
    assert failed and said.startswith("Wrong arguments for assign:")


def test_assign_keeps_a_position_the_predictor_gave_no_carbon_shift_with_the_1h_signals_near_it(example, monkeypatch):
    """A formyl CH came back with a 1H shift and no 13C shift, and dropped out of the assignment
    with its 8.4 ppm singlet; a position no map shows lists the 1H signals near its predicted shift."""
    entry = _predicted("O=Cc1ccccc1", {"1H": {1: 7.7}, "13C": {2: 136.0}})   # benzaldehyde: atom 1 is the formyl C
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {smiles[0]: entry}})
    from reactionnmr import signal_table
    signal_table.build_table(example, example.list("analysis")[-1]["sample_id"])   # as an analysis leaves it
    said = consult_tools.assign(example, consult.packet(example), "O=Cc1ccccc1")   # benzaldehyde: atom 1 is the formyl C
    line = next(line for line in said.splitlines() if "predicted 13C none" in line)
    assert line.startswith("C") and " CH (bonded to" in line and "1H 7.70" in line and "1H signals near: 7.72 s" in line


def test_a_map_s_peaks_are_found_once_per_array_and_again_for_a_new_one(monkeypatch):
    """A sheet looked the same HSQC up seven times, 5 s each on a crude; a new processing is a new array."""
    first, second = a_map(), a_map()
    given, found = [first], []
    monkeypatch.setattr(consult, "_arrays", lambda store, experiment_id: given[0])
    real = consult_tools.map_peaks
    monkeypatch.setattr(consult_tools, "map_peaks", lambda *arguments: found.append(1) or real(*arguments))
    spectrum = {"experiment_id": "a map of this test"}
    once = consult_tools._map_peaks(None, spectrum)
    assert consult_tools._map_peaks(None, spectrum)[3] == once[3] and len(found) == 1
    given[0] = second
    assert consult_tools._map_peaks(None, spectrum)[3] == once[3] and len(found) == 2


def test_assign_lists_each_position_once_with_its_hmbc_and_cosy_values(example, monkeypatch):
    """A label after every value was a third of assign's answer (71 answers of six runs): each candidate
    names a position once with all its values, and the counts as n/m."""
    entry = _predicted("CCCO", {"1H": {0: .95, 1: 1.55, 2: 3.6}, "13C": {0: 10., 1: 26., 2: 64.}})
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {smiles[0]: entry}})

    def peaks(*pairs):
        return [{"ppm": h, "ppm2": c} for h, c in pairs]
    spectra = [{"label": "S2", "kind": "HSQC", "timepoint": "T1", "solvent": "chloroform", "peaks": peaks((3.6, 64.), (1.55, 26.), (.95, 10.))},
               {"label": "S3", "kind": "HMBC", "timepoint": "T1", "solvent": "chloroform", "peaks": peaks((3.6, 10.2), (3.6, 10.5))},
               {"label": "S4", "kind": "COSY", "timepoint": "T1", "solvent": "chloroform", "peaks": peaks((3.6, 1.55))}]
    monkeypatch.setattr(consult_tools, "_analyzed_spectra", lambda store, data: spectra)
    said = consult_tools.assign(example, consult.packet(example), "CCCO")
    # each end's hydrogens are two bonds from the middle carbon and three from the other end: two carbons expected
    assert re.search(r"^    HSQC 3\.600 / 64\.0( \[M\d+\])?: HMBC 1/2: C3 10\.2 10\.5; COSY C2 1\.55$", said, re.M), said
    assert re.search(r"^    HSQC 0\.950 / 10\.0( \[M\d+\])?: HMBC 0/2; no COSY$", said, re.M)


def test_assign_s_brief_candidate_names_the_carbons_its_hmbc_and_cosy_reach_and_a_missing_cosy():
    """Quick analysis's pass 2 lays ten proposals at once: in full they were over half its question and 18 of 117
    ran past the length cap. The brief line keeps which carbons are reached and how many of those expected."""
    line = consult_tools._brief_hsqc(7.401, 131.9, " [M126]", {"C7", "C3", "C11"}, 4, {"C6"}, True)
    assert line == "HSQC 7.401 / 131.9 [M126]: HMBC C3, C7, C11 (3/4); COSY C6"
    assert consult_tools._brief_hsqc(6.531, 121.0, "", set(), 4, set(), True) == "HSQC 6.531 / 121.0: HMBC none (0/4); no COSY"
    assert consult_tools._brief_hsqc(3.1, 40.0, "", {"C2"}, 1, set(), False) == "HSQC 3.100 / 40.0: HMBC C2 (1/1)"


def test_semicolon_batched_assign_and_predict_shifts(example, monkeypatch):
    """Passing semicolon-separated SMILES to assign and predict_shifts batches them cleanly."""
    e1 = _predicted("CCO", {"1H": {0: 1.25, 1: 3.72}, "13C": {0: 18.4, 1: 58.3}})
    e2 = _predicted("CC(=O)O", {"1H": {0: 2.10}, "13C": {0: 21.0, 1: 177.0}})
    lookup = {"CCO": e1, "CC(=O)O": e2}
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {s: lookup[s] for s in smiles if s in lookup}})
    ans_p, err_p = consult_tools.answer(example.path, "predict_shifts", {"smiles": "CCO; CC(=O)O"})
    assert not err_p and "[CCO]" in ans_p and "[CC(=O)O]" in ans_p
    ans_a, err_a = consult_tools.answer(example.path, "assign", {"smiles": "CCO; CC(=O)O"})
    assert not err_a and "=== CCO ===" in ans_a and "=== CC(=O)O ===" in ans_a
