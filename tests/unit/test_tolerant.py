"""The tolerant rule: Not found only where a compound is excluded; else Possibly, saying why."""
from reactionnmr import evidence_table, result_text

FLOOR = {"kind": "HSQC", "least_fraction": .03, "against": "p", "sentence": "This HSQC would show a compound only above about 3 % of P (per CH)."}


def missing(**extra):
    row = {"candidate_id": "c", "eligible": True, "distinct": {"status": "not_found", "seen": [], "near": [],
           "missing": [{"kind": "HSQC", "position": [7.1, 128.]}], "shares_with": [], "shares_with_names": [], "assigned": []}}
    row["distinct"].update(extra.pop("distinct", {}))
    row.update(extra)
    return row


def test_other_evidence_or_an_insensitive_spectrum_or_no_floor_leaves_it_possible():
    seen = missing(distinct={"floor": FLOOR, "seen": [{"kind": "HSQC", "position": [3.8, 55.], "peak": [3.81, 55.2]}]})
    state, reason = result_text.result(seen)
    assert state == "tentative" and "1 of its predicted signal has a peak (HSQC)" in reason and "Not excluded" in reason
    assert result_text.result(missing(distinct={"floor": FLOOR}, lcms_overruled={"sentence": "x"}))[0] == "tentative"
    blind = dict(FLOOR, least_fraction=.81, sentence="This HSQC would show a compound only above about 81 % of P (per CH).")
    state, reason = result_text.result(missing(distinct={"floor": blind}))
    assert state == "tentative" and reason.startswith("Not seen in a spectrum too insensitive to show it")
    assert result_text.result(missing())[0] == "tentative"   # no limit known: not excluded


def test_the_block_reads_in_two_or_three_lines_word_and_why_first():
    block = {"name": "X", "word": "Possibly", "why": "Not seen in a spectrum too insensitive to show it.", "seen": [
        {"kind": "1H", "predicted": 7.2, "observed": 7.21, "how": "own type d"}],
        "not_seen": [{"kind": "HSQC", "predicted": [7.1, 128.], "limit": "81 % of P", "hidden_by": None}],
        "bound": None, "amount": {"value": .1, "against": "P"}, "partners": ["Y"]}
    lines = evidence_table.lines(block)
    assert lines[0] == "X: Possibly. Not seen in a spectrum too insensitive to show it." and len(lines) == 3
    assert "not seen: HSQC 7.1/128 (limit 81 % of P)" in lines[1] and "amount 0.1 per P" in lines[2]


def test_a_19f_signal_is_credited_by_its_id_and_one_bad_block_does_not_blank_the_table(monkeypatch):
    row = missing(fluorine={"status": "found", "signals": ["F5", "F9"]})
    block = evidence_table._block(row, {"c": "C"}, {}, None, {"F5": -167.92})
    fluorine = [item for item in block["seen"] if item["kind"] == "19F"]
    assert fluorine == [{"kind": "19F", "predicted": None, "observed": -167.92, "how": "line of its kind (F5)"},
                        {"kind": "19F", "predicted": None, "observed": None, "how": "line of its kind (F9)"}]   # an id not in the table
    assert evidence_table.lines(block)[1].startswith("seen: 19F -167.92 (line of its kind (F5))")   # rarer kinds lead
    import reactionnmr.screening_workflow as workflow
    screen = {"results": [dict(missing(), candidate_id="a"), dict(missing(), candidate_id="b")]}
    monkeypatch.setattr(workflow, "saved_screen", lambda store, sample_id: screen)

    class Store:
        def list(self, kind, **_):
            return [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}] if kind == "candidate" else []
    real = evidence_table._block
    monkeypatch.setattr(evidence_table, "_block", lambda row, *args: (_ for _ in ()).throw(ValueError("bad")) if row["candidate_id"] == "a" else real(row, *args))
    found = evidence_table.table(Store(), "t")
    assert found["a"]["problem"].startswith("its evidence could not be read (ValueError: bad)") and found["b"]["name"] == "B"
    assert evidence_table.lines(found["a"]) == ["A: its evidence could not be read (ValueError: bad)."]
