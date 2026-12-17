"""Claims by signal type (step 3 of the data-first flow): a compound's own type, areas, the fallback and isomer tests."""
from reactionnmr import claims, result_text


def peak(ppm, multiplicity, hydrogens, group="CH3", coarse=None, ortho=False):
    j = [[6.5, 9.5]] if ortho else [[5.5, 8.5]] * {"s": 0, "d": 1, "t": 2, "q": 3}.get(multiplicity, 1)
    kind = None if multiplicity is None else {"multiplicity": multiplicity, "coarse": coarse or multiplicity, "hydrogens": hydrogens, "j_ranges": j}
    return {"ppm": ppm, "atom_ids": [f"a{ppm}"], "kind": kind, "loose": kind, "held": {ppm: hydrogens}, "hydrogens": hydrogens, "group": group}


def item(number, ppm, multiplicity, area):
    return {"id": f"M{number}", "ppm": ppm, "range_ppm": [ppm - .01, ppm + .01], "multiplicity": multiplicity, "area": area}


def built(monkeypatch, items, predicted, formulas=None, solvent=None):
    monkeypatch.setattr(claims, "_items", lambda store, experiment, place: items)
    monkeypatch.setattr(claims, "_predicted", lambda captured, eid, candidate, frequency: predicted[candidate["id"]])
    captured = {"candidates": [{"id": key} for key in predicted], "tolerances": {"1H": .2}, "formulas": formulas or {}}
    rows = [{"candidate_id": key, "eligible": True} for key in predicted]
    record = claims.build(None, captured, rows, [{"id": "h", "solvent": solvent, "axes": [{"frequency_mhz": 600.}]}])
    return {entry["candidate_id"]: entry for entry in record["compounds"]}, record


def test_a_singlet_where_every_isomer_has_a_doublet_is_its_own_and_reads_found(monkeypatch):
    items = [item(1, 0.92, "d", 300.), item(2, 1.09, "s", 30.), item(3, 2.12, "s", 400.), item(4, 1.70, "t", 22.)]
    same = {key: {"formula": "C10H18O"} for key in ("sm", "p")}
    entries, record = built(monkeypatch, items, {   # its ring CH2 triplet (2 H) holds the same per hydrogen as its methyl
        "sm": [peak(1.08, "s", 3), peak(2.10, "s", 3), peak(1.72, "t", 2, "CH2")],
        "p": [peak(0.91, "d", 3), peak(2.12, "s", 3)]}, same)
    sm = entries["sm"]
    assert sm["own_type"] == ["M2", "M4"] and sm["basis"] == "own type" and sm["areas"]["agree"]   # the acetyl singlet holds more: overlap
    assert entries["p"]["basis"] == "own type"   # its doublet is its own, and its acetyl singlet holds about as much per hydrogen
    assert record["claimed"]["M3"] == ["sm", "p"]   # the shared acetyl singlet, claimed by both
    test = next(test for test in sm["tests"] if test["group"] == "CH3")   # both isomers' methyls are seen, each where it is predicted
    assert test["seen"] == {"sm": "M2", "p": "M1"} and test["outcome"] == ["sm", "p"] and test["types"] == {"sm": "s", "p": "d"}
    state, reason = result_text._proton_only({"call": "undetermined"}, [], ["p"], None, sm)
    assert state == claims.WORD == "found" and "Its CH3 singlet at 1.09 ppm (3 H) is its own type: the isomer's is a doublet" in reason


def test_a_signal_smaller_than_its_own_type_one_or_another_compound_of_that_type_there_is_no_own_claim(monkeypatch):
    items = [item(1, 1.09, "s", 300.), item(2, 2.10, "s", 30.)]
    entries, _ = built(monkeypatch, items, {"a": [peak(1.08, "s", 3), peak(2.10, "s", 3)], "b": [peak(2.12, "s", 3)]})
    assert entries["a"]["own_type"] == ["M1"] and not entries["a"]["areas"]["agree"]   # its other signal holds a tenth per H
    assert entries["a"]["basis"] == "shared"
    entries, _ = built(monkeypatch, items, {"a": [peak(1.08, "s", 3), peak(2.10, "s", 3)], "b": [peak(1.12, "s", 3)]})
    assert entries["a"]["own_type"] == ["M2"]   # b predicts a singlet at 1.12: the 1.09 singlet is no longer its own


def test_a_type_that_cannot_be_read_falls_back_to_shift_and_a_readable_other_type_is_not_claimed(monkeypatch):
    items = [item(1, 1.50, "m", 100.), item(2, 3.40, "t", 50.)]
    entries, _ = built(monkeypatch, items, {"a": [peak(1.52, "q", 2, "CH2"), peak(3.42, "s", 3)]})
    assert [(claim["item"], claim["how"]) for claim in entries["a"]["items"]] == [("M1", "shift only")]


def test_an_aa_bb_ring_seen_as_one_line_is_claimed_collapsed_with_its_summed_hydrogens(monkeypatch):
    items = [item(1, 7.22, "s", 400.)]
    ring = [dict(peak(7.20, "d", 2, "CH", ortho=True), held={1: 1, 5: 1}), dict(peak(7.25, "d", 2, "CH", ortho=True), held={2: 1, 4: 1})]
    entries, _ = built(monkeypatch, items, {"thiol": ring})
    claim, = entries["thiol"]["items"]
    assert claim["how"] == "collapsed" and claim["predicted"]["hydrogens"] == 4 and claim["own"]
    assert entries["thiol"]["basis"] == "own type, areas not compared"   # nothing else of it has an area
    state, reason = result_text._proton_only({"call": "absent"}, [], [], None, entries["thiol"])
    assert state == "tentative" and "Its ring CH (4 H), two ortho doublets seen as one line at 7.22 ppm" in reason


def test_grease_is_always_a_rival_whatever_the_multiplet_reads(monkeypatch):
    items = [item(1, 0.88, "t", 30.), item(2, 2.40, "q", 20.)]   # a triplet on grease's CH3 lines (0.84-0.87 in CDCl3)
    entries, _ = built(monkeypatch, items, {"amine": [peak(0.90, "t", 3), peak(2.42, "q", 2, "CH2")]}, solvent="CDCl3")
    first, second = entries["amine"]["items"]
    assert first["residue"] == "H grease" and not first["own"] and second["own"]


def test_a_dd_whose_small_j_no_prediction_explains_reads_as_a_doublet():
    pair = {"multiplicity": "dd", "couplings_hz": [6.62, 2.45]}
    assert claims._coarse(pair) == "d" and claims._fits(pair, {"multiplicity": "d", "coarse": "d"})
    assert claims._coarse({"multiplicity": "dd", "couplings_hz": [10.1, 6.2]}) == "dd"


def test_a_family_s_two_doublets_a_few_hertz_apart_are_two_sets_split_by_their_lines(monkeypatch):
    import reactionnmr.fragments as fragments
    lines = [{"ppm": ppm, "height": height, "width_ppm": .0025} for ppm, height in ((.8877, 6.8), (.8918, 10.1), (.8987, 6.8), (.9030, 10.2))]
    monkeypatch.setattr(fragments, "line_fit", lambda store, experiment: {"lines": lines})
    item = {"id": "M3", "ppm": .8953, "range_ppm": [.8846, .906], "multiplicity": "dd", "couplings_hz": [6.62, 2.45], "area": 128.}
    parts = claims._parts(object(), {"id": "h"}, item)
    assert [round(area / sum(a for _, a in parts), 2) for _, area in parts] == [.6, .4] and parts[0][0] == [.8918, .9030]
    family = {"name": "the ketone", "sets": [{}, {}], "split": [.6, .4], "assigned": False, "would_settle": "a NOESY"}
    assert claims.family_sentence(family) == ("The diastereomers of the ketone show as 2 sets of signals, 60:40, not assigned: "
                                              "no spectrum here tells which is which. A NOESY would.")
