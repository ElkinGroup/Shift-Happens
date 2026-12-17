"""Look-alike compounds gathered by the signals they share, and the model's proposals nothing speaks for."""
from reactionnmr import lookalikes


def proton_only(identifier, trades=()):
    return {"candidate_id": identifier, "eligible": True, "mixture_fit": {"call": "undetermined", "trades_with": list(trades)}}


def fluorinated(identifier, signals):
    return dict(proton_only(identifier, ["found"]), fluorine={"status": "fits", "signals": list(signals)})


def mapped(identifier, partners):
    return {"candidate_id": identifier, "eligible": True, "distinct": {"status": "indistinguishable", "shares_with": list(partners)}}


def test_compounds_linked_by_the_signals_they_share_in_a_map_are_one_group():
    """With an HSQC: linked compounds are one group, however they are linked; a partner judged otherwise (found) links nothing."""
    rows = {row["candidate_id"]: row for row in (
        mapped("a", ["b"]), mapped("b", ["a", "c"]), mapped("c", ["b"]), mapped("d", ["found"]), mapped("e", ["found", "d"]))}
    rows["found"] = {"candidate_id": "found", "distinct": {"status": "found"}}
    found = lookalikes.groups(rows, ["a", "d", "b", "e", "c"])
    assert [group["ids"] for group in found] == [["a", "b", "c"], ["d", "e"]]
    assert lookalikes.headline(lookalikes.shared_text(found[0]), 3) == "3 compounds share all their predicted signals"


def test_the_line_of_a_group_gives_the_fluorine_positions_and_names_the_members_shown_elsewhere():
    record = {"signals": [{"id": "F4", "ppm": -165.071}, {"id": "F5", "ppm": -167.919}]}
    shared = lookalikes.shared_text({"kind": "19F", "signals": ("F4", "F5")}, record)
    assert shared == "their ¹⁹F signals: −165.07, −167.92 ppm, and their ¹H signals"
    assert lookalikes.headline(shared, 2, ["Product 1"]).endswith("¹H signals, as does Product 1")
    assert lookalikes.headline("x", 2, ["A", "B", "C", "D"]) == "2 compounds share x, as do A, B and 2 more"
    assert lookalikes.headline(lookalikes.shared_text({"kind": "1H", "signals": ()}), 4) == \
        "4 compounds share their ¹H signals with other listed compounds"


def test_the_deciding_experiment_is_the_one_that_gives_most_members_a_signal_of_their_own():
    def step(kind, run, helped=(), opened=("a", "b", "c")):
        return {"kind": kind, "run": run, "compound_ids": list(helped), "open_ids": list(opened)}

    steps = [step("experiment", "¹³C", ["a"]), step("experiment", "HSQC", ["a", "b", "x"]), step("solvent", "benzene-d₆", ["c"]),
             step("other", "LC-MS")]
    assert lookalikes.split_text(["a", "b", "c"], steps) == \
        "HSQC is predicted to give 2 of 3 a signal of their own; ¹³C 1 of 3; benzene-d₆ 1 of 3. See Next experiments."
    assert lookalikes.split_text(["a", "b"], [step("none", ""), step("other", "LC-MS")]) == \
        "No further NMR experiment in this solvent is predicted to tell them apart; LC-MS may. See Next experiments."
    assert lookalikes.split_text(["a"], []) == ""   # before the advice is read


def test_no_evidence_is_a_models_proposal_compared_with_no_signal_of_its_own_and_no_mass():
    structures = [{"id": key, "origin": origin, "kept": kept, "smiles": smiles} for key, origin, kept, smiles in (
        ("model", lookalikes.CONSULTED, None, "CCO"), ("kept", lookalikes.CONSULTED, True, "CCO"),
        ("rule", "suggested by the app", None, "CCO"), ("mass", lookalikes.CONSULTED, None, "CCN"),
        ("seen", lookalikes.CONSULTED, None, "CCO"), ("new", lookalikes.CONSULTED, None, "CCO"),
        ("blind", lookalikes.CONSULTED, None, "CCO"), ("waiting", lookalikes.CONSULTED, None, "CCO"))]
    apart = {"state": "apart", "stale": False}
    results = {"model": apart, "kept": apart, "rule": apart, "mass": apart, "seen": {"state": "tentative"},
               "new": {"state": "not_checked", "stale": True}, "blind": {"state": "not_checked", "stale": False}, "waiting": None}
    assert lookalikes.no_evidence(structures, results, lambda smiles: smiles == "CCN") == ["model", "blind"]
