"""The C-H table of the 2D maps (``connectivity``): a claim the edited HSQC's sign rules out, and the sheet's lines."""
from reactionnmr import connectivity


class Candidates:
    """A store holding only candidates."""

    def __init__(self, candidates):
        self.candidates = candidates

    def list(self, kind, **_):
        return self.candidates if kind == "candidate" else []


def row(identifier, h, c, sign, claimed=(), cosy=(), hmbc=()):
    return {"id": identifier, "h": h, "c": c, "sign": sign, "kind": {"+": "CH or CH3", "-": "CH2"}[sign], "signal": None, "size": None,
            "claimed": list(claimed), "cosy": list(cosy), "hmbc": list(hmbc)}


def test_a_positive_peak_given_to_a_compound_of_ch2_carbons_only_is_contradicted(monkeypatch):
    """Tetrahydrofuran has CH2 carbons only: a CH or CH3 cross-peak credited to it cannot be its."""
    store = Candidates([{"id": "a", "name": "tetrahydrofuran", "smiles": "C1CCOC1"}])
    found = {"signed": True, "rows": [row("H1", 3.77, 67.0, "+", ["C1"]), row("H2", 1.85, 25.6, "-", ["C1"])]}
    monkeypatch.setattr("reactionnmr.consult_tools._predicted_pairs", lambda *given, **named: [])
    said = connectivity.contradictions(store, found, {"spectra": []}, {"a": "C1"})
    assert [(entry["label"], entry["row"]) for entry in said] == [("C1", "H1")]
    assert "no CH or CH3" in said[0]["why"]


def test_a_claim_where_only_the_other_kind_of_carbon_is_predicted_is_contradicted(monkeypatch):
    """2-butanol has CH, CH2 and CH3: the sign alone allows both, so the kind of the predicted carbon at the place decides."""
    store = Candidates([{"id": "a", "name": "2-butanol", "smiles": "CCC(C)O"}])
    found = {"signed": True, "rows": [row("H1", 1.45, 32.0, "+", ["C1"]), row("H2", 3.75, 69.0, "+", ["C1"])]}
    monkeypatch.setattr("reactionnmr.consult_tools._predicted_pairs", lambda *given, **named: [[1.47, 32.1, 2], [3.75, 69.0, 1]])
    said = connectivity.contradictions(store, found, {"spectra": []}, {"a": "C1"})
    assert [entry["row"] for entry in said] == ["H1"] and "is CH2" in said[0]["why"]


def test_an_unsigned_map_contradicts_nothing():
    found = {"signed": False, "rows": [row("H1", 3.77, 67.0, "+", ["C1"])]}
    assert connectivity.contradictions(Candidates([]), found, {"spectra": []}, {}) == []


def test_lines_run_highest_shift_first_with_partners_and_the_contradiction_on_its_row():
    rows = [row("H5", 0.92, 11.2, "+", (), ["H4"], [48.2, 23.5]), row("H1", 3.77, 67.0, "+", ["C1"]),
            row("H3", 3.66, 48.2, "-", (), ["H4"], [174.7, 23.5]), row("H4", 1.70, 23.5, "-", (), ["H3", "H5"])]
    found = {"rows": rows, "contradictions": [{"label": "C1", "name": "tetrahydrofuran", "row": "H1", "why": "it has no CH"}]}
    said = connectivity.lines(found)
    assert [line.split()[0] for line in said] == ["H1", "H3", "H4", "H5"]
    assert said[0].endswith("claimed by C1 CONTRADICTED: it has no CH")
    assert said[1] == "  H3 3.66 / 48.2 CH2 on no 1H signal; COSY H4; HMBC 174.7, 23.5; unclaimed"
    assert connectivity.lines(found, most=2)[-1] == " and 2 more rows (map_table gives them all)"


def test_a_1h_15n_hmbc_is_never_taken_for_the_h_c_hmbc():
    class Experiments:
        def list(self, kind, **_):
            return [{"id": key, "sample_id": "s"} for key in "nhqc"] if kind == "experiment" else []

    packet = {"spectra": [{"experiment_id": "n", "kind": "15N HMBC", "isotopes": ["1H", "15N"]},
                          {"experiment_id": "h", "kind": "HMBC", "isotopes": ["1H", "13C"]},
                          {"experiment_id": "q", "kind": "HSQC", "isotopes": ["1H", "13C"]},
                          {"experiment_id": "c", "kind": "COSY", "isotopes": ["1H", "1H"]}]}
    maps = connectivity._maps(packet, "s", Experiments())
    assert {kind: spectrum["experiment_id"] for kind, spectrum in maps.items()} == {"HMBC": "h", "HSQC": "q", "COSY": "c"}


def test_a_carbon_with_a_large_one_bond_coupling_is_not_judged_by_its_sign(monkeypatch):
    """Two real edited maps read dichloromethane's CH2 (1J about 178 Hz, the editing delay set near 145 Hz) positive,
    as a CH: the sign says nothing of such a carbon, so the scheme's solvent there is not contradicted."""
    store = Candidates([{"id": "a", "name": "dichloromethane", "smiles": "ClCCl"}])
    found = {"signed": True, "rows": [row("H1", 5.30, 53.5, "+", ["C1"])]}
    monkeypatch.setattr("reactionnmr.consult_tools._predicted_pairs", lambda *given, **named: [[5.30, 53.5, 2]])
    assert connectivity.contradictions(store, found, {"spectra": []}, {"a": "C1"}) == []
    assert connectivity.sign_classes("ClCCl") == (set(), True)
    assert connectivity.sign_classes("C#CC") == ({3}, True) and connectivity.sign_classes("C1CCOC1") == ({2}, False)


def test_a_cross_peak_with_an_opposite_signed_twin_on_its_signal_is_ambiguous(monkeypatch):
    """DBU's CH2 at 1.95 / 20.8 (negative) with a positive lobe at 2.00 / 20.5 on the same 1H multiplet: one cross-peak,
    no CH or CH3 of DBU's (protonated, CH2 only) to flag."""
    store = Candidates([{"id": "a", "name": "DBU-H+", "smiles": "C1CC[NH+]=C2CCCCCN2C1"}])
    rows = [dict(row("H1", 2.00, 20.5, "+", ["C1"]), signal="M23"), dict(row("H2", 1.95, 20.8, "-", ["C1"]), signal="M23"),
            row("H3", 1.21, 21.9, "+")]
    monkeypatch.setattr("reactionnmr.consult_tools._predicted_pairs", lambda *given, **named: [])
    assert connectivity.contradictions(store, {"signed": True, "rows": rows}, {"spectra": []}, {"a": "C1"}) == []
    assert connectivity._twins(rows) == {"H1": "H2", "H2": "H1"}
