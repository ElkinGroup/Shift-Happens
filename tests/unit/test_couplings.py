"""Couplings from conformers (Haasnoot-de Leeuw-Altona, Boltzmann-averaged) tell menthol from neomenthol by H1."""
from rdkit import Chem

from reactionnmr import claims, couplings

MENTHOL, NEOMENTHOL = "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O", "CC(C)[C@@H]1CC[C@@H](C)C[C@@H]1O"
TRANS_TBU, CIS_TBU = "CC(C)(C)[C@H]1CC[C@H](O)CC1", "CC(C)(C)[C@H]1CC[C@@H](O)CC1"   # 4-tert-butylcyclohexanols
# Carbinol H couplings in CDCl3: LITERATURE VALUES RECALLED, not measured here and not fetched. Menthol: td 10.4, 10.4,
# 4.3 Hz (axial H1); neomenthol: all small, about 3 Hz (equatorial H1). trans-4-tert-butylcyclohexanol: tt 11.0, 11.0,
# 4.3, 4.3 Hz (axial H1); cis: all small, about 3.0 and 2.5 Hz (equatorial H1).
MEASURED = {"menthol": [10.4, 10.4, 4.3], "neomenthol": [3.4, 3.0, 2.7], "trans": [11.0, 11.0, 4.3, 4.3], "cis": [3.0, 3.0, 2.5, 2.5]}


def carbinol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToMolBlock(mol), next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and any(n.GetSymbol() == "O" for n in a.GetNeighbors()))


def test_the_pairing_names_each_set_and_the_margin_passes_the_method_s_error():
    predicted = {"menthol": list(couplings.predict(*carbinol(MENTHOL))), "neomenthol": list(couplings.predict(*carbinol(NEOMENTHOL)))}
    result = couplings.pair(predicted, {"S1": MEASURED["neomenthol"], "S2": MEASURED["menthol"]}, claims.ERROR_J)
    assert result["pairing"] == {"S1": "neomenthol", "S2": "menthol"} and result["outcome"] == "assigned"
    assert result["rms"]["best"] <= claims.ERROR_J < result["margin"]   # the error is the right pairing's own RMS
    one = couplings.pair(predicted, {"S1": MEASURED["menthol"]}, claims.ERROR_J)   # one set resolved: still assigned
    assert one["pairing"] == {"S1": "menthol"} and one["outcome"] == "assigned"
    close = couplings.pair({"a": [7.0, 6.5], "b": [7.2, 6.4]}, {"S1": [7.1, 6.5]}, claims.ERROR_J)
    assert close["outcome"] == "not assigned"   # members predicted alike: no guess


def test_a_family_s_sets_take_their_members_from_the_coupling_test():
    (menthol, m_atom), (neomenthol, n_atom) = carbinol(MENTHOL), carbinol(NEOMENTHOL)
    members = [{"id": "m", "name": "2-isopropyl-5-methylcyclohexanol, (R*,S*,R*)", "molecule_id": "mm"},
               {"id": "n", "name": "2-isopropyl-5-methylcyclohexanol, (R*,R*,R*)", "molecule_id": "nm"}]
    captured = {"molecules": {"mm": {"molblock": menthol}, "nm": {"molblock": neomenthol}}}
    peak = {"group": "CH", "ppm": 3.6}
    counterparts = {"m": {"held": {m_atom: 1}}, "n": {"held": {n_atom: 1}}}
    typed = [{"id": "M5", "couplings_hz": [10.4, 10.4, 4.3]}, {"id": "M9", "couplings_hz": [3.4, 3.0, 2.7]}]
    sets = [{"set_id": "S1", "parts": [{"item": "M9"}], "member": None, "evidence": ""},
            {"set_id": "S2", "parts": [{"item": "M5"}], "member": None, "evidence": ""}]
    record = claims._coupling_test(captured, members, [(peak, counterparts, typed, [{"item": "M5"}, {"item": "M9"}])], sets)
    assert record["outcome"] == "assigned" and [one["member"] for one in sets] == ["n", "m"]
    assert record["measured"]["S2"] == {"item": "M5", "j_hz": [10.4, 10.4, 4.3], "large": 2} and record["predicted"]["m"]["large"] == 2
    assert "past the method's error" in record["text"] and "match" in sets[1]["evidence"]


def test_a_member_measured_in_an_earlier_analysis_takes_the_set_at_its_shifts():
    members = [{"id": "a", "name": "X, cis"}, {"id": "b", "name": "X, trans"}]
    captured = {"sources_by_experiment": {"h": {"a": {"library_entry": {"from_analysis": "an earlier tube"}}, "b": {}}}}
    places = [{"parts": [{"item": "M3", "lines": None}, {"item": "M4", "lines": None}], "at": {"a": 0.92, "b": 0.90}}]
    sets = [{"set_id": "S1", "member": None, "evidence": ""}, {"set_id": "S2", "member": None, "evidence": ""}]
    items = [{"id": "M3", "ppm": 0.88}, {"id": "M4", "ppm": 0.915}]
    test = claims._library_test(captured, {"id": "h"}, members, places, sets, items)
    assert test["outcome"] == {"S2": "a"} and [one["member"] for one in sets] == ["b", "a"]
    assert claims._library_test({"sources_by_experiment": {}}, {"id": "h"}, members, places, sets, items) is None


def test_two_rigid_pairs_are_each_assigned_and_the_right_pairing_s_rms_is_the_method_s_error():
    import math
    smiles = {"menthol": MENTHOL, "neomenthol": NEOMENTHOL, "trans": TRANS_TBU, "cis": CIS_TBU}
    predicted = {name: list(couplings.predict(*carbinol(text))) for name, text in smiles.items()}
    for a, b in (("menthol", "neomenthol"), ("trans", "cis")):
        result = couplings.pair({a: predicted[a], b: predicted[b]}, {"S1": MEASURED[b], "S2": MEASURED[a]}, claims.ERROR_J)
        assert result["pairing"] == {"S1": b, "S2": a} and result["outcome"] == "assigned", (a, b, result)
    right = [couplings.distance(predicted[name], MEASURED[name]) for name in smiles]
    assert math.sqrt(sum(value * value for value in right) / len(right)) <= claims.ERROR_J   # 1.26 Hz pooled over the four


def test_kept_couplings_are_saved_in_the_experiment_and_read_back_equal_by_the_next_process(tmp_path, monkeypatch):
    """The comparison after a reply runs in a process of its own: it reads the couplings the first analysis predicted."""
    from reactionnmr.store import Store
    with Store(tmp_path / "e.rnmr") as store:
        first = couplings.kept(store, *carbinol(MENTHOL))
        assert first == couplings.predict(*carbinol(MENTHOL)) and len(store.list(couplings.KIND)) == 1
        monkeypatch.setattr(couplings, "predict", lambda *arguments: (0.,))   # a later process: nothing is predicted again
        assert couplings.kept(store, *carbinol(MENTHOL)) == first
        assert couplings.kept(None, *carbinol(NEOMENTHOL)) == (0.,)   # no store: predicted, nothing kept
