"""The balance per input and per region (``flask_balance``), on records whose composition is known exactly."""
import pytest

from reactionnmr import flask_balance
from reactionnmr.store import Store

KETONE = "CC(=O)C1(C)CCCCCC1"          # the substrate
ISOMER = "CC(=O)C1CCCC(C)CC1"          # a product: the methyl moved
THIOL = "Sc1ccc(Cl)cc1"
DISULFIDE = "Clc1ccc(SSc2ccc(Cl)cc2)cc1"


def test_the_inputs_are_read_from_the_scheme_and_the_conditions_text(tmp_path):
    with Store(tmp_path / "inputs.rnmr") as store:
        store.put("reaction", {"id": "r", "reactants": [KETONE], "reagents": [], "products": [ISOMER], "source": "scheme.cdxml",
                               "conditions": "20% 4-ClC6H4SH; 5 mol% TBADT; MeCN:H2O 9:1"})
        store.put("candidate", {"id": "a", "name": "Candidate 2", "smiles": THIOL, "source": "scheme.cdxml"})
        found = {entry["name"]: entry for entry in flask_balance.inputs(store)}
    assert found["4-ClC6H4SH"]["smiles"] == THIOL and found["4-ClC6H4SH"]["role"] == "reagent"   # the drawn thiol, by its heteroatoms
    assert found["4-ClC6H4SH"]["charged"]["amount"] == pytest.approx(.2)
    assert found["TBADT"]["smiles"] is None and found["TBADT"]["role"] == "catalyst"             # a name matched to nothing stays
    assert (found["MeCN"]["smiles"], found["MeCN"]["charged"]["amount"]) == ("CC#N", 9.)
    assert (found["H2O"]["smiles"], found["H2O"]["role"]) == ("O", "solvent")
    substrate = next(entry for entry in found.values() if entry["role"] == "substrate")
    assert substrate["charged"] == {"amount": 1., "unit": "equiv", "text": "1 equiv: the equivalents in the conditions are given against it"}


def entries():
    return [{"key": KETONE, "name": "ketone", "smiles": KETONE, "role": "substrate",
             "charged": {"amount": 1., "unit": "equiv", "text": ""}},
            {"key": THIOL, "name": "thiol", "smiles": THIOL, "role": "reagent", "charged": {"amount": .1, "unit": "equiv", "text": ""}}]


def compound(key, smiles, amount):
    return {"id": key, "name": key, "smiles": smiles, "word": "found", "amount": amount, "low": amount, "high": amount, "medium": False}


def test_without_the_standards_amount_a_reagent_is_counted_against_the_limiting_substrates_total():
    # 1.0 substrate and 2.6 of its product per unit; the thiol 0.15 free and 0.04 as its disulfide: 0.23 of 3.6, 6.4 mol%
    settled = {entry["name"]: entry for entry in flask_balance.settle(
        entries(), [compound("k", KETONE, 1.), compound("p", ISOMER, 2.6), compound("t", THIOL, .15), compound("d", DISULFIDE, .04)],
        {"name": "the product", "mmol": None})}
    thiol = settled["thiol"]
    assert thiol["basis"] == "equiv of ketone" and thiol["found"] == pytest.approx(.23 / 3.6)
    assert thiol["status"] == "short" and thiol["shortfall"] == pytest.approx(.1 - .23 / 3.6)
    assert [item["copies"] for item in thiol["counted"]] == [1, 2]
    assert settled["ketone"]["found"] == pytest.approx(3.6) and settled["ketone"]["expected"] is None   # the basis: no yield


def test_with_the_standards_amount_and_the_loading_a_balance_is_in_mmol_and_closes():
    given = entries()
    given[0]["charged"] = {"amount": .1, "unit": "mmol", "text": "0.1 mmol"}
    settled = {entry["name"]: entry for entry in flask_balance.settle(
        given, [compound("k", KETONE, .4), compound("p", ISOMER, 1.55), compound("t", THIOL, .19)], {"name": "mesitylene", "mmol": .05})}
    assert settled["ketone"]["basis"] == "mmol" and settled["ketone"]["found"] == pytest.approx(.0975)
    assert settled["ketone"]["status"] == "closes" and settled["thiol"]["status"] == "closes"   # 0.0095 of 0.01 mmol


def test_an_input_reads_in_one_line_red_when_it_does_not_close():
    from reactionnmr.ui.workbench.flask_panel import ledger_line
    entry = {"name": "thiol", "status": "short", "basis": "equiv of ketone", "found": .064, "expected": .1, "shortfall": .036, "counted": []}
    assert ledger_line(entry, {"name": "the product"}) == ("thiol: 0.064 of 0.1 equiv, 0.036 unaccounted for", True)


def test_solvents_written_only_in_the_conditions_reach_the_reaction_record_once(tmp_path):
    with Store(tmp_path / "solvents.rnmr") as store:
        store.put("reaction", {"id": "r", "reactants": [KETONE], "reagents": [], "products": [ISOMER],
                               "conditions": "20% 4-ClC6H4SH; 5 mol% TBADT; MeCN:H2O 9:1; rt, NMR in CDCl3"})
        assert flask_balance.fill_solvents(store) == ["CC#N", "O"]
        reaction = store.list("reaction")[-1]
        assert reaction["solvents"] == ["CC#N", "O"] and reaction["solvents_from"] == "MeCN:H2O 9:1"
        store.put("reaction", dict(reaction, solvents=[]))   # the chemist cleared them: not written again
        assert flask_balance.fill_solvents(store) == []
    assert flask_balance.solvent_part("DCM, then MeCN") == [] and flask_balance.solvent_part("CDCl3") == []   # all or nothing


def test_with_the_standard_in_equivalents_the_balances_are_in_equivalents_charged():
    # 0.5 equiv of standard; 0.4 substrate and 1.4 product per standard: 0.9 of 1 equiv in all, and no mmol needed
    settled = {entry["name"]: entry for entry in flask_balance.settle(
        entries(), [compound("k", KETONE, .4), compound("p", ISOMER, 1.4)], {"name": "mesitylene", "mmol": None, "equiv": .5})}
    assert settled["ketone"]["basis"] == "equiv charged" and settled["ketone"]["found"] == pytest.approx(.9)
    assert settled["ketone"]["status"] == "closes" and settled["thiol"]["status"] == "not found"
    assert settled["thiol"]["sentence"] == "thiol: none found of 0.1 equiv charged."


def test_an_input_seen_without_an_amount_is_not_said_to_be_none_found():
    # the thiol reads Found but has no amount: nothing counted, and its sentence and line say seen, not "none found"
    from reactionnmr.ui.workbench.flask_panel import ledger_line
    settled = {entry["name"]: entry for entry in flask_balance.settle(
        entries(), [compound("k", KETONE, .4), compound("p", ISOMER, 1.4)], {"name": "mesitylene", "mmol": None, "equiv": .5},
        seen={THIOL})}
    thiol = settled["thiol"]
    assert thiol["status"] == flask_balance.SEEN and thiol["found"] is None
    assert thiol["sentence"] == "thiol: seen in the spectra, but its amount could not be measured, so its balance against 0.1 equiv charged is open."
    assert ledger_line(thiol, {"name": "mesitylene"}) == ("thiol: seen, but no amount could be measured, so its balance is open", False)
    assert settled["ketone"]["status"] == "closes"   # a measured input is untouched


def test_a_background_row_read_in_hydrogens_counts_molecules_in_the_balance():
    candidates = {"w": {"smiles": "O"}, "a": {"smiles": "CC#N"}, "g": {"smiles": None}}
    assert flask_balance._molecules({"id": "w", "amount": 161.4, "basis": "hydrogens"}, candidates) == pytest.approx(80.7)
    assert flask_balance._molecules({"id": "a", "amount": 30., "basis": "hydrogens"}, candidates) == pytest.approx(10.)
    assert flask_balance._molecules({"id": "a", "amount": 30., "basis": "mol"}, candidates) == 30.   # the residual: in mol already
    assert flask_balance._molecules({"id": "g", "amount": 5., "basis": "hydrogens"}, candidates) is None   # grease: no formula


def test_medium_dominated_region_is_skipped_and_clean_region_is_read():
    tube = {"unassigned": [{"range_ppm": [6., 10.5], "total_hydrogens": 2.}, {"range_ppm": [.3, 6.], "total_hydrogens": 150.}],
            "measured": {"unit_area": 1., "rows": [
                {"id": "dma", "medium": True, "amount": 40., "signals": [{"range_ppm": [2.0, 2.1], "observed_ppm": 2.05, "hydrogens": 3}]},
                {"id": "p", "amount": 1., "signals": [{"observed_ppm": 1.0, "hydrogens": 3}, {"observed_ppm": 7.3, "hydrogens": 2}]}]}}
    lines = {line["label"]: line for line in flask_balance._hydrogen(
        tube, [{"id": "p", "name": "product"}], "the standard", (), lambda low, high: 120.)}
    assert lines["aliphatic"]["status"] == "medium" and lines["aliphatic"]["set_aside"] == pytest.approx(120.)
    assert lines["aromatic and alkene"]["status"] == "closes"   # 2 H measured, 2 H the product needs


def test_a_drawn_structure_the_scheme_could_not_read_is_an_input_with_no_structure(tmp_path):
    with Store(tmp_path / "unread.rnmr") as store:
        store.put("reaction", {"id": "r", "reactants": [KETONE], "reagents": [], "products": [ISOMER], "conditions": "5 mol% TBADT",
                               "unread": [{"name": "TBADT", "formula": "C64H144N4O32W10", "role": "reagents", "why": "its valences are not valid as drawn"},
                                          {"name": "Cat", "formula": "Fe", "role": "reagents", "why": "a lone atom"}]})
        found = {entry["name"]: entry for entry in flask_balance.inputs(store)}
    assert found["TBADT"]["charged"]["amount"] == pytest.approx(.05) and found["TBADT"]["formula"] == "C64H144N4O32W10"
    assert found["Cat"]["smiles"] is None and found["Cat"]["charged"] is None
    settled = {entry["name"]: entry for entry in flask_balance.settle(list(found.values()), [], {"name": "u", "mmol": None})}
    assert settled["TBADT"]["status"] == "no structure" and "drawn as C64H144N4O32W10" in settled["TBADT"]["sentence"]


def test_a_compound_sharing_only_a_bare_ring_with_an_input_is_not_made_from_it():
    nitrobenzene = "O=[N+]([O-])c1ccccc1"
    assert not flask_balance._keeps_a_heteroatom(THIOL, nitrobenzene) and flask_balance._keeps_a_heteroatom(THIOL, DISULFIDE)
    assert flask_balance._keeps_a_heteroatom("C=Cc1ccccc1", "c1ccc(cc1)C1CCC1c1ccccc1")   # carbon and hydrogen alone: as before
    settled = {entry["name"]: entry for entry in flask_balance.settle(
        entries(), [compound("k", KETONE, 1.), compound("t", THIOL, .05), compound("n", nitrobenzene, 3.)], {"name": "u", "mmol": None})}
    assert [item["id"] for item in settled["thiol"]["counted"]] == ["t"]
