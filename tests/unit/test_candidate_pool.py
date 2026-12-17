import pytest
from rdkit import Chem

from reactionnmr import candidate_pool
from reactionnmr.analysis import AnalysisController
from reactionnmr.multispectral import PATTERN_UNITS, pattern_match
from reactionnmr.screening_workflow import _judge, predicted_signals
from reactionnmr.store import Store


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


NITROSATION = {"reactants": ["CC(=O)Nc1ccccc1"], "reagents": ["N#[O+].F[B-](F)(F)F", "c1ccncc1"], "products": []}


def test_rules_stop_at_the_given_number_of_structures():
    assert len(candidate_pool.rule_rounds(NITROSATION, rounds=2, most=20)) < 80   # the round ends with the parent that passes it


def test_the_pool_lists_the_checklist_first_and_each_structure_once():
    entries = candidate_pool.pool(NITROSATION)
    smiles = [entry["smiles"] for entry in entries]
    assert len(smiles) == len(set(smiles))
    assert entries[0]["source"] == "checklist"
    assert canonical("c1cc[nH+]cc1") in smiles[:20]                              # the conjugate acid of the base, from the checklist
    assert {entry["source"] for entry in entries} == {"checklist", "rules", "group exchange"}
    one_step = [index for index, entry in enumerate(entries) if entry["steps"] == 1 and entry["source"] != "checklist"]
    second_round = [index for index, entry in enumerate(entries) if entry["source"] == "rules" and entry["steps"] == 2]
    assert max(one_step) < min(second_round)                                     # one-step structures before the second round
    assert len(candidate_pool.pool(NITROSATION, limit=50)) == 50
    assert all(Chem.MolFromSmiles(entry["smiles"]) is not None and entry["reason"] for entry in entries)


# ---- choosing from the pool: ethanol and acetic anhydride, with ethyl acetate in the tube but not on the list ----

UNITS = (PATTERN_UNITS["1H"], PATTERN_UNITS["13C"])
ESTER = "CCOC(C)=O"
SHIFTS = {"CCO": {0: (1.22, 18.3), 1: (3.70, 58.2)},                 # by atom of the SMILES as written: (1H, 13C)
          ESTER: {0: (1.26, 14.2), 1: (4.12, 60.4), 4: (2.05, 21.0)},
          "CC(=O)OC(C)=O": {0: (2.20, 22.1), 4: (2.20, 22.1)}}
PEAKS = [[1.22, 18.3], [3.70, 58.2], [1.26, 14.2], [4.12, 60.4], [2.05, 21.0]]   # ethanol and ethyl acetate; no anhydride left


def answer(smiles):
    """A molecule record and a prediction source as `predict_many` gives them; structures not in SHIFTS sit far from every peak."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = [f"a{atom.GetIdx()}" if atom.GetAtomicNum() != 1 else f"a{atom.GetNeighbors()[0].GetIdx()}:generated-H-{atom.GetIdx()}"
           for atom in mol.GetAtoms()]
    known = SHIFTS.get(smiles, {})
    carbons = {atom.GetIdx(): known.get(atom.GetIdx(), (9.5 + .05 * atom.GetIdx(), 190. - 4 * atom.GetIdx()))
               for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6}
    rows = {"13C": [{"shift_ppm": value[1], "atom_ids": [ids[index]]} for index, value in carbons.items()],
            "1H": [{"shift_ppm": carbons[atom.GetNeighbors()[0].GetIdx()][0], "atom_ids": [ids[atom.GetIdx()]]}
                   for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() in carbons]}
    return {"molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(mol), "atom_ids": ids},
            "source": {"id": "many:" + smiles, "molecule_id": smiles, "bundle": {"resonances": rows}}}


@pytest.fixture
def project(tmp_path):
    """Ethanol and acetic anhydride drawn and listed; an HSQC that also shows ethyl acetate. (store, controller, captured, screen, calls)."""
    with Store(tmp_path / "pool.rnmr") as store:
        controller = AnalysisController(store)
        store.put("reaction", {"id": "scheme", "reactants": ["CCO"], "reagents": ["CC(=O)OC(C)=O"], "products": []})
        experiment = {"id": "hsqc", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "solvent": "CDCl3"}
        sources, rows = {}, []
        for name, smiles in (("Ethanol", "CCO"), ("Acetic anhydride", "CC(=O)OC(C)=O")):
            candidate = controller.add_structure(smiles, name)
            predicted = answer(smiles)
            molecule = store.get("molecule", candidate["molecule_id"])
            # the listed compounds are judged from the same shifts, mapped onto their saved atom IDs
            carbon_ids = [atom_id for atom_id, atom in zip(molecule["atom_ids"], Chem.MolFromMolBlock(molecule["molblock"]).GetAtoms())]
            renamed = {f"a{index}": atom_id for index, atom_id in enumerate(carbon_ids)}
            source = {"id": "p-" + smiles, "molecule_id": molecule["id"], "bundle": {"resonances": {
                isotope: [{"shift_ppm": row["shift_ppm"], "atom_ids": [
                    renamed.get(row["atom_ids"][0]) or renamed[row["atom_ids"][0].split(":")[0]] + ":" + row["atom_ids"][0].split(":", 1)[1]]}
                    for row in values] for isotope, values in predicted["source"]["bundle"]["resonances"].items()}}}
            sources[candidate["id"]] = source
            match = pattern_match(predicted_signals("HSQC", molecule, source), PEAKS, UNITS)
            match.update(kind="HSQC", experiment_id="hsqc")
            rows.append({"candidate_id": candidate["id"], "patterns": {"hsqc": match}})
        _judge(rows, {"hsqc": {"kind": "HSQC", "units": UNITS, "peaks": PEAKS}}, {})
        captured = {"experiments": [experiment], "sources_by_experiment": {"hsqc": sources}, "candidates": store.list("candidate"),
                    "molecules": {m["id"]: m for m in store.list("molecule")}}
        screen = {"id": "screen-test", "input_hash": "test", "results": rows,
                  "scans": [{"experiment_id": "hsqc", "peaks": [{"positions": peak} for peak in PEAKS]}]}
        calls = []

        def predict_many(smiles, solvent):
            calls.append((len(smiles), solvent))
            refused = [text for text in smiles if "[N" in text]
            return {"predicted": {text: answer(text) for text in smiles if text not in refused},
                    "failed": {text: "CSP5 could not take it." for text in refused}, "model": "test shifts"}

        yield store, controller, captured, screen, predict_many, calls


def test_without_a_spectrum_to_compare_with_a_mass_still_lists_structures_and_nothing_is_predicted(project):
    store, _, captured, screen, predict_many, calls = project
    result = candidate_pool.propose(store.list("reaction")[-1], dict(captured, experiments=[]), dict(screen, scans=[]), predict_many,
                                    unexplained_mz=[89.06], polarity="+")
    assert calls == [] and result["predicted"] == 0 and result["families"] == []
    assert ESTER in [item["smiles"] for item in result["masses"][0]["proposals"]]
    assert "no HSQC" in candidate_pool._nmr_text(result["masses"][0]["proposals"][0])


def test_proposals_are_saved_with_the_screen_and_the_pool_is_predicted_once(project):
    store, controller, captured, screen, predict_many, calls = project
    assert candidate_pool.current(store, screen) is None
    record = candidate_pool.compute(store, captured, screen, predict_many)
    assert candidate_pool.current(store, screen)["id"] == record["id"] and len(calls) == 1
    assert candidate_pool.compute(store, captured, screen, predict_many)["id"] == record["id"] and len(calls) == 1
    # an observed mass changes what is asked, so a new record is made, from the predictions already kept
    settings = store.put("settings", {"id": "project-policy", "observed_mz": [89.06], "mz_tolerance_da": .3, "ms_polarity": "+"})
    assert settings and candidate_pool.current(store, screen) is None
    again = candidate_pool.compute(store, captured, screen, predict_many)
    assert again["id"] != record["id"] and len(calls) == 1 and again["masses"][0]["proposals"][0]["smiles"] == ESTER
    assert store.inspect_recovery()["record_artifact_errors"] == []


def test_each_proposal_says_what_the_nmr_check_found(project):
    store, controller, captured, screen, predict_many, _ = project
    record = candidate_pool.compute(store, captured, screen, predict_many)
    said = candidate_pool._nmr_text(candidate_pool.proposals(record)[0])
    assert said.startswith("NMR: found") and "3 of 3 predicted HSQC signals have a peak" in said


def test_textbook_pool_has_no_dataset_generators_and_exchanges_cbz_and_ts_groups():
    reduction = {"reactants": ["CC(=O)c1ccccc1"], "reagents": ["[Na+].[BH4-]"], "products": []}
    entries = candidate_pool.pool(reduction)
    sources = {entry["source"] for entry in entries}
    assert sources <= {"checklist", "rules", "group exchange"}
    alcohol = next(entry for entry in entries if entry["smiles"] == canonical("CC(O)c1ccccc1"))
    assert alcohol["reason"]
    cbz_swap = {"reactants": ["NCc1ccc(O)cc1"], "reagents": ["O=C(OCc1ccccc1)ON1C(=O)CCC1=O"],
                "products": ["O=C(NCc1ccc(O)cc1)OCc1ccccc1"]}
    assert canonical("NCc1ccc(OC(=O)OCc2ccccc2)cc1") in {e["smiles"] for e in candidate_pool.pool(cbz_swap)}


# ---- structures named for a group of signals (a library lookup): shown apart, never judged with the pool ----

PROPANOATE = "CCOC(=O)CC"
GROUP = {"label": "component A", "positions": [[1.26, 14.2], [4.12, 60.4], [2.32, 27.6], [1.14, 9.1]],
         "candidates": [{"smiles": "CCO", "source": "library lookup", "reason": "A listed compound."},
                        {"smiles": ESTER, "source": "library lookup", "reason": "Holds three of the signals."},
                        {"smiles": PROPANOATE, "source": "library lookup", "reason": "Holds all four signals; score 0.4."}]}


def test_a_structure_named_for_a_group_of_signals_is_shown_apart_with_its_group(project, monkeypatch):
    store, controller, captured, screen, predict_many, _ = project
    monkeypatch.setitem(SHIFTS, PROPANOATE, {0: (1.26, 14.2), 1: (4.12, 60.4), 5: (2.32, 27.6), 6: (1.14, 9.1)})
    reaction = store.list("reaction")[-1]
    without = candidate_pool.propose(reaction, captured, screen, predict_many)
    result = candidate_pool.propose(reaction, captured, screen, predict_many, groups=[GROUP])
    assert result["families"] == without["families"] and result["masses"] == without["masses"]     # the pool's own proposals are untouched
    (group,) = result["groups"]
    assert [item["smiles"] for item in group["proposals"]] == [PROPANOATE]          # the listed ethanol is left out
    assert group["left_to_residue_table"] == ["ethyl acetate"]                       # measured shifts decide for a table compound
    assert group["proposals"][0]["source"] == "library lookup" and group["proposals"][0]["compared"]["total"] == 4
    listed = candidate_pool.proposals({**result, "id": "x"})
    assert [item["kind"] for item in listed] == ["family", "signal group"] and "component A" in listed[-1]["group"]


def test_a_group_of_fewer_than_four_signals_names_nothing(project):
    store, controller, captured, screen, predict_many, _ = project
    small = dict(GROUP, positions=GROUP["positions"][:3])
    assert candidate_pool.propose(store.list("reaction")[-1], captured, screen, predict_many, groups=[small])["groups"] == []


def test_a_structure_that_fits_a_mass_only_as_a_dimer_comes_after_those_that_fit_as_one_molecule(project):
    """A dimer ion is a weaker match. Ethyl acetate's [2M+H]+ is 177.11."""
    store, _, captured, screen, predict_many, _ = project
    result = candidate_pool.propose(store.list("reaction")[-1], captured, screen, predict_many, unexplained_mz=[89.06, 177.11], polarity="+")
    by_mass = {mass["mz"]: mass["proposals"] for mass in result["masses"]}
    ester = next(item for item in by_mass[177.11] if item["smiles"] == ESTER)
    assert ester["dimer_only"] and all(ion.startswith("[2M") for ion in ester["ions"])
    assert not next(item for item in by_mass[89.06] if item["smiles"] == ESTER)["dimer_only"]
    for proposals in by_mass.values():   # within one mass, every dimer-only fit after every single-molecule fit
        flags = [item["dimer_only"] for item in proposals]
        assert flags == sorted(flags)


def test_a_proposal_seen_only_on_peaks_a_found_listed_compound_explains_is_not_found(project, monkeypatch):
    """A fragment was found from carbons the real compounds already explained. A 2-signal pool
    structure ([M+H]+ 103.04) set on ethanol's peaks: ethanol is found, so this proposal may not be."""
    store, _, captured, screen, predict_many, _ = project
    enol_acetate = "C=C(O)OC(C)=O"
    real_pool = candidate_pool.pool
    monkeypatch.setattr(candidate_pool, "pool", lambda *a, **k: real_pool(*a, **k) + [{"smiles": enol_acetate, "source": "rules", "steps": 1, "reason": "test"}])
    monkeypatch.setitem(SHIFTS, enol_acetate, {0: (1.22, 18.3), 5: (3.70, 58.2)})
    ethanol = next(row for row in screen["results"] if row["distinct"]["status"] == "found")
    off = pattern_match([[1.05, 20.5], [3.53, 56.0]], PEAKS, UNITS)   # its prediction a little off: the proposal fits the peaks better
    off.update(kind="HSQC", experiment_id="hsqc")
    ethanol["patterns"] = {"hsqc": off}
    result = candidate_pool.propose(store.list("reaction")[-1], captured, screen, predict_many, unexplained_mz=[103.04], polarity="+")
    item = next(item for mass in result["masses"] for item in mass["proposals"] if item["smiles"] == enol_acetate)
    assert item["compared"]["matched"] == item["compared"]["total"]   # every signal it predicts has a peak
    assert item["status"] != "found"
    assert item["status"] != "unclear" or item["explained_by_listed"]


# ---- what the checklist's new entries bring into the pool, and a mass as a sum of the flask's units ----

PHOTO = {"reactants": ["C=Cc1ccc(C)cc1", "N#Cc1ccc(cc1)C(=O)OC"], "reagents": ["CC(C)C(=O)[O-].[K+]", "CN(C)C(C)=O"], "products": [],
         "conditions": "450 nm LEDs"}


def test_a_metal_complex_is_in_the_pool_as_itself_and_none_of_its_ligands_reacts():
    from reactionnmr.reaction_candidates import catalyst

    complex_ion = catalyst("[Ir(dF(CF3)ppy)2(dtbbpy)]PF6")
    plain = candidate_pool.pool(PHOTO)
    with_catalyst = candidate_pool.pool({**PHOTO, "reagents": PHOTO["reagents"] + [complex_ion]})
    # No structure holds the metal, a pyridine ring of its ligands or a fluorine taken from them; the reagent table may
    # still add what reactions run with an iridium catalyst show.
    assert not any("Ir" in entry["smiles"] or "n" in entry["smiles"] for entry in with_catalyst)
    assert not any("F" in entry["smiles"] for entry in with_catalyst if entry["source"] == "group exchange")
    assert {entry["smiles"] for entry in with_catalyst} >= {entry["smiles"] for entry in plain}
    made = {Chem.MolToSmiles(Chem.MolFromSmiles(entry["smiles"]), isomericSmiles=False) for entry in plain}
    assert canonical("Cc1ccc(cc1)C1CCC1c1ccc(C)cc1") in made and canonical("COC(=O)c1ccc(CN(C)C(C)=O)cc1") in made


def test_a_form_and_an_ion_keep_their_marks_in_the_pool():
    boron = {"reactants": ["Cc1ccc(cc1)B(O)O"], "reagents": ["CCC(=O)[O-].[K+]"], "products": []}
    made = {entry["smiles"]: entry for entry in candidate_pool.pool(boron)}
    boronate = made["CCC(=O)O[B-](O)(O)c1ccc(C)cc1"]
    assert boronate["form_of"] == "Cc1ccc(B(O)O)cc1" and boronate["preformed_ion"] == "M-"
    assert made["Cc1ccc(B2OB(c3ccc(C)cc3)OB(c3ccc(C)cc3)O2)cc1"]["form_of"] == "Cc1ccc(B(O)O)cc1"
