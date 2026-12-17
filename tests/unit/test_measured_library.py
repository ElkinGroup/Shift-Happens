"""A confirmed compound is kept with its measured shifts and compared through them in a later analysis in the same solvent."""
import json

import numpy as np
import pytest

from reactionnmr import measured_library
from reactionnmr.analysis import AnalysisController
from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
from reactionnmr.store import Store

PREDICTED = {"C": {0: 30., 1: 70.}, "H": {0: 1.5, 1: 3.9}}      # 2-chloropropane-like toy: CH3 and CH
MEASURED = {"C": {0: 31.8, 1: 72.0}, "H": {0: 1.62, 1: 4.11}}   # 1.8 to 1.9 nominal errors from the prediction


def prediction_rows(store, candidate, shifts):
    """Predicted 13C and 1H rows for the carbons at these heavy-atom positions of the SMILES as written."""
    from rdkit import Chem
    molecule = store.get("molecule", candidate["molecule_id"])
    ids = molecule["atom_ids"]
    expanded = Chem.AddHs(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))
    return {"13C": [{"shift_ppm": ppm, "uncertainty_ppm": 1., "atom_ids": [ids[index]]} for index, ppm in shifts["C"].items()],
            "1H": [{"shift_ppm": shifts["H"][atom.GetNeighbors()[0].GetIdx()], "uncertainty_ppm": .15,
                    "atom_ids": [f"{ids[atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
                   for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() in shifts["H"]]}


def analysis(path, smiles, shifts, peaks, solvent="CDCl3", reaction_solvent=None):
    """An analysis of one compound with these predicted shifts and an HSQC holding these cross-peaks."""
    store = Store(path)
    controller = AnalysisController(store)
    candidate = controller.add_structure(smiles, "Isopropyl chloride")
    store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"], "status": "completed",
                             "provider": "Synthetic test", "bundle": {"accepted_solvent": "chloroform" if solvent == "CDCl3" else solvent,
                                                                      "resonances": prediction_rows(store, candidate, shifts)}})
    h, c = np.linspace(6, 0, 601), np.linspace(100, 0, 501)
    hx, cy = np.meshgrid(h, c)
    controller.add_experiment({"kind": "HSQC", "name": "Test HSQC", "solvent": solvent,
        "axes": [{"isotope": "1H", "values": h, "reference_convention": "TMS"}, {"isotope": "13C", "values": c, "reference_convention": "TMS"}],
        "data": sum(np.exp(-((hx - a) / .02) ** 2 - ((cy - b) / .4) ** 2) for a, b in peaks)})
    if reaction_solvent:
        store.put("reaction", {"reactants": [smiles], "reagents": [], "products": [], "reaction_solvent": reaction_solvent})
    return store, candidate


def verdict(store, candidate, library):
    captured = capture_screen_inputs(store, library=library)
    screen = compute_screen(store, captured)
    return captured, screen, next(row for row in screen["results"] if row["candidate_id"] == candidate["id"])["distinct"]


def test_a_confirmed_compound_is_stored_with_the_peaks_the_rule_gave_it_and_found_through_them_later(tmp_path):
    peaks = [(MEASURED["H"][0], MEASURED["C"][0]), (MEASURED["H"][1], MEASURED["C"][1])]
    store, candidate = analysis(tmp_path / "first.rnmr", "CC(C)Cl", {"C": {0: 31.5, 1: 71.6, 2: 31.5}, "H": {0: 1.6, 1: 4.1, 2: 1.6}}, peaks)
    with store:
        captured, screen, distinct = verdict(store, candidate, [])
        assert distinct["status"] == "found"
        assert sorted(item["peak"] for item in distinct["assigned"]) == [pytest.approx(list(peak), abs=.02) for peak in sorted(peaks)]
        entry = measured_library.measure(captured, screen, candidate["id"], analysis_name="first")
    assert entry["solvent"] == "chloroform" and entry["carried_solvent"] is None and entry["from_analysis"] == "first"
    assert list(entry["carbons"].values()) == pytest.approx([31.8, 72.0, 31.8], abs=.2)   # both methyl carbons take the one peak
    assert entry["hydrogens"]["1"] == [pytest.approx(4.11, abs=.02)] and len(entry["hydrogens"]["0"]) == 3
    measured_library.save(entry, tmp_path / "library")
    assert [item["id"] for item in measured_library.read(tmp_path / "library")] == [entry["id"]]

    # A later analysis draws the compound with its atoms in another order and has the usual, poorer prediction of it.
    later, again = analysis(tmp_path / "later.rnmr", "ClC(C)C", {"C": {1: 70., 2: 30., 3: 30.}, "H": {1: 3.9, 2: 1.5, 3: 1.5}}, peaks)
    with later:
        assert verdict(later, again, [])[2]["status"] == "not_found"            # 1.9 errors off: not seen from the prediction
        captured, _, distinct = verdict(later, again, measured_library.read(tmp_path / "library"))
        assert distinct["status"] == "found"
        source = next(iter(captured["sources_by_experiment"].values()))[again["id"]]
        assert source["source_kind"] == "measured-library" and source["library_entry"]["from_analysis"] == "first"
        rows = source["bundle"]["resonances"]
        assert sorted(row["shift_ppm"] for row in rows["13C"]) == pytest.approx([31.8, 31.8, 72.0], abs=.2)
        assert all(row["measured"] and row["uncertainty_ppm"] == measured_library.WIDTH_PPM["13C"] for row in rows["13C"])
        assert {row["predicted_shift_ppm"] for row in rows["1H"]} == {1.5, 3.9}
        assert capture_screen_inputs(later, library=[])["key"] != captured["key"]   # the library is part of what a screen consumed
    measured_library.remove(entry["id"], tmp_path / "library")
    assert measured_library.read(tmp_path / "library") == []


@pytest.mark.parametrize("solvent, reaction_solvent, used", [
    ("CDCl3", None, True), ("DMSO-d6", None, False), ("CDCl3", "acetonitrile", False)])
def test_an_entry_is_used_only_in_its_own_solvent_and_with_the_same_carried_reaction_solvent(tmp_path, solvent, reaction_solvent, used):
    peaks = [(MEASURED["H"][0], MEASURED["C"][0]), (MEASURED["H"][1], MEASURED["C"][1])]
    store, candidate = analysis(tmp_path / "first.rnmr", "CC(C)Cl", {"C": {0: 31.5, 1: 71.6, 2: 31.5}, "H": {0: 1.6, 1: 4.1, 2: 1.6}}, peaks)
    with store:
        captured, screen, _ = verdict(store, candidate, [])
        entry = measured_library.measure(captured, screen, candidate["id"])
    later, again = analysis(tmp_path / "later.rnmr", "CC(C)Cl", PREDICTED, peaks, solvent=solvent, reaction_solvent=reaction_solvent)
    with later:
        source = next(iter(capture_screen_inputs(later, library=[entry])["sources_by_experiment"].values()))[again["id"]]
        assert (source.get("source_kind") == "measured-library") is used


def test_the_library_is_read_from_its_folder_and_an_unreadable_file_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("SHIFT_HAPPENS_LIBRARY", str(tmp_path / "kept"))
    assert measured_library.folder() == tmp_path / "kept" and measured_library.read() == []
    entry = {"method": measured_library.METHOD, "id": "one", "identity_key": "key", "solvent": "chloroform", "carried_solvent": None,
             "stored_at": "2026-11-20"}
    newer = dict(entry, id="two", stored_at="2026-11-21")
    measured_library.save(newer)
    measured_library.save(entry)
    (tmp_path / "kept" / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "kept" / "other.json").write_text(json.dumps({"method": "something else"}), encoding="utf-8")
    assert [item["id"] for item in measured_library.read()] == ["one", "two"]
    assert measured_library.find(measured_library.read(), {"identity_key": "key"}, "chloroform")["id"] == "two"   # the newest
    assert measured_library.find(measured_library.read(), {"identity_key": "key"}, "chloroform", "acetonitrile") is None


def test_keeping_a_compound_again_replaces_its_entry_and_too_few_peaks_keep_nothing(tmp_path):
    peaks = [(MEASURED["H"][0], MEASURED["C"][0]), (MEASURED["H"][1], MEASURED["C"][1])]
    full = {"C": {0: 31.5, 1: 71.6, 2: 31.5}, "H": {0: 1.6, 1: 4.1, 2: 1.6}}
    store, candidate = analysis(tmp_path / "first.rnmr", "CC(C)Cl", full, peaks)
    with store:
        first = measured_library.keep(store, candidate["id"], tmp_path / "library")
        second = measured_library.keep(store, candidate["id"], tmp_path / "library")   # now measured through its own entry
        assert first["id"] != second["id"] and [entry["id"] for entry in measured_library.read(tmp_path / "library")] == [second["id"]]
        assert second["carbons"] == first["carbons"] and second["hydrogens"] == first["hydrogens"]
    lone, single = analysis(tmp_path / "one-peak.rnmr", "CC(C)Cl", full, peaks[:1])
    with lone:
        assert measured_library.keep(lone, single["id"], tmp_path / "library") is None   # one peak does not make an entry
        assert len(measured_library.read(tmp_path / "library")) == 1
