"""The detection reach of a spectrum: the least amount it shows, as a fraction of a compound in the tube (made-up data)."""
import numpy as np
import pytest
from rdkit import Chem

from reactionnmr.detection_reach import least_fraction, reach
from reactionnmr.multispectral import _expanded
from reactionnmr.store import Store

STANDARD = "Cc1cc(C)cc(C)c1"   # on the app's list of internal standards
OTHER = "CC(C)=O"


def _molecule(identifier, smiles):
    mol = Chem.MolFromSmiles(smiles)
    molecule = {"id": identifier, "molblock": Chem.MolToMolBlock(mol), "atom_ids": [f"atom-{i}" for i in range(mol.GetNumAtoms())]}
    expanded, lookup = _expanded(molecule)
    hydrogens = {}
    for atom_id, index in lookup.items():
        atom = expanded.GetAtomWithIdx(index)
        if atom.GetAtomicNum() == 1:
            hydrogens.setdefault(molecule["atom_ids"][atom.GetNeighbors()[0].GetIdx()], []).append(atom_id)
    return molecule, hydrogens


def _resonances(hydrogens, proton, carbon):
    """Predicted shifts, one row per hydrogen (as the predictors give them) and per carbon."""
    return {"1H": [{"shift_ppm": proton[c], "atom_ids": [h]} for c, hs in hydrogens.items() for h in hs],
            "13C": [{"shift_ppm": ppm, "atom_ids": [c]} for c, ppm in carbon.items()]}


def _project(store, experiment, scan, compounds, standard_smiles=STANDARD):
    """A saved comparison of one spectrum with a standard ("std") and one other compound ("other")."""
    inputs = {"candidates": [], "molecules": {}, "sources_by_experiment": {experiment["id"]: {}}, "experiments": [experiment]}
    results = []
    for identifier, (smiles, name, status, proton, carbon, assigned) in compounds.items():
        if identifier == "std":
            smiles = standard_smiles
        store.put("candidate", {"id": identifier, "name": name, "smiles": smiles, "molecule_id": "m-" + identifier})
        molecule, hydrogens = _molecule("m-" + identifier, smiles)
        inputs["candidates"].append({"id": identifier, "molecule_id": molecule["id"], "included": True})
        inputs["molecules"][molecule["id"]] = molecule
        inputs["sources_by_experiment"][experiment["id"]][identifier] = {
            "id": "p-" + identifier, "bundle": {"resonances": _resonances(hydrogens, proton, carbon)}}
        results.append({"candidate_id": identifier, "matches": [],
                        "distinct": {"status": status, "assigned": [dict(entry, experiment_id=experiment["id"]) for entry in assigned]}})
    store.put("spectral-screen", {"id": "screen-test", "consumed_inputs": inputs, "scans": [scan], "results": results})


# made-up shifts: the standard's methyl carbons are atoms 0, 4, 7 and its ring CH carbons 2, 5, 8
STD_H = {"atom-0": 2.3, "atom-4": 2.3, "atom-7": 2.3, "atom-2": 6.84, "atom-5": 6.84, "atom-8": 6.84}
STD_C = {"atom-0": 21.1, "atom-4": 21.1, "atom-7": 21.1, "atom-2": 127.2, "atom-5": 127.2, "atom-8": 127.2}
OTHER_H, OTHER_C = {"atom-0": 1.5, "atom-2": 1.5}, {"atom-0": 30., "atom-2": 30.}


def _proton_scan():
    # noise 2, threshold 20: the picker's floor is S/N 10. Standard: methyl 9 H at S/N 9000 (1000 per H), ring 3 H at
    # S/N 2400 (800 per H). The other compound's 6 H give S/N 60000 at 1.5 ppm. A solvent line at 3.0 ppm was taken
    # away first (conditioning): its misfit hides 2.9 to 3.1 ppm, where a peak needs 240 (S/N 120) at least.
    peaks = [{"id": "p1", "ppm": 1.5, "prominence_snr": 60000.}, {"id": "p2", "ppm": 2.31, "prominence_snr": 9000.},
             {"id": "p3", "ppm": 6.80, "prominence_snr": 2400.}]
    return {"experiment_id": "e-1h", "isotope": "1H", "noise_sigma": 2., "prominence_threshold": 20., "tolerance_ppm": .2,
            "peaks": peaks, "excluded_peaks": [], "medium": [{"ppm": 3.0, "height": 2e5, "owner": "test solvent"}],
            "hidden_regions": [[2.9, 2.97, 240.], [2.97, 3.03, 5000.], [3.03, 3.1, 240.]]}


def test_least_fraction_is_the_floor_over_the_reference_per_nucleus():
    assert least_fraction(9., 600., 3) == pytest.approx(.045)
    assert least_fraction(10., 100., 1) == pytest.approx(.1)
    with pytest.raises(ValueError):
        least_fraction(9., 0., 3)


def test_without_a_standard_the_strongest_found_compound_is_the_reference(tmp_path):
    with Store(tmp_path / "x.rnmr") as store:
        _project(store, {"id": "e-1h", "dimension": 1, "isotopes": ["1H"]}, _proton_scan(), {
            "std": (STANDARD, "Test arene", "found", STD_H, STD_C, []),
            "other": (OTHER, "Test compound", "found", OTHER_H, OTHER_C, [])}, standard_smiles="Cc1cc(C)cc(C)n1")
        result = reach(store, "e-1h")
        assert reach(store, "no-such-spectrum") is None
    assert result["against"] == "other" and result["least_fraction"] == pytest.approx(10 / (60000 / 6))


def test_a_missing_signal_is_silent_only_below_the_floor_at_the_most_the_compound_can_be():
    from reactionnmr.detection_reach import silent

    hsqc = {"least_fraction": .11, "against": "mesitylene"}   # shows a compound only above 11 % of mesitylene per H
    assert silent(1, hsqc, .05)        # one H at 5 % at most: below the floor, says nothing
    assert not silent(3, hsqc, .05)    # a methyl at 5 %: 15 %, it would show
    assert not silent(1, hsqc, None) and not silent(1, {"least_fraction": None}, .01)   # unknown: never silent


def test_a_peak_assigned_to_the_standard_is_not_another_found_compounds_by_its_predicted_shift(tmp_path):
    """A found compound with no assigned cross-peak in this map claims the tallest peak near each predicted signal; the
    standard's assigned cross-peaks stay the standard's, and the reach is stated against it."""
    with Store(tmp_path / "x.rnmr") as store:
        z = np.random.default_rng(0).normal(size=(32, 2048))
        experiment = {"id": "e-hsqc", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "data_hash": store.write_array(z)}
        scan = {"experiment_id": "e-hsqc", "dimension": 2, "kind": "HSQC", "parameters": {"floor": 10.},
                "tolerances_ppm": [.2, 2.], "peaks": [{"id": "h1", "positions": [2.31, 21.2], "magnitude": 900.},
                                                      {"id": "h2", "positions": [6.80, 127.0], "magnitude": 600.}]}
        near = ({atom: ppm - .05 for atom, ppm in STD_H.items()}, {atom: ppm + .4 for atom, ppm in STD_C.items()})   # beside both
        _project(store, experiment, scan, {
            "std": (STANDARD, "Test standard", "found", STD_H, STD_C,
                    [{"kind": "HSQC", "position": [2.3, 21.1], "peak": [2.31, 21.2]},
                     {"kind": "HSQC", "position": [6.84, 127.2], "peak": [6.80, 127.0]}]),
            "other": (STANDARD, "Test compound", "found", *near, [])})   # an isomer, say: its predictions sit on the standard's peaks
        result = reach(store, "e-hsqc")
    assert result["against"] == "std" and result["least_fraction"] == pytest.approx(.1)
