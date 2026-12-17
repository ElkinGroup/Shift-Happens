"""How far a predicted 1H shift may miss, by the carbon its proton sits on; the amounts the peaks allow."""
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from reactionnmr import consult, consult_tools, regions, shift_error


def kinds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return {atom.GetIdx(): shift_error.kind(atom) for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs()}


def test_each_proton_has_the_miss_of_its_kind_of_carbon():
    assert set(kinds("Cc1ccccc1").values()) == {"sp3 CH next to C=X, C=C or aryl", "aromatic CH"}   # toluene
    assert kinds("CCO") == {0: "alkyl CH3", 1: "sp3 CH on N, O, S or halogen"}
    assert kinds("CC=O")[1] == "aldehyde or formyl CH" and kinds("CC=C")[2] == "alkene CH" and kinds("CCCC")[1] == "alkyl CH2 or CH"
    assert shift_error.within(Chem.MolFromSmiles("C#C").GetAtomWithIdx(0)) == shift_error.WIDEST == .34
    assert "aromatic CH 0.13" in shift_error.SHEET_NOTE and "on N, O, S or halogen 0.34 ppm" in shift_error.SHEET_NOTE


def test_predict_shifts_says_each_1h_shift_s_usual_miss(monkeypatch):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.Compute2DCoords(mol)
    ids = [f"atom-{index}" for index in range(mol.GetNumAtoms())]
    rows = [{"shift_ppm": 1.2, "atom_ids": ["atom-0:generated-H-1"]}, {"shift_ppm": 3.7, "atom_ids": ["atom-1:generated-H-1"]}]
    entry = {"molecule": {"molblock": Chem.MolToMolBlock(mol), "atom_ids": ids}, "source": {"bundle": {"resonances": {"1H": rows, "13C": []}}}}
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {smiles[0]: entry}, "failed": {}})
    said = consult_tools.predict_shifts(None, {"spectra": [{"solvent": "CDCl3"}]}, "CCO")
    assert said.splitlines()[0].startswith("1H (") and said.endswith("9 in 10 times: 0.15, 0.34")
    entry.pop("molecule")   # a predictor that gives no atoms: the shifts alone, as before
    assert "9 in 10" not in consult_tools.predict_shifts(None, {"spectra": [{"solvent": "CDCl3"}]}, "CCO")


def test_the_peaks_force_a_compound_only_where_nothing_else_reaches_its_peak():
    """A has its own peak at 1.0 (3 H) and shares 7.0 (2 H); B and C each have only a 2 H group at 7.0."""
    peaks = {"ppm": np.array([1.0, 7.0]), "low": np.array([.98, 6.98]), "high": np.array([1.02, 7.02]), "area": np.array([3., 4.])}
    group = lambda ppm, protons: {"ppm": ppm, "sd": .02, "protons": protons}   # noqa: E731
    a, b = {"id": "A", "groups": [group(1., 3), group(7., 2)]}, {"id": "B", "groups": [group(7., 2)]}
    alone = regions.bounds([a, b], peaks, tolerance=0., allowance=0.)
    assert alone["forced"] == ["A", "B"] and math.isclose(alone["low"]["A"], .5, abs_tol=1e-6) and math.isclose(alone["high"]["B"], .5, abs_tol=1e-6)
    per_a = regions.bounds([a, b], peaks, tolerance=0., allowance=0., unit="A")
    assert math.isclose(per_a["low"]["B"], 1., abs_tol=1e-6) and math.isclose(per_a["high"]["B"], 1., abs_tol=1e-6)
    # a look-alike of B: the 7.0 peak's rest may be either's, so neither is forced and each may be absent
    rival = regions.bounds([a, b, {"id": "C", "groups": [group(7., 2)]}], peaks, tolerance=0., allowance=0.)
    assert rival["forced"] == ["A"] and rival["low"]["B"] < 1e-6 and math.isclose(rival["high"]["B"], .5, abs_tol=1e-6)
    per_b = regions.bounds([a, b, {"id": "C", "groups": [group(7., 2)]}], peaks, tolerance=0., allowance=0., unit="B")
    assert per_b["high"]["A"] == math.inf   # B may be absent, so A per mol of B has no limit

