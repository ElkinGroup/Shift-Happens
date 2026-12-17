"""Geometry/atom-map tests use RDKit, without substituting fake model weights."""
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from reactionnmr.adapters.structures import normalize_structure


@pytest.fixture
def worker():
    from reactionnmr.workers import csp5
    return csp5


def request(smiles="CO[Si](C)(C)C"):
    molecule = normalize_structure(smiles)
    return {"mol_block": molecule.molblock, "atom_ids": list(molecule.atom_ids), "identity_key": molecule.identity_key}


def test_silicon_geometry_and_hydrogen_mapping_preserve_source_order(worker):
    captured = request()
    mol, ids, source_indices, generated, _, key = worker.prepare_structure(captured)
    assert ids[:len(captured["atom_ids"])] == captured["atom_ids"]
    assert key == captured["identity_key"]
    assert all(mol.GetAtomWithIdx(index).GetAtomicNum() == 1 for index in generated)
    assert all(mol.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx() == source_indices[index] for index in generated)
    calls = []
    geometries, backend = worker.checked_geometries(mol, {"seed": 2026, "num_conformers": 1, "max_iterations": 1000}, lambda: calls.append(True))
    assert backend in ("MMFF94", "UFF") and len(geometries) == 1 and calls
    assert worker.identity(geometries[0][0])[1] == key
    assert len(geometries[0][2]) == len(ids)


def test_failed_optimization_is_rejected(worker, monkeypatch):
    mol, *_ = worker.prepare_structure(request("CCO"))

    class FailedForceField:
        def Minimize(self, **kwargs):
            return 1

    monkeypatch.setattr(AllChem, "MMFFGetMoleculeForceField", lambda *args, **kwargs: FailedForceField())
    with pytest.raises(worker.WorkerError, match="did not converge"):
        worker.checked_geometries(mol, {"seed": 2026, "num_conformers": 1, "max_iterations": 1000}, lambda: None)


def test_boron_is_not_silently_encoded_as_unknown(worker):
    with pytest.raises(worker.WorkerError, match="B"):
        worker.prepare_structure(request("CB(O)O"))


@pytest.mark.parametrize("smiles", ["c1cc[nH+]cc1", "CCOc1ccc(cc1)[N+]#N", "CC(=O)[O-]"])
def test_a_single_ion_gets_a_checked_geometry(worker, smiles):
    mol, ids, *_, key = worker.prepare_structure(request(smiles))
    geometries, _ = worker.checked_geometries(mol, {"seed": 2026, "num_conformers": 1, "max_iterations": 1000}, lambda: None)
    assert worker.identity(geometries[0][0])[1] == key and len(geometries[0][2]) == len(ids)   # the charge survives the geometry


def test_a_salt_is_refused_with_the_way_to_draw_it(worker):
    with pytest.raises(worker.WorkerError, match="without its counter-ion"):
        worker.prepare_structure(request("c1cc[nH+]cc1.[Cl-]"))


def test_existing_explicit_h_atoms_keep_their_original_ids(worker):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    block = Chem.MolToMolBlock(mol)
    ids = [f"saved-{index}" for index in range(mol.GetNumAtoms())]
    expanded, returned, source, generated, _, _ = worker.prepare_structure({"mol_block": block, "atom_ids": ids, "identity_key": worker.identity(mol)[1]})
    assert expanded.GetNumAtoms() == len(ids)
    assert returned == ids and source == list(range(len(ids))) and generated == []


def test_identity_mismatch_fails_before_embedding(worker):
    captured = request()
    captured["identity_key"] = "0" * 64
    with pytest.raises(worker.WorkerError, match="identity"):
        worker.prepare_structure(captured)


def test_a_request_for_many_says_why_a_structure_cannot_be_taken_and_checks_its_size(worker):
    from rdkit import Chem
    assert worker.unusable(Chem.MolFromSmiles("CCO")) is None
    assert worker.unusable(Chem.MolFromSmiles("CC(Cl)C(C)O"))[1] == "undefined_stereo"     # two centres left open: diastereomers
    assert "counter-ion" in worker.unusable(Chem.MolFromSmiles("c1cc[nH+]cc1.[Cl-]"))[0]
    runtime = {"timeout_seconds": 5, "asset_sha256": {}, "threads": 1, "device": "cpu", "seed": 2026}
    for smiles in ([], ["C"] * (worker.MOST_AT_ONCE + 1), ["CCO", 5]):
        with pytest.raises(worker.WorkerError, match="1 to 200 SMILES"):
            worker.predict_many({"kind": "many", "smiles": smiles, "runtime": runtime}, "unused")
    with pytest.raises(worker.WorkerError, match="solvent-specific CSP5 model is missing"):
        worker.predict_many({"kind": "many", "smiles": ["CCO"], "solvent_model": "CSP5-1H-cd3cn", "runtime": runtime}, "unused")


LINEAR = {"diazo compound": "[N-]=[N+]=Cc1ccccc1", "azide": "CCN=[N+]=[N-]", "isocyanate": "CN=C=O",
          "carbodiimide": "CN=C=NC", "allene": "CC=C=CC"}


@pytest.mark.parametrize("smiles", LINEAR.values(), ids=LINEAR.keys())
def test_a_double_bond_to_a_linear_atom_has_no_geometry_to_specify(worker, smiles):
    from reactionnmr import workers
    from reactionnmr.workers import nmrnet
    molecule = Chem.MolFromSmiles(smiles)
    assert any(element.type == Chem.StereoType.Bond_Double for element in Chem.FindPotentialStereo(molecule))   # RDKit reports one
    assert workers.open_stereo(molecule) == [] and worker.unusable(molecule) is None
    assert not any("stereochemistry" in text for text in normalize_structure(smiles).restrictions)
    if "+" in smiles:   # NMRNet takes no atom with a formal charge; that rule is its own and stands
        with pytest.raises(nmrnet.WorkerError, match="neutral"):
            nmrnet.prepare_structure(request(smiles))
    else:
        nmrnet.prepare_structure(request(smiles))


@pytest.mark.parametrize("smiles", ["CC=CC", "CC=NC", "CC=C=C=CC", "CC=CN=[N+]=[N-]", "CC(Cl)C(C)O", "C[C@H](O)C(C)Cl"],
                         ids=["alkene", "imine", "butatriene", "alkene beside an azide", "two stereocentres",
                              "one centre set, one open"])
def test_a_geometry_or_centre_that_is_really_open_is_still_refused(worker, smiles):
    from reactionnmr import workers
    molecule = Chem.MolFromSmiles(smiles)
    assert workers.open_stereo(molecule) and worker.unusable(molecule)[1] == "undefined_stereo"
    assert any("Unspecified stereochemistry" in text for text in normalize_structure(smiles).restrictions)
    assert workers.open_stereo(Chem.MolFromSmiles("C/C=C/C")) == []


MIRROR_ONLY = {"limonene": "C=C(C)C1CC=C(C)CC1", "linalool": "C=CC(C)(O)CCC=C(C)C", "2-butanol": "CCC(C)O"}


@pytest.mark.parametrize("smiles", MIRROR_ONLY.values(), ids=MIRROR_ONLY.keys())
def test_a_choice_between_mirror_images_only_is_predicted_as_one_enantiomer(worker, smiles):
    """Both enantiomers give one NMR spectrum in an achiral solvent: limonene,
    written without its centre by the name table, read "not checked" in a batch run."""
    from reactionnmr import workers
    from reactionnmr.workers import nmrnet
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    chosen = workers.one_enantiomer(molecule)
    assert chosen is not None and workers.open_stereo(chosen) == []
    assert [atom.GetAtomicNum() for atom in chosen.GetAtoms()] == [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    assert workers.one_enantiomer(Chem.Mol(molecule)) is not None and Chem.MolToSmiles(workers.one_enantiomer(molecule)) == Chem.MolToSmiles(chosen)
    assert worker.unusable(molecule) is None
    assert workers.MIRROR_ONLY in normalize_structure(smiles).restrictions
    expanded = worker.prepare_structure(request(smiles))[0]
    assert workers.open_stereo(Chem.RemoveHs(expanded)) == [] and worker.mirrored(request(smiles))
    assert workers.open_stereo(Chem.RemoveHs(nmrnet.prepare_structure(request(smiles))[0])) == [] and nmrnet.mirrored(request(smiles))
    assert not worker.mirrored(request("CCO"))


def test_one_answer_that_fails_its_checks_drops_its_structure_alone(monkeypatch, tmp_path):
    """A pool's batch of proposals once failed whole ("CSP5 returned shifts that do not belong to the structure asked
    for") because one proposal had a centre left open: one bad answer now drops only its own structure."""
    from reactionnmr import workers
    from reactionnmr.adapters import csp5 as adapter

    def answer(smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        ids = [f"a{atom.GetIdx()}" for atom in mol.GetAtoms()]
        rows = {isotope: [{"shift_ppm": 1.0, "atom_ids": [ids[atom.GetIdx()]]} for atom in mol.GetAtoms()
                          if atom.GetAtomicNum() == number] for isotope, number in (("1H", 1), ("13C", 6))}
        return {"molblock": Chem.MolToMolBlock(mol), "atom_ids": ids, "resonances": rows}

    batch = ["CCO", "C=C(C)C1CC=C(C)CC1", "CC(C)=O"]
    good = {"CCO": answer("CCO"), "C=C(C)C1CC=C(C)CC1": answer(workers.submitted_smiles("C=C(C)C1CC=C(C)CC1")),
            "CC(C)=O": answer("CCCO")}   # the last answers for another structure
    monkeypatch.setattr(workers, "run", lambda *arguments, **options: {
        "provider": adapter.PROVIDER, "kind": "many", "predicted": good, "failed": {}, "model": "m"})
    tool = object.__new__(adapter.LocalCSP5Adapter)
    tool.config, tool.root, tool._custom_root = {"timeout_seconds": 5}, tmp_path, True
    monkeypatch.setattr(tool, "validate_assets", lambda cancelled: None)
    import threading
    out = tool.predict_many(batch, None, threading.Event())
    assert sorted(out["predicted"]) == ["C=C(C)C1CC=C(C)CC1", "CCO"]   # limonene, predicted as one enantiomer, is kept
    assert out["failed"] == {"CC(C)=O": "CSP5 returned shifts that do not belong to the structure asked for."}
    assert workers.submitted_smiles("CC(O)C(C)Cl") == "CC(O)C(C)Cl" and workers.submitted_smiles("CCO") == "CCO"


@pytest.fixture
def fake_csp5(worker, monkeypatch):
    """CSP5's conformer embedding and predict_mols stood in for: one conformer per structure, in the atom order of the
    SMILES asked; one record per structure predict_mols takes, each shift 1 + the record's number; like CSP5, it drops
    a structure without carbon and renumbers."""
    import sys
    import types

    def embed_worker(task):
        index, smiles = task[:2]
        return "ok", smiles, [{"input_index": index, "mol": Chem.AddHs(Chem.MolFromSmiles(smiles)), "conformer_rank": 0}]

    def predict_mols(mols, smiles, nucleus, **options):
        taken = [mol for mol in mols if any(atom.GetSymbol() == "C" for atom in mol.GetAtoms())]
        records, rows = [], []
        for number, mol in enumerate(taken):
            records.append(types.SimpleNamespace(molecule_id=number, mol=mol))
            rows += [{"molecule_id": number, "atom_index": atom.GetIdx(), "shift_ppm": 1. + number}
                     for atom in mol.GetAtoms() if atom.GetSymbol() == nucleus[-1:] or (nucleus == "13C" and atom.GetSymbol() == "C")
                     if (nucleus == "1H") == (atom.GetSymbol() == "H")]
        return types.SimpleNamespace(molecule_records=records,
                                     predictions=types.SimpleNamespace(to_dict=lambda orient: rows))

    api = types.ModuleType("csp5.api")
    api.predict_mols = predict_mols
    core = types.ModuleType("csp5._runtime.cascade_core")
    core._normalize_random_seed, core._embed_worker = (lambda seed: seed), embed_worker
    runtime_package = types.ModuleType("csp5._runtime")
    runtime_package.cascade_core = core
    monkeypatch.setitem(sys.modules, "csp5", types.ModuleType("csp5"))
    monkeypatch.setitem(sys.modules, "csp5.api", api)
    monkeypatch.setitem(sys.modules, "csp5._runtime", runtime_package)
    monkeypatch.setitem(sys.modules, "csp5._runtime.cascade_core", core)
    monkeypatch.setattr(worker, "_ready", lambda runtime, root, check: None)
    runtime = {"timeout_seconds": 5, "asset_sha256": {}, "threads": 1, "device": "cpu", "seed": 2026}
    return lambda smiles: worker.predict_many({"kind": "many", "smiles": smiles, "runtime": runtime}, "unused")


def test_a_structure_csp5_drops_does_not_shift_the_answers_of_those_after_it(fake_csp5):
    """CSP5 numbers its records over the structures it takes: with water first, every later answer used to be refused."""
    out = fake_csp5(["O", "NC(=O)c1ccccc1", "CC(C)NC(C)C"])
    assert sorted(out["predicted"]) == ["CC(C)NC(C)C", "NC(=O)c1ccccc1"] and list(out["failed"]) == ["O"]
    assert {row["shift_ppm"] for row in out["predicted"]["CC(C)NC(C)C"]["resonances"]["1H"]} == {2.}   # its own answer, not another's


def test_two_spellings_of_one_structure_in_a_request_each_get_their_own_answer_in_their_own_atom_order(fake_csp5):
    """Live, 2026-11-30: a proposal as written and its canonical form, predicted ahead in one request, gave the
    canonical one both records (numbered as written) and the written one none ("could not make a 3D structure")."""
    written, canonical = "Brc1ccc(Cl)c(N)c1", "Nc1cc(Br)ccc1Cl"
    out = fake_csp5([written, canonical])
    assert sorted(out["predicted"]) == sorted([written, canonical]) and out["failed"] == {}
    for text, first in ((written, "Br"), (canonical, "N")):
        mol = Chem.MolFromMolBlock(out["predicted"][text]["molblock"], removeHs=False)
        assert mol.GetAtomWithIdx(0).GetSymbol() == first   # numbered as that spelling numbers its atoms
