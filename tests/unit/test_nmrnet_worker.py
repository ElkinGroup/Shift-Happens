"""Geometry and nucleus handoff regression checks; no synthetic model claim."""

import pytest
from rdkit import Chem

from reactionnmr.adapters.structures import normalize_structure

from reactionnmr.workers import nmrnet as worker


def request(smiles):
    structure = normalize_structure(smiles)
    return {"mol_block": structure.molblock, "identity_key": structure.identity_key, "atom_ids": list(structure.atom_ids)}


@pytest.mark.parametrize("smiles", ["CC1(C)OB(c2ccccc2)OC1(C)C", "CC1(C)OB(c2ccc(O[Si](C)(C)C)cc2)OC1(C)C"])
def test_boron_geometries_have_parameters_converge_and_preserve_identity(smiles):
    req = request(smiles)
    mol, ids, source_count = worker.prepare_structure(req)
    optimization, validation = worker.optimize_geometry(mol)
    assert optimization["backend"] == "rdkit-UFF"
    assert optimization["converged"] and optimization["return_code"] == 0
    assert optimization["max_gradient_kcal_mol_angstrom"] <= .02
    assert validation["identity_key"] == req["identity_key"]
    assert validation["connectivity_preserved"] and validation["stereochemistry_preserved"]
    assert ids[:source_count] == req["atom_ids"]
    assert all(mol.GetAtomWithIdx(i).GetAtomicNum() == 1 for i in range(source_count, mol.GetNumAtoms()))


def test_failed_optimization_is_rejected_before_inference():
    mol, *_ = worker.prepare_structure(request("CC1(C)OB(c2ccccc2)OC1(C)C"))
    with pytest.raises(worker.WorkerError, match="did not converge") as caught:
        worker.optimize_geometry(mol, max_steps=1)
    assert caught.value.code == "optimization_unconverged"


def test_missing_uff_parameters_are_explicit_failure(monkeypatch):
    from rdkit.Chem import AllChem
    mol, *_ = worker.prepare_structure(request("CC1(C)OB(c2ccccc2)OC1(C)C"))
    monkeypatch.setattr(AllChem, "UFFHasAllMoleculeParams", lambda _: False)
    with pytest.raises(worker.WorkerError, match="lacks parameters"):
        worker.optimize_geometry(mol)


def test_changed_connectivity_and_stereo_are_rejected():
    mol, *_ = worker.prepare_structure(request("F[C@H](Cl)C"))
    worker.optimize_geometry(mol)
    mirrored = Chem.Mol(mol)
    conformer = mirrored.GetConformer()
    for i in range(mirrored.GetNumAtoms()):
        position = conformer.GetAtomPosition(i)
        conformer.SetAtomPosition(i, (-position.x, position.y, position.z))
    with pytest.raises(worker.WorkerError, match="stereochemistry"):
        worker.validate_geometry(mirrored)
    changed = Chem.Mol(mol)
    changed.GetConformer().SetAtomPosition(0, (100., 100., 100.))
    with pytest.raises(worker.WorkerError, match="connectivity"):
        worker.validate_geometry(changed)


def test_undefined_stereo_and_wrong_identity_do_not_reach_geometry():
    with pytest.raises(worker.WorkerError, match="stereochemistry"):
        worker.prepare_structure(request("FC(Cl)C(C)Cl"))   # two centres: diastereomers
    req = request("CCB(O)O")
    req["identity_key"] = "0" * 64
    with pytest.raises(worker.WorkerError, match="identity"):
        worker.prepare_structure(req)


def test_exact_released_scaler_parameters_are_required():
    import numpy as np
    values = np.array([-1., 0., 1.], dtype=np.float32)
    expected = values.copy()
    expected *= 1.7
    expected += 3.2
    assert np.array_equal(worker.decode_shifts(values, {"mean": 3.2, "scale": 1.7}), expected)
    with pytest.raises(worker.WorkerError, match="exact released target scaler"):
        worker.decode_shifts(values, {"mean": 3.2, "scale": -1.7})


def test_a_model_is_read_from_the_mapped_file_and_nothing_of_the_file_stays_in_memory(tmp_path, monkeypatch):
    """Read by Python's own unpickler, the file's storages stayed for as long as the worker lived (Python 3.13)."""
    torch = pytest.importorskip("torch")
    import argparse
    import gc
    import sys
    import types

    class Dictionary:
        @classmethod
        def load(cls, path):
            return cls()

        def add_symbol(self, *arguments, **options):
            pass

    class Model(torch.nn.Module):
        def __init__(self, args, dictionary):
            super().__init__()
            self.layer = torch.nn.Linear(4, 3)

        def register_node_classification_head(self, *arguments, **options):
            pass

    for name, attribute, value in (("unicore.data.dictionary", "Dictionary", Dictionary), ("uninmr.models.unimat", "UniMatModel", Model)):
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:end]), types.ModuleType(".".join(parts[:end])))
        setattr(sys.modules[name], attribute, value)
    weights = {"layer.weight": torch.randn(3, 4), "layer.bias": torch.randn(3)}
    torch.save({"args": argparse.Namespace(selected_atom="H"), "model": weights}, tmp_path / "H.pt")
    opened, read = [], torch.load
    monkeypatch.setattr(torch, "load", lambda *arguments, **options: opened.append(options) or read(*arguments, **options))

    def storages():
        gc.collect()
        return sum(type(thing) is torch.storage.TypedStorage for thing in gc.get_objects())
    before = storages()
    model, _dictionary, head = worker.load_model(tmp_path, {"models": {"1H": {"checkpoint": "H.pt"}}, "dictionary": "dict.txt"}, "1H")
    assert opened == [{"map_location": "cpu", "weights_only": True, "mmap": True}]
    assert head == "nmr_head" and not model.training
    assert all(torch.equal(model.state_dict()[name], value) for name, value in weights.items())
    assert storages() == before
    torch.save({"args": argparse.Namespace(selected_atom="C"), "model": weights}, tmp_path / "H.pt")
    with pytest.raises(worker.WorkerError, match="does not match"):
        worker.load_model(tmp_path, {"models": {"1H": {"checkpoint": "H.pt"}}, "dictionary": "dict.txt"}, "1H")
