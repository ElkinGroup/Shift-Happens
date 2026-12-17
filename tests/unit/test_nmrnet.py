"""NMRNet transport qualification uses explicit fixtures, never model evidence."""
from copy import deepcopy
import hashlib
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from reactionnmr import workers
from reactionnmr.adapters import nmrnet
from reactionnmr.adapters.structures import normalize_structure
from reactionnmr.workers import nmrnet as worker


@pytest.fixture
def config(tmp_path):
    """A prediction folder with placeholder files; returns its manifest. The folder is ``tmp_path / "prediction"``."""
    root = tmp_path / "prediction"
    assets = {}
    for name in ("nmrnet/mol_dict.txt", "nmrnet/H-checkpoint_best.pt", "nmrnet/C-checkpoint_best.pt", "nmrnet/unicore/utils.py"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        assets[name] = hashlib.sha256(name.encode()).hexdigest()
    manifest = {"schema_version": 2, "source_revision": "1" * 40, "weights_record": "19142375", "device": "cpu",
                "dictionary": "nmrnet/mol_dict.txt", "asset_sha256": assets, "max_steps": 2000,
                "models": {nucleus: {"checkpoint": f"nmrnet/{nucleus[-1]}-checkpoint_best.pt", "scaler": {"mean": 3.2, "scale": 1.7}}
                           for nucleus in ("1H", "13C")}}
    (root / nmrnet.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture
def adapter(config, tmp_path):
    return nmrnet.NMRNetAdapter(root=tmp_path / "prediction")


def molecule(smiles="CC1(C)OB(c2ccc(O[Si](C)(C)C)cc2)OC1(C)C"):
    record = normalize_structure(smiles)
    return {"molblock": record.molblock, "identity_key": record.identity_key, "atom_ids": list(record.atom_ids)}


def test_wrong_saved_identity_and_unsupported_charge_are_rejected(adapter):
    candidate = molecule()
    candidate["identity_key"] = "0" * 64
    with pytest.raises(nmrnet.NMRNetError, match="identity"):
        adapter.prepare(candidate, "chloroform")
    with pytest.raises(nmrnet.NMRNetError, match="neutral"):
        adapter.prepare(molecule("C[N+](C)(C)C"), "chloroform")


def test_changed_files_unpinned_checkpoints_and_invalid_scalers_are_rejected(adapter, config):
    adapter.validate_assets(threading.Event())
    (adapter.root / "nmrnet" / "H-checkpoint_best.pt").write_bytes(b"different weights")
    with pytest.raises(nmrnet.NMRNetError, match="missing or have changed"):
        adapter.validate_assets(threading.Event())
    broken = deepcopy(config)
    del broken["asset_sha256"]["nmrnet/C-checkpoint_best.pt"]
    with pytest.raises(nmrnet.NMRNetError):
        nmrnet.NMRNetAdapter(config=broken, root=adapter.root)
    broken = deepcopy(config)
    broken["models"]["13C"]["scaler"]["scale"] = -1.7
    with pytest.raises(nmrnet.NMRNetError):
        nmrnet.NMRNetAdapter(config=broken, root=adapter.root)
    old = {"schema_version": 1, "backend": "wsl", "weights_record": "19142375", "device": "cpu"}
    with pytest.raises(nmrnet.NMRNetError):
        nmrnet.NMRNetAdapter(config=old, root=adapter.root)


def test_a_cancelled_request_does_not_reach_the_worker_and_the_request_goes_to_the_nmrnet_worker(adapter, tmp_path, monkeypatch):
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    event = threading.Event()
    event.set()
    monkeypatch.setattr(workers, "run", lambda *arguments: pytest.fail("the worker must not start"))
    with pytest.raises(nmrnet.NMRNetCancelled):
        adapter.run(request, expected, tmp_path / "job", event)
    observed = {}

    def run(name, root, request, directory, cancelled, timeout, stages, progress):
        observed.update(name=name, root=root, timeout=timeout)
        raise workers.WorkerError("No PyTorch.", "runtime_failed")

    monkeypatch.setattr(workers, "run", run)
    with pytest.raises(nmrnet.NMRNetError, match="No PyTorch"):
        adapter.run(request, expected, tmp_path / "job", threading.Event())
    assert observed == {"name": "nmrnet", "root": adapter.root, "timeout": 180.0}


def test_status_names_accuracy_gap_without_loading_torch(adapter, monkeypatch):
    monkeypatch.setattr(workers, "runtime_root", lambda: adapter.root)
    state = nmrnet.nmrnet_runtime_status()
    assert state["available"]
    assert "not established" in state["accuracy_caveat"]
    assert 5 in state["supported_elements"] and 14 in state["supported_elements"]
    (adapter.root / "nmrnet" / "mol_dict.txt").unlink()
    assert nmrnet.nmrnet_runtime_status()["available"] is False


def test_receipt_rejects_changed_mapping_geometry_and_accuracy_claim(adapter, monkeypatch):
    """Inject fake shifts solely to test the protocol, not scientific accuracy."""
    req, expected, _ = adapter.prepare(molecule(), "chloroform")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(worker, "_CHECKED", set())

    def fake_shifts(mol, root, runtime, nucleus, check):
        number = 1 if nucleus == "1H" else 6
        return {a.GetIdx(): float(a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() == number}

    monkeypatch.setattr(worker, "predict_nucleus", fake_shifts)
    receipt = worker.predict(req, adapter.root)
    adapter.validate_result(receipt, req, expected)
    broken = deepcopy(receipt)
    broken["per_atom_shifts"][0]["atom_id"] = "wrong atom"
    with pytest.raises(nmrnet.NMRNetError):
        adapter.validate_result(broken, req, expected)
    broken = deepcopy(receipt)
    broken["raw_response"]["optimization"]["converged"] = False
    with pytest.raises(nmrnet.NMRNetError):
        adapter.validate_result(broken, req, expected)
    broken = deepcopy(receipt)
    broken["accuracy_caveat"] = "High confidence for B + Si"
    with pytest.raises(nmrnet.NMRNetError):
        adapter.validate_result(broken, req, expected)


def test_a_boron_compound_with_one_stereocentre_left_open_is_answered_as_the_enantiomer_the_worker_built(adapter, monkeypatch):
    """Mirror images share a spectrum: the worker builds one, and its receipt names that one as the geometry it checked."""
    flat = molecule("CC(c1ccccc1)B1OC(C)(C)C(C)(C)O1")
    req, expected, _ = adapter.prepare(flat, "chloroform")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(worker, "_CHECKED", set())
    monkeypatch.setattr(worker, "predict_nucleus", lambda mol, root, runtime, nucleus, check: {
        a.GetIdx(): float(a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() == (1 if nucleus == "1H" else 6)})
    receipt = worker.predict(req, adapter.root)
    built = receipt["raw_response"]["geometry_validation"]["identity_key"]
    assert built != flat["identity_key"] and receipt["identity_key"] == flat["identity_key"]
    assert built in {molecule(f"C[C{mark}H](c1ccccc1)B1OC(C)(C)C(C)(C)O1")["identity_key"] for mark in ("@", "@@")}
    adapter.validate_result(receipt, req, expected)
    for other in (flat["identity_key"], molecule("CC1(C)OB(c2ccccc2)OC1(C)C")["identity_key"]):   # not the one built
        broken = deepcopy(receipt)
        broken["raw_response"]["geometry_validation"]["identity_key"] = other
        with pytest.raises(nmrnet.NMRNetError):
            adapter.validate_result(broken, req, expected)


def test_the_worker_refuses_a_file_that_differs_from_the_manifest(adapter, monkeypatch):
    req, _, _ = adapter.prepare(molecule(), "chloroform")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(worker, "_CHECKED", set())
    (adapter.root / "nmrnet" / "unicore" / "utils.py").write_text("changed", encoding="utf-8")
    with pytest.raises(workers.WorkerError, match="has changed"):
        worker.predict(req, adapter.root)
