"""Synthetic protocol fixtures test mappings and persistence, not model accuracy."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from rdkit import Chem

from reactionnmr.adapters import native_couplings as native
from reactionnmr.analysis import AnalysisController
from reactionnmr.comparison import build_component
from reactionnmr.exports import export_data
from reactionnmr.jobs import JobCoordinator
from reactionnmr.providers import ProviderWorkflow
from reactionnmr.store import Store


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    exe, script = tmp_path / "fixture.exe", tmp_path / "fixture.qs"
    exe.write_text("Synthetic executable; never launched")
    script.write_text("Synthetic script; never launched")
    monkeypatch.setattr(native, "runtime_status", lambda settings=None: {
        "available": True, "executable": str(exe), "script": str(script)})
    with Store(tmp_path / "couplings.rnmr") as store:
        controller = AnalysisController(store)
        candidate = controller.add_structure("CCO", "Ethanol fixture")
        molecule = store.get("molecule", candidate["molecule_id"])
        request, key = native.prepare(molecule, "CDCl3")
        request["request_id"] = "synthetic-request"
        mol = Chem.MolFromMolBlock(request["molblock"], removeHs=False)
        entries = {}
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                continue
            i, parent = atom.GetIdx()+1, atom.GetNeighbors()[0].GetIdx()+1
            pattern = {1: "J(1,2)=7t", 2: "J(2,1)=7q J(2,2)=-12d", 3: "s"}[parent]
            entries[str(i)] = {"atom": {"index": i}, "Shift": str(float(parent)), "J String": pattern}
        raw = {"completed": True, "engine": native.ENGINE, "mnova_version": "17.0.0-fixture",
               "request_id": request["request_id"], "mol_sha256": request["mol_sha256"],
               "solvent": "Chloroform-d", "native_molblock": request["molblock"],
               "results": [{"sdfindex": 0, "solvent": "Chloroform-d", "prediction": {"metaData": {"atoms": entries}}}]}
        yield store, controller, candidate, molecule, request, raw, key


def test_atom_mapping_triplet_quartet_and_equivalent_protons(fixture):
    _, _, _, _, request, raw, _ = fixture
    bundle = native.normalize_result(raw, request)
    assert not bundle["warnings"]
    assert len(bundle["couplings"]) == 7  # six vicinal pairs and preserved geminal pair
    assert sum(c["coupling_hz"] == -12 for c in bundle["couplings"]) == 1
    patterns = list(bundle["patterns"].values())
    assert [p["couplings_hz"] for p in patterns] == [[7, 7]]*3 + [[7, 7, 7]]*2 + [[]]
    assert all(c["uncertainty_hz"] is None for c in bundle["couplings"])
    group = {"atom_ids": request["atom_ids"][3:6]}
    assert native.pattern_for_peak(group, bundle)["couplings_hz"] == [7, 7]
    assert native.pattern_for_peak({"atom_ids": request["atom_ids"][5:7]}, bundle) is None


@pytest.mark.parametrize("change", ["solvent", "version", "receipt", "order", "reciprocal"])
def test_reject_mismatched_native_results(fixture, change):
    _, _, _, _, request, original, _ = fixture
    raw = deepcopy(original)
    if change == "solvent":
        raw["results"][0]["solvent"] = "Methanol-d4"
    elif change == "version":
        raw["mnova_version"] = "16.0"
    elif change == "receipt":
        raw["mol_sha256"] = "another structure"
    elif change == "order":
        mol = Chem.MolFromMolBlock(request["molblock"], removeHs=False)
        raw["native_molblock"] = Chem.MolToMolBlock(Chem.RenumberAtoms(mol, [1,0]+list(range(2,mol.GetNumAtoms()))))
    else:
        atoms = raw["results"][0]["prediction"]["metaData"]["atoms"]
        atoms["7"]["J String"] = "J(2,1)=8q J(2,2)=-12d"
    with pytest.raises(native.CouplingError):
        native.normalize_result(raw, request)


def test_unsupported_or_unmapped_patterns_stay_explicitly_unknown(fixture):
    _, _, _, _, request, raw, _ = fixture
    raw["results"][0]["prediction"]["metaData"]["atoms"]["4"]["J String"] = "J(1,99)=7t"
    bundle = native.normalize_result(raw, request)
    assert bundle["warnings"]
    assert not bundle["patterns"][request["atom_ids"][3]]["usable"]
    assert native.pattern_for_peak({"atom_ids": [request["atom_ids"][3]]}, bundle) is None


def wait_job(store, job):
    deadline = time.monotonic()+8
    while time.monotonic() < deadline:
        latest = store.get("job", job["id"])
        if latest["state"] not in ("queued", "running"):
            return latest
        time.sleep(.01)
    raise AssertionError("Fixture job timed out")


def test_workflow_cache_render_report_and_reopen(fixture, monkeypatch, tmp_path):
    store, controller, candidate, _, request, raw, _ = fixture
    calls = []
    def run(req, directory, cancelled, progress):
        calls.append(req)
        receipt = dict(raw, mol_sha256=req["mol_sha256"])
        return native.normalize_result(receipt, dict(req, request_id=raw["request_id"])), receipt
    monkeypatch.setattr(native, "run", run)
    coordinator = JobCoordinator(store)
    try:
        workflow = ProviderWorkflow(controller, coordinator)
        first = wait_job(store, workflow.predict_couplings(candidate["id"], solvent="CDCl3"))
        assert first["state"] == "completed", first
        second = wait_job(store, workflow.predict_couplings(candidate["id"], solvent="CDCl3"))
        assert second["state"] == "completed" and second["result"]["cache_hit"]
        assert len(calls) == 1 and len(store.list("coupling-prediction")) == 1
        axis = np.linspace(5, 0, 10001)
        experiment = controller.add_experiment({"name": "Fixture", "kind": "1H", "solvent": "CDCl3",
            "axes": [{"values": axis, "isotope": "1H", "frequency_mhz": 400}], "data": np.ones(len(axis))})
        prediction = store.put("prediction", {"candidate_id": candidate["id"], "status": "completed", "provider": "CSP5",
            "bundle": {"accepted_solvent": "chloroform", "couplings": None, "resonances": {"1H": [
                {"shift_ppm": 1.1, "atom_ids": request["atom_ids"][3:6], "weight": 3}]}}})
        component = {"candidate_id": candidate["id"]}
        rendered = build_component(store, experiment["id"], component)
        assert rendered["peaks"][0]["couplings_hz"] == [7, 7]
        assert len(rendered["peaks"][0]["lines_ppm"]) == 3
        assert rendered["peaks"][0]["ppm"] == 1.1
        assert "Modgraph" in rendered["source_label"]
        assert store.get("prediction", prediction["id"]) == prediction
        component["splitting_overrides"] = {"0": {"prediction_id": prediction["id"], "couplings_hz": [3]}}
        assert len(build_component(store, experiment["id"], component)["peaks"][0]["lines_ppm"]) == 2
        assert native.matching_prediction(store, candidate["id"], "MeOD") is None
        np.testing.assert_array_equal(store.read_array(experiment["data_hash"]), np.ones(len(axis)))
        paths = export_data(store, tmp_path / "report")
        snapshot = json.loads(Path(paths["json"]).read_text())
        assert len(snapshot["records"]["coupling-prediction"]) == 1
        backup = tmp_path / "saved.zip"
        store.backup(backup)
        Store.restore_archive(backup, tmp_path / "reopened.rnmr")
        with Store(tmp_path / "reopened.rnmr") as reopened:
            assert native.matching_prediction(reopened, candidate["id"], "CDCl3")
    finally:
        coordinator.shutdown(wait=True)


def test_cancellation_does_not_publish(fixture, monkeypatch):
    store, controller, candidate, _, _, _, _ = fixture
    started = threading.Event()
    def run(request, directory, cancelled, progress):
        started.set()
        assert cancelled.wait(5)
        raise native.CouplingCancelled("Synthetic cancellation")
    monkeypatch.setattr(native, "run", run)
    coordinator = JobCoordinator(store)
    try:
        job = ProviderWorkflow(controller, coordinator).predict_couplings(candidate["id"], solvent="CDCl3")
        assert started.wait(5)
        coordinator.cancel(job["id"])
        assert wait_job(store, job)["state"] == "cancelled"
    finally:
        coordinator.shutdown(wait=True)
    assert not store.list("coupling-prediction")


def test_license_failure_keeps_shifts_and_can_retry(fixture, monkeypatch):
    store, controller, candidate, _, _, _, _ = fixture
    def fail(*args):
        raise native.CouplingError("Synthetic license unavailable")
    monkeypatch.setattr(native, "run", fail)
    coordinator = JobCoordinator(store)
    try:
        workflow = ProviderWorkflow(controller, coordinator)
        job = wait_job(store, workflow.predict_couplings(candidate["id"], solvent="CDCl3"))
        assert job["state"] == "deferred"
        resumed = wait_job(store, workflow.resume(job))
        assert resumed["id"] != job["id"] and resumed["state"] == "deferred"
    finally:
        coordinator.shutdown(wait=True)
    assert not store.list("coupling-prediction")
