"""Offline reference handoff protocol tests; values are explicit test fixtures."""
from copy import deepcopy
import hashlib
import json
import threading

import pytest

from reactionnmr import workers
from reactionnmr.adapters import shiftdb
from reactionnmr.adapters.structures import normalize_structure


def molecule(smiles="CCO"):
    value = normalize_structure(smiles)
    return {"molblock": value.molblock, "identity_key": value.identity_key, "atom_ids": list(value.atom_ids)}


def manifest(root):
    """Write placeholder jars and a Java launcher under ``root`` and return the manifest that pins them."""
    def pins(names):
        result = {}
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            result[name] = hashlib.sha256(name.encode()).hexdigest()
        return result
    return {"schema_version": 2, "dependencies": ["cdk-core.jar"], "database_revision": "2665", "stereo": True,
            "timeout_seconds": 10, "java": "shiftdb/jre/bin/java",
            "asset_sha256": pins(f"shiftdb/{name}" for name in ("ShiftdbBridge.class", "predictorh.jar", "predictorc.jar", "cdk-core.jar")),
            "java_sha256": pins(["shiftdb/jre/bin/java", "shiftdb/jre/lib/rt.jar"])}


@pytest.fixture
def adapter(tmp_path):
    root = tmp_path / "prediction folder"
    root.mkdir()
    (root / shiftdb.MANIFEST).write_text(json.dumps(manifest(root)), encoding="utf-8")
    return shiftdb.ShiftdbAdapter(root=root)


def receipt(request, expected, *, missing=False):
    """Fabricated protocol fixture, never an actual reference qualification."""
    shifts, omitted = [], []
    resonances = {"1H": [], "13C": []}
    for i, (atom_id, number) in enumerate(zip(expected["atom_ids"], expected["atomic_numbers"])):
        item = {"atom_id": atom_id, "provider_index": i, "atomic_number": number, "shift_ppm": None}
        if number in (1, 6):
            isotope = "1H" if number == 1 else "13C"
            if missing and i == 0:
                omitted.append({"atom_id": atom_id, "provider_index": i, "nucleus": isotope, "reason": "Test missing reference"})
            else:
                detail = {"sphere_depth": 3, "sample_count": 4, "stereo_used": False, "hose_code": "fixture",
                          "range_type": "observed-reference-range", "std_ppm": None}
                item.update({"shift_ppm": 1., "ppm_range": [.5, 2.], "reference_details": detail})
                resonances[isotope].append({"atom_ids": [atom_id], "provider_indices": [i], "shift_ppm": 1.,
                    "ppm_range": [.5, 2.], "reference_details": detail, "representation": "resonance-centers", "weight": 1})
        shifts.append(item)
    return {"schema_version": 1, "status": "completed", "provider": "nmrshiftdb2", "identity_key": request["identity_key"],
        "representation": "resonance-centers", "couplings": None, "couplings_complete": False, "preview": True,
        "per_atom_shifts": shifts, "resonances": resonances, "missing_references": omitted,
        "limitations": ["Test protocol fixture only; observed ranges are not confidence intervals."],
        "raw_response": {"identity_key": request["identity_key"],
            "input_molblock_sha256": hashlib.sha256(request["mol_block"].encode()).hexdigest(),
            "index_to_atom_id": expected["atom_ids"], "atomic_numbers": expected["atomic_numbers"],
            "reference": {"database_revision": request["runtime"]["database_revision"],
                          "asset_sha256": request["runtime"]["asset_sha256"], "stereo_requested": True},
            "timings_seconds": {"1H": .1, "13C": .2, "total": .3}}}


def test_missing_environment_is_retained_without_inventing_shift(adapter):
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    result = receipt(request, expected, missing=True)
    adapter.validate_result(result, request, expected)
    assert result["per_atom_shifts"][0]["shift_ppm"] is None
    assert not any(row["provider_indices"] == [0] for row in result["resonances"]["13C"])


@pytest.mark.parametrize("change", [
    lambda v: v.update(identity_key="different"),
    lambda v: v["raw_response"].update(index_to_atom_id=[]),
    lambda v: v["raw_response"]["reference"].update(database_revision="0"),
    lambda v: v["raw_response"]["reference"].update(asset_sha256={}),
    lambda v: v["per_atom_shifts"][0].update(shift_ppm=float("nan")),
    lambda v: v["per_atom_shifts"][0].update(ppm_range=[2., .5]),
    lambda v: v["per_atom_shifts"][0]["reference_details"].update(sample_count=0),
    lambda v: v["per_atom_shifts"][0]["reference_details"].update(sphere_depth=0),
    lambda v: v["per_atom_shifts"][0]["reference_details"].update(range_type="confidence-interval"),
    lambda v: v["resonances"]["13C"][0].update(atom_ids=["wrong"]),
    lambda v: v.update(missing_references=[{"atom_id": "fake", "provider_index": 0, "nucleus": "13C"}]),
])
def test_invalid_receipts_are_rejected(adapter, change):
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    result = receipt(request, expected)
    change(result)
    with pytest.raises(shiftdb.ShiftdbError, match="receipt failed"):
        adapter.validate_result(result, request, expected)


def test_a_changed_jar_changes_the_cache_key_and_a_tampered_file_is_rejected(adapter):
    _, _, before = adapter.prepare(molecule(), "chloroform")
    updated = deepcopy(adapter.config)
    updated["asset_sha256"]["shiftdb/predictorc.jar"] = "0" * 64
    _, _, after = shiftdb.ShiftdbAdapter(config=updated, root=adapter.root).prepare(molecule(), "chloroform")
    assert before != after
    adapter.validate_assets(threading.Event())
    (adapter.root / "shiftdb" / "jre" / "lib" / "rt.jar").write_text("tampered", encoding="utf-8")
    with pytest.raises(shiftdb.ShiftdbError, match="missing or have changed"):
        adapter.validate_assets(threading.Event())


def test_the_java_runtime_is_pinned_but_is_not_part_of_a_request(adapter):
    request, _, key = adapter.prepare(molecule(), "chloroform")
    assert "java" not in request["runtime"] and "java_sha256" not in request["runtime"]
    assert "shiftdb/jre/bin/java" in adapter.files
    other = json.loads((adapter.root / shiftdb.MANIFEST).read_text(encoding="utf-8"))
    (adapter.root / "shiftdb" / "jre" / "bin" / "java.exe").write_bytes(b"another platform")
    other.update(java="shiftdb/jre/bin/java.exe", java_sha256={"shiftdb/jre/bin/java.exe": hashlib.sha256(b"another platform").hexdigest()})
    (adapter.root / shiftdb.MANIFEST).write_text(json.dumps(other), encoding="utf-8")
    assert shiftdb.ShiftdbAdapter(root=adapter.root).prepare(molecule(), "chloroform")[2] == key
    other["java"] = "shiftdb/jre/bin/unpinned"
    (adapter.root / shiftdb.MANIFEST).write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(shiftdb.ShiftdbError):
        shiftdb.ShiftdbAdapter(root=adapter.root)


def test_cancelled_and_mismatched_inputs_do_not_start_worker(adapter, tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "run", lambda *arguments: pytest.fail("the worker must not start"))
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(shiftdb.ShiftdbCancelled):
        adapter.run(request, expected, tmp_path / "job", cancelled)
    request["runtime"] = {}
    with pytest.raises(shiftdb.ShiftdbError, match="other reference files"):
        adapter.run(request, expected, tmp_path / "job", threading.Event())


def test_the_request_goes_to_the_reference_worker_and_its_receipt_is_checked(adapter, tmp_path, monkeypatch):
    observed = {}

    def run(name, root, request, directory, cancelled, timeout, stages, progress):
        observed.update(name=name, root=root, directory=directory, timeout=timeout)
        source = {"molblock": request["mol_block"], "atom_ids": request["atom_ids"], "identity_key": request["identity_key"]}
        return receipt(request, shiftdb.prepare_request(source, request["solvent"], request["runtime"])[1])

    monkeypatch.setattr(workers, "run", run)
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    result = adapter.run(request, expected, tmp_path / "job with spaces", threading.Event())
    assert result["provider"] == "nmrshiftdb2"
    assert (observed["name"], observed["root"], observed["timeout"]) == ("shiftdb", adapter.root, 10)
    assert "job with spaces" in str(observed["directory"])
    monkeypatch.setattr(workers, "run", lambda *arguments: (_ for _ in ()).throw(workers.WorkerError("No Java.", "runtime_missing")))
    with pytest.raises(shiftdb.ShiftdbError, match="No Java"):
        adapter.run(request, expected, tmp_path / "second job", threading.Event())


@pytest.mark.parametrize("recorded,looked_up", [("CDCl3", "Chloroform-D1 (CDCl3)"), ("CD3OD", "Methanol-D4 (CD3OD)"),
                                                ("DMSO-d6", "Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)"), ("C6D6", "Unreported")])
def test_the_lookup_is_asked_for_the_sample_s_solvent_as_the_worker_names_it(adapter, tmp_path, monkeypatch, recorded, looked_up):
    from reactionnmr.workers import shiftdb as worker
    asked = []

    def run(name, root, request, directory, cancelled, timeout, stages, progress):
        asked.append(worker.SOLVENT_NAMES.get(request["solvent"], "Unreported"))   # as the worker picks its table
        source = {"molblock": request["mol_block"], "atom_ids": request["atom_ids"], "identity_key": request["identity_key"]}
        return receipt(request, shiftdb.prepare_request(source, request["solvent"], request["runtime"])[1])

    monkeypatch.setattr(workers, "run", run)
    request, expected, _ = adapter.prepare(molecule(), recorded)
    adapter.run(request, expected, tmp_path / "job", threading.Event())
    assert asked == [looked_up] and request["solvent"] == recorded


def test_status_follows_the_prediction_folder(adapter, monkeypatch):
    monkeypatch.setattr(workers, "runtime_root", lambda: adapter.root)
    assert shiftdb.shiftdb_runtime_status()["available"] is True
    (adapter.root / "shiftdb" / "predictorh.jar").unlink()
    assert shiftdb.shiftdb_runtime_status() == {"available": False, "reason": shiftdb.MISSING}
