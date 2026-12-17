"""CSP5 boundaries: chemistry routing, immutable assets, mapping and uncertainty."""
from copy import deepcopy
import hashlib
import json
import threading

import pytest

from reactionnmr import workers
from reactionnmr.adapters import csp5
from reactionnmr.adapters.structures import normalize_structure


@pytest.fixture
def runtime(tmp_path):
    """A prediction folder whose model files are placeholders: the manifest and its folder."""
    root = tmp_path / "prediction folder"
    for model in csp5.MODEL_SHA256:
        path = root / csp5.model_file(model)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture, never used for inference")
    config = {"schema_version": 2, "csp5_version": csp5.VERSION, "model_sha256": csp5.MODEL_SHA256, "device": "cpu",
              "asset_sha256": {csp5.model_file(model): digest for model, digest in csp5.MODEL_SHA256.items()}}
    (root / csp5.MANIFEST).write_text(json.dumps(config), encoding="utf-8")
    return config, root


def molecule(smiles="CO[Si](C)(C)C"):
    value = normalize_structure(smiles)
    return {"molblock": value.molblock, "identity_key": value.identity_key, "atom_ids": list(value.atom_ids)}


def receipt(request, expected):
    """Protocol fixture, not a model accuracy validation."""
    values = []
    for index, (atom_id, number) in enumerate(zip(expected["atom_ids"], expected["atomic_numbers"])):
        item = {"atom_id": atom_id, "provider_index": index, "atomic_number": number,
                "source_atom_indices": [expected["source_atom_indices"][index]],
                "generated_hydrogen": index in expected["generated_hydrogen_indices"], "shift_ppm": None}
        if number in (1, 6):
            item.update({"shift_ppm": 2., "uncertainty_ppm": .2, "shift_q05_ppm": 1.5, "shift_q95_ppm": 2.5})
        values.append(item)
    centers = {isotope: [{"shift_ppm": item["shift_ppm"], "atom_ids": [item["atom_id"]],
                          "provider_indices": [item["provider_index"]], "atom_indices": [item["provider_index"]],
                          "source_atom_indices": item["source_atom_indices"],
                          "generated_hydrogen_indices": [item["provider_index"]] if item["generated_hydrogen"] else [],
                          "uncertainty_ppm": .2, "shift_q05_ppm": 1.5, "shift_q95_ppm": 2.5,
                          "representation": "resonance-centers"}
                         for item in values if item["atomic_number"] == number]
               for isotope, number in (("1H", 1), ("13C", 6))}
    cfg = request["runtime"]
    return {"schema_version": 1, "provider": "CSP5", "status": "completed", "identity_key": request["identity_key"],
            "representation": "resonance-centers", "couplings": None, "couplings_complete": False, "preview": True,
            "per_atom_shifts": values, "resonances": centers, "boltzmann_weights": [1.], "limitations": ["Fixture only"],
            "atom_mapping": {str(index): [source] for index, source in enumerate(expected["source_atom_indices"])},
            "raw_response": {"identity_key": request["identity_key"],
                             "input_molblock_sha256": hashlib.sha256(request["mol_block"].encode()).hexdigest(),
                             "index_to_atom_id": expected["atom_ids"], "atomic_numbers": expected["atomic_numbers"],
                             "source_atom_indices": expected["source_atom_indices"],
                             "generated_hydrogen_indices": expected["generated_hydrogen_indices"],
                             "optimized_geometry_angstrom": [[float(i), 0., 0.] for i in range(len(values))],
                             "geometry_validation": {"identity_key": request["identity_key"], "connectivity_preserved": True, "stereochemistry_preserved": True},
                             "optimization": {"backend": "UFF", "converged": True, "seed": cfg["seed"], "temperature_k": cfg["temperature_k"], "conformer_count": 1},
                             "csp5": {"version": csp5.VERSION, "model_sha256": cfg["model_sha256"], "asset_sha256": cfg["asset_sha256"],
                                      "sample_solvent": request["solvent"], "solvent_specific": False,
                                      "models": {isotope: {"model_id": ("CSP5q-"+isotope).lower(), "model_name": "CSP5q-"+isotope, "device": "cpu"} for isotope in centers}},
                             "timings_seconds": {"geometry_and_initialization": 1., "inference": 1., "total": 2.}}}


def test_mapping_and_quantile_receipt_acceptance(runtime):
    adapter = csp5.LocalCSP5Adapter(config=runtime[0], root=runtime[1])
    request, expected, _ = adapter.prepare(molecule(), "chloroform")
    result = receipt(request, expected)
    adapter.validate_result(result, request, expected)
    changed = deepcopy(result)
    changed["resonances"]["1H"][0]["source_atom_indices"] = [159]
    with pytest.raises(csp5.CSP5Error, match="mapping"):
        adapter.validate_result(changed, request, expected)
    changed = deepcopy(result)
    changed["per_atom_shifts"][0]["uncertainty_ppm"] = float("nan")
    with pytest.raises(csp5.CSP5Error, match="uncertainty"):
        adapter.validate_result(changed, request, expected)


def test_solvent_specific_proton_model_is_requested_and_its_receipt_checked(runtime):
    model, pin = "CSP5-1H-dmso-d6", "a" * 64
    config = deepcopy(runtime[0])
    config["asset_sha256"][csp5.model_file(model)] = pin
    config["solvent_model_sha256"] = {model: pin}
    adapter = csp5.LocalCSP5Adapter(config=config, root=runtime[1])
    request, expected, _ = adapter.prepare(molecule(), "DMSO-d6")
    assert request["solvent_model"] == model
    assert "solvent_model" not in adapter.prepare(molecule(), "CDCl3")[0]   # chloroform uses the generic model
    assert "solvent_model" not in csp5.LocalCSP5Adapter(config=runtime[0], root=runtime[1]).prepare(molecule(), "DMSO-d6")[0]
    result = receipt(request, expected)
    with pytest.raises(csp5.CSP5Error):   # a generic receipt cannot answer a solvent-specific request
        adapter.validate_result(result, request, expected)
    result["raw_response"]["csp5"].update(
        solvent_specific=True, solvent_model={"model_name": model, "model_id": model.lower(), "device": "cpu"})
    adapter.validate_result(result, request, expected)
    result["raw_response"]["csp5"]["solvent_model"]["model_name"] = "CSP5-1H-c6d6"
    with pytest.raises(csp5.CSP5Error):
        adapter.validate_result(result, request, expected)
    config["solvent_model_sha256"] = {model: "b" * 64}   # pin differs from the installed file's hash
    with pytest.raises(csp5.CSP5Error, match="missing or have changed"):
        csp5.LocalCSP5Adapter(config=config, root=runtime[1])


def test_boron_rejected_but_silicon_and_phosphorus_have_trained_tokens(runtime):
    adapter = csp5.LocalCSP5Adapter(config=runtime[0], root=runtime[1])
    adapter.prepare(molecule(), "chloroform")
    adapter.prepare(molecule("CP(=O)(C)C"), "chloroform")
    with pytest.raises(csp5.CSP5Error, match="B"):
        adapter.prepare(molecule("CB(O)O"), "chloroform")


def test_one_ion_is_accepted_and_a_salt_is_refused_with_the_way_to_draw_it(runtime):
    adapter = csp5.LocalCSP5Adapter(config=runtime[0], root=runtime[1])
    request, expected, _ = adapter.prepare(molecule("c1cc[nH+]cc1"), "acetonitrile")
    assert expected["atomic_numbers"].count(1) == 6   # the N-H proton is predicted with the ring's five
    with pytest.raises(csp5.CSP5Error, match="without its counter-ion"):
        adapter.prepare(molecule("c1cc[nH+]cc1.[Cl-]"), "acetonitrile")


def test_modified_assets_are_rejected_before_worker_or_cache(runtime):
    adapter = csp5.LocalCSP5Adapter(config=runtime[0], root=runtime[1])
    with pytest.raises(csp5.CSP5Error, match="missing or have changed"):
        adapter.validate_assets(threading.Event())
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(csp5.CSP5Cancelled):
        adapter.validate_assets(cancelled)


def test_status_follows_the_prediction_folder_and_a_moved_folder_keeps_the_same_request(runtime, monkeypatch, tmp_path):
    monkeypatch.setattr(workers, "runtime_root", lambda: runtime[1])
    status = csp5.csp5_runtime_status()
    assert status["available"] and status["config"]["num_conformers"] == 1
    key = csp5.LocalCSP5Adapter().prepare(molecule(), "chloroform")[2]
    moved = tmp_path / "installed elsewhere"
    runtime[1].rename(moved)
    assert csp5.csp5_runtime_status() == {"available": False, "reason": csp5.MISSING, "provider": "CSP5"}
    monkeypatch.setattr(workers, "runtime_root", lambda: moved)   # saved predictions stay valid on another computer
    assert csp5.LocalCSP5Adapter().prepare(molecule(), "chloroform")[2] == key
    (moved / csp5.model_file("CSP5q-1H")).unlink()
    assert csp5.csp5_runtime_status()["available"] is False


def test_a_manifest_of_the_earlier_wsl_runtime_or_with_a_path_outside_the_folder_is_refused(runtime):
    old = {"schema_version": 1, "backend": "wsl", "csp5_version": csp5.VERSION, "model_sha256": csp5.MODEL_SHA256,
           "asset_sha256": {"/mnt/c/models/csp5/models/CSP5q-1H/best_model.pt": csp5.MODEL_SHA256["CSP5q-1H"]}, "device": "cpu"}
    with pytest.raises(csp5.CSP5Error):
        csp5.LocalCSP5Adapter(config=old, root=runtime[1])
    escaping = deepcopy(runtime[0])
    escaping["asset_sha256"]["csp5/../outside.py"] = "a" * 64
    with pytest.raises(csp5.CSP5Error):
        csp5.LocalCSP5Adapter(config=escaping, root=runtime[1])


def many_receipt(request):
    """What the worker answers to a request for many: shifts for what it can take, a reason for the rest."""
    from rdkit import Chem
    predicted, failed = {}, {}
    for text in request["smiles"]:
        if "B" in text:
            failed[text] = "CSP5 has no trained element token for: B"
            continue
        mol = Chem.AddHs(Chem.MolFromSmiles(text))
        ids = [f"a{atom.GetIdx()}" if atom.GetAtomicNum() != 1 else f"a{atom.GetNeighbors()[0].GetIdx()}:generated-H-{atom.GetIdx()}"
               for atom in mol.GetAtoms()]
        predicted[text] = {"molblock": Chem.MolToMolBlock(mol), "atom_ids": ids, "resonances": {
            isotope: [{"shift_ppm": 1. + atom.GetIdx(), "atom_ids": [ids[atom.GetIdx()]]} for atom in mol.GetAtoms() if atom.GetAtomicNum() == number]
            for isotope, number in (("1H", 1), ("13C", 6))}}
    return {"schema_version": 1, "status": "completed", "provider": "CSP5", "kind": "many",
            "model": (request.get("solvent_model") or "CSP5q-1H") + " / CSP5q-13C", "predicted": predicted, "failed": failed}


def test_many_structures_are_predicted_in_batches_and_come_back_as_molecule_and_source(runtime, monkeypatch):
    from reactionnmr.multispectral import hc_signals
    config, root = runtime
    adapter = csp5.LocalCSP5Adapter(config, root)
    monkeypatch.setattr(adapter, "validate_assets", lambda cancelled: None)   # the fixture's model files are placeholders
    monkeypatch.setattr(csp5, "MANY", 2)
    requests, said = [], []

    def run(name, folder, request, directory, cancelled, timeout):
        requests.append(request)
        return many_receipt(request)

    monkeypatch.setattr(workers, "run", run)
    answer = adapter.predict_many(["CCO", "CC(C)=O", "CB(O)O", "CCO"], "chloroform", threading.Event(), progress=said.append)
    assert [request["smiles"] for request in requests] == [["CCO", "CC(C)=O"], ["CB(O)O"]]   # each structure once, two at a time
    assert all(request["kind"] == "many" and request["runtime"] == adapter.config and "solvent_model" not in request for request in requests)
    assert said == ["2 of 3 structures predicted", "3 of 3 structures predicted"]
    assert set(answer["predicted"]) == {"CCO", "CC(C)=O"} and answer["failed"] == {"CB(O)O": "CSP5 has no trained element token for: B"}
    assert answer["model"] == "CSP5q-1H / CSP5q-13C"
    ethanol = answer["predicted"]["CCO"]
    assert {signal[1] for signal in hc_signals(ethanol["molecule"], ethanol["source"])} == {1., 2.}   # the app reads the records as they come


START_UP_CHECK = csp5.self_check   # the check itself: every test gets a stand-in for it once this module is read


def test_the_start_up_check_asks_the_worker_at_every_start_and_an_analysis_reads_what_is_stored(runtime, tmp_path, monkeypatch):
    _config, root = runtime
    monkeypatch.setenv("SHIFT_HAPPENS_PREDICTION", str(root))
    monkeypatch.delenv("PYTEST_CURRENT_TEST")   # answers are stored on disk as they are outside the tests, in this test's file
    monkeypatch.setattr(csp5, "_many_db_path", lambda: tmp_path / "stored.sqlite3")
    monkeypatch.setattr(csp5.LocalCSP5Adapter, "validate_assets", lambda self, cancelled: None)   # the files are placeholders
    asked = []
    monkeypatch.setattr(workers, "run", lambda name, folder, request, *rest: asked.append(request["smiles"]) or many_receipt(request))
    for _start in range(2):
        monkeypatch.setattr(csp5, "_MANY_CACHE", {})   # a program that starts remembers nothing
        assert START_UP_CHECK() is None
    assert asked == [[csp5.CHECK_SMILES]] * 2
    monkeypatch.setattr(csp5, "_MANY_CACHE", {})
    answer = csp5.LocalCSP5Adapter().predict_many([csp5.CHECK_SMILES], "CDCl3", threading.Event())
    assert set(answer["predicted"]) == {csp5.CHECK_SMILES} and len(asked) == 2   # read from the disk


def test_an_answer_for_many_that_is_not_about_the_structures_asked_for_is_refused(runtime, monkeypatch):
    config, root = runtime
    adapter = csp5.LocalCSP5Adapter(config, root)
    monkeypatch.setattr(adapter, "validate_assets", lambda cancelled: None)
    wrong = many_receipt({"smiles": ["CCC"]})
    monkeypatch.setattr(workers, "run", lambda *args: wrong)
    with pytest.raises(csp5.CSP5Error, match="other structures"):
        adapter.predict_many(["CCO"], None, threading.Event())
    swapped = many_receipt({"smiles": ["CCO"]})
    swapped["predicted"]["CCO"] = many_receipt({"smiles": ["CCC"]})["predicted"]["CCC"]
    monkeypatch.setattr(workers, "run", lambda *args: swapped)
    out = adapter.predict_many(["CCO"], None, threading.Event())   # an answer for another structure drops that structure alone
    assert out["predicted"] == {} and "do not belong" in out["failed"]["CCO"]


def test_a_labeled_structure_is_asked_for_unlabeled_and_answered_under_its_own_smiles(runtime, monkeypatch):
    config, root = runtime
    adapter = csp5.LocalCSP5Adapter(config, root)
    monkeypatch.setattr(adapter, "validate_assets", lambda cancelled: None)
    requests = []
    monkeypatch.setattr(workers, "run", lambda name, folder, request, *rest: requests.append(request) or many_receipt(request))
    answer = adapter.predict_many(["CC([15NH2])=O", "CC(N)=O"], None, threading.Event())
    assert [request["smiles"] for request in requests] == [["CC(N)=O"]]   # the model is asked once, without the label
    labeled = answer["predicted"]["CC([15NH2])=O"]
    assert labeled["molecule"]["id"] == labeled["source"]["molecule_id"] == "CC([15NH2])=O" and set(answer["predicted"]) == {"CC([15NH2])=O", "CC(N)=O"}
