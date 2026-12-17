import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from reactionnmr.exports import export_data
from reactionnmr.store import Store

PUBLIC_TPPO_REFERENCE = json.loads((Path(__file__).parents[1] / "fixtures" / "literature_reference.json").read_text(encoding="utf-8"))


def project(path):
    store = Store(path)
    store.put("analysis", {"id": "analysis", "title": '<script>alert("title")</script>', "report_revision": 4})
    store.put("molecule", {"id": "salt", "smiles": "[13CH3][NH3+].[Cl-]"})
    store.put("candidate", {"id": "candidate", "molecule_id": "salt", "name": '=HYPERLINK("https://attacker/")',
                            "source": "manual", "status": '<img src=x onerror="alert(1)">'})
    store.put("candidate", {"id": "deferred", "name": "Deferred candidate", "status": "deferred"})
    axis = np.linspace(10, 0, 101)
    data = np.sin(axis)
    axis_hash, data_hash = store.write_array(axis), store.write_array(data)
    store.put("experiment", {"id": "proton", "kind": "1H", "dimension": 1, "isotopes": ["1H"],
                             "axes": [{"isotope": "1H", "values_hash": axis_hash}], "data_hash": data_hash})
    store.put("job", {"id": "wait", "inputs": {"candidate_id": "deferred"}, "state": "deferred", "reason": "Prediction budget reached"})
    store.put("structure-source", {"id": "source", "format": "mol", "source_hash": "1" * 64})
    store.put("prediction-request", {"id": "request", "candidate_id": "candidate", "settings": {"solvent": "chloroform"}})
    store.put("settings", {"id": "policy", "nmr_solvent": "chloroform"})
    store.bump_revision("Fixture imported")
    return store, data_hash


def _screen_project(path):
    store, _ = project(path)
    axis = np.linspace(10, 0, 2001)
    data = np.exp(-((axis - 3.1) / .02) ** 2) + .7 * np.exp(-((axis - 7.65) / .02) ** 2)
    store.put("experiment", {
        "id": "proton", "kind": "1H", "dimension": 1, "isotopes": ["1H"],
        "role": "target", "eligibility": "scoring", "solvent": "CDCl3",
        "axes": [{"isotope": "1H", "values_hash": store.write_array(axis)}],
        "data_hash": store.write_array(data),
    })
    store.put("prediction", {
        "id": "model", "candidate_id": "candidate", "provider": "Local MagNET", "status": "completed",
        "bundle": {"model": "MagNET-Zero + MagNET-PCM", "workflow": "single-conformer-local-preview-v1",
                   "accepted_solvent": "chloroform", "resonances": {"1H": [
                       {"shift_ppm": 3.1, "atom_ids": ["atom-1"]}]}},
    })
    reference = deepcopy(PUBLIC_TPPO_REFERENCE)
    reference.update(id="published-tppo", candidate_id="deferred")
    store.put("literature-reference", reference)
    return store


def test_screening_and_literature_export_leave_the_project_unchanged(tmp_path):
    store = _screen_project(tmp_path / "project")
    try:
        before = {kind: store.list(kind) for kind in ("prediction", "literature-reference", "spectral-screen")}
        paths = export_data(store)
        snapshot = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
        screen = snapshot["current_spectral_screen"]
        results = {result["candidate_id"]: result for result in screen["results"]}
        assert screen["screening_only"] is True and screen["probability_calibrated"] is False
        assert 0 < results["candidate"]["screening_score"] <= 100
        assert results["candidate"]["distinctive_match_count"] == 1
        assert results["deferred"]["shared_match_count"] >= 1
        assert results["candidate"]["comparison_group"] != results["deferred"]["comparison_group"]
        assert snapshot["records"]["literature-reference"][0]["source"]["doi"] == "10.3390/molecules30051045"
        with Path(paths["csv"]).open(encoding="utf-8-sig", newline="") as source:
            rows = {row["candidate_id"]: row for row in csv.DictReader(source)}
        assert float(rows["candidate"]["screening_score"]) == results["candidate"]["screening_score"]
        assert rows["deferred"]["screening_source_kind"] == "literature-reference"
        assert rows["deferred"]["screening_probability_calibrated"] == "False"
        assert before == {kind: store.list(kind) for kind in before}
    finally:
        store.close()


def test_a_missing_original_array_gives_an_explicit_unavailable_comparison(tmp_path):
    store = _screen_project(tmp_path / "project")
    try:
        experiment = store.get("experiment", "proton")
        experiment["data_hash"] = "0" * 64
        store.put("experiment", experiment)
        paths = export_data(store)
        snapshot = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
        assert len(snapshot["artifact_errors"]) == 1
        assert all(not row["eligible"] and "unavailable" in row["reason"]
                   for row in snapshot["current_spectral_screen"]["results"])
    finally:
        store.close()


def test_the_exported_json_does_not_carry_this_computers_folders(tmp_path):
    store, _ = project(tmp_path / "paths.rnmr")
    with store:
        files = {"/mnt/c/Users/alexexample/Lab Data/Shift-Happens/.local/csp5/packages/csp5/__init__.py": "a" * 64,
                 "/mnt/c/Users/alexexample/Lab Data/Shift-Happens/.local/csp5/packages/csp5/models/__init__.py": "b" * 64}
        store.put("prediction", {"id": "prediction", "candidate_id": "candidate", "status": "completed", "provider": "fixture",
                                 "bundle": {"csp5": {"asset_sha256": files, "config": r"C:\Users\alexexample\Lab Data\config.json"},
                                            "note": r"read from /home/alexexample/models and D:\Users\alexexample\x"}})
        store.put("settings", {"id": "policy", "local_nmr_config": r"C:\Users\alexexample\Lab Data\runtime-config.json"})
        saved = store.get("prediction", "prediction")
        paths = export_data(store, tmp_path / "out")
        assert store.get("prediction", "prediction") == saved   # the project keeps its records as they were
    snapshot = Path(paths["json"]).read_text(encoding="utf-8")
    assert "alexexample" not in snapshot and "Lab Data" not in snapshot
    bundle = json.loads(snapshot)["records"]["prediction"][0]["bundle"]
    assert bundle["csp5"]["asset_sha256"] == {"__init__.py": "a" * 64, "models/__init__.py": "b" * 64}   # still distinct
    assert bundle["csp5"]["config"] == "config.json" and bundle["note"] == r"read from ~/models and ~\x"


def test_the_export_s_snapshot_keeps_what_the_comparison_makes_in_memory_and_changes_no_record():
    """A map whose 1D spectra moved since it was processed gets new axes while it is read (processed_spectra): from the
    command line, --export on such an experiment ended in an AttributeError, the snapshot having no way to keep them."""
    import numpy as np
    from reactionnmr.exports import _Snapshot
    snapshot = _Snapshot({"experiment": []}, lambda digest: None)
    moved = np.arange(5.) + .05
    digest = snapshot.write_array(moved)
    assert len(digest) == 64 and np.array_equal(snapshot.read_array(digest), moved)
    assert snapshot.put("spectrum-processing", {"id": "p"}) == {"id": "p"} and snapshot.records == {"experiment": []}


def test_a_path_on_a_network_share_or_a_mounted_volume_keeps_only_its_file_name():
    from reactionnmr.exports import _without_machine_paths
    for path in (r"\\nmr-server\data\jqchemist\XY-1\10\fid", "/Volumes/LabShare/jqchemist/XY-1/10/fid",
                 "/nfs/lab/jqchemist/XY-1/10/fid", "/lab/pool/jqchemist/XY-1/10/fid", r"C:\Users\alexexample\XY-1\10\fid"):
        assert _without_machine_paths({"source_path": path}) == {"source_path": "fid"}
    assert _without_machine_paths({"smiles": "C/C=C/c1ccccc1", "nuclei": "1H/13C"}) == {"smiles": "C/C=C/c1ccccc1", "nuclei": "1H/13C"}
