"""Referenced solvent peaks never provide candidate support in saved screens."""

import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.screening_workflow import (
    capture_screen_inputs, compute_screen, residual_solvent_exclusion,
)
from reactionnmr.store import Store


@pytest.fixture
def project(tmp_path):
    with Store(tmp_path / "solvent-screen.rnmr") as store:
        controller = AnalysisController(store)
        candidate = controller.add_structure("CCO", "Test ethanol")
        yield store, controller, candidate


def add_trace(controller, *, solvent="CDCl3", peaks=(7.26,), reference="TMS=0",
              name="Test crude", sample_id=None):
    x = np.linspace(10, 0, 24001)
    y = sum(np.exp(-((x - peak) / .002) ** 2) for peak in peaks)
    axes = [{"isotope": "1H", "values": x, "frequency_mhz": 600}]
    if reference:
        axes[0]["reference_convention"] = reference
    payload = {"kind": "1H", "name": name, "solvent": solvent, "axes": axes, "data": y}
    if sample_id:
        payload["sample_id"] = sample_id
    return controller.add_experiment(payload, allow_related=bool(sample_id))


def add_prediction(store, candidate, *, solvent="chloroform", expected=(7.26, 2.2),
                   raw_response=None, id="test-prediction"):
    return store.put("prediction", {"id": id, "candidate_id": candidate["id"],
        "molecule_id": candidate["molecule_id"], "status": "completed", "provider": "CSP5",
        "bundle": {"model": "Test model", "model_revision": "test-revision", "accepted_solvent": solvent,
            "raw_response": raw_response or {},
            "resonances": {"1H": [{"shift_ppm": peak, "atom_ids": [f"atom-{index}"],
                                    "provider_indices": [index]} for index, peak in enumerate(expected)]}}})


def test_residual_solvent_cannot_create_candidate_support_or_false_absence(project):
    store, controller, candidate = project
    experiment = add_trace(controller)
    add_prediction(store, candidate)
    revision = store.revision
    result = compute_screen(store, capture_screen_inputs(store, experiment["id"]))
    row, scan = result["results"][0], result["scans"][0]
    assert scan["excluded_peaks"] and not scan["peaks"]
    assert scan["excluded_windows"] == [[7.225, 7.295]]
    assert row["eligible"] and row["screening_score"] == 0
    assert row["matched_group_count"] == 0 and row["total_group_count"] == 1
    assert len(row["missing"]) == 1 and row["missing"][0]["predicted_range_ppm"] == [2.2, 2.2]
    assert row["omitted"][0]["predicted_ppm"] == 7.26
    assert row["omitted"][0]["reason"] == "Inside an excluded ppm window"
    assert any("Residual-solvent region excluded" in warning for warning in row["warnings"])
    assert store.revision == revision


def test_title_conflict_is_rejected_even_before_a_processing_cache_exists(project):
    store, controller, candidate = project
    experiment = add_trace(controller, name="product_MeOD.1.fid")
    add_prediction(store, candidate)
    assert not residual_solvent_exclusion(experiment)["windows_ppm"]
    captured = capture_screen_inputs(store, experiment["id"])
    assert not captured["experiments"]
    assert not compute_screen(store, captured)["results"][0]["eligible"]


def test_per_experiment_prediction_selection_retains_other_solvent_results(project):
    store, controller, candidate = project
    chloroform = add_trace(controller, peaks=(2.2,))
    methanol = add_trace(controller, solvent="MeOD", peaks=(4.2,))
    left = add_prediction(store, candidate, solvent="chloroform", expected=(2.2,), id="chloroform-result")
    right = add_prediction(store, candidate, solvent="methanol", expected=(4.2,), id="methanol-result")
    left_result = compute_screen(store, capture_screen_inputs(store, chloroform["id"]))
    right_result = compute_screen(store, capture_screen_inputs(store, methanol["id"]))
    assert left_result["results"][0]["prediction_id"] == left["id"]
    assert right_result["results"][0]["prediction_id"] == right["id"]
    overview = compute_screen(store, capture_screen_inputs(store))
    assert any("different NMR solvents" in warning for warning in overview["results"][0]["warnings"])
    assert len(overview["results"][0]["provenance"]["spectra"]) == 2
    assert set(overview["results"][0]["prediction_ids"]) == {left["id"], right["id"]}
