"""Saved comparison controls and truthful uncertainty."""
from copy import deepcopy

import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.comparison import (
    build_components, load_state, prediction_for_experiment, prediction_peaks, save_state,
    split_lines, supplied_couplings, _profile,
    ensure_default_components,
)
from reactionnmr.store import Store


@pytest.fixture
def project(tmp_path):
    with Store(tmp_path / "comparison.rnmr") as store:
        controller = AnalysisController(store)
        candidate = controller.add_structure("CCO", name="Ethanol")
        axis = np.linspace(4., 0., 501)
        data = np.exp(-((axis-2.)/.02)**2) * 5 - .1
        experiment = controller.add_experiment({
            "kind": "1H", "name": "Crude", "solvent": "CDCl3",
            "temperature": 298, "pulse_sequence": "single-pulse", "decoupling": "none",
            "editing": "none", "sign_convention": "positive absorption",
            "processing": {"phase": "reviewed", "baseline": "reviewed"},
            "axes": [{"isotope": "1H", "values": axis.tolist(), "frequency_mhz": 400,
                      "reference_compound": "TMS", "reference_convention": "internal TMS"}],
            "data": data.tolist(), "features": [], "feature_kind": "line_peaks",
        })
        store.put("prediction", {
            "id": "prediction-correct", "candidate_id": candidate["id"], "status": "completed",
            "provider": "CSP5", "bundle": {"accepted_solvent": "chloroform",
                "raw_response": {"csp5": {"solvent_specific": False}},
                "resonances": {"1H": [{"shift_ppm": 2., "atom_ids": ["H1"], "weight": 1,
                                      "uncertainty_ppm": .12, "shift_q05_ppm": 1.8,
                                      "shift_q95_ppm": 2.2}], "13C": []}},
        })
        yield store, controller, candidate, experiment, axis, data


def with_component(store, candidate, experiment, **extra):
    state = load_state(store, experiment["id"])
    state["components"] = [{"candidate_id": candidate["id"], "scale": .5}]
    state.update(extra)
    return save_state(store, experiment["id"], state)


def test_scheme_products_and_both_reactants_appear_once_and_removals_persist(project):
    store, controller, candidate, experiment, _, _ = project
    product = controller.add_structure("CC=O", name="Product")
    partner = controller.add_structure("N", name="Second partner")
    impurity = controller.add_structure("CO", name="Manually compared impurity")
    excluded = controller.add_structure("CCCC", name="Excluded product")
    store.put("candidate", dict(excluded, role="Intended product", included=False))
    store.put("reaction", {"products": ["CC=O"], "reactants": ["CCO", "N"]})
    state = with_component(store, impurity, experiment)
    state["components"][0]["scale"] = .25
    save_state(store, experiment["id"], state)
    seeded = ensure_default_components(store, experiment["id"])
    assert [c["candidate_id"] for c in seeded["components"]] == [impurity["id"], candidate["id"], product["id"], partner["id"]]
    assert seeded["components"][0]["scale"] == .25
    assert ensure_default_components(store, experiment["id"]) == seeded
    seeded["components"] = [c for c in seeded["components"] if c["candidate_id"] != product["id"]]
    save_state(store, experiment["id"], seeded)
    later = controller.add_structure("CCN", name="Later starting material")
    store.put("candidate", dict(later, generation_provenance=[{"role": "Starting material"}]))
    assert later["id"] in [c["candidate_id"] for c in ensure_default_components(store, experiment["id"])["components"]]


def test_first_order_splitting_preserves_weight_and_frequency_scaling():
    triplet = split_lines(2., [7., 7.], 400.)
    np.testing.assert_allclose(triplet, [[1.9825, .25], [2, .5], [2.0175, .25]])
    doublet = split_lines(2., [7.], 600.)
    assert (doublet[1][0] - doublet[0][0]) * 600 == pytest.approx(7.)
    dd = split_lines(2., [7., 3.], 400.)
    assert len(dd) == 4 and sum(w for _, w in dd) == pytest.approx(1.)
    with pytest.raises(ValueError):
        split_lines(2, [7], None)
    with pytest.raises(ValueError):
        split_lines(2, [float("nan")], 400)
    axis = np.linspace(1.95, 2.05, 4001)
    profile = _profile(axis, [{"ppm": 2., "weight": 1., "lines_ppm": triplet}], "1H", 400.)
    maxima = np.flatnonzero((profile[1:-1] > profile[:-2]) & (profile[1:-1] > profile[2:])) + 1
    np.testing.assert_allclose(axis[maxima], [1.9825, 2, 2.0175], atol=.00003)
    np.testing.assert_allclose(profile[maxima], [.5, 1, .5], atol=.0001)


def test_coupling_sources_require_real_js_and_atom_association():
    peak = {"atom_ids": ["H1"], "resonance": {}}
    assert supplied_couplings(peak, {"couplings": None}, "1H") == ([], None)
    bundle = {"couplings": [{"atom_pairs": [["H1", "H2"]], "nuclei": [1, 1], "coupling_hz": 7.}]}
    assert supplied_couplings(peak, bundle, "1H")[0] == [7.]
    assert supplied_couplings({"atom_ids": ["H3"]}, bundle, "1H") == ([], None)
    peak["resonance"] = {"multiplicity": "t", "coupling_hz": 6.8}
    assert supplied_couplings(peak, {}, "1H")[0] == [6.8, 6.8]


def test_selection_uses_matching_nucleus_and_solvent_even_if_later_prediction_exists(project):
    store, _, candidate, experiment, _, _ = project
    store.put("prediction", {"id": "newer-wrong-solvent", "candidate_id": candidate["id"],
              "status": "completed", "bundle": {"accepted_solvent": "methanol",
              "resonances": {"1H": [{"shift_ppm": 3.}]}}})
    store.put("prediction", {"id": "newer-wrong-nucleus", "candidate_id": candidate["id"],
              "status": "completed", "bundle": {"accepted_solvent": "chloroform",
              "resonances": {"13C": [{"shift_ppm": 60.}]}}})
    assert prediction_for_experiment(store, candidate["id"], experiment)["id"] == "prediction-correct"
    with_component(store, candidate, experiment)
    assert build_components(store, experiment["id"])[0]["source_id"] == "prediction-correct"


def test_confirmed_solvent_override_routes_prediction_without_changing_acquisition(project):
    store, _, candidate, experiment, _, _ = project
    store.put("prediction", {"id": "methanol-result", "candidate_id": candidate["id"],
              "status": "completed", "bundle": {"accepted_solvent": "methanol",
              "resonances": {"1H": [{"shift_ppm": 3.}]}}})
    state = with_component(store, candidate, experiment, processing={
        "baseline": True, "alignment": True, "solvent_override": "MeOD", "solvent_confirmed": True})
    assert build_components(store, experiment["id"], state)[0]["source_id"] == "methanol-result"
    assert store.get("experiment", experiment["id"])["solvent"] == "CDCl3"
    state["processing"]["solvent_confirmed"] = False
    assert build_components(store, experiment["id"], state)[0]["source_id"] == "prediction-correct"


def test_error_windows_are_present_only_when_returned_by_source():
    peaks = prediction_peaks([
        {"shift_ppm": 1., "uncertainty_ppm": None},
        {"shift_ppm": 2., "uncertainty_ppm": .1},
        {"shift_ppm": 3., "shift_q05_ppm": 2.8, "shift_q95_ppm": 3.4},
        {"ppm_range": [7.2, 7.4], "weight": 6},
    ])
    assert "uncertainty_window" not in peaks[0]
    assert peaks[1]["uncertainty_window"] == pytest.approx([1.9, 2.1])
    assert "not a confidence interval" in peaks[1]["uncertainty_kind"]
    assert "uncertainty_window" not in peaks[2]  # no conversion from quantiles
    assert "uncertainty_window" not in peaks[3]
    assert peaks[3]["reported_range"] == [7.2, 7.4]


def test_one_sd_uses_the_supplied_deviation_without_dividing_by_sample_size():
    row = {"shift_ppm": 4., "shift_std_ppm": .2, "shift_q05_ppm": 2., "shift_q95_ppm": 6.,
           "sample_count": 100, "conformer_count": 25}
    original = deepcopy(row)
    peak = prediction_peaks([row])[0]
    assert peak["uncertainty_window"] == pytest.approx([3.8, 4.2])
    assert peak["shift_std_ppm"] == .2
    assert row == original and peak["resonance"]["shift_q95_ppm"] == 6.
    assert "uncertainty_window" not in prediction_peaks([dict(row, shift_std_ppm=-1)])[0]


def test_duplicate_compounds_are_rejected(project):
    store, controller, candidate, experiment, _, data = project
    state = with_component(store, candidate, experiment)
    state["components"].append(dict(state["components"][0]))
    with pytest.raises(ValueError, match="only once"):
        save_state(store, experiment["id"], state)
