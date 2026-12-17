"""Resolved splitting can add support; any uncertainty or mismatch remains neutral."""
from copy import deepcopy
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.experimental_splitting import (
    KIND, METHOD, analyze, apply_support, capture, current_result,
    normalize_result, qualify_multiplets,
)
from reactionnmr.exports import export_data
from reactionnmr.store import Store


@pytest.fixture
def triplet():
    x = np.linspace(3., 1., 32001)
    centers = [2.-7.1/400, 2., 2.+7.1/400]
    y = sum(weight*.0008**2/((x-center)**2+.0008**2) for center, weight in zip(centers, (1, 2, 1)))
    raw = {"completed": True, "request_id": "fixture", "input_hash": "fixture", "mnova_version": "17.0.0",
           "nucleus": "1H", "frequency_mhz": 400., "axis_endpoints": [3., 1.],
           "staged_data": y.tolist(), "analyzed_data": y.tolist(),
           "settings": {"PP.Apply": True, "PP.Method": "Standard", "PP.NoiseFactor": 6,
                        "PP.PeakType": "Positive", "PP.Parabolic": True, "Mult.Apply": True,
                        "Mult.MinArea": .05, "Mult.calcMethod": "Sum"},
           "peaks": [{"id": f"line-{i}", "ppm": ppm} for i, ppm in enumerate(centers)],
           "multiplets": [{"id": "triplet", "ppm": 2., "range_ppm": [1.96, 2.04], "category": "t",
                           "couplings_hz": [7.1, 7.1], "peak_ids": [f"line-{i}" for i in range(3)]}]}
    return x, y, raw


def measurement(triplet):
    x, y, raw = triplet
    return {"id": "measured", "experiment_id": "experiment", "bundle": {
        "multiplets": qualify_multiplets(raw, x, y, 400), "resolved_count": 1}}


def patterns(js=(7.1, 7.1), ppm=2.):
    return {"patterns": [{"ppm": ppm, "couplings_hz": list(js), "atom_ids": ["H1"],
                          "marker_index": 0, "prediction_id": "predicted"}], "couplings": []}


def test_known_first_order_triplet_is_qualified_but_complex_low_resolution_and_overlap_are_neutral(triplet):
    x, y, raw = triplet
    qualified = qualify_multiplets(raw, x, y, 400)[0]
    assert qualified["support_eligible"] and qualified["category"] == "t"
    np.testing.assert_allclose(qualified["couplings_hz"], [7.1, 7.1])
    assert qualified["integral"] > 0 and "not proton count" in qualified["integral_unit"]
    for change in ("complex", "unresolved", "overlap", "extra-line", "coarse", "wrong-intensity"):
        altered = deepcopy(raw)
        tx, ty = x, y
        if change == "complex":
            altered["multiplets"][0]["category"] = "m"
        elif change == "unresolved":
            altered["multiplets"][0]["couplings_hz"] = []
        elif change == "overlap":
            altered["multiplets"].append(dict(altered["multiplets"][0], id="overlapping-region"))
        elif change == "extra-line":
            altered["peaks"].append({"id": "extra", "ppm": 2.009})
            altered["multiplets"][0]["peak_ids"].append("extra")
        elif change == "coarse":
            tx, ty = x[::500], y[::500]
        else:
            ty = y.copy()
            ty[abs(x-(2.+7.1/400)) < .002] *= 25
        assert not any(row["support_eligible"] for row in qualify_multiplets(altered, tx, ty, 400)), change


def test_a_broadened_triplet_in_first_order_ratio_is_resolved_and_a_wiggle_beside_a_large_multiplet_is_not():
    def lines(center, js, weights, width, scale=1.):
        return [(center + offset / 400, weight * scale, width) for offset, weight in zip(js, weights)]

    def qualified(found, x):
        y = sum(height * width**2 / ((x - center)**2 + width**2) for center, height, width in found)
        raw = {"peaks": [{"id": f"line-{i}", "ppm": center} for i, (center, _, _) in enumerate(found)], "multiplets": []}
        return y, raw
    x = np.linspace(9., 0., 72001)
    # an amide N-H triplet (J 6.2 Hz) with broadened lines: valleys 0.92 of the smaller line, heights still 1:2:1
    nh = lines(6.43, (-6.2, 0., 6.2), (1, 2, 1), .0065)
    y, raw = qualified(nh, x)
    raw["multiplets"] = [{"id": "nh", "ppm": 6.43, "range_ppm": [6.38, 6.48], "category": "t", "couplings_hz": [6.2, 6.2],
                          "peak_ids": ["line-0", "line-1", "line-2"]}]
    assert qualify_multiplets(raw, x, y, 400)[0]["support_eligible"]
    # the same with one line half as tall: overlap, not a broadened triplet
    tall = [(c, h * (.5 if i == 2 else 1), w) for i, (c, h, w) in enumerate(nh)]
    y, raw2 = qualified(tall, x)
    raw2["multiplets"] = raw["multiplets"]
    assert not qualify_multiplets(raw2, x, y, 400)[0]["support_eligible"]
    # a clean doublet at 0.05 % of a large triplet's area: a wiggle, not a multiplet to match
    big = lines(1.25, (-7.1, 0., 7.1), (1, 2, 1), .0008, 2000.)
    small = lines(5.0, (-6., 6.), (1, 1), .0008)
    y, raw = qualified(big + small, x)
    raw["multiplets"] = [{"id": "big", "ppm": 1.25, "range_ppm": [1.2, 1.3], "category": "t", "couplings_hz": [7.1, 7.1],
                          "peak_ids": ["line-0", "line-1", "line-2"]},
                         {"id": "small", "ppm": 5.0, "range_ppm": [4.97, 5.03], "category": "d", "couplings_hz": [12.],
                          "peak_ids": ["line-3", "line-4"]}]
    rows = {row["id"]: row for row in qualify_multiplets(raw, x, y, 400)}
    assert rows["big"]["support_eligible"] and not rows["small"]["support_eligible"] and "largest multiplet" in rows["small"]["reason"]


@pytest.mark.parametrize("change", ["none", "different-j", "missing", "unresolved", "solvent", "shift-mismatch"])
def test_non_supporting_splitting_never_lowers_a_score(triplet, change):
    measured = measurement(triplet)
    expected = patterns()
    windows = []
    if change == "different-j":
        expected = patterns((12., 12.))
    elif change == "missing":
        measured["bundle"]["multiplets"] = []
    elif change == "unresolved":
        measured["bundle"]["multiplets"][0]["support_eligible"] = False
    elif change == "solvent":
        windows = [[1.98, 2.02]]
    elif change == "shift-mismatch":
        expected = patterns(ppm=4.)
    rows = [{"candidate_id": "candidate", "eligible": True, "screening_score": 47., "comparison_group": "group"}]
    captured = {"tolerances": {"1H": .2}, "experimental_splitting": {"experiment": measured},
                "splitting_patterns": {"candidate": {"experiment": expected}},
                "exclusions": {"experiment": {"windows_ppm": windows}}}
    apply_support(rows, captured)
    assert rows[0]["screening_score"] == (48.5 if change == "none" else 47.)
    assert not rows[0]["splitting_support"]["negative_evidence"]
    assert rows[0]["shift_only_score"] == 47.


@pytest.mark.parametrize("change", ["axis", "frequency", "intensities", "staging", "method", "nucleus", "request"])
def test_unqualified_native_receipts_never_enter_analysis(triplet, change):
    x, y, raw = triplet
    request = {"request_id": "fixture", "input_hash": "fixture", "x": x.tolist(), "y": y.tolist(), "frequency_mhz": 400.}
    assert normalize_result(raw, request)["resolved_count"] == 1
    if change == "axis":
        raw["axis_endpoints"][0] += .001
    elif change == "frequency":
        raw["frequency_mhz"] = 500.
    elif change == "intensities":
        raw["analyzed_data"][20] += .001
    elif change == "staging":
        raw["staged_data"][20] += .001
    elif change == "method":
        raw["settings"]["PP.Method"] = "Other"
    elif change == "nucleus":
        raw["nucleus"] = "13C"
    else:
        raw["request_id"] = "another-job"
    with pytest.raises(ValueError):
        normalize_result(raw, request)


def test_measurement_is_cached_exported_restored_and_invalidated_after_processing_change(tmp_path, monkeypatch, triplet):
    x, y, raw = triplet
    import reactionnmr.experimental_splitting as module
    monkeypatch.setattr(module, "runtime_status", lambda settings=None: {"available": True})
    calls = []
    def fake_native(request, *args):
        calls.append(request["input_hash"])
        receipt = deepcopy(raw)
        receipt.update(request_id=request["request_id"], input_hash=request["input_hash"],
                       staged_data=request["y"], analyzed_data=request["y"], axis_endpoints=[request["x"][0], request["x"][-1]])
        return receipt
    monkeypatch.setattr(module, "_native", fake_native)
    with Store(tmp_path/"measured.rnmr") as store:
        controller = AnalysisController(store)
        experiment = controller.add_experiment({"kind": "1H", "name": "Synthetic triplet", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": x, "frequency_mhz": 400, "reference_convention": "TMS"}], "data": y})
        result = analyze(store, experiment["id"], threading.Event())
        assert result == analyze(store, experiment["id"], threading.Event()) and len(calls) == 1
        assert len(store.list(KIND)) == 1 and result["bundle"]["resolved_count"] == 1
        report = export_data(store, tmp_path/"report")
        snapshot = json.loads(Path(report["json"]).read_text(encoding="utf8"))
        assert snapshot["records"][KIND][0]["id"] == result["id"]
        archive = store.backup(tmp_path/"measured.zip")
        Store.restore_archive(archive, tmp_path/"restored.rnmr")
        with Store(tmp_path/"restored.rnmr") as restored:
            assert current_result(restored, experiment["id"])["id"] == result["id"]
        changed = deepcopy(experiment)
        changed["axes"][0]["frequency_mhz"] = 500
        store.put("experiment", changed)
        assert current_result(store, experiment["id"]) is None
        assert capture(store, experiment["id"])["method"] == METHOD
