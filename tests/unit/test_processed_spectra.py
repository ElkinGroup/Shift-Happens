"""Saved previews preserve acquired snapshots and scientific eligibility."""

import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.comparison import load_state, save_state
from reactionnmr.processed_spectra import (
    effective_experiment, ensure_processing, solvent_peak_choices,
)
from reactionnmr.store import Store


@pytest.fixture
def project(tmp_path):
    with Store(tmp_path / "processing.rnmr") as store:
        controller = AnalysisController(store)
        x = np.linspace(10, 0, 24001)
        baseline = .06 + .002 * (x - 4) ** 2
        y = baseline + 3 * np.exp(-((x - 7.285) / .003) ** 2)
        experiment = controller.add_experiment({"kind": "1H", "name": "Crude test",
            "solvent": "CDCl3", "axes": [{"isotope": "1H", "values": x,
                                          "frequency_mhz": 600}], "data": y})
        yield store, controller, experiment, x, y


def set_options(store, experiment, **options):
    state = load_state(store, experiment["id"])
    state["processing"].update(options)
    return save_state(store, experiment["id"], state)


def test_manual_peak_choice_cannot_bypass_unconfirmed_solvent_title_conflict(project):
    store, _, experiment, _, _ = project
    experiment["name"] = "product_MeOD.1.fid"
    store.put("experiment", experiment)
    set_options(store, experiment, manual_peak_ppm=7.285, solvent_confirmed=False)
    with pytest.raises(ValueError, match="solvent"):
        ensure_processing(store, experiment["id"])


def test_recovery_checks_new_processing_array_references(project):
    store, _, experiment, _, _ = project
    saved = ensure_processing(store, experiment["id"])
    assert not store.inspect_recovery(verify_hashes=True)["record_artifact_errors"]
    invalid = dict(saved, id="invalid-reference-test", axis_hash="a" * 64, baseline_hash="b" * 64)
    store.put("spectrum-processing", invalid)
    errors = store.inspect_recovery()["record_artifact_errors"]
    assert {error["field"] for error in errors} == {"axis_hash", "baseline_hash"}


def test_an_hsqc_is_used_with_both_axes_referenced_to_its_residual_solvent_cross_peak(tmp_path):
    with Store(tmp_path / "hsqc.rnmr") as store:
        controller = AnalysisController(store)
        proton, carbon = np.linspace(10, 0, 1024), np.linspace(165, 0, 256)
        data = sum(height * np.exp(-((proton[None, :] - h) / .02) ** 2 - ((carbon[:, None] - c) / .8) ** 2)
                   for h, c, height in ((7.29, 78.26, 1.), (3.63, 50.9, -8.)))   # CHCl3 and a sample peak, 0.03 / 0.9 ppm high
        convention = "TMS scale, as referenced in TopSpin"
        experiment = controller.add_experiment({"kind": "HSQC", "name": "Uncalibrated HSQC", "solvent": "CDCl3", "data": data,
            "axes": [{"isotope": "1H", "values": proton, "reference_convention": convention},
                     {"isotope": "13C", "values": carbon, "reference_convention": convention}]})
        processed = ensure_processing(store, experiment["id"])
        assert processed["alignment_status"] == "aligned" and processed["data_hash"] == experiment["data_hash"]
        assert processed["alignment_ppm"] == pytest.approx(-.03, abs=.004)
        assert processed["carbon_alignment_ppm"] == pytest.approx(-.9, abs=.06)
        effective = effective_experiment(store, experiment)
        assert store.read_array(effective["axes"][0]["values_hash"])[0] == pytest.approx(9.97, abs=.004)
        assert store.read_array(effective["axes"][1]["values_hash"])[0] == pytest.approx(164.1, abs=.06)
        assert effective["axes"][1]["window"][1] == pytest.approx(164.1, abs=.06)
        assert [axis["reference_convention"] for axis in effective["axes"]] == ["Residual solvent (chloroform)"] * 2
        np.testing.assert_array_equal(store.read_array(experiment["axes"][1]["values_hash"]), carbon)   # acquired axes kept
        set_options(store, experiment, alignment=False)
        assert ensure_processing(store, experiment["id"])["alignment_status"] == "disabled"
        unreferenced = effective_experiment(store, experiment)
        assert [axis["values_hash"] for axis in unreferenced["axes"]] == [axis["values_hash"] for axis in experiment["axes"]]
        assert unreferenced["axes"][1]["reference_convention"] == convention
        cosy = controller.add_experiment({"kind": "COSY", "name": "COSY", "solvent": "CDCl3", "data": np.zeros((64, 64)),
            "axes": [{"isotope": "1H", "values": np.linspace(10, 0, 64), "reference_convention": "TMS"}] * 2})
        # a COSY shows no solvent cross-peak: it takes the tube's offsets from its 1D spectra; with no 1D 1H spectrum it
        # keeps the file's 1H scale and says so
        processed = ensure_processing(store, cosy["id"])
        assert processed["alignment_status"] == "unavailable" and processed["tube_offsets_ppm"] == [0., 0.]
        assert "No 1D 1H spectrum" in processed["warnings"][0]


def test_an_hmbc_and_a_cosy_take_the_tubes_offsets_and_follow_a_move_of_its_1d_spectrum(project):
    from reactionnmr.processed_spectra import shift_reference
    store, controller, experiment, _, _ = project   # 1D 1H with CHCl3 0.025 ppm high
    offset = ensure_processing(store, experiment["id"])["alignment_ppm"]
    assert offset == pytest.approx(-.025, abs=.002)
    proton, carbon = np.linspace(10, 0, 128), np.linspace(200, 0, 64)
    hmbc = controller.add_experiment({"kind": "HMBC", "name": "HMBC", "solvent": "CDCl3", "data": np.zeros((64, 128)),
        "axes": [{"isotope": "1H", "values": proton}, {"isotope": "13C", "values": carbon}]})
    cosy = controller.add_experiment({"kind": "COSY", "name": "COSY", "solvent": "CDCl3", "data": np.zeros((128, 128)),
        "axes": [{"isotope": "1H", "values": proton}] * 2})
    for record, moved in ((hmbc, [offset, 0.]), (cosy, [offset, offset])):
        effective = effective_experiment(store, record) if ensure_processing(store, record["id"]) else None
        assert [store.read_array(axis["values_hash"])[0] - first for axis, first in zip(effective["axes"], (10., 200. if record is hmbc else 10.))]             == pytest.approx(moved, abs=1e-9)
    assert ensure_processing(store, hmbc["id"])["alignment_status"] == "unavailable"   # no 13C spectrum in this tube
    shift_reference(store, experiment["id"], [.05], "Test move on the standard.")   # the knowns move the 1D spectrum...
    effective = effective_experiment(store, cosy)   # ...and the COSY follows without being asked
    assert store.read_array(effective["axes"][1]["values_hash"])[0] - 10. == pytest.approx(offset + .05, abs=1e-9)


def test_an_hsqc_takes_its_1h_axis_from_the_tubes_1d_spectrum_and_follows_its_last_move(project):
    """Its own residual cross-peak sets only its 13C axis when the tube has a 1D 1H spectrum; after the 1D moves again
    (the knowns), the HSQC is still found and on the 1D's new offset (a thioether crude's read 0.040 ppm off)."""
    from reactionnmr.processed_spectra import current_processing, shift_reference
    store, controller, experiment, _, _ = project   # 1D 1H with CHCl3 0.025 ppm high
    offset = ensure_processing(store, experiment["id"])["alignment_ppm"]
    proton, carbon = np.linspace(10, 0, 1024), np.linspace(165, 0, 256)
    data = sum(height * np.exp(-((proton[None, :] - h) / .02) ** 2 - ((carbon[:, None] - c) / .8) ** 2)
               for h, c, height in ((7.30, 78.26, 1.), (3.63, 50.9, -8.)))   # its cross-peak reads 0.04 high, its carbon 0.9
    hsqc = controller.add_experiment({"kind": "HSQC", "name": "HSQC", "solvent": "CDCl3", "data": data,
        "axes": [{"isotope": "1H", "values": proton}, {"isotope": "13C", "values": carbon}]})
    processed = ensure_processing(store, hsqc["id"])
    assert processed["alignment_ppm"] == pytest.approx(offset, abs=1e-9) and processed["carbon_alignment_ppm"] == pytest.approx(-.9, abs=.06)
    shift_reference(store, experiment["id"], [.03], "Test move on the standard.")
    moved = current_processing(store, hsqc["id"])
    assert moved["alignment_ppm"] == pytest.approx(offset + .03, abs=1e-9)
    assert store.read_array(effective_experiment(store, hsqc)["axes"][0]["values_hash"])[0] == pytest.approx(10 + offset + .03, abs=1e-9)


def crowded_proton(tmp_path, peaks):
    """A CDCl3 spectrum as TopSpin leaves it, with these peaks around the chloroform line."""
    store = Store(tmp_path / "crowded.rnmr")
    x = np.linspace(10, 0, 24001)
    y = .01 + sum(height * np.exp(-((x - ppm) / .003) ** 2) for ppm, height in peaks)
    experiment = AnalysisController(store).add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": y,
        "axes": [{"isotope": "1H", "values": x, "frequency_mhz": 600, "reference_convention": "TMS scale, as referenced in TopSpin"}]})
    return store, experiment


def test_one_doubtful_peak_still_waits_and_no_peak_at_all_is_ranked_with_a_not_referenced_warning(tmp_path):
    (tmp_path / "far").mkdir()
    store, experiment = crowded_proton(tmp_path / "far", [(7.35, 3.0), (2.10, 5.0)])   # one peak, 0.09 ppm from 7.26
    with store:
        assert "unusually large" in ensure_processing(store, experiment["id"])["warnings"][0]
        assert effective_experiment(store, experiment)["eligibility"] == "annotation_only"
        assert [round(choice["ppm"], 2) for choice in solvent_peak_choices(store, experiment["id"])] == [7.35]
    (tmp_path / "none").mkdir()
    store, experiment = crowded_proton(tmp_path / "none", [(2.10, 5.0)])   # nothing near 7.26: nothing to click
    with store:
        processed = ensure_processing(store, experiment["id"])
        assert processed["alignment_status"] == "review" and processed["alignment_ppm"] == 0
        assert processed["warnings"] == ["Not referenced to the solvent: no residual-solvent peak was found, so the file's own scale is used."]
        ranked = effective_experiment(store, experiment)
        assert ranked["eligibility"] == "scoring" and solvent_peak_choices(store, experiment["id"]) == []
        assert ranked["processing_warnings"] == processed["warnings"]


def test_no_read_waits_for_the_disk_while_a_spectrum_is_added_and_referenced(tmp_path, monkeypatch):
    """A click during an upload read the store and waited for the import's file writes: 0.56 s on this laptop, 2.3 to
    3.2 s with 0.4 s added to each write (a slow or synced disk), because the arrays were written inside the
    transaction that holds the store's lock. Here every write to disk is met by a read from another thread, which
    must end while the write is still under way."""
    import os
    import threading

    from reactionnmr import store as store_module
    from reactionnmr.headless import SOLVENT_PEAK, pick_solvent_peaks

    with Store(tmp_path / "upload.rnmr") as store:
        controller, real, waited = AnalysisController(store), os.fsync, []

        def write(descriptor):   # the moment an array is on its way to the disk
            reader = threading.Thread(target=lambda: store.list("experiment"))
            reader.start()
            reader.join(5)
            waited.append(reader.is_alive())
            real(descriptor)

        monkeypatch.setattr(store_module.os, "fsync", write)
        x = np.linspace(10, 0, 24001)
        y = .06 + sum(height * np.exp(-((x - at) / .003) ** 2) for at, height in ((7.285, 3), (7.24, 2.4)))
        payload = {"kind": "1H", "name": "Crude", "solvent": "CDCl3", "axes": [{"isotope": "1H", "values": x, "frequency_mhz": 600}], "data": y}
        first = controller.add_experiment(payload)
        assert len(waited) == 2 and not any(waited)                      # the intensities and the axis
        with store.transaction():                                         # as a file of several spectra is kept: all or none
            again = controller._keep_experiment(controller._checked_experiment(dict(payload, name="Again")), once=True)
        assert again["id"] == first["id"] and again["duplicate"] and len(waited) == 2     # the same arrays: nothing written
        said = pick_solvent_peaks(store, [first["id"]])
        if said:                                                         # two peaks near 7.26: one is taken, and said
            assert store.list(SOLVENT_PEAK, id=first["id"])[0]["by"] == "app" and not solvent_peak_choices(store, first["id"])
        ensure_processing(store, first["id"])
        assert len(waited) > 2 and not any(waited)                       # the processed arrays too
