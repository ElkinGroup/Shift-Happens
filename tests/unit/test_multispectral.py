"""Scientific handoffs use fabricated, explicitly mapped H/C spectra."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from reactionnmr.analysis import AnalysisController
from reactionnmr.exports import export_data
from reactionnmr.multispectral import expected_hc, scan_hc, support_level
from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
from reactionnmr.store import Store


def add_prediction(store, candidate, h=3.6, c=50., *, separate=False):
    molecule = store.get("molecule", candidate["molecule_id"])
    source = Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    expanded = Chem.AddHs(source)
    hid = next(a.GetIdx() for a in expanded.GetAtoms() if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetIdx() == 0)
    rows = {"1H": [{"shift_ppm": h, "atom_ids": [f"{molecule['atom_ids'][0]}:generated-H-{hid}"]}],
            "13C": [{"shift_ppm": c, "atom_ids": [molecule["atom_ids"][0]]}]}
    predictions = []
    for channels in ([{"1H": rows["1H"]}, {"13C": rows["13C"]}] if separate else [rows]):
        predictions.append(store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": molecule["id"],
            "status": "completed", "provider": "Fabricated fixture", "bundle": {
                "accepted_solvent": "chloroform", "model": "Synthetic fixture only", "resonances": channels}}))
    return predictions[-1]


def add_1d(controller, nucleus="1H", ppm=3.6, **kwargs):
    x = np.linspace(10 if nucleus == "1H" else 200, 0, 16001)
    y = np.exp(-((x-ppm)/(.008 if nucleus == "1H" else .08))**2)
    payload = dict(kind=nucleus, name="Synthetic " + nucleus, solvent="CDCl3",
        axes=[{"isotope": nucleus, "values": x, "frequency_mhz": 400 if nucleus == "1H" else 100,
               "reference_convention": "TMS"}], data=y)
    payload.update(kwargs)
    return controller.add_experiment(payload, allow_related=True)


def add_2d(controller, *, kind="HSQC", reverse=False, negative=False, **kwargs):
    h, c = np.linspace(8, 0, 401), np.linspace(100, 0, 401)
    z = np.exp(-((h[None, :]-3.6)/.035)**2-((c[:, None]-50.)/.35)**2)
    if negative:
        z = -z
    axes = [{"isotope": n, "values": a, "frequency_mhz": f, "reference_convention": "TMS"}
            for n, a, f in (("1H", h, 400), ("13C", c, 100))]
    if reverse:
        axes, z = axes[::-1], z.T
    payload = dict(kind=kind, name="Synthetic " + kind, solvent="CDCl3", axes=axes, data=z)
    payload.update(kwargs)
    return controller.add_experiment(payload, allow_related=True)


@pytest.fixture
def project(tmp_path):
    with Store(tmp_path/"combined.rnmr") as store:
        controller = AnalysisController(store)
        good = controller.add_structure("CO", "Mapped good fixture")
        other = controller.add_structure("CCO", "Mapped different carbon fixture")
        add_prediction(store, good, separate=True)
        add_prediction(store, other, c=20.)
        yield store, controller, good, other


def results(store):
    screen = compute_screen(store, capture_screen_inputs(store))
    return screen, {row["candidate_id"]: row for row in screen["results"]}


@pytest.mark.parametrize("reverse,negative,kind", [(False, False, "HSQC"), (False, True, "HSQC"), (False, False, "HMQC")])
def test_hc_connectivity_breaks_proton_tie_and_both_signs_and_axis_orders_work(project, reverse, negative, kind):
    store, controller, good, other = project
    add_1d(controller)
    _, before = results(store)
    experiment = add_2d(controller, reverse=reverse, negative=negative, kind=kind)
    revision = store.revision
    _, after = results(store)
    matched = after[good["id"]]["correlation_support"][0]
    assert matched["matched_count"] == 1
    np.testing.assert_allclose(matched["matches"][0]["observed_positions"], [3.6, 50.])
    assert after[good["id"]]["screening_score"] > before[good["id"]]["screening_score"]
    assert after[other["id"]]["screening_score"] == before[other["id"]]["screening_score"]
    assert after[good["id"]]["screening_rank"] == 1
    assert after[other["id"]]["screening_rank"] == 2
    assert after[good["id"]]["comparison_group_size"] == 2
    assert matched["provenance"]["source_axis_order"] == experiment["isotopes"]
    assert store.revision == revision


def test_scanner_honors_axis_order_without_transposing_by_assumption(project):
    store, controller, _, _ = project
    experiment = add_2d(controller, negative=True)
    axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
    data = store.read_array(experiment["data_hash"])
    swapped = deepcopy(experiment)
    swapped["axes"].reverse()
    swapped["isotopes"].reverse()
    result = scan_hc(swapped, axes[::-1], data.T, {"1H": .2, "13C": 2.})
    np.testing.assert_allclose(result["peaks"][0]["positions"], [3.6, 50.])
    assert result["peaks"][0]["intensity"] < 0


def test_two_dimensional_only_is_useful_and_unmapped_predictions_are_flagged(project):
    store, controller, good, _ = project
    add_2d(controller)
    _, rows = results(store)
    assert rows[good["id"]]["eligible"] and rows[good["id"]]["support_level"] > 1
    for prediction in store.list("prediction", candidate_id=good["id"]):
        for values in prediction["bundle"]["resonances"].values():
            for value in values:
                value["atom_ids"] = ["unknown-atom"]
        store.put("prediction", prediction)
    _, rows = results(store)
    assert not rows[good["id"]]["eligible"]
    assert rows[good["id"]]["spectrum_coverage"][0]["status"] == "Unassessed"
    assert "mapped" in rows[good["id"]]["spectrum_coverage"][0]["reason"]


def test_duplicate_and_solvent_conflict_are_visible_and_neutral_and_another_sample_is_compared_apart(project):
    store, controller, good, _ = project
    first = add_1d(controller)
    key = capture_screen_inputs(store)["key"]
    _, before = results(store)
    add_1d(controller)  # Identical acquisition, regardless of its new UUID.
    add_1d(controller, sample_id="different-tube")
    add_2d(controller, name="product_MeOD.1.fid")
    screen, after = results(store)
    assert len(screen["scans"]) == 1 and screen["scans"][0]["experiment_id"] == first["id"]
    assert after[good["id"]]["screening_score"] == before[good["id"]]["screening_score"]
    # The spectrum of another tube is not this sample's to exclude: that tube (a timepoint) has its own comparison.
    assert [v["status"] for v in after[good["id"]]["spectrum_coverage"]].count("Excluded") == 1
    assert [e["sample_id"] for e in capture_screen_inputs(store, sample_id="different-tube")["experiments"]] == ["different-tube"]
    assert any(v["status"] == "Duplicate" for v in after[good["id"]]["spectrum_coverage"])
    assert capture_screen_inputs(store)["key"] != key  # Reviewable coverage itself is an input.


def test_hmbc_uses_two_three_bonds_and_missing_correlations_are_neutral(project):
    store, controller, _, other = project
    molecule = store.get("molecule", other["molecule_id"])
    source = store.list("prediction", candidate_id=other["id"])[0]
    source["bundle"]["resonances"]["13C"] = [{"shift_ppm": 50., "atom_ids": [molecule["atom_ids"][1]]}]
    store.put("prediction", source)
    expected, _ = expected_hc(molecule, source, "HMBC")
    assert len(expected) == 1
    assert not expected_hc(molecule, source, "HSQC")[0]
    add_1d(controller)
    _, before = results(store)
    add_2d(controller, kind="HMBC")
    _, after = results(store)
    assert after[other["id"]]["screening_score"] > before[other["id"]]["screening_score"]
    assert after[other["id"]]["correlation_bonus_points"] <= 6


def test_mnova_stacked_copy_of_same_native_acquisition_does_not_multiply_support(project):
    store, controller, good, _ = project
    first = add_1d(controller)
    native = {"Data File Name": "synthetic/1/fid", "Acquisition Date": "2026-01-01T12:00:00",
              "Spectrometer Frequency": "400", "Acquired Size": "16001"}
    first.update(native_parameters=native, source_document_hash="synthetic-native-document")
    store.put("experiment", first)
    _, before = results(store)
    copy = dict(first, id="stacked-copy", data_hash=store.write_array(store.read_array(first["data_hash"])*.65))
    store.put("experiment", copy)
    screen, after = results(store)
    assert len(screen["scans"]) == 1
    assert after[good["id"]]["screening_score"] == before[good["id"]]["screening_score"]
    assert after[good["id"]]["spectrum_coverage"][-1]["duplicate_of"] == first["id"]


def test_report_and_reopen_reproduce_multichannel_support(project, tmp_path):
    store, controller, good, _ = project
    add_1d(controller)
    add_1d(controller, "13C", 50.)
    add_2d(controller)
    expected, _ = results(store)
    paths = export_data(store, tmp_path/"report")
    snapshot = json.loads(Path(paths["json"]).read_text(encoding="utf8"))
    assert snapshot["current_spectral_screen"]["input_hash"] == expected["input_hash"]
    archive = store.backup(tmp_path/"backup.zip")
    Store.restore_archive(archive, tmp_path/"restored.rnmr")
    with Store(tmp_path/"restored.rnmr") as restored:
        screen, rows = results(restored)
        assert screen["input_hash"] == expected["input_hash"]
        assert rows[good["id"]]["correlation_support"][0]["matched_count"] == 1


def test_ten_levels_are_discrete_and_unassessed_is_not_zero_confidence():
    assert {support_level(score) for score in range(101)} == set(range(1, 11))
    assert support_level(None) is None and support_level(float("nan")) is None
    assert support_level(0) == 1 and support_level(100) == 10


def test_cosy_prediction_pairs_geminal_and_vicinal_hydrogens_and_the_scan_folds_the_map():
    from reactionnmr.adapters.structures import normalize_structure
    from reactionnmr.multispectral import cosy_signals, scan_cosy

    value = normalize_structure("CCO")   # ethanol: CH3 at 1.2, CH2 at 3.7, OH at 2.5
    molecule = {"id": "m", "molblock": value.molblock, "atom_ids": list(value.atom_ids)}
    expanded = Chem.AddHs(Chem.MolFromMolBlock(value.molblock, removeHs=False))
    rows = [{"shift_ppm": {0: 1.2, 1: 3.7, 2: 2.5}[atom.GetNeighbors()[0].GetIdx()],
             "atom_ids": [f"{value.atom_ids[atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
            for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1]
    source = {"id": "p", "bundle": {"resonances": {"1H": rows}}}
    assert cosy_signals(molecule, source) == [[3.7, 1.2]]   # one cross-peak; the exchangeable OH gives none
    assert cosy_signals(molecule, None) == [] and cosy_signals({}, source) == []
    h = np.linspace(8, 0, 401)
    x, y = np.meshgrid(h, h)
    data = sum(height * np.exp(-((x - a) / .03) ** 2 - ((y - b) / .03) ** 2)
               for a, b, height in ((1.2, 1.2, 1.), (3.7, 3.7, 1.), (3.7, 1.2, .3), (1.2, 3.7, .3)))
    scan = scan_cosy({"id": "e", "data_hash": "-", "axes": [{"values_hash": "-"}] * 2}, [h, h], data)
    assert [peak["positions"] for peak in scan["peaks"]] == [pytest.approx([3.7, 1.2])]   # diagonal dropped, both halves counted once


def peak_map(x, y, peaks, widths):
    data = np.zeros((len(y), len(x)))
    for px, py, height in peaks:
        data += height * np.exp(-((x[None, :] - px) / widths[0]) ** 2 - ((y[:, None] - py) / widths[1]) ** 2)
    return data


HSQC = {"id": "e", "kind": "HSQC", "dimension": 2, "isotopes": ["1H", "13C"], "data_hash": "-", "axes": [{"values_hash": "-"}] * 2}


def picked(scan):
    return sorted(tuple(round(value, 2) for value in peak["positions"]) for peak in scan["peaks"])


def test_a_dominant_solvent_ridge_and_the_wiggles_of_strong_peaks_are_not_hsqc_cross_peaks():
    h, c = np.linspace(10, 0, 1001), np.linspace(200, 0, 401)
    solvent = [(1.95, 2., 100.)] + [(1.95, carbon, height) for carbon, height in zip((20, 45, 70, 95, 120, 150, 180), (30, 60, 45, 35, 50, 40, 30))]
    analytes = [(7.60, 128., 2.), (7.20, 115., 1.6), (3.90, 60., -1.2), (2.30, 25., 1.)]
    crowded = [(1.50, carbon, 1.5) for carbon in (20., 25., 30., 35., 40.)]   # five real carbons at one proton shift
    wiggles = [(7.85, 128., .15), (7.60, 60., .1)]   # 7.5% along the carbon row and 5% along the proton column of a strong peak
    data = peak_map(h, c, solvent + analytes + crowded + wiggles, (.02, .6))
    scan = scan_hc(HSQC, [h, c], data, {"1H": .2, "13C": 2.})
    # seven maxima on carbons 160 ppm apart at one proton shift are a ridge by their count: the solvent's own peak stays
    assert picked(scan) == sorted([(1.95, 2.)] + [(a, b) for a, b, _ in analytes + crowded])
    assert next(peak for peak in scan["peaks"] if round(peak["positions"][0], 2) == 3.9)["intensity"] < 0
    # what the cleaning took out is kept apart with its reason (nothing above noise leaves silently)
    why = {(round(peak["positions"][0], 2), round(peak["positions"][1])): peak["why"] for peak in scan["dropped"]}
    assert why[(7.85, 128)].startswith("ridge of the peak at 7.60 / 128.0") and why[(7.6, 60)].startswith("ridge of the peak at 7.60 / 128.0")
    assert why[(1.95, 45)].startswith("a crowded 1H position") and not set(why) & {(a, round(b)) for a, b, _ in analytes + crowded}
    # Without the solvent the same analytes are found: no floor is a share of the tallest peak.
    quiet = scan_hc(HSQC, [h, c], peak_map(h, c, analytes + crowded + wiggles, (.02, .6)), {"1H": .2, "13C": 2.})
    assert len(quiet["peaks"]) == 9 and quiet["parameters"]["ridges"] == []


def noisy_map(seed=0):
    """A made-up HSQC with noise 1 and a dominant line (2.00 / 20.0, 20,000 times the noise): t1 noise all along
    its column, a skirt along its 13C row, and images of it at one 13C shift at four proton shifts beside it."""
    rng = np.random.default_rng(seed)
    h, c = np.linspace(10, 0, 1001), np.linspace(200, 0, 801)
    line = np.exp(-((h - 2.) / .02) ** 2)
    data = rng.normal(0., 1., (len(c), len(h)))
    data += 20000. * np.exp(-((c[:, None] - 20.) / .6) ** 2) / (1 + ((h[None, :] - 2.) / .02) ** 2)   # the line and its skirt
    data += rng.normal(0., 200., len(c))[:, None] * line[None, :]                                       # its t1 ridge
    real = [(7.30, 128., 12.), (3.80, 55., -40.), (2.00, 35., 5000.), (2.15, 30., 150.)]   # the last two: at the line's shift, and under its skirt
    images = [(proton, 150., 40.) for proton in (1.70, 1.80, 2.20, 2.30)]
    lost = [(5.00, 90., 6.), (2.10, 80., 100.)]   # six times the noise; under a sixth of the skirt at its proton shift
    return h, c, data + peak_map(h, c, real + images + lost, (.02, .6)), real


def test_the_floor_of_an_hc_map_is_a_signal_to_noise_counted_in_the_map_and_a_dominant_line_keeps_only_real_peaks():
    h, c, data, real = noisy_map()
    scan = scan_hc(HSQC, [h, c], data, {"1H": .2, "13C": 2.})
    assert picked(scan) == sorted([(2., 20.)] + [(a, b) for a, b, _ in real])
    (ridge,) = scan["parameters"]["ridges"]
    assert (round(ridge["proton_ppm"], 2), round(ridge["carbon_ppm"], 1)) == (2., 20.) and ridge["peaks"] > 20
    assert 1.8 < ridge["band_ppm"][0] < 2. < ridge["band_ppm"][1] < 2.2   # the proton shifts the ridge hides
    assert 6. < scan["parameters"]["floor"] < 12.   # three times the false maxima of a column of noise
    why = {(round(peak["positions"][0], 2), round(peak["positions"][1])): peak["why"] for peak in scan["dropped"]}
    assert why[(2.1, 80)] == "under the skirt of the dominant line at 2.00 / 20.0"
    assert all(why[(proton, 150)] == "image of the dominant line at 2.00 / 20.0" for proton in (1.7, 1.8, 2.2, 2.3))
    assert len(why) < 30   # the line's t1 ridge (hundreds of maxima along its column) is its one entry of "ridges"
    # the same map a thousand times taller gives the same peaks: nothing is an absolute height
    assert picked(scan_hc(HSQC, [h, c], 1000. * data, {"1H": .2, "13C": 2.})) == picked(scan)
    # the magnitude of the map (no signs) gives the same peaks too, and says its signs cannot be read
    blind = scan_hc(HSQC, [h, c], np.abs(data), {"1H": .2, "13C": 2.})
    assert picked(blind) == picked(scan) and not blind["signs_usable"] and blind["parameters"]["signs"] == "magnitude"
    assert scan["signs_usable"] and scan["parameters"]["signs"] == "usable"
    told = scan_hc(dict(HSQC, processing={"signed": False}), [h, c], data, {"1H": .2, "13C": 2.})   # the reader read PH_mod
    assert not told["signs_usable"] and told["parameters"]["signs"] == "magnitude"


def test_a_map_out_of_phase_is_marked_and_each_line_is_picked_once():
    rng = np.random.default_rng(1)
    h, c = np.linspace(10, 0, 1001), np.linspace(200, 0, 801)
    lines = [(7.5, 128., 400.), (7.0, 115., 300.), (5.2, 70., 350.), (3.8, 55., -250.), (2.4, 30., 500.), (1.2, 14., 450.)]

    def made(degrees):   # lines along 1H turned by a phase error: an absorptive part and a dispersive one of equal height
        data = rng.normal(0., 1., (len(c), len(h)))
        for proton, carbon, height in lines:
            x = (h[None, :] - proton) / .05
            shape = np.cos(np.radians(degrees)) + np.sin(np.radians(degrees)) * x * np.sqrt(2 * np.e)
            data += height * np.exp(-((c[:, None] - carbon) / .6) ** 2) * shape * np.exp(-x * x)
        return data

    phased, turned = (scan_hc(HSQC, [h, c], made(degrees), {"1H": .2, "13C": 2.}) for degrees in (10., 75.))
    assert phased["signs_usable"] and len(phased["peaks"]) == 6
    assert not turned["signs_usable"] and turned["parameters"]["signs"] == "out of phase"
    assert len(turned["peaks"]) == 6   # the lobe of the other sign beside each line is not a second peak
    assert all(abs(peak["positions"][0] - line[0]) < .08 for peak, line in zip(sorted(turned["peaks"], key=lambda peak: -peak["positions"][0]), lines))


def test_a_peak_folded_in_carbon_is_reported_at_its_own_shift_and_a_position_outside_the_window_is_silent():
    from reactionnmr.multispectral import _unfolded, in_window

    h, c = np.linspace(10, 0, 1001), np.linspace(160, 0, 640, endpoint=False)   # a 160 ppm window: an aldehyde carbon folds
    data = peak_map(h, c, [(9.70, 42., 5.), (7.30, 128., 4.), (2.40, 42., 3.)], (.02, .6))   # made up: an alkyl aldehyde and its CH2
    scan = scan_hc(HSQC, [h, c], data, {"1H": .2, "13C": 2.})
    aldehyde, arene, methylene = sorted(scan["peaks"], key=lambda peak: -peak["positions"][0])
    assert aldehyde["folded"] and aldehyde["positions"] == pytest.approx([9.70, 202.]) and aldehyde["picked_positions"] == pytest.approx([9.70, 42.])
    assert "folded" not in arene and "folded" not in methylene and methylene["positions"] == pytest.approx([2.40, 42.])
    assert in_window(scan, 7.3, 128.) and not in_window(scan, 9.7, 202.) and not in_window(scan, 10.2, 128.)
    assert _unfolded(7.3, 28., 100.) == 128.          # an arene in a 100 ppm window
    assert _unfolded(1.2, 145., 130.) == 15.          # a methyl folded upward
    assert _unfolded(7.0, 60., 160.) is None          # unusual, but no carbon a width away fits: left where it was picked
    assert _unfolded(3.2, 152., 160.) is None and _unfolded(7.26, 77.2, 160.) is None


def test_cosy_cross_peaks_need_both_sides_of_the_diagonal_and_a_share_of_their_diagonal_peaks():
    from reactionnmr.multispectral import scan_cosy

    h = np.linspace(10, 0, 501)
    peaks = [(7.5, 7.5, 10.), (6.8, 6.8, 10.), (2., 2., 1000.),   # diagonal; 2.0 is a dominant solvent
             (7.5, 6.8, 3.), (6.8, 7.5, 3.),                       # a real coupling, seen on both sides
             (2., 5., 8.), (2., 9., 6.),                           # the solvent's t1 ridge: one side only
             (2., 2.3, 5.), (2.3, 2., 5.)]                         # the solvent peak's skirt: symmetric, but 0.5% of it
    scan = scan_cosy({"id": "e", "data_hash": "-", "axes": [{"values_hash": "-"}] * 2}, [h, h], peak_map(h, h, peaks, (.03, .03)))
    assert [peak["positions"] for peak in scan["peaks"]] == [pytest.approx([7.5, 6.8])]


def test_hmbc_prediction_lists_carbons_without_hydrogens_once_per_symmetry_class():
    from reactionnmr.adapters.structures import normalize_structure
    from reactionnmr.multispectral import hmbc_carbon_signals

    value = normalize_structure("CC(C)=O")   # acetone: both methyls see the carbonyl, which no HSQC shows
    molecule = {"id": "m", "molblock": value.molblock, "atom_ids": list(value.atom_ids)}
    expanded = Chem.AddHs(Chem.MolFromMolBlock(value.molblock, removeHs=False))
    carbonyl = next(atom.GetIdx() for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs(includeNeighbors=True) == 0)
    carbons = [{"shift_ppm": 206. if atom.GetIdx() == carbonyl else 30.5, "atom_ids": [value.atom_ids[atom.GetIdx()]]}
               for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 6]
    protons = [{"shift_ppm": 2.1, "atom_ids": [f"{value.atom_ids[atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
               for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1]
    source = {"id": "p", "bundle": {"resonances": {"1H": protons, "13C": carbons}}}
    assert hmbc_carbon_signals(molecule, source) == [[2.1, 206.]]
    assert hmbc_carbon_signals(molecule, None) == []


def test_the_two_alkyls_on_an_amide_nitrogen_keep_their_own_predicted_cross_peaks():
    from reactionnmr.adapters.structures import normalize_structure
    from reactionnmr.multispectral import hc_signals

    value = normalize_structure("CC(=O)N(C)C")   # DMA: its N-methyls lie at 38.1 and 35.2, syn and anti to the carbonyl O
    molecule = {"id": "m", "molblock": value.molblock, "atom_ids": list(value.atom_ids)}
    expanded = Chem.AddHs(Chem.MolFromMolBlock(value.molblock, removeHs=False))
    shift = {0: (2.09, 21.3), 4: (3.02, 37.9), 5: (2.94, 34.8)}   # as CSP5 predicts them, atom by atom
    carbons = [{"shift_ppm": shift[atom.GetIdx()][1], "atom_ids": [value.atom_ids[atom.GetIdx()]]}
               for atom in expanded.GetAtoms() if atom.GetIdx() in shift]
    protons = [{"shift_ppm": shift[atom.GetNeighbors()[0].GetIdx()][0],
                "atom_ids": [f"{value.atom_ids[atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
               for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() in shift]
    signals = hc_signals(molecule, {"id": "p", "bundle": {"resonances": {"1H": protons, "13C": carbons}}})
    assert sorted(round(signal[1], 1) for signal in signals) == [21.3, 34.8, 37.9]   # not one averaged N-methyl at 36.4


def test_a_scan_made_in_one_process_is_read_back_equal_in_another(project, monkeypatch):
    """The window's process reads the analysis's scans of a map from disk rather than scanning it again; what it reads
    is the scan it would have made."""
    from reactionnmr import multispectral
    from reactionnmr.spectral_screen import DEFAULT_TOLERANCES
    store, controller, _, _ = project
    experiment = add_2d(controller)
    axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
    data = store.read_array(experiment["data_hash"])
    monkeypatch.setattr(multispectral, "_SCANS", {})
    made = multispectral.scan_hc(experiment, axes, data, DEFAULT_TOLERANCES)
    assert list(multispectral._saved_scans().glob("*.json"))
    monkeypatch.setattr(multispectral, "_SCANS", {})   # another process
    monkeypatch.setattr(multispectral, "_scan_hc", lambda *given: pytest.fail("scanned again"))
    assert multispectral.scan_hc(experiment, axes, data, DEFAULT_TOLERANCES) == made


def test_the_tallest_by_rank_is_the_element_partition_picks_ties_and_nan_included():
    from reactionnmr.multispectral import _tallest
    rng = np.random.default_rng(3)
    values = np.where(rng.random((64, 300)) < .9, 0., np.abs(rng.standard_normal((64, 300))))
    values[0, :10] = 7.   # ties in one row
    values[1] = 0.        # an empty row
    for rank in (1, 2, 3, 5):
        assert np.array_equal(_tallest(values, rank), np.partition(values, -rank, axis=1)[:, -rank])
    values[2, 4] = np.nan
    assert np.array_equal(_tallest(values, 3), np.partition(values, -3, axis=1)[:, -3], equal_nan=True)
