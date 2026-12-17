"""19F spectra made from known lines are read back; structures give fluorine types; compounds are matched to signals."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from rdkit import Chem

from reactionnmr import fluorine
from reactionnmr.fluorine_types import expected, fluorine_type, lookup, match, range_of, ranges

FREQUENCY = 470.6
POINTS = 65536


def spectrum(lines, zero=0., first=0., noise=1., seed=0, points=POINTS):
    """Lines (ppm, height in noise widths, full width in Hz) on a 230 ppm axis, with a phase error in degrees.

    Made as an instrument makes them, by transforming a decaying signal: sampling a Lorentzian narrower than the
    grid point by point would mis-state its area by a few percent, depending on where its top falls. The lines
    are 4 Hz wide so that the signal has died away within the acquisition time (0.6 s): one that has not is cut off,
    and without zero filling that alone changes a line's area by up to the share left at the end.
    """
    width_hz = 230. * FREQUENCY
    time = np.arange(points) / width_hz
    x = 5. - np.arange(points) * 230. / points
    offsets = (x[0] - np.array([line[0] for line in lines])) * FREQUENCY   # Hz from the first point
    fid = np.zeros(points, dtype=complex)
    for offset, (_, height, width) in zip(offsets, lines):
        fid += height * noise * np.pi * width / width_hz * np.exp(2j * np.pi * offset * time - np.pi * width * time)
    fid[0] *= .5
    rng = np.random.default_rng(seed)
    values = np.fft.fft(fid) + rng.normal(0, noise, points) + 1j * rng.normal(0, noise, points)
    values = np.conj(values) * np.exp(1j * np.radians(zero + first * (np.arange(points) / points - .5)))
    return x, values.real, values.imag


def doublet(ppm, height, coupling_hz, width=4.):
    return [(ppm + side * coupling_hz / 2 / FREQUENCY, height, width) for side in (1, -1)]


def by_shift(result, ppm, reach=.05):
    return next(signal for signal in result["signals"] if abs(signal["ppm"] - ppm) <= reach)


def test_carbon_satellites_are_marked_and_counted_into_their_parent():
    coupling, isotope = 272., .13   # 1J(CF) and the isotope shift of a CF3 group
    parent = (-63., 20000., 4.)
    satellites = [(-63. - isotope + side * coupling / 2 / FREQUENCY, 20000. * .00535, 4.) for side in (1, -1)]
    x, real, imaginary = spectrum([parent, *satellites, (-110., 5000., 4.)])
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    main = by_shift(result, -63.)
    marked = [signal for signal in result["signals"] if signal["satellite_of"]]
    assert len(marked) == 2 and all(signal["satellite_of"] == main["id"] and signal["share"] == 0. for signal in marked)
    assert main["share"] / by_shift(result, -110.)["share"] == pytest.approx(4 * 1.0107, rel=.03)


HZ = 1 / FREQUENCY   # one hertz in ppm


def test_a_poorly_shimmed_line_is_put_in_absorption_and_the_singlets_beside_it_keep_their_areas():
    """On a real spectrum the top of such a line gave an angle 14 degrees off, and the wing that left hid two singlets beside it."""
    shape = [(0., 1.), (-3., .45), (-6., .2)]   # every line with a tail towards high field
    heights = {-70.: 10000., -69.8: 2200., -69.875: 900., -120.: 4000., -175.: 500.}
    x, real, imaginary = spectrum([(ppm + offset * HZ, height * part, 3.) for ppm, height in heights.items() for offset, part in shape], 160., 712.)
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    assert min(result["phased"]) > -40. and result["phase"]["largest_residual_degrees"] > 5.   # the angle from the line's top was corrected
    for ppm in (-70., -69.8, -69.875):   # the tall line and the two that stood on its wing
        assert by_shift(result, ppm, .03)["share"] == pytest.approx(heights[ppm] / sum(heights.values()), rel=.12)


def test_a_weak_signal_far_from_the_lines_that_fix_the_phase_is_phased_on_its_own():
    """Two lines fix the first-order phase only up to whole turns between them, and the smallest fit left a third signal upside-down."""
    x, real, imaginary = spectrum([(-170., 300., 4.), (-85., 40., 4.), (-115., 14., 4.)], 55., 760.)
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    assert [round(signal["ppm"], 1) for signal in result["signals"]] == [-85.0, -115.0, -170.0]
    assert result["phase"]["regions_turned"] == 2 and abs(result["phase"]["first_order_degrees"] - 760.) > 500.   # the fit itself is still a turn off
    assert by_shift(result, -115.)["share"] / by_shift(result, -170.)["share"] == pytest.approx(14 / 300, rel=.4)
    x, real, imaginary = spectrum([(-85., 15., 4.), (-115., 13., 4.)], 100., 760.)   # two weak signals and nothing else
    assert [round(signal["ppm"], 1) for signal in fluorine.signals(x, real, imaginary, FREQUENCY)["signals"]] == [-85.0, -115.0]


def test_a_satellite_between_two_singlets_is_named_and_does_not_join_them():
    """The downfield 13C satellite of a CF3 singlet (1J 273 Hz, 0.13 ppm upfield) fell between two smaller CF3 singlets and chained them."""
    parent = (-70., 15000., 4.)
    satellites = [(-70. - .13 + side * 136.5 * HZ, 15000. * .0054, 4.) for side in (1, -1)]   # at -69.84 and -70.42
    x, real, imaginary = spectrum([parent, *satellites, (-69.795, 3000., 4.), (-69.882, 1000., 4.), (-120., 5000., 4.), (-122.2, 1000., 4.), (-122.5, 333., 4.)])
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    main = by_shift(result, -70., .02)
    assert [round(signal["ppm"], 2) for signal in result["signals"] if signal["satellite_of"] == main["id"]] == [-69.84, -70.42]
    one, two = by_shift(result, -69.795, .02), by_shift(result, -69.882, .02)
    assert one["pattern"] == two["pattern"] == "s" and one["share"] / two["share"] == pytest.approx(3., rel=.1)
    assert one["share"] / main["share"] == pytest.approx(3000 / (15000 * 1.0108), rel=.1)
    # each CF3 singlet with the aryl fluorine a third its size, the largest first
    assert [(group["signals"], group["fluorines"]) for group in fluorine.signal_sets(result["signals"])] == [
        ([main["id"], by_shift(result, -120.)["id"]], [3, 1]), ([one["id"], by_shift(result, -122.2)["id"]], [3, 1]),
        ([two["id"], by_shift(result, -122.5)["id"]], [3, 1])]


def areas(*signals):
    return [{"id": f"F{index + 1}", "ppm": ppm, "share": share, "satellite_of": None} for index, (ppm, share) in enumerate(signals)]


def test_no_set_is_forced():
    assert fluorine.signal_sets(areas((-70., .75), (-69.8, .25))) == []   # one kind of fluorine: the same group in two compounds
    assert fluorine.signal_sets(areas((-70., .70), (-120., .30))) == []     # 2.3 : 1 is no whole-number ratio
    # two aryl fluorines of equal size both fit the CF3: area does not say which
    assert fluorine.signal_sets(areas((-70., .60), (-120., .20), (-122.5, .20))) == []
    weak = areas((-70., .75), (-120., .25))
    weak[1].update(area=1., area_noise=.05)   # its area is known to one part in twenty only
    assert fluorine.signal_sets(weak) == []
    satellite = areas((-70., .75), (-120., .25))
    satellite[1]["satellite_of"] = "F1"
    assert fluorine.signal_sets(satellite) == []


def test_one_large_coupling_makes_one_signal_and_neighbours_of_unequal_size_stay_apart():
    lines = doublet(-180., 800., 48.) + [(-62.60, 3000., 4.), (-62.70, 900., 4.)]   # the two singlets are 47 Hz apart
    x, real, imaginary = spectrum(lines)
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    assert len(result["signals"]) == 3
    split = by_shift(result, -180.)
    assert split["pattern"] == "d" and split["couplings_hz"] == pytest.approx([48.], abs=2.) and split["width_hz"] == pytest.approx(48., abs=2.)
    # 47 Hz apart, each on the other's wing: their shares are approximate
    assert by_shift(result, -62.60, .02)["share"] / by_shift(result, -62.70, .02)["share"] == pytest.approx(3000 / 900, rel=.2)


def test_noise_alone_gives_no_signal_and_the_detection_limit_is_stated():
    x, real, imaginary = spectrum([])
    assert fluorine.signals(x, real, imaginary, FREQUENCY)["signals"] == []
    x, real, imaginary = spectrum([(-63., 5000., 4.), (-120., 4., 4.)])
    result = fluorine.signals(x, real, imaginary, FREQUENCY)
    assert len(result["signals"]) == 1 and 0 < result["detection_limit_share"] < .01


@pytest.mark.parametrize("smiles, kind, name", [
    ("FC(F)(F)c1ccccc1", "CF3", "CF3 on aryl"), ("Cc1ccc(F)cc1", "aryl F", "aryl F"), ("Fc1ccccn1", "aryl F", "aryl F beside a ring N"),
    ("Fc1ccccc1F", "aryl F", "aryl F beside an aryl F"), ("FC1CCCCC1", "alkyl F", "CHF on alkyl"), ("OC(=O)C(F)(F)F", "CF3", "CF3 on C=O"),
    ("COC(F)(F)F", "CF3", "CF3 on O"), ("FCc1ccccc1", "alkyl F", "CH2F on aryl"), ("CC(=O)F", "acyl fluoride", "acyl fluoride"),
    ("CS(=O)(=O)F", "F on sulfur", "sulfonyl fluoride"), ("FC(F)c1ccccc1", "CF2", "CF2H on aryl"), ("CC(C)(F)C", "alkyl F", "CF on alkyl"),
    ("FC(F)(F)C(F)(F)C(F)(F)F", "CF3", "CF3 on CF"), ("F/C=C/C", "vinyl F", "vinyl F"), ("F[B-](F)(F)F", "F on B", "F on B")])
def test_a_fluorine_is_named_by_what_it_sits_on(smiles, kind, name):
    mol = Chem.MolFromSmiles(smiles)
    index = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 9)
    names = fluorine_type(mol, index)
    assert (names[0], names[2]) == (kind, name)


def test_a_structure_gives_one_environment_per_set_of_equivalent_fluorines():
    found = expected(Chem.MolFromSmiles("Nc1ccc(F)c(C(F)(F)F)c1"))
    assert [(item["type"], item["fluorines"]) for item in found] == [("aryl F", 1), ("CF3 on aryl", 3)]
    assert all(item["range"]["level"] == "type" and item["range"]["low"] < item["range"]["high"] for item in found)
    ring = expected(Chem.MolFromSmiles("FC1CCCCC1"))[0]
    assert ring["geminal_h"] == 1 and ring["vicinal_h"] == 4
    with_hydrogens = expected(Chem.AddHs(Chem.MolFromSmiles("Nc1ccc(F)c(C(F)(F)F)c1")))
    assert [item["keys"] for item in with_hydrogens] == [item["keys"] for item in found]   # drawn with or without hydrogens
    assert [len(item["atoms"]) for item in with_hydrogens] == [1, 3]


def test_the_nearest_known_environment_places_a_common_group_and_an_unknown_one_falls_back_to_its_type():
    toluene = expected(Chem.MolFromSmiles("FC(F)(F)c1ccccc1"))[0]
    assert toluene["predicted"]["radius"] >= 4 and toluene["predicted"]["ppm"] == pytest.approx(-63., abs=1.5)
    assert lookup(toluene["keys"], {"environments": {}}) is None
    alone = expected(Chem.MolFromSmiles("FC(F)(F)c1ccccc1"), known={"environments": {}})[0]
    assert alone["predicted"] == {"ppm": ranges()["types"]["CF3 on aryl"]["median"], "radius": 0, "records": ranges()["types"]["CF3 on aryl"]["records"]}


def test_a_rare_type_takes_the_range_of_its_family_and_an_unknown_one_none():
    table = {"types": {"CF on alkyl": {"low": -150., "high": -130., "records": 2, "level": "type"},
                       "alkyl F on carbon": {"low": -240., "high": -120., "records": 30, "level": "family"}}}
    assert range_of(("alkyl F", "alkyl F on carbon", "CF on alkyl"), table)["level"] == "family"
    assert range_of(("F on Xe", "F on Xe", "F on Xe"), table) is None


def reading(*signals):
    return {"signals": [{"id": f"F{index + 1}", "ppm": ppm, "share": share, "width_hz": width, "satellite_of": None}
                        for index, (ppm, share, width) in enumerate(signals)], "detection_limit_share": .001}


def test_each_environment_takes_the_signal_nearest_its_prediction_and_areas_decide_between_neighbours():
    compounds = {"aniline": expected(Chem.MolFromSmiles("Nc1ccc(F)c(C(F)(F)F)c1")), "triflate": expected(Chem.MolFromSmiles("CCOS(=O)(=O)C(F)(F)F"))}
    spectrum = reading((-62.6, .09, 0.), (-62.9, .60, 0.), (-75.5, .08, 0.), (-118.0, .20, 16.), (-116.0, .03, 16.))
    result = match(compounds, spectrum, (5., -225.))
    by_signal = {entry["id"]: entry for entry in result["signals"]}
    assert result["compounds"]["aniline"]["assigned"] == ["F4", "F2"] and result["compounds"]["aniline"]["areas_fit"]
    assert result["compounds"]["triflate"]["assigned"] == ["F3"]   # the aryl CF3 signals lie in its range too, but further from its prediction
    assert [pair[0] for pair in by_signal["F3"]["fits"]] == ["triflate"] and ("triflate", 0) in by_signal["F2"]["in_range_of"]
    # the two signals left over stand 3 : 1 as well: a second compound with the aniline's fluorinated ring
    assert result["sets"] == [{"like": "aniline", "also_like": [], "signals": ["F5", "F1"]}]
    assert by_signal["F1"]["like"] == "aniline" and not by_signal["F1"]["fits"]


def test_a_signal_far_nearer_another_compounds_fluorine_is_not_claimed_and_one_fluorine_names_every_signal_within_its_error():
    compounds = {"acid": expected(Chem.MolFromSmiles("OC(=O)c1ccc(C(F)(F)F)cc1")), "triflate": expected(Chem.MolFromSmiles("CCOS(=O)(=O)C(F)(F)F")),
                 "ring": expected(Chem.MolFromSmiles("CC1(F)CCCCC1"))}
    result = match(compounds, reading((-63.1, .80, 0.), (-165.1, .15, 60.), (-167.9, .05, 60.)), (5., -225.))
    triflate, ring = result["compounds"]["triflate"], result["compounds"]["ring"]
    # -63.1 is in the range of a CF3 on sulfur, but 11 ppm from where a triflate is known, and the acid's CF3 is known half a ppm away
    assert triflate["status"] == "fits" and triflate["claims"] == [False]
    assert [identifier for identifier, _ in result["signals"][0]["fits"]] == ["acid"]
    # no environment like the ring's is known, so its fluorine is placed by its type alone and both signals are as good
    assert sorted(ring["assigned"] + ring["alternatives"]) == ["F2", "F3"]
    assert all([identifier for identifier, _ in entry["fits"]] == ["ring"] for entry in result["signals"][1:])


def test_a_range_outside_the_spectrum_leaves_the_compound_undecided():
    compounds = {"fluoride": expected(Chem.MolFromSmiles("CS(=O)(=O)F"))}
    assert match(compounds, reading((-62.8, 1., 0.)), (-30., -225.))["compounds"]["fluoride"]["status"] == "unknown"


def test_a_narrow_signal_is_noted_as_not_fitting_a_fluorine_with_a_hydrogen_on_its_carbon():
    compounds = {"ring": expected(Chem.MolFromSmiles("FC1CCCCC1"))}
    narrow = match(compounds, reading((-180., 1., 6.)), (5., -225.), decoupled=False)["compounds"]["ring"]
    wide = match(compounds, reading((-180., 1., 95.)), (5., -225.), decoupled=False)["compounds"]["ring"]
    assert narrow["status"] == "fits" and narrow["environments"][0]["pattern_conflict"] and not wide["environments"][0]["pattern_conflict"]


ANILINE, ANILIDE, DIFLUORO, ACYL = "Nc1ccc(F)c(C(F)(F)F)c1", "CC(=O)Nc1ccc(F)c(C(F)(F)F)c1", "Fc1ccccc1F", "CC(=O)F"
ACQUISITION = {"relaxation_delay_s": 20., "acquisition_time_s": .6, "pulse_program": "zg30", "pulse_p0_us": 4., "pulse_p1_us": 12.,
               "carrier_ppm": -110., "proton_decoupled": False}


def analysis(tmp_path, listed, mixture=((-62.86, 6000., 4.), (-105.0, 2000., 4.), (-62.60, 1500., 4.), (-107.0, 500., 4.))):
    """An analysis with a 19F spectrum of the mixture (an aniline, a second compound with its ring, nothing else) and one of the aniline alone."""
    from reactionnmr import tubes
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store

    store = Store(tmp_path / "fluorine.rnmr")
    controller = AnalysisController(store)
    ids = {smiles: controller.add_structure(smiles, smiles)["id"] for smiles in listed}
    store.put("reaction", {"reactants": [ANILINE], "reagents": [], "products": [ANILIDE], "solvent": "DCM"})

    def tube(lines, **more):
        x, real, imaginary = spectrum(lines, zero=140., first=700.)
        return controller.add_experiment({"kind": "19F", "name": "19F", "solvent": "CDCl3", "data": real, "imaginary": imaginary,
                                          "acquisition": ACQUISITION, "axes": [{"isotope": "19F", "values": x, "frequency_mhz": FREQUENCY,
                                                                                "reference_convention": "CFCl3"}], **more}, allow_related=True)

    tube(list(mixture))
    tube([(-62.97, 6000., 4.), (-105.2, 2000., 4.)], sample_id="t0", name="19F of the aniline")
    tubes.name_tube(controller, "t0", "Aniline alone", start=True)
    return store, ids


def judged(store):
    """(record, verdicts, rows by compound, rule-outs) as the found / not-found rule would get them."""
    from reactionnmr import fluorine_evidence
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen

    captured = capture_screen_inputs(store)
    screen = compute_screen(store, captured)
    gone = fluorine_evidence.rule_out(store, captured, screen["results"])
    record, verdicts = fluorine_evidence.judge(store, captured, screen["results"])
    return record, verdicts, {row["candidate_id"]: row for row in screen["results"]}, gone


def test_the_19f_spectrum_rules_out_a_compound_and_finds_one_that_alone_explains_a_set_of_signals(tmp_path):
    import json

    from reactionnmr import fluorine_evidence
    from reactionnmr.result_text import result

    store, ids = analysis(tmp_path, (ANILINE, DIFLUORO, ACYL))
    with store:
        record, verdicts, rows, gone = judged(store)
        assert record["judged"] and [reading.get("start", False) for reading in record["spectra"]] == [False, True]
        # the mixture was stored upside-down in part (a phase error of 700 degrees across the spectrum) and is read all the same
        assert [round(row["ppm"], 1) for row in fluorine_evidence.signal_rows(record)] == [-62.6, -62.9, -105.0, -107.0]
        # before the joint judgement: the compound whose fluorine type has no signal in its range, with how often that is wrong
        assert list(gone) == [ids[DIFLUORO]] and gone[ids[DIFLUORO]]["missing"] == ["aryl F beside an aryl F"]
        assert "No ¹⁹F signal between" in gone[ids[DIFLUORO]]["reason"] and "1 in 20 to 30 such rule-outs is wrong" in gone[ids[DIFLUORO]]["reason"]
        # after it: the aniline alone explains a set (both types seen, areas 1 : 3, no other listed fluorine reaches there)
        assert set(verdicts) == {ids[ANILINE]} and verdicts[ids[ANILINE]]["found"] and record["found"] == [ids[ANILINE]]
        assert "where measured in Aniline alone: -105.00, -62.86 ppm" in verdicts[ids[ANILINE]]["reason"]
        assert "It alone among the listed compounds explains them" in verdicts[ids[ANILINE]]["reason"] and "not listed" in verdicts[ids[ANILINE]]["reason"]
        assert rows[ids[ANILINE]]["fluorine"]["found"] and rows[ids[ANILINE]]["fluorine"]["status"] == "measured"
        # the result line gains the sentence; the state is the rule's to change, not this module's
        state, reason = result(rows[ids[ACYL]])   # the spectrum stops at +5 ppm; an acyl fluoride lies at +20 to +50
        assert state == "not_checked" and "does not cover" in reason
        assert result(rows[ids[DIFLUORO]])[1].endswith(gone[ids[DIFLUORO]]["reason"])
        by_state = {row["id"]: row["state"] for row in fluorine_evidence.signal_rows(record)}
        assert by_state == {"F1": "analogue", "F2": "assigned", "F3": "assigned", "F4": "analogue"}
        assert "2 that no listed compound explains (1 further compound" in fluorine_evidence.headline(record)
        html = fluorine_evidence.report_html(record)
        assert "another compound with the fluorinated group of" in html and "30° pulse every 20.6 s" in html and "Aniline alone" in html
        assert json.loads(json.dumps(record))["judged"] == record["judged"]   # it is saved with the screen
        assert json.dumps([rows[ids[DIFLUORO]]["fluorine"], verdicts, gone]) and len(fluorine_evidence.inputs(store)["spectra"]) == 2
        assert fluorine_evidence.inputs(store)["start"] == ["t0"]
        assert fluorine_evidence.current(store, {"results": [], "fluorine": record}) is record
        fresh = fluorine_evidence.current(store, {"results": []})
        assert fresh["compounds"].keys() == record["compounds"].keys()


def test_the_rule_takes_the_19f_verdicts_and_the_spectrum_marks_each_compounds_fluorine_signals(tmp_path):
    from reactionnmr import assignments
    from reactionnmr.result_text import result
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen

    store, ids = analysis(tmp_path, (ANILINE, DIFLUORO, ACYL))
    with store:
        screen = compute_screen(store, capture_screen_inputs(store))
        rows = {row["candidate_id"]: row for row in screen["results"]}
        # found on 19F alone (no HSQC or 13C here), ruled out on 19F, and left as it was where the spectrum cannot judge
        assert result(rows[ids[ANILINE]])[0] == "found" and "It alone among the listed compounds explains them" in result(rows[ids[ANILINE]])[1]
        assert result(rows[ids[DIFLUORO]]) == ("not_found", rows[ids[DIFLUORO]]["distinct"]["fluorine"]["reason"])
        assert "No ¹⁹F signal between" in result(rows[ids[DIFLUORO]])[1] and "distinct" not in rows[ids[ACYL]]
        assert screen["fluorine"]["found"] == [ids[ANILINE]]
        used = [entry for entry in screen["coverage"] if entry["experiment_id"] == screen["fluorine"]["judged"]]
        assert used[0]["status"] == "Used"
        # the aniline's marker on its two signals, each on the fluorine atoms of that group
        marks = [mark for mark in assignments.from_screen(store, screen) if mark["candidate_id"] == ids[ANILINE]]
        mol = Chem.MolFromSmiles(ANILINE)
        assert sorted((round(mark["peak"]["ppm"], 1), len(mark["atom_ids"])) for mark in marks) == [(-105.0, 1), (-62.9, 3)]
        assert all(mol.GetAtomWithIdx(atom).GetSymbol() == "F" for mark in marks for atom in mark["atom_ids"])
        assert not [mark for mark in assignments.from_screen(store, screen) if mark["candidate_id"] == ids[DIFLUORO]]


def test_a_19f_find_against_a_carbon_not_found_is_unclear_and_takes_no_peak_of_the_map(monkeypatch):
    from reactionnmr import fluorine_evidence
    from reactionnmr.result_text import result
    from reactionnmr.screening_workflow import _fluorine

    record = {"judged": "f19", "spectra": [{"experiment_id": "f19", "signals": [{"id": "F1", "ppm": -62.9}]}], "found": ["a"],
              "compounds": {"a": {"environments": [{"atoms": [5, 6, 7], "predicted_ppm": -62.5}], "assigned": ["F1"], "claims": [True]}}}
    monkeypatch.setattr(fluorine_evidence, "judge", lambda store, captured, rows: (record, {"a": {"found": True, "reason": "¹⁹F: it alone explains -62.90 ppm."}}))
    missing = {"method": "joint-claim-v4", "status": "not_found", "seen": [], "near": [], "assigned": [], "shares_with": [], "shares_with_names": [],
               "missing": [{"kind": "HSQC", "position": [2.1, 30.0]}]}
    rows = [{"candidate_id": "a", "eligible": True, "distinct": dict(missing)}]
    _fluorine(None, {}, rows, {})
    assert rows[0]["distinct"]["status"] == "unclear" and rows[0]["distinct"]["assigned"] == []
    state, reason = result(rows[0])
    assert state == "tentative" and reason.startswith("¹⁹F: it alone") and "no peak near HSQC 2.10 / 30.0 ppm" in reason and "disagree" in reason
    assert rows[0]["matches"][0]["isotope"] == "19F" and rows[0]["matches"][0]["atom_ids"] == [5, 6, 7]


def test_a_compound_is_not_found_on_19f_when_another_listed_compound_has_the_same_group(tmp_path):
    # The second ring's aryl F lies on the side away from where the anilide's is predicted (-131.5 ppm), so that position
    # decides which pair the anilide takes. With it at -107.0 the two pairs cost the same within a 1 % change of an area.
    store, ids = analysis(tmp_path, (ANILINE, ANILIDE), mixture=((-62.86, 6000., 4.), (-105.0, 2000., 4.), (-62.60, 1500., 4.), (-103.0, 500., 4.)))
    with store:
        record, verdicts, rows, gone = judged(store)
        assert not gone and record["compounds"][ids[ANILINE]]["status"] == "measured"
        assert not verdicts[ids[ANILINE]]["found"] and not verdicts[ids[ANILIDE]]["found"] and record["found"] == []
        assert "would fit them as well" in verdicts[ids[ANILINE]]["reason"]
        assert "1 more set of signals repeats this pattern" in rows[ids[ANILIDE]]["fluorine"]["text"]


def test_a_rule_out_rests_on_the_types_range_alone_never_on_a_shift_measured_in_another_tube(tmp_path):
    from reactionnmr import fluorine_evidence
    from reactionnmr.screening_workflow import capture_screen_inputs

    store, ids = analysis(tmp_path, (ANILINE,), mixture=[(-64.5, 6000., 4.), (-112.0, 2000., 4.)])
    with store:
        captured = capture_screen_inputs(store)
        record, verdicts = fluorine_evidence.judge(store, captured, [{"candidate_id": ids[ANILINE]}])
        # its signals are not within 0.3 ppm of the starting tube's, so the measured shifts do not see it ...
        assert record["compounds"][ids[ANILINE]]["status"] == "ruled_out" and "where it was measured in Aniline alone" in \
            fluorine_evidence.compound_text(record, ids[ANILINE])
        # ... but signals of both its fluorine types are there, and the rule is not told to set it aside
        assert fluorine_evidence.rule_out(store, captured) == {} and verdicts == {}


def test_an_analysis_without_a_19f_spectrum_has_no_fluorine_evidence(tmp_path):
    from reactionnmr import fluorine_evidence
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.screening_workflow import capture_screen_inputs
    from reactionnmr.store import Store

    with Store(tmp_path / "none.rnmr") as store:
        AnalysisController(store).add_structure(ANILINE, ANILINE)
        captured = capture_screen_inputs(store)
        assert fluorine_evidence.judge(store, captured, []) == (None, {}) and fluorine_evidence.rule_out(store, captured) == {}
        assert fluorine_evidence.report_html(None) == ""


def test_integral_cautions_follow_the_pulse_angle_the_delay_and_the_distance_from_the_transmitter():
    quick = fluorine.integral_cautions({"relaxation_delay_s": 1., "acquisition_time_s": .6, "pulse_program": "zgfhigqn", "pulse_p1_us": 15.,
                                        "pulse_p0_us": 15., "carrier_ppm": -110., "proton_decoupled": True}, FREQUENCY, [-62.8, -165.])
    assert quick["flip_degrees"] == 90. and quick["undercount"] == pytest.approx(.66, abs=.02) and quick["tolerance"] > .66
    assert min(quick["excitation"]) < .93 and any("kHz away" in line for line in quick["text"]) and any("decoupled" in line for line in quick["text"])
    slow = fluorine.integral_cautions(ACQUISITION, FREQUENCY, [-62.8, -165.])
    assert slow["flip_degrees"] == 30. and slow["undercount"] < .01 and slow["tolerance"] < .1
    even = fluorine.integral_cautions({"relaxation_delay_s": 1., "pulse_program": "chorus", "carrier_ppm": -100.}, FREQUENCY, [-62.8])
    assert even["excitation"] is None and any("CHORUS" in line for line in even["text"])
    assert "not recorded" in fluorine.integral_cautions(None, FREQUENCY)["text"][0]
    assert fluorine.excitation(0., 15., 90.) == pytest.approx(1.) and fluorine.excitation(50000., 15., 90.) < .5


BIS_CF3 = "Cc1cc(C(F)(F)F)ccc1C(F)(F)F"   # two different aryl CF3 groups


def test_an_analysis_with_such_a_compound_is_judged_and_says_the_groups_would_share_a_signal(tmp_path):
    store, ids = analysis(tmp_path, (ANILINE, BIS_CF3), mixture=((-62.86, 6000., 4.), (-105.0, 2000., 4.)))
    with store:
        record, verdicts, rows, _ = judged(store)   # raised KeyError before
        assert ids[BIS_CF3] not in record["found"] and not verdicts[ids[BIS_CF3]]["found"]
        assert verdicts[ids[BIS_CF3]]["reason"].startswith("¹⁹F: its 2 fluorine types would have to share the signal at -62.")
        assert "Position alone does not prove a compound." in verdicts[ids[BIS_CF3]]["reason"]


def test_a_set_of_19f_signals_is_a_compounds_only_against_its_structure_and_only_when_one_compound_is_in_play(monkeypatch):
    from reactionnmr import fluorine_evidence

    signals = [{"id": "F1", "ppm": -62.6}, {"id": "F2", "ppm": -110.9}]
    aryl = [{"fluorines": 1, "range_ppm": [-151., -90.]}, {"fluorines": 3, "range_ppm": [-73.6, -43.7]}]
    monkeypatch.setattr("reactionnmr.fluorine.signal_sets", lambda found: [{"signals": ["F1", "F2"], "fluorines": [3, 1]}])

    def run(statuses, envs=aryl):
        record = {"found": []}
        result = {"compounds": {key: {"status": "fits", "environments": envs, "assigned": ["F9", "F8"], "claims": [True, True]}
                                for key in statuses}}
        fluorine_evidence._sets(record, result, {"signals": signals}, [{"candidate_id": key, "distinct": {"status": value}} for key, value in statuses.items()])
        return record, result
    record, result = run({"enaminone": "indistinguishable", "acid": "not_found"})
    assert record["found"] == ["enaminone"] and result["compounds"]["enaminone"]["assigned"] == ["F2", "F1"]   # in its types' order
    assert run({"enaminone": "indistinguishable", "amide": "unclear"})[0]["found"] == []   # two in play: which is whose, none
    assert run({"enaminone": "unclear"}, envs=[{"fluorines": 3, "range_ppm": [-73.6, -43.7]}])[0]["found"] == []   # counts differ


def test_a_set_two_forms_of_one_compound_fit_goes_to_the_compound_itself():
    from reactionnmr.fluorine_evidence import _sets

    signals = areas((-62.8, .60), (-108.7, .20), (-165.1, .20))   # a CF3, an aryl F and an alkyl F: one compound's set
    environments = [{"fluorines": 3, "range_ppm": [-66., -60.]}, {"fluorines": 1, "range_ppm": [-115., -105.]},
                    {"fluorines": 1, "range_ppm": [-180., -150.]}]
    result = {"compounds": {key: {"status": "fits", "environments": environments, "assigned": [], "claims": []}
                            for key in ("amide", "cation")}}
    rows = [{"candidate_id": "amide", "distinct": {"status": "found"}}, {"candidate_id": "cation", "distinct": {"status": "indistinguishable"}}]

    def taken(families):
        record = {"found": []}
        _sets(record, result, {"signals": signals}, rows, families, {"cation"})
        return record["found"]
    assert taken({"amide": "A", "cation": "A"}) == ["amide"]   # its O-bound cation is the amide: the set is the amide's
    assert taken({"amide": "A", "cation": "B"}) == []         # two compounds in play: which is whose, position cannot tell
