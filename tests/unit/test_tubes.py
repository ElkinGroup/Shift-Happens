"""Tubes and their amounts, on a synthetic reaction whose composition is known exactly."""
import copy

import numpy as np
import pytest

from reactionnmr import amounts, tubes
from reactionnmr.analysis import AnalysisController
from reactionnmr.joint_fit import find_peaks, integrate_spectrum
from reactionnmr.store import Store


def spectrum(lines):
    """Lorentzian lines ``(ppm, area)`` of 0.002 ppm half-width, 0-12 ppm."""
    x = np.linspace(12, 0, 60001)
    y = np.zeros_like(x)
    for ppm, area in lines:
        y = y + area * (.002 / np.pi) / ((x - ppm) ** 2 + .002 ** 2)
    return x, y


def peaks(lines):
    return find_peaks(integrate_spectrum(*spectrum(lines)))


def test_predicted_signals_are_placed_on_observed_peaks_and_an_hsqc_shift_overrides_the_prediction():
    found = peaks([(7.80, 1.), (7.30, 2.), (2.10, 3.)])
    groups = [{"ppm": 7.95, "sd": .1, "protons": 1.}, {"ppm": 7.26, "sd": .1, "protons": 2.}, {"ppm": 4.5, "sd": .1, "protons": 2.}]
    signals = amounts.locate(groups, found)
    assert [round(s["observed_ppm"], 2) for s in signals[:2]] == [7.30, 7.80] and signals[2]["range_ppm"] is None
    # The prediction for the 2.4 ppm methyl is out of reach of the 2.10 peak; the HSQC saw that proton at 2.10.
    methyl = [{"ppm": 2.75, "sd": .1, "protons": 3.}]
    assert amounts.locate(methyl, found)[0]["range_ppm"] is None
    anchored = amounts.locate(methyl, found, [(2.75, 2.10)])[0]
    assert anchored["located_by"] == "HSQC" and anchored["observed_ppm"] == pytest.approx(2.10, abs=.01)


def test_a_group_sits_on_the_peak_its_atoms_are_assigned_to_and_an_hsqc_assignment_establishes_it():
    """A crude with 3,5-dibromobenzotrifluoride as its standard: the amounts' own HSQC match gave its 2 H (predicted 7.69) no
    anchor, since another listed compound predicted that cross-peak more closely, so the group took the nearest peak by
    prediction (here 7.72) and was skipped as not seen in the HSQC, while its marker (the comparison's HSQC match)
    pointed at 7.65."""
    found = peaks([(7.84, 1.), (7.72, 1.), (7.65, 2.)])
    molecule = {"atom_ids": ["atom-0", "atom-1", "atom-2", "atom-3"]}
    groups = [{"ppm": 7.69, "sd": .1, "protons": 2., "atom_ids": ["atom-1:h1", "atom-3:h2"]},
              {"ppm": 7.84, "sd": .1, "protons": 1., "atom_ids": ["atom-2:h3"]}]
    anchors = [(7.84, 7.84)]   # no anchor for the 7.69 group
    before = amounts.locate(groups, found, anchors)
    assert before[0]["observed_ppm"] == pytest.approx(7.72, abs=.01) and before[0]["located_by"] == "prediction"

    def record(atoms, ppm, experiment="hsqc", by="app"):
        return {"id": f"{by}:{atoms}:{ppm}", "experiment_id": experiment, "candidate_id": "c", "atom_ids": atoms, "by": by,
                "peak": {"ppm": ppm, "ppm2": None}}
    # the comparison's 1H match of the merged multiplet (all three atoms on 7.84) places nothing; its HSQC matches do
    records = [record([1, 2, 3], 7.84, "proton"), record([1, 3], 7.652), record([2], 7.838)]
    placed = tubes._follow_assignments(groups, records, molecule, {"hsqc"})
    signals = amounts.locate(placed, found, anchors)
    assert [(round(s["observed_ppm"], 2), s["hydrogens"], s["located_by"]) for s in signals] == [(7.65, 2., "HSQC"), (7.84, 1., "HSQC")]
    assert signals[0]["range_ppm"][0] < 7.652 < signals[0]["range_ppm"][1] and signals[0]["anchors_ppm"] == [7.652]
    # the chemist's assignment comes first; one atom of a group assigned elsewhere splits the group's hydrogens
    placed = tubes._follow_assignments(groups, records + [record([3], 7.72, "proton", "chemist")], molecule, {"hsqc"})
    signals = amounts.locate(placed, found, anchors)
    assert [(round(s["observed_ppm"], 2), s["hydrogens"], s["located_by"]) for s in signals] == [
        (7.65, 1., "HSQC"), (7.72, 1., "assignment"), (7.84, 1., "HSQC")]
    # a 1H assignment on the peak the group's HSQC anchor names is established by the HSQC
    placed = tubes._follow_assignments(groups, [record([2], 7.845, "proton")], molecule, {"hsqc"})
    assert amounts.locate(placed, found, anchors)[-1]["located_by"] == "HSQC"
    # an assigned shift with no peak there is not seen, and says so; unassigned groups keep the prediction
    lost = amounts.locate(tubes._follow_assignments(groups, [record([2], 7.95, "proton")], molecule, {"hsqc"}), found, anchors)
    assert lost[0]["located_by"] == "prediction" and lost[-1]["range_ppm"] is None and lost[-1]["assigned_ppm"] == 7.95
    x, y = spectrum([(7.84, 1.), (7.72, 1.), (7.65, 2.)])
    why = amounts.measure(x, y, [{"id": "c", "signals": lost}])["rows"][0]["signals"][-1]["why"]
    assert why == "no peak at 7.95 ppm, where it is assigned"


def test_a_cross_peak_two_compounds_are_assigned_to_establishes_the_standards_or_the_closer_ones_signal():
    """The comparison gave the 7.68/127.3 cross-peak to the standard (predicted 7.69/127.56) and to an amide's ortho H:
    the closer prediction's window is established there, the internal standard's whenever it is one of them; the
    other compound's window sits there too and is left to the HSQC rule."""
    def record(identifier, candidate, predicted):
        return {"id": identifier, "experiment_id": "hsqc", "candidate_id": candidate, "atom_ids": [1], "by": "app",
                "peak": {"ppm": 7.679, "ppm2": 127.31}, "predicted": predicted}
    records = [record("a", "standard", [7.69, 127.56]), record("b", "amide", [7.70, 127.4]),
               dict(record("c", "standard", [7.84, 137.7]), peak={"ppm": 7.836, "ppm2": 137.6})]
    assert tubes._outranked(records, {"hsqc"}) == {"a"} and tubes._outranked(records, {"hsqc"}, ["standard"]) == {"b"}
    group = [{"ppm": 7.735, "sd": .1, "protons": 2., "atom_ids": ["atom-1:h1", "atom-1:h2"]}]
    placed = tubes._follow_assignments(group, [records[1]], {"atom_ids": ["atom-0", "atom-1"]}, {"hsqc"}, {"b"})
    assert placed[0]["assigned_ppm"] == 7.679 and placed[0]["assigned_by"] == "assignment" and placed[0]["contested"]
    # the amide's own HSQC anchor on that peak does not take it back from the standard
    assert amounts.locate(placed, peaks([(7.679, 2.)]), [(7.735, 7.679)])[0]["located_by"] == "assignment"


def test_the_joint_fit_does_not_hand_a_window_holding_the_standards_line_to_another_compound(monkeypatch):
    """A crude's window held the internal standard's H4 (set aside: the HSQC shows a second carbon there) and the 2 H
    doublet of a compound that is not listed; the 1H mixture fit gave that area to a listed compound that was absent.
    Such a window is not decided by the fit: the compound gets no amount and the reason is said."""
    def signal(low, high, hydrogens, **more):
        return {"range_ppm": [low, high], "hydrogens": hydrogens, "observed_ppm": (low + high) / 2, **more}
    standard = {"id": "standard", "signals": [signal(7.62, 7.72, 2.), signal(7.78, 7.88, 1., skip=tubes.HIDDEN, shared=True)]}
    absent = {"id": "absent", "signals": [signal(7.78, 7.88, 2., located_by="HSQC")]}
    monkeypatch.setattr(tubes, "_compounds", lambda tube, peaks, chosen: copy.deepcopy([standard, absent]))
    x, y = spectrum([(7.67, 2.), (7.84, 1.), (7.82, .4)])   # the standard's two signals; the unlisted compound's doublet
    fit = {"standard": {"fraction": 1., "signals": [{"observed_ppm": 7.67, "area": 2., "protons": 2}]},
           "absent": {"fraction": .9, "signals": [{"observed_ppm": 7.83, "area": 1.8, "protons": 2}]}}   # the fit's 0.9
    tube = {"sample_id": "s", "name": "Crude", "start": False, "windows": [], "proton": {"id": "p", "name": "1H"}}
    rows = {row["id"]: row for row in tubes.measure_tube(tube, x, y, {}, standards=("standard",), fit=fit)["measured"]["rows"]}
    assert rows["standard"]["amount"] == pytest.approx(1.)
    assert rows["absent"]["amount"] is None
    assert rows["absent"]["signals"][0]["why"] == "the internal standard has a line in its window"
    # without a listed standard there, the fit decides the overlapped window, as before
    rows = {row["id"]: row for row in tubes.measure_tube(tube, x, y, {}, found=("standard",), fit=fit)["measured"]["rows"]}
    assert rows["absent"]["amount"] == pytest.approx(.9) and rows["absent"]["signals"][0]["by"] == "joint fit"


def test_a_signal_on_a_broad_hump_is_flagged_and_the_local_baseline_removes_the_hump():
    x, y = spectrum([(7.8, 1.), (4.0, 2.)])
    y = y + 6. * np.exp(-((x - 4.0) / .25) ** 2)   # a broad hump under the 4.0 signal, about 0.6 H in its window
    compounds = [{"id": "standard", "signals": [{"range_ppm": [7.72, 7.88], "hydrogens": 1}]},
                 {"id": "product", "signals": [{"range_ppm": [3.95, 4.05], "hydrogens": 2}]}]
    row = amounts.measure(x, y, compounds, "standard")["rows"][1]
    assert row["signals"][0]["baseline_flagged"] and row["amount"] > 1.2
    compounds[1]["signals"][0]["baseline"] = "local"
    assert amounts.measure(x, y, compounds, "standard")["rows"][1]["amount"] == pytest.approx(1., abs=.05)


def test_a_second_carbon_at_a_proton_shift_is_reported():
    assert amounts.carbons_under([7.80, 7.90], [(7.85, 133.1), (7.84, 133.2), (7.86, 128.8), (7.2, 129.)]) == [128.8, 133.1]


def test_the_quantitative_check_reads_the_delay_and_the_pulse_angle():
    assert amounts.quantitative({}) is None
    assert amounts.quantitative({"relaxation_delay_s": 0., "acquisition_time_s": 0.}) is None   # a file that records no delay as 0
    slow = amounts.quantitative({"relaxation_delay_s": 30., "acquisition_time_s": 2.7, "pulse_program": "zg45"})
    assert slow["quantitative"] and slow["flip_degrees"] == 45.
    fast = amounts.quantitative({"relaxation_delay_s": 1., "acquisition_time_s": 3., "pulse_program": "zg30"})
    assert not fast["quantitative"] and fast["undercount"] == pytest.approx(.096, abs=.01) and "not quantitative" in fast["text"]


SUBSTRATE, PRODUCT, STANDARD = "CC(=O)c1ccccc1", "CC(O)c1ccccc1", "COc1cc(OC)cc(OC)c1"
# Predicted shifts (per atom) and where the lines of the synthetic spectra are.
SHIFTS = {SUBSTRATE: [(2.60, 3, "c0")], PRODUCT: [(1.50, 3, "c0"), (4.90, 1, "c1")], STANDARD: [(3.78, 9, "c0"), (6.10, 3, "c1")]}


@pytest.fixture
def reaction(tmp_path):
    with Store(tmp_path / "tubes.rnmr") as store:
        controller = AnalysisController(store)
        ids = {}
        for smiles in (SUBSTRATE, PRODUCT, STANDARD):
            candidate = controller.add_structure(smiles, smiles)
            ids[smiles] = candidate["id"]
            store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"],
                "status": "completed", "provider": "test", "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": [
                    {"shift_ppm": ppm, "weight": count, "uncertainty_ppm": .1, "atom_ids": [f"{parent}:h"]} for ppm, count, parent in SHIFTS[smiles]]}}})
        store.put("reaction", {"reactants": [SUBSTRATE, STANDARD], "reagents": [], "products": [PRODUCT], "solvent": "THF"})

        def tube(lines, **more):
            x, y = spectrum(lines)
            return controller.add_experiment({"kind": "1H", "name": "1H", "solvent": "CDCl3", "data": y,
                "axes": [{"isotope": "1H", "values": x, "reference_convention": "TMS"}], **more}, allow_related=True)

        # Later tube (the analysis's own sample): 0.25 equiv substrate left, 0.60 equiv product, standard 1.00 equiv.
        tube([(3.78, 9.), (6.10, 3.), (2.60, .75), (1.50, 1.8), (4.90, .6), (7.4, 2.)],
             acquisition={"relaxation_delay_s": 30., "acquisition_time_s": 3., "pulse_program": "zg30"})
        tube([(3.78, 9.), (6.10, 3.), (2.60, 3.), (7.4, 5.)], sample_id="t0")
        tubes.name_tube(controller, "t0", "Before the reagent", start=True)
        yield store, controller, ids


def test_tubes_are_listed_start_first_and_a_compound_to_set_to_1_is_suggested(reaction):
    store, controller, ids = reaction
    assert [(tube["name"], tube["start"], tube["ranked"]) for tube in tubes.tubes(store)] == [
        ("Before the reagent", True, False), ("Reaction mixture", False, True)]
    result = tubes.compute(store)
    assert result["standard_id"] is None and result["suggested_standard_id"] == ids[STANDARD]
    assert all("lost" not in tube for tube in result["tubes"])   # without a common "1" the tubes are not on one scale
    assert "would suit" in tubes.summary_html(result) and "the largest compound = 1" in tubes.summary_html(result)
    assert tubes.current(store) == result and tubes.compute(store) == result


def test_the_amounts_key_takes_the_comparisons_read_already(reaction, monkeypatch):
    """The window's first read reads every timepoint's comparison; the amounts' key read each again (a capture of its
    inputs each: 17 on a 19-timepoint crude, 2.2 s of a 5 s read). Given them, it reads none."""
    from reactionnmr import screening_workflow
    store, _, _ = reaction
    gathered = tubes.gather(store)
    measured = [tube["sample_id"] for tube in gathered["tubes"] if tube["proton"] is not None and tube["role"] != "starting material"]
    screens = {sample: {"id": f"screen-{sample}", "results": []} for sample in measured}
    monkeypatch.setattr(screening_workflow, "saved_screen", lambda *args, **kwargs: pytest.fail("read again"))
    fits, _ = tubes._fits(store, gathered, screens=screens)
    assert measured and {sample: screen_id for sample, (_, screen_id) in fits.items()} == {sample: f"screen-{sample}" for sample in measured}


def test_ratios_unassigned_and_lost_signal_with_a_compound_set_to_1(reaction):
    store, controller, ids = reaction
    tubes.choose(controller, standard_id=ids[STANDARD])
    result = tubes.compute(store)
    start, later = result["tubes"]
    rows = {row["id"]: row for row in later["measured"]["rows"]}
    assert next(row for row in start["measured"]["rows"] if row["id"] == ids[SUBSTRATE])["amount"] == pytest.approx(1., abs=.05)
    assert rows[ids[SUBSTRATE]]["amount"] == pytest.approx(.25, abs=.02) and rows[ids[PRODUCT]]["amount"] == pytest.approx(.6, abs=.03)
    aromatic = next(row for row in later["unassigned"] if row["range_ppm"] == [6., 10.5])
    assert aromatic["unassigned_hydrogens"] == pytest.approx(2., abs=.2)   # the 7.4 signal belongs to no listed signal
    lost = next(row for row in later["lost"] if row["range_ppm"] == [6., 10.5])
    assert lost["start_hydrogens"] - lost["hydrogens"] == pytest.approx(3., abs=.3)   # 5 H at t0, 2 H later
    assert later["quantitative"]["quantitative"] and start["quantitative"] is None
    html = tubes.summary_html(result, link=True)
    assert "0.60" in html and "signal:skip/" in html and "is not recorded" in html and "(set to 1)" in html
    assert "%" not in html.split("</table>")[0] and "equiv" not in html   # ratios only: no yields, no equivalents


def test_changes_between_tubes_and_the_label_signals_of_a_reactant(tmp_path):
    """Phenetole (OCH2 quartet 4.00) gives a listed product (4.20) and one nobody listed (4.45); the standard is a singlet."""
    ether, product, standard = "CCOc1ccccc1", "CCOc1ccc(Br)cc1", "COc1cc(OC)cc(OC)c1"
    shifts = {ether: [(4.00, 2, "atom-1"), (6.90, 5, "atom-3")], product: [(4.20, 2, "atom-1"), (6.70, 4, "atom-3")],
              standard: [(3.78, 9, "atom-0")]}
    step = 7. / 400.

    def quartet(ppm, area):
        return [(ppm + (k - 1.5) * step, area * weight / 8) for k, weight in enumerate((1, 3, 3, 1))]

    with Store(tmp_path / "labels.rnmr") as store:
        controller = AnalysisController(store)
        ids = {}
        for smiles in shifts:
            candidate = controller.add_structure(smiles, smiles)
            ids[smiles] = candidate["id"]
            store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"],
                "status": "completed", "provider": "test", "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": [
                    {"shift_ppm": ppm, "weight": count, "uncertainty_ppm": .1, "atom_ids": [f"{parent}:h"]} for ppm, count, parent in shifts[smiles]]}}})
        store.put("reaction", {"reactants": [ether, standard], "reagents": [], "products": [product], "solvent": "THF"})

        def tube(lines, **more):
            x, y = spectrum(lines)
            return controller.add_experiment({"kind": "1H", "name": "1H", "solvent": "CDCl3", "data": y, "axes": [
                {"isotope": "1H", "values": x, "frequency_mhz": 400., "reference_convention": "TMS"}], **more}, allow_related=True)

        tube([(3.78, 9.)] + quartet(4.00, .5) + [(6.90, 1.25)] + quartet(4.20, 1.) + [(6.70, 2.)] + quartet(4.45, .4))
        tube([(3.78, 9.)] + quartet(4.00, 2.) + [(6.90, 5.)], sample_id="t0")
        tubes.name_tube(controller, "t0", "Before the reagent", start=True)
        tubes.choose(controller, standard_id=ids[standard])
        result = tubes.compute(store)
        change, = result["changes"]
        states = {round(row["ppm"], 2): (name, row["factor"]) for name in ("new", "gone") for row in change[name]}
        states.update({round(row["ppm"], 2): ("unchanged" if group["unchanged"] else "changed", row["factor"])
                       for group in change["groups"] for row in group["signals"]})
        assert states[3.78][0] == "unchanged" and states[6.70][0] == "new"
        assert states[6.90] == ("changed", pytest.approx(.25, abs=.02)) and states[4.00] == ("changed", pytest.approx(.25, abs=.02))
        assert change["ledger"]["lost"] == pytest.approx(5.25, abs=.2) and change["ledger"]["gained"] == pytest.approx(3.4, abs=.2)
        label, = [item for item in result["labels"] if item["candidate_id"] == ids[ether]]   # the standard's OCH3 needs an HSQC
        start, later = label["tubes"]
        assert label["hydrogens"] == 2 and [round(row["ppm"], 2) for row in start["signals"]] == [4.00]
        assert [(round(row["ppm"], 2), row["listed"]) for row in later["signals"]] == [(4.00, ether), (4.20, product), (4.45, None)]
        assert [row["amount"] for row in later["signals"]] == pytest.approx([.25, .5, .2], abs=.02)
        assert later["other_amount"] == pytest.approx(0., abs=.01)   # nothing else in the stretch: the standard's OCH3 is a measured signal
        html = tubes.summary_html(result)
        assert "What changed: Before the reagent → Reaction mixture" in html and "1 belongs to no measured compound" in html
        assert "Changed alike: one compound, or several" in html and "one pair in seven" in html
        assert "A starting tube and one later tube cannot separate the products" in html   # this pair starts at the starting tube
        assert change["before_id"] == "t0" and change["from_start"] and len(change["gone"] + change["new"]) > 0
        assert all(len(row["range_ppm"]) == 2 for group in change["groups"] for row in group["signals"])
        assert "singlets are counted only where an HSQC shows their carbon" in html   # the standard's own OCH3 label
        tubes.choose(controller, standard_id=None)
        assert "Set a compound to 1" in tubes.compute(store)["changes"][0]["note"]


def test_one_tube_and_no_label_group_fits_no_lines(tmp_path, monkeypatch):
    from reactionnmr import deconvolution

    with Store(tmp_path / "single.rnmr") as store:
        controller = AnalysisController(store)
        candidate = controller.add_structure("c1ccccc1", "benzene")
        store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"], "status": "completed",
            "provider": "test", "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": [
                {"shift_ppm": 7.36, "weight": 6, "uncertainty_ppm": .1, "atom_ids": ["atom-0:h"]}]}}})
        store.put("reaction", {"reactants": ["c1ccccc1"], "reagents": [], "products": [], "solvent": "THF"})
        x, y = spectrum([(7.36, 6.)])
        controller.add_experiment({"kind": "1H", "name": "1H", "solvent": "CDCl3", "data": y, "axes": [
            {"isotope": "1H", "values": x, "frequency_mhz": 400., "reference_convention": "TMS"}]})
        monkeypatch.setattr(deconvolution, "fit_lines", lambda *a, **k: pytest.fail("nothing to compare and no label to count"))
        result = tubes.compute(store)
        assert result["tubes"][0]["measured"] and result["changes"] == [] and result["labels"] == []


def found_screen(store, statuses):
    """A saved comparison for the store's present inputs in which each compound has the given status of the found rule."""
    from reactionnmr.screening_workflow import capture_screen_inputs
    store.put("spectral-screen", {"id": "screen", "input_hash": capture_screen_inputs(store)["key"], "results": [
        {"candidate_id": identifier, "eligible": True, "pattern": {"matched": 2, "total": 2},
         "distinct": {"status": status, "seen": [{"kind": "13C", "position": [20.]}], "near": [], "missing": [], "shares_with_names": []}}
        for identifier, status in statuses.items()]})


def test_without_a_chosen_compound_the_ratios_are_relative_to_the_internal_standard(reaction, monkeypatch):
    """The listed internal standard whenever it can be integrated, found or not (in the 22-reaction study it
    was the unit in 5 of the 16 reactions that had one)."""
    store, controller, ids = reaction
    monkeypatch.setattr("reactionnmr.lcms.nmr_supports", lambda row: True)
    for statuses in ({ids[PRODUCT]: "found", ids[STANDARD]: "found", ids[SUBSTRATE]: "unclear"},
                     {ids[PRODUCT]: "unclear", ids[STANDARD]: "unclear", ids[SUBSTRATE]: "unclear"}):
        found_screen(store, statuses)
        later = tubes.compute(store)["tubes"][1]
        amount = {row["id"]: row["amount"] for row in later["measured"]["rows"]}
        assert later["reference"] == {"id": ids[STANDARD], "by": "internal standard"} and amount[ids[STANDARD]] == pytest.approx(1.)
        assert amount[ids[PRODUCT]] == pytest.approx(.6, rel=.05)


def test_the_unit_is_never_a_solvent_or_a_proposal_and_without_one_there_are_no_amounts(monkeypatch):
    """A plant extract: the found compounds' signals lay on a sunken baseline. The largest compound of the
    scheme is then the unit; a reaction solvent or a structure a consultation or the rules proposed never is (a proposed,
    tentative beta-keto amide was the unit of every amount)."""
    def signal(ppm, hydrogens):
        return {"range_ppm": [ppm - .08, ppm + .08], "hydrogens": hydrogens}
    found = {"id": "found", "signals": [signal(4.0, 2)]}
    other = {"id": "other", "signals": [signal(7.8, 1), signal(7.6, 2)]}
    monkeypatch.setattr(tubes, "_compounds", lambda tube, peaks, chosen: [found, other])
    x, y = spectrum([(7.8, 1.), (7.6, 2.), (4.0, -.5)])
    tube = {"sample_id": "s", "name": "Extract", "start": False, "windows": [], "proton": {"id": "p", "name": "1H"}}
    result = tubes.measure_tube(tube, x, y, {}, found=("found",))   # "other" is a proposal
    assert result["measured"] is None and result["reference"] is None
    assert "so this tube has no amounts" in " ".join(result["warnings"])
    result = tubes.measure_tube(tube, x, y, {}, found=("found",), scheme=("other",))
    assert result["reference"] == {"id": "other", "by": "largest scheme compound"} and result["measured"]["rows"][0]["amount"] is None
    assert tubes.measure_tube(tube, x, y, {}, found=("found", "other"), medium=("other",))["measured"] is None   # never the solvent
    y = spectrum([(7.8, 1.), (7.6, 2.), (4.0, .5)])[1]   # with a signal to integrate, the found compound is set to 1
    assert tubes.measure_tube(tube, x, y, {}, found=("found",))["reference"] == {"id": "found", "by": "largest found compound"}
    assert tubes.measure_tube(tube, x, y, {}, found=("found",), standards=("other",))["reference"] == {"id": "other", "by": "internal standard"}


def test_a_listed_internal_standard_is_offered_as_the_compound_to_set_to_1(tmp_path):
    """One tube, so nothing can be learned from how signals move: a listed known standard with a signal of its own is offered."""
    with Store(tmp_path / "one.rnmr") as store:
        controller = AnalysisController(store)
        ids = {}
        for smiles in (PRODUCT, STANDARD):
            candidate = controller.add_structure(smiles, smiles)
            ids[smiles] = candidate["id"]
            store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"],
                "status": "completed", "provider": "test", "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": [
                    {"shift_ppm": ppm, "weight": count, "uncertainty_ppm": .1, "atom_ids": [f"{parent}:h"]} for ppm, count, parent in SHIFTS[smiles]]}}})
        x, y = spectrum([(3.78, 9.), (6.10, 3.), (1.50, 1.8), (4.90, .6)])
        controller.add_experiment({"kind": "1H", "name": "1H", "solvent": "CDCl3", "data": y,
                                   "axes": [{"isotope": "1H", "values": x, "reference_convention": "TMS"}]})
        result = tubes.compute(store)
        assert result["standard_id"] is None and result["suggested_standard_id"] == ids[STANDARD]   # offered, not set


def test_groups_count_rings_acetyls_chains_and_fluorine():
    from reactionnmr.tubes import groups
    assert groups("CC(=O)Nc1ccc(cc1)[N+](=O)[O-]") == {"aryl": 1, "acetyl": 1}      # 4-nitroacetanilide
    assert groups("CC(O)=O") == {"acetyl": 1} and groups("c1ccncc1") == {}           # acetic acid; pyridine is no aryl here
    assert groups("OCCCc1ccccc1") == {"aryl": 1, "alkyl chain": 1}                   # 3-phenylpropanol: one chain, not two
    assert groups("FC(F)(F)c1ccccc1") == {"aryl": 1, "fluorine": 3}


def test_the_balance_per_group_says_what_is_not_in_solution_and_flags_more_than_was_put_in():
    from reactionnmr.tubes import group_balance
    substrate = "CC(=O)Nc1ccc(cc1)[N+](=O)[O-]"
    tube = {substrate: .20, "[O-][N+](=O)c1ccc(cc1)[N+]#N": .30, "CC(O)=O": .80}   # a diazotization at 30 min, made up
    lines = {line["group"]: line for line in group_balance([substrate], tube, {substrate: 1.03}, "the before tube")}
    assert lines["aryl"]["flag"] == "short" and abs(lines["aryl"]["share"] - .50 / 1.03) < 1e-9
    assert lines["aryl"]["sentence"] == ("Aryl groups: 0.50 per standard in solution against 1.03 in the before tube (49 %); "
                                         "the rest is not in solution or not found.")
    assert lines["acetyl"]["flag"] is None                                   # acetic acid closes the acetyl balance
    over = group_balance(["C=Cc1ccccc1"], {"C=Cc1ccccc1": 1.59}, {"C=Cc1ccccc1": 1.0}, "the loading in the conditions")
    assert over[0]["flag"] == "over" and "159 %" in over[0]["sentence"]   # styrene 159 % of the stated loading
    misread = group_balance([substrate], {substrate: .05, "CC(=O)Nc1ccccc1[N+](=O)[O-]": 14.7}, {substrate: 1.03},
                            "the before tube", {"CC(=O)Nc1ccccc1[N+](=O)[O-]": "2-nitroacetanilide"})
    assert misread[0]["sentence"].endswith("more than was put in. 2-nitroacetanilide alone gives 14.70; its amount, the "
                                           "stated amount or the reference is in doubt.")


def test_the_balance_takes_the_named_internal_standard_without_setting_it_for_the_amounts(reaction):
    """A batch run names the standard (scheme or conditions) but never sets it to 1 for the amounts shown: the
    balance must still be measured against it."""
    from reactionnmr.reaction_candidates import choose_standard
    store, controller, ids = reaction
    store.put("reaction", {"reactants": [SUBSTRATE], "reagents": [STANDARD], "products": [PRODUCT], "solvent": "THF"})
    assert tubes.balance(store) == []                                   # no standard named, none chosen
    choose_standard(controller, "1,3,5-Trimethoxybenzene")
    found = tubes.balance(store)
    assert tubes.compute(store)["standard_id"] is None                  # the amounts shown are untouched
    assert [(line["name"], line["basis"]) for line in found] == [("Reaction mixture", "the before tube (Before the reagent)")]
    aryl = next(group for group in found[0]["groups"] if group["group"] == "aryl")
    assert aryl["in_solution"] == pytest.approx(.85, abs=.02) and aryl["reference"] == pytest.approx(1., abs=.02)   # .25 + .60
    tubes.name_tube(controller, "t0", start=False)                      # a bundle's "before reaction (starting material)"
    tubes.describe(controller, "t0", role="starting material")
    assert [line["basis"] for line in tubes.balance(store)] == ["the before tube (Before the reagent)"]


def test_a_balance_the_fit_and_the_signals_give_different_verdicts_on_is_in_doubt(reaction, monkeypatch):
    """The product's signals give 0.60 per standard; the 1H mixture fit gives 0.30 (fractions .15 against the
    standard's .50). The signals close the aryl balance (85 %), the fit does not (55 %): in doubt, with both."""
    from reactionnmr import screening_workflow
    from reactionnmr.reaction_candidates import choose_standard
    store, controller, ids = reaction
    store.put("reaction", {"reactants": [SUBSTRATE], "reagents": [STANDARD], "products": [PRODUCT], "solvent": "THF"})
    choose_standard(controller, "1,3,5-Trimethoxybenzene")
    own = controller.analysis["sample_id"]
    fit = {ids[STANDARD]: .5, ids[PRODUCT]: .15, ids[SUBSTRATE]: .125}   # the substrate agrees: .25 by both
    monkeypatch.setattr(screening_workflow, "saved_screen", lambda store, sample_id=None, key=None: {"results": [
        {"candidate_id": key, "mixture_fit": {"fraction": value}} for key, value in fit.items()]} if sample_id == own else None)
    line = tubes.balance(store)[0]
    aryl = next(group for group in line["groups"] if group["group"] == "aryl")
    assert aryl["in_solution"] == pytest.approx(.85, abs=.02) and aryl["flag"] == "in doubt"
    assert "by the signals (85 %), 0.55 by the ¹H fit (55 %)" in aryl["sentence"]
    assert aryl["sentence"].endswith(f"the two disagree for {PRODUCT}, so the balance is in doubt.")
    assert line["fit_disagrees"] == [PRODUCT]


def test_the_standards_mmol_follows_from_the_solvent_ratio_with_the_assumption_written():
    """Vial D of a screen: DMA NCH3 against the standard's hydrogens is 37.5; 0.40 mL DMA is 4.30 mmol, so the
    standard is 0.115 mmol (the analysts: 0.114 mmol "if DMA is 0.40 mL")."""
    from reactionnmr import amounts
    x, y = spectrum([(6.8, 3.), (3.02, 3 * 37.5)])
    flat_x, flat, _ = amounts.baseline(x, y)
    unit = amounts.integral(flat_x, flat, 6.75, 6.85) / 3
    found = tubes._solvent_ratio(None, {"proton": {"solvent": "CDCl3"}}, x, y, {"unit_area": unit},
                                 {"solvents": ["CC(=O)N(C)C"], "conditions": "0.1 mmol of each substrate, DMA 0.4 mL, blue lamp"})
    mmol, basis = found
    assert mmol == pytest.approx(.4 * .937 / 87.12 * 1000 / 37.5, rel=.03)
    assert "assuming 0.4 mL dimethylacetamide as the conditions give it" in basis
    assert tubes._solvent_ratio(None, {"proton": {"solvent": "CDCl3"}}, x, y, {"unit_area": unit},
                                {"solvents": ["CC(=O)N(C)C"], "conditions": "DMA, blue lamp"}) is None   # no volume given


@pytest.mark.parametrize("smiles, written, ppm, hydrogens, density, molar_mass", [
    ("C1CCOC1", "THF", 3.76, 4, .889, 72.11),        # "CH2(2,5)": two CH2 groups
    ("CS(C)=O", "DMSO", 2.62, 6, 1.100, 78.13),      # "CH3": both methyls
    ("CC#N", "MeCN", 2.10, 3, .786, 41.05)])
def test_the_solvent_ratio_counts_every_hydrogen_behind_the_solvents_line(smiles, written, ppm, hydrogens, density, molar_mass):
    from reactionnmr import amounts
    solvent_mmol = .5 * density / molar_mass * 1000
    x, y = spectrum([(6.8, 3.), (ppm, hydrogens * solvent_mmol)])   # the standard: 1.00 mmol, 3 H at 6.8 ppm
    flat_x, flat, _ = amounts.baseline(x, y)
    unit = amounts.integral(flat_x, flat, 6.75, 6.85) / 3
    mmol, _ = tubes._solvent_ratio(None, {"proton": {"solvent": "CDCl3"}}, x, y, {"unit_area": unit},
                                   {"solvents": [smiles], "conditions": f"0.1 mmol of each substrate, {written} 0.5 mL"})
    assert mmol == pytest.approx(1., rel=.03)


def test_one_rule_says_when_a_yield_is_more_than_was_put_in():
    from reactionnmr import composition
    assert tubes.yield_percent(.03, .1) == (pytest.approx(30.), False)
    assert not tubes.yield_percent(.103, .1)[1] and tubes.yield_percent(.11, .1)[1]
    stated = {"mmol": .1, "percent": 100., "inputs": {}, "sentence": "stated"}
    rows = [{"id": "near", "amount": 1.03, "flags": []}, {"id": "over", "amount": 1.1, "flags": []}]
    assert composition._yields(rows, {"by": "internal standard"}, stated, {}) == "stated"
    assert rows[0]["percent"] == pytest.approx(103.) and rows[0]["flags"] == []     # within the margin, as in ``stated``
    assert rows[1]["flags"] == ["110 % of the loading: more than was put in, so the amount or the loading is in doubt"]


def test_amounts_are_stated_in_mmol_and_percent_when_the_conditions_give_the_standard(reaction):
    from reactionnmr.reaction_candidates import choose_standard
    store, controller, ids = reaction
    store.put("reaction", {"reactants": [SUBSTRATE], "reagents": [STANDARD], "products": [PRODUCT], "solvent": "THF",
                           "conditions": "0.1 mmol of each substrate; 1,3,5-trimethoxybenzene (0.05 mmol) internal standard"})
    choose_standard(controller, "1,3,5-Trimethoxybenzene")
    later = next(tube for tube in tubes.compute(store)["tubes"] if not tube["start"])
    assert later["stated"] == {"standard_mmol": .05, "basis": "as the conditions give it", "loading_mmol": .1}
    rows = {row["id"]: row for row in later["measured"]["rows"]}
    assert rows[ids[PRODUCT]]["mmol"] == pytest.approx(.03, rel=.05) and rows[ids[PRODUCT]]["percent"] == pytest.approx(30, rel=.05)


def test_a_group_the_before_tube_gives_no_amount_of_is_said_and_a_fitted_amount_is_named():
    from reactionnmr.tubes import group_balance
    amide, acid = "Cc1ccc(C(N)=O)cc1", "Cc1ccc(C(=O)O)cc1"
    lines = group_balance([amide], {acid: .67}, {"c1ccncc1": 2.3}, "the before tube (before reaction)")
    assert lines[0]["flag"] == "no reference" and lines[0]["sentence"] == (
        "Aryl groups: 0.67 per standard in solution; the before tube (before reaction) gives no amount of the substrate "
        "that holds them (its signals could not be integrated), so there is no balance.")
    fitted = group_balance([amide], {acid: .3, amide: .5}, {amide: 1.0}, "the before tube", {acid: "4-methylbenzoic acid"}, [acid],
                           {acid: .1, amide: .5})   # 80 % by the signals, 60 % by the fit: both short
    assert fitted[0]["flag"] == "short"
    assert fitted[0]["sentence"].endswith("The ¹H fit gives 60 % (it disagrees with the signals of 4-methylbenzoic acid).")


def test_two_portions_found_by_the_screen_design_double_the_loading_the_percents_are_of():
    """A made-up control vial holds two portions of its one starting material: "122 % left" is 61 % of what it holds."""
    from reactionnmr import batch

    class Records:
        def __init__(self, kept):
            self.kept = kept

        def list(self, kind, **match):
            return [record for record in self.kept.get(kind, []) if all(record.get(key) == value for key, value in match.items())]

    tube = {"stated": {"standard_mmol": .1, "loading_mmol": .1},
            "measured": {"rows": [{"id": "s", "mmol": .122, "percent": 122., "flags": ["above 100 % of the limiting substrate (122 %)"]},
                                  {"id": "p", "mmol": .3, "percent": 300., "flags": ["above 100 % of the limiting substrate (300 %)"]}]}}
    store = Records({"reaction": [{"reactants": [SUBSTRATE]}]})
    assert tubes.with_portions(store, [tube]) == [tube]                    # no screen design: as measured
    store.kept[batch.SHARED] = [{"id": batch.SHARED, "portions": {tubes._canonical(SUBSTRATE): 2}}]
    read = tubes.with_portions(store, [tube])[0]
    assert read["stated"] == {"standard_mmol": .1, "loading_mmol": .2, "portions": 2}
    rows = {row["id"]: row for row in read["measured"]["rows"]}
    assert rows["s"]["percent"] == pytest.approx(61.) and rows["s"]["flags"] == []
    assert rows["p"]["flags"] == ["above 100 % of the limiting substrate (150 %)"]   # still above what it holds
    assert tube["measured"]["rows"][0]["percent"] == 122.                 # the measured record is unchanged


def test_a_balance_the_fit_and_signals_dispute_states_no_impossible_percent():
    """Made up: an amide that holds the substrate's ring reads 40 per standard by signals the medium owns, 0.2 by the fit."""
    from reactionnmr.tubes import group_balance
    styrene, amide = "C=Cc1ccccc1", "CN(CCC(C#N)c1ccccc1)C(C)=O"
    lines = group_balance([styrene], {styrene: .5, amide: 40.}, {styrene: 1.}, "the loading in the conditions",
                          {amide: "the amide"}, [amide], {styrene: .5, amide: .2})
    aryl = lines[0]
    assert aryl["flag"] == "in doubt" and aryl["suspect"] is None
    assert aryl["sentence"] == ("Aryl groups: 0.70 per standard in solution by the ¹H fit (70 %) against 1.00 in the loading in "
                                "the conditions; the signals give more than 3 times what was put in, so they are misread for "
                                "the amide and the balance is in doubt.")
    near = group_balance([styrene], {styrene: .5, amide: .9}, {styrene: 1.}, "the loading", {amide: "the amide"}, [amide], {styrene: .5, amide: .2})
    assert "1.40 per standard in solution by the signals (140 %), 0.70 by the ¹H fit (70 %)" in near[0]["sentence"]   # both possible
    over = group_balance([styrene], {styrene: .3, amide: 1.2}, {styrene: 1.}, "the loading", {amide: "the amide"})
    assert over[0]["flag"] == "over" and over[0]["suspect"] == amide and over[0]["alone"] == 1.2


def test_the_compound_an_over_balance_rests_on_carries_the_doubt():
    from reactionnmr import batch

    class Records:
        def list(self, kind, **match):
            kept = {batch.BALANCE: [{"id": "t", "lines": [], "doubt": [{"smiles": tubes._canonical(PRODUCT), "group": "aryl",
                                                                         "alone": 1.58, "held": 2.17, "put": 1.98}]}],
                    "candidate": [{"id": "p", "smiles": PRODUCT}, {"id": "s", "smiles": SUBSTRATE}]}.get(kind, [])
            return [record for record in kept if all(record.get(key) == value for key, value in match.items())]

    tube = {"sample_id": "t", "measured": {"rows": [{"id": "p", "amount": .79, "flags": []}, {"id": "s", "amount": .1, "flags": []}]}}
    rows = {row["id"]: row for row in tubes.with_balance(Records(), [tube])[0]["measured"]["rows"]}
    assert rows["p"]["flags"] == ["above 100 % of what was put in for its aryl groups (2.17 per standard against 1.98), of "
                                  "which it carries 1.58"]
    assert rows["s"]["flags"] == [] and tube["measured"]["rows"][0]["flags"] == []


def test_a_proposal_explains_no_signal_for_the_scheme_check_unless_it_holds_the_absent_materials_atoms(tmp_path, monkeypatch):
    """The made-up crude of the test above, with the products' peaks now explained by a found ester: proposed by the
    consultation it changes nothing (the reagent is still absent and the signal still open); listed by the rules it does."""
    from reactionnmr import consult, knowns
    nitroso, phenylalanine, ester = "CC(=O)N(N=O)CCc1ccccc1", "NC(Cc1ccccc1)C(=O)O", "NC(Cc1ccccc1)C(=O)OCCCc1ccccc1"
    with Store(tmp_path / "proposal.rnmr") as store:
        controller = AnalysisController(store)
        own = controller.analysis["sample_id"]
        for smiles, name, role in ((nitroso, "the nitroso amide", "Starting material"), (phenylalanine, "phenylalanine", "Starting material")):
            controller.add_structure(smiles, name, source="Reaction checklist · " + role)
        added = controller.add_structure(ester, "the ester", source="suggested by the consultation")
        store.put("candidate", dict(added, origin="suggested by the consultation"))
        store.put("reaction", {"reactants": [nitroso, phenylalanine], "reagents": [], "products": [], "solvent": "CH2Cl2"})
        proton = store.put("experiment", {"kind": "1H", "role": "target", "sample_id": own})
        store.put("experiment", {"kind": "HSQC", "role": "target", "sample_id": own})
        listed = [{"id": candidate["id"], "label": f"C{number}", "smiles": candidate["smiles"], "word": word, "role": "starting material"}
                  for number, (candidate, word) in enumerate(zip(store.list("candidate"), ["Tentative", "Found", "Found"]), 1)]
        peaks = [{"ppm": 7.6, "size": 3., "assigned": ["C3"]}, {"ppm": 4.7, "size": 1., "assigned": ["C3"]},
                 {"ppm": 2.7, "size": 1., "assigned": ["C1"]}, {"ppm": 3.6, "size": 1., "assigned": ["C2"]}]
        packet = {"listed": listed, "spectra": [{"experiment_id": proton["id"], "isotopes": ["1H"], "solvent": "CDCl3", "peaks": peaks}]}
        monkeypatch.setattr(consult, "packet", lambda store: packet)
        monkeypatch.setattr(knowns, "explained", lambda store, sample, screen=None: [])
        check = tubes.scheme_check(store)
        assert check["substrates"] == ["the nitroso amide"] and abs(check["open_share"] - 5 / 6) < 1e-9
        store.put("candidate", dict(store.get("candidate", added["id"]), origin="", source="Reaction checklist · Side product"))
        assert tubes.scheme_check(store) is None      # the rules' ester explains the products' peaks


def test_a_level_between_one_and_two_portions_is_said_and_flags_nothing_and_the_chemists_portions_win():
    from reactionnmr import batch

    class Records:
        def __init__(self, kept):
            self.kept = kept

        def list(self, kind, **match):
            return [record for record in self.kept.get(kind, []) if all(record.get(key) == value for key, value in match.items())]

    tube = {"sample_id": "t", "stated": {"standard_mmol": .1, "loading_mmol": .1},
            "measured": {"rows": [{"id": "s", "mmol": .122, "percent": 122., "flags": ["above 100 % of the limiting substrate (122 %)"]}]}}
    level = {tubes._canonical(SUBSTRATE): {"name": "acetophenone", "ratio": 1.6}}
    store = Records({"reaction": [{"reactants": [SUBSTRATE]}], batch.SHARED: [{"id": batch.SHARED, "portions": {}, "levels": level}]})
    read = tubes.with_portions(store, [tube])[0]
    assert read["stated"]["portions_note"] == ("acetophenone is 1.6 times its level in the other acetophenone vials; the vial "
                                               "may hold more than one portion.")
    assert read["measured"]["rows"][0]["flags"] == [] and read["measured"]["rows"][0]["percent"] == 122.
    store.kept["reaction"] = [{"reactants": [SUBSTRATE], "portions": 2}]     # scheme.txt says two: the loading is doubled
    read = tubes.with_portions(store, [tube])[0]
    assert read["stated"]["portions"] == 2 and read["measured"]["rows"][0]["percent"] == pytest.approx(61.)
    assert tubes.portions(store)["by"] == "chemist"


def test_the_residual_line_is_taken_out_and_the_multiplet_under_it_keeps_its_area():
    """A made-up aryl line (area 1) with the residual CHCl3 on it: the fitted residual alone is taken out."""
    from reactionnmr.tubes import _without_residual
    x = np.linspace(7.6, 7.0, 6001)
    half = 1.2 / 2 / 400.   # 1.2 Hz full width at 400 MHz
    aryl = 1. * (.003 / np.pi) / ((x - 7.34) ** 2 + .003 ** 2)
    chcl3 = 3. * (half / np.pi) / ((x - 7.34) ** 2 + half ** 2)
    clean = _without_residual(x, aryl + chcl3, [(7.34, float(chcl3.max()), 1.2)], 400.)
    window = np.abs(x - 7.34) <= .05
    assert abs(np.trapezoid(clean[window][::-1], x[window][::-1]) - np.trapezoid(aryl[window][::-1], x[window][::-1])) < .02
    assert _without_residual(x, aryl, [], 400.) is aryl


def test_a_carried_protio_solvent_is_left_out_where_it_lies_in_the_nmr_solvent():
    """Methanol carried into CDCl3 is at 3.49 ppm (the table of measured shifts); 3.31 is CD3OD's own residual line,
    and a window there hid 3.16-3.46 and left the solvent's signal in."""
    from reactionnmr import tubes
    from reactionnmr.common_impurities import library
    windows = tubes.known_windows("chloroform", {"reaction_solvent": "methanol"})
    assert windows[:2] == [[-.05, .05], [7.21, 7.31]] and len(windows) == 3
    assert windows[2] == pytest.approx([3.49 - tubes.CARRIED_PPM, 3.49 + tubes.CARRIED_PPM])
    assert tubes.known_windows("dimethylsulfoxide", {"reaction_solvent": "acetone"})[2] == pytest.approx([2.09 - .15, 2.09 + .15])
    assert len(tubes.known_windows("chloroform", {"reaction_solvent": "chloroform"})) == 2      # the NMR solvent itself
    acetone = next(compound for compound in library()["compounds"] if compound["name"] == "acetone")
    carbons = {carbon["environment"]: carbon["shifts_ppm"] for carbon in acetone["carbons"]}
    assert all(shift > 200 for shift in carbons["CO"].values()) and all(shift < 35 for shift in carbons["CH3"].values())
