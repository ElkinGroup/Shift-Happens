"""Screen snapshots and sourced references never create scientific evidence."""
import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.screening_workflow import (capture_screen_inputs, compute_screen, expected_sources, pattern_text,
                                             mixture_fit_text)
from reactionnmr.store import Store


@pytest.fixture
def project(tmp_path):
    with Store(tmp_path / "screen-workflow.rnmr") as store:
        controller = AnalysisController(store)
        candidate = controller.add_structure("CC(=O)C", "Test acetone")
        x = np.linspace(10, 0, 4001)
        y = np.exp(-((x - 2.2) / .005) ** 2)
        experiment = controller.add_experiment({"kind": "1H", "name": "Test trace", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": x, "reference_convention": "TMS"}], "data": y})
        prediction = store.put("prediction", {"id": "test-prediction", "candidate_id": candidate["id"],
            "molecule_id": candidate["molecule_id"], "status": "completed", "provider": "Local MagNET",
            "bundle": {"model": "Test-only model", "model_revision": "test-revision", "workflow": "test-only",
                       "accepted_solvent": "chloroform", "resonances": {"1H": [{"shift_ppm": 2.2,
                                      "atom_ids": ["atom-0"], "provider_indices": [0]}]}}})
        yield store, controller, candidate, experiment, prediction


def test_flat_spectrum_and_reference_or_related_traces_cannot_create_presence_evidence(project):
    store, _, _, experiment, _ = project
    experiment["data_hash"] = store.write_array(np.zeros(4001))
    store.put("experiment", experiment)
    revision = store.revision
    original = {kind: store.list(kind) for kind in ("experiment", "candidate")}
    result = compute_screen(store, capture_screen_inputs(store))
    assert not result["scans"][0]["peaks"] and result["results"][0]["screening_score"] == 0
    assert result["results"][0]["label"] == "No detected positive match"
    assert store.revision == revision and original == {kind: store.list(kind) for kind in original}
    for changes in ({"role": "reference"}, {"role": "target", "eligibility": "annotation_only"}):
        store.put("experiment", dict(experiment, **changes))
        captured = capture_screen_inputs(store)
        assert not captured["experiments"]
        assert not compute_screen(store, captured)["results"][0]["eligible"]


def test_real_model_prediction_takes_precedence_over_inspection_reference():
    candidate = {"id": "a"}
    reference = {"id": "ref", "candidate_id": "a", "active": True}
    completed = {"id": "model", "candidate_id": "a", "status": "completed", "provider": "Local MagNET"}
    assert expected_sources([candidate], [completed], [reference])["a"] == completed
    assert expected_sources([candidate], [dict(completed, status="failed")], [reference])["a"]["source_kind"] == "literature-reference"


def test_a_prediction_without_a_solvent_is_used_when_none_in_the_spectrum_s_solvent_exists():
    """nmrshiftdb2 pools references across solvents and names none; such a prediction was dropped, so limonene read
    "not checked" although it was predicted. It is used now, and the comparison warns that the solvent is unqualified."""
    candidate = {"id": "a", "included": True}
    shifts = {"resonances": {"1H": [{"shift_ppm": 1.0, "atom_ids": ["h"]}]}}
    pooled = {"id": "p1", "candidate_id": "a", "status": "completed", "bundle": dict(shifts)}
    spectrum = {"solvent": "CDCl3", "isotopes": ["1H"], "dimension": 1}
    assert expected_sources([candidate], [pooled], [], spectrum)["a"] == pooled
    matched = {"id": "p2", "candidate_id": "a", "status": "completed", "bundle": dict(shifts, solvent="CDCl3")}
    assert expected_sources([candidate], [pooled, matched], [], spectrum)["a"] == matched   # the solvent's own first
    other = {"id": "p3", "candidate_id": "a", "status": "completed", "bundle": dict(shifts, solvent="DMSO-d6")}
    assert expected_sources([candidate], [other], [], spectrum) == {}   # another named solvent is still not used


def carbon_rows(store, candidate, protonated_ppm, other_ppm):
    """Predicted 13C rows for a candidate: one shift for its protonated carbons, another for the rest."""
    from rdkit import Chem
    molecule = store.get("molecule", candidate["molecule_id"])
    mol = Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    return [{"shift_ppm": protonated_ppm if atom.GetTotalNumHs(includeNeighbors=True) else other_ppm, "atom_ids": [atom_id]}
            for atom, atom_id in zip(mol.GetAtoms(), molecule["atom_ids"]) if atom.GetAtomicNum() == 6]


def test_a_carbon_spectrum_of_the_sample_caps_a_candidate_whose_carbons_are_missing(project):
    store, controller, candidate, _, prediction = project
    prediction["bundle"]["resonances"]["13C"] = carbon_rows(store, candidate, 30.6, 206.0)
    store.put("prediction", prediction)
    other = controller.add_structure("CSC", "Dimethyl sulfide")   # the same single proton signal, a different carbon
    store.put("prediction", {"id": "other-prediction", "candidate_id": other["id"], "molecule_id": other["molecule_id"],
        "status": "completed", "provider": "Local MagNET",
        "bundle": {"model": "Test-only model", "model_revision": "test-revision", "workflow": "test-only",
                   "accepted_solvent": "chloroform", "resonances": {
                       "1H": [{"shift_ppm": 2.2, "atom_ids": ["atom-0"], "provider_indices": [0]}],
                       "13C": carbon_rows(store, other, 60.0, 0.)}}})
    before = compute_screen(store, capture_screen_inputs(store))
    assert {row["mixture_fit"]["call"] for row in before["results"]} == {"undetermined"}   # protons alone cannot tell
    assert "HSQC or ¹³C" in mixture_fit_text(before["results"][0])[1]
    x = np.linspace(220, -10, 23001)
    carbon = sum(height * np.exp(-((x - ppm) / .02) ** 2) for ppm, height in ((30.8, 1.), (206.7, .5), (77.16, 2.)))
    controller.add_experiment({"kind": "13C", "name": "Test carbon", "solvent": "CDCl3",
        "axes": [{"isotope": "13C", "values": x, "reference_convention": "TMS"}], "data": carbon})
    result = compute_screen(store, capture_screen_inputs(store))
    rows = {row["candidate_id"]: row for row in result["results"]}
    assert result["mixture_fit"]["carbon"]["peaks"] == 2   # the solvent's own signal at 77.16 ppm is left out
    assert rows[candidate["id"]]["mixture_fit"]["call"] == "present"
    assert rows[candidate["id"]]["mixture_fit"]["carbon"]["found"] == 1   # the two methyl carbons are one signal
    assert rows[other["id"]]["mixture_fit"]["call"] == "absent"
    assert rows[other["id"]]["mixture_fit"]["carbon"] == {"required": 1, "found": 0, "missing": [60.0], "capped": True}
    sentence = mixture_fit_text(rows[other["id"]])[1]
    assert "0 of 1 protonated carbon signals found; none near 60.0 ppm" in sentence and "capped" in sentence
    assert "all 1 protonated carbon signals found" in mixture_fit_text(rows[candidate["id"]])[1]
    # The carbon pattern also sets the order: acetone's carbon is 0.2 ppm from a peak, dimethyl sulfide's has none.
    assert result["pattern"]["kind"] == "13C" and result["pattern"]["candidates"] == 2
    assert [rows[c["id"]]["screening_rank"] for c in (candidate, other)] == [1, 2]
    assert rows[candidate["id"]]["pattern"]["matched"] == 1 and rows[other["id"]]["pattern"]["missing"] == [[60.0]]
    assert pattern_text(rows[candidate["id"]])[0] == "¹³C 1/1 found · 0.2 ppm off"
    assert "Rank 2 of 2 by ¹³C pattern" in pattern_text(rows[other["id"]])[1] and "None near 60.0 ppm" in pattern_text(rows[other["id"]])[1]
    assert before["pattern"] is None and pattern_text(before["results"][0]) == ("", "")   # protons alone keep the old order


def proton_rows(store, candidate, shifts):
    """Predicted 1H rows for a candidate: one shift for the hydrogens of each listed heavy-atom index."""
    from rdkit import Chem
    molecule = store.get("molecule", candidate["molecule_id"])
    expanded = Chem.AddHs(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))
    return [{"shift_ppm": shifts[atom.GetNeighbors()[0].GetIdx()],
             "atom_ids": [f"{molecule['atom_ids'][atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
            for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() in shifts]


def test_a_cosy_spectrum_ranks_the_candidates_when_the_sample_has_no_hsqc_or_carbon_spectrum(tmp_path):
    with Store(tmp_path / "cosy.rnmr") as store:
        controller = AnalysisController(store)
        candidates = {}
        for smiles, name, shifts in (("CCCl", "Chloroethane", {0: 1.5, 1: 3.5}), ("CCO", "Ethanol", {0: 1.2, 1: 3.7})):
            candidate = controller.add_structure(smiles, name)
            store.put("prediction", {"candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"],
                "status": "completed", "provider": "Synthetic test", "bundle": {"accepted_solvent": "chloroform",
                    "resonances": {"1H": proton_rows(store, candidate, shifts)}}})
            candidates[name] = candidate["id"]
        x = np.linspace(10, 0, 4001)
        controller.add_experiment({"kind": "1H", "name": "Test 1H", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": x, "reference_convention": "TMS"}],
            "data": sum(np.exp(-((x - ppm) / .005) ** 2) for ppm in (1.2, 3.7))})
        assert compute_screen(store, capture_screen_inputs(store))["pattern"] is None   # protons alone: the old order
        h = np.linspace(8, 0, 401)
        hx, hy = np.meshgrid(h, h)
        cosy = controller.add_experiment({"kind": "COSY", "name": "Test COSY", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": h, "reference_convention": "TMS"}] * 2,
            "data": sum(height * np.exp(-((hx - a) / .03) ** 2 - ((hy - b) / .03) ** 2)
                        for a, b, height in ((1.2, 1.2, 1.), (3.7, 3.7, 1.), (3.7, 1.2, .3), (1.2, 3.7, .3)))})
        result = compute_screen(store, capture_screen_inputs(store))
        rows = {row["candidate_id"]: row for row in result["results"]}
        assert result["pattern"]["kind"] == "COSY" and result["pattern"]["experiment_id"] == cosy["id"]
        assert [rows[candidates[name]]["screening_rank"] for name in ("Ethanol", "Chloroethane")] == [1, 2]
        ethanol = rows[candidates["Ethanol"]]
        assert ethanol["patterns"][cosy["id"]]["assignments"] == [[[3.7, 1.2], pytest.approx([3.7, 1.2])]]
        assert pattern_text(ethanol)[0] == "COSY 1/1 found · 0.00 ppm off"
        assert "by COSY pattern" in pattern_text(ethanol)[1]
        assert {entry["kind"]: entry["status"] for entry in ethanol["spectrum_coverage"]} == {"1H": "Used", "COSY": "Used"}


def _judged(compounds, peaks, charged=(), measured=(), ranks=None, families=None):
    """Rows judged together: ``compounds`` maps id to {spectrum: signals}, ``peaks`` maps spectrum to its peaks.

    The compounds named in ``measured`` have every shift from the library: 0.03 / 0.2 ppm wide instead of 0.15 / 1.0.
    """
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _judge

    kinds = {"hsqc": "HSQC", "hmbc": "HMBC", "cosy": "COSY", "c13": "13C"}
    units = {"hsqc": (.15, 1.), "hmbc": (.15, 1.), "cosy": (.15, .15), "c13": (1.,)}
    rows = []
    for identifier, wanted in compounds.items():
        patterns = {}
        for spectrum, signals in wanted.items():
            patterns[spectrum] = dict(pattern_match(signals, peaks[spectrum], units[spectrum]), kind=kinds[spectrum], experiment_id=spectrum)
        rows.append({"candidate_id": identifier, "eligible": True, "patterns": patterns, "pattern": patterns.get("hsqc"),
                     "screening_rank": 1, "comparison_group_size": len(compounds)})
    stored = {identifier: {spectrum: {tuple(float(value) for value in signal) for signal in signals} for spectrum, signals in compounds[identifier].items()}
              for identifier in measured}
    widths = {identifier: {spectrum: {**{signal: (.03, .2) for signal in signals}, "measured": signals} for spectrum, signals in found.items()}
              for identifier, found in stored.items()}
    _judge(rows, {spectrum: {"kind": kinds[spectrum], "units": units[spectrum], "peaks": peaks[spectrum]} for spectrum in peaks},
           {identifier: "the " + identifier for identifier in compounds}, charged, None, widths, ranks=ranks, families=families)
    return {row["candidate_id"]: row for row in rows}


def test_a_signal_has_one_owner_the_better_established_compound():
    # A scheme compound (rank 1) and a consultation's look-alike (rank 3) share three cross-peaks; the scheme compound's
    # fourth signal has no peak, so the look-alike fits better (1,4-dicyanobenzene beside the model's nitriles).
    ring = [(7.80, 132.9), (7.60, 128.0), (7.40, 129.5)]
    peaks = {"hsqc": [list(p) for p in ring]}
    compounds = {"scheme": {"hsqc": ring + [(2.5, 30.)]}, "proposal": {"hsqc": ring}}
    alike = _judged(compounds, peaks)   # without ranks the look-alike takes the peaks and the scheme compound is lost
    assert alike["proposal"]["distinct"]["status"] == "found" and alike["scheme"]["distinct"]["status"] == "not_found"
    rows = _judged(compounds, peaks, ranks={"scheme": 1, "proposal": 3})
    assert rows["scheme"]["distinct"]["status"] == "found" and rows["scheme"]["distinct"]["shares_with"] == []
    # every signal the look-alike could show is the scheme compound's: its alternative, not a rival
    assert rows["proposal"]["distinct"]["status"] == "indistinguishable" and rows["proposal"]["distinct"]["alternative_of"] == "scheme"


def test_resolved_multiplets_of_its_own_in_their_hydrogen_ratio():
    from reactionnmr.screening_workflow import resolved_multiplets

    def match(multiplet, ppm, js, hydrogens):
        return {"multiplet_id": multiplet, "observed_ppm": ppm, "category": "dd" if len(js) == 2 else "d", "measured_couplings_hz": js,
                "atom_ids": list(range(hydrogens))}
    vinyl = [match("m1", 6.70, [17.6, 10.9], 1), match("m2", 5.73, [17.6], 1), match("m3", 5.22, [10.9], 1)]
    integrals = {"m1": 1.0, "m2": 1.05, "m3": .97, "m4": 2.0}
    captured = {"experimental_splitting": {"h": {"bundle": {"multiplets": [{"id": key, "integral": value} for key, value in integrals.items()]}}}}
    styrene = {"candidate_id": "styrene", "splitting_support": {"matches": vinyl}}
    test = resolved_multiplets(styrene, [styrene], captured)
    assert test["passed"] and len(test["multiplets"]) == 3
    rival = {"candidate_id": "other", "splitting_support": {"matches": vinyl[:2]}}   # another compound claims two of them
    assert not resolved_multiplets(styrene, [styrene, rival], captured)["passed"]
    form = dict(rival, candidate_id="form")   # unless it is a form of the same compound
    assert resolved_multiplets(styrene, [styrene, form], dict(captured, families={"styrene": "s", "form": "s"}))["passed"]
    skewed = {"candidate_id": "styrene", "splitting_support": {"matches": [vinyl[0], match("m4", 5.73, [17.6], 1)]}}
    assert not resolved_multiplets(skewed, [skewed], captured)["passed"]   # 1.0 against 2.0 per H: not one compound's
    # the same multiplets measured by Analyze itself (verdict_splitting), matched outside the row's splitting support
    analyzed = {"verdict_splitting": captured["experimental_splitting"]}
    plain = {"candidate_id": "styrene"}
    assert not resolved_multiplets(plain, [plain], analyzed)["passed"]
    assert resolved_multiplets(plain, [plain], analyzed, {"styrene": vinyl})["passed"]
    assert not resolved_multiplets(plain, [plain, {"candidate_id": "other"}], analyzed, {"styrene": vinyl, "other": vinyl[:2]})["passed"]


def test_no_tentative_on_peaks_a_better_established_compound_explains():
    # The solvent (rank 0) is not accepted (two of its four signals have no peak), so its peaks stay free; a proposal
    # (rank 3) whose only free signals lie on them is "indistinguishable" from it, not "unclear" (bibenzyl on DMA's N-CH3).
    solvent = [(2.95, 38.0), (3.02, 35.0), (2.10, 21.5), (9.9, 190.)]
    proposal = [(2.95, 38.0), (7.30, 128.6)]
    ring = [(7.30, 128.6), (7.20, 126.0), (7.10, 125.0)]
    peaks = {"hsqc": [[2.95, 38.0], [3.02, 35.0]] + [list(p) for p in ring]}
    compounds = {"solvent": {"hsqc": solvent}, "styrene": {"hsqc": ring}, "proposal": {"hsqc": proposal}}
    rows = _judged(compounds, peaks, ranks={"solvent": 0, "styrene": 1, "proposal": 3})
    assert rows["styrene"]["distinct"]["status"] == "found"
    assert rows["proposal"]["distinct"]["status"] == "indistinguishable"
    # its peaks are split between the solvent and styrene: no one compound is its leader
    assert rows["proposal"]["distinct"]["shares_with"] == ["solvent", "styrene"] and "alternative_of" not in rows["proposal"]["distinct"]
    rows = _judged(dict(compounds, proposal={"hsqc": [(2.95, 38.0), (7.70, 140.)]}), peaks, ranks={"solvent": 0, "styrene": 1, "proposal": 3})
    assert rows["proposal"]["distinct"]["alternative_of"] == "solvent"   # the solvent explains every peak it has
    # a cross-peak merely near in a COSY, where a missing one says nothing, carries nothing either (biphenyl)
    rows = _judged({"styrene": {"hsqc": ring}, "biphenyl": {"hsqc": ring[:2], "cosy": [(7.6, 7.45)]}},
                   {"hsqc": peaks["hsqc"], "cosy": [[7.35, 7.30]]}, ranks={"styrene": 1, "biphenyl": 3})
    assert rows["biphenyl"]["distinct"]["status"] == "indistinguishable"


def test_one_13c_line_is_not_a_signal_of_its_own_and_an_hsqc_peak_outweighs_a_missing_line():
    # A scheme compound with one own 13C line seen and its HSQC signals missing: not tentative (styrene in a vial without it).
    peaks = {"hsqc": [[7.0, 120.]], "c13": [[136.9]]}
    rows = _judged({"styrene": {"hsqc": [(5.25, 113.7), (5.75, 113.7), (6.70, 136.9)], "c13": [(136.9,), (113.7,)]}}, peaks)
    assert rows["styrene"]["distinct"]["status"] == "not_found"
    two = _judged({"x": {"hsqc": [(5.25, 113.7), (5.75, 113.7), (6.70, 150.)], "c13": [(136.9,), (128.0,)]}},
                  {"hsqc": [[7.0, 120.]], "c13": [[136.9], [128.0]]})
    assert two["x"]["distinct"]["status"] == "found"   # two own lines count, as two own signals always did
    # 3-phenylpropan-1-ol: its CH2-O cross-peak and two others are seen, the 1D line of that carbon is not; the 13C
    # spectrum, far less sensitive, does not overrule the HSQC on the same carbon
    alcohol = {"hsqc": [(3.66, 61.9), (1.88, 34.2), (2.70, 32.1)], "c13": [(61.9,), (34.2,), (32.1,)]}
    rows = _judged({"alcohol": alcohol}, {"hsqc": [[3.66, 61.9], [1.88, 34.2], [2.70, 32.1]], "c13": [[34.2]]})
    assert rows["alcohol"]["distinct"]["status"] == "found"


def test_compounds_are_judged_together_and_a_found_compound_takes_its_peaks():
    from reactionnmr.lcms import nmr_supports
    from reactionnmr.screening_workflow import pattern_text

    ring = [(7.9, 130.), (7.2, 129.), (2.4, 21.6)]   # a p-toluoyl ring: the same three cross-peaks for every compound below
    compounds = {
        "amide": {"hsqc": ring}, "acid": {"hsqc": ring, "hmbc": [(7.9, 168.6)]}, "fluoride": {"hsqc": ring, "hmbc": [(7.9, 157.)]},
        "product": {"hsqc": [(4.1, 60.), (8.3, 125.)]},
        "absent": {"hsqc": [(7.2, 129.2), (5.5, 95.)]},
        # Its own signal at 7.53/132.3 has only the ring's 7.2/129 peak within reach, and the ring compounds take that peak.
        "nitrile": {"hsqc": [(7.53, 132.3), (2.4, 21.6)]},
        # Predicted 2.1 and 2.5 errors from its two peaks, as ions are.
        "cation": {"hsqc": [(8.0, 125.5), (8.7, 139.5)]}}
    peaks = {"hsqc": [list(p) for p in ring] + [[4.1, 60.], [8.3, 125.], [8.02, 127.6], [8.8, 141.9]], "hmbc": [[7.9, 168.6]]}
    rows = _judged(compounds, peaks, charged={"cation"})
    status = {identifier: row["distinct"]["status"] for identifier, row in rows.items()}
    # The acid is told from the amide and the fluoride by its carbonyl; the amide shares everything; a missing HMBC peak does
    # not count against the fluoride; the nitrile's only nearby peak belongs to a found compound; an ion is accepted on
    # peaks up to 3 errors away, because the carbons of ions are predicted about 2 ppm low.
    assert status == {"amide": "indistinguishable", "acid": "found", "fluoride": "indistinguishable", "product": "found",
                      "absent": "not_found", "nitrile": "not_found", "cation": "found"}
    assert _judged(compounds, peaks)["cation"]["distinct"]["status"] == "not_found"   # a neutral compound that far off is ruled out
    assert [nmr_supports(rows[i]) for i in ("amide", "acid", "absent", "cation")] == [None, True, False, True]
    assert rows["acid"]["distinct"]["seen"] == [{"kind": "HMBC", "position": [7.9, 168.6], "peak": [7.9, 168.6]}]
    assert rows["amide"]["distinct"]["shares_with"] == ["acid"] and rows["acid"]["distinct"]["fit"] == {"seen": 3, "signals": 3}
    short, sentence = pattern_text(rows["amide"])
    assert short.endswith("not distinct") and "the acid" in sentence and "cannot tell them apart" in sentence
    assert "Counted as found: 3 of its 3 predicted signals" in pattern_text(rows["acid"])[1] and "HMBC 7.90 / 168.6 ppm" in pattern_text(rows["acid"])[1]
    assert pattern_text(rows["nitrile"])[0].endswith("own signal missing") and "once the compounds found are accounted for" in pattern_text(rows["nitrile"])[1]
    half = dict(compounds, cation={"hsqc": [(8.0, 125.5), (8.7, 139.5), (9.3, 150.), (9.6, 155.)]})   # two of its four signals have no peak
    unclear = _judged(half, peaks, charged={"cation"})["cation"]
    assert unclear["distinct"]["status"] == "unclear" and pattern_text(unclear)[0].endswith("own signal unclear")
    assert "neither counted as found nor ruled out" in pattern_text(unclear)[1]


def test_a_compound_measured_before_is_judged_first_and_only_where_it_was_measured():
    from reactionnmr.screening_workflow import pattern_text

    known = [(7.08, 129.5), (8.24, 124.5), (2.88, 22.9), (4.40, 61.0)]
    # Three of its four measured cross-peaks have a peak within a few hundredths of a ppm; the fourth is not in the map.
    peaks = {"hsqc": [[7.09, 129.55], [8.25, 124.4], [2.88, 22.9], [5.5, 100.]]}
    # The look-alike is predicted, within the error of a prediction, where the known compound's peaks are.
    lookalike = [(7.15, 130.0), (8.20, 124.0), (2.95, 23.5)]
    rows = _judged({"known": {"hsqc": known}, "lookalike": {"hsqc": lookalike}}, peaks, measured={"known"})
    assert rows["known"]["distinct"]["status"] == "found" and rows["known"]["distinct"]["fit"] == {"seen": 3, "signals": 4, "measured": True}
    assert rows["known"]["distinct"]["shares_with"] == []                         # a prediction nearby does not share a measured signal
    assert rows["lookalike"]["distinct"]["status"] == "indistinguishable" and rows["lookalike"]["distinct"]["shares_with"] == ["known"]
    assert sorted(item["peak"] for item in rows["known"]["distinct"]["assigned"]) == [[2.88, 22.9], [7.09, 129.55], [8.25, 124.4]]
    assert "3 of its 4 signals measured in an earlier analysis have a peak at their place" in pattern_text(rows["known"])[1]
    # Judged from predictions alone, the look-alike fits all three peaks, takes them, and the compound that is there is ruled out.
    alone = _judged({"known": {"hsqc": known}, "lookalike": {"hsqc": lookalike}}, peaks)
    assert alone["lookalike"]["distinct"]["status"] == "found" and alone["known"]["distinct"]["status"] == "not_found"

    # Peaks one prediction error away would do for a predicted compound; a measured compound is not there.
    moved = {"hsqc": [[h + .12, c + .8] for h, c in known]}
    assert _judged({"known": {"hsqc": known}}, moved)["known"]["distinct"]["status"] == "found"
    assert _judged({"known": {"hsqc": known}}, moved, measured={"known"})["known"]["distinct"]["status"] == "not_found"
    # Half of its measured signals, and at least two, are enough; fewer are not.
    half = {"hsqc": [[7.08, 129.5], [8.24, 124.5]]}
    assert _judged({"known": {"hsqc": known}}, half, measured={"known"})["known"]["distinct"]["status"] == "found"
    five = known + [(1.2, 14.0)]
    assert _judged({"known": {"hsqc": five}}, half, measured={"known"})["known"]["distinct"]["status"] == "unclear"   # two stray peaks of five
    assert _judged({"known": {"hsqc": five}}, half)["known"]["distinct"]["status"] == "found"   # a predicted compound's two own signals count


def offset_screen(experiment_id, deltas, unclear=1):
    """A saved comparison whose compounds the 1H fit calls present, their matched 1H peaks off by ``deltas``."""
    rows = [{"candidate_id": f"c{index}", "mixture_fit": {"call": "present"},
             "matches": [{"experiment_id": experiment_id, "isotope": "1H", "independent_support": True, "predicted_ppm": 2.,
                          "delta_ppm": delta}]} for index, delta in enumerate(deltas)]
    rows += [{"candidate_id": f"u{index}", "distinct": {"status": "unclear"}} for index in range(unclear)]
    return {"results": rows, "scans": [{"experiment_id": experiment_id}]}


def test_signals_off_by_one_amount_re_reference_the_spectrum_once_and_looking_further_waits_for_the_chemist(project):
    from reactionnmr.processed_spectra import current_processing
    from reactionnmr.screening_workflow import answer_tolerance, common_offsets, re_reference, tolerance_question

    store, _, _, experiment, _ = project
    eid = experiment["id"]
    # scattered, too small or too few: no common offset
    assert common_offsets(offset_screen(eid, [.08, -.07, .09, -.06, .1, -.08, .07])) == {}
    assert common_offsets(offset_screen(eid, [.02, .021, .019, .02, .022, .018])) == {}
    assert common_offsets(offset_screen(eid, [.08, .09, .07, .08, .085])) == {}
    screen = offset_screen(eid, [.08, .09, .07, .08, .085, .075, .11])
    assert common_offsets(screen)[eid]["ppm"] == pytest.approx([.08]) and common_offsets(screen)[eid]["signals"] == 7
    before = capture_screen_inputs(store)["key"]
    said = re_reference(store, screen)
    assert len(said) == 1 and "re-referenced by -0.08 ppm (¹H)" in said[0] and "solvent" not in said[0]
    processing = current_processing(store, eid)
    assert processing["alignment_ppm"] == pytest.approx(-.08) and any("re-referenced" in text for text in processing["warnings"])
    assert np.asarray(store.read_array(processing["axis_hash"])).max() == pytest.approx(10 - .08)
    assert re_reference(store, screen) == []   # moved once: the offset left is not moved again
    # the chemist is asked before anything is looked for further away, and the answer is kept with the experiment
    question = tolerance_question(store, screen)
    assert question["experiment_ids"] == [eid] and "1.5 times further" in question["text"]
    answer_tolerance(store, question["experiment_ids"], True, question["text"])
    after = capture_screen_inputs(store)
    assert after["wider"] == [eid] and after["key"] != before and tolerance_question(store, screen) is None
    assert store.list("wider-tolerance")[0]["question"] == question["text"]
    assert compute_screen(store, after)["scans"][0]["tolerance_ppm"] == pytest.approx(1.5 * after["tolerances"]["1H"])


def test_peaks_the_chemist_added_join_the_comparison_and_follow_a_later_re_referencing(project):
    from reactionnmr.processed_spectra import shift_reference

    store, _, candidate, experiment, _ = project
    eid = experiment["id"]
    before = capture_screen_inputs(store)["key"]
    store.put("picked-peak", {"id": "p1", "experiment_id": eid, "peak": {"ppm": 2.201, "ppm2": None}})   # on the app's peak at 2.2
    store.put("picked-peak", {"id": "p2", "experiment_id": eid, "peak": {"ppm": 5.0, "ppm2": None, "snr": 3.4, "searched": True,
                                                                           "reference_ppm": [0., 0.]}})   # in the baseline: below the noise floor
    captured = capture_screen_inputs(store)
    assert captured["key"] != before and [peak["id"] for peak in captured["chemist_peaks"][eid]] == ["p1", "p2"]
    scan = compute_screen(store, captured)["scans"][0]
    assert [peak.get("by_chemist") for peak in scan["peaks"]] == ["p1", "p2"] and scan["peaks"][1]["searched"]
    assert scan["peaks"][0]["id"].startswith("screen-peak") and scan["peaks"][1]["id"] == "chemist-p2"
    shift_reference(store, eid, [-.08], "test")   # picked on the old scale: it moves with the spectrum
    moved = capture_screen_inputs(store)["chemist_peaks"][eid]
    assert moved[1]["positions"] == pytest.approx([4.92]) and moved[0]["positions"] == pytest.approx([2.201])


def test_a_spectrum_whose_app_peaks_were_cleared_is_compared_by_the_chemists_picks_alone(project):
    from reactionnmr import knowns
    from reactionnmr.screening_workflow import PEAKS_CLEARED

    store, _, _, experiment, _ = project
    eid = experiment["id"]
    store.put("picked-peak", {"id": "p1", "experiment_id": eid, "peak": {"ppm": 5.0, "ppm2": None, "snr": 3.4}})   # in the baseline
    before = capture_screen_inputs(store)
    store.put(PEAKS_CLEARED, {"id": eid, "experiment_id": eid})
    captured = capture_screen_inputs(store)
    assert captured["key"] != before["key"] and [pick["id"] for pick in captured["focus"][eid]] == ["p1"]
    assert [peak["id"] for peak in compute_screen(store, before)["scans"][0]["peaks"]][0].startswith("screen-peak")   # the app's at 2.2
    assert [peak["id"] for peak in compute_screen(store, captured)["scans"][0]["peaks"]] == ["chemist-p1"]
    assert [peak["ppm"] for peak in knowns.conditioned(store, eid)["peaks"]] == [5.0]   # what the Claude modes read too
    store.put("picked-peak", {"id": "p2", "experiment_id": eid, "peak": {"ppm": 2.2, "ppm2": None}})   # on the app's peak: it is kept
    scan = compute_screen(store, capture_screen_inputs(store))["scans"][0]
    assert [peak.get("by_chemist") for peak in scan["peaks"]] == ["p2", "p1"] and scan["peaks"][0]["id"].startswith("screen-peak")
    store.delete(PEAKS_CLEARED, eid)
    assert "focus" not in capture_screen_inputs(store)["consumed_inputs"]


def test_a_cleared_spectrum_keeps_the_multiplets_and_signals_that_hold_a_pick():
    from reactionnmr.screening_workflow import holding_picks

    rows = [{"range_ppm": [7.20, 7.30]}, {"range_ppm": [7.305, 7.31]}, {"range_ppm": [3.0, 3.1]}, {"range_ppm": [1.0, 1.02]}]
    picks = [{"positions": [7.25]}, {"positions": [3.105]}]   # inside the first; 5 ppb past the third
    assert holding_picks(rows, picks) == [rows[0], rows[2]]
    assert holding_picks(rows, [{"positions": [5.0]}]) == []


def deptq_project(tmp_path, program="deptqgpsp", solvent_sign=1.):
    """A DEPTQ with the CDCl3 line (a carbon without hydrogen) of sign ``solvent_sign`` and one line of the other sign
    at 30 ppm; ethane (CH3) and cyclopropane (CH2) are both predicted there."""
    store = Store(tmp_path / f"deptq-{program}-{solvent_sign}.rnmr")
    controller = AnalysisController(store)
    x = np.linspace(220, -10, 23001)
    y = solvent_sign * (np.exp(-((x - 77.16) / .02) ** 2) - .6 * np.exp(-((x - 30.) / .02) ** 2))
    y = y + np.random.default_rng(3).normal(0, 1e-4, x.size)
    controller.add_experiment({"kind": "DEPT", "name": "DEPTQ", "solvent": "CDCl3", "acquisition": {"pulse_program": program},
                               "axes": [{"isotope": "13C", "values": x, "reference_convention": "TMS"}], "data": y})
    ids = {}
    for smiles in ("CC", "C1CC1"):
        candidate = controller.add_structure(smiles, smiles)
        atoms = store.get("molecule", candidate["molecule_id"])["atom_ids"]
        store.put("prediction", {"id": "p-" + smiles, "candidate_id": candidate["id"], "molecule_id": candidate["molecule_id"],
                                 "status": "completed", "provider": "Local MagNET",
                                 "bundle": {"model": "Test-only model", "model_revision": "r", "workflow": "test-only", "accepted_solvent": "chloroform",
                                            "resonances": {"13C": [{"shift_ppm": 30., "atom_ids": [atom]} for atom in atoms
                                                                   if not atom.split(":")[0].startswith("H")][:3]}}})
        ids[smiles] = candidate["id"]
    return store, ids


@pytest.mark.parametrize("solvent_sign", [1., -1.])
def test_a_deptq_counts_as_carbon_evidence_and_its_signs_keep_ch2_from_ch_lines(tmp_path, solvent_sign):
    store, ids = deptq_project(tmp_path, solvent_sign=solvent_sign)
    with store:
        screen = compute_screen(store, capture_screen_inputs(store))
        rows = {row["candidate_id"]: row for row in screen["results"]}
        assert screen["pattern"]["kind"] == "13C" and {peak["sign"] for peak in screen["scans"][0]["peaks"]} == {1, -1}
        assert rows[ids["CC"]]["distinct"]["status"] == "found"   # CH3: the line of the other sign from the solvent's
        assert rows[ids["C1CC1"]]["distinct"]["status"] == "not_found"   # CH2 would point like the solvent
        assert rows[ids["CC"]]["distinct"]["assigned"][0]["position"] == pytest.approx([30.], abs=.01)   # shifts only


def test_a_dept_135_is_not_read_as_carbon_evidence(tmp_path):
    store, ids = deptq_project(tmp_path, program="dept135")
    with store:
        screen = compute_screen(store, capture_screen_inputs(store))
        assert not screen["pattern"] and not any(row.get("distinct") for row in screen["results"])


def test_a_found_compounds_pattern_slid_over_a_crowded_map_finds_the_offset_and_an_unmoved_map_none():
    from reactionnmr.screening_workflow import common_offsets

    rng = np.random.default_rng(5)
    signals = np.column_stack([rng.uniform(.8, 5.5, 10), rng.uniform(15, 80, 10)])
    clutter = np.column_stack([rng.uniform(.8, 5.5, 150), rng.uniform(15, 80, 150)])

    moved = {}

    def screen(move):
        moved["by"] = move + rng.normal(0, [.02, .2], signals.shape)   # a solvent moves each signal by about the same
        peaks = np.vstack([signals + moved["by"], clutter])
        return {"results": [{"candidate_id": "a", "distinct": {"status": "found"},
                             "patterns": {"map": {"kind": "HSQC", "assignments": [(list(s), None) for s in signals[:6]],
                                                  "missing": [list(s) for s in signals[6:]]}}}],
                "scans": [{"experiment_id": "map", "peaks": [{"positions": list(p)} for p in peaks]}]}

    found = common_offsets(screen(np.array([.08, .8])))["map"]
    assert found["ppm"] == pytest.approx(np.median(moved["by"], axis=0), abs=.005) and found["landed"][1] >= 9
    assert common_offsets(screen(np.zeros(2))) == {}


@pytest.mark.parametrize("program", ["deptqgpsp", None])
def test_a_compound_the_hsqc_rules_out_stays_not_found_whatever_a_deptq_shows(program):
    """The HSQC rule-out stands. As on the Swertia M18 fraction: an absent compound's HSQC signals
    have no peak, but DEPTQ lines lie near its carbons; with a plain 13C spectrum the joint rule judges them together."""
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _judge_all

    hsqc = {"absent": [[2.0, 25.0], [3.0, 60.0]], "present": [[1.0, 15.0], [4.0, 70.0]]}
    carbon = {"absent": [[25.0], [60.0]], "present": [[15.0], [70.0]]}
    peaks = {"hsqc": [[1.02, 15.2], [4.01, 70.3]], "c13": [[15.1], [25.4], [60.5], [70.2]]}
    spectra = [(0, {"id": "hsqc"}, "HSQC", peaks["hsqc"], (.15, 1.)),
               (1, {"id": "c13", "kind": "DEPT" if program else "13C", "acquisition": {"pulse_program": program or "zgpg30"}},
                "13C", peaks["c13"], (1.,))]
    rows = [{"candidate_id": name, "eligible": True,
             "patterns": {"hsqc": dict(pattern_match(hsqc[name], peaks["hsqc"], (.15, 1.)), kind="HSQC", experiment_id="hsqc"),
                          "c13": dict(pattern_match(carbon[name], peaks["c13"], (1.,)), kind="13C", experiment_id="c13")}}
            for name in hsqc]
    _judge_all(rows, spectra, {name: name for name in hsqc})
    status = {row["candidate_id"]: row["distinct"]["status"] for row in rows}
    assert status["present"] == "found"
    assert (status["absent"] == "not_found") is bool(program)   # a plain 13C spectrum is still judged with the HSQC
    if program:
        absent = next(row for row in rows if row["candidate_id"] == "absent")["distinct"]
        assert absent["hsqc_rule_out"] and [item["kind"] for item in absent["missing"]] == ["HSQC", "HSQC"]


def test_a_strong_lc_ms_case_is_an_equal_partner_except_among_isomers():
    """Equal partner: a strong LC-MS case (lcms.strong_case) raises an unclear NMR verdict to found,
    gives "Seen by LC-MS" where the NMR spectra are silent, and leaves Not found where an own signal is missing; among
    compounds of one mass only NMR decides."""
    import copy
    from reactionnmr import result_text
    from reactionnmr.screening_workflow import _lcms_partner
    boc, isomer = "CC(C)(C)OC(=O)NCc1ccccc1", "CC(C)(C)OC(=O)NCc1ccccc1".replace("NCc1ccccc1", "Nc1ccc(C)cc1")
    peak = {"retention_time_min": 2.0, "area_fraction": .5, "zone": None, "uv": None, "spectra": {},
            "ions": [{"mz": 208.13, "height": 1e5, "polarity": "+"}],
            "all_ions": [[208.13, 1e5, "MS +", "+"], [152.07, 2e3, "MS +", "+"]], "all_snr": [40., 3.]}

    def judged(status, snr=40., with_isomer=False, fragment=True, seen=True, missing=False, sodium=False):
        rows = [{"candidate_id": "a", "eligible": True, "distinct": {
            "status": status, "seen": [{"kind": "HSQC", "position": [4.3, 44.8]}] if seen else [], "near": [],
            "missing": [{"kind": "HSQC", "position": [4.3, 44.8]}] if missing else [], "shares_with": []}}]
        candidates = [{"id": "a", "name": "Boc benzylamine", "smiles": boc}]
        if with_isomer:
            rows.append({"candidate_id": "b", "distinct": {"status": with_isomer, "seen": [], "near": [{"kind": "HSQC", "position": [2.3, 20.9]}],
                                                           "missing": [], "shares_with": []}})
            candidates.append({"id": "b", "name": "Boc toluidine", "smiles": isomer})
        run = copy.deepcopy(peak)
        run["all_snr"][0] = snr
        if not fragment:
            run["all_ions"], run["all_snr"] = run["all_ions"][:1], run["all_snr"][:1]
        if sodium:   # [M+Na]+ beside [M+H]+: two ions agree on the mass
            run["all_ions"].append([230.11, 4e4, "MS +", "+"])
            run["all_snr"].append(30.)
        _lcms_partner(rows, {"candidates": candidates, "lcms": {"peaks": [run], "observed_mz": [], "tolerance": .3, "polarity": "+"}})
        return rows[0]
    strong = judged("unclear")["distinct"]
    assert strong["status"] == "found" and strong["mass_partner"]["snr"] == 40. and strong["mass_partner"]["fragments"]
    assert judged("unclear", snr=10.)["distinct"]["status"] == "unclear"                     # parent under S/N 25
    assert judged("unclear", fragment=False)["distinct"]["status"] == "unclear"              # no fragment, no isotope pattern
    assert judged("unclear", snr=30., fragment=False)["distinct"]["status"] == "unclear"     # one ion, no clue
    assert judged("unclear", snr=30., fragment=False, sodium=True)["distinct"]["status"] == "found"   # two ions agree
    assert judged("unclear", with_isomer="unclear")["distinct"]["status"] == "unclear"       # an isomer listed: NMR decides
    assert judged("unclear", with_isomer="not_found")["distinct"]["status"] == "unclear"     # even one called not found
    assert judged("not_found")["distinct"]["status"] == "not_found" and "lcms_seen" not in judged("not_found")   # its signal seen elsewhere
    silent = judged("not_found", seen=False)
    assert silent["distinct"]["status"] == "not_found" and result_text.result(silent)[0] == "lcms"
    assert result_text.result(silent)[1].startswith("Seen by LC-MS: its mass at 2.00 min")
    fitted = {"candidate_id": "a", "eligible": True, "mixture_fit": {"call": "present", "low": .2, "high": .4}}   # 1H alone, the fit needs it
    _lcms_partner([fitted], {"candidates": [{"id": "a", "name": "Boc benzylamine", "smiles": boc}],
                             "lcms": {"peaks": [copy.deepcopy(peak)], "observed_mz": [], "tolerance": .3, "polarity": "+"}})
    assert "lcms_seen" not in fitted and result_text.result(fitted)[0] == "tentative"   # NMR speaks for it: the word stays
    against = judged("not_found", seen=False, missing=True)   # the rule's sentence: an own NMR signal is missing
    assert result_text._result(against)[0] == "not_found" and "an NMR signal of its own is missing" in result_text._result(against)[1]
    # tolerant: its mass speaks for it, so it is not excluded; Claude judges it
    assert result_text.result(against)[0] == "tentative" and "its mass is seen in the LC-MS run" in result_text.result(against)[1]
    # "Possibly from fragment": no [M+H]+, its Boc group's fragments [M+H-C4H8]+ and [M+H-C5H8O2]+
    # at S/N 25 or more: its mass is seen as a fragment, the case strong as a parent ion's would be
    lost = dict(copy.deepcopy(peak), ions=[{"mz": 152.07, "height": 6e4, "polarity": "+"}],
                all_ions=[[152.07, 6e4, "MS +", "+"], [108.08, 3e4, "MS +", "+"]], all_snr=[60., 30.])
    quiet = {"candidate_id": "a", "eligible": True, "distinct": {"status": "not_found", "seen": [], "near": [], "missing": [], "shares_with": []}}
    _lcms_partner([quiet], {"candidates": [{"id": "a", "name": "Boc benzylamine", "smiles": boc}],
                            "lcms": {"peaks": [lost], "observed_mz": [], "tolerance": .3, "polarity": "+"}})
    assert result_text.result(quiet)[0] == "lcms" and result_text.result(quiet)[1].startswith(
        "Seen by LC-MS: its mass at 2.00 min, as the fragment [M+H-C4H8]+ (S/N 60), 2 ions agree.")


def test_the_reaction_solvent_leaves_the_denominator_of_the_1h_fit():
    from reactionnmr.screening_workflow import _without_medium

    # A DMA crude: DMA is 94 % of the fitted mixture, styrene 4 %, so styrene was "absent" (under 5 %).
    fit = {"fractions": {"dma": .94, "styrene": .04, "mes": .02}, "low": {"dma": .9, "styrene": .03, "mes": .015},
           "high": {"dma": .95, "styrene": .05, "mes": .03}, "calls": {"dma": "present", "styrene": "absent", "mes": "absent"}}
    out = _without_medium(fit, ["dma"])
    assert out["fractions"]["styrene"] == pytest.approx(.04 / .06) and out["calls"]["styrene"] == "present"
    assert out["calls"]["dma"] == "present" and out["medium_share"] == pytest.approx(.94)


def test_shifts_a_consultation_stated_give_tentative_unless_something_else_backs_them():
    from reactionnmr.screening_workflow import _cap_stated

    def row(**more):
        return {"candidate_id": "x", "distinct": {"status": "found", "seen": [{"kind": "HSQC", "position": [6.87, 46.4]}]}, **more}
    captured = {"sources_by_experiment": {"h": {"x": {"origin": "consultation"}}}}
    rows = [row(), row(lcms_case={"together": 3}), dict(row(), candidate_id="y")]
    rows[2]["distinct"]["status"] = "found"
    _cap_stated(rows, captured)
    assert rows[0]["distinct"]["status"] == "unclear" and rows[0]["distinct"]["stated"]
    assert rows[1]["distinct"]["status"] == "found"   # its mass is seen: the shifts are not all it rests on
    assert rows[2]["distinct"]["status"] == "found"   # predicted shifts: nothing to cap


def test_a_cross_peak_outside_the_map_or_on_a_ridge_band_says_nothing_when_missing():
    # Two of three cross-peaks lie above the map's 1H window (an aldehyde, a formyl); the third is seen.
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _judge

    signals, peaks, units = [[7.8, 130.], [9.9, 191.], [10.1, 160.]], [[7.8, 130.]], (.15, 1.)

    def judged(scan):
        row = {"candidate_id": "x", "patterns": {"h": dict(pattern_match(signals, peaks, units), kind="HSQC", experiment_id="h")}}
        _judge([row], {"h": {"kind": "HSQC", "units": units, "peaks": peaks, "scan": scan}}, {})
        return row["distinct"]
    assert judged(None)["status"] == "unclear"   # one of three: not accepted, the two counted missing
    window = {"ranges_ppm": [[0., 9.5], [0., 200.]], "parameters": {"ridges": []}}
    assert judged(window)["status"] == "found"   # outside the window: one of one
    ridge = {"ranges_ppm": [[0., 12.], [0., 200.]], "parameters": {"ridges": [{"band_ppm": [9.8, 10.2]}]}}
    assert judged(ridge)["status"] == "found"   # on the stretch a dominant line hides


def test_a_run_of_another_sample_gives_the_comparison_no_lcms_run(monkeypatch):
    from reactionnmr import screening_workflow

    monkeypatch.setattr("reactionnmr.headless.run_settings", lambda store, sample_id, settings: {"lcms_peaks": [{"retention_time_min": 1.}]})
    monkeypatch.setattr("reactionnmr.providers.load_settings", lambda store: {})
    monkeypatch.setattr("reactionnmr.headless.run_owner", lambda store, sample_id: {"own": False, "why": "", "identity": {}})
    assert screening_workflow._run_for(object(), "s") is None
    monkeypatch.setattr("reactionnmr.headless.run_owner", lambda store, sample_id: {"own": None, "why": "", "identity": {}})
    assert screening_workflow._run_for(object(), "s")["peaks"]   # nothing to compare: its own


def test_a_known_lc_contaminant_is_told_by_its_mass_and_a_13c_line_under_the_medium_is_silent():
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _contaminant, _judge

    assert _contaminant("CCCCCCCCC=CCCCCCCCC(N)=O") and _contaminant("CCCCNS(=O)(=O)c1ccccc1")   # oleamide, any geometry
    assert not _contaminant("CN(C)C(=O)Cc1ccc(C#N)cc1C#N") and not _contaminant(None)   # M 213 shares the sulfonamide's mass
    signals, peaks = [[130.], [38.0], [21.5]], [[130.]]

    def judged(hidden):
        row = {"candidate_id": "x", "patterns": {"c": dict(pattern_match(signals, peaks, (1.,)), kind="13C", experiment_id="c")}}
        _judge([row], {"c": {"kind": "13C", "units": (1.,), "peaks": peaks, "shifts": 1, "scan": {"hidden_regions": hidden}}}, {})
        return row["distinct"]["status"]
    assert judged([]) == "not_found" and judged([[37., 39., 50.], [20.5, 22.5, 50.]]) == "found"   # its lines under the medium: silent


def test_a_sibling_samples_run_is_recognised_by_the_reaction_code(monkeypatch):
    from reactionnmr import screening_workflow

    class Store:
        def list(self, kind):
            return {"analysis": [{"sample_id": "s"}], "experiment": [
                {"sample_id": "s", "role": "target", "source_name": "XY-1-10-RP1/1"}]}.get(kind, [])
    assert screening_workflow._sibling(Store(), "s", "XY-1-10-NaOHwash") == "XY-1-10-NaOHwash"
    assert screening_workflow._sibling(Store(), "s", "XY-1-12-P1") is None   # another reaction
    assert screening_workflow._sibling(Store(), "s", None) is None


def test_a_compound_takes_its_forms_word_and_stereo_twins_share_one_word():
    from reactionnmr.result_text import result
    from reactionnmr.screening_workflow import _fold_families

    def row(identifier, status, seen=()):
        return {"candidate_id": identifier, "eligible": True, "pattern": {"matched": 1, "total": 1}, "distinct": {
            "status": status, "seen": [{"kind": "HSQC", "position": list(position)} for position in seen], "near": [], "missing": [],
            "shares_with": [], "shares_with_names": []}}
    def predicted(item, *signals):   # predicted HSQC signals (_twins compares them)
        item["patterns"] = {"h": {"kind": "HSQC", "assignments": [(signal, None) for signal in signals], "missing": []}}
        return item
    acid, boroxine = row("acid", "indistinguishable"), row("boroxine", "found", [(8.05, 134.7)])
    trans = predicted(row("trans", "found", [(3.54, 47.8)]), (3.54, 47.8), (7.2, 128.))
    cis = predicted(row("cis", "indistinguishable"), (3.60, 48.0), (7.15, 128.2))
    nerol = predicted(row("nerol", "found", [(4.0, 59.0)]), (1.68, 23.4), (2.05, 32.0))
    geraniol = predicted(row("geraniol", "indistinguishable"), (1.68, 16.3), (2.05, 39.5))   # the predictor separates them
    formula = {"formula": "C16H16", "flat": "flat"}
    captured = {"families": {"acid": "PhB", "boroxine": "PhB", "trans": "t", "cis": "c", "nerol": "n", "geraniol": "g"},
                "forms": ["boroxine"], "formulas": {"trans": formula, "cis": formula, "nerol": formula, "geraniol": formula},
                "candidates": [{"id": key, "name": key, "smiles": "OB(O)c1ccccc1" if key == "acid" else None}
                               for key in ("acid", "boroxine", "trans", "cis", "nerol", "geraniol")]}
    rows = [acid, boroxine, trans, cis, nerol, geraniol]
    _fold_families(rows, captured)
    state, reason = result(acid, {})
    assert state == "found" and reason.startswith("Seen as its form boroxine")   # the acid's row carries its family's word
    state, reason = result(cis, {})   # one of them is there; which, the spectra cannot tell: not Found (an absent geraniol was)
    assert state == "apart" and reason.startswith("cis or trans: one of them is there") and reason.endswith("cannot tell which.")
    assert "family" not in boroxine and "family" not in trans and "family" not in geraniol   # rivals: the data decide
    # a conjugate acid or a Lewis adduct is a compound of its own: the free base keeps its own word, and says so
    for form, smiles in (("pyridinium", "c1cc[nH+]cc1"), ("pyridine-BF3", "F[B-](F)(F)[n+]1ccccc1")):
        base, ion = row("pyridine", "not_found"), row(form, "found", [(8.8, 142.)])
        captured = {"families": {"pyridine": "py", form: "py"}, "forms": [form], "formulas": {},
                    "candidates": [{"id": "pyridine", "name": "pyridine", "smiles": "c1ccncc1"},
                                   {"id": form, "name": form, "smiles": smiles}]}
        _fold_families([base, ion], captured)
        state, reason = result(base, {})
        assert state == "tentative" and reason.endswith(f"Present as its form {form} (Found).")   # its own word: not excluded (tolerant)


def test_a_slide_of_predicted_patterns_moves_a_maps_carbons_but_not_its_protons_when_the_tube_has_a_1d_1h(monkeypatch):
    """The tube's 1D 1H spectrum, referenced on its solvent line, sets the tube's 1H scale; a slide of the found
    compounds' predicted patterns over an HSQC (which carries the predictions' own bias) moves only its 13C axis."""
    from reactionnmr import knowns, processed_spectra, screening_workflow

    moved = {}
    maps = {"hsqc": {"id": "hsqc", "dimension": 2, "kind": "HSQC"}, "alone": {"id": "alone", "dimension": 2, "kind": "HSQC"}}
    store = type("Store", (), {"get": lambda self, kind, eid: maps[eid]})()
    monkeypatch.setattr(knowns, "shifts", lambda store, screen: {})
    monkeypatch.setattr(screening_workflow, "common_offsets", lambda screen: {
        eid: {"ppm": [.07, .5], "signals": 19, "nuclei": ["1H", "13C"]} for eid in maps})
    monkeypatch.setattr(processed_spectra, "current_processing", lambda store, eid: {})
    monkeypatch.setattr(processed_spectra, "tube_offsets", lambda store, experiment: {"1H": -.024} if experiment["id"] == "hsqc" else {})
    monkeypatch.setattr(processed_spectra, "shift_reference", lambda store, eid, ppm, reason: moved.update({eid: ppm}))
    said = screening_workflow.re_reference(store, {})
    assert moved == {"hsqc": [0., -.5], "alone": [-.07, -.5]}
    assert any("-0.50 ppm (¹³C)" in text and "¹H" not in text.split("re-referenced by")[1] for text in said)


def test_a_cross_peak_hidden_by_a_giant_s_tail_or_a_ridge_or_predicted_by_reference_environments_alone_is_silent():
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _judge

    signals = [[2.93, 41.6], [7.20, 129.0], [6.70, 112.8], [2.09, 21.1]]   # an NMe2, two ring CH, a methyl near a ridge
    peaks = [[2.92, 38.0], [7.20, 129.0], [6.70, 112.8]]

    def missing(giant=1000., ridge=(1.86, 1.98), fallback=False):
        row = {"candidate_id": "x", "fallback_only": fallback,
               "patterns": {"h": dict(pattern_match(signals, peaks, (.15, 1.)), kind="HSQC", experiment_id="h")}}
        scan = {"ranges_ppm": [[0., 12.], [-10., 200.]], "parameters": {"floor": 1., "ridges": [{"band_ppm": list(ridge)}]},
                "peaks": [{"positions": [2.92, 38.0], "magnitude": giant}, {"positions": [7.2, 129.0], "magnitude": 5.}]}
        _judge([row], {"h": {"kind": "HSQC", "units": (.15, 1.), "peaks": peaks, "shifts": 2, "scan": scan}}, {})
        return [item["position"] for item in row["distinct"]["missing"]]
    assert missing() == []   # the NMe2 on the F1 tail of a 1000x peak at its 1H shift; the methyl within 0.15 of the ridge
    assert missing(giant=10.) == [[2.93, 41.6]] and missing(ridge=(1.50, 1.70)) == [[2.09, 21.1]]
    from reactionnmr.result_text import result
    state, reason = result({"fallback_only": True, "distinct": {"status": "not_found", "seen": [], "near": [], "missing": [
        {"kind": "HSQC", "position": [2.93, 41.6]}], "shares_with": [], "shares_with_names": []}, "eligible": True}, {})
    assert state == "not_checked" and "reference environments alone" in reason   # a HOSE value's missing peak judges nothing


def test_in_a_tie_a_by_form_does_not_make_a_listed_compound_apart():
    from reactionnmr.multispectral import pattern_match
    from reactionnmr.screening_workflow import _judge

    peaks = [[7.39, 129.5], [2.30, 23.0]]
    nitroso, cation = [[7.39, 129.5], [2.30, 23.0]], [[7.40, 129.4], [2.31, 23.1]]

    def statuses(cation_row):
        rows = [{"candidate_id": "nitroso", "patterns": {"h": dict(pattern_match(nitroso, peaks, (.15, 1.)), kind="HSQC", experiment_id="h")}},
                dict(cation_row, candidate_id="cation",
                     patterns={"h": dict(pattern_match(cation, peaks, (.15, 1.)), kind="HSQC", experiment_id="h")})]
        _judge(rows, {"h": {"kind": "HSQC", "units": (.15, 1.), "peaks": peaks, "shifts": 2, "scan": None}}, {},
               ranks={"nitroso": 1, "cation": 1}, forms=["cation"] if cation_row.get("form") else [])
        return rows[0]["distinct"]["status"]
    assert statuses({"form": True}) == "found"
    assert statuses({}) == "indistinguishable"   # an ordinary listed compound of the same rank still shares the signals


def test_a_compound_drawn_without_its_stereo_is_compared_as_the_isomer_that_fits_best(monkeypatch):
    from reactionnmr import screening_workflow

    monkeypatch.setattr(screening_workflow, "predicted_signals", lambda kind, record, source, parity=False: source["bundle"]["signals"])
    envelope = {"isomers": ["C/C=C/c", r"C/C=C\c"], "results": [{"signals": [[6.45, 120.0], [6.25, 135.0]]},
                                                                {"signals": [[6.60, 129.0], [5.75, 126.0]]}]}
    captured = {"candidates": [{"id": "x", "molecule_id": "m"}], "molecules": {"m": {}},
                "sources_by_experiment": {"h": {"x": {"bundle": {"stereo_envelope": envelope}}}}}
    spectra = [(0, {"id": "h"}, "HSQC", [[6.60, 129.1], [5.76, 126.0]], (.15, 1.))]
    chosen = screening_workflow._best_isomers(captured, spectra, {"x": {"eligible": True}})
    assert chosen["x"]["index"] == 1 and chosen["x"]["smiles"] == r"C/C=C\c"
    from reactionnmr.result_text import result
    _, reason = result({"stereo_isomers": chosen["x"], "eligible": True, "distinct": {"status": "found", "seen": [
        {"kind": "HSQC", "position": [6.6, 129.0]}], "near": [], "missing": [], "shares_with": [], "shares_with_names": []}}, {})
    assert "not decided" not in reason and "these data do not decide it: the coupling between its vinyl protons" in reason
    assert r"C/C=C\c" not in reason   # never named from predicted shifts


def test_one_cosy_cross_peak_of_its_own_gives_no_tentative_when_its_deciding_signals_are_missing():
    rows = _judged({"amide": {"c13": [(31.4,), (46.6,), (47.6,), (49.8,)], "cosy": [(2.81, 2.70)]}},
                   {"c13": [[21.0]], "cosy": [[2.75, 2.62]]}, ranks={"amide": 2})
    assert rows["amide"]["distinct"]["status"] == "not_found"   # every 13C line missing: one COSY peak is not enough
    rows = _judged({"amide": {"c13": [(31.4,), (46.6,)], "cosy": [(2.81, 2.70)]}},
                   {"c13": [[31.5], [46.4]], "cosy": [[2.75, 2.62]]}, ranks={"amide": 2})
    assert rows["amide"]["distinct"]["status"] != "not_found"   # with its deciding signals within reach the COSY counts


def test_a_reaction_solvent_taken_away_as_the_medium_is_found_with_that_reason():
    """Acetonitrile at 4.8e5 times the noise read Not found in a crude: its lines were fitted and removed as the medium
    before the comparison. A reaction solvent with subtracted lines is Found, saying so; another compound is not touched."""
    from reactionnmr import result_text, screening_workflow
    rows = [{"candidate_id": "mecn", "distinct": {"status": "not_found"}}, {"candidate_id": "other", "distinct": {"status": "not_found"}}]
    captured = {"medium": ["mecn"], "experiments": [{"dimension": 1, "solvent": "CDCl3"}],
                "candidates": [{"id": "mecn", "smiles": "CC#N"}, {"id": "other", "smiles": "CCO"}]}
    scans = [{"peaks": [{"ppm": 2.101, "subtracted": True, "owner": "acetonitrile"}, {"ppm": 1.2, "owner": None}]}]
    screening_workflow._medium_taken(rows, captured, scans)
    state, reason = result_text.result(rows[0])
    assert state == "found" and reason.startswith("Taken away as the medium before the comparison: its lines (2.10 ppm)")
    assert "medium_taken" not in rows[1]
