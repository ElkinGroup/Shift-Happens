"""Conditioning of 1D spectra on made-up traces: the medium's lines are fitted and taken away, what is left is picked at
a signal-to-noise floor. No measured spectrum, no answer key."""
import numpy as np
import pytest

from reactionnmr import conditioning, knowns
from reactionnmr.store import Store

MHZ = 400.
NOISE = 1.


def _trace(lines, *, seed=0):
    """A 1H trace at 400 MHz, 0.25 Hz a point, noise 1: ``lines`` = [(ppm, height, half-width in Hz)], Lorentzian."""
    axis = np.arange(0., 11., .25 / MHZ)
    data = np.random.default_rng(seed).normal(0., NOISE, len(axis))
    for ppm, height, half in lines:
        data = data + height / (1 + ((axis - ppm) * MHZ / half) ** 2)
    return axis, data


def _solvent(ppm, height, j=130.):
    """A solvent singlet with its two 13C satellites (0.55 % each at ±J/2)."""
    side = j / 2 / MHZ
    return [(ppm, height, .6), (ppm - side, .0055 * height, .6), (ppm + side, .0055 * height, .6)]


def _medium(ppm):
    return [{"name": "test solvent", "smiles": None, "role": "solvent", "by_size": False,
             "lines": {"1H": [(ppm, "CH3", False)], "13C": []}}]


def _picked(axis, data, medium):
    result = conditioning.condition(axis, data, "1H", MHZ, medium, noise=NOISE)
    scan = conditioning.pick(axis, result, "1H", experiment_id="test")
    return result, scan, [round(peak["ppm"], 2) for peak in scan["peaks"] if not peak.get("subtracted")]


def test_hidden_regions_say_where_the_misfit_leaves_a_higher_floor():
    axis, data = _trace(_solvent(4.0, 1e5))
    result = conditioning.condition(axis, data, "1H", MHZ, _medium(4.0), noise=NOISE)
    around = [(low, high, floor) for low, high, floor in result["hidden"] if low <= 4.0 <= high]
    assert around and around[0][2] > 6 * NOISE    # at the line's top a peak needs more than the noise's floor
    assert all(high - low < .5 for low, high, _ in result["hidden"])   # and only close to it


def test_medium_names_the_schemes_solvents_and_reagents_with_measured_lines(tmp_path):
    with Store(tmp_path / "x.rnmr") as store:
        store.put("reaction", {"reactants": ["c1ccccc1C=C"], "solvents": ["CC(=O)N(C)C"],
                               "reagents": ["CC(=O)[O-].[Na+]", "C1CCC2=NCCCN2CC1"], "products": []})
        found = knowns.medium(store, None, "chloroform")
    names = {item["name"]: item for item in found}
    assert names["dimethylacetamide"]["role"] == "solvent" and not names["dimethylacetamide"]["by_size"]
    assert len(names["dimethylacetamide"]["lines"]["1H"]) == 3
    assert any(item["by_size"] and item["role"] == "reagent" for item in found)   # a base the tables do not hold
    assert any(item["role"] == "nmr solvent" for item in found)                   # the residual CHCl3
    assert not any("Na" in str(item["name"]) for item in found)                   # a salt's ions are the comparison's


def test_a_broad_or_shouldered_solvent_line_marks_the_line_shape_poor():
    clean = conditioning.line_shape(*_trace([(7.26, 5000., .6)]), "CDCl3", MHZ)
    assert clean["on"] == "residual chloroform" and clean["width_hz"] == pytest.approx(1.2, abs=.3) and not clean["poor"]
    broad = conditioning.line_shape(*_trace([(7.26, 5000., 1.8)]), "CDCl3", MHZ)
    assert broad["width_hz"] == pytest.approx(3.6, abs=.4) and broad["poor"]
    shouldered = conditioning.line_shape(*_trace([(7.26, 5000., .6), (7.26 - 1.5 / MHZ, 1500., .6)]), "CDCl3", MHZ)
    assert shouldered["shoulder"] and shouldered["poor"]   # a 1.5 Hz upfield shoulder at 30 % (a crude of the study)
    assert conditioning.line_shape(*_trace([(3.31, 5000., .6)]), "CD3OD", MHZ) is None   # a quintet residual: not read


RESIDUAL_CHCL3 = [{"name": "residual chloroform", "smiles": None, "role": "nmr solvent", "by_size": False,
                   "lines": {"1H": [(7.26, "residual", True)], "13C": []}}]
DMA_RICH = _medium(2.92)   # a protio reaction solvent 1000 times the standard: a mixed medium, where CHCl3 moves


def test_in_a_mixed_medium_the_residual_chloroform_is_its_sharp_line_and_the_multiplet_beside_it_stays():
    # an aryl multiplet (lines 7.5 Hz apart, 4 Hz wide, taller than the residual) and the residual CHCl3 (1.2 Hz wide)
    # 16 Hz below its lowest line, at 7.34, 0.08 ppm from its table shift
    multiplet = [(7.38 + step * 7.5 / MHZ, height, 2.) for step, height in ((-1, 2.5e4), (0, 3e4), (1, 2.5e4))]
    axis, data = _trace(multiplet + [(7.34, 2e4, .6)] + _solvent(2.92, 1e6))
    result = conditioning.condition(axis, data, "1H", MHZ, RESIDUAL_CHCL3 + DMA_RICH, noise=NOISE, standard_height=1e3)
    residual = [line for line in result["subtracted"] if line["owner"] == "residual chloroform"]
    assert len(residual) == 1 and residual[0]["ppm"] == pytest.approx(7.34, abs=.002) and residual[0]["width_hz"] <= conditioning.SHARP_HZ
    for place in (7.38 - 7.5 / MHZ, 7.38):   # the multiplet's lines are all still there
        assert result["residual"][np.abs(axis - place) <= .5 / MHZ].max() == pytest.approx(data[np.abs(axis - place) <= .5 / MHZ].max(), rel=.05)


def test_the_standards_13c_satellites_are_its_own_and_a_real_singlet_there_stays_open():
    # mesitylene's CH3 at 2.26 with its satellites at +-64 Hz (J 128 Hz, 0.55 % each); then a real singlet at the upper
    # one's place, and a small compound line 9 Hz beyond it, which a window wider than its own J would have taken
    standard = [(2.26, 1.3e4, .6), (2.26 - 64 / MHZ, .0055 * 1.3e4, .6), (2.26 + 64 / MHZ, .0055 * 1.3e4, .6)]
    axis, data = _trace(standard)
    result = conditioning.condition(axis, data, "1H", MHZ, [], noise=NOISE, standard_tops=[(2.26, 1.3e4, 128.)])
    scan = conditioning.pick(axis, result, "1H", experiment_id="test")
    owned = sorted(round(peak["ppm"], 3) for peak in scan["peaks"] if peak.get("owner") == "internal standard (13C satellite)")
    assert owned == pytest.approx([2.26 - 64 / MHZ, 2.26 + 64 / MHZ], abs=.002)
    axis, data = _trace(standard + [(2.26 + 73 / MHZ, 60., .6)])
    result = conditioning.condition(axis, data, "1H", MHZ, [], noise=NOISE, standard_tops=[(2.26, 1.3e4, 128.)])
    scan = conditioning.pick(axis, result, "1H", experiment_id="test")
    assert [round(peak["ppm"], 3) for peak in scan["peaks"] if not peak.get("owner") and peak["ppm"] > 2.4] == [round(2.26 + 73 / MHZ, 3)]
    axis, data = _trace(standard[:2] + [(2.26 + 64 / MHZ, 800., .6)])   # 6 % of the standard: a compound, no mirror of its size
    result = conditioning.condition(axis, data, "1H", MHZ, [], noise=NOISE, standard_tops=[(2.26, 1.3e4, 128.)])
    scan = conditioning.pick(axis, result, "1H", experiment_id="test")
    assert not [peak for peak in scan["peaks"] if peak.get("owner") and peak["ppm"] > 2.26]


def test_hydrogens_per_line_come_from_the_structure_and_the_labels():
    assert knowns.line_hydrogens("n-hexane", "CCCCCC", ["CH3", "CH2"]) == [6, 8]
    assert knowns.line_hydrogens("ethyl acetate", "CCOC(C)=O", ["CH3CO", "CH2CH3", "CH2CH3"]) == [3, 2, 3]   # the q, then the t
    assert knowns.line_hydrogens("tetrahydrofuran", "C1CCOC1", ["CH2(2,5)", "CH2(3,4)"]) == [4, 4]
    assert knowns.line_hydrogens("toluene", "Cc1ccccc1", ["CH3", "CH(2,4,6)", "CH(3,5)"]) == [3, 3, 2]
    assert knowns.line_hydrogens("dimethylacetamide", "CC(=O)N(C)C", ["CH3CO", "NCH3", "NCH3"]) == [3, 3, 3]
    assert knowns.line_hydrogens("made-up", "C=CC", ["CHCH2(1)"]) == [None]


def _two_line_solvent(low, high, hydrogens=(6, 8)):
    return [{"name": "test solvent", "smiles": "CCCCCC", "role": "solvent", "by_size": False,
             "lines": {"1H": [(low, "CH3", True, hydrogens[0]), (high, "CH2", True, hydrogens[1])], "13C": []}}]


def _owners(result):
    return sorted(round(line["ppm"], 2) for line in result["subtracted"])


def test_a_medium_line_far_above_its_own_hydrogen_ratio_is_left_to_the_comparison():
    # a made-up two-line solvent, 6 H at 0.88 and 8 H at 1.26, with another compound's line 20 times as tall per hydrogen
    # under its 1.26: only 0.88 is taken; in ratio, both are
    alone = _trace([(0.88, 3000., 1.), (1.26, 4000., 1.)])
    assert _owners(conditioning.condition(*alone, "1H", MHZ, _two_line_solvent(0.88, 1.26), noise=NOISE)) == [0.88, 1.26]
    under = _trace([(0.88, 3000., 1.), (1.26, 8e4, 1.)])
    result = conditioning.condition(*under, "1H", MHZ, _two_line_solvent(0.88, 1.26), noise=NOISE)
    assert _owners(result) == [0.88]
    assert result["residual"][np.abs(under[0] - 1.26) * MHZ <= 1].max() > 7e4


@pytest.mark.parametrize("standard, taken", [(None, []), (100., [2.04, 3.95])])
def test_a_solvent_is_sought_beyond_its_usual_reach_only_in_a_mixed_medium(standard, taken):
    # a made-up solvent listed at 1.85 and 3.76, lines 0.19 ppm off: outside a mixed medium (no standard to set it) it is
    # not looked for that far; in one (its lines 50 times the standard's) it is
    axis, data = _trace([(2.04, 5000., 1.), (3.95, 5000., 1.)] + ([(6.78, standard, 1.)] if standard else []))
    medium = _two_line_solvent(1.85, 3.76, (4, 4))
    result = conditioning.condition(axis, data, "1H", MHZ, medium, noise=NOISE, standard_height=standard)
    assert _owners(result) == taken


def _residual_entry():
    return {"name": "residual chloroform", "smiles": None, "role": "nmr solvent", "by_size": False, "lines": {"1H": [[7.26, "residual"]], "13C": []}}


@pytest.mark.parametrize("solvent_height, mixed", [(3000., True), (300., False)])
def test_without_a_standard_the_residual_solvent_line_scales_the_medium(solvent_height, mixed):
    # a made-up 3 H solvent line against a 1 H residual line of 100: per hydrogen 10 times it or more is a mixed medium
    axis, data = _trace([(1.90, solvent_height, 1.), (7.26, 100., 1.)])
    medium = [{"name": "test solvent", "smiles": "CC#N", "role": "solvent", "by_size": False,
               "lines": {"1H": [[2.10, "CH3", False, 3]], "13C": []}}, _residual_entry()]
    ratio, times = conditioning.medium_share(axis, data, medium, None, MHZ)
    assert (ratio > times) is mixed
    assert _owners(conditioning.condition(axis, data, "1H", MHZ, medium[:1], noise=NOISE)) == []   # no reference: not looked for 0.2 ppm off
    found = _owners(conditioning.condition(axis, data, "1H", MHZ, medium, noise=NOISE))
    assert (1.9 in found) is (mixed and solvent_height >= conditioning.SOLVENT_LEAST_SNR)


def test_without_a_standard_or_a_residual_line_no_mixed_medium_is_assumed():
    axis, data = _trace([(1.90, 3000., 1.)])
    medium = [{"name": "test solvent", "smiles": "CC#N", "role": "solvent", "by_size": False, "lines": {"1H": [[2.10, "CH3", False, 3]], "13C": []}}]
    assert conditioning.medium_share(axis, data, medium, None, MHZ) is None


def test_outside_a_mixed_medium_a_one_line_solvent_takes_the_line_nearest_its_shift():
    # a made-up one-line solvent listed at 2.10, its own line 1500 x the noise at 2.111 and a taller neighbour's singlet
    # at 2.168: the neighbour's is left to the comparison
    axis, data = _trace([(2.111, 1500., .6), (2.168, 2.2e4, .4)])
    medium = [{"name": "test solvent", "smiles": "CC#N", "role": "solvent", "by_size": False, "lines": {"1H": [[2.10, "CH3", False, 3]], "13C": []}}]
    result = conditioning.condition(axis, data, "1H", MHZ, medium, noise=NOISE)
    assert 2.17 not in _owners(result)
    assert result["residual"][np.abs(axis - 2.168) * MHZ <= .5].max() > 2e4


def test_a_conditioned_spectrum_is_saved_once_and_read_back_whole_by_another_process(tmp_path, monkeypatch):
    axis, data = _trace(_solvent(2.10, 1e5) + [(2.05, 40., .6), (7.26, 500., .4)])
    medium = _medium(2.10) + [{"name": "residual chloroform", "role": "nmr solvent", "by_size": False,
                               "lines": {"1H": [(7.26, "CHCl3", True)], "13C": []}}]
    experiment = {"id": "tube", "isotopes": ["1H"], "data_hash": "d" * 64,
                  "axes": [{"isotope": "1H", "values_hash": "a" * 64, "frequency_mhz": MHZ}]}
    given = {"method": conditioning.METHOD, "medium": medium, "standard_lines": [], "standard_j": []}
    with Store(tmp_path / "x.rnmr") as store:
        monkeypatch.setattr(conditioning, "_KEPT", {})
        made = conditioning.condition_spectrum(store, axis, data, experiment, given)
        assert len(store.list(conditioning.CONDITIONED)) == 1 and made["subtracted"] and made["hidden"]
        monkeypatch.setattr(conditioning, "_KEPT", {})   # a new process: nothing in memory
        monkeypatch.setattr(conditioning, "condition", lambda *args, **kwargs: pytest.fail("fitted again"))
        read = conditioning.condition_spectrum(store, axis, data, experiment, given)
    assert list(read) == list(made)
    for name, value in made.items():
        if isinstance(value, np.ndarray):
            assert read[name].dtype == value.dtype and np.array_equal(read[name], value)
        else:
            assert read[name] == value and type(read[name]) is type(value)
    assert all(isinstance(item, tuple) for item in read["hidden"])
    assert [list(line) for line in read["subtracted"]] == [list(line) for line in made["subtracted"]]   # keys in order
