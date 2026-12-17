"""Lines are fitted to synthetic spectra with known lines; multiplets are read from them without Mnova."""
import threading

import numpy as np
import pytest

from reactionnmr.analysis import AnalysisController
from reactionnmr.comparison import split_lines
from reactionnmr.deconvolution import fit_lines
from reactionnmr.experimental_splitting import BUILT_IN_METHOD, KIND, analyze, current_result, qualify_multiplets
from reactionnmr.multiplets import METHOD, measure, peak_list
from reactionnmr.spectral_screen import scan_spectrum
from reactionnmr.store import Store

FREQUENCY = 500.


def spectrum(lines, noise=.002, seed=0):
    """Lorentzian lines given as (ppm, full width in Hz, height) on a 10 ppm, 65536-point axis."""
    x = np.linspace(10, 0, 65536)
    y = np.random.default_rng(seed).normal(0, noise, len(x))
    for ppm, width, height in lines:
        y = y + height / (1 + ((x - ppm) / (width / FREQUENCY / 2)) ** 2)
    return x, y


def multiplet_lines(ppm, couplings, height=1.):
    return [(where, 1., height * weight) for where, weight in (split_lines(ppm, couplings, FREQUENCY) if couplings else [(ppm, 1.)])]


def test_overlapped_and_broad_lines_are_fitted_with_their_positions_widths_and_areas():
    truth = [(7.260, 1., 1.), (7.2625, 1., .6), (2.000, 1., 3.), (2.002, 1., 3.), (1.25, 6., 1.)]
    x, y = spectrum(truth)
    fit = fit_lines(x, y, FREQUENCY)
    assert fit["residual_fraction"] < .03 and len(fit["lines"]) == len(truth)
    for line, (ppm, width, height) in zip(fit["lines"], sorted(truth)):
        assert line["ppm"] == pytest.approx(ppm, abs=.0002) and line["width_hz"] == pytest.approx(width, rel=.05)
        assert line["height"] == pytest.approx(height, rel=.03)
        assert line["area"] * FREQUENCY == pytest.approx(np.pi / 2 * width * height, rel=.05)
    # The app's peak picking keeps one maximum per 0.008 ppm, so it reports the two lines 1 Hz apart as one peak.
    assert len([peak for peak in scan_spectrum(x, y, "1H")["peaks"] if 1.995 < peak["ppm"] < 2.007]) == 1
    with pytest.raises(ValueError, match="matching finite 1D arrays"):
        fit_lines(x[:10], y[:10])


def test_multiplets_are_measured_with_couplings_and_equal_integrals_for_equal_proton_counts():
    truth = {7.69: [16.], 6.44: [16.], 4.12: [7.1, 7.1, 7.1], 3.50: [10.5, 6.2, 2.1], 2.04: [], 1.26: [7.1, 7.1]}
    x, y = spectrum([line for ppm, js in truth.items() for line in multiplet_lines(ppm, js)])
    raw = measure(x, y, FREQUENCY)
    assert raw["method"] == METHOD and [value["category"] for value in raw["multiplets"]] == ["t", "s", "ddd", "q", "d", "d"]
    for value in raw["multiplets"]:
        expected = truth[round(value["ppm"], 2)]
        assert sorted(value["couplings_hz"]) == pytest.approx(sorted(expected), abs=.1)
        assert value["fitted_area"] == pytest.approx(raw["multiplets"][0]["fitted_area"], rel=.04)
    rows = qualify_multiplets(raw, x, y, FREQUENCY)
    assert sum(row["support_eligible"] for row in rows) == 5   # every pattern but the singlet
    text = peak_list([dict(row, integral=1.) for row in rows], FREQUENCY, "CDCl3")
    assert text.startswith("¹H NMR (500 MHz, CDCl3) δ 7.69 (d, J = 16.0 Hz, 1.00), 6.44 (d, J = 16.0 Hz, 1.00), 4.12 (q, J = 7.1 Hz, 1.00), ")
    assert "3.50 (ddd, J = 10.5, 6.2, 2.1 Hz, 1.00), 2.04 (s, 1.00)" in text


def test_analyze_s_own_measurement_is_kept_apart_from_the_chemist_s_and_made_once(tmp_path):
    from reactionnmr.experimental_splitting import VERDICT_KIND, current_verdict, measure_for_verdict
    x, y = spectrum(multiplet_lines(4.12, [7.1] * 3, height=2.) + multiplet_lines(1.26, [7.1] * 2, height=3.))
    with Store(tmp_path / "project.rnmr") as store:
        experiment = AnalysisController(store).add_experiment({"kind": "1H", "name": "Synthetic ethyl", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": x, "frequency_mhz": FREQUENCY, "reference_convention": "TMS"}], "data": y})
        assert measure_for_verdict(store, [experiment["id"]], threading.Event()) == 1
        assert measure_for_verdict(store, [experiment["id"]], threading.Event()) == 0   # current: not measured again
        # the viewer and the consultation read the chemist's kind, which stays empty
        assert current_result(store, experiment["id"]) is None and not store.list(KIND)
        assert len(store.list(VERDICT_KIND)) == 1 and current_verdict(store, experiment["id"])["bundle"]["resolved_count"] == 2


def test_without_mnova_the_built_in_analysis_measures_splitting_and_writes_the_peak_list(tmp_path, monkeypatch):
    import reactionnmr.experimental_splitting as module
    monkeypatch.setattr(module, "runtime_status", lambda settings=None: {"available": False, "reason": "not installed"})
    x, y = spectrum(multiplet_lines(4.12, [7.1] * 3, height=2.) + multiplet_lines(1.26, [7.1] * 2, height=3.) + multiplet_lines(2.04, [], height=3.))
    with Store(tmp_path / "project.rnmr") as store:
        experiment = AnalysisController(store).add_experiment({"kind": "1H", "name": "Synthetic ethyl acetate", "solvent": "CDCl3",
            "axes": [{"isotope": "1H", "values": x, "frequency_mhz": FREQUENCY, "reference_convention": "TMS"}], "data": y})
        result = analyze(store, experiment["id"], threading.Event())
        assert result == analyze(store, experiment["id"], threading.Event()) == current_result(store, experiment["id"])
        assert len(store.list(KIND)) == 1 and result["method"] == BUILT_IN_METHOD == METHOD
        bundle = result["bundle"]
        assert bundle["resolved_count"] == 2 and [row["category"] for row in bundle["multiplets"]] == ["t", "s", "q"]
        # CH3CO : OCH2 : CH3 of ethyl acetate is 3 : 2 : 3; the fitted areas give it.
        areas = [row["integral"] for row in bundle["multiplets"]]
        assert np.array(areas) / areas[2] * 2 == pytest.approx([3, 3, 2], rel=.04)
        assert "4.12 (q, J = 7.1 Hz, 0.6" in bundle["peak_list"] and "1.26 (t, J = 7.1 Hz, 1.00)" in bundle["peak_list"]
