"""Synthetic screening checks use no presence answer keys or native evidence."""

import numpy as np
import pytest

from reactionnmr.spectral_screen import scan_spectrum, screen_candidates


def trace(positions, *, isotope="1H", descending=False, excluded_windows=()):
    axis = np.linspace(0, 11 if isotope == "1H" else 220, 8001)
    # a little noise, as every measured spectrum has: the picker's floor is a signal-to-noise (a noise-free trace makes
    # any local maximum, such as the flank of a negative peak on a slope, infinitely significant)
    data = .4 + .02 * axis + np.random.default_rng(0).normal(0., .01, len(axis))
    for ppm, amplitude in positions:
        data = data + amplitude * np.exp(-((axis - ppm) / (.004 if isotope == "1H" else .04)) ** 2)
    if descending:
        axis, data = axis[::-1], data[::-1]
    scan = scan_spectrum(axis, data, isotope, experiment_id="target", data_hash="original-array-hash",
                         axis_hash="original-axis-hash", excluded_windows=excluded_windows)
    scan["solvent"] = "CDCl3"
    return axis, data, scan


def prediction(candidate, positions, *, isotope="1H", provider="Local MagNET", **bundle_fields):
    return {"id": "prediction-" + candidate, "candidate_id": candidate, "provider": provider, "status": "completed",
            "bundle": {"accepted_solvent": "chloroform", "model": "Test-only model", "model_revision": "pinned",
                       "resonances": {isotope: [{"shift_ppm": ppm, "atom_ids": [f"atom-{i}"],
                                                "provider_indices": [i]} for i, ppm in enumerate(positions)]},
                       **bundle_fields}}


def test_excluded_and_outside_expected_shifts_do_not_penalize_denominator():
    _, _, scan = trace([(2., 10), (7.26, 20)], excluded_windows=[[7.15, 7.35]])
    candidate = {"id": "a"}
    result = screen_candidates([candidate], [prediction("a", [2., 7.26, 12.])], [scan])[0]
    assert result["eligible"] and result["matched_group_count"] == result["total_group_count"] == 1
    assert result["missing_group_count"] == 0 and len(result["omitted"]) == 2
    assert len(scan["excluded_peaks"]) == 1
    assert result["provenance"]["spectra"][0]["excluded_windows"] == [[7.15, 7.35]]


def test_missing_predictions_different_nuclei_or_coverage_are_not_ranked_together():
    _, _, hscan = trace([(2., 10)])
    _, _, cscan = trace([(30., 10)], isotope="13C")
    candidates = [{"id": "a"}, {"id": "b"}, {"id": "unsupported"}, {"id": "excluded", "included": False}]
    rows = screen_candidates(candidates, [prediction("a", [2.]), prediction("b", [30.], isotope="13C"),
                                         prediction("excluded", [2.])], [hscan, cscan])
    assert rows[0]["comparison_group"] != rows[1]["comparison_group"]
    assert rows[0]["comparison_group_size"] == rows[1]["comparison_group_size"] == 1
    assert not rows[2]["eligible"] and rows[2]["screening_score"] is None
    assert not rows[3]["eligible"] and rows[3]["screening_rank"] is None
    assert not screen_candidates([{"id": "a"}], [prediction("a", [2.])], [dict(hscan, eligible=False)])[0]["eligible"]


def test_known_solvent_mismatch_cannot_qualify_comparison_but_aliases_match():
    _, _, scan = trace([(2., 10)])
    source = prediction("a", [2.])
    assert screen_candidates([{"id": "a"}], [source], [scan])[0]["eligible"]
    row = screen_candidates([{"id": "a"}], [source], [dict(scan, solvent="DMSO-d6")])[0]
    assert not row["eligible"] and row["screening_score"] is None and "Solvent mismatch" in row["reason"]


def test_literature_range_matches_without_inventing_atom_ids_or_line_precision():
    _, _, scan = trace([(7.3, 20)])
    p = prediction("reference", [], provider="Published reference")
    p["source_kind"] = "literature-reference"
    p["bundle"]["resonances"]["1H"] = [{"ppm_range": [7.2, 7.4], "source": {"url": "https://example.org/primary-reference"}}]
    row = screen_candidates([{"id": "reference"}], [p], [scan])[0]
    match = row["matches"][0]
    assert row["source_kind"] == "literature-reference" and row["screening_score"] <= 45
    assert match["predicted_ppm"] is None and match["predicted_range_ppm"] == [7.2, 7.4]
    assert match["atom_ids"] == match["provider_indices"] == [] and match["delta_ppm"] == 0
    assert match["sources"][0]["url"].endswith("primary-reference")


@pytest.mark.parametrize("axis,data,isotope", [([0, 1, 1], [0, 1, 0], "1H"),
    ([0, 1, 2], [0, np.nan, 0], "1H"), ([0, 1, 2], [[0, 1, 0]], "1H"),
    ([0, 1, 2], [0, 1, 0], "31P")])
def test_invalid_or_unsupported_traces_do_not_fabricate_screening(axis, data, isotope):
    with pytest.raises(ValueError):
        scan_spectrum(axis, data, isotope)


def transformed(lines=(), seed=0, points=32768, width_hz=8000., broadening_hz=.3, frequency=400.):
    """A spectrum as a spectrometer makes it: noise drawn in the time domain, line-broadened, zero-filled two-fold and
    transformed, which leaves neighboring points of the noise alike. ``lines``: ``(ppm, height, half width in ppm)``
    Lorentzians added to it. Returns the axis in ppm (descending), the spectrum and the noise's true standard
    deviation."""
    rng = np.random.default_rng(seed)
    time = np.arange(points) / width_hz
    decay = (rng.normal(size=points) + 1j * rng.normal(size=points)) * np.exp(-np.pi * broadening_hz * time)
    noise = np.fft.fftshift(np.fft.fft(decay, 2 * points)).real
    axis = np.linspace(width_hz / frequency / 2, -width_hz / frequency / 2, 2 * points) + 5.
    signal = sum((height / (1 + ((axis - ppm) / half) ** 2) for ppm, height, half in lines), np.zeros(2 * points))
    return axis, signal + noise, float(noise.std())


def test_every_reader_of_the_noise_is_right_on_a_broadened_zero_filled_spectrum():
    from reactionnmr import amounts, deconvolution, experimental_splitting, joint_fit, processing
    from reactionnmr.spectral_screen import noise_sd
    from reactionnmr.ui.workbench.nmr_plot import noise_level

    x, y, true = transformed()
    near = pytest.approx(true, rel=.15)
    assert noise_sd(y) == near and processing._noise(y) == near and noise_level(y) == near
    assert noise_level(np.vstack([y, y[::-1]])) == near
    assert joint_fit.integrate_spectrum(x, y)["noise_sigma"] == near
    fit = deconvolution.fit_lines(x, y, 400.)
    assert fit["noise_sigma"] == near and len(fit["lines"]) <= 1

    # amounts: a window that holds noise alone is not located (its top stands near 3 times the noise, under the floor),
    # so the compound's amount is its real signal's
    tall = 400 * true
    x, y, true = transformed([(7.8, tall, .002), (7.6, 2 * tall, .002), (4., tall, .002)])
    compounds = [{"id": "standard", "signals": [{"range_ppm": [7.72, 7.88], "hydrogens": 1}, {"range_ppm": [7.52, 7.68], "hydrogens": 2}]},
                 {"id": "product", "signals": [{"range_ppm": [3.92, 4.08], "hydrogens": 2}, {"range_ppm": [1.92, 2.08], "hydrogens": 3}]}]
    row = amounts.measure(x, y, compounds, "standard")["rows"][1]
    assert not row["signals"][1]["used"] and "not located" in row["signals"][1]["why"]
    assert row["amount"] == pytest.approx(.5, rel=.05)

    # resolved splitting: the weakest line's signal-to-noise is its height over the true noise
    centers = [2. - 3.5 / 400, 2. + 3.5 / 400]
    x, y, true = transformed([(center, 50 * true, .001) for center in centers])
    raw = {"peaks": [{"id": f"line-{i}", "ppm": ppm} for i, ppm in enumerate(centers)],
           "multiplets": [{"id": "doublet", "ppm": 2., "range_ppm": [1.96, 2.04], "category": "d", "couplings_hz": [7.],
                           "peak_ids": ["line-0", "line-1"]}]}
    row = experimental_splitting.qualify_multiplets(raw, x, y, 400.)[0]
    assert row["support_eligible"] and row["minimum_snr"] == pytest.approx(50, rel=.2)


def test_blanked_stretches_do_not_zero_the_noise():
    from reactionnmr.spectral_screen import noise_rows, noise_sd

    _, y, true = transformed()
    blanked = y.copy()
    blanked[:12000], blanked[30000:36000], blanked[-12000:] = 0., 0., 7.   # blanked edges and a suppressed solvent: 46 %
    assert noise_sd(blanked) == pytest.approx(true, rel=.15)
    rows = np.vstack([y[:4096], blanked[10000:14096], np.zeros(4096)])
    assert noise_rows(rows)[:2] == pytest.approx([noise_sd(rows[0]), noise_sd(rows[1])])
    assert noise_rows(rows)[1] == pytest.approx(true, rel=.2) and noise_rows(rows)[2] == 0.
    assert noise_sd(np.zeros(5000)) == 0. and noise_sd([1., 2.]) == 0.
