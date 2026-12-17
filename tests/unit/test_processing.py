"""Baseline/reference transformations are reversible and conservative."""

import numpy as np
import pytest

from reactionnmr.processing import (
    RESIDUAL_1H, align_to_selected_peak, estimate_baseline, normalize_solvent,
    prediction_solvent_status, process_1d, reference_crosspeak,
)


def gaussian(x, center, height=1., width=.003):
    return height * np.exp(-((x - center) / width) ** 2)


def test_unique_resolved_quintet_can_be_referenced_among_nearby_molecular_singlets():
    x = np.linspace(5, 1, 40001)
    center, spacing = 3.324, 2 / 600
    y = sum(gaussian(x, center + number * spacing, height, .00045)
            for number, height in zip(range(-2, 3), [1, 2, 3, 2, 1]))
    y += gaussian(x, 3.27, 6.) + gaussian(x, 3.35, 5.)
    result = process_1d(x, y, "MeOD", metadata={"axes": [{"frequency_mhz": 600}]})
    assert result.alignment_status == "aligned"
    assert result.alignment_ppm == pytest.approx(-.014, abs=.0002)


def test_two_valid_quintets_remain_ambiguous_and_no_shift_is_applied():
    x = np.linspace(5, 1, 40001)
    y = sum(gaussian(x, center + number * (2 / 600), height, .00045)
            for center in [3.28, 3.35]
            for number, height in zip(range(-2, 3), [1, 2, 3, 2, 1]))
    result = process_1d(x, y, "MeOD", metadata={"axes": [{"frequency_mhz": 600}]})
    assert result.alignment_status == "review" and result.alignment_ppm == 0


def test_unresolved_overlapping_chloroform_pattern_is_not_accepted_as_a_singlet():
    x = np.linspace(8, 6, 16001)
    y = gaussian(x, 7.26, 3., .0004) + gaussian(x, 7.266, 2., .0004)
    result = process_1d(x, y, "CDCl3")
    assert result.alignment_status == "review" and result.alignment_ppm == 0
    assert "overlapping" in " ".join(result.warnings)


@pytest.mark.parametrize("solvent, nucleus, status", [
    ("", "1H", "unavailable"), ("D2O", "1H", "review"),
    ("THF-d8", "1H", "unavailable"), ("CDCl3", "13C", "unavailable"),
])
def test_missing_unverified_or_temperature_dependent_reference_cannot_auto_shift(solvent, nucleus, status):
    x = np.linspace(10, 0, 10001)
    result = process_1d(x, gaussian(x, 4.79, 12.), solvent, nucleus)
    assert result.alignment_status == status and result.alignment_ppm == 0
    assert result.requires_review


def test_noise_only_flat_and_inverted_or_broad_spectra_request_review():
    x = np.linspace(10, 0, 24001)
    signals = [np.zeros_like(x), np.random.default_rng(1).normal(0, .001, len(x)),
               -gaussian(x, 7.26, 10.), gaussian(x, 7.26, 10., .05)]
    for y in signals:
        result = process_1d(x, y, "CDCl3")
        assert result.alignment_status == "review"
        assert result.alignment_ppm == 0


def test_manual_reference_preserves_y_and_needs_reviewed_selection():
    x = np.linspace(8, 6, 5001)
    y = gaussian(x, 7.30) - gaussian(x, 7.1, .2)
    with pytest.raises(ValueError, match="reviewed"):
        align_to_selected_peak(x, y, 7.30, "CDCl3")
    result = align_to_selected_peak(x, y, 7.30, "CDCl3", reviewed=True)
    np.testing.assert_array_equal(result.y, y)
    np.testing.assert_allclose(result.x, x - .04)
    assert result.alignment_status == "reviewed" and not result.requires_review
    assert result.provenance["alignment"]["reviewed"]
    with pytest.raises(ValueError, match="acquired"):
        align_to_selected_peak(x, y, 12., "CDCl3", reviewed=True)


@pytest.mark.parametrize("left, right", [
    ("CDCl3", "chloroform"), ("CD₃OD", "methanol"),
    ("MeOD", "methanol"), ("DMSO-d6", "dimethylsulfoxide"),
    ("(CD3)2CO", "acetone"), ("acetone_d6", "acetone"),
])
def test_solvent_aliases_share_keys_without_implying_calibration(left, right):
    assert normalize_solvent(left) == right
    assert prediction_solvent_status({"solvent": right}, left)["status"] == "compatible"


@pytest.mark.parametrize("provider, receipt", [
    ("CSP5", {"csp5": {"solvent_specific": False}}),
    ("NMRNet", {"nmrnet": {"solvent_correction": False}}),
])
def test_uncalibrated_models_disclose_actual_solvent_limit_even_when_metadata_matches(provider, receipt):
    prediction = {"provider": provider, "bundle": {"accepted_solvent": "methanol",
                                                   "raw_response": receipt}}
    same = prediction_solvent_status(prediction, "MeOD")
    different = prediction_solvent_status(prediction, "CDCl3")
    assert same["compatible"] and same["solvent_specific"] is False
    assert any("no solvent-specific" in warning for warning in same["warnings"])
    assert different["status"] == "mismatch" and not different["compatible"]
    assert different["solvent_specific"] is False


def test_prediction_unknown_solvent_never_masquerades_as_correct():
    status = prediction_solvent_status({"bundle": {}}, "CDCl3")
    assert status["status"] == "unknown" and not status["compatible"]
    assert status["warnings"]


def test_input_validation_prevents_invalid_transforms():
    with pytest.raises(ValueError, match="finite"):
        process_1d([1, 2, 3], [1, float("nan"), 2], "CDCl3")
    with pytest.raises(ValueError, match="monotonic"):
        process_1d([1, 3, 2], [1, 2, 3], "CDCl3")
    with pytest.raises(ValueError, match="degree"):
        estimate_baseline([1, 2, 3], [1, 2, 3], degree=9)
    assert RESIDUAL_1H["methanol"] == 3.31


def carbon_spectrum(solvent=(77.16, 3, 32.0), moved=0., extra=(), frequency=100.6, sign=1.):
    """A 13C spectrum holding the solvent's C-D multiplet and analyte singlets, all moved by ``moved`` ppm."""
    x = np.linspace(220, -10, 65536)
    centre, lines, coupling = solvent
    heights = {3: (1, 1, 1), 5: (1, 2, 3, 2, 1), 7: (1, 3, 6, 7, 6, 3, 1)}[lines]
    y = sign * sum(gaussian(x, centre + moved + (line - lines // 2) * coupling / frequency, height, .012)
                   for line, height in enumerate(heights))
    y = y + sum(gaussian(x, ppm + moved, height, .012) for ppm, height in extra)
    return x, y + np.random.default_rng(5).normal(0, .002, len(x))


def test_an_uncalibrated_carbon_spectrum_is_moved_so_the_chloroform_triplet_sits_at_its_literature_shift():
    x, y = carbon_spectrum(moved=.6, extra=[(128.4, 4.), (76.2, 5.), (14.1, 3.)])   # analyte peaks taller than the solvent
    result = process_1d(x, y, "CDCl3", "13C", metadata={"frequency_mhz": 100.6})
    receipt = result.provenance["alignment"]
    assert result.alignment_status == "aligned" and result.alignment_ppm == pytest.approx(-.6, abs=.004)
    assert receipt["observed_ppm"] == pytest.approx(77.76, abs=.004) and receipt["line_count"] == 3
    assert receipt["coupling_hz"] == pytest.approx(32., abs=.5)
    assert receipt["tentative"] and receipt["identity_verified"] is False
    assert result.x[np.argmax(y)] == pytest.approx(76.2, abs=.004)   # the analyte peak is back at its true shift
    reverse = process_1d(x[::-1], y[::-1], "CDCl3", "13C", metadata={"frequency_mhz": 100.6})
    assert reverse.alignment_ppm == pytest.approx(result.alignment_ppm, abs=1e-9)


@pytest.mark.parametrize("spectrum, frequency, reason", [
    (carbon_spectrum(extra=[(77.0, 3.), (76.6, 2.)], sign=0.), 100.6, "No 3-line solvent multiplet"),   # singlets only
    (carbon_spectrum(sign=-1.), 100.6, "No 3-line solvent multiplet"),                                   # inverted, as in APT
    (carbon_spectrum((77.16, 3, 45.0)), 100.6, "No 3-line solvent multiplet"),                           # wrong line spacing
    (carbon_spectrum(extra=[(78.3 + line * 32.0 / 100.6, .8) for line in (-1, 0, 1)]), 100.6, "More than one signal"),
    (carbon_spectrum(moved=.6), None, "observation frequency is unknown"),
])
def test_a_carbon_spectrum_keeps_its_own_scale_when_the_solvent_multiplet_is_not_clear(spectrum, frequency, reason):
    result = process_1d(*spectrum, "CDCl3", "13C", metadata={"frequency_mhz": frequency})
    assert result.alignment_status == "unavailable" and result.alignment_ppm == 0
    assert any(reason in warning and "own referencing is kept" in warning for warning in result.warnings)


def hsqc_map(moved=(0., 0.), residual=1., extra=(), carbon_from=165.):
    """A noisy HSQC with the residual CHCl3 cross-peak and two sample cross-peaks, read ``moved`` ppm off."""
    proton, carbon = np.linspace(10, 0, 1024), np.linspace(carbon_from, 0, 256)
    peaks = [(7.26, 77.36, residual), (5.40, 120.8, 6.), (1.65, 23.6, -9.), *extra]
    data = sum(height * np.exp(-((proton[None, :] - h - moved[0]) / .02) ** 2 - ((carbon[:, None] - c - moved[1]) / .8) ** 2)
               for h, c, height in peaks)
    return proton, carbon, data + np.random.default_rng(7).normal(0, .01, data.shape)


@pytest.mark.parametrize("spectrum, solvent, reason", [
    (hsqc_map(extra=[(7.20, 78.6, .8)]), "CDCl3", "More than one cross-peak"),            # a sample signal in the box
    (hsqc_map(extra=[(7.26, 75.6, .5), (7.26, 79.2, .6)], residual=.5), "CDCl3", "More than one cross-peak"),   # a noise ridge
    (hsqc_map(residual=0.), "CDCl3", "No residual-solvent cross-peak was found"),
    (hsqc_map(carbon_from=60.), "CDCl3", "outside this spectrum"),
    (hsqc_map(), "D2O", "No residual-solvent cross-peak is known"),
])
def test_an_hsqc_keeps_its_own_scale_when_the_residual_cross_peak_is_not_clear(spectrum, solvent, reason):
    found = reference_crosspeak(*spectrum, solvent)
    assert found["status"] == "unavailable" and "offset_ppm" not in found
    assert reason in found["warning"] and "own referencing is kept" in found["warning"]


def test_a_proton_spectrum_is_referenced_on_tms_before_the_residual_solvent_line_and_not_on_a_pair_of_lines_there():
    x = np.linspace(10, -.5, 42001)   # 600 MHz, 0.00025 ppm a point; CHCl3 read 0.024 ppm high (a CH3CN-rich crude), TMS 0.002
    medium = gaussian(x, 7.284, 3., .0015) + gaussian(x, 1.95, 50., .0015) + np.random.default_rng(2).normal(0, .001, len(x))
    tms = process_1d(x, medium + gaussian(x, .002, .2, .0012), "CDCl3", metadata={"frequency_mhz": 600})
    assert tms.alignment_status == "aligned" and tms.alignment_ppm == pytest.approx(-.002, abs=.0002)
    assert tms.provenance["alignment"]["anchor"] == "TMS" and tms.provenance["alignment"]["observed_ppm"] == pytest.approx(.002, abs=.0002)
    pair = process_1d(x, medium + gaussian(x, .002, .2, .0012) + gaussian(x, .015, .15, .0012), "CDCl3", metadata={"frequency_mhz": 600})
    assert "anchor" not in pair.provenance["alignment"] and pair.alignment_ppm == pytest.approx(-.024, abs=.0005)
