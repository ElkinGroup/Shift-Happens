
import numpy as np
import pytest

from reactionnmr.joint_fit import (carbon_signals, fit_mixture, integrate_spectrum)


def spectrum(lines, noise=0.002, seed=0):
    """A trace of Lorentzian lines given as (ppm, area)."""
    x = np.arange(0, 10, 0.0005)
    y = sum(area * (0.002 / np.pi) / ((x - ppm) ** 2 + 0.002 ** 2) for ppm, area in lines)
    y = y + np.random.default_rng(seed).normal(0, noise * y.max(), x.shape)
    return integrate_spectrum(x, y)


def compound(identifier, signals, sd=0.15, **extra):
    return {"id": identifier, "groups": [{"ppm": ppm, "sd": sd, "protons": protons} for ppm, protons in signals], **extra}


def test_a_compound_and_its_form_are_called_on_their_summed_share():
    # an amide and its O-bound cation predicted alike: each alone could fall to 0, together they explain the spectrum
    signals = [(2.0, 3), (7.2, 2)]
    measured = spectrum([(ppm, n) for ppm, n in signals])
    fit = fit_mixture([compound("amide", signals), compound("cation", signals)], measured, families=[{"amide", "cation"}])
    assert fit["calls"] == {"amide": "present", "cation": "present"} and fit["family_share"]["amide"][0] > 0.9
    assert fit["low"]["amide"] < 0.05   # its own share alone still trades with its form's
    assert fit["trades_with"]["amide"] == []   # a form is not a rival
    # a look-alike group's summed share, asked for without making the two one compound
    alike = fit_mixture([compound("amide", signals), compound("cation", signals)], measured, share_groups=[{"amide", "cation"}])
    assert alike["calls"]["amide"] == "undetermined" and alike["group_shares"][0][0] > 0.9


def carbons(shifts):
    """Carbon signals of a compound whose listed carbons are all protonated."""
    return carbon_signals([{"shift_ppm": ppm, "atom_ids": [f"atom-{i}"]} for i, ppm in enumerate(shifts)],
                          {f"atom-{i}" for i in range(len(shifts))})


def test_a_carbon_spectrum_caps_a_candidate_whose_carbons_are_missing():
    signals = [(2.0, 3), (7.2, 2)]   # the two candidates have the same proton signals
    measured = spectrum([(ppm, n) for ppm, n in signals])
    candidates = [compound("first", signals, carbons=carbons([21.0, 128.0])),
                  compound("second", signals, carbons=carbons([35.0, 150.0]))]
    peaks = {"ppm": [21.4, 127.5], "height": [100., 90.], "threshold": 1.}
    fit = fit_mixture(candidates, measured, carbon=peaks)
    assert fit["calls"] == {"first": "present", "second": "absent"}
    assert fit["carbon"]["checks"]["second"] == {"required": 2, "found": 0, "missing": [35.0, 150.0], "capped": True}
    assert fit["carbon"]["checks"]["first"]["capped"] is False
    assert fit["carbon"]["visible_fraction"] == pytest.approx(2 * 1 / 90)   # threshold 1 against carbons at least 90 tall, response factor 2
    noisy = fit_mixture(candidates, measured, carbon=dict(peaks, threshold=50.))
    assert set(noisy["calls"].values()) == {"undetermined"}   # a minor compound's carbons would not show: no cap
    assert noisy["carbon"]["checks"]["second"]["capped"] is False


def test_a_measured_compound_is_fitted_first_from_its_own_peaks():
    known = [(2.50, 3), (7.10, 1), (7.55, 1)]
    product = [(2.58, 3), (7.20, 1), (7.95, 1)]
    impostor = [(2.54, 3), (7.15, 1), (7.60, 1)]   # predicted close to the known compound's peaks
    measured = spectrum([(ppm, 0.6 * n) for ppm, n in known] + [(ppm, 0.4 * n) for ppm, n in product])
    candidates = [compound("known", known, sd=0.015, measured=True), compound("product", product), compound("impostor", impostor)]
    fit = fit_mixture(candidates, measured)
    assert fit["calls"]["known"] == "present" and fit["calls"]["product"] == "present"
    assert fit["fractions"]["known"] == pytest.approx(0.6, abs=0.08)
    assert fit["calls"]["impostor"] != "present"
