"""Windows from a signal's own multiplet, on synthetic spectra whose composition is known exactly."""
import numpy as np
import pytest

from reactionnmr.amounts import measure
from reactionnmr.overlap import own_window

DD = (6.669, 6.696, 6.713, 6.740)   # a vinyl dd (J 17.6 and 10.9 Hz at 400 MHz), centre 6.7045


def spectrum(lines):
    """Lorentzian lines ``(ppm, area)`` of 0.001 ppm half-width, 0-12 ppm."""
    x = np.linspace(12, 0, 120001)
    y = np.zeros_like(x)
    for ppm, area in lines:
        y = y + area * (.001 / np.pi) / ((x - ppm) ** 2 + .001 ** 2)
    return x, y


STANDARD = {"id": "standard", "signals": [{"range_ppm": [7.75, 7.85], "hydrogens": 1, "observed_ppm": 7.8},
                                          {"range_ppm": [7.55, 7.65], "hydrogens": 2, "observed_ppm": 7.6}]}


def product(low, high, observed):
    return {"id": "product", "signals": [{"range_ppm": [low, high], "hydrogens": 1, "observed_ppm": observed,
                                          "anchors_ppm": [6.7045], "located_by": "HSQC"}]}


def test_a_window_on_another_compounds_taller_line_moves_to_its_anchored_multiplet():
    # the dd and a singlet ten times taller were one peak; the window was narrowed onto the singlet
    x, y = spectrum([(7.8, 1.), (7.6, 2.), (6.785, 3.)] + [(ppm, .15) for ppm in DD])
    singlet = {"id": "singlet", "signals": [{"range_ppm": [6.76, 6.95], "hydrogens": 3, "observed_ppm": 6.785}]}
    rows = {row["id"]: row for row in measure(x, y, [STANDARD, singlet, product(6.749, 6.95, 6.785)], "standard")["rows"]}
    assert rows["product"]["amount"] == pytest.approx(.6, rel=.05)   # the tall singlet's tail adds 3 %
    assert rows["product"]["signals"][0]["by"] == "integral"


def test_a_singlet_keeps_out_a_doublet_beside_it_since_a_multiplet_is_symmetric():
    x, y = spectrum([(7.80, 1.), (7.83, .5), (7.85, .5)])
    order = np.argsort(x)
    x, y = x[order], y[order]
    low, high = own_window(x, y, 7.80, 1e-6)
    assert low == pytest.approx(7.77, abs=.005) and 7.80 < high < 7.83
    assert own_window(x, y, 7.70, 1e-6) is None   # no line near the anchor: the caller keeps its window


def test_a_window_is_left_as_it_was_when_another_compounds_line_is_within_a_coupling_or_the_line_is_broad():
    from reactionnmr.overlap import widened
    x, y = spectrum([(7.80, 1.), (7.83, .5), (7.85, .5)])
    order = np.argsort(x)
    x, y = x[order], y[order]
    assert widened(x, y, 7.79, 7.81, [7.80], 1e-6, others=[7.81]) == ((7.79, 7.81), False)   # overlapping multiplets
    broad = y + 5. * (.03 / np.pi) / ((x - 2.5) ** 2 + .03 ** 2)   # a line 0.06 ppm wide (a salt in fast exchange)
    assert own_window(x, broad, 2.5, 1e-6) is None
