"""Amounts are checked on synthetic spectra whose composition is known exactly."""
import numpy as np
import pytest

from reactionnmr.amounts import clean_signals, measure, suggest_standard


def spectrum(lines, slope=0., offset=0.):
    """Lorentzian lines ``(ppm, area)`` of 0.002 ppm half-width on a tilted baseline, 0-12 ppm."""
    x = np.linspace(12, 0, 60001)
    y = offset + slope * x
    for ppm, area in lines:
        y = y + area * (.002 / np.pi) / ((x - ppm) ** 2 + .002 ** 2)
    return x, y


def signal(ppm, hydrogens, half=.08):
    return {"range_ppm": [ppm - half, ppm + half], "hydrogens": hydrogens}


STANDARD = {"id": "standard", "signals": [signal(7.8, 1), signal(7.6, 2)]}
PRODUCT = {"id": "product", "signals": [signal(4.0, 2), signal(1.4, 3)]}


def test_an_overlapped_standard_warns_and_a_standard_without_a_clean_signal_is_refused():
    x, y = spectrum([(7.8, 1.3), (7.6, 2.), (4.0, .8), (1.4, 1.2)])   # something sits under the standard's 7.8 signal
    assert "set to 1" in measure(x, y, [STANDARD, PRODUCT], "standard")["warnings"][0]
    hidden = {"id": "hidden", "signals": [signal(7.8, 1), signal(7.6, 1)]}
    with pytest.raises(ValueError, match="set to 1 has no signal to integrate: another compound has a signal here."):
        measure(x, y, [STANDARD, hidden], "standard")
    unplaced = dict(STANDARD, signals=[dict(item, skip="its HSQC cross-peak is not seen") for item in STANDARD["signals"]])
    with pytest.raises(ValueError, match="no signal to integrate: its HSQC cross-peak is not seen."):   # the reason its signals carry
        measure(x, y, [unplaced, PRODUCT], "standard")


def test_the_standard_suggested_is_the_compound_that_does_not_move_or_change():
    substrate = {"id": "substrate", "signals": [signal(6.8, 2), signal(3.9, 2)]}
    start = measure(*spectrum([(7.8, 1.), (7.6, 2.), (6.8, 2.), (3.9, 2.)]), [STANDARD, substrate])
    moved = {"id": "substrate", "signals": [signal(6.9, 2), signal(4.05, 2)]}
    later = measure(*spectrum([(7.8, 1.), (7.6, 2.), (6.9, .5), (4.05, .5)]), [STANDARD, moved])
    assert suggest_standard(start, later) == "standard"
    assert suggest_standard(start, measure(*spectrum([(7.8, 1.), (7.6, 2.)]), [dict(STANDARD, id="renamed")])) is None


def test_a_window_the_chemist_drew_is_integrated_as_drawn():
    """The app's window for a 3H singlet also holds a neighbouring line;
    the window the chemist drags to the singlet alone is integrated exactly there."""
    x, y = spectrum([(2.0, 3.), (2.25, 1.5), (4.0, 2.)])
    wide = {"id": "standard", "signals": [{"range_ppm": [1.85, 2.45], "hydrogens": 3, "observed_ppm": 2.0}]}
    product = {"id": "product", "signals": [{**signal(4.0, 2), "observed_ppm": 4.0}]}
    amount = lambda result: next(row["amount"] for row in result["rows"] if row["id"] == "product")   # noqa: E731
    assert amount(measure(x, y, [wide, product], "standard")) == pytest.approx(2 / 3, rel=.03)
    drawn = {"id": "standard", "signals": [{**wide["signals"][0], "range_ppm": [1.95, 2.05], "set_by": "chemist"}]}
    result = measure(x, y, [drawn, product], "standard")
    assert amount(result) == pytest.approx(1., rel=.04)
    assert result["rows"][0]["signals"][0]["range_ppm"] == [1.95, 2.05]


def test_aromatic_hydrogens_are_compared_with_the_standards_aromatic_hydrogens():
    """Mesitylene-like standard whose aromatic H read 14 % low (slow relaxation): an aromatic H of the product compared
    with it, an aliphatic one with the standard's methyls, so both give the true 0.5."""
    standard = {"id": "standard", "signals": [{**signal(6.8, 3), "observed_ppm": 6.8}, {**signal(2.3, 9), "observed_ppm": 2.3}]}
    product = {"id": "product", "signals": [{**signal(7.4, 2), "observed_ppm": 7.4}, {**signal(1.2, 3), "observed_ppm": 1.2}]}
    x, y = spectrum([(6.8, 3 * .86), (2.3, 9.), (7.4, 2 * .5 * .86), (1.2, 3 * .5)])
    result = measure(x, y, [standard, product], "standard", by_region=True)
    row = next(row for row in result["rows"] if row["id"] == "product")
    assert row["amount"] == pytest.approx(.5, rel=.03) and row["spread"] < .05
    plain = next(row for row in measure(x, y, [standard, product], "standard")["rows"] if row["id"] == "product")
    assert plain["spread"] > .1   # a reaction compound set to 1 is not split by region: the spread shows the bias
    assert "aromatic hydrogens read 0.86 times its aliphatic ones" in result["warnings"][0]


def test_an_overlapped_window_is_decided_by_the_fit_and_a_disagreeing_signal_is_named_not_averaged():
    product = {"id": "product", "signals": [{**signal(4.0, 2), "observed_ppm": 4.0}, {**signal(1.4, 3), "observed_ppm": 1.4},
                                            {**signal(2.1, 3), "observed_ppm": 2.1}, {**signal(5.5, 1), "observed_ppm": 5.5}]}
    other = {"id": "other", "signals": [{**signal(4.03, 2), "observed_ppm": 4.03}]}
    standard = {"id": "standard", "signals": [{**signal(7.8, 1), "observed_ppm": 7.8}, {**signal(7.6, 2), "observed_ppm": 7.6}]}
    # product 0.4 per standard; 5.5 carries an unlisted impurity (reads 1.0); 4.0 is shared with "other" (0.2)
    x, y = spectrum([(7.8, 1.), (7.6, 2.), (4.0, .8 + .4), (1.4, 1.2), (2.1, 1.2), (5.5, 1.)])
    fit = {"standard": {"fraction": .5, "signals": [{"observed_ppm": 7.8, "area": .1, "protons": 1}, {"observed_ppm": 7.6, "area": .2, "protons": 2}]},
           "product": {"fraction": .2, "signals": [{"observed_ppm": 4.0, "area": .08, "protons": 2}]},
           "other": {"fraction": .1, "signals": [{"observed_ppm": 4.03, "area": .04, "protons": 2}]}}
    rows = {row["id"]: row for row in measure(x, y, [standard, product, other], "standard", fit)["rows"]}
    product_row = rows["product"]
    assert product_row["amount"] == pytest.approx(.4, rel=.03)
    by = {round(s["observed_ppm"], 1): (s["by"], s["used"]) for s in product_row["signals"]}
    assert by[4.0] == ("joint fit", True) and by[5.5][1] is False                 # the fit decides 4.0; 5.5 named, left out
    assert [round(entry["ppm"], 1) for entry in product_row["left_out"]] == [5.5]
    assert product_row["fit_amount"] == pytest.approx(.4) and not product_row["flags"]


def test_two_disagreeing_signals_stay_when_the_fit_agrees_with_neither():
    from reactionnmr.amounts import _combine
    values = [("a", 36.4), ("b", 17.9)]
    assert _combine(values, 4.6) == (values, [])                       # a far-off fit decides nothing
    assert _combine(values, 33.) == ([("a", 36.4)], [("b", 17.9)])     # the fit vouches for one


def test_a_peak_set_aside_because_two_compounds_share_it_is_no_compounds_alone():
    """A screen vial: styrene's vinyl H and the standard's ArH on one peak, which the HSQC shows two carbons under.
    The standard's signal there is set aside; styrene must not then take the whole peak as its own."""
    shared = {**signal(6.77, 3), "skip": "the HSQC shows another compound's carbon at this proton shift", "shared": True}
    standard = {"id": "standard", "signals": [signal(2.25, 9), shared]}
    product = {"id": "product", "signals": [signal(6.77, 1)]}
    assert clean_signals([standard, product])["product"] == []
    plain = {**shared, "shared": False}   # set aside by the chemist: it claims nothing
    assert len(clean_signals([{"id": "standard", "signals": [signal(2.25, 9), plain]}, product])["product"]) == 1


def test_a_standard_whose_two_kinds_differ_beyond_relaxation_is_not_split_by_region():
    standard = {"id": "standard", "signals": [{**signal(6.8, 3), "observed_ppm": 6.8}, {**signal(2.3, 9), "observed_ppm": 2.3}]}
    product = {"id": "product", "signals": [{**signal(7.4, 2), "observed_ppm": 7.4}]}
    x, y = spectrum([(6.8, 3 * .05), (2.3, 9.), (7.4, 2 * .5)])          # its ArH read 0.05 of its CH3: misread
    result = measure(x, y, [standard, product], "standard", by_region=True)
    assert result["units"] == {} and "more than relaxation explains" in result["warnings"][0]


def test_a_window_that_reaches_a_line_the_medium_owns_is_not_integrated_but_by_its_owner():
    """A solvent line conditioning took away (so no listed compound holds it) sits inside the product's 4.0 window."""
    x, y = spectrum([(7.8, 1.), (7.6, 2.), (4.0, .8), (4.05, 300.), (1.4, 1.2)])
    plain = {row["id"]: row for row in measure(x, y, [STANDARD, PRODUCT], "standard")["rows"]}
    assert plain["product"]["signals"][0]["per_hydrogen"] > 100        # the solvent counted as the product
    owned = [(4.04, 4.06, None, "the solvent")]
    row = {row["id"]: row for row in measure(x, y, [STANDARD, PRODUCT], "standard", owned=owned)["rows"]}["product"]
    assert not row["signals"][0]["used"] and row["signals"][0]["why"] == "a line of the solvent (the medium) is in its window"
    assert row["amount"] == pytest.approx(.4, abs=.02)                  # by its 1.4 signal alone
    own = {row["id"]: row for row in measure(x, y, [STANDARD, PRODUCT], "standard", owned=[(4.04, 4.06, "product", "it")])["rows"]}
    assert own["product"]["signals"][0]["per_hydrogen"] > 100 and "medium" not in str(own["product"]["signals"][0]["why"])   # the owner integrates its own line


def test_a_listed_residues_window_costs_no_other_compound_its_signal():
    """Acetic acid's methyl window over a base's multiplet: the base keeps its clean signal, the residue does not."""
    from reactionnmr.amounts import clean_signals
    base = {"id": "base", "signals": [{"range_ppm": [1.85, 1.98], "hydrogens": 2}]}
    acid = {"id": "acid", "yields": True, "signals": [{"range_ppm": [1.90, 1.99], "hydrogens": 3}]}
    clean = clean_signals([base, acid])
    assert len(clean["base"]) == 1 and clean["acid"] == []
    clean = clean_signals([base, dict(acid, yields=False)])   # an ordinary compound: both lose it, as before
    assert clean["base"] == [] and clean["acid"] == []


@pytest.mark.parametrize("second, kept", [(.002, False), (.12, True)])
def test_a_compounds_amount_is_its_smallest_signal_above_the_floor(second, kept):
    # the product's 4.0 signal (2 H) reads 0.4; its 1.4 signal (3 H) reads far below. Overlap only adds area, so the
    # smallest signal whose window stands above the peak finder's floor is the amount; one under the floor is not located
    x, y = spectrum([(7.8, 1.), (7.6, 2.), (4.0, .8), (1.4, second)])
    y = y + np.random.default_rng(0).normal(0., .5, len(y))
    row = measure(x, y, [STANDARD, PRODUCT], "standard")["rows"][1]
    low_signal = next(s for s in row["signals"] if s["range_ppm"][0] < 2)
    if kept:
        assert low_signal["used"] and row["amount"] == pytest.approx(.04, abs=.01)
        assert "overlapped" in next(s for s in row["signals"] if s["range_ppm"][0] > 3)["why"]
    else:
        assert not low_signal["used"] and "not located" in low_signal["why"]
        assert row["amount"] == pytest.approx(.4, abs=.03)
