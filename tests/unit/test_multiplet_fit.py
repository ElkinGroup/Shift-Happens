"""multiplet_fit: first-order multiplets fitted to a stretch of a 1D spectrum."""
import numpy as np

from reactionnmr import multiplet_fit


def lines(x, centre, couplings, width, area):
    """A first-order multiplet drawn line by line: 2^n Lorentzians of equal area."""
    places = np.array([centre])
    for coupling in couplings:
        places = np.concatenate([places - coupling / 2., places + coupling / 2.])
    return sum(area / len(places) * (width / np.pi) / ((x - place) ** 2 + width ** 2) for place in places)


def test_a_doublet_of_doublets_is_read_with_its_couplings():
    x = np.linspace(0., 60., 240)
    y = lines(x, 30., (7.1, 2.6), .6, 400.) + np.random.default_rng(5).normal(0., .2, len(x)) + 1.
    fitted = multiplet_fit.fit(x, y, .2, (2,), seconds=2.)
    (multiplet,) = fitted["multiplets"]
    assert abs(multiplet["centre_hz"] - 30.) < .1 and np.allclose(multiplet["couplings_hz"], (7.1, 2.6), atol=.15)
    assert fitted["rms"] < 1.5 and fitted["width_hz"] < 1.5
    fewer = multiplet_fit.fit(x, y, .2, (1,), seconds=2.)
    assert fewer["rms"] > 3 * fitted["rms"]   # one coupling too few leaves the second splitting unexplained


def test_the_model_columns_are_each_multiplet_s_lines_averaged_then_a_straight_baseline():
    x = np.linspace(0., 60., 50)
    columns = multiplet_fit._columns(x, (1, 0), np.array([20., 45., 6., .8]))
    assert columns.shape == (50, 4)
    assert np.allclose(columns[:, 0], lines(x, 20., (6.,), .8, 1.)) and np.allclose(columns[:, 1], lines(x, 45., (), .8, 1.))
    assert np.allclose(columns[:, 2], 1.) and np.allclose(columns[:, 3], x - x.mean())


def test_a_larger_model_starts_from_the_smaller_one_s_fit_and_every_run_gives_the_same_answer():
    x = np.linspace(0., 60., 240)
    y = lines(x, 30., (7.1, 2.6, 1.1), .4, 400.) + np.random.default_rng(5).normal(0., .2, len(x)) + 1.
    two = multiplet_fit.fit(x, y, .2, (2,), seconds=60.)
    runs = [multiplet_fit.fit(x, y, .2, (3,), seconds=60., smaller=[((2,), two["values"])]) for _ in range(2)]
    assert runs[0] == runs[1] and not runs[0]["cut"]
    assert np.allclose(runs[0]["multiplets"][0]["couplings_hz"], (7.1, 2.6, 1.1), atol=.15)
    assert len(multiplet_fit._filled((3,), [((2,), two["values"])])) == len({*multiplet_fit.FILL, *(round(j, 1) for j in two["values"][1:-1])})


def test_the_search_stops_once_its_best_fit_has_settled_not_at_its_time_limit():
    x = np.linspace(0., 60., 240)
    y = lines(x, 30., (7.1, 2.6), .6, 400.) + np.random.default_rng(5).normal(0., .2, len(x)) + 1.
    fitted = multiplet_fit.fit(x, y, .2, (2,), seconds=60.)   # a minute allowed: it stops far before its 400 starts
    assert multiplet_fit.LEAST_STARTS <= fitted["starts"] < multiplet_fit.MOST_STARTS
    assert np.allclose(fitted["multiplets"][0]["couplings_hz"], (7.1, 2.6), atol=.15)
