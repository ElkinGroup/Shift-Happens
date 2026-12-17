"""The numeric helpers under the workbench's NMR viewer: orientation, peak tops, integrals, label places, contours."""
import numpy as np
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from reactionnmr.ui.workbench.nmr_plot import (Marks, integral, nearest_peak, nearest_peak_2d, noise_level,
                                               orient, peaks_between, spread)


def line(x, centre, height, width=.004):
    return height * np.exp(-((x - centre) / width) ** 2)


def test_a_spectrum_is_turned_to_rising_ppm_and_a_map_to_proton_across():
    x = np.linspace(12, -1, 1001)
    one = orient({"experiment": {"dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": 400.}]},
                  "axes": [x], "data": line(x, 7.26, 1.)})
    assert one["x"][0] < one["x"][-1] and abs(one["x"][np.argmax(one["data"])] - 7.26) < .01
    assert one["y"] is None and one["frequencies"] == [400.]

    carbon, proton = np.linspace(200, 0, 201), np.linspace(10, 0, 101)
    data = np.zeros((len(proton), len(carbon)))     # stored with 13C across: data[1H row, 13C column]
    data[30, 150] = 1.                               # 1H 7.0 ppm, 13C 50 ppm
    two = orient({"experiment": {"dimension": 2, "isotopes": ["13C", "1H"], "axes": [{"frequency_mhz": 100.}, {"frequency_mhz": 400.}]},
                  "axes": [carbon, proton], "data": data})
    assert two["isotopes"] == ["1H", "13C"] and two["frequencies"] == [400., 100.]
    assert two["data"].shape == (len(carbon), len(proton))
    row, column = np.unravel_index(np.argmax(two["data"]), two["data"].shape)
    assert (two["x"][column], two["y"][row]) == (7., 50.)
    assert two["x"][0] < two["x"][-1] and two["y"][0] < two["y"][-1]


def test_a_click_on_the_flank_finds_the_top_of_a_peak_of_either_sign_and_nothing_in_the_noise():
    x = np.linspace(0, 10, 20001)
    data = line(x, 5., 1., .02) - line(x, 2., .5, .02)
    flank = int(np.searchsorted(x, 5.008))                         # sixteen points from the top, four within reach
    assert abs(x[nearest_peak(data, flank, 4, .05)] - 5.) < .001
    far = nearest_peak(data, int(np.searchsorted(x, 5.03)), 4, .05)   # the climb is limited: far down the flank is not the top
    assert 5.015 < x[far] < 5.03
    assert abs(x[nearest_peak(data, int(np.searchsorted(x, 1.99)), 4, .05)] - 2.) < .001   # the tip of a negative peak
    assert nearest_peak(data, int(np.searchsorted(x, 8.)), 4, .05) is None

    rows, columns = np.mgrid[0:60, 0:80]
    surface = -np.exp(-((rows - 20) / 3.) ** 2 - ((columns - 50) / 3.) ** 2)
    assert nearest_peak_2d(surface, 22, 48, (4, 4), .5) == (20, 50)
    assert nearest_peak_2d(surface, 50, 10, (4, 4), .5) is None
    assert nearest_peak_2d(surface, 1, 78, (4, 4), .5) is None    # a window cut by the edge of the map


def test_peaks_in_a_region_are_the_tops_that_stand_out_of_the_noise():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 20001)
    data = line(x, 2.09, 3.) + line(x, 2.11, 3.) + line(x, 6., .02) + rng.normal(0, .01, x.size)
    noise = noise_level(data)
    assert .008 < noise < .012
    found = [round(float(x[i]), 2) for i in peaks_between(x, data, 1.9, 2.3, noise)]
    assert found == [2.09, 2.11]
    assert peaks_between(x, data, 8., 9., noise) == []            # noise alone
    assert peaks_between(x, data, 5.99995, 6., noise) == []       # a region too narrow to hold a peak


def test_an_integral_is_the_area_between_two_shifts():
    x = np.linspace(0, 10, 20001)
    data = line(x, 7., 1., .01) + line(x, 3., 3., .01)
    assert abs(integral(x, data, 2.9, 3.1) / integral(x, data, 6.9, 7.1) - 3.) < 1e-6
    assert abs(integral(x, data, 6.9, 7.1) - .01 * np.sqrt(np.pi)) < 1e-6
    assert integral(x, data, 5., 5.00001) == 0.


def test_crowded_labels_are_fanned_out_and_lone_ones_stay():
    placed = spread([100., 10., 104., 102., 300.], 12)
    assert placed[1] == 10. and placed[4] == 300.
    np.testing.assert_allclose(sorted(placed[[0, 2, 3]]), [90., 102., 114.])     # about their middle, 12 apart
    assert placed[0] < placed[3] < placed[2]                                     # each keeps its side
    assert spread([], 12).size == 0
    np.testing.assert_allclose(spread([0., 20.], 12), [0., 20.])


def test_labels_and_symbols_keep_their_size_on_a_sharper_display():
    """On a 200 % display a label is as large, measured in the window's own pixels, as on a 100 % display."""
    app = QApplication.instance() or QApplication([])   # fonts need the application

    def drawn(ratio):
        """The columns holding ink, in window pixels: (first and last of the word, first and last of the dot)."""
        image = QImage(int(200 * ratio), int(100 * ratio), QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(ratio)
        image.fill(0xffffffff)
        painter = QPainter(image)
        Marks([{"x": 20, "y": 50, "text": "128.4", "color": "#000000"}],
              [{"x": 150, "y": 50, "symbol": "o", "size": 20, "color": "#000000", "fill": "#000000"}]).paint(painter)
        painter.end()
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.width(), 4)
        columns = np.flatnonzero((pixels[:, :, 0] < 128).any(axis=0)) / ratio
        word, dot = columns[columns < 100], columns[columns >= 100]
        return word[0], word[-1], dot[0], dot[-1]

    plain, sharp = drawn(1.), drawn(2.)
    assert abs(plain[0] - 20) < 4 and abs(plain[2] - 140) < 2 and abs(plain[3] - 160) < 2   # the word starts at its place; the dot is 20 wide
    np.testing.assert_allclose(sharp, plain, atol=1.5)
    assert app is not None
