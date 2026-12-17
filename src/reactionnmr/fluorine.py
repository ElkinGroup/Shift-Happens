"""What a sparse heteronucleus spectrum (19F, 31P) says about a sample: its signals, their integrals and patterns, and how far the integrals can be trusted.

A 19F or a 1H-decoupled 31P spectrum is a few narrow signals spread over hundreds of ppm with no solvent background, so
each fluorine- or phosphorus-bearing species shows as its own signal or set of signals. ``signals`` reads them without
any prediction: it phases the spectrum from the signals themselves, integrates each one, names its line pattern and
marks 13C satellites. ``signal_sets`` groups signals whose areas stand in a whole-number ratio.
``integral_cautions`` says, from the acquisition settings, when the integrals of two signals cannot be compared.
What differs between the two nuclei is in ``NUCLEI``.
"""
from __future__ import annotations

import math

import numpy as np

METHOD = "fluorine-signals-v3"   # v3: lines from 5 times the noise (was 6)
LINE_SNR = 5.0            # a line is a point this many noise widths above the baseline: just above the noise
CLEAR_SNR = 6.0           # phasing: a stretch or dip this many noise widths clear is signal
PHASE_SNR = 15.0          # lines this strong are used to find the phase,
STRONG_PHASE_SNR = 50.0   # and lines this strong are each put in pure absorption
ISLAND_HZ = 8.0           # the spectrum is averaged over this width to find where there is signal at all
ISLAND_SNR = 3.5          # and counts as signal where that average is this many of its own noise widths up
AREA_SNR = 5.0            # a signal's area must be this many times its noise
FOOT = 0.03               # a bump below this fraction of a line within CHAIN_HZ of it is part of that line's foot
BODY = 0.01               # a signal's body runs on while the averaged spectrum stays above this share of the tallest line of its island
REACH_HZ = 40.0           # a strong signal is integrated this far either side of its body (or to its neighbour),
REACH_WEAK_HZ = 12.0      # the weakest this far,
STRONG_SNR = 500.0        # and strong means a line this many noise widths tall
RIDER = 0.05              # a line below this fraction of the tallest of its island, away from every line of size, is a signal of its own on that line's wing
CHAIN_HZ = 20.0           # lines closer than this belong to one multiplet
VALLEY = 0.3              # lines further apart are two signals when the spectrum between them drops below this share of the lower one
PAIR_AREAS = 0.25         # how unequal the two halves of a signal split by one large coupling may be (``NUCLEI`` "pair_hz")
WIDE_AREAS = 0.30         # how far each line of a wide multiplet may lie from its binomial share of the lines seen
WIDE_PLACE_HZ = 3.0       # how far a line of a wide multiplet may lie from its place, at the least (else 0.5 % of the coupling)
MOST_TURNS = 4.0          # largest first-order phase looked for, in turns over the spectrum width (a timing error of four points)
MOST_REFINED = 30.0       # a line's own angle is corrected by up to this many degrees when its region dips below zero
OWN_PHASE_HZ = 1500.0     # a stretch of signal further than this from every strong line is turned to its own phase
# What differs between the nuclei read here.
# - 13C satellites: 1.07 % of the nuclei sit on a 13C, which splits them by the one-bond coupling and moves them
#   upfield by the isotope shift. "satellite_share" is one satellite's height above its foot over its parent's height
#   (0.54 % per bonded carbon; one on a flank reads low): a fluorine has one carbon, a phosphorus up to four (Ph3PO
#   three: 1.6 %). 1J(CF): about 165 Hz for CH2F, 245 for aryl F, 270 to 290 for CF3, up to 330 for OCF3. 1J(PC): about
#   50 Hz for a phosphonium, 100 to 110 for a phosphine oxide, 140 to 200 for a phosphonate; a phosphine's 5 to 20 Hz
#   lies under its line's foot. The one-bond 13C isotope shift of a 31P signal is a few hundredths of a ppm.
# - "pair_hz": two equal halves up to this far apart are one signal split by one large coupling (2J(HF) 45 to 60 Hz in
#   a 19F spectrum taken without 1H decoupling). None for 31P: two equal 31P signals that close are as often two
#   phosphorus atoms (a P-P coupled pair, two diastereomers).
# - "wide_j_hz": lines this far apart, three or more at equal spacing with binomial areas, are one signal split by two
#   or more equal nuclei (31P: 1J(PF) about 710 Hz in PF6-, a septet 26 ppm wide at 162 MHz; up to 1100 Hz for the P-F
#   bonds of P(V) fluorides). None for 19F.
# - "t1_s": the T1 of a fast- and of a slow-relaxing nucleus of a small molecule in solution (19F: qNMR reference
#   materials span 1.2 to 4.8 s; 31P: 2 to 10 s is common for small organophosphorus compounds).
NUCLEI = {
    "19F": {"letter": "F", "word": "fluorine", "assumed_mhz": 376., "satellite_share": (.002, .009), "satellite_j_hz": (150., 340.),
            "satellite_shift_ppm": (.04, .18), "pair_hz": 62., "wide_j_hz": None, "t1_s": (1., 5.)},
    "31P": {"letter": "P", "word": "phosphorus", "assumed_mhz": 162., "satellite_share": (.002, .025), "satellite_j_hz": (45., 200.),
            "satellite_shift_ppm": (0., .05), "pair_hz": None, "wide_j_hz": (600., 1200.), "t1_s": (2., 10.)},
}
WIDE_NAMES = {3: "t", 4: "q", 5: "quint", 6: "sext", 7: "sept"}   # a wide multiplet by its line count
MOST_EQUAL = 6            # most equal nuclei a wide multiplet is tried for (PF6-)


def _spread(values) -> float:
    """The noise width of a spectrum that is mostly baseline: 1.4826 times the median distance from the median.

    Taken on the values themselves, not their steps: an apodised spectrum's noise is smooth from point to point,
    and the step-based figure came out half the true one, which let noise through as lines.
    """
    values = np.asarray(values, dtype=float)
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) or 1e-30


def _runs(mask) -> list[tuple[int, int]]:
    """(first, last) index of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(start), int(stop) - 1) for start, stop in zip(edges[::2], edges[1::2])]


def _line_angle(values, magnitude, index) -> float:
    """The phase of one line, from the few points of its top.

    A Lorentzian line with phase error phi is A exp(i phi) / (1 + i u), u running linearly across it, so its
    reciprocal is a straight line in the complex plane, (1 + i u) exp(-i phi) / A, whose direction is phi off the
    imaginary axis. A weighted straight-line fit to the reciprocal of the points above 30 % of the top gives phi
    without needing the top to fall on a point. (Summing the spectrum over a window instead went wrong both ways:
    over three to five points the window is lopsided, and over a wide one a neighbouring line at its edge turned
    the tallest line by ten degrees.)
    """
    low = high = index
    while low > 0 and magnitude[low - 1] >= .3 * magnitude[index] and index - low < 12:
        low -= 1
    while high < len(values) - 1 and magnitude[high + 1] >= .3 * magnitude[index] and high - index < 12:
        high += 1
    low, high = min(low, index - 1), max(high, index + 1)
    if low < 0 or high >= len(values):
        return float(np.angle(values[index]))
    points = np.arange(low, high + 1) - index
    inverse = 1. / values[low:high + 1]
    weight = magnitude[low:high + 1] ** 4   # the noise of a reciprocal grows as the inverse square of the value
    mean_n, mean_z = (weight * points).sum() / weight.sum(), (weight * inverse).sum() / weight.sum()
    slope = (weight * (points - mean_n) * (inverse - mean_z)).sum() / (weight * (points - mean_n) ** 2).sum()
    at_top = np.angle(values[index])   # within a quarter turn of the answer, which settles the sign of u along the axis
    choices = [np.pi / 2 - np.angle(slope), -np.pi / 2 - np.angle(slope)]
    return float(min(choices, key=lambda angle: abs(np.angle(np.exp(1j * (angle - at_top))))))


def _least_below_zero(part, sigma) -> float:
    """The further turn (radians, within +-``MOST_REFINED``) that leaves the least of a region around a line below zero.

    Lines in absorption are nowhere negative, whatever their shape and whatever stands beside them; a line left
    ``d`` off its phase has a wing that dips to ``-d`` times its height over the distance in half-widths. A region that
    does not dip ``CLEAR_SNR`` noise widths below the straight line between its ends is left alone.
    """
    ends = max(len(part) // 16, 3)

    def level(values):
        return np.linspace(np.median(values[:ends]), np.median(values[-ends:]), len(values))

    part = part - level(part.real) - 1j * level(part.imag)
    if part.real.min() > -CLEAR_SNR * sigma:
        return 0.
    turns = np.radians(np.arange(-MOST_REFINED, MOST_REFINED + .25, .5))
    below = np.minimum((part[None, :] * np.exp(-1j * turns[:, None])).real, 0.)
    return float(turns[int(np.argmin((below ** 2).sum(axis=1)))])


def phase_from_signals(real, imaginary, step_hz):
    """Phase a sparse spectrum from its own lines, each region on its own: (real, imaginary, record), baseline removed.

    At the top of a line the complex spectrum is pure absorption, so its angle there is the phase error at
    that frequency (``_line_angle``). The zero- and first-order phase are the straight line through the angles
    of the lines above ``PHASE_SNR`` (weighted by line height, the first-order term searched over
    +-``MOST_TURNS`` turns and the smallest one preferred, since a few lines fit many slopes). What the straight
    line leaves at the lines above ``STRONG_PHASE_SNR`` is interpolated between them, and such a line is turned
    further when its region still dips below zero (``_least_below_zero``: the top of a poorly shimmed line gave
    an angle 14 degrees off, and the wing that left hid the two singlets beside it).

    Two or three lines fix the straight line only up to whole turns between them, so a weak signal far from them
    can be left at any phase (one real spectrum was fitted with -237 degrees across its width where the probe
    gives +759). Every stretch that stands ``CLEAR_SNR`` clear in the complex spectrum averaged over ``ISLAND_HZ``,
    further than ``OWN_PHASE_HZ`` from every strong line, is therefore turned to the phase of its own sum, and
    stretches within that distance of it follow it: no signal that is real in magnitude is lost to phase. The
    running median that removes the baseline also removes the tails of the strong lines from both parts there, so
    turning a stretch leaves no step at its ends.
    """
    values = np.asarray(real, dtype=float) + 1j * np.asarray(imaginary, dtype=float)
    size = len(values)
    sigma = max(_spread(values.real), _spread(values.imag))
    magnitude = np.abs(values)
    tops = [index for index in np.flatnonzero((magnitude[1:-1] > PHASE_SNR * sigma) & (magnitude[1:-1] >= magnitude[:-2])
                                              & (magnitude[1:-1] > magnitude[2:])) + 1]
    reach = max(size // 400, 8)   # the tallest line within a four-hundredth of the width either side
    tops = [index for index in tops if magnitude[index] >= magnitude[max(index - reach, 0):index + reach + 1].max()]
    tops = sorted(sorted(tops, key=lambda index: -magnitude[index])[:60])
    record = {"method": "line-top-phase-v2", "lines_used": len(tops), "zero_order_degrees": 0., "first_order_degrees": 0.,
              "largest_residual_degrees": 0., "regions_turned": 0}
    grid = np.arange(size) / size - .5
    correction = np.zeros(size)
    if tops:
        angles = np.array([_line_angle(values, magnitude, index) for index in tops])
        weights = np.array([min(magnitude[index] / sigma, 2000.) for index in tops])
        places = grid[tops]

        def coherence(slopes):
            return np.abs((weights * np.exp(1j * (angles - np.outer(slopes, places)))).sum(axis=1)) / weights.sum()

        slopes = 2 * np.pi * np.linspace(-MOST_TURNS, MOST_TURNS, 1601)
        score = coherence(slopes) - .02 * np.abs(slopes) / (2 * np.pi * MOST_TURNS)
        best = slopes[int(np.argmax(score))]
        fine = best + 2 * np.pi * np.linspace(-.01, .01, 201)
        first = float(fine[int(np.argmax(coherence(fine)))]) if len(tops) > 1 else 0.
        zero = float(np.angle((weights * np.exp(1j * (angles - first * places))).sum()))
        residual = np.angle(np.exp(1j * (angles - zero - first * places)))
        correction = zero + first * grid
        strong = [number for number, weight in enumerate(weights) if weight >= STRONG_PHASE_SNR]
        for number in strong:
            low, high = max(tops[number] - reach, 0), min(tops[number] + reach + 1, size)
            residual[number] += _least_below_zero(values[low:high] * np.exp(-1j * (correction[low:high] + residual[number])), sigma)
        if strong:
            correction = correction + np.interp(grid, places[strong], residual[strong])
        record.update(zero_order_degrees=math.degrees(zero), first_order_degrees=math.degrees(first),
                      largest_residual_degrees=float(np.degrees(np.abs(residual[strong])).max()) if strong else 0.)
        tops = [tops[number] for number in strong]
    # Stretches of signal far from every strong line, each turned to the phase of its own sum.
    turned = values * np.exp(-1j * correction)
    wide = int(2 * OWN_PHASE_HZ / step_hz)
    flat = turned.real - _baseline(turned.real, wide) + 1j * (turned.imag - _baseline(turned.imag, wide))
    box = max(int(round(ISLAND_HZ / step_hz)), 1) | 1
    broad = np.convolve(flat, np.ones(box) / box, mode="same")
    clear = CLEAR_SNR * max(_spread(broad.real), _spread(broad.imag))
    stretches = [(start + int(np.argmax(np.abs(broad[start:stop + 1]))), start, stop) for start, stop in _runs(np.abs(broad) > clear)]
    margin = int(CHAIN_HZ / step_hz)
    leaders, extra = {}, np.zeros(size)
    for centre, start, stop in sorted(stretches, key=lambda item: -abs(broad[item[0]])):   # the strongest first: its neighbours follow it
        if any(abs(centre - index) <= wide // 2 for index in tops):
            continue
        leader = next((index for index in leaders if abs(centre - index) <= wide // 2), centre)
        leaders.setdefault(leader, float(np.angle(flat[start:stop + 1].sum())))
        extra[max(start - margin, 0):stop + margin + 1] = leaders[leader]
    flat = flat * np.exp(-1j * extra)
    record["regions_turned"] = len(leaders)
    return flat.real, flat.imag, record


def _baseline(values, points):
    """A running median over ``points`` points, taken on a thinned copy: the signals are too narrow to move it."""
    from scipy.ndimage import median_filter

    thin = max(points // 64, 1)
    coarse = median_filter(values[::thin], size=max(points // thin, 3) | 1, mode="nearest")
    return np.interp(np.arange(len(values)), np.arange(len(values))[::thin], coarse)


def _satellite_place(offset_hz, frequency, setting) -> bool:
    """Whether a line ``offset_hz`` downfield of another lies where one of that line's two 13C satellites can.

    The satellites stand half of the one-bond coupling either side of a centre moved upfield from the parent by the
    isotope shift: for an aryl CF3, 273 Hz and 0.13 ppm, so the pair is not symmetric about the parent.
    """
    low, high = setting["satellite_j_hz"]
    for side in (1, -1):
        half = side * (offset_hz + np.array(setting["satellite_shift_ppm"]) * frequency)   # J/2 for the two ends of the isotope shift
        if half.max() >= low / 2 and half.min() <= high / 2:
            return True
    return False


def _wide_multiplets(places_hz, areas, noises, j_range) -> list[tuple[list[int], int, float]]:
    """Pieces that are the lines of one signal split by a large coupling to two or more equal nuclei: ``[(piece
    numbers, number of equal nuclei, J in Hz)]``.

    Three or more pieces at equal spacing (within ``WIDE_PLACE_HZ``, or 0.5 % of the spacing) within ``j_range`` whose
    areas stand in the binomial ratio of the lines seen, each within ``WIDE_AREAS`` of its share (PF6-: 1 : 6 : 15 :
    20 : 15 : 6 : 1). Only the middle lines may be seen: the outer ones of a weak septet are 1/20 of its centre. A
    count of equal nuclei that leaves an outer line unseen is taken only when that line would stand under
    ``AREA_SNR`` times its noise. The longest run is taken first, and a piece joins one run at most.
    """
    from math import comb

    count = len(places_hz)
    runs = []
    for first in range(count):
        for second in range(count):
            spacing = places_hz[second] - places_hz[first]
            if not j_range[0] <= spacing <= j_range[1]:
                continue
            run = [first, second]
            while True:
                want = places_hz[run[-1]] + spacing
                near = min(range(count), key=lambda index: abs(places_hz[index] - want))
                if near in run or abs(places_hz[near] - want) > max(WIDE_PLACE_HZ, .005 * spacing):
                    break
                run.append(near)
            if len(run) >= 3:
                runs.append(run)
    taken, found = set(), []
    for run in sorted(runs, key=lambda run: (-len(run), -sum(areas[index] for index in run))):
        if taken & set(run) or min(areas[index] for index in run) <= 0:
            continue
        seen = len(run)
        whole = sum(areas[index] for index in run)
        for equal in range(seen - 1, MOST_EQUAL + 1, 2):   # the lines seen are the middle ones of equal + 1
            skip = (equal + 1 - seen) // 2
            weights = [comb(equal, skip + place) for place in range(seen)]
            shares = [weight / sum(weights) for weight in weights]
            if any(abs(areas[index] / whole - share) > WIDE_AREAS * share for index, share in zip(run, shares)):
                continue
            unseen = whole * comb(equal, skip - 1) / sum(weights) if skip else 0.
            if unseen >= AREA_SNR * max(noises[index] for index in run):
                continue
            found.append((run, equal, (places_hz[run[-1]] - places_hz[run[0]]) / (seen - 1)))
            taken |= set(run)
            break
    return found


def _pattern(lines_hz, heights, tolerance_hz):
    from .multiplets import first_order

    order = np.argsort(lines_hz)
    return first_order(np.asarray(lines_hz)[order], np.asarray(heights)[order], tolerance_hz)


def signals(axis, real, imaginary=None, frequency_mhz=None, nucleus: str = "19F") -> dict:
    """The signals of a 1D 19F or 31P spectrum: where, how large, what line pattern, and which are 13C satellites.

    ``axis`` in ppm, ``real`` and ``imaginary`` the spectrum (the imaginary part is rebuilt from the real
    one when the file has none). Without ``frequency_mhz`` nothing can be said in Hz: lines are then
    chained by ppm at the nucleus's frequency on a 400 MHz instrument and no couplings are given.

    Returns ``{"method", "noise", "phase", "phased" (real part after phasing, baseline removed), "signals",
    "detection_limit_share"}``. A signal: ``{"id" ("F1", "P1", ...), "ppm", "range_ppm", "area", "area_noise", "share",
    "height_sn", "lines_ppm", "pattern", "couplings_hz", "width_hz", "satellite_of"}``. ``share`` is the signal's part
    of all of the nucleus seen, with its 13C satellites counted into it; a satellite has share 0.
    """
    setting = NUCLEI[nucleus]
    x, y = np.asarray(axis, dtype=float), np.asarray(real, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 64:
        raise ValueError(f"A {nucleus} spectrum needs a ppm axis and one value per point.")
    if imaginary is None:
        from scipy.signal import hilbert
        imaginary = -np.imag(hilbert(y)) if x[0] > x[-1] else np.imag(hilbert(y))
    known_frequency = bool(frequency_mhz)
    frequency = float(frequency_mhz or setting["assumed_mhz"])
    step_ppm = float(np.median(np.abs(np.diff(x))))
    step_hz = step_ppm * frequency
    y, _, phase = phase_from_signals(y, imaginary, step_hz)
    sigma = _spread(y)
    smooth = np.convolve(y, [.25, .5, .25], mode="same")
    from scipy.signal import find_peaks

    # Islands of signal: where the spectrum, averaged over ISLAND_HZ, stands clear of the noise of that average.
    box = max(int(round(ISLAND_HZ / step_hz)), 1) | 1
    broad = np.convolve(y, np.ones(box) / box, mode="same")
    broad_sigma = _spread(broad)
    islands = []
    for first, last in _runs(broad > ISLAND_SNR * broad_sigma):
        if islands and (first - islands[-1][1]) * step_hz <= CHAIN_HZ:
            islands[-1][1] = last
        else:
            islands.append([first, last])
    floor = LINE_SNR * sigma
    room = [0] + [(before[1] + after[0]) // 2 for before, after in zip(islands, islands[1:])] + [len(y) - 1]   # baseline between islands
    lined, proud = [], {}   # (island number, its line tops); how far each top stands above its own foot
    for number, (first, last) in enumerate(islands):
        tops, properties = find_peaks(smooth[first:last + 1], height=floor, prominence=floor)
        tops = [int(top) + first for top in tops]
        proud.update(zip(tops, properties["prominences"]))
        # A bump beside a line more than thirty times its height is that line's foot (shim, truncation), not a line.
        tops = [top for top in tops if not any(abs(other - top) * step_hz <= CHAIN_HZ and smooth[other] * FOOT > smooth[top] for other in tops)]
        if tops:
            lined.append((number, tops))
    # 13C satellites are told line by line, before lines are chained into signals: a line where a taller line's
    # satellite must lie, standing a satellite's share of that line above its own foot. (Told afterwards, by area, a
    # satellite between two singlets under 40 Hz apart chained them into one multiplet.)
    satellite = {}   # line top -> top of its parent
    every = sorted((top for _, tops in lined for top in tops), key=lambda top: -smooth[top])
    for place, top in enumerate(every):
        parent = next((other for other in every[:place] if other not in satellite
                       and setting["satellite_share"][0] <= proud[top] / smooth[other] <= setting["satellite_share"][1]
                       and _satellite_place((x[top] - x[other]) * frequency, frequency, setting)), None)
        if parent is not None:
            satellite[top] = parent
    pieces = []   # (first point, last point, line tops, whether it rides on a taller line's wing, the lines beyond its two cuts, the tallest line of its island)
    for number, tops in lined:
        tallest = float(max(smooth[top] for top in tops))
        # A rider is a satellite, or a line under RIDER of the tallest of its island and further than CHAIN_HZ from
        # every line of size: it is a piece of its own inside the piece of the line whose wing it rides on.
        main = [top for top in tops if top not in satellite and smooth[top] >= RIDER * tallest]
        while True:
            near = [top for top in tops if top not in satellite and top not in main
                    and any(abs(top - other) * step_hz <= CHAIN_HZ for other in main)]
            if not near:
                break
            main = sorted(main + near)
        # Two lines further apart than CHAIN_HZ are two signals when the valley between them is deep; they are parted
        # at the lowest point between. A piece at the end of its island may be summed on into the baseline beyond it,
        # half way to the next island: a weak signal's island ends sooner than a strong one's, and it must not lose
        # more of its wings for that.
        cuts = [room[number]]
        for one, two in zip(main, main[1:]):
            valley = one + int(np.argmin(smooth[one:two + 1]))
            if (two - one) * step_hz > CHAIN_HZ and smooth[valley] < VALLEY * min(smooth[one], smooth[two]):
                cuts.append(valley)
        cuts.append(room[number + 1])
        for place, (low, high) in enumerate(zip(cuts, cuts[1:])):
            beside = (max((top for top in main if top < low), default=None) if place else None,
                      min((top for top in main if top > high), default=None) if place < len(cuts) - 2 else None)
            pieces.append((low, high, [top for top in main if low <= top <= high], False, beside, tallest))
        riders = []
        for top in (top for top in tops if top not in main):
            if riders and not {top, riders[-1][-1]} & satellite.keys() and (top - riders[-1][-1]) * step_hz <= CHAIN_HZ:
                riders[-1].append(top)
            else:
                riders.append([top])
        for group in riders:   # between the lowest points towards the lines either side
            before = max((top for top in tops if top < group[0]), default=None)
            after = min((top for top in tops if top > group[-1]), default=None)
            pieces.append((room[number] if before is None else before + int(np.argmin(smooth[before:group[0] + 1])),
                           room[number + 1] if after is None else group[-1] + int(np.argmin(smooth[group[-1]:after + 1])), group, True, (None, None), tallest))
    pieces = sorted((piece for piece in pieces if piece[2]), key=lambda piece: piece[2][0])

    def measure(first, last, lines, rider, beside, tallest):
        """(area, its noise, first point, last point) of one piece.

        The body of the signal is its lines and, beyond them, the stretch where the spectrum averaged over
        ``ISLAND_HZ`` stays above ``BODY`` of the tallest line of its island (and above the noise): a multiplet of
        many weak lines is all body. (Counted from the piece's own tallest line, the body of a singlet a quarter the
        height of its neighbour ran 270 Hz out along that neighbour's foot on a poorly shimmed sample, and the
        straight line under so long a stretch took most of the singlet away.) The piece is summed over the body and
        a reach either side of it, above the straight line between the two ends of that stretch: ``REACH_HZ`` for a
        strong signal, less for a weak one (down to ``REACH_WEAK_HZ``, or its area would be mostly noise), never
        beyond the piece. A rider (a 13C satellite, a trace on a tall line's flank) is summed over its lines and the
        least reach.

        The reach is the same in Hz for every strong signal because real lines carry a broad foot (on a real
        spectrum a CF3 singlet gained 15 % between +-12 and +-40 Hz and 5 % more out to +-100 Hz, far more than a
        Lorentzian of its width), and that foot is as wide in Hz for every line of a spectrum: equal reaches keep
        the ratios. The straight line takes off what a tall neighbour puts under the piece: its wing, and the slope
        that a phase error of a few degrees leaves beside a line ten thousand times the noise (summed down to zero,
        a neighbour of such a line came out at 25 % of the fluorine in one reading and 10 % in another). Where the
        stretch ends at the valley it shares with a neighbour, part of what stands there is the piece's own wing: the
        straight line starts from the neighbour's part alone, the two wings taken as height over distance squared.
        """
        height = max(smooth[top] for top in lines)
        level = max(ISLAND_SNR * broad_sigma, BODY * tallest)
        low, high = lines[0], lines[-1]
        while low > first and broad[low - 1] > level:
            low -= 1
        while high < last and broad[high + 1] > level:
            high += 1
        scale = np.clip(math.log(height / sigma / (3 * CLEAR_SNR)) / math.log(STRONG_SNR / (3 * CLEAR_SNR)), 0., 1.)
        reach = int(round((REACH_WEAK_HZ + scale * (REACH_HZ - REACH_WEAK_HZ)) / step_hz))
        if rider:   # the tall line's wing would count as its body: its lines and the least reach only
            low, high, reach = lines[0], lines[-1], int(round(REACH_WEAK_HZ / step_hz))
        start, stop = max(first, low - reach), min(last, high + reach)
        inside = y[start:stop + 1]
        levels = [float(np.median(inside[:3])), float(np.median(inside[-3:]))]
        for side, (end, cut, mine, other) in enumerate(((start, first, lines[0], beside[0]), (stop, last, lines[-1], beside[1]))):
            if other is not None and end == cut:
                theirs = smooth[other] / max(abs(end - other), 1) ** 2
                levels[side] *= theirs / (theirs + smooth[mine] / max(abs(end - mine), 1) ** 2)
        inside = inside - np.linspace(levels[0], levels[1], len(inside))
        return float(inside.sum() * step_ppm), float(sigma * math.sqrt(len(inside)) * step_ppm), start, stop

    measured = [list(measure(*piece)) for piece in pieces]
    for index, (_, _, lines, rider, _, _) in enumerate(pieces):   # what a rider holds is not the line's on whose wing it rides
        for other, piece in enumerate(pieces):
            if rider and not piece[3] and measured[index][0] > 0 and measured[other][2] <= lines[0] and lines[-1] <= measured[other][3]:
                measured[other][0] -= measured[index][0]
    wide = {}   # first piece of a wide multiplet -> (its pieces, equal nuclei, J in Hz)
    if setting["wide_j_hz"] and known_frequency:
        alone = [index for index, piece in enumerate(pieces) if not piece[3]]
        places = [float(x[max(pieces[index][2], key=lambda top: smooth[top])]) * frequency for index in alone]
        for run, equal, spacing in _wide_multiplets(places, [measured[index][0] for index in alone],
                                                    [measured[index][1] for index in alone], setting["wide_j_hz"]):
            members = sorted(alone[place] for place in run)
            wide[members[0]] = (members, equal, spacing)
    joined = {index for members, _, _ in wide.values() for index in members}
    groups = []   # pieces joined where two equal halves lie one large coupling apart, or as the lines of a wide multiplet
    for index, (first, last, lines, _, _, _) in enumerate(pieces):
        if index in wide:
            groups.append(wide[index][0])
            continue
        if index in joined:
            continue
        if groups and len(groups[-1]) == 1 and groups[-1][0] not in joined and setting["pair_hz"]:
            other = pieces[groups[-1][0]]
            one, two = measured[groups[-1][0]][0], measured[index][0]
            if ((lines[0] - other[2][-1]) * step_hz <= setting["pair_hz"] and len(lines) == len(other[2]) and min(one, two) > 0
                    and abs(one - two) <= PAIR_AREAS * max(one, two)):
                groups[-1].append(index)
                continue
        groups.append([index])
    found = []
    for group in groups:
        lines = [top for index in group for top in pieces[index][2]]
        total = sum(measured[index][0] for index in group)
        noise = math.sqrt(sum(measured[index][1] ** 2 for index in group))
        if total <= AREA_SNR * noise:
            continue
        tall = float(max(smooth[top] for top in lines))
        kept = [top for top in lines if smooth[top] >= FOOT * tall]
        positions = [float(x[top]) for top in kept]
        if group[0] in wide:   # one line per piece, named from the count of equal nuclei
            pattern, couplings = WIDE_NAMES.get(wide[group[0]][1] + 1, "m"), [wide[group[0]][2]]
        else:
            pattern, couplings = (_pattern([value * frequency for value in positions], [float(smooth[top]) for top in kept], max(.6, 2 * step_hz))
                                  if known_frequency else ("m" if len(kept) > 1 else "s", []))
        first, last = measured[group[0]][2], measured[group[-1]][3]
        heights = np.array([smooth[top] for top in kept])
        found.append({"ppm": float((np.array(positions) * heights).sum() / heights.sum()),   # of its lines: a piece reaches further along one wing
                      "range_ppm": [float(min(x[first], x[last])), float(max(x[first], x[last]))], "area": total, "area_noise": noise,
                      "height_sn": tall / sigma, "lines_ppm": positions, "pattern": pattern, "couplings_hz": [float(j) for j in couplings],
                      "width_hz": abs(positions[0] - positions[-1]) * frequency if known_frequency else None, "satellite_of": None, "tops": lines})
    found.sort(key=lambda item: -item["ppm"])
    for index, item in enumerate(found):
        item["id"] = f"{setting['letter']}{index + 1}"
    owner = {top: item for item in found for top in item["tops"]}
    for item in found:   # a satellite keeps the name when it also lies in place against its parent's signal, not only one of its lines
        tops = item.pop("tops")
        parent = owner.get(satellite[max(tops, key=lambda top: smooth[top])]) if all(top in satellite for top in tops) else None
        if parent is not None and _satellite_place((item["ppm"] - parent["ppm"]) * frequency, frequency, setting):
            item["satellite_of"] = parent["id"]
    own = {item["id"]: item["area"] for item in found if not item["satellite_of"]}
    for item in found:
        if item["satellite_of"] in own:
            own[item["satellite_of"]] += item["area"]
    whole = sum(own.values()) or 1.
    for item in found:
        item["share"] = own.get(item["id"], 0.) / whole
    narrow = min((item["area"] / item["height_sn"] for item in found if item["pattern"] == "s"), default=4 * step_ppm * sigma)
    return {"method": METHOD, "noise": sigma, "phase": phase, "phased": y, "signals": found, "frequency_mhz": frequency if known_frequency else None,
            "detection_limit_share": float(LINE_SNR * narrow / whole)}


SET_COUNTS = (1, 2, 3)    # fluorines one signal of a set can stand for: one F, a CF2 or two alike, a CF3
SET_TOLERANCE = 0.15      # how far two areas may be from a whole-number ratio, or from the ratio another set of the spectrum shows
SAME_KIND_PPM = 3.0       # signals this close are fluorines of one kind (the same group in two compounds): never one set
SET_AREA_SNR = 50.0       # a signal joins a set when its area is this many times its noise (the straight line under it adds 2.5 times as much again)


def signal_sets(signals, tolerance: float = SET_TOLERANCE) -> list[dict]:
    """Signals of one spectrum that could belong to one compound, by the ratio of their areas: a CF3 with its aryl F, 3 : 1.

    ``signals`` as ``signals()`` returns them; satellites are left out. Each set: ``{"signals": [ids, downfield
    first], "fluorines": [whole numbers], "ratio": [the areas, in fluorines of the set's own mean], "misfit": the
    furthest any area lies from its whole number}``. A signal is in one set at most, and most are in none.

    The largest signal not yet in a set is tried with each smaller one of another kind (further than
    ``SAME_KIND_PPM`` away: two signals of one kind are the same group in two compounds, whose ratio says nothing).
    A partner must stand in a whole-number ratio to it (``SET_COUNTS``) within ``tolerance`` and in one to every
    signal the set already holds. One 19F spectrum weighs its regions unevenly (excitation, relaxation), and evenly
    so for every compound: once a set has shown what ratio two regions stand in (2.7 : 1 for a 3 : 1 pair), later
    sets between those regions are held to that ratio instead of the whole number. Nothing is forced: when two
    signals of a region fit, the one whose ratio other pairs of the two regions repeat is taken, and neither when
    that does not decide; a signal whose area is under ``SET_AREA_SNR`` times its noise joins no set (on made-up
    spectra the area of a signal at 28 times its noise scattered by 11 %).

    A set is a proposal. Among four unrelated signals of unequal size some pair stands in a whole-number ratio
    more often than not, so a set means something only against a structure with those fluorine counts.
    """
    own = sorted((signal for signal in signals if not signal.get("satellite_of") and signal["share"] > 0
                  and signal.get("area", 1.) >= SET_AREA_SNR * signal.get("area_noise", 0.)), key=lambda signal: -signal["share"])
    kind, region, last = {}, 0, None   # signal id -> number of its region
    for signal in sorted(own, key=lambda signal: signal["ppm"]):
        region += last is not None and signal["ppm"] - last > SAME_KIND_PPM
        kind[signal["id"]], last = region, signal["ppm"]
    weight = {}   # (region, region) -> measured ratio over whole-number ratio, from the first set that joins the two
    reach = math.log(1 + tolerance)

    def off(one, two, counts):
        """How far the areas of two signals are from the ratio of their fluorine counts, as a log ratio."""
        expected = counts[0] / counts[1] * weight.get((kind[one["id"]], kind[two["id"]]), 1.)
        return abs(math.log(one["share"] / two["share"] / expected))

    sets, used = [], set()

    def free(region):
        return [signal for signal in own if kind[signal["id"]] == region and signal["id"] not in used]

    def repeated(seed, signal):
        """How many other free signals of the seed's region have a free partner in the signal's region at the ratio seed : signal."""
        ratio = seed["share"] / signal["share"]
        return sum(any(abs(math.log(one["share"] / two["share"] / ratio)) <= reach for two in free(kind[signal["id"]]) if two is not signal)
                   for one in free(kind[seed["id"]]) if one is not seed)

    for seed in own:
        if seed["id"] in used:
            continue
        best = []
        for count in SET_COUNTS:
            members = [(seed, count)]
            for region in sorted(set(kind.values()) - {kind[seed["id"]]}):
                fits = [(signal, other) for signal in free(region) for other in SET_COUNTS
                        if other <= count and all(off(member, signal, (held, other)) <= reach for member, held in members)]
                if len(fits) > 1:   # area alone does not tell them apart: the one whose ratio to the seed other pairs of the two regions repeat
                    scores = [repeated(seed, signal) for signal, _ in fits]
                    fits = [fit for fit, score in zip(fits, scores) if score == max(scores)]
                if len(fits) == 1:
                    members.append(fits[0])
            if len(members) > max(len(best), 1):
                best = members
        if not best:
            continue
        used.update(signal["id"] for signal, _ in best)
        for one, held in best:
            for two, other in best:
                if one is not two:
                    weight.setdefault((kind[one["id"]], kind[two["id"]]), one["share"] / two["share"] / (held / other))
        best.sort(key=lambda member: -member[0]["ppm"])
        each = sum(signal["share"] for signal, _ in best) / sum(count for _, count in best)
        ratio = [signal["share"] / each for signal, _ in best]
        sets.append({"signals": [signal["id"] for signal, _ in best], "fluorines": [count for _, count in best], "ratio": ratio,
                     "misfit": max(abs(value / count - 1) for value, (_, count) in zip(ratio, best))})
    return sets


EVEN_EXCITATION = .97             # a signal excited to less than this share of one at the transmitter is named


def excitation(offset_hz: float, pulse_us: float, flip_degrees: float) -> float:
    """Transverse magnetisation a rectangular pulse leaves at ``offset_hz`` from the transmitter, over that on resonance.

    Off resonance the spin turns about a field tilted out of the transverse plane by atan(offset / B1), so a signal
    far from the transmitter is excited less: the reason one pulse cannot weigh a whole 19F or 31P spectrum evenly.
    """
    duration = pulse_us * 1e-6
    field_hz = flip_degrees / 360. / duration
    effective = math.hypot(field_hz, offset_hz)
    tilt, turn = math.atan2(field_hz, offset_hz), 2 * math.pi * effective * duration
    across = math.hypot(math.sin(tilt) * math.cos(tilt) * (1 - math.cos(turn)), math.sin(tilt) * math.sin(turn))
    return across / math.sin(math.radians(flip_degrees))


def integral_cautions(acquisition: dict | None, frequency_mhz: float | None, shifts_ppm=(), nucleus: str = "19F") -> dict:
    """How far the integrals of two 19F or 31P signals can be compared, from the acquisition record the file reader kept.

    Returns ``{"flip_degrees", "repetition_s", "undercount", "excitation" (one factor per shift, or None), "tolerance",
    "text"}``. ``undercount`` is how much a nucleus with the slower T1 of ``NUCLEI`` "t1_s" reads low against one with
    the faster at this pulse angle and repetition time; ``tolerance`` is the relative error to allow when two integrals
    are compared (never under 5 %). The pulse angle comes from the program's name (zg30, zgpg30), else from its p0 and
    p1 pulse lengths, else 90 degrees is assumed. ``text`` is what to tell the chemist.
    """
    import re

    from .amounts import saturation

    word = NUCLEI[nucleus]["word"]
    fast, slow = NUCLEI[nucleus]["t1_s"]
    record = acquisition or {}
    program = str(record.get("pulse_program") or "")
    named = re.match(r"zg(?:pg|ig)?(\d+)", program.lower())
    p0, p1 = record.get("pulse_p0_us"), record.get("pulse_p1_us")
    assumed = False
    if named:
        flip = float(named.group(1))
    elif p0 and p1 and 0 < p0 < p1:
        flip = 90. * p0 / p1
    else:
        flip, assumed = 90., "chorus" not in program.lower()
    text, undercount, repetition = [], None, None
    delay = record.get("relaxation_delay_s")
    if isinstance(delay, (int, float)):
        repetition = float(delay) + float(record.get("acquisition_time_s") or 0.)
        undercount = 1 - saturation(repetition, slow, flip) / saturation(repetition, fast, flip)
        text.append(f"{flip:.0f}° pulse{' (assumed)' if assumed else ''} every {repetition:.1f} s: a {word} that relaxes slowly "
                    f"(T1 = {slow:.0f} s) reads {undercount:.0%} low against one that relaxes fast (T1 = {fast:.0f} s). "
                    f"Ratios between different kinds of {word} are uncertain by up to that much; like ones compare better.")
    else:
        text.append("The relaxation delay is not recorded with this spectrum, so its integrals cannot be judged.")
    gated = bool(re.fullmatch(r"zgig\d*", program.lower()))   # 1H decoupled while the FID is acquired only: no NOE
    factors, plain = None, bool(re.fullmatch(r"zg(?:pg|ig)?\d*", program.lower()))
    carrier = record.get("carrier_ppm")
    if "chorus" in program.lower():
        text.append(f"CHORUS excites the whole {nucleus} range evenly, so the distance of a signal from the transmitter does not matter.")
    elif carrier is not None and frequency_mhz and p1 and len(shifts_ppm):
        pulse = float(p1) * flip / 90.
        factors = [excitation((shift - carrier) * frequency_mhz, pulse, flip) for shift in shifts_ppm]
        worst = int(min(range(len(factors)), key=lambda index: factors[index]))
        if factors[worst] < EVEN_EXCITATION:
            text.append(f"The {pulse:.0f} µs pulse at {carrier:.0f} ppm excites the signal at {shifts_ppm[worst]:.1f} ppm "
                        f"({abs(shifts_ppm[worst] - carrier) * frequency_mhz / 1000:.0f} kHz away) to {factors[worst]:.0%} of a signal at the transmitter.")
    if not plain and "chorus" not in program.lower() and program:
        text.append(f"Pulse program '{program}' is not a plain pulse-and-acquire experiment; what it does to the integrals was not checked.")
    if gated:
        text.append("1H was decoupled while the signal was acquired only (inverse gated), so no nuclear Overhauser effect enhances any signal.")
    elif record.get("proton_decoupled") or nucleus == "31P" and "pg" in program.lower():
        text.append(f"1H was decoupled: unless the decoupling was gated off during the delay, a {word} near hydrogens is enhanced"
                    + (" (by the nuclear Overhauser effect, up to 2.2 times for 31P), so integrals of unlike phosphorus atoms are not "
                       "comparable." if nucleus == "31P" else "."))
    spread = 1 - min(factors) / max(factors) if factors else 0.
    return {"flip_degrees": flip, "repetition_s": repetition, "undercount": undercount, "excitation": factors,
            "tolerance": max(.05, (undercount or 0.) + spread), "text": text}
