"""Condition a 1D spectrum before it is judged: fit and subtract the medium's lines and their 13C satellites, then pick
what is left at a signal-to-noise floor.

A study of 22 real reactions (2026-11-23) found the medium of the tube (the reaction solvent left in the NMR
aliquot, a base or salt in excess) 40 to 600 times the analytes in 18 of them. Its lines hid whole regions, their feet
and 13C satellites were offered as product signals, and small molecules beside them (acetic acid 20 Hz from CH3CN) were
never picked, because the picker asked for 0.2 % of the tallest peak within 1 ppm and 0.01 % of the tallest anywhere
(the global floor on all methods should be a reasonable signal to noise). Here:

- ``knowns.medium`` names the medium: the scheme's solvents and reagents whose lines the measured tables hold, the residual NMR
  solvent, and, where the scheme names a solvent or reagent the tables do not hold, the lines far taller than the
  internal standard (``DOMINANT``), under that compound's name.
- ``condition`` fits each medium line from the spectrum itself (a narrow and a broad Lorentzian on one centre: shimmed
  lines have feet a Lorentzian alone leaves behind), subtracts it with its two 13C satellites (``SATELLITE_SHARE`` of it
  each at ±1J/2, ``one_bond_j``), and records as hidden the stretches where the residual stays above ``HIDDEN_TIMES`` the
  noise, with the floor a peak needs there. What is left is picked at ``FLOOR_SNR`` times the noise, nothing relative.
"""
from __future__ import annotations

import numpy as np

METHOD = "medium-conditioning-v5"   # v5: a medium compound's 1H lines in its own hydrogen ratio, the wide solvent search only in a mixed medium; v4: the medium's pedestal taken off, the standard's 13C satellites its own; v3: the residual's sharpness limit follows the tube's own line width; v2: the
# residual CHCl3 is its sharp line alone, wherever the medium puts it
FLOOR_SNR = 6.            # a residual peak the comparison reads stands this many times the noise (every floor is a signal-to-noise)
ITEM_SNR = 5.             # ...and a signal of the typed table this many, whatever is just above the noise; ``pick``'s ``floor``
HUMP_SNR = 3.             # ...the part of that envelope more than this many times the noise above zero
HUMP_HZ = {"1H": 60., "13C": 60.}   # before picking, the residual's lower envelope over this width is taken as its
# baseline: a hump wider than a multiplet (a tall line's unfitted foot, a broad exchange signal) is not offered as peaks
SEARCH_PPM = {"1H": .15, "13C": 1.5}   # a medium line is looked for this far from its measured shift (the tube's offset)
LONE_DOMINANCE = 5.       # a one-line medium compound's line stands this many times above any other line in its search window
SOLVENT_SEARCH_PPM = {"1H": .3, "13C": 3.}   # a reaction solvent's lines are looked for this far in a mixed medium (1H; in
# 13C always): there its own shift moves most (CH3CN at 1.915 in CDCl3 with 10 % CH3CN, 2.10 in the table), and within
# 0.15 ppm a product's CH3 was taken for it. Outside one, THF was accepted 0.19 ppm off on ethyl acetate's CH3CO and the
# 13C satellite of its OCH2 (a crude)
RATIO_TIMES = 2.          # a medium compound's 1H line counts as its own only with an integral per hydrogen at most this many
RATIO_HZ = {False: 5., True: 15.}   # times its smallest found line's (over this far either side: a singlet, a multiplet);
# another compound's line under it only adds, so the smallest is the compound's own: n-hexane's CH2 (8 H) took ethyl
# acetate's CH3 triplet at 1.26, 10-20 times its CH3 (6 H) per hydrogen (a crude); the line left over is the comparison's
LINE_PPM = {"1H": .02, "13C": .3}      # once a compound's offset is known, each of its lines this close to measured + offset
FIT_HZ = {"1H": 100., "13C": 40.}      # the stretch either side of a medium line that its fit reads
DOMINANT = 50.            # a line this many times the internal standard's tallest is the medium's, by size alone
REAGENT_LEAST = 5.        # a reagent is subtracted as medium only with a line this many times the standard's tallest...
REAGENT_LEAST_SNR = 1e4   # ...or, without a standard, this many times the noise
SOLVENT_LEAST_SNR = 200.  # a solvent (or the residual NMR solvent) is subtracted only with a line this many times the noise
MULTIPLET_HZ = 10.        # the other lines of a medium multiplet (pyridine, triethylamine): maxima this close to a found
MULTIPLET_SHARE = .1      # line and at least this share of it
SATELLITE_SHARE = .0055   # each 13C satellite of a 1H line: half the 1.1 % natural 13C
SHOULDER_HZ = 3.          # a tall line's shoulder (imperfect shim) is fitted this close to its top
SHARP_TIMES = 1.15        # ...or this many times the tube's own line width (its internal standard's tallest singlet), if
# wider: in 16 dimethylacetamide-rich tubes the residual CHCl3 was 1.2-2.6 Hz and never wider than mesitylene's CH3 line
# (2.4-3.6 Hz) but in one (3.6 against 3.3 Hz); the aromatic lines beside it 2.9-6 Hz; at 1.6 times, a 5.5 Hz multiplet
# top in a tube whose CH3 line is 4.5 Hz was taken for it and most of a phenylboronic acid subtracted
SHARP_HZ = 3.             # the residual CHCl3 is a line at most this wide at half its height, and only that line is
# fitted and taken away (no broad part, no shoulder): in 16 dimethylacetamide-rich tubes it stood at 7.31-7.35, 1.2-2.6 Hz
# wide, among aromatic lines 2.9-5 Hz wide; fitted with a broad part it took a phenylboronic acid's whole meta/para
# multiplet (12 Hz), and sought as the line far above its neighbours it was missed beside taller multiplets
SINGLET_RESIDUALS = ("chloroform",)   # the line shape is read only on a residual that is one line: CD2HOD, DMSO-d5 and
# acetone-d5 are 1:2:3:2:1 quintets, whose neighbouring lines read as a shoulder (the CD3OD example's windows were widened)
POOR_WIDTH_HZ = 2.5       # a residual-solvent line wider than this (full width at half height), or with a shoulder...
SHOULDER_SHARE = .15      # ...a second top at least this share of the line's within SHOULDER_HZ, makes the line shape poor
MIXED_TIMES = 5.          # a protio reaction solvent line this many times the standard's tallest makes a mixed medium
PEDESTAL_SNR = 1e5        # a medium line this many times the noise carries a pedestal (dimethylacetamide's 1.8-4.2e5,
# acetonitrile's 5-7e5 in four tubes of a nitration); under the medium lines 1.3-3e4 x the noise of three other reactions
# the envelope stood at 0.6-9.5 % of the line, set by the analytes' lines 200-300 Hz away, not the line's base...
PEDESTAL_HZ = 300.        # ...as far as this either side: a smooth base 100-300 Hz wide at 0.2-0.3 % of the line, mostly
# downfield, which the line's fit (FIT_HZ) does not reach; taken off as the residual's lower envelope on this scale:
PEDESTAL_SCALE_HZ = 50.   # wider than a multiplet (a CH2 quintet spans 28 Hz), so a narrow line stays whole; on a base
# 140 Hz wide it leaves 8 % of the base under a line at 50 Hz (30 % at 100 Hz, 4 % at 40 Hz)
PEDESTAL_TAPER_HZ = 50.   # brought to zero over the last stretch of PEDESTAL_HZ (a step would be picked)
PEDESTAL_SHARE = .005     # ...and never above this share of its line's height: under dimethylacetamide in 16 vials the
# base reached 0.02-0.52 % of the line, its crest 100-180 Hz downfield (so a base that may only fall away from its line
# left a vial's feet at 3.15-3.37 ppm standing); under acetonitrile in two mixed-medium tubes the envelope stood at
# 1.35-1.55 %
STANDARD_SATELLITE_HZ = 3.   # the internal standard's 13C satellites stand this close to +-J/2 of their line (its own J,
STANDARD_SATELLITE_SHARE = .011   # from its environment: one_bond_j), at most twice the 0.55 % each holds of the line
MIXED_RESIDUAL_TIMES = 10.   # without the standard's lines: the solvent line's area per hydrogen this many times the
# residual NMR solvent line's (one hydrogen) makes one. Measured on the 9 such tubes of 27 real reactions (area per H):
# CH3CN in four CDCl3 tubes 63-131 (its line 0.10-0.19 ppm off the table); CH3CN, CH2Cl2 or n-hexane in five others 0.41-5.4; the threshold sits in that gap. Known limit: the residual line scales with the bottle's deuteration (99.8
# against 99.96 % D is a factor of 5), so a tube between about 3 and 20 (one of the 27: 5.4) could read the other way
# with another bottle
MIXED_AREA_HZ = 10.       # ...each area read this far either side of its top (inside a line's 13C satellites)
SATELLITE_SEARCH_HZ = 6.  # a satellite's place is fitted this far either side of ±J/2 (the J table is typical values)
MISFIT_HZ = 6.            # a line's misfit at its top reaches at least as far as a Gaussian this wide (standard deviation)
FLOOR_STEP = 2.           # a hidden region is cut where the floor changes by this factor
# One-bond C-H couplings by environment (typical values; the satellites stand at ±J/2): a residual CHCl3 at 209 Hz, an
# aromatic CH at 160, N-CH3 138, CH3CN 136, O-CH3 145, CH2Cl2 178, a C-CH3 or CH3-C=O 128.
ONE_BOND_J = (("chloroform", 209.), ("CHCl3", 209.), ("dichloromethane", 178.), ("CH2Cl2", 178.), ("acetonitrile", 136.),
              ("CH3CN", 136.), ("NCH3", 138.), ("N-CH3", 138.), ("NCH2", 135.), ("OCH3", 145.), ("OCH2", 142.), ("ArH", 160.),
              ("aromatic", 160.), ("CH=", 158.), ("CH3CO", 128.), ("CH3", 128.), ("CH2", 128.))
DEFAULT_J = 130.


def one_bond_j(name: str, environment: str) -> float:
    """The one-bond C-H coupling (Hz) a line's 13C satellites stand at ±half of, from its compound and environment."""
    text = f"{name} {environment}"
    return next((j for key, j in ONE_BOND_J if key in text), DEFAULT_J)


def _lorentz(x, centre, half_width, phase=0.):
    """A Lorentzian of height 1 phased by ``phase`` (radians): absorption cos + dispersion sin (a residual phase error
    leaves a line's two sides unequal)."""
    u = (x - centre) / half_width
    return (np.cos(phase) + np.sin(phase) * u) / (1. + u ** 2)


def _shape(x, parameters):
    """A medium line: (narrow height, broad height, centre, narrow half-width, broad half-width, phase, shoulder height,
    shoulder offset, shoulder half-width), x, offsets and widths in ppm. The shoulder is a second narrow Lorentzian close
    by: an imperfect shim splits or skews a tall line's top."""
    narrow, broad, centre, w1, w2, phase, shoulder, offset, w3 = parameters
    return (narrow * _lorentz(x, centre, w1, phase) + broad * _lorentz(x, centre, w2, phase)
            + shoulder * _lorentz(x, centre + offset, w3, phase))


def _fit(x, y, lines, mhz, noise, isotope="1H", narrow=(), sharp_hz=SHARP_HZ):
    """Fit the lines found at ``lines`` (centres, ppm) together on the stretch ``FIT_HZ`` about them: per line a narrow
    and a broad Lorentzian on one centre sharing one phase, plus a straight baseline under the stretch (the feet of
    taller lines, a baseline offset), which is fitted but never subtracted: taking it away inside the stretch alone would
    leave steps at its edges. Returns ``([(narrow, broad, centre, w1, w2, phase)], keep, baseline)``: heights in
    the data's units, centre and half-widths in ppm, the baseline on ``x[keep]``. Robust to small peaks in the stretch (a
    soft-L1 loss). A line in ``narrow`` (ppm) is one sharp Lorentzian: no broad part and no shoulder, so what lies
    under it stays."""
    from scipy.optimize import least_squares

    span = FIT_HZ[isotope] / mhz
    keep = (x >= min(lines) - span) & (x <= max(lines) + span)
    xs, ys = x[keep], y[keep]
    if len(xs) < 8:
        return [], keep, np.zeros(0)
    scale = max(float(np.max(np.abs(ys))), noise, 1e-300)
    hz, ny = (xs - min(lines)) * mhz, ys / scale   # in Hz from the first line, heights as shares of the tallest point
    edge = float(np.median(np.concatenate([ny[:max(len(ny) // 20, 2)], ny[-max(len(ny) // 20, 2):]])))
    start, low, high = [edge, 0.], [-1., -1. / max(hz[-1], 1.)], [1., 1. / max(hz[-1], 1.)]
    for centre in lines:
        height = max(float(ny[np.argmin(np.abs(xs - centre))]) - edge, noise / scale)
        at = (centre - min(lines)) * mhz
        sharp = centre in narrow
        tiny = 1e-9 * height
        start += [height * .8, tiny if sharp else height * .02, at, .6, 12., 0., tiny if sharp else height * .2, -.5, .6]
        low += [0., 0., at - 2., .05, 2., -.6, 0., -SHOULDER_HZ, .05]
        high += [height * 1.5, 2 * tiny if sharp else height * .5, at + 2., sharp_hz / 2 if sharp else 6., 150., .6,
                 2 * tiny if sharp else height, SHOULDER_HZ, 6.]

    def model(p):
        total = p[0] + p[1] * hz
        for k in range(len(lines)):
            narrow, broad, centre, w1, w2, phase, shoulder, offset, w3 = p[2 + 9 * k:11 + 9 * k]
            total = (total + narrow * _lorentz(hz, centre, w1, phase) + broad * _lorentz(hz, centre, w2, phase)
                     + shoulder * _lorentz(hz, centre + offset, w3, phase))
        return total

    result = least_squares(lambda p: model(p) - ny, start, bounds=(low, high), loss="soft_l1",
                           f_scale=max(20 * noise / scale, 1e-9), max_nfev=4000, x_scale="jac")
    fitted = []
    for k in range(len(lines)):
        narrow, broad, centre, w1, w2, phase, shoulder, offset, w3 = result.x[2 + 9 * k:11 + 9 * k]
        fitted.append((narrow * scale, broad * scale, min(lines) + centre / mhz, w1 / mhz, w2 / mhz, phase,
                       shoulder * scale, offset / mhz, w3 / mhz))
    return fitted, keep, (result.x[0] + result.x[1] * hz) * scale


def _width_hz(x, y, index, mhz) -> float:
    """A maximum's full width at half its height (Hz). Taken from zero, not from the valleys beside it: within a
    multiplet the valleys stand high and every line's top would read sharp."""
    half = y[index] / 2
    return float(abs(x[_half_edge(y, index, half, 1)] - x[_half_edge(y, index, half, -1)]) * mhz)


def _half_edge(y, index, half, step) -> int:
    """The first point from ``index`` towards ``step`` that is not above ``half``, never past the second point from
    either end (the end itself when none is): the walk of ``_width_hz``, read in growing stretches with NumPy (the
    walk point by point took 38 of 160 s of a crude's analysis, every maximum of the spectrum asked for each residual)."""
    last = len(y) - 1
    start, size = index, 64
    while True:
        if step < 0:
            low = max(1, start - size + 1)
            hits = np.flatnonzero(~(y[low:start + 1] > half))
            if hits.size:
                return low + int(hits[-1])
            if low <= 1:
                return 0
            start = low - 1
        else:
            high = min(last - 1, start + size - 1)
            hits = np.flatnonzero(~(y[start:high + 1] > half))
            if hits.size:
                return start + int(hits[0])
            if high >= last - 1:
                return max(last, 0)
            start = high + 1
        size *= 2


def _lines_found(x, y, maxima, lines, isotope, taken=frozenset(), search=None):
    """[(index, environment, multiplet, hydrogens)] of one compound's lines in a spectrum: the offset (found - measured) that puts the most
    line height at its lines, tried from the tallest maxima near the first lines; then each line takes the tallest
    maximum within ``LINE_PPM`` of measured + offset. Two lines never take one maximum, nor a line a maximum in
    ``taken`` (another compound's)."""
    maxima = np.array([index for index in maxima if index not in taken], dtype=int)
    if not lines or not len(maxima):
        return []
    offsets = set()
    for ppm, *_ in lines:
        near = maxima[np.abs(x[maxima] - ppm) <= (search or SEARCH_PPM)[isotope]]
        offsets |= {float(x[index] - ppm) for index in near[np.argsort(-y[near])][:3]}

    def take(offset):
        chosen, used = [], set()
        for ppm, environment, *rest in lines:   # rest: multiplet, hydrogens (``knowns.medium``)
            near = [index for index in maxima[np.abs(x[maxima] - ppm - offset) <= LINE_PPM[isotope]] if index not in used]
            if near:
                best = max(near, key=lambda index: y[index])
                used.add(best)
                chosen.append((best, environment, bool(rest and rest[0]), rest[1] if len(rest) > 1 else None))
        return chosen

    return max((take(offset) for offset in offsets), key=lambda chosen: (len(chosen), sum(y[item[0]] for item in chosen)), default=[])


def _in_ratio(x, y, tops, mhz):
    """The found lines (``_lines_found``) whose integral per hydrogen is at most ``RATIO_TIMES`` the smallest among them;
    a line without a hydrogen count is kept, and so are all when fewer than two are counted."""
    per = {}
    for index, _, multiplet, hydrogens in tops:
        if hydrogens:
            near = np.abs(x - x[index]) * mhz <= RATIO_HZ[multiplet]
            per[index] = abs(float(np.trapezoid(np.clip(y[near], 0., None), x[near]))) / hydrogens
    if len(per) < 2:
        return tops
    least = max(min(per.values()), np.finfo(float).tiny)
    return [top for top in tops if per.get(top[0], least) <= RATIO_TIMES * least]


def condition(axis, data, isotope, frequency_mhz, knowns, *, standard_height=None, noise=None, experiment_id=None,
              line_width_hz=None, standard_tops=()):
    """Fit and subtract the medium's lines and their 13C satellites from a 1D spectrum; pick the residual.

    ``knowns``: the medium (``knowns.medium``). Returns ``{"residual", "noise", "subtracted": [{"ppm", "height", "owner",
    "environment", "width_hz", "satellites_ppm", "misfit"}], "hidden": [(low, high, floor)], "misfit": array}``; a hidden
    region's ``floor`` is the height a peak needs there (the noise's floor plus ``FLOOR_SNR`` times the medium's misfit,
    each line's misfit at its top carried out by its own shape); ``misfit`` is that curve on the axis. ``standard_height``:
    the internal standard's tallest line, for the medium found by size (``DOMINANT``). ``line_width_hz``: the tube's
    own line width (the standard's tallest line at half height), which widens the residual's sharpness limit
    (``SHARP_HZ``, ``SHARP_TIMES``). ``standard_tops``: the standard's lines ``[(ppm, height)]``, whose 13C satellites
    ``pick`` labels as the standard's. The result's ``pedestal`` is the medium's base taken off with the lines
    (``_pedestal``), on the axis, and ``residual`` is read over it; ``picked_on`` is the residual before it, which
    ``pick`` finds peaks on; ``standard`` the standard's lines as given, ``[(ppm, height, J)]``."""
    from .spectral_screen import noise_sd

    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    noise = max(float(noise if noise is not None else noise_sd(y)), float(np.abs(y).max()) * 1e-12, np.finfo(float).tiny)   # as the picker's
    mhz = float(frequency_mhz or 0.) or (400. if isotope == "1H" else 100.)
    residual = y.copy()
    floor = np.zeros_like(y)   # the height a residual peak needs beyond the noise's floor, from the medium's misfit
    subtracted, found = [], []
    maxima = np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] >= FLOOR_SNR * noise)) + 1
    sharp_hz = max(SHARP_HZ, SHARP_TIMES * line_width_hz) if line_width_hz else SHARP_HZ
    taken, narrow = set(), set()   # narrow: lines fitted as one sharp Lorentzian, nothing broad (the residual CHCl3)
    sharp = None   # the maxima no wider than ``sharp_hz``, the same for every residual: measured once
    share = medium_share(x, y, knowns, standard_height, mhz) if isotope == "1H" else None
    mixed = bool(share and share[0] > share[1])   # as ``mixed_medium``
    order = {"nmr solvent": 0, "solvent": 1, "reagent": 2}   # the NMR solvent's residual first: a reagent line never takes it
    for entry in sorted(knowns, key=lambda item: order.get(item.get("role"), 3)):   # one offset per compound, then each line
        listed = (entry.get("lines") or {}).get(isotope, [])   # a record without lines (a sentence alone) takes nothing
        # the residual CHCl3 (listed as a multiplet for the quintet residuals' sake) is a small narrow singlet: it never takes
        # a line of a coupled multiplet, nor its neighbours. Only the residual: a reaction solvent's tall line can be broad
        # with a second top beside it (CH3CN, 7 Hz wide in a mixed medium), and its lines are placed by their whole pattern
        singlet = isotope == "1H" and entry["name"] in {f"residual {name}" for name in SINGLET_RESIDUALS}
        if singlet and sharp is None:
            sharp = np.array([index for index in maxima if _width_hz(x, y, index, mhz) <= sharp_hz], dtype=int)
        offered = sharp if singlet else maxima
        wide = SOLVENT_SEARCH_PPM if entry.get("role") == "solvent" and (mixed or isotope == "13C") else None
        least = ((REAGENT_LEAST * standard_height if standard_height else REAGENT_LEAST_SNR * noise) if entry.get("role") == "reagent"
                 else SOLVENT_LEAST_SNR * noise)
        if len(listed) == 1 and isotope == "1H" and not mixed:   # a one-line compound has no ratio to check: outside a
            reach = offered[(np.abs(x[offered] - listed[0][0]) <= SEARCH_PPM[isotope]) & (y[offered] >= least)]
            offered = reach[np.argsort(np.abs(x[reach] - listed[0][0]))[:1]]   # mixed medium its line is the one nearest its
            # table shift among those tall enough to be it (a crude: acetone's 2.168 taken for CH3CN, whose own
            # line stood at 2.111)
        tops = _lines_found(x, y, offered, listed, isotope, taken, wide)
        if isotope == "1H":
            tops = _in_ratio(x, y, tops, mhz)
        # a compound not in excess, or with fewer than half its lines found, is left to the comparison; so is a one-line
        # compound whose line does not stand far above everything near it (in a crowded aromatic region the tallest line
        # within reach of 7.26 was a product's, 1.8e6 times the noise, not CHCl3's)
        if not tops or 2 * len(tops) < len(listed) or max(y[item[0]] for item in tops) < least:
            continue
        if len(listed) == 1 and isotope == "1H" and not (singlet and mixed):   # in a mixed medium multiplets beside
            top = tops[0][0]                                                   # the residual stand as tall as it
            near = maxima[(np.abs(x[maxima] - x[top]) <= (wide or SEARCH_PPM)[isotope])
                          & (np.abs(x[maxima] - x[top]) * mhz > 3 * MISFIT_HZ)]   # beyond its own foot...
            half = one_bond_j(entry["name"], tops[0][1]) / 2   # ...and off its own 13C satellites (5 % of a broadened CH3CN line)
            near = near[np.abs(np.abs(x[near] - x[top]) * mhz - half) > SATELLITE_SEARCH_HZ + 3.]
            if len(near) and y[top] < LONE_DOMINANCE * y[near].max():
                taken.add(top)   # not subtracted, and no other compound takes it either
                continue
        lines = [item[:2] for item in tops]
        for top, environment, multiplet, _ in tops:   # the other lines of a multiplet the table lists as one shift
            if multiplet and not singlet:
                near = maxima[(np.abs(x[maxima] - x[top]) * mhz <= MULTIPLET_HZ) & (y[maxima] >= MULTIPLET_SHARE * y[top])]
                lines += [(int(index), environment) for index in near if index not in taken and all(index != other for other, _ in lines)]
        for top, environment in lines:
            taken.add(top)
            if all(abs(x[top] - item[0]) >= 1. / mhz for item in found):
                found.append((float(x[top]), environment, entry["name"]))
                if singlet:
                    narrow.add(float(x[top]))
    for entry in knowns:   # the medium found by size: lines the tables do not hold, far taller than the standard
        if entry.get("by_size") and standard_height:
            for index in np.flatnonzero((y >= DOMINANT * standard_height) & (y >= np.roll(y, 1)) & (y > np.roll(y, -1))):
                if all(abs(x[index] - item[0]) > 3. / mhz for item in found):
                    found.append((float(x[index]), "", entry["name"]))
    groups = []
    for line in sorted(found):   # lines whose fits overlap are fitted together
        if groups and line[0] - groups[-1][-1][0] <= 2 * FIT_HZ[isotope] / mhz:
            groups[-1].append(line)
        else:
            groups.append([line])
    for group in groups:
        fitted, _, _ = _fit(x, residual, [line[0] for line in group], mhz, noise, isotope, narrow=narrow, sharp_hz=sharp_hz)
        if isotope == "13C":   # one narrow Lorentzian each: no feet worth fitting, no 13C satellites
            fitted = [(item[0] + item[1], 0., *item[2:]) for item in fitted]
        for (centre, environment, name), parameters in zip(group, fitted):
            shape = _shape(x, parameters)
            satellites = []
            residual = residual - shape
            if isotope == "1H":
                half = one_bond_j(name, environment) / 2 / mhz
                for side in (-half, half):
                    place, satellite = _satellite(x, residual, parameters, parameters[2] + side, mhz)
                    residual = residual - satellite
                    shape = shape + satellite
                    satellites.append(place)
            core = np.abs(x - parameters[2]) * mhz <= 5.
            height = float(parameters[0] + parameters[1] + parameters[6])
            misfit = float(np.max(np.abs(residual[core]))) / max(height, noise) if core.any() else 1.
            subtracted.append({"ppm": float(parameters[2]), "height": height, "owner": name, "environment": environment,
                               "width_hz": float(2 * parameters[3] * mhz), "satellites_ppm": satellites, "misfit": misfit})
            reach = height * np.exp(-.5 * ((x - parameters[2]) * mhz / MISFIT_HZ) ** 2)   # a shoulder is wider than its line
            floor = np.maximum(floor, FLOOR_SNR * misfit * np.maximum(np.abs(shape), reach))
    pedestal = _pedestal(x, residual, subtracted, mhz, noise, isotope)
    hidden = _hidden(x, floor, noise)
    # peaks are picked where they were (``pick`` flattens humps on its own scale, and a peak at the floor beside a solvent
    # was lost when the pedestal changed what it was judged against); their heights are read over the pedestal
    return {"residual": residual - pedestal, "picked_on": residual, "noise": noise, "subtracted": subtracted, "hidden": hidden,
            "misfit": floor, "frequency_mhz": mhz, "pedestal": pedestal, "standard": [tuple(top) for top in standard_tops]}


def _pedestal(x, residual, subtracted, mhz, noise, isotope):
    """The smooth base under the medium's tallest lines (``PEDESTAL_SNR``), within ``PEDESTAL_HZ`` of each: the residual's
    lower envelope on ``PEDESTAL_SCALE_HZ`` (it passes under narrow lines and multiplets, so they stay whole), only where it
    stands ``HUMP_SNR`` times the noise above zero, brought to zero over the last ``PEDESTAL_TAPER_HZ``, and never above
    ``PEDESTAL_SHARE`` of the line's height (a cluster of lines wider than the envelope's scale keeps its own). Measured in 16
    dimethylacetamide-rich tubes: 0.2-0.3 % of the line, 100-300 Hz wide; its integral was read as open multiplets of 5
    to 8 H, and under a product's window it counted as product."""
    pedestal = np.zeros_like(residual)
    lines = [line for line in subtracted   # the medium's own lines, never the residual NMR solvent's (small, among multiplets)
             if isotope == "1H" and line["height"] >= PEDESTAL_SNR * noise and not line["owner"].startswith("residual")]
    if not lines:
        return pedestal
    core = residual < -FLOOR_SNR * noise   # the lines' misfit and over-subtraction do not pull the envelope down
    for line in subtracted:
        core |= np.abs(x - line["ppm"]) * mhz < 3 * MISFIT_HZ
    base = np.maximum(_envelope(x, residual, PEDESTAL_SCALE_HZ / mhz, skip=core) - HUMP_SNR * noise, 0.)
    allowed = np.zeros_like(residual)   # each line's base: within its reach, at most PEDESTAL_SHARE of its height
    for line in lines:
        apart = np.abs(x - line["ppm"]) * mhz
        taper = np.clip((PEDESTAL_HZ - apart) / PEDESTAL_TAPER_HZ, 0., 1.)
        allowed = np.maximum(allowed, PEDESTAL_SHARE * line["height"] * (.5 - .5 * np.cos(np.pi * taper)))
    return np.minimum(base, allowed)


def _satellite(x, residual, parameters, place, mhz):
    """One 13C satellite of a fitted line: its shape (``SATELLITE_SHARE`` of the line) at the place within
    ``SATELLITE_SEARCH_HZ`` of ``place`` that leaves the least residual about it (the one-bond J and the 13C isotope
    shift vary). Returns (place, satellite on x)."""
    near = np.abs(x - place) * mhz <= SATELLITE_SEARCH_HZ + 10.
    if not near.any():
        return float(place), np.zeros_like(x)
    xs, rs = x[near], residual[near]
    best, least = place, np.inf
    for shift in np.arange(-SATELLITE_SEARCH_HZ, SATELLITE_SEARCH_HZ + 1e-9, .1) / mhz:
        trial = SATELLITE_SHARE * _shape(xs, (parameters[0], parameters[1], place + shift, *parameters[3:]))
        cost = float(np.sum((rs - trial) ** 2))
        if cost < least:
            best, least = place + shift, cost
    return float(best), SATELLITE_SHARE * _shape(x, (parameters[0], parameters[1], best, *parameters[3:]))


def _hidden(x, floor, noise):
    """Stretches where the medium's misfit (``floor``: ``FLOOR_SNR`` times each line's misfit, carried out by its own
    shape) passes the noise's floor: [(low, high, floor)], cut where the floor changes by ``FLOOR_STEP``, ``floor`` the
    largest in the stretch plus the noise's floor."""
    order = np.argsort(x)
    xs, fs = x[order], floor[order]
    regions, current = [], None
    for position, value in zip(xs, fs):
        if value <= FLOOR_SNR * noise:
            if current:
                regions.append(current)
            current = None
        elif current and current[3] / FLOOR_STEP <= value <= current[3] * FLOOR_STEP:
            current[1], current[2] = position, max(current[2], value)
        else:
            if current:
                regions.append(current)
            current = [position, position, value, value]
    if current:
        regions.append(current)
    return [(float(low), float(high), float(top + FLOOR_SNR * noise)) for low, high, top, _ in regions]


def _envelope(x, y, width_ppm, skip=None):
    """The lower envelope of ``y`` over ``width_ppm`` (a rolling minimum, then a rolling maximum, then a rolling mean of
    that width): it follows humps wider than ``width_ppm`` and passes under narrower peaks and multiplets. Points in
    ``skip`` (a medium line's misfit zone) do not pull it down; there it is drawn straight across."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

    size = max(3, int(round(width_ppm / max(float(np.median(np.abs(np.diff(x)))), 1e-12))) | 1)
    lowest = minimum_filter1d(np.where(skip, np.inf, y) if skip is not None else y, size, mode="nearest")
    finite = np.isfinite(lowest)
    if not finite.any():
        return np.zeros_like(y)
    places = np.arange(len(y))
    lowest = np.interp(places, places[finite], lowest[finite])
    return uniform_filter1d(maximum_filter1d(lowest, size, mode="nearest"), size, mode="nearest")


def pick(axis, conditioned, isotope, floor=FLOOR_SNR, **options):
    """The residual's peaks (``spectral_screen.scan_spectrum`` at ``floor`` times the noise, with no relative floor) on a copy where
    each hidden region's misfit (its floor beyond the noise's) is taken off every point's size, so the wiggles a tall
    line's misfit leaves are not picked and a peak there is judged by what stands above the misfit; the subtracted medium lines added as peaks of their owners (``"owner"``), so a
    solvent is still seen and found; the hidden regions under ``"hidden_regions"``."""
    from .spectral_screen import scan_spectrum

    x, residual, noise = np.asarray(axis, dtype=float), conditioned["residual"], conditioned["noise"]
    heights = residual   # read over the medium's pedestal; the peaks are found on the residual before it was taken off
    residual = conditioned.get("picked_on", residual)
    extra = conditioned.get("misfit")   # the medium's misfit allowed beyond the noise's floor: a smooth curve (steps would be picked)
    if extra is None:
        extra = np.zeros_like(residual)
    mhz = conditioned.get("frequency_mhz") or (400. if isotope == "1H" else 100.)
    # the envelope is drawn across a medium line's top (its misfit swings both ways) and across negative lines (a DEPTQ's,
    # a phase error's): a rolling minimum that followed them would leave their flanks standing as peaks
    core = residual < -floor * noise
    for line in conditioned["subtracted"]:
        core |= np.abs(x - line["ppm"]) * mhz < 3 * MISFIT_HZ
    # only a real hump is taken off: in plain noise the envelope follows the noise's dips, and taking that off moved
    # peaks at the floor under it (a product's 13C line at S/N 6 in a DMA-rich crude)
    flat = residual - np.maximum(_envelope(x, residual, HUMP_HZ[isotope] / mhz, skip=core) - HUMP_SNR * noise, 0.)
    shrunk = np.sign(flat) * np.maximum(np.abs(flat) - extra, 0.)   # the misfit's wiggles taken away, peaks keep their excess
    scan = scan_spectrum(axis, shrunk, isotope, prominence_snr=floor, **options)
    scan["noise_sigma"] = noise
    scan["prominence_threshold"] = floor * noise
    for peak in scan["peaks"]:
        peak["prominence_snr"] = peak["prominence"] / noise
        if peak.get("source_index") is not None:   # heights read on the residual: the hump and misfit taken off for picking come back
            index = int(peak["source_index"])
            peak["intensity"] = float(heights[index])
            peak["baseline_corrected_intensity"] = float(peak.get("baseline_corrected_intensity", 0.)) + float(heights[index] - shrunk[index])
    experiment_id = options.get("experiment_id") or "spectrum"
    windows = [sorted(window) for window in options.get("excluded_windows") or ()]
    for number, line in enumerate(conditioned["subtracted"]):   # inside an excluded window a medium line is an excluded peak
        (scan["excluded_peaks"] if any(low <= line["ppm"] <= high for low, high in windows) else scan["peaks"]).append({"id": f"medium-{experiment_id}-{number}", "source_index": None, "ppm": line["ppm"],
                              "intensity": line["height"], "baseline_corrected_intensity": line["height"], "prominence": line["height"],
                              "prominence_snr": line["height"] / conditioned["noise"], "owner": line["owner"], "subtracted": True})
    _standard_satellites(scan["peaks"], conditioned, mhz)
    scan["peaks"].sort(key=lambda peak: peak["ppm"])
    scan["hidden_regions"] = [list(region) for region in conditioned["hidden"]]
    scan["medium"] = [{key: line[key] for key in ("ppm", "height", "owner", "environment", "width_hz", "satellites_ppm")}
                      for line in conditioned["subtracted"]]
    scan["parameters"]["conditioned"] = True
    return scan


def _standard_satellites(peaks, conditioned, mhz) -> None:
    """Label as the standard's (``"owner"`` "internal standard", ``"subtracted"``) a picked peak that is one of its lines'
    13C satellites: within ``STANDARD_SATELLITE_HZ`` of half the line's own one-bond J (``one_bond_j`` of its
    environment; mesitylene's CH3: 63 Hz), at most ``STANDARD_SATELLITE_SHARE`` of its height, and its mirror on the other
    side picked too or hidden under the medium. A real compound's peak there stands taller (p-tolunitrile's CH3 at 6 % of
    mesitylene's) or elsewhere (a 15 Hz window took two compounds' small lines at +58 and +73 Hz). Mesitylene's upper CH3
    satellite was left open in all 16 tubes of a screen."""
    hidden = conditioned.get("hidden") or []
    open_peaks = [peak for peak in peaks if not peak.get("subtracted")]

    def covered(ppm):
        return any(low <= ppm <= high for low, high, *_ in hidden) or any(
            abs(line["ppm"] - ppm) * mhz <= 3 * MISFIT_HZ for line in conditioned["subtracted"])
    for line_ppm, height, j in conditioned.get("standard") or ():
        for peak in open_peaks:
            apart = (peak["ppm"] - line_ppm) * mhz
            if abs(abs(apart) - j / 2) > STANDARD_SATELLITE_HZ or peak["intensity"] > STANDARD_SATELLITE_SHARE * height:
                continue
            mirror = line_ppm - apart / mhz
            if covered(mirror) or any(abs((other["ppm"] - mirror) * mhz) <= 3. and other is not peak for other in open_peaks):
                peak.update(owner="internal standard (13C satellite)", subtracted=True)


def inputs(store, experiment) -> dict:
    """What conditioning reads from the store for one 1D spectrum: the tube's medium (``knowns.medium``, in the
    spectrum's NMR solvent) and the measured lines of its internal standard (for the medium found by size)."""
    from .knowns import measured_lines, tube_knowns
    from .knowns import medium as knowns_medium
    from .processing import normalize_solvent

    isotope = experiment["isotopes"][0]
    solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent") or "")
    standard, standard_j = [], []
    for key in tube_knowns(store)["standards"]:
        lines = measured_lines(key, solvent) or {}
        standard = [ppm for ppm, *_ in lines.get(isotope, [])]
        standard_j = [one_bond_j(lines.get("name") or "", environment) for _, environment, *_ in lines.get(isotope, [])]
        if standard:
            break
    try:
        found = knowns_medium(store, experiment.get("sample_id"))
    except Exception:   # a medium that cannot be read: the spectrum is picked at the S/N floor without taking anything away
        found = []
    return {"method": METHOD, "medium": found, "standard_lines": standard, "standard_j": standard_j}


_KEPT = {}       # condition_spectrum's results by (arrays, inputs): the screen, the question and the impurity hints ask the same
KEPT_MOST = 24


def kept(key, make):
    """``make()`` once per ``key`` (the most recent ``KEPT_MOST`` kept): the medium's line fits take seconds per spectrum,
    and one analysis asks for the same spectrum's several times."""
    if key not in _KEPT:
        if len(_KEPT) >= KEPT_MOST:
            _KEPT.pop(next(iter(_KEPT)))
        _KEPT[key] = make()
    return _KEPT[key]


def condition_spectrum(store, axis, data, experiment, given) -> dict:
    """``condition`` for one 1D 1H or 13C spectrum (``experiment``: its record) with ``given`` = ``inputs(...)``; once per
    arrays and inputs (``kept``), and saved in the project's store (``CONDITIONED``) for every other process to read."""
    from .models import input_hash

    if experiment.get("data_hash") and experiment["axes"][0].get("values_hash"):
        key = input_hash({"method": METHOD, "data": experiment["data_hash"], "axis": experiment["axes"][0]["values_hash"],
                          "mhz": experiment["axes"][0].get("frequency_mhz"), "isotope": experiment["isotopes"][0], "given": given})
        return kept(key, lambda: _saved(store, key, experiment["id"], lambda: _condition_spectrum(axis, data, experiment, given)))
    return _condition_spectrum(axis, data, experiment, given)


CONDITIONED = "conditioned-spectrum"   # id: ``condition_spectrum``'s key. The medium's fits take seconds per spectrum (two
# minutes on a crude of ten spectra), and the analysis's process, the window's and each Claude mode's ask for the same


def _saved(store, key, experiment_id, make) -> dict:
    """``make()``'s result for ``key``, read from the store when a process made it before, else made and saved there:
    its arrays as artifacts, the rest as JSON text in the record (``values``: the store sorts a record's keys, and the
    medium's lines are said in their own order; ``tuples`` names the lists of tuples, ``order`` the fields' order). A
    store that cannot be written (an export's snapshot of records) only makes it; a result that cannot be saved (a
    value JSON does not hold, a database locked past its timeout) is returned unsaved."""
    import json
    import sqlite3

    from .store import Store

    if not isinstance(store, Store):
        return make()
    try:
        record = store.get(CONDITIONED, key)
    except KeyError:
        record = None
    if record is not None:
        read = dict(json.loads(record["values"]), **{name: store.read_array(item["array_hash"]) for name, item in record["arrays"].items()})
        for name in record["tuples"]:
            read[name] = [tuple(item) for item in read[name]]
        return {name: read[name] for name in record["order"]}
    result = make()
    arrays = {name: value for name, value in result.items() if isinstance(value, np.ndarray)}
    values = {name: value for name, value in result.items() if name not in arrays}
    try:
        store.put(CONDITIONED, {"id": key, "experiment_id": experiment_id, "method": METHOD, "order": list(result),
                                "values": json.dumps(values, allow_nan=False),
                                "tuples": [name for name, value in values.items() if isinstance(value, list) and value
                                           and all(isinstance(item, tuple) for item in value)],
                                "arrays": {name: {"array_hash": store.write_array(value)} for name, value in arrays.items()}})
    except (TypeError, ValueError, OSError, sqlite3.Error):
        pass
    return result


def _condition_spectrum(axis, data, experiment, given) -> dict:
    from .spectral_screen import noise_sd

    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    isotope = experiment["isotopes"][0]
    coupling = dict(zip(given["standard_lines"], given.get("standard_j") or []))
    found = [(int(np.flatnonzero(np.abs(x - ppm) <= SEARCH_PPM[isotope])[np.argmax(y[np.abs(x - ppm) <= SEARCH_PPM[isotope]])]), coupling.get(ppm, DEFAULT_J))
             for ppm in given["standard_lines"] if (np.abs(x - ppm) <= SEARCH_PPM[isotope]).any()]
    tops = [index for index, _ in found]
    top = max(tops, key=lambda index: y[index]) if tops else None
    mhz = experiment["axes"][0].get("frequency_mhz")
    width = _width_hz(x, y, top, mhz) if top is not None and isotope == "1H" and mhz else None   # the tube's own line width
    result = condition(x, y, isotope, mhz, given["medium"], standard_height=float(y[top]) if top is not None else None,
                       noise=noise_sd(y), experiment_id=experiment["id"], line_width_hz=width,
                       standard_tops=[(float(x[index]), float(y[index]), j) for index, j in found])
    result["axis"] = x
    return result


def medium_share(x, y, medium, standard_height, mhz):
    """(ratio, threshold) of the mixed-medium test on a 1D 1H trace, or None when it cannot be read. With the internal
    standard's tallest line (``standard_height``): the tallest protio reaction-solvent line within ``SOLVENT_SEARCH_PPM``
    of a listed line, over that line's height (``MIXED_TIMES``, about 5 mol per standard; a CH3CN-rich tube: about
    10 vol % in CDCl3). Without it: that line's area per hydrogen over the residual NMR solvent line's (its tallest
    maximum within ``SEARCH_PPM``, one hydrogen), both read ``MIXED_AREA_HZ`` either side (``MIXED_RESIDUAL_TIMES``).
    None without a solvent line, or without a standard and a residual line (a residual not listed, or none in reach):
    no reference to scale the solvent against, so no mixed medium is assumed."""
    mhz = mhz or 400.

    def top(ppm, reach):
        near = np.flatnonzero(np.abs(x - ppm) <= reach)
        return int(near[np.argmax(y[near])]) if len(near) else None

    def area(index):
        near = np.abs(x - x[index]) * mhz <= MIXED_AREA_HZ
        return abs(float(np.trapezoid(np.clip(y[near], 0., None), x[near])))

    solvent = [(index, line[3] if len(line) > 3 else None) for entry in medium if entry.get("role") == "solvent"
               for line in (entry.get("lines") or {}).get("1H", []) for index in [top(line[0], SOLVENT_SEARCH_PPM["1H"])] if index is not None]
    if not solvent:
        return None
    if standard_height:
        return max(float(y[index]) for index, _ in solvent) / standard_height, MIXED_TIMES
    residual = [index for entry in medium if entry.get("role") == "nmr solvent"
                for line in (entry.get("lines") or {}).get("1H", []) for index in [top(line[0], SEARCH_PPM["1H"])] if index is not None]
    counted = [area(index) / hydrogens for index, hydrogens in solvent if hydrogens]
    if not residual or not counted:
        return None
    return max(counted) / max(max(area(index) for index in residual), np.finfo(float).tiny), MIXED_RESIDUAL_TIMES


def mixed_medium(store, experiments, conditions) -> bool:
    """Whether the tube is a mixed medium (``medium_share`` on its 1D 1H spectrum): a protio reaction solvent is a real
    share of the medium, and measured shifts move more between tubes. One answer for conditioning's solvent search, the
    screen's measured-library widths and the residual NMR solvent's reach. Kept per spectrum and inputs (``kept``): a
    comparison found in the cache reads no spectrum again."""
    from .models import input_hash

    for experiment in experiments:
        given = conditions.get(experiment["id"])
        if not given or experiment.get("isotopes") != ["1H"]:
            continue

        def read(experiment=experiment, given=given):
            x = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
            y = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
            tops = [float(y[near].max()) for near in (np.abs(x - ppm) <= SEARCH_PPM["1H"] for ppm in given["standard_lines"]) if near.any()]
            share = medium_share(x, y, given["medium"], max(tops) if tops else None, experiment["axes"][0].get("frequency_mhz"))
            return bool(share and share[0] > share[1])
        return kept(input_hash({"method": METHOD, "mixed": True, "data": experiment["data_hash"], "axis": experiment["axes"][0]["values_hash"],
                                "mhz": experiment["axes"][0].get("frequency_mhz"), "given": given}), read)
    return False


def line_shape(axis, data, solvent, frequency_mhz, at=None) -> dict | None:
    """The line shape of a 1D 1H spectrum, read on its residual NMR solvent line when that is a singlet (``SINGLET_RESIDUALS``): ``{"on", "ppm", "width_hz" (full width
    at half height, read off the points), "shoulder" (a second top of ``SHOULDER_SHARE`` within ``SHOULDER_HZ``, from the
    narrow + shoulder fit), "poor"}``. Poor shim gives broad, lopsided lines that window integrals undercount (up to
    30 % in a column fraction); None when the solvent's line is not found. ``at``: where conditioning found the residual
    line (its fitted medium line), read within 2 Hz of it; the tallest point near the table's shift was an aromatic
    multiplet's line in a crude whose scale a co-solvent moved (CHCl3 at 7.32), and its 2.8 Hz doubled every window."""
    from .processing import RESIDUAL_1H, normalize_solvent
    from .spectral_screen import noise_sd

    solvent = normalize_solvent(solvent or "")
    if solvent not in SINGLET_RESIDUALS or solvent not in RESIDUAL_1H or not frequency_mhz:
        return None
    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    near = np.flatnonzero(np.abs(x - RESIDUAL_1H[solvent]) <= SEARCH_PPM["1H"] if at is None else np.abs(x - at) * frequency_mhz <= 2.)
    noise = noise_sd(y)
    if not len(near) or y[near].max() < 50 * noise:
        return None
    top = int(near[np.argmax(y[near])])
    half = y[top] / 2
    sides = []
    for direction in (-1, 1):
        index = top
        while 0 < index < len(y) - 1 and y[index] > half:
            index += direction
        inner = index - direction
        sides.append(x[inner] + (x[index] - x[inner]) * (y[inner] - half) / (y[inner] - y[index]) if y[inner] != y[index] else x[index])
    width = abs(sides[1] - sides[0]) * frequency_mhz
    fitted, _, _ = _fit(x, y, [float(x[top])], frequency_mhz, noise)
    narrow, _, _, _, _, _, shoulder, offset, _ = fitted[0] if fitted else (1., 0., 0., 0., 0., 0., 0., 0., 0.)
    lopsided = bool(shoulder >= SHOULDER_SHARE * max(narrow, 1e-300) and abs(offset) * frequency_mhz >= .8)
    return {"on": f"residual {solvent}", "ppm": float(x[top]), "width_hz": float(width), "shoulder": lopsided,
            "poor": bool(width > POOR_WIDTH_HZ or lopsided)}
