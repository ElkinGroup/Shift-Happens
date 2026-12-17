"""First-order multiplets fitted to a stretch of a 1D spectrum, with a chosen number of couplings each.

The number of vicinal neighbours of a hydrogen is read from where the residual stops falling as couplings are added:
an independent analysis of a 1H-only reaction told a CH with four neighbours from one with three this way (two
overlapped multiplets; four couplings each left 8.5 noise units, three left 18 to 22), which decided between isomers
that share every shift. Its own fit took 80 s to over two minutes; this one is bounded by a time it is given.

A multiplet with couplings J1..Jn is 2^n Lorentzian lines of equal area at the centre plus and minus each J/2; every
line of a fit has one width. Areas and a straight baseline are linear and solved exactly at each step (variable
projection), so the search runs over centres, couplings and the width only.
"""
from __future__ import annotations

J_RANGE = (.8, 18.)      # Hz: a coupling a first-order 1H multiplet shows
WIDTH_RANGE = (.15, 3.)  # Hz: half width at half height of a line
MOST_STARTS = 400        # starts of one model, when time allows
LEAST_STARTS = 60        # starts of one model before the search may stop early, and
STEADY_STARTS = 60       # starts in a row that did not lower the best rms by more than IMPROVED: the search has settled
IMPROVED = .01
FILL = (1., 2.5)         # Hz: a coupling a smaller model's fit lacks is filled with these, or one it already has
SAME_HZ = .4            # two solutions whose couplings and centres agree this closely are one
NEAR_BEST = 1.1          # solutions within this factor of the best rms count as fitting as well


_LAYOUTS = {}


def _layout(counts):
    """For a model (``counts``: couplings of each multiplet), three matrices over all its lines: which multiplet's
    centre each line sits at, its offset (+-1/2 of each of that multiplet's couplings) and the share it holds of its
    multiplet's column (1 / 2^n). Every line of a model is then one array (a fit computes some 60,000 models)."""
    from itertools import product

    import numpy as np

    counts = tuple(counts)
    if counts not in _LAYOUTS:
        lines = sum(2 ** count for count in counts)
        at, offsets, shares = np.zeros((lines, len(counts))), np.zeros((lines, sum(counts))), np.zeros((lines, len(counts)))
        row, column = 0, 0
        for index, count in enumerate(counts):
            signs = np.array(list(product((-.5, .5), repeat=count)), dtype=float).reshape(2 ** count, count)
            at[row:row + 2 ** count, index] = 1.
            offsets[row:row + 2 ** count, column:column + count] = signs
            shares[row:row + 2 ** count, index] = 1. / 2 ** count
            row, column = row + 2 ** count, column + count
        _LAYOUTS[counts] = at, offsets, shares
    return _LAYOUTS[counts]


def _columns(x, counts, values):
    """One column per multiplet (unit area), then the straight baseline's two, for the centres, couplings and width
    ``values``."""
    import numpy as np

    k = len(counts)
    at, offsets, shares = _layout(counts)
    lines = at @ values[:k] + offsets @ values[k:-1]
    width = values[-1]
    columns = np.empty((len(x), k + 2))
    columns[:, :k] = ((width / np.pi) / ((x[:, None] - lines[None, :]) ** 2 + width ** 2)) @ shares
    columns[:, k] = 1.
    columns[:, k + 1] = x - x.mean()
    return columns


def _solve(x, y, counts, values):
    """(areas, residual) of the model whose centres, couplings and width are ``values``."""
    import numpy as np

    k = len(counts)
    columns = _columns(x, counts, values)
    amounts, *_ = np.linalg.lstsq(columns, y, rcond=None)
    if (amounts[:k] < 0).any():   # a multiplet of negative area explains nothing: fitted without it
        keep = [index for index in range(columns.shape[1]) if index >= k or amounts[index] >= 0]
        part, *_ = np.linalg.lstsq(columns[:, keep], y, rcond=None)
        amounts = np.zeros(columns.shape[1])
        amounts[keep] = part
    return amounts[:k], y - columns @ amounts


def _filled(counts, smaller):
    """Starts for a model from the best fits of smaller ones: every earlier model (``smaller``: (counts, values)) with
    as many multiplets and no more couplings in any of them, each missing coupling filled from ``FILL`` and that
    multiplet's own couplings. A model's best fit is mostly a smaller one's with a coupling added (a 2 + 2 fit and
    about 1 Hz more on each multiplet), which random starts find late or not at all."""
    from itertools import combinations_with_replacement, product

    import numpy as np

    k, starts = len(counts), []
    for other, values in smaller:
        if len(other) != k or tuple(other) == tuple(counts) or any(o > c for o, c in zip(other, counts)):
            continue
        rest, at, options = list(values[k:-1]), 0, []
        for o, c in zip(other, counts):
            own = rest[at:at + o]
            at += o
            fill = sorted({*FILL, *(round(j, 1) for j in own)})
            options.append([own + list(pad) for pad in combinations_with_replacement(fill, c - o)])
        for choice in product(*options):
            starts.append(np.array(list(values[:k]) + [j for js in choice for j in js] + [values[-1]]))
    return starts


def fit(x_hz, y, noise: float, counts, seconds: float = 3., seed: int = 0, smaller=()) -> dict:
    """The best fit of ``len(counts)`` multiplets with ``counts[i]`` couplings each to ``y`` over ``x_hz`` (ascending).

    ``{"rms" (of what is left, in units of ``noise``), "multiplets": [{"centre_hz", "couplings_hz" (largest first),
    "area"}], "width_hz" (full width at half height), "starts", "solutions" (distinct fits within ``NEAR_BEST`` of the
    best rms: more than one means the couplings are not pinned down), "values" (the best fit's centres, couplings and
    width, as ``smaller`` takes them), "cut" (``seconds`` ran out before the search settled: a rerun may differ)}``.

    The first starts are the best fits of ``smaller`` models filled out (``_filled``); then couplings from the
    spacings between the stretch's maxima and at random, centres around the stretch's centre of mass (two
    multiplets: of its lower and upper half), from ``seed``. The search stops after ``MOST_STARTS``, or once it has
    settled (``LEAST_STARTS`` and every filled start done, and the last ``STEADY_STARTS`` did not lower the best rms by
    more than ``IMPROVED``). Both count starts, not seconds, so the same request gives the same answer every run;
    ``seconds`` is only a ceiling."""
    import time

    import numpy as np
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks

    x, y = np.asarray(x_hz, dtype=float), np.asarray(y, dtype=float)
    counts, k = [int(count) for count in counts], len(counts)
    random = np.random.default_rng(seed)
    above = np.clip(y - np.percentile(y, 10), 0., None)
    order = np.cumsum(above) / (above.sum() or 1.)
    homes = [float(np.interp((2 * index + 1) / (2 * k), order, x)) for index in range(k)]   # centres of mass of k equal shares
    tops, _ = find_peaks(y, prominence=3 * noise)
    spacings = sorted({round(float(abs(x[a] - x[b])), 2) for a in tops for b in tops if J_RANGE[0] <= abs(x[a] - x[b]) <= J_RANGE[1]})
    low = np.array([x[0]] * k + [J_RANGE[0]] * sum(counts) + [WIDTH_RANGE[0]])
    high = np.array([x[-1]] * k + [J_RANGE[1]] * sum(counts) + [WIDTH_RANGE[1]])
    filled = _filled(counts, smaller)
    least = max(LEAST_STARTS, len(filled) + 1)
    found, deadline, starts, best, steady, cut = [], time.monotonic() + seconds, 0, None, 0, False
    while starts < MOST_STARTS and not (starts >= least and steady >= STEADY_STARTS and found):
        if found and time.monotonic() >= deadline:
            cut = True
            break
        starts += 1
        steady += 1
        if starts <= len(filled):
            first = np.clip(filled[starts - 1], low + 1e-6, high - 1e-6)
        else:
            draw = [float(random.choice(spacings)) if spacings and random.random() < .7 else float(random.uniform(*J_RANGE)) for _ in range(sum(counts))]
            first = np.clip(np.array([home + random.normal(0., 1.5) for home in homes] + draw + [float(random.uniform(.5, 1.5))]), low + 1e-6, high - 1e-6)
        try:
            result = least_squares(lambda values: _solve(x, y, counts, values)[1], first, bounds=(low, high), max_nfev=60 + 15 * len(first))
        except ValueError:
            continue
        areas, left = _solve(x, y, counts, result.x)
        found.append((float(np.sqrt(np.mean(left ** 2)) / noise), result.x, areas))
        if best is None or found[-1][0] < best * (1 - IMPROVED):
            best, steady = found[-1][0], 0
    found.sort(key=lambda entry: entry[0])
    rms, values, areas = found[0]

    def said(values, areas):
        rest, at, made = values[k:-1], 0, []
        for index, count in enumerate(counts):
            made.append({"centre_hz": float(values[index]), "couplings_hz": sorted((float(j) for j in rest[at:at + count]), reverse=True), "area": float(areas[index])})
            at += count
        return sorted(made, key=lambda item: -item["centre_hz"])

    def key(values, areas):
        return [number for item in said(values, areas) for number in [item["centre_hz"]] + item["couplings_hz"]]

    distinct = []
    for other_rms, other, other_areas in found:
        if other_rms > NEAR_BEST * rms:
            break
        mine = key(other, other_areas)
        if not any(max(abs(a - b) for a, b in zip(mine, seen)) <= SAME_HZ for seen in distinct):
            distinct.append(mine)
    return {"rms": rms, "multiplets": said(values, areas), "width_hz": 2 * float(values[-1]), "starts": starts, "solutions": len(distinct),
            "values": [float(v) for v in values], "cut": cut}
