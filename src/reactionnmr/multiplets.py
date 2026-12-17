"""First-order multiplets read from fitted lines: grouping, J values and relative integrals, without Mnova."""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from .comparison import split_lines
from .deconvolution import fit_lines

METHOD = "line-fit-multiplets-v1"
GAP_HZ = 18.5        # lines further apart than the largest common H-H coupling start a new multiplet
SMALL_LINE = .03     # lines below this fraction of the tallest line near them are not part of its multiplet
STRONG_LINE = .15    # when the weaker lines spoil a pattern, the lines above this fraction are read alone
MOST_LINES = 16
NAMES = {1: "d", 2: "t", 3: "q", 4: "quint", 5: "sext", 6: "sept"}


def first_order(positions_hz, heights, tolerance_hz):
    """(pattern name, J values in Hz) of the simplest first-order multiplet that reproduces these lines, or ("m", []).

    Every coupling of a first-order multiplet is the distance from its outermost line to another line,
    and the couplings add up to its width; a candidate must reproduce the line count, the positions
    (within the tolerance) and the relative heights (within a quarter of the total), and the one with the
    closest heights, then the fewest couplings, is kept.
    """
    positions, heights = np.asarray(positions_hz, dtype=float), np.asarray(heights, dtype=float)
    if len(positions) == 1:
        return "s", []
    if not 2 <= len(positions) <= MOST_LINES:
        return "m", []
    positions = positions - positions[0]
    spread, distances = positions[-1], positions[1:7]
    trials = [list(js) for count in range(1, 5) for js in combinations_with_replacement(distances, count)
              if abs(sum(js) - spread) <= tolerance_hz]
    trials += [[spread / count] * count for count in (5, 6) if len(positions) == count + 1]
    best = None
    for js in trials:
        expected = split_lines(spread / 2, [float(j) for j in js], 1.)   # with a frequency of 1 the positions stay in Hz
        if len(expected) != len(positions):
            continue
        where, weights = np.array([line[0] for line in expected]), np.array([line[1] for line in expected])
        error = float(np.abs(where - positions).max())
        uneven = float(np.abs(heights / heights.sum() - weights / weights.sum()).max())
        if error > tolerance_hz or uneven > .25:
            continue
        # A 1:3:3:1 quartet has the line positions of a doublet of doublets; the heights tell them apart.
        if best is None or (round(uneven, 2), len(js), error) < best[:3]:
            best = (round(uneven, 2), len(js), error, sorted(js, reverse=True))
    if best is None:
        return "m", []
    groups = []   # equal couplings read as one letter: two 7 Hz couplings are a triplet
    for j in best[3]:
        if groups and groups[-1][0] - j <= 2 * tolerance_hz:
            groups[-1].append(j)
        else:
            groups.append([j])
    if any(len(group) not in NAMES for group in groups):
        return "m", []
    return "".join(NAMES[len(group)] for group in groups), [float(np.mean(group)) for group in groups for _ in group]


def _chains(lines, frequency_mhz):
    chains = []
    for line in lines:
        if chains and (line["ppm"] - chains[-1][-1]["ppm"]) * frequency_mhz <= GAP_HZ:
            chains[-1].append(line)
        else:
            chains.append([line])
    return chains


def _groups(lines, frequency_mhz):
    """(lines of one multiplet, small lines lying inside it) pairs.

    Lines within 18.5 Hz of each other are chained. Within a chain, only lines of at least 3% of
    its tallest line are chained again into multiplets, so that a strong multiplet is not joined to
    its neighbours by weak lines between them; the weak lines outside it are grouped on their own.
    """
    groups = []
    for chain in _chains(lines, frequency_mhz):
        tallest = max(line["height"] for line in chain)
        rest = [line for line in chain if line["height"] < SMALL_LINE * tallest]
        for main in _chains([line for line in chain if line["height"] >= SMALL_LINE * tallest], frequency_mhz):
            inside = [line for line in rest if main[0]["ppm"] <= line["ppm"] <= main[-1]["ppm"]]
            rest = [line for line in rest if not main[0]["ppm"] <= line["ppm"] <= main[-1]["ppm"]]
            groups.append((main, inside))
        if rest:
            groups += _groups(rest, frequency_mhz)
    return sorted(groups, key=lambda group: group[0][0]["ppm"])


def _pattern(main, frequency_mhz, tolerance):
    """Name the multiplet; when its weaker lines spoil a pattern, read the stronger lines alone."""
    def read(lines):
        return first_order([line["ppm"] * frequency_mhz for line in lines], [line["height"] for line in lines], tolerance)

    category, couplings = read(main)
    tallest = max(line["height"] for line in main)
    strong = [line for line in main if line["height"] >= STRONG_LINE * tallest]
    if category != "m" or len(strong) == len(main):
        return category, couplings, main
    category, couplings = read(strong)
    if category == "m":
        return "m", [], main
    # A weak line one coupling beyond the pattern is its own outer line (a sextet's, a septet's), not a neighbour.
    beyond = [(strong[0]["ppm"] * frequency_mhz - j, strong[-1]["ppm"] * frequency_mhz + j) for j in set(couplings)] or \
        [(strong[0]["ppm"] * frequency_mhz, strong[0]["ppm"] * frequency_mhz)]
    for line in main:
        if line not in strong and any(abs(line["ppm"] * frequency_mhz - place) <= 2 * tolerance for pair in beyond for place in pair):
            return "m", [], main
    return category, couplings, strong


def measure(axis, data, frequency_mhz, fit=None):
    """Lines and multiplets of a 1D 1H spectrum, in the shape ``experimental_splitting.qualify_multiplets`` reads.

    Lines come from ``deconvolution.fit_lines`` (``fit``: its result for these arrays, made already) and are grouped by
    ``_groups``; each group is named by ``first_order``. A range of overlapping multiplets therefore comes out as one "m".
    ``fitted_area`` is the summed area of a multiplet's fitted lines, tails included.
    """
    fit = fit if fit is not None else fit_lines(axis, data, frequency_mhz)
    step_hz = float(np.median(np.abs(np.diff(axis)))) * frequency_mhz
    tolerance = max(.4, 2 * step_hz)
    lines = [dict(line, id=f"line-{index}") for index, line in enumerate(fit["lines"])]
    groups = _groups(lines, frequency_mhz)
    multiplets = []
    for index, (main, inside) in enumerate(groups):
        category, couplings, read = _pattern(main, frequency_mhz, tolerance)
        pad = max(3 * max(line["width_ppm"] for line in main), .004)
        low, high = main[0]["ppm"] - pad, main[-1]["ppm"] + pad
        if index:   # never reach into the neighbouring multiplet
            low = max(low, (groups[index - 1][0][-1]["ppm"] + main[0]["ppm"]) / 2)
        if index + 1 < len(groups):
            high = min(high, (main[-1]["ppm"] + groups[index + 1][0][0]["ppm"]) / 2)
        centre = ((read[0]["ppm"] + read[-1]["ppm"]) / 2 if category != "m"
                  else float(np.average([line["ppm"] for line in main], weights=[line["area"] for line in main])))
        multiplets.append({"id": f"multiplet-{index}", "ppm": centre, "range_ppm": [low, high], "category": category,
                           "couplings_hz": couplings, "peak_ids": [line["id"] for line in read],
                           "line_count": len(main) + len(inside),
                           "fitted_area": float(sum(line["area"] for line in main + inside))})
    return {"method": METHOD, "line_fit": {key: fit[key] for key in ("method", "noise_sigma", "line_width_ppm",
                                                                    "residual_fraction", "parameters")},
            "peaks": lines, "multiplets": multiplets,
            "parameters": {"gap_hz": GAP_HZ, "small_line_fraction": SMALL_LINE, "strong_line_fraction": STRONG_LINE,
                           "tolerance_hz": tolerance}}


PEEL_UNEVEN = .1     # a multiplet read out of a crowded stretch keeps its relative line heights this close to the binomial ones
BROAD_WIDTHS = 4.    # a line this many typical widths wide is a hump (water, OH, a baseline roll), not a line of a multiplet
SEXTET_INNER = (1., 2., 2., 1.)   # the four inner lines of a 1:5:10:10:5:1 sextet, whose outer lines are a tenth of them


def _uneven(heights, weights):
    heights, weights = np.asarray(heights, dtype=float), np.asarray(weights, dtype=float)
    return float(np.abs(heights / heights.sum() - weights / weights.sum()).max())


def _peeled(chain, frequency_mhz, tolerance):
    """Equally spaced runs of three to seven lines with binomial heights, taken out of a chain of overlapping
    multiplets, the longest run first: ``([(lines, J)], lines left over)``."""
    from math import comb

    hz, left, found = [line["ppm"] * frequency_mhz for line in chain], set(range(len(chain))), []
    while len(left) >= 3:
        best = None
        for first in sorted(left):
            for second in sorted(left):
                spacing = hz[second] - hz[first]
                if second <= first or not 2 * tolerance <= spacing <= GAP_HZ:
                    continue
                run = [first, second]
                while len(run) < 7:
                    rest = [index for index in left if index not in run]
                    following = min(rest, key=lambda index: abs(hz[index] - hz[first] - len(run) * spacing), default=None)
                    if following is None or abs(hz[following] - hz[first] - len(run) * spacing) > tolerance:
                        break
                    run.append(following)
                for count in range(len(run), 2, -1):
                    uneven = _uneven([chain[index]["height"] for index in run[:count]], [comb(count - 1, k) for k in range(count)])
                    if uneven <= PEEL_UNEVEN and (best is None or (count, -uneven) > best[:2]):
                        best = (count, -uneven, run[:count], (hz[run[count - 1]] - hz[first]) / (count - 1))
        if best is None:
            break
        found.append(([chain[index] for index in best[2]], best[3]))
        left -= set(best[2])
    return found, [chain[index] for index in sorted(left)]


def read(lines, frequency_mhz, tolerance_hz, width_hz):
    """First-order multiplets among fitted lines (``fit_lines``), read as an analyst pairs lines by their spacing, so
    that a triplet standing in a crowded stretch is still a triplet. ``measure`` chains every line within 18.5 Hz of
    the next into one multiplet and calls a chain of several multiplets "m"; here such a chain is taken apart.

    - Lines closer than one typical line width (``width_hz``) are one line with their summed area: a shoulder, or the
      fit's patch on a line that is not Lorentzian. A line ``BROAD_WIDTHS`` typical widths wide is listed on its own
      as "br" and takes no part in a pattern.
    - A chain that is one first-order pattern (``first_order``) is that multiplet. From any other chain, runs of three
      to seven equally spaced lines with binomial heights (within ``PEEL_UNEVEN``) are taken out, the longest first;
      two such runs of one pattern, coupling and area (within a fifth) are one multiplet with a further doublet
      coupling; what is left is read by ``first_order`` again, chain by chain.
    - Four lines in 1:2:2:1 fit the inner lines of a sextet better than a 1:3:3:1 quartet: ``sextet_inner`` is then
      True and the area is raised by the two outer lines' sixteenth.

    Returns rows ``{"id", "ppm", "range_ppm", "category", "couplings_hz", "integral" (summed fitted area), "height"
    (its tallest line), "line_ppm", "line_height", "line_area"}``, highest shift last, as ``measure`` orders them.
    """
    broad = [line for line in lines if line["width_ppm"] * frequency_mhz > BROAD_WIDTHS * width_hz]
    merged = []
    for line in sorted((line for line in lines if line not in broad), key=lambda line: line["ppm"]):
        if merged and (line["ppm"] - merged[-1]["last"]) * frequency_mhz < width_hz:
            area = merged[-1]["area"] + line["area"]
            merged[-1].update(ppm=(merged[-1]["ppm"] * merged[-1]["area"] + line["ppm"] * line["area"]) / area, area=area,
                              height=max(merged[-1]["height"], line["height"]), last=line["ppm"])
        else:
            merged.append(dict(line, last=line["ppm"]))
    def taken_apart(chain):   # [(lines, category, couplings)]
        category, couplings = first_order([line["ppm"] * frequency_mhz for line in chain], [line["height"] for line in chain], tolerance_hz)
        if category != "m":
            return [(chain, category, couplings)]
        category, couplings, strong = _pattern(chain, frequency_mhz, tolerance_hz)   # its strong lines alone
        if category != "m":
            rest = [line for line in chain if line not in strong]
            return [(strong, category, couplings)] + [item for piece in _chains(rest, frequency_mhz) for item in taken_apart(piece)]
        runs, rest = _peeled(chain, frequency_mhz, tolerance_hz)
        if not runs:
            return [(chain, "m", [])]
        paired = []
        for run, spacing in sorted(runs, key=lambda item: item[0][0]["ppm"]):
            category, couplings = NAMES[len(run) - 1], [spacing] * (len(run) - 1)
            area, centre = sum(line["area"] for line in run), (run[0]["ppm"] + run[-1]["ppm"]) / 2
            twin = next((item for item in paired if item[1] == category and abs(item[2][0] - spacing) <= tolerance_hz
                         and abs(sum(line["area"] for line in item[0]) - area) <= .2 * area
                         and (centre - (item[0][0]["ppm"] + item[0][-1]["ppm"]) / 2) * frequency_mhz <= GAP_HZ), None)
            if twin is None:
                paired.append((run, category, couplings))
                continue
            split = (centre - (twin[0][0]["ppm"] + twin[0][-1]["ppm"]) / 2) * frequency_mhz
            paired[paired.index(twin)] = (sorted(twin[0] + run, key=lambda line: line["ppm"]),
                                          ("d" + category) if split > spacing else (category + "d"), sorted(couplings + [split], reverse=True))
        return paired + [item for piece in _chains(rest, frequency_mhz) for item in taken_apart(piece)]

    found = [item for chain in _chains(merged, frequency_mhz) for item in taken_apart(chain)]
    rows = []
    for index, (group, category, couplings) in enumerate(sorted(found, key=lambda item: item[0][0]["ppm"])):
        area, inner = sum(line["area"] for line in group), False
        if category == "q" and _uneven([line["height"] for line in group], SEXTET_INNER) < _uneven([line["height"] for line in group], (1, 3, 3, 1)):
            area, inner = area * 32 / 30, True
        pad = width_hz / frequency_mhz
        centre = ((group[0]["ppm"] + group[-1]["ppm"]) / 2 if category != "m"
                  else float(np.average([line["ppm"] for line in group], weights=[line["area"] for line in group])))
        rows.append({"id": f"read-{index}", "ppm": centre, "range_ppm": [group[0]["ppm"] - pad, group[-1]["ppm"] + pad],
                     "category": category, "couplings_hz": couplings, "integral": float(area), "sextet_inner": inner,
                     "height": max(line["height"] for line in group), "line_ppm": [line["ppm"] for line in group],
                     "line_height": [line["height"] for line in group], "line_area": [line["area"] for line in group]})
    rows += [{"id": f"read-broad-{index}", "ppm": line["ppm"], "range_ppm": [line["ppm"] - line["width_ppm"], line["ppm"] + line["width_ppm"]],
              "category": "br", "couplings_hz": [], "integral": line["area"], "sextet_inner": False, "height": line["height"],
              "line_ppm": [line["ppm"]], "line_height": [line["height"]], "line_area": [line["area"]]} for index, line in enumerate(broad)]
    return sorted(rows, key=lambda row: row["ppm"])


def peak_list(rows, frequency_mhz, solvent_label=""):
    """Journal-style 1H listing of measured multiplets, highest shift first, integrals relative to the largest (= 1.00)."""
    largest = max((row["integral"] for row in rows), default=0.) or 1.
    items = []
    for row in sorted(rows, key=lambda row: -row["ppm"]):
        low, high = row["range_ppm"]
        where = f"{high:.2f}–{low:.2f}" if row["category"] == "m" else f"{row['ppm']:.2f}"
        js = sorted({round(abs(j), 1) for j in row["couplings_hz"]}, reverse=True)
        coupling = f", J = {', '.join(f'{j:.1f}' for j in js)} Hz" if js else ""
        items.append(f"{where} ({row['category']}{coupling}, {row['integral'] / largest:.2f})")
    return f"¹H NMR ({frequency_mhz:.0f} MHz{', ' + solvent_label if solvent_label else ''}) δ " + ", ".join(items) + "."
