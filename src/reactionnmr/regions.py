"""The amounts a 1D 1H spectrum allows, compound by compound, when signals overlap (prototype).

Each compound has one amount, so each of its proton groups needs area in proportion to its protons. A group may spread
its area over the peaks within its prediction error (``max_z`` standard deviations), and several compounds may share
one peak: a peak's area caps what is placed on it. Nothing is claimed whole or not at all, so a singlet or an
unresolved multiplet is used like any other peak.

Two steps, both linear programs:
1. The least area no candidate can explain (``unexplained``), over all amounts.
2. For each compound, its lowest and highest share of the candidates' moles among the solutions that leave no more
   than that, plus ``allowance`` of the total area, unexplained.

Step 2 is the two-region check made joint: a compound that alone can reach some peak must be there for that peak's
area to be explained, and the amount that peak sets must then fit every other group of the compound. A compound that
nothing forces stays able to be absent (its low share 0); one whose groups find too little area cannot be more than
those peaks allow (its high share).
"""
from __future__ import annotations

import numpy as np


def _reach(group, peaks, max_z):
    """Peaks a group may draw from: the predicted shift within ``max_z`` of its sd of the peak's edges."""
    z = np.maximum(0., np.maximum(peaks["low"] - group["ppm"], group["ppm"] - peaks["high"])) / max(group["sd"], 1e-6)
    return np.flatnonzero(z <= max_z)


def bounds(components, peaks, *, max_z=3., tolerance=.15, allowance=.02, hidden=0., unit=None):
    """``{"low", "high"}`` (share of the candidates' moles per id; with ``unit``, mol per mol of that compound, the
    high ``inf`` where the unit compound itself could be absent), ``unexplained`` (area left, of the total), and
    ``forced`` (ids whose low share is above zero). ``peaks``: ``joint_fit.find_peaks``'s output (areas summing to
    about one). ``tolerance``: the fraction a peak's integral may be off. ``hidden``: the area a group may lack (a
    line under the detection threshold)."""
    from scipy.optimize import linprog

    ids = [component["id"] for component in components]
    areas = np.asarray(peaks["area"], dtype=float)
    groups = [(index, group, _reach(group, peaks, max_z)) for index, component in enumerate(components) for group in component["groups"]]
    flows = [(row, int(peak)) for row, (_, _, reach) in enumerate(groups) for peak in reach]
    n, nf, ng, npk = len(ids), len(flows), len(groups), len(areas)
    # variables: amounts (n), flows (nf), a group's missing area (ng), a peak's unexplained area (npk)
    size = n + nf + ng + npk
    flow_at, missing_at, open_at = n, n + nf, n + nf + ng
    equal, equal_rhs = np.zeros((ng, size)), np.zeros(ng)
    for row, (index, group, _) in enumerate(groups):   # placed + missing = protons x amount
        equal[row, index] = -group["protons"]
        equal[row, missing_at + row] = 1.
    for column, (row, peak) in enumerate(flows):
        equal[row, flow_at + column] = 1.
    upper, upper_rhs = [], []
    for peak in range(npk):
        placed = np.zeros(size)
        for column, (_, where) in enumerate(flows):
            if where == peak:
                placed[flow_at + column] = 1.
        upper.append(placed.copy())                    # placed <= area (1 + tolerance)
        upper_rhs.append(areas[peak] * (1 + tolerance))
        placed[open_at + peak] = 1.                    # placed + unexplained >= area (1 - tolerance)
        upper.append(-placed)
        upper_rhs.append(-areas[peak] * (1 - tolerance))
    upper, upper_rhs = np.asarray(upper), np.asarray(upper_rhs)
    box = [(0, None)] * (n + nf) + [(0, hidden)] * ng + [(0, None)] * npk
    least = np.zeros(size)
    least[open_at:] = 1.
    first = linprog(least, A_ub=upper, b_ub=upper_rhs, A_eq=equal, b_eq=equal_rhs, bounds=box, method="highs")
    if first.status != 0:
        return {"low": dict.fromkeys(ids, 0.), "high": dict.fromkeys(ids, 0.), "unexplained": None, "forced": [], "status": first.message}
    limit = float(first.fun) + allowance
    # shares of moles: x / sum(amounts) is linear after scaling every variable by t = 1 / sum(amounts) (Charnes-Cooper)
    scaled_upper = np.hstack([np.vstack([upper, least]), -np.append(upper_rhs, limit)[:, None]])
    norm = np.zeros(size + 1)   # the denominator scaled to 1: the summed amounts, or the unit compound's amount
    if unit is None:
        norm[:n] = 1.
    else:
        norm[ids.index(unit)] = 1.
    scaled_equal = np.vstack([np.hstack([equal, -equal_rhs[:, None]]), norm])
    scaled_rhs = np.append(np.zeros(ng), 1.)
    scaled_box = [(0, None)] * (n + nf) + [(0, None)] * ng + [(0, None)] * npk + [(0, None)]
    cap = np.zeros(size + 1)   # missing area <= hidden x t
    rows = []
    for row in range(ng):
        line = cap.copy()
        line[missing_at + row], line[-1] = 1., -hidden
        rows.append(line)
    scaled_upper = np.vstack([scaled_upper, rows]) if rows else scaled_upper
    scaled_rhs_upper = np.zeros(len(scaled_upper))
    low, high = {}, {}
    for index, identifier in enumerate(ids):
        for sign, into in ((1., low), (-1., high)):
            goal = np.zeros(size + 1)
            goal[index] = sign
            found = linprog(goal, A_ub=scaled_upper, b_ub=scaled_rhs_upper, A_eq=scaled_equal, b_eq=scaled_rhs,
                            bounds=scaled_box, method="highs")
            into[identifier] = (float(sign * found.fun) if found.status == 0 else float("inf") if found.status == 3
                                else 0. if sign > 0 else 1. if unit is None else float("inf"))
    return {"low": low, "high": high, "unexplained": float(first.fun), "forced": [i for i in ids if low[i] > 1e-6], "status": "ok"}
