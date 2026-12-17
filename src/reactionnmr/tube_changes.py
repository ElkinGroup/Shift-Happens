"""Signals that rise or fall together between two tubes of one reaction, and what was lost and gained.

Each tube's 1H spectrum is reduced to fitted lines (``deconvolution.fit_lines``). The later tube's axis is shifted
onto the earlier one's (``offset``), the common axis is cut into narrow windows that hold the same lines in both
tubes (``windows``), and neighbouring windows whose areas changed by the same factor are joined into one signal
(``compare``). Signals seen in both tubes that changed by the same factor are put in one group (``groups``): the
signals of one compound change by one factor, so a group is one compound, or several that changed alike. Nothing
here reads a project or names a compound; ``tubes.py`` supplies the lines and the scale.
"""
from __future__ import annotations

import math

import numpy as np

METHOD = "tube-changes-v1"
ALIGN_REACH_PPM = .06      # how far apart two tubes' axes may be referenced
ALIGN_HZ = .7              # a line of one tube lies on a line of the other when they are this close
GAP_HZ = 3.                # lines further apart than this (or than two line widths), in both tubes, are in different windows
CHAIN_HZ = 18.5            # windows closer than the largest common H-H coupling may be one multiplet
BROAD = 4.                 # a line this many times wider than the tube's typical line is a broad signal, kept apart
SEEN = 10.                 # a signal is judged only when it holds this many times the smallest detectable line
TOLERANCE = .25            # two signals changed alike when their factors differ by less than this fraction
MOVED_PPM = .06            # a signal gone here and one of the same size new this close by are one signal that moved
LABEL_BAND_PPM = .8        # a reactant's label group is looked for this far from its signal in the reactant
LABEL_CARBON_PPM = 8.      # and its carbon, in an HSQC, this far from the reactant's
LABEL_HSQC_PPM = .08       # an HSQC cross-peak covers the 1H signals this close to it: close compounds share one cross-peak
LABEL_LEAST = .02          # label signals below this amount (compound set to 1 = 1) are not counted


def detectable(fit):
    """Area of the smallest line the fit would have found: a line of typical width with its top at the threshold."""
    return math.pi / 2 * fit["line_width_ppm"] * 6. * fit["noise_sigma"]


def offset(reference, other, frequency_mhz, reach=ALIGN_REACH_PPM):
    """(shift, matched) where ``shift`` added to ``other``'s line positions puts most of them on a line of ``reference``."""
    reference, other = np.sort(np.asarray(reference, float)), np.asarray(other, float)
    tolerance = ALIGN_HZ / frequency_mhz
    best = (-1, 0.)
    if len(reference) < 2 or not len(other):
        return 0., 0
    for delta in np.arange(-reach, reach + tolerance / 8, tolerance / 4):
        moved = other + delta
        index = np.clip(np.searchsorted(reference, moved), 1, len(reference) - 1)
        count = int((np.minimum(np.abs(moved - reference[index - 1]), np.abs(moved - reference[index])) <= tolerance).sum())
        if count > best[0] or (count == best[0] and abs(delta) < abs(best[1])):
            best = (count, float(delta))
    moved = other + best[1]   # the grid is coarse: settle on the median distance of the lines it matched
    index = np.clip(np.searchsorted(reference, moved), 1, len(reference) - 1)
    nearest = np.where(np.abs(moved - reference[index - 1]) <= np.abs(moved - reference[index]), reference[index - 1], reference[index])
    near = np.abs(moved - nearest) <= tolerance
    return (float(best[1] + np.median((nearest - moved)[near])) if near.any() else best[1]), best[0]


def windows(positions, frequency_mhz, gap_hz=GAP_HZ):
    """[[low, high], ...]: stretches of the common axis whose lines, from any tube, lie no further apart than the gap."""
    ppm = np.sort(np.concatenate([np.asarray(values, float) for values in positions]))
    if not len(ppm):
        return []
    gap = gap_hz / frequency_mhz
    cuts = np.flatnonzero(np.diff(ppm) > gap)
    starts, stops = np.concatenate(([0], cuts + 1)), np.concatenate((cuts, [len(ppm) - 1]))
    return [[float(ppm[a] - gap / 2), float(ppm[b] + gap / 2)] for a, b in zip(starts, stops)]


def _narrow(fit, excluded):
    """(positions, areas) of a fit's lines that are not broad and not inside an excluded window."""
    keep = [line for line in fit["lines"] if line["width_ppm"] <= BROAD * fit["line_width_ppm"]
            and not any(low <= line["ppm"] <= high for low, high in excluded)]
    return np.array([line["ppm"] for line in keep]), np.array([line["area"] for line in keep])


def _state(before, after, floors):
    seen = before >= SEEN * floors[0], after >= SEEN * floors[1]
    if all(seen):
        return "both"
    if seen[0] and after == 0.:
        return "gone"
    if seen[1] and before == 0.:
        return "new"
    return "small"


def compare(first, second, frequency_mhz, excluded=(), units=(1., 1.), tolerance=TOLERANCE, gap_hz=None, chain_hz=CHAIN_HZ):
    """The signals of two tubes on one axis, with their areas in each: ``{"offset_ppm", "matched_lines", "floors", "rows"}``.

    ``first`` and ``second`` are ``fit_lines`` results (the earlier tube first); ``units`` are the areas of one
    hydrogen of the compound set to 1 in each. A row has ``range_ppm`` on the first tube's axis, ``before`` and
    ``after`` (hydrogens), ``lines`` (positions), ``state`` and, for "both", ``factor`` = after / before. States:
    "both"; "new" and "gone" (no line at all in the other tube; ``limit`` is the largest area that could have gone
    unseen there); "small" (too little signal to judge). Neighbouring narrow windows are one signal when they are in
    the same state and, for "both", their factors differ by less than ``tolerance``: a multiplet whose lines changed
    alike stays whole, and one that hides a second compound falls apart. A signal gone and a signal new within
    ``MOVED_PPM`` of each other, of the same size within the tolerance, are one signal that moved (``moved_ppm``).
    """
    if gap_hz is None:   # windows cannot be finer than the lines are wide
        gap_hz = max(GAP_HZ, 2 * frequency_mhz * max(first["line_width_ppm"], second["line_width_ppm"]))
    (a_ppm, a_area), (b_ppm, b_area) = _narrow(first, excluded), _narrow(second, excluded)
    delta, matched = offset(a_ppm, b_ppm, frequency_mhz)
    b_ppm = b_ppm + delta
    floors = detectable(first) / units[0], detectable(second) / units[1]
    rows = []
    for low, high in windows([a_ppm, b_ppm], frequency_mhz, gap_hz):
        inside_a, inside_b = (a_ppm >= low) & (a_ppm <= high), (b_ppm >= low) & (b_ppm <= high)
        row = {"range_ppm": [low, high], "before": float(a_area[inside_a].sum()) / units[0],
               "after": float(b_area[inside_b].sum()) / units[1],
               "lines": sorted(set(np.round(np.concatenate((a_ppm[inside_a], b_ppm[inside_b])), 4).tolist()))}
        row["state"] = _state(row["before"], row["after"], floors)
        last = rows[-1] if rows else None
        if (last and low - last["range_ppm"][1] <= chain_hz / frequency_mhz and row["state"] == last["state"] != "small"
                and (row["state"] != "both" or max(row["after"] / row["before"], last["factor"])
                     <= min(row["after"] / row["before"], last["factor"]) * (1 + tolerance))):
            last.update(range_ppm=[last["range_ppm"][0], high], before=last["before"] + row["before"],
                        after=last["after"] + row["after"], lines=last["lines"] + row["lines"])
            row = last
        else:
            rows.append(row)
        row["factor"] = row["after"] / row["before"] if row["state"] == "both" else None
        row["limit"] = {"gone": floors[1], "new": floors[0]}.get(row["state"])
    for gone in [row for row in rows if row["state"] == "gone"]:
        near = [row for row in rows if row["state"] == "new" and abs(np.mean(row["range_ppm"]) - np.mean(gone["range_ppm"])) <= MOVED_PPM
                and max(row["after"], gone["before"]) <= min(row["after"], gone["before"]) * (1 + tolerance)]
        if near:
            new = min(near, key=lambda row: abs(np.mean(row["range_ppm"]) - np.mean(gone["range_ppm"])))
            rows.remove(new)
            gone.update(state="both", after=new["after"], factor=new["after"] / gone["before"], limit=None,
                        moved_ppm=float(np.mean(new["range_ppm"]) - np.mean(gone["range_ppm"])))
    return {"method": METHOD, "offset_ppm": delta, "matched_lines": matched, "floors": list(floors), "rows": rows}


def groups(rows, tolerance=TOLERANCE):
    """Signals seen in both tubes, grouped by their factor: ``[{"factor", "low", "high", "unchanged", "rows"}]``, largest fall first.

    One group holds the signals that did not change: factors within half the tolerance of 1. Going down from there
    and up from there, a new group starts at the first factor more than ``tolerance`` away from the factor that
    opened the group before, so no two signals of a group differ by more than the tolerance.
    """
    both = [row for row in rows if row["state"] == "both"]
    still = 1 + tolerance / 2
    found = [{"rows": [row for row in both if 1 / still <= row["factor"] <= still], "unchanged": True}]
    for rising in (False, True):
        chosen = sorted((row for row in both if (row["factor"] > still if rising else row["factor"] < 1 / still)),
                        key=lambda row: row["factor"] if rising else 1 / row["factor"])
        opened = None
        for row in chosen:
            factor = row["factor"] if rising else 1 / row["factor"]
            if opened is None or factor > opened * (1 + tolerance):
                opened = factor
                found.append({"rows": [], "unchanged": False})
            found[-1]["rows"].append(row)
    for group in found:
        factors = [row["factor"] for row in group["rows"]]
        group.update(factor=float(np.median(factors)) if factors else 1., low=min(factors, default=1.), high=max(factors, default=1.))
    return sorted((group for group in found if group["rows"]), key=lambda group: group["factor"])


def pattern_signals(fit, frequency_mhz, band, lines_in_pattern=1, spacing_hz=7., slack_hz=.4):
    """A label group's signals inside a 1H band: ``[{"ppm", "area", "lines"}]``, one per singlet or per multiplet.

    ``lines_in_pattern`` 1 finds singlets: every narrow line holding at least ``SEEN`` times the smallest detectable
    line and a twentieth of the largest line within the reach of a coupling (13C satellites and fit residue are
    smaller), unless two lines of similar size lie within that reach (the lines of a triplet or quartet). Two
    singlets close together are both kept, so a doublet counts as two. 3 or 4 finds first-order triplets or quartets: lines ``spacing_hz`` apart whose areas rise to the
    middle, each line used once, the largest multiplets first.
    """
    floor = SEEN * detectable(fit)
    lines = sorted((line for line in fit["lines"] if band[0] <= line["ppm"] <= band[1]
                    and line["width_ppm"] <= BROAD * fit["line_width_ppm"]), key=lambda line: line["ppm"])
    ppm, area = np.array([line["ppm"] for line in lines]), np.array([line["area"] for line in lines])
    if lines_in_pattern == 1:
        reach = CHAIN_HZ / frequency_mhz
        return [{"ppm": float(p), "area": float(a), "lines": [float(p)]} for p, a in zip(ppm, area)
                if a >= floor and a >= .05 * area[np.abs(ppm - p) <= reach].max()
                and ((np.abs(ppm - p) <= reach) & (area >= a / 3.5) & (area <= a * 3.5)).sum() <= 2]
    step, slack, found = spacing_hz / frequency_mhz, slack_hz / frequency_mhz, []
    for first in range(len(ppm)):
        chosen = [first]
        for k in range(1, lines_in_pattern):
            near = np.flatnonzero(np.abs(ppm - (ppm[first] + k * step)) <= slack)
            if not len(near):
                break
            chosen.append(int(near[np.argmax(area[near])]))
        if len(chosen) < lines_in_pattern:
            continue
        own = area[chosen]
        inner, outer = own[1:-1], own[[0, -1]]
        if inner.min() >= 1.5 * outer.max() and outer.max() <= 2.5 * outer.min() and inner.max() <= 1.6 * inner.min() and own.sum() >= floor:
            found.append((float(own.sum()), chosen))
    signals, used = [], set()
    for total, chosen in sorted(found, reverse=True):
        if used.isdisjoint(chosen):
            used.update(chosen)
            signals.append({"ppm": float(ppm[chosen].mean()), "area": total, "lines": [float(ppm[i]) for i in chosen]})
    return sorted(signals, key=lambda signal: signal["ppm"])


def ledger(rows):
    """Hydrogens before and after over all signals, and the sums of what fell (``lost``) and what rose (``gained``)."""
    return {"before": float(sum(row["before"] for row in rows)), "after": float(sum(row["after"] for row in rows)),
            "lost": float(sum(max(row["before"] - row["after"], 0.) for row in rows)),
            "gained": float(sum(max(row["after"] - row["before"], 0.) for row in rows))}


def label_groups(molblock, atom_ids):
    """A structure's groups that mark it in whatever it becomes: ``[{"parent", "lines", "name"}]``.

    Methyl groups with no hydrogen on the neighbouring atom (OCH3, NCH3, aryl and acyl CH3, tert-butyl) give a
    singlet; the CH2 of an ethyl group on oxygen or nitrogen gives a quartet. ``parent`` is the carbon's atom id.
    """
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(molblock or "")
    found = []
    for atom, atom_id in zip(mol.GetAtoms() if mol is not None else (), atom_ids or ()):
        near = atom.GetNeighbors()
        if atom.GetAtomicNum() != 6 or atom.GetIsAromatic():
            continue
        if atom.GetTotalNumHs() == 3 and len(near) == 1 and near[0].GetTotalNumHs() == 0:
            found.append({"parent": atom_id, "lines": 1, "name": "CH₃ singlet"})
        elif (atom.GetTotalNumHs() == 2 and len(near) == 2 and sorted(n.GetTotalNumHs() for n in near) == [0, 3]
              and any(n.GetAtomicNum() in (7, 8) for n in near)):
            found.append({"parent": atom_id, "lines": 4, "name": "CH₂ quartet of an ethyl group"})
    return found
