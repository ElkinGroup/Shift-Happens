"""Picked 2D cross-peaks that are artifacts of a far stronger peak of the same map. No Qt.

A signal thousands of times the noise of an HSQC or COSY (a reaction solvent left in the tube, for example) leaves
weak copies of itself that the peak picker can take for cross-peaks:

- F1 flanks: a pair of peaks on either side of it along F1 (the 13C axis of an HSQC), of opposite sign where the
  map's signs can be read (in a magnitude map, or one out of phase, the pair alone);
- F2 copies: copies about 0.5 ppm away along F2 (the 1H axis), beside it or beside its flanks;
- aliases: in an HSQC, peaks near either end of F1 at about its 1H shift, which come as mirror images of each other
  about the middle of F1, a carbon shift no proton at that 1H shift could have;
- t1 ridges: t1 noise along F1 through its F2 position (in a COSY, through the row and column of a strong diagonal
  peak).

``artifacts`` finds these among one map's picked peaks; ``map_artifacts_of`` does so for an experiment of a saved
analysis. Every rule asks that the artifact be far weaker than the peak it comes from, so a peak is never called an
artifact of a weaker one.

The picker (``multispectral.scan_hc``) has already dropped the ridges, skirts and images of the dominant lines of an
H-C map; what is flagged here are the lesser artifacts that remain among its picked peaks.
"""
from __future__ import annotations

import copy
import json
import threading

import numpy as np

# t1-noise ridges (also read by consult.map_partners)
RIDGE_PERCENTILE = 75     # a map's row or column at this percentile is the level of a t1-noise ridge through it
RIDGE_LEVEL = 10.         # a row or column whose level is this many times the noise is a ridge (2x in ordinary rows of a real COSY,
                          # 44 to 476x in the rows of its strong singlets)

OWNER_RATIO = 20.         # an artifact is under 1/20 of the magnitude of the peak it comes from
FLANK_RATIO = 10.         # an F1 flank under 1/10 of it: the nearest flanks reach 1/17 on a real HSQC, and the pair of opposite sign is the evidence
DIAGONAL_RATIO = 200.     # a COSY cross-peak under 1/200 of a diagonal peak can be its copy or ridge (real cross-peaks were 1/1 to 1/21 of their diagonal peaks)
SAME_F2_PPM = .02         # an F1 flank lies within this of its peak's F2 (1H) shift (two points of a 1024-point 1H axis)
FLANK_F1_PPM = {"HC": 3.5, "COSY": .25}     # an F1 flank lies within this of its peak along F1 (about 20 points of either map)
FLANK_PAIR = 3.           # the two flanks of a pair are within this factor of each other's magnitude
F2_COPY_PPM = (.47, .55)  # an F2 copy lies this far from its peak along F2, on either side (0.49 to 0.55 on a real HSQC)
COPY_F1_PPM = {"HC": 2.5, "COSY": .03}      # an F2 copy lies within this of its peak along F1 (copies of its flanks included)
COPY_PAIR = 2.            # farther along F1, a copy needs one of at least 1/2 its magnitude mirrored across its peak in F2
LADDER_RATIO = 100.       # a ladder copy is under 1/100 of the peak it comes from ...
LADDER_F2_PPM = (.15, .95)  # ... and this far along F2 from it (DMA's N-methyls left copies 0.24 to 0.87 ppm away)
LADDER_F1_PPM = 1.        # ... within this along F1
ALIAS_F2_PPM = .6         # an alias lies within this of its peak's F2 shift (aliases spread along F2 on a real HSQC)
ALIAS_EDGE_PPM = 20.      # an alias lies within this of either end of the 13C axis
ALIAS_PAIR = 3.           # the map at an alias's mirror image about the middle of F1 holds at least 1/3 of its magnitude
RIDGE_F2_PPM = .03        # a t1 ridge's peak lies within this of the artifact's F2 shift
BOX_POINTS = 2            # the map is read this many points either side of a position
FLANK_BOX_POINTS = 1      # ... and a flank's partner within this, so the box does not reach the strong peak between them

KINDS = {"HSQC": "HC", "HMQC": "HC", "COSY": "COSY"}


def ridge_levels(magnitude):
    """(column levels, row levels) of a map's magnitude ``|data[y, x]|``: each column's and row's ``RIDGE_PERCENTILE``
    level, about the noise in an ordinary row or column and far above it along a strong signal's t1-noise ridge."""
    return np.percentile(magnitude, RIDGE_PERCENTILE, axis=0), np.percentile(magnitude, RIDGE_PERCENTILE, axis=1)


_LEVELS, _LEVELS_LOCK = [], threading.Lock()   # [(weak reference to a map's values, their ridge_levels)], the newest first


def map_levels(values):
    """``ridge_levels(np.abs(values))``, kept while that very array lives (a weak reference: the levels keep no map in
    memory): the map tools ask again for each 1H shift, 0.8 s each on a crude's 2048 x 8192 map."""
    import weakref
    with _LEVELS_LOCK:
        found = next((levels for kept, levels in _LEVELS if kept() is values), None)
    if found is None:
        found = ridge_levels(np.abs(values))
        with _LEVELS_LOCK:
            _LEVELS[:] = [(weakref.ref(values), found)] + [entry for entry in _LEVELS if entry[0]() is not None][:5]
    return found


STANDS_OUT = 3.           # a maximum this many times the usual height of its own row and column is a peak, ridge or not


def stands_out(height: float, row_level: float, column_level: float, noise: float) -> bool:
    """Whether a maximum of a map is a peak of its own: ``STANDS_OUT`` times the usual height (``ridge_levels``) of its
    row and of its column, and of the noise. A ridge raises the usual height of its whole row or column; a real
    cross-peak in the solvent's row still stands far above it. On sixteen crude HSQC maps, of 101 cross-peaks an
    independent analysis used, the earlier test (a far taller peak somewhere in its row or column) called 12 a ridge,
    a compound's methyl at 36 times the noise among them; this test passes all 101 and is met at 5.5 % of random
    places (2026-11-27)."""
    return bool(height >= STANDS_OUT * max(row_level, column_level, noise))


LOCAL_POINTS, LOCAL_CORE = 12, 2   # a maximum's surroundings: this many points along its row and its column, its own few left out


def above_surroundings(magnitude, row: int, column: int) -> float:
    """The height of a maximum above its surroundings: above the larger of the median heights along its row and along
    its column within ``LOCAL_POINTS`` (the maximum's own ``LOCAL_CORE`` points left out). A small cross-peak on the
    sloping foot of a huge one read 36 times the noise and stands 10 above the foot it rides on; a maximum of the foot
    itself stands at nothing above it."""
    def beside(line, place):
        near = np.concatenate((line[max(0, place - LOCAL_POINTS):max(0, place - LOCAL_CORE)], line[place + LOCAL_CORE + 1:place + LOCAL_POINTS + 1]))
        return float(np.median(near)) if len(near) else 0.
    return float(magnitude[row, column]) - max(beside(magnitude[row, :], column), beside(magnitude[:, column], row))


def above_surroundings_many(magnitude, rows, columns) -> np.ndarray:
    """``above_surroundings`` of many maxima at once, the same numbers: the medians of the maxima whose
    ``LOCAL_POINTS`` reach inside the map on all four sides are taken together (one array operation instead of four
    thousand calls on a crude's 2048 x 8192 map); the few near an edge one by one."""
    rows, columns = np.asarray(rows, dtype=int), np.asarray(columns, dtype=int)
    over = np.empty(len(rows))
    inside = ((rows >= LOCAL_POINTS) & (rows + LOCAL_POINTS < magnitude.shape[0])
              & (columns >= LOCAL_POINTS) & (columns + LOCAL_POINTS < magnitude.shape[1]))
    steps = np.concatenate((np.arange(-LOCAL_POINTS, -LOCAL_CORE), np.arange(LOCAL_CORE + 1, LOCAL_POINTS + 1)))
    r, c = rows[inside], columns[inside]
    along_row = np.median(magnitude[r[:, None], c[:, None] + steps], axis=1)
    along_column = np.median(magnitude[r[:, None] + steps, c[:, None]], axis=1)
    over[inside] = magnitude[r, c] - np.maximum(along_row, along_column)
    for place in np.flatnonzero(~inside):
        over[place] = above_surroundings(magnitude, rows[place], columns[place])
    return over


def local_tops(magnitude) -> np.ndarray:
    """Where a map is at least as high as its eight neighbors: ``magnitude == scipy.ndimage.maximum_filter(magnitude,
    size=3)`` (whose edges reflect, so a point at the edge is its own neighbor there), in four passes of NumPy's maximum
    instead of the filter (0.2 s rather than 0.8 s on a 2048 x 8192 map)."""
    if not np.isfinite(magnitude).all():
        from scipy.ndimage import maximum_filter
        return magnitude == maximum_filter(magnitude, size=3)
    across = magnitude.copy()
    np.maximum(across[1:], magnitude[:-1], out=across[1:])
    np.maximum(across[:-1], magnitude[1:], out=across[:-1])
    highest = across.copy()
    np.maximum(highest[:, 1:], across[:, :-1], out=highest[:, 1:])
    np.maximum(highest[:, :-1], across[:, 1:], out=highest[:, :-1])
    return magnitude == highest


def on_ridge(levels, axis, position: float, noise: float) -> bool:
    """Whether the row or column of ``levels`` (from ``ridge_levels``) nearest ``position`` on ``axis`` is a ridge."""
    return bool(levels[int(np.argmin(np.abs(np.asarray(axis) - position)))] >= RIDGE_LEVEL * noise)


def map_noise(data) -> float:
    """A map's noise: 1.4826 times the median absolute deviation of its magnitude, as ``consult`` reads it."""
    level = np.abs(np.real(np.asarray(data)))
    return 1.4826 * float(np.median(np.abs(level - np.median(level)))) or 1.


def _at(axes, data, f2: float, f1: float, reach: int = BOX_POINTS) -> float:
    """The signed value of largest magnitude within ``reach`` points of (f2, f1); 0 outside the map."""
    x, y = (np.asarray(axis, dtype=float) for axis in axes)
    if not (min(x[0], x[-1]) <= f2 <= max(x[0], x[-1]) and min(y[0], y[-1]) <= f1 <= max(y[0], y[-1])):
        return 0.
    j, i = int(np.argmin(np.abs(x - f2))), int(np.argmin(np.abs(y - f1)))
    box = data[max(0, i - reach):i + reach + 1, max(0, j - reach):j + reach + 1]
    return float(box.flat[int(np.argmax(np.abs(box)))])


def _found(peak, owner, kind: str, why: str) -> dict:
    return {"peak_id": peak["id"], "position": list(peak["positions"]), "owner_peak_id": owner.get("id"),
            "owner_position": list(owner["positions"]), "kind": kind, "why": why}


def artifacts(peaks, *, kind: str, axes=None, data=None, noise: float | None = None, signed: bool = True) -> list[dict]:
    """The picked peaks of one map that are artifacts of a far stronger one.

    ``peaks``: the map's picked peaks as the screen stores them, ``{"id", "positions": [f2, f1], "intensity" (signed),
    "magnitude"}``; an HSQC's positions are [1H, 13C], a COSY's [1H, 1H]; a folded peak is read at its place in the
    map (``picked_positions``). ``kind``: "HSQC", "HMQC" or "COSY".
    ``axes`` [f2 axis, f1 axis] in ppm and ``data`` indexed data[f1, f2] are the map itself: without them only F1
    flanks and F2 copies of picked peaks are found (a flank then needs its partner among the picked peaks); with
    them also aliases, t1 ridges, and in a COSY the copies and ridges of diagonal peaks. ``noise``: the map's noise
    (default ``map_noise``). ``signed``: whether the map's signs can be read (a scan's ``signs_usable``); when not,
    a pair of flanks of like size is enough, whatever their signs.

    Returns ``[{"peak_id", "position": [f2, f1], "owner_peak_id", "owner_position", "kind", "why"}]``, strongest
    artifact first; ``kind`` is "F1 flank", "F2 copy", "alias" or "t1 ridge". ``owner_peak_id`` is None when the owner
    is a COSY diagonal peak, which is not picked; ``owner_position`` then gives its place. A chemist's own peak
    (``by_chemist``) is never an artifact."""
    family = KINDS.get(str(kind).upper())
    if family is None:
        return []
    have_map = axes is not None and data is not None
    if have_map:
        axes = [np.asarray(axis, dtype=float) for axis in axes]
        data = np.real(np.asarray(data, dtype=float))
        noise = noise or map_noise(data)
        column_level, row_level = ridge_levels(np.abs(data))
    ranked = sorted((dict(peak, positions=peak.get("picked_positions", peak["positions"])) for peak in peaks),
                    key=lambda peak: -abs(peak["magnitude"]))
    found, flagged = [], set()
    for index, peak in enumerate(ranked):
        f2, f1 = peak["positions"]
        size = abs(peak["magnitude"])
        if peak.get("by_chemist") or not size:
            continue
        owners = [owner for owner in ranked[:index] if owner["id"] not in flagged and not owner.get("by_chemist")]
        hit = _flank(peak, owners, family, ranked, axes if have_map else None, data, signed)
        if hit is None:
            hit = _copy(peak, owners, family, axes if have_map else None, data)
        if hit is None and have_map and family == "HC":
            hit = _alias(peak, owners, axes, data)
        if hit is None and have_map and family == "HC" and on_ridge(column_level, axes[0], f2, noise):
            hit = next((_found(peak, owner, "t1 ridge", f"It lies on the t1-noise ridge along F1 of a peak "
                               f"{abs(owner['magnitude']) / size:.0f} times stronger at the same 1H shift.")
                        for owner in owners if abs(owner["magnitude"]) >= OWNER_RATIO * size
                        and abs(f2 - owner["positions"][0]) <= RIDGE_F2_PPM
                        and abs(f1 - owner["positions"][1]) > FLANK_F1_PPM[family]), None)
        if hit is None and have_map and family == "COSY":
            hit = _diagonal(peak, axes, data, noise, column_level, row_level)
        if hit is not None:
            found.append(hit)
            flagged.add(peak["id"])
    return found


def _flank(peak, owners, family, ranked, axes, data, signed):
    """An F1 flank: at its owner's F2 shift, within ``FLANK_F1_PPM`` of it along F1, with a partner of like magnitude
    at the mirror position across the owner (read from the map, else among the picked peaks), of opposite sign
    where the map is ``signed``."""
    f2, f1 = peak["positions"]
    size = abs(peak["magnitude"])
    for owner in owners:
        g2, g1 = owner["positions"]
        if (abs(owner["magnitude"]) < FLANK_RATIO * size or abs(f2 - g2) > SAME_F2_PPM
                or not 0 < abs(f1 - g1) <= FLANK_F1_PPM[family]):
            continue
        mirror = 2 * g1 - f1
        if axes is not None:
            partner = _at(axes, data, f2, mirror, FLANK_BOX_POINTS)
        else:
            partner = next((other["intensity"] for other in ranked if abs(other["positions"][0] - f2) <= SAME_F2_PPM
                            and abs(other["positions"][1] - mirror) <= .2 * abs(f1 - g1)), 0.)
        if (partner * peak["intensity"] < 0 or not signed) and size / FLANK_PAIR <= abs(partner) <= size * FLANK_PAIR:
            return _found(peak, owner, "F1 flank", f"It and a peak of {'opposite sign' if signed else 'like size'} at {mirror:.1f} flank a peak "
                          f"{abs(owner['magnitude']) / size:.0f} times stronger along F1, as truncation wiggles do.")
    return None


def _copy(peak, owners, family, axes, data):
    """An F2 copy: ``F2_COPY_PPM`` from a far stronger peak along F2, and either within ``COPY_F1_PPM`` of it along
    F1 or, at any F1 shift, with a copy of like magnitude on the other side of it in the map. In an H-C map, also
    one of a ladder of copies: ``LADDER_F2_PPM`` along F2 and ``LADDER_F1_PPM`` along F1 from a peak
    ``LADDER_RATIO`` times stronger (a reaction solvent's methyls leave several)."""
    f2, f1 = peak["positions"]
    size = abs(peak["magnitude"])
    for owner in owners:
        g2, g1 = owner["positions"]
        if (family == "HC" and abs(owner["magnitude"]) >= LADDER_RATIO * size and abs(f1 - g1) <= LADDER_F1_PPM
                and LADDER_F2_PPM[0] <= abs(f2 - g2) <= LADDER_F2_PPM[1]):
            return _found(peak, owner, "F2 copy", f"It lies {abs(f2 - g2):.2f} ppm along F2 from a peak "
                          f"{abs(owner['magnitude']) / size:.0f} times stronger at its 13C shift, one of the copies "
                          "a strong peak leaves along F2.")
        if abs(owner["magnitude"]) < OWNER_RATIO * size or not F2_COPY_PPM[0] <= abs(f2 - g2) <= F2_COPY_PPM[1]:
            continue
        ratio = f"{abs(owner['magnitude']) / size:.0f}"
        if abs(f1 - g1) <= COPY_F1_PPM[family]:
            return _found(peak, owner, "F2 copy", f"It lies {abs(f2 - g2):.2f} ppm along F2 from a peak {ratio} times "
                          "stronger, where a strong peak leaves a copy of itself.")
        if axes is not None and abs(_at(axes, data, 2 * g2 - f2, f1)) >= size / COPY_PAIR:
            return _found(peak, owner, "F2 copy", f"It and a peak of like size at {2 * g2 - f2:.2f} lie {abs(f2 - g2):.2f} "
                          f"ppm either side of a peak {ratio} times stronger along F2, as a strong peak's copies do.")
    return None


def _alias(peak, owners, axes, data):
    """An HSQC alias: near either end of F1, within ``ALIAS_F2_PPM`` of a far stronger peak's 1H shift, with its
    mirror image about the middle of F1 in the map."""
    f2, f1 = peak["positions"]
    size = abs(peak["magnitude"])
    low, high = float(axes[1].min()), float(axes[1].max())
    if min(f1 - low, high - f1) > ALIAS_EDGE_PPM or abs(_at(axes, data, f2, low + high - f1)) < size / ALIAS_PAIR:
        return None
    return next((_found(peak, owner, "alias", f"It and its mirror image at {low + high - f1:.1f} ppm lie near the ends "
                        f"of the 13C axis beside a peak {abs(owner['magnitude']) / size:.0f} times stronger, as aliases do.")
                 for owner in owners if abs(owner["magnitude"]) >= OWNER_RATIO * size
                 and abs(f2 - owner["positions"][0]) <= ALIAS_F2_PPM), None)   # the strongest: artifacts scale with it


def _diagonal(peak, axes, data, noise, column_level, row_level):
    """A COSY cross-peak that is a copy or ridge of a diagonal peak ``DIAGONAL_RATIO`` times stronger at one of its
    two shifts: its other shift ``F2_COPY_PPM`` away, or a t1-noise ridge through that shift's row or column."""
    size = abs(peak["magnitude"])
    a, b = peak["positions"]
    for shift, other in sorted(((a, b), (b, a)), key=lambda pair: -abs(_at(axes, data, pair[0], pair[0]))):
        diagonal = abs(_at(axes, data, shift, shift))
        if diagonal < DIAGONAL_RATIO * size:
            continue
        owner = {"id": None, "positions": [shift, shift]}
        if F2_COPY_PPM[0] <= abs(other - shift) <= F2_COPY_PPM[1]:
            return _found(peak, owner, "F2 copy", f"It lies {abs(other - shift):.2f} ppm from the diagonal peak at "
                          f"{shift:.2f}, {diagonal / size:.0f} times stronger, where a strong peak leaves a copy.")
        if on_ridge(row_level, axes[1], shift, noise) or on_ridge(column_level, axes[0], shift, noise):
            return _found(peak, owner, "t1 ridge", f"It lies on the t1-noise ridge of the diagonal peak at {shift:.2f}, "
                          f"{diagonal / size:.0f} times stronger.")
    return None


def map_artifacts_of(store, experiment_id: str, newest=None) -> list[dict]:
    """``artifacts`` of one HSQC, HMQC or COSY experiment of a saved analysis: its picked peaks from the latest
    ``spectral-screen`` record that scanned it, and the map they were picked from (the arrays named in that scan's
    provenance, as referenced for the comparison). Empty when no saved comparison picked peaks in it. ``newest``: the
    newest saved comparison (``store.last``) when the caller has it; the earlier ones are read only when it did not
    scan the experiment."""
    def scanned(screens):
        return next((scan for screen in screens for scan in screen.get("scans") or []
                     if scan.get("experiment_id") == experiment_id and str(scan.get("kind", "")).upper() in KINDS), None)
    scan = scanned([newest]) if newest else None
    if scan is None:
        scan = scanned(reversed(store.list("spectral-screen")))
    return of_scan(scan, store.read_array) if scan else []


_FOUND = {}   # (kind, signs, map hashes, axis order, picked peaks) -> artifacts: one map's flags, worked out once
_FOUND_MOST = 16
_FOUND_LOCK = threading.Lock()   # the window's workers and the analysis's threads ask alike


def of_scan(scan, read_array) -> list[dict]:
    """``artifacts`` of one scanned H-C or COSY map (a ``spectral-screen`` scan), the map read with ``read_array``
    from the hashes in the scan's provenance. Empty for another kind or a scan without peaks.

    A map named by its hashes and the same picked peaks give the same flags, so they are worked out once per process:
    the window asks again after every change, and the percentiles over a chemist's 1k x 1k maps took 1 to 6 s."""
    if str(scan.get("kind", "")).upper() not in KINDS or not scan.get("peaks"):
        return []
    provenance = scan.get("provenance", {})
    signed = scan.get("signs_usable", True)
    if not provenance.get("axis_hashes") or not provenance.get("data_hash"):   # no map recorded: the picked peaks alone
        return artifacts(scan["peaks"], kind=scan["kind"], signed=signed)
    key = (scan["kind"], signed, tuple(provenance["axis_hashes"]), provenance["data_hash"],
           tuple(provenance.get("source_axis_order", ["1H"])), json.dumps(scan["peaks"], sort_keys=True, default=str))
    with _FOUND_LOCK:
        found = _FOUND.get(key)
    if found is None:
        axes = [np.asarray(read_array(digest), dtype=float) for digest in provenance["axis_hashes"]]
        data = np.real(np.asarray(read_array(provenance["data_hash"])))
        if provenance.get("source_axis_order", ["1H"])[0] != "1H":   # an H-C map stored with 13C along x
            axes, data = axes[::-1], data.T
        found = artifacts(scan["peaks"], kind=scan["kind"], axes=axes, data=data, signed=signed)
        with _FOUND_LOCK:
            while len(_FOUND) >= _FOUND_MOST:
                _FOUND.pop(next(iter(_FOUND)))
            _FOUND[key] = found
    return copy.deepcopy(found)
