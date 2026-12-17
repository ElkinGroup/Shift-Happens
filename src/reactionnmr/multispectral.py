"""Combine acquired channels and tentative H–C correlations without inventing probabilities."""
from __future__ import annotations

from . import equivalence

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .models import input_hash

METHOD = "multispectral-support-v1"
HC_KINDS = {"HSQC", "HMQC", "HMBC"}


def support_level(score):
    """Ten descriptive bins of heuristic support; unknown remains unknown."""
    if score is None or not math.isfinite(score):
        return None
    return max(1, min(10, int(score // 10) + 1))


def hc_kind(experiment):
    """"HSQC", "HMQC" or "HMBC" for an H-C map; None for any other spectrum, a 1H-15N map included."""
    kind = str(experiment.get("kind", "")).upper()
    return None if "15N" in kind else next((value for value in HC_KINDS if value in kind), None)


COSY_DIAGONAL_PPM = 0.1   # cross-peaks closer to the diagonal than this cannot be told from it
SCAN_METHOD = "counted-2d-scan-v3"   # v3: the peaks the cleaning drops are kept apart as "dropped", each with why
# In a 2D map, and above all a non-uniformly sampled one, thermal noise lies far below the false maxima (t1 ridges,
# sampling artifacts, ghosts of a huge solvent signal), and those scale with the strong signals. The floor of an H-C
# map is therefore a signal-to-noise against the false maxima counted in the map itself (``_false_levels``), and
# every other rule is a count or a ratio to the stronger peak an artifact comes from. None is a share of the map's
# strongest point. A COSY still has the two floors marked below.
CANDIDATES = 6000              # strongest local maxima considered
CANDIDATE_FLOOR = .0002        # COSY: of the map's strongest point
MERGE_PPM = (.06, .3)          # 1H, 13C: the lines of one multiplet are one cross-peak
BAND_PPM = (.04, .3)           # 1H, 13C: what counts as the same position
SNR_FLOOR = 3.                 # a cross-peak stands this many times above the false maxima of the typical 1H position, and of its own
QUARTERS, QUARTER_RANK = 4, 3  # false maxima of a 1H position: the third tallest maximum of a quarter of the 13C axis
RIDGE_LEVEL = 10.              # a 1H position whose false maxima stand this many times above the typical one's carries a ridge
RATIO = {"HSQC": .12, "HMQC": .12, "HMBC": .05}   # a peak under this share of the strongest at its position is that peak's ridge
MOST = {"HSQC": 4, "HMQC": 4, "HMBC": 8}          # more peaks than this at one 1H position is a ridge: one proton has few carbons
RIDGE_SPAN_PPM = 60.           # 13C: in an HSQC/HMQC a crowded 1H position is a ridge only when its carbons spread wider than this
SKIRT_SHARE = 1 / 6            # a peak reaches this share of a dominant line's skirt at its 1H position
ROW_MOST = 3                   # a 13C position at more 1H positions than this, each time under a dominant line's skirt, holds its images
TYPICAL_FLOOR = .02            # COSY: of the fifth strongest peak, so that one dominant solvent peak does not set the floor
EDGE_PPM = .5                  # 13C: peaks this close to the ends of the axis are edge artifacts
NEGATIVE_SHARE = .25           # a map with under this share of negative points is magnitude (a phased map has half)
PHASE_PEAKS, PHASE_LOBE = 10, 1 / 3   # strongest peaks tested; the lobe of the other sign that marks a line out of phase
LOBE_PPM = .15                 # 1H: that lobe lies this close to its peak
COSY_SYMMETRY, COSY_RATIO = .2, .02


def _candidates(magnitude, floor):
    """Rows and columns of the strongest 2D local maxima of ``magnitude`` that reach ``floor``."""
    core = magnitude[1:-1, 1:-1]
    mask = core >= max(floor, np.finfo(float).tiny)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        mask &= core >= magnitude[1+dy:magnitude.shape[0]-1+dy, 1+dx:magnitude.shape[1]-1+dx]
    rows, cols = np.nonzero(mask)
    order = np.argsort(core[rows, cols])[::-1][:CANDIDATES]
    return rows[order] + 1, cols[order] + 1


def _false_levels(magnitude, merge, reach):
    """The level of the false maxima at each 1H position of an H-C map ``magnitude[13C, 1H]``.

    A proton shift has its carbons within one stretch of the 13C axis (an arene's between 100 and 160 ppm, an alkyl
    group's below 60), while noise, a t1 ridge and the spikes that reconstructing non-uniformly sampled data leaves
    fill the whole column. The 13C axis is therefore cut in ``QUARTERS`` and, at each 1H position (``reach`` points
    either side), the ``QUARTER_RANK``-th tallest maximum of each quarter is taken; the second lowest of the four is
    the level: three quarters hold at least that many maxima of that height, more than real carbons account for.
    A maximum is the tallest point within ``merge`` 13C points either side. Counting maxima, unlike a percentile of
    the points, also measures sparse spikes in an otherwise empty column."""
    if len(magnitude) < QUARTERS * QUARTER_RANK:
        return np.zeros(magnitude.shape[1])
    position = maximum_filter1d(magnitude, 2 * reach + 1, axis=1)
    # the filter and the ranks along the 13C axis read it contiguous ([1H, 13C]): the same values, 1.5 -> 0.9 s a map
    across = np.ascontiguousarray(position.T)
    tops = np.where(across >= maximum_filter1d(across, 2 * merge + 1, axis=1), across, 0.)
    ranked = [_tallest(quarter, QUARTER_RANK) for quarter in np.array_split(tops, QUARTERS, axis=1)]
    return np.sort(ranked, axis=0)[1]


def _tallest(values, rank):
    """The ``rank``-th tallest value of each row, ties counted: ``np.partition(values, -rank, axis=1)[:, -rank]``, the
    same element, by taking the tallest out ``rank - 1`` times: the four quarters of an 8192 x 2048 map 0.29 -> 0.09 s on
    a laptop (partition was most of a 2D scan). A row holding NaN, which argmax and partition order differently, is left
    to partition."""
    if np.isnan(values).any():
        return np.partition(values, -rank, axis=1)[:, -rank]
    work, rows = values.copy(), np.arange(len(values))
    for _ in range(rank - 1):
        work[rows, work.argmax(axis=1)] = -np.inf
    return work.max(axis=1)


def _merged(points, separation):
    """``points`` (strongest first) less each within ``separation`` on every axis of a stronger one kept. The kept
    positions are compared as one array (point by point in Python it was 41 million comparisons, 20 s, on a crude's
    three maps)."""
    if not points:
        return []
    dimensions = min(len(separation), *(len(point["positions"]) for point in points))
    width = np.asarray(separation[:dimensions], dtype=float)
    places = np.empty((len(points), dimensions))
    kept, count = [], 0
    for point in points:
        place = np.asarray(point["positions"][:dimensions], dtype=float)
        if not count or not np.any(np.all(np.abs(places[:count] - place) <= width, axis=1)):
            places[count] = place
            count += 1
            kept.append(point)
    return kept


def _bands(peaks, axis, width):
    """Peaks grouped by position along one axis, each group led by its strongest peak, strongest group first."""
    remaining, groups = sorted(peaks, key=lambda peak: -peak["magnitude"]), []
    while remaining:
        head = remaining[0]["positions"][axis]
        groups.append([peak for peak in remaining if abs(peak["positions"][axis] - head) <= width])
        remaining = [peak for peak in remaining if abs(peak["positions"][axis] - head) > width]
    return groups


def _typical(peaks):
    ranked = sorted((peak["magnitude"] for peak in peaks), reverse=True)
    return ranked[min(4, len(ranked) - 1)] if ranked else 0.


_SCANS = {}       # a map's scan by what it reads (``_scan_key``): one analysis scanned the same three maps eight times (61 s)
SCANS_MOST = 16


def _scan_key(experiment, tolerances=None, data=None):
    return input_hash({"method": SCAN_METHOD, "id": experiment.get("id"), "data": experiment.get("data_hash"),
                       "axes": [axis.get("values_hash") for axis in experiment.get("axes") or []],
                       "kind": experiment.get("kind"), "isotopes": experiment.get("isotopes"), "dimension": experiment.get("dimension"),
                       "signed": (experiment.get("processing") or {}).get("signed"), "tolerances": tolerances,
                       # the array itself, cheaply: a stored hash names the data only as far as the caller kept it true
                       "array": None if data is None else [list(np.shape(data)), float(np.abs(data).sum()), float(np.sum(data))]})


SAVED_SCANS_MOST = 400   # scans kept on disk (``_saved_scans``), the oldest removed first: each tens of kilobytes


def _saved_scans() -> Path:
    """The folder of scans kept between processes: a map scanned by the analysis's process is read, not scanned again,
    by the window's (the workspace and the consultation's packet: 5-7 s of a two-timepoint crude's 28 s workspace, and the
    process that picks the maps for the window). Named by ``_scan_key`` and by this module's own text, so a scan made by
    other code is never read."""
    import os
    import tempfile
    return Path(os.environ.get("SHIFT_HAPPENS_SCANS") or Path(tempfile.gettempdir()) / "shift-happens-scans")


def _code() -> str:
    global _CODE
    if _CODE is None:
        import hashlib
        _CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return _CODE


_CODE = None


def _read_saved(key):
    try:
        return json.loads((_saved_scans() / f"{key}-{_code()}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _keep_saved(key, scan) -> None:
    """Write ``scan`` (plain JSON: it reads back equal) for other processes; a scan that cannot be written is only kept here."""
    import os
    try:
        folder = _saved_scans()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{key}-{_code()}.json"
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(scan, allow_nan=False), encoding="utf-8")
        part.replace(path)
        kept = sorted(folder.glob("*.json"), key=lambda item: item.stat().st_mtime)
        for old in kept[:max(0, len(kept) - SAVED_SCANS_MOST)]:
            old.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError):
        pass


def _kept_scan(experiment, tolerances, data, make):
    """``make()`` once per map and tolerances (the most recent ``SCANS_MOST`` in this process, and on disk for the other
    processes: ``_saved_scans``), a copy per caller; a map without stored arrays (made up in a test) is scanned each time."""
    if not experiment.get("data_hash"):
        return make()
    key = _scan_key(experiment, tolerances, data)
    if key not in _SCANS:
        if len(_SCANS) >= SCANS_MOST:
            _SCANS.pop(next(iter(_SCANS)))
        scan = _read_saved(key)
        if scan is None:
            scan = make()
            _keep_saved(key, scan)
        _SCANS[key] = scan
    return deepcopy(_SCANS[key])


def scan_cosy(experiment, axes, data):
    """``_scan_cosy`` once per map in this process (``_kept_scan``)."""
    return _kept_scan(experiment, None, data, lambda: _scan_cosy(experiment, axes, data))


def scan_hc(experiment, axes, data, tolerances):
    """``_scan_hc`` once per map and tolerances in this process (``_kept_scan``)."""
    return _kept_scan(experiment, dict(tolerances), data, lambda: _scan_hc(experiment, axes, data, tolerances))


def _scan_cosy(experiment, axes, data):
    """Find COSY cross-peaks: 2D local maxima away from the diagonal, as [higher 1H, lower 1H].

    A cross-peak must appear on both sides of the diagonal, the weaker side at least a fifth of the
    stronger: a t1 ridge of a strong signal appears on one side only. Each side must also reach 2% of
    the strongest point of its row and column, which include the diagonal peaks, so the skirts of a huge
    diagonal peak are not cross-peaks; and 2% of the fifth strongest cross-peak.
    """
    x, y = (np.asarray(axis, dtype=float) for axis in axes)
    z = np.asarray(data, dtype=float)
    if z.shape != (len(y), len(x)) or min(z.shape) < 3 or not all(np.isfinite(a).all() for a in (x, y, z)):
        raise ValueError("COSY screening needs finite data[y, x].")
    magnitude = np.abs(z - np.median(z))
    rows, cols = _candidates(magnitude, CANDIDATE_FLOOR * float(magnitude.max()))
    column_top, row_top = magnitude.max(axis=0), magnitude.max(axis=1)
    sides = {True: [], False: []}
    for row, col in zip(rows, cols):
        a, b = float(x[col]), float(y[row])
        if abs(a - b) > COSY_DIAGONAL_PPM:
            near = max(float(column_top[max(0, col - 2):col + 3].max()), float(row_top[max(0, row - 2):row + 3].max()))
            sides[a > b].append({"id": f"cosy-{row}-{col}", "positions": [max(a, b), min(a, b)], "intensity": float(z[row, col]),
                                 "magnitude": float(magnitude[row, col]), "share": float(magnitude[row, col]) / near})
    upper, lower = (_merged(side, (.03, .03)) for side in (sides[True], sides[False]))
    peaks = []
    for peak in upper:
        mirror = next((other for other in lower if all(abs(a - b) <= .03 for a, b in zip(peak["positions"], other["positions"]))), None)
        if (mirror and min(peak["magnitude"], mirror["magnitude"]) >= COSY_SYMMETRY * max(peak["magnitude"], mirror["magnitude"])
                and min(peak["share"], mirror["share"]) >= COSY_RATIO):
            peaks.append({key: peak[key] for key in ("id", "positions", "intensity", "magnitude")})
    floor = TYPICAL_FLOOR * _typical(peaks)
    peaks = sorted((peak for peak in peaks if peak["magnitude"] >= floor), key=lambda peak: -peak["magnitude"])
    return {"experiment_id": experiment["id"], "dimension": 2, "kind": "COSY", "isotopes": ["1H", "1H"], "peaks": peaks,
            "parameters": {"method": SCAN_METHOD, "diagonal_ppm": COSY_DIAGONAL_PPM, "symmetry": COSY_SYMMETRY,
                           "row_column_share": COSY_RATIO, "typical_floor": TYPICAL_FLOOR},
            "provenance": {"data_hash": experiment["data_hash"], "axis_hashes": [a["values_hash"] for a in experiment["axes"]]}}


def _scan_hc(experiment, axes, data, tolerances):
    """Find signed 2D local maxima; report canonical [H, C] coordinates.

    Arrays follow the connector convention: axis 0 is X, axis 1 is Y and
    data[y, x]. Negative edited-HSQC correlations are as eligible as positive.
    Picking is deliberately separate from inferred assignments.

    The floor is a signal-to-noise against the map's own false maxima (``_false_levels``): a candidate stands
    ``SNR_FLOOR`` times above those of the typical 1H position and of its own. Candidates are merged within a
    multiplet's width, then cleaned by counts and by ratios to the peak an artifact comes from, none of which
    needs the sign of a peak:

    - a peak under 12% (HSQC, HMQC) or 5% (HMBC) of the strongest at its 1H position, or in an HSQC/HMQC at its
      13C position, is dropped as that peak's ridge;
    - a 1H position whose false maxima stand ``RIDGE_LEVEL`` times above the typical one's carries the ridge of its
      strongest peak, a dominant line (a solvent, a salt in excess), which is kept whatever its own level. In an
      HSQC/HMQC the rest of that line's 13C row is cleared (its skirt, sidebands and images); at each 1H position a
      peak must reach ``SKIRT_SHARE`` of the line's skirt there; and a 13C position that repeats at more than
      ``ROW_MOST`` 1H positions, each time under the skirt, holds the line's images and is cleared;
    - a 1H position still holding more peaks than one proton has carbons, in an HSQC/HMQC on carbons more than
      60 ppm apart (real overlap keeps its carbons close), is a ridge and keeps only its strongest peak (HMBC: those
      of at least a fifth of it);
    - HSQC/HMQC out of phase: the lobe of the other sign beside a stronger peak is dropped.

    ``parameters["ridges"]`` lists the dominant lines, each with ``band_ppm``: the stretch of the 1H axis around it
    whose false maxima stand ``RIDGE_LEVEL`` times above the typical ones, where a weak cross-peak cannot be seen.

    HSQC/HMQC only: a peak whose proton shift is impossible for its carbon shift, and possible one spectral width
    away (else two), is reported there with ``folded`` and with its place in the map as ``picked_positions``.
    ``signs_usable`` is False when the map is magnitude or out of phase (``parameters["signs"]`` says which): the
    sign of a peak then says nothing about CH against CH2.

    ``dropped``: every peak above the floor that the cleaning took out, with ``why`` (the rule and the peak or line it
    belongs to) and ``snr`` (its height over the typical false maxima): nothing above the floor leaves silently
    (peak cuts are always whatever is just above noise).
    """
    nuclei = experiment["isotopes"]
    kind = hc_kind(experiment)
    if experiment.get("dimension") != 2 or set(nuclei) != {"1H", "13C"} or not kind:
        raise ValueError("H–C screening supports HSQC, HMQC and HMBC with identified axes.")
    x, y = (np.asarray(axis, dtype=float) for axis in axes)
    z = np.asarray(data, dtype=float)
    if (z.shape != (len(y), len(x)) or min(z.shape) < 3
            or not all(np.isfinite(a).all() for a in (x, y, z))
            or not all(np.all(np.diff(a) > 0) or np.all(np.diff(a) < 0) for a in (x, y))):
        raise ValueError("2D screening needs finite data[y, x] and monotonic ppm axes.")
    hi, ci = nuclei.index("1H"), nuclei.index("13C")
    canonical_axes = [axes[hi], axes[ci]]
    proton, carbon = (np.asarray(axis, dtype=float) for axis in canonical_axes)
    step = [float(np.median(abs(np.diff(axis)))) for axis in (proton, carbon)]
    separation = [max(points * 1.5, least) for points, least in zip(step, MERGE_PPM)]
    magnitude = np.abs(z - np.median(z))
    oriented = magnitude if hi == 0 else magnitude.T   # [13C, 1H]
    reach = max(1, round(BAND_PPM[0] / step[0]))
    levels = _false_levels(oriented, max(1, round(separation[1] / step[1])), reach)   # one for each point of the 1H axis
    typical = float(np.median(levels))
    floor = SNR_FLOOR * typical
    rows, cols = _candidates(magnitude, floor)
    edges = (float(carbon.min()) + EDGE_PPM, float(carbon.max()) - EDGE_PPM) if np.ptp(carbon) > 4 * EDGE_PPM else (-np.inf, np.inf)
    points = [{"id": f"hc-{row}-{col}", "positions": [float((x[col], y[row])[i]) for i in (hi, ci)],
               "intensity": float(z[row, col]), "magnitude": float(magnitude[row, col]), "source_index": [int(row), int(col)]}
              for row, col in zip(rows, cols)]
    peaks = _merged([point for point in points if edges[0] <= point["positions"][1] <= edges[1]], separation)

    def at(peak):   # its point of the 1H axis
        return peak["source_index"][1 - hi]

    dropped = []

    def drop(peaks_out, why):
        for peak in peaks_out:
            dropped.append(dict(peak, why=why, snr=float(peak["magnitude"] / typical) if typical else None))

    def place(peak):
        return f"{peak['positions'][0]:.2f} / {peak['positions'][1]:.1f}"

    ridges, kept = [], []
    for band in _bands(peaks, 0, BAND_PPM[0]):
        head = band[0]
        loud = levels[at(head)] > RIDGE_LEVEL * typical
        if loud:
            ridges.append({"proton_ppm": head["positions"][0], "carbon_ppm": head["positions"][1], "peaks": len(band), "height": head["magnitude"],
                           "head": head["id"], "band_ppm": _run(proton, levels > RIDGE_LEVEL * typical, at(head))})
        held = [peak for peak in band if peak is head and loud
                or peak["magnitude"] >= max(RATIO[kind] * head["magnitude"], SNR_FLOOR * levels[at(peak)])]
        if not loud:   # a dominant line's t1 ridge (hundreds of maxima along its column) is one entry of "ridges"
            drop([peak for peak in band if all(peak is not other for other in held) and peak["magnitude"] < RATIO[kind] * head["magnitude"]],
                 f"ridge of the peak at {place(head)} (under {RATIO[kind]:.0%} of it at its 1H position)")
        kept += held   # a peak under its own 1H position's false maxima is noise there, not dropped
    peaks = kept
    for ridge in ridges if kind != "HMBC" else ():   # strongest first
        skirt = maximum_filter1d(oriented[np.abs(carbon - ridge["carbon_ppm"]) <= BAND_PPM[1]].max(axis=0), 2 * reach + 1)
        under = [peak for peak in peaks if peak["magnitude"] < skirt[at(peak)]]
        images = {peak["id"] for row in _bands(under, 1, BAND_PPM[1]) if len(row) > ROW_MOST for peak in row}
        line = f"{ridge['proton_ppm']:.2f} / {ridge['carbon_ppm']:.1f}"
        held = [peak for peak in peaks if peak["id"] not in images and peak["magnitude"] >= SKIRT_SHARE * skirt[at(peak)] and not (
            peak["magnitude"] < ridge["height"] and abs(peak["positions"][1] - ridge["carbon_ppm"]) <= BAND_PPM[1])]
        ids = {peak["id"] for peak in held}
        for peak in peaks:
            if peak["id"] not in ids:
                drop([peak], f"image of the dominant line at {line}" if peak["id"] in images else
                     f"on the 13C row of the dominant line at {line}" if abs(peak["positions"][1] - ridge["carbon_ppm"]) <= BAND_PPM[1] else
                     f"under the skirt of the dominant line at {line}")
        peaks = held
    kept = []
    for band in _bands(peaks, 0, BAND_PPM[0]):
        spread = max(peak["positions"][1] for peak in band) - min(peak["positions"][1] for peak in band)
        whole = band
        if len(band) > MOST[kind] and kind == "HMBC":
            band = [peak for peak in band if peak["magnitude"] >= .2 * band[0]["magnitude"]][:MOST[kind]]
        elif len(band) > MOST[kind] and spread > RIDGE_SPAN_PPM:
            band = band[:1]
        drop([peak for peak in whole if all(peak is not other for other in band)],
             f"a crowded 1H position: more than {MOST[kind]} peaks with {place(whole[0])}, the strongest kept")
        kept += band
    peaks = kept
    if kind != "HMBC":
        rows_13c = _bands(peaks, 1, BAND_PPM[1])
        peaks = [peak for row in rows_13c for peak in row if peak["magnitude"] >= RATIO[kind] * row[0]["magnitude"]]
        for row in rows_13c:
            drop([peak for peak in row if peak["magnitude"] < RATIO[kind] * row[0]["magnitude"]],
                 f"ridge of the peak at {place(row[0])} (under {RATIO[kind]:.0%} of it at its 13C position)")
    peaks.sort(key=lambda peak: -peak["magnitude"])
    box = [max(1, round(width / points)) for width, points in zip((LOBE_PPM, BAND_PPM[1]), step)]   # 1H, 13C points
    signs = _signs(z, peaks, box if hi == 1 else box[::-1], experiment)
    if kind != "HMBC":
        if signs == "out of phase":
            lobes = [peak for peak in peaks if any(
                other["magnitude"] > peak["magnitude"] and other["intensity"] * peak["intensity"] < 0
                and abs(other["positions"][0] - peak["positions"][0]) <= LOBE_PPM and abs(other["positions"][1] - peak["positions"][1]) <= BAND_PPM[1]
                for other in peaks)]
            drop(lobes, "the other-sign lobe of a stronger peak beside it (the map is out of phase)")
            peaks = [peak for peak in peaks if all(peak is not other for other in lobes)]
        width = float(np.ptp(carbon)) * len(carbon) / (len(carbon) - 1)
        for peak in peaks:
            unfolded = _unfolded(*peak["positions"], width)
            if unfolded is not None:
                peak.update(folded=True, picked_positions=peak["positions"], positions=[peak["positions"][0], unfolded])
    return {"experiment_id": experiment["id"], "dimension": 2, "kind": kind,
            "isotopes": ["1H", "13C"], "peaks": peaks, "signs_usable": signs == "usable",
            "dropped": sorted(dropped, key=lambda peak: -peak["magnitude"]),
            "ranges_ppm": [[float(np.min(a)), float(np.max(a))] for a in canonical_axes],
            "tolerances_ppm": [tolerances["1H"], tolerances["13C"]],
            "parameters": {"method": SCAN_METHOD, "both_signs": True, "separation_ppm": separation, "floor": floor, "signs": signs,
                           "ridges": [{key: ridge[key] for key in ("proton_ppm", "carbon_ppm", "peaks", "band_ppm")} for ridge in ridges
                                      if ridge["head"] in {peak["id"] for peak in peaks}], "candidates": len(points)},
            "provenance": {"data_hash": experiment["data_hash"],
                           "axis_hashes": [a["values_hash"] for a in experiment["axes"]],
                           "source_axis_order": nuclei}}


def _run(axis, loud, index):
    """[low, high] ppm of the unbroken run of ``loud`` points of ``axis`` that holds ``index``."""
    low = high = index
    while low > 0 and loud[low - 1]:
        low -= 1
    while high < len(axis) - 1 and loud[high + 1]:
        high += 1
    return sorted((float(axis[low]), float(axis[high])))


def _signs(z, peaks, box, experiment):
    """Whether the signs of an H-C map's peaks can be read: "usable", "magnitude" or "out of phase".

    Magnitude: the reader says so (``processing["signed"]`` False, from PH_mod), or under ``NEGATIVE_SHARE`` of the
    map's non-zero points are negative. Out of phase: the test is made on the strongest peaks, whatever they are.
    Within ``box`` (rows, columns either side) of each of the ``PHASE_PEAKS`` strongest, the map's tallest point of
    the other sign is taken; the median of these lobes is ``PHASE_LOBE`` of its peak or more. An absorptive line has
    no such lobe; a line 60 degrees out of phase has one a third of its height, and at 90 degrees one of equal size."""
    negative, positive = int((z < 0).sum()), int((z > 0).sum())
    if (experiment.get("processing") or {}).get("signed") is False or negative < NEGATIVE_SHARE * (negative + positive):
        return "magnitude"
    lobes = []
    for peak in peaks[:PHASE_PEAKS]:
        row, col = peak["source_index"]
        around = z[max(0, row - box[0]):row + box[0] + 1, max(0, col - box[1]):col + box[1] + 1]
        lobes.append(float((-np.sign(peak["intensity"]) * around).max()) / peak["magnitude"])
    return "out of phase" if len(lobes) >= 3 and float(np.median(lobes)) >= PHASE_LOBE else "usable"


def _possible(h_ppm, c_ppm):
    """Whether a hydrogen at ``h_ppm`` can sit on a carbon at ``c_ppm``: sp3 and alkyne C-H, sp2 C-H (alkene, arene,
    formyl on N or O), aldehyde. The ranges are wide, so that only a clear misfit counts as impossible."""
    return (h_ppm <= 6.6 and -5. <= c_ppm <= 100.) or (4.3 <= h_ppm <= 9.6 and 90. <= c_ppm <= 165.) or (h_ppm >= 9. and 175. <= c_ppm <= 210.)


def _unfolded(h_ppm, c_ppm, width):
    """The carbon shift a folded H-C peak comes from, or None: its proton shift is impossible for the carbon shift
    it was picked at and possible one spectral ``width`` away (else two), on one side only."""
    if _possible(h_ppm, c_ppm):
        return None
    for count in (1, 2):
        fits = [c_ppm + sign * count * width for sign in (1, -1) if _possible(h_ppm, c_ppm + sign * count * width)]
        if fits:
            return fits[0] if len(fits) == 1 else None
    return None


def in_window(scan, h_ppm, c_ppm) -> bool:
    """Whether a predicted (1H, 13C) position lies inside the window an H-C map was acquired over (``scan`` from
    ``scan_hc``). Outside it the map is silent: a missing cross-peak there says nothing about the compound. A
    cross-peak from outside the window can still show, folded (``folded`` on a picked peak)."""
    return all(low <= ppm <= high for ppm, (low, high) in zip((h_ppm, c_ppm), scan["ranges_ppm"]))


def _expanded(molecule):
    """The saved structure with hydrogens added and each atom ID's index in it; (None, {}) without a usable mapping."""
    from rdkit import Chem

    mol = Chem.MolFromMolBlock((molecule or {}).get("molblock", ""), removeHs=False)
    ids = (molecule or {}).get("atom_ids", [])
    if mol is None or len(ids) != mol.GetNumAtoms() or len(set(ids)) != len(ids):
        return None, {}
    expanded = Chem.AddHs(mol)
    mapped = list(ids)
    for index in range(mol.GetNumAtoms(), expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        mapped.append(f"{ids[parent]}:generated-H-{index}")
    return expanded, {identifier: index for index, identifier in enumerate(mapped)}


def expected_hc(molecule, source, kind):
    """Use verified atom IDs and molecular bonds, never ppm proximity as connectivity."""
    from rdkit import Chem

    if not molecule or not source:
        return [], "Needs mapped proton and carbon predictions in this solvent."
    if source.get("molecule_id") not in (None, molecule["id"]):
        return [], "Prediction belongs to a different saved structure."
    identity = source.get("bundle", {}).get("candidate_identity_key") or source.get("bundle", {}).get("identity_key")
    if identity and identity != molecule.get("identity_key"):
        return [], "Prediction structure identity does not match."
    expanded, lookup = _expanded(molecule)
    if expanded is None:
        return [], "Saved atom mapping is unavailable."
    distances = Chem.GetDistanceMatrix(expanded)
    resonances = source.get("bundle", {}).get("resonances", {})
    prepared = {}
    for isotope, number in (("1H", 1), ("13C", 6)):
        prepared[isotope] = []
        for marker, row in enumerate(resonances.get(isotope, [])):
            ppm = row.get("shift_ppm")
            atom_ids = row.get("atom_ids", [])
            if (not isinstance(ppm, (int, float)) or not math.isfinite(ppm) or not atom_ids
                    or any(a not in lookup or expanded.GetAtomWithIdx(lookup[a]).GetAtomicNum() != number for a in atom_ids)):
                continue
            prepared[isotope].append((marker, row))
    if not all(prepared.values()):
        return [], "Needs explicit mapped H and C shifts; unassigned ranges cannot establish H–C pairs."
    expected = []
    allowed = (2, 3) if kind == "HMBC" else (1,)
    for hmarker, h in prepared["1H"]:
        for cmarker, c in prepared["13C"]:
            pairs = [[hid, cid] for hid in h["atom_ids"] for cid in c["atom_ids"]
                     if distances[lookup[hid], lookup[cid]] in allowed]
            if pairs:
                expected.append({"positions": [h["shift_ppm"], c["shift_ppm"]], "atom_pairs": pairs,
                                 "marker_indices": [hmarker, cmarker], "prediction_id": source["id"]})
    return expected, ("" if expected else "No applicable mapped H–C pairs in this candidate.")


PATTERN_METHOD = "pattern-match-v3"
PATTERN_UNITS = {"1H": 0.15, "13C": 1.0}   # nominal prediction error in ppm; distances are counted in these units


def _amide_n_alkyls():
    """O=C-N(C)(C): the two sp3 carbons on an amide nitrogen (matched atoms 3 and 4)."""
    from rdkit import Chem
    return Chem.MolFromSmarts("[OX1]=[CX3]-[NX3](-[CX4])-[CX4]")


def hc_signals(molecule, source, atoms=False):
    """Predicted HSQC cross-peaks [1H, 13C] of a compound, from its mapped shifts and bonds.

    One cross-peak per protonated carbon, or two when its hydrogens are predicted more than
    0.1 ppm apart. Carbons that the structure's symmetry makes equivalent (the two ortho carbons of a
    para-substituted ring) give one cross-peak at their mean, as they do in the spectrum.
    Carbons on boron are left out: their signals are broadened and often missing.
    With ``atoms`` each cross-peak comes as (position, carbon atom IDs, hydrogen atom IDs).
    """
    from rdkit import Chem

    pairs, _ = expected_hc(molecule, source, "HSQC")
    mol = Chem.MolFromMolBlock((molecule or {}).get("molblock", ""), removeHs=False)
    on_boron = set() if mol is None else {
        atom_id for atom, atom_id in zip(mol.GetAtoms(), molecule.get("atom_ids", []))
        if any(neighbour.GetAtomicNum() == 5 for neighbour in atom.GetNeighbors())}
    same = {} if mol is None else dict(zip(molecule.get("atom_ids", []), equivalence.ranks(mol)))
    if mol is not None:   # an amide's two N-alkyls are not equivalent in the tube (slow C-N rotation: syn and anti)
        ids = molecule.get("atom_ids", [])
        for match in mol.GetSubstructMatches(_amide_n_alkyls()):
            for index in match[3:]:
                same[ids[index]] = ("amide N-alkyl", ids[index])
    by_carbon = {}
    for pair in pairs:
        carbon = pair["atom_pairs"][0][1]
        if carbon not in on_boron:
            by_carbon.setdefault(same.get(carbon, carbon), {}).setdefault(carbon, []).append(
                (pair["positions"], [hydrogen for hydrogen, _ in pair["atom_pairs"]]))
    signals = []
    for carbons in by_carbon.values():
        # Equivalent carbons are predicted a little apart only because one 3D shape was used: take their mean.
        shift = float(np.mean([position[1] for found in carbons.values() for position, _ in found]))
        positions = sorted(([position[0], shift], hydrogens) for found in carbons.values() for position, hydrogens in found)
        clusters = [[positions[0]]]
        for item in positions[1:]:
            if item[0][0] - clusters[-1][-1][0][0] <= 0.1:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        signals.extend(([float(np.mean([position[0] for position, _ in cluster])), float(cluster[0][0][1])], sorted(carbons),
                        sorted({hydrogen for _, hydrogens in cluster for hydrogen in hydrogens})) for cluster in clusters)
    signals.sort(key=lambda signal: signal[0])
    return signals if atoms else [position for position, _, _ in signals]


def hmbc_carbon_signals(molecule, source, atoms=False):
    """Predicted HMBC cross-peaks [1H, 13C] to carbons that bear no hydrogen: carbonyls and substituted ring carbons.

    These carbons are invisible to an HSQC and are often where look-alike compounds differ (an acid, its anhydride
    and its acyl fluoride share their ring CH signals). One cross-peak per such carbon and per hydrogen on carbon
    two or three bonds away; symmetry-equivalent carbons count once. An HMBC cross-peak is often missing, so these
    signals count as evidence only when seen. With ``atoms`` each cross-peak comes as (position, carbon atom IDs).
    """
    from rdkit import Chem

    pairs, _ = expected_hc(molecule, source, "HMBC")
    mol = Chem.MolFromMolBlock((molecule or {}).get("molblock", ""), removeHs=False)
    if mol is None or not pairs:
        return []
    ids = molecule.get("atom_ids", [])
    bare = {atom_id for atom, atom_id in zip(mol.GetAtoms(), ids)
            if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs(includeNeighbors=True) == 0}
    on_carbon = {atom_id for atom, atom_id in zip(mol.GetAtoms(), ids) if atom.GetAtomicNum() == 6}
    same = dict(zip(ids, equivalence.ranks(mol)))
    groups = {}
    for pair in pairs:
        hydrogen, carbon = pair["atom_pairs"][0]
        if carbon in bare and hydrogen.split(":generated-H-")[0] in on_carbon:
            groups.setdefault(same[carbon], []).append((pair["positions"], carbon))
    signals = []
    for found in groups.values():
        shift = float(np.mean([position[1] for position, _ in found]))
        protons = []
        for proton in sorted(position[0] for position, _ in found):
            if not protons or proton - protons[-1][-1] > 0.1:
                protons.append([proton])
            else:
                protons[-1].append(proton)
        signals.extend(([float(np.mean(cluster)), shift], sorted({carbon for _, carbon in found})) for cluster in protons)
    signals.sort(key=lambda signal: signal[0])
    return signals if atoms else [position for position, _ in signals]


def cosy_signals(molecule, source, atoms=False):
    """Predicted COSY cross-peaks [higher 1H, lower 1H] of a compound, from its mapped shifts and bonds.

    One cross-peak for each pair of hydrogens on carbon that are two or three bonds apart
    (geminal or vicinal) and predicted more than 0.1 ppm apart. Exchangeable hydrogens and
    longer-range couplings (four bonds and more: allylic, W, meta) are left out: their cross-peaks are often missing.
    With ``atoms`` each cross-peak comes as (position, the atom IDs of its hydrogens).
    """
    from itertools import combinations
    from rdkit import Chem

    expanded, lookup = _expanded(molecule)
    if expanded is None or not source:
        return []
    shifts = {}
    for row in source.get("bundle", {}).get("resonances", {}).get("1H", []):
        ppm = row.get("shift_ppm")
        for atom_id in row.get("atom_ids", []):
            index = lookup.get(atom_id)
            if (isinstance(ppm, (int, float)) and math.isfinite(ppm) and index is not None
                    and expanded.GetAtomWithIdx(index).GetAtomicNum() == 1
                    and expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetAtomicNum() == 6):
                shifts[index] = float(ppm)
    distances = Chem.GetDistanceMatrix(expanded)
    names = {index: identifier for identifier, index in lookup.items()}
    signals = []   # (position, hydrogens): pairs predicted at one place are one cross-peak
    for a, b in combinations(sorted(shifts), 2):
        high, low = max(shifts[a], shifts[b]), min(shifts[a], shifts[b])
        if distances[a, b] not in (2, 3) or high - low <= COSY_DIAGONAL_PPM:
            continue
        same = next((signal for signal in signals if abs(high - signal[0][0]) <= .03 and abs(low - signal[0][1]) <= .03), None)
        if same is None:
            signals.append(([high, low], {names[a], names[b]}))
        else:
            same[1].update((names[a], names[b]))
    signals.sort(key=lambda signal: signal[0])
    return [(position, sorted(hydrogens)) for position, hydrogens in signals] if atoms else [position for position, _ in signals]


def pattern_match(signals, peaks, units):
    """How closely a compound's predicted signals sit to detected peaks, one peak per signal.

    ``signals`` and ``peaks`` are lists of positions with the same number of coordinates
    ([13C], [1H, 13C] or [1H, 1H]); ``units`` are the prediction errors of those coordinates: one set for all
    signals, or one set per signal.
    The score is the mean squared distance in those units under the best assignment, with a
    signal further than three units from every free peak counted as nine. Lower is closer.
    It ranks candidates for inspection; it says nothing about amounts and is not a probability.
    """
    from scipy.optimize import linear_sum_assignment

    if not len(signals):
        return None
    signals = np.asarray(signals, dtype=float).reshape(len(signals), -1)
    peaks = np.asarray(peaks, dtype=float).reshape(len(peaks), -1) if len(peaks) else np.empty((0, signals.shape[1]))
    scale = np.asarray(units, dtype=float)
    distance = (((signals[:, None, :] - peaks[None, :, :]) / (scale[:, None, :] if scale.ndim == 2 else scale)) ** 2).sum(axis=2)
    cost = np.hstack([np.minimum(distance, 9.), np.full((len(signals), len(signals)), 9.)])   # a signal may stay unmatched
    rows, cols = linear_sum_assignment(cost)
    found = (cols < len(peaks)) & (cost[rows, cols] < 9.)
    errors = np.abs(signals[rows[found]] - peaks[cols[found]]).mean(axis=0) if found.any() else np.full(signals.shape[1], np.nan)
    return {"score": float(cost[rows, cols].mean()), "matched": int(found.sum()), "total": len(signals),
            "mean_error_ppm": [None if np.isnan(value) else float(value) for value in errors],
            "missing": [signals[row].tolist() for row, ok in zip(rows, found) if not ok],
            "assignments": [[signals[row].tolist(), peaks[col].tolist()] for row, col, ok in zip(rows, cols, found) if ok]}


def screen_hc(candidates, sources, molecules, scan):
    expected, reasons = {}, {}
    for candidate in candidates:
        values, reason = expected_hc(molecules.get(candidate.get("molecule_id")), sources.get(candidate["id"]), scan["kind"])
        groups = []
        for value in sorted(values, key=lambda item: item["positions"]):
            if not in_window(scan, *value["positions"]):
                continue
            # Merge unresolved/equivalent predictions, preventing duplicated support.
            group = next((g for g in groups if all(abs(a-b) <= tol for a, b, tol in
                         zip(value["positions"], g["positions"], scan["tolerances_ppm"]))), None)
            if group is None:
                groups.append(deepcopy(value))
            else:
                group["atom_pairs"].extend(pair for pair in value["atom_pairs"] if pair not in group["atom_pairs"])
        expected[candidate["id"]], reasons[candidate["id"]] = groups, reason
    results = {}
    for candidate in candidates:
        identifier = candidate["id"]
        groups = expected[identifier] if candidate.get("included", True) else []
        used, matches = set(), []
        for group in groups:
            choices = [peak for peak in scan["peaks"] if peak["id"] not in used and all(
                abs(a-b) <= tol for a, b, tol in zip(group["positions"], peak["positions"], scan["tolerances_ppm"]))]
            if not choices:
                continue
            peak = min(choices, key=lambda p: sum(((a-b)/tol)**2 for a, b, tol in
                         zip(group["positions"], p["positions"], scan["tolerances_ppm"])))
            used.add(peak["id"])
            shared = any(all(abs(a-b) <= 2*tol for a, b, tol in zip(
                group["positions"], other["positions"], scan["tolerances_ppm"]))
                for other_id, other_groups in expected.items() if other_id != identifier
                and next(c.get("included", True) for c in candidates if c["id"] == other_id)
                for other in other_groups)
            matches.append(dict(group, observed_positions=peak["positions"], observed_peak_id=peak["id"],
                                experiment_id=scan["experiment_id"], shared=shared, tentative=True))
        distinctive = sum(not m["shared"] for m in matches)
        fraction = len(matches)/len(groups) if groups else 0.
        specificity = .45 if not distinctive else .8 if distinctive == 1 else 1.
        results[identifier] = {"eligible": bool(groups), "kind": scan["kind"], "experiment_id": scan["experiment_id"],
            "matched_count": len(matches), "total_count": len(groups), "matches": matches,
            "agreement_score": 100*fraction*specificity,
            "reason": reasons[identifier] or ("No predicted pairs in the acquired window." if not groups else ""),
            "interpretation": ("Possible 2–3 bond HMBC correlations; absent peaks are neutral."
                               if scan["kind"] == "HMBC" else "Possible directly bonded H–C correlations."),
            "limitation": "Shift-based correlation screen, not a simulated 2D spectrum or an experimental assignment.",
            "provenance": dict(scan["provenance"], tolerances_ppm=scan["tolerances_ppm"])}
    return results


def aggregate(candidates, per_experiment, hc_results, coverage):
    """Equal 1D trace weights and bounded, positive-only additional 2D support.

    Comparison groups retain exactly the same methods and acquired coverage.
    Missing/unassessed channels cannot be mistaken for measurements of absence.
    """
    from .spectral_screen import screen_candidates

    empty = {row["candidate_id"]: row for row in screen_candidates(candidates, [], [])}
    results = []
    for candidate in candidates:
        identifier = candidate["id"]
        all_rows = [rows[identifier] for rows in per_experiment.values()]
        usable = [row for row in all_rows if row["eligible"]]
        correlations = [rows[identifier] for rows in hc_results.values()]
        usable_hc = [row for row in correlations if row["eligible"]]
        row = deepcopy(usable[0] if usable else empty[identifier])
        row["spectrum_coverage"] = deepcopy(coverage)
        by_id = {entry["experiment_id"]: entry for entry in row["spectrum_coverage"]}
        for entry in by_id.values():
            if entry["status"] == "Pending":
                entry.update(status="Unassessed", reason="No compatible completed prediction or assigned reference for this channel and solvent.")
        for experiment_id, rows in per_experiment.items():
            channel = rows[identifier]
            by_id[experiment_id].update(status="Used" if channel["eligible"] else "Unassessed",
                                        reason="" if channel["eligible"] else channel["reason"])
        for channel in correlations:
            by_id[channel["experiment_id"]].update(status="Used" if channel["eligible"] else "Unassessed", reason=channel["reason"])
        row["correlation_support"] = correlations
        if not usable and not usable_hc:
            if candidate.get("included", True) and coverage and all(c["status"] in {"Excluded", "Duplicate"} for c in coverage):
                row["reason"] = "Review spectrum setup before ranking; see Spectra considered for the reference or sample issue."
            results.append(row)
            continue
        row["eligible"] = True
        for field in ("matches", "missing", "omitted", "warnings"):
            row[field] = [value for channel in usable for value in channel.get(field, [])]
        for field in ("matched_group_count", "total_group_count", "distinctive_match_count",
                      "shared_match_count", "dependent_group_count", "missing_group_count"):
            row[field] = sum(channel[field] for channel in usable)
        direct = [value for value in usable_hc if value["kind"] in {"HSQC", "HMQC"}]
        long_range = [value for value in usable_hc if value["kind"] == "HMBC"]
        direct_agreement = sum(v["agreement_score"] for v in direct)/len(direct) if direct else 0.
        long_agreement = sum(v["agreement_score"] for v in long_range)/len(long_range) if long_range else 0.
        base = sum(v["screening_score"] for v in usable)/len(usable) if usable else 0.
        # 2D-only reviews remain useful, but connectivity alone never claims full support.
        bonus = (12 if usable else 70)*direct_agreement/100 + (6 if usable or direct else 45)*long_agreement/100
        row.update(screening_score=round(min(100., base+bonus), 1), shift_only_score=round(base, 1),
                   correlation_bonus_points=round(bonus, 1), method=METHOD)
        row["prediction_ids"] = list(dict.fromkeys(v["prediction_id"] for v in usable))
        row["provenance"] = deepcopy(row.get("provenance", {}))
        row["provenance"]["spectra"] = [s for v in usable for s in v["provenance"]["spectra"]]
        row["provenance"]["aggregation"] = "Mean compatible 1D agreement; positive-only 2D support (HSQC/HMQC ≤12, HMBC ≤6 points with 1D)."
        comparison = [[experiment_id, rows[identifier]["comparison_group"]]
                      for experiment_id, rows in sorted(per_experiment.items()) if rows[identifier]["eligible"]]
        for value in usable_hc:
            comparison.append([value["experiment_id"], value["kind"], value.get("source_method"), value["provenance"]])
        row["comparison_group"] = input_hash(comparison)
        row["reason"] = "Combined spectral support; review assignments and coverage before recording evidence."
        results.append(row)
    return results


def rank_and_grade(rows):
    groups = {}
    for row in rows:
        row["support_level"] = support_level(row["screening_score"]) if row["eligible"] else None
        row["support_scale"] = "1–10 qualitative spectral support; not probability or abundance"
        if row["eligible"]:
            groups.setdefault(row["comparison_group"], []).append(row)
    for group in groups.values():
        for row in group:
            row["screening_rank"] = 1 + sum(other["screening_score"] > row["screening_score"] for other in group)
            row["comparison_group_size"] = len(group)
