"""Fast, read-only spectral screening; never presence probabilities or native evidence.

The deliberately simple ranking asks whether expected regions have visible positive
signals in a processed 1D trace. It cannot establish assignments, yield, abundance,
or candidate identity. In particular, solvent/contaminant peaks can support an
incorrect hypothesis, and missing weak/broad/exchanging peaks are inconclusive.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


METHOD = "tentative-spectral-screen-v3"
DEFAULT_TOLERANCES = {"1H": .20, "13C": 2.0}
LIMITATIONS = [
    "Screening points and ranks are uncalibrated heuristics, not presence probabilities or abundance.",
    "A nearby measured signal is a possible match, not an experimental atom assignment.",
    "Solvent, contaminants, other candidates and overlapping multiplets can produce false matches.",
    "Missing weak, broad or exchanging signals do not establish absence.",
    "Nearby expected atom shifts are grouped as overlapping regions, not asserted chemical equivalence.",
    "Model benchmark RMSE is not used as a confidence interval or likelihood.",
]


def _finite(value):
    return (isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value))


def _hash_array(value):
    array = np.ascontiguousarray(value, dtype="<f8")
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def _windows(values):
    result = []
    for value in values:
        if len(value) != 2 or not all(_finite(v) for v in value):
            raise ValueError("Excluded ppm windows need two finite endpoints.")
        result.append(sorted(float(v) for v in value))
    return sorted(result)


def _in_windows(value, windows):
    return any(low <= value <= high for low, high in windows)


def _solvent_key(value):
    key = str(value or "").strip().lower().replace(" ", "")
    return {"cdcl3": "chloroform", "chcl3": "chloroform", "dmso": "dimethylsulfoxide",
            "dmso-d6": "dimethylsulfoxide", "d2o": "water", "h2o": "water",
            "c6d6": "benzene", "c6h6": "benzene", "cd3od": "methanol",
            "methanol-d4": "methanol", "cd3cn": "acetonitrile", "acetonitrile-d3": "acetonitrile",
            "acetone-d6": "acetone", "thf-d8": "tetrahydrofuran", "thf": "tetrahydrofuran",
            "toluene-d8": "toluene", "cd2cl2": "dichloromethane"}.get(key, key)


NOISE_WINDOWS = 64      # stretches of a 1D spectrum whose spread is measured for its noise
NOISE_QUANTILE = .25    # their lower quartile is the noise: a crowded 1H spectrum still has a quarter of empty stretches


FLAT_RUN = 8            # equal points in a row that noise does not make: a blanked edge, a zeroed solvent region


def noise_sd(values) -> float:
    """The standard deviation of a spectrum's noise: the lower quartile of the spread of ``NOISE_WINDOWS`` equal
    stretches, each with its straight-line trend removed (the noise region of TopSpin's S/N, taken where it is quietest).
    A stretch holding ``FLAT_RUN`` equal points in a row is left out: it was blanked, and has no noise to measure.
    0 when no stretch is left (fewer than three points, or a flat trace).

    Point-to-point steps understate it: line broadening and zero-filling make neighboring points of the noise
    alike. On public spectra the step-based figure was 0.47 to 0.76 of this one, and on a simulated FID with 0.3 Hz
    broadening and two-fold zero-filling 0.34 of the true noise, which let baseline noise through as peaks.
    """
    return float(noise_rows(np.asarray(values, dtype=float).reshape(1, -1))[0])


def noise_rows(values) -> np.ndarray:
    """``noise_sd`` of every row of a 2D array at once: each stretch's straight-line residual from its sums in closed
    form, one stretch at a time across all rows."""
    z = np.asarray(values, dtype=float)
    spreads = []
    for columns in np.array_split(np.arange(z.shape[1]), min(NOISE_WINDOWS, max(1, z.shape[1] // 3))):
        if len(columns) < 3:
            continue
        piece, place = z[:, columns], np.arange(len(columns), dtype=float)
        x = place - place.mean()
        y = piece - piece.mean(axis=1, keepdims=True)
        slope = (y @ x) / (x @ x)
        residual = y - slope[:, None] * x[None, :]
        same = np.diff(piece, axis=1) == 0
        flat = np.lib.stride_tricks.sliding_window_view(same, min(FLAT_RUN, len(columns)) - 1, axis=1).all(axis=2).any(axis=1)
        spreads.append(np.where(flat, np.nan, np.sqrt(np.mean(residual ** 2, axis=1))))
    noise = np.zeros(len(z))
    if spreads:
        spreads = np.array(spreads)
        blanked = np.isnan(spreads)
        whole, part = ~blanked.any(axis=0), blanked.any(axis=0) & ~blanked.all(axis=0)
        noise[whole] = np.quantile(spreads[:, whole], NOISE_QUANTILE, axis=0)
        noise[part] = np.nanquantile(spreads[:, part], NOISE_QUANTILE, axis=0)
    return noise


def scan_spectrum(axis, data, isotope, *, experiment_id=None, data_hash=None, axis_hash=None,
                  tolerance_ppm=None, excluded_windows=(), prominence_snr=6.0,
                  peak_separation_ppm=None, eligible=True):
    """Find positive local maxima in original finite arrays without modifying them.

    Baseline subtraction is temporary display-independent preprocessing. A peak needs a prominence of
    ``prominence_snr`` times the noise (``noise_sd``) and nothing relative to taller peaks (the one
    floor of every method is a signal-to-noise ratio): the lines, feet and 13C satellites of a dominant
    solvent or reagent are taken away first (``conditioning``), not hidden behind a floor that also hides what lies near
    them. Peak positions remain original sampled ppm coordinates, including on a descending or nonuniform axis.
    Excluded windows are explicit; no solvent/contaminant region is silently removed.
    """
    if isotope not in DEFAULT_TOLERANCES:
        raise ValueError("Tentative screening supports acquired 1H or 13C traces only.")
    tolerance = DEFAULT_TOLERANCES[isotope] if tolerance_ppm is None else tolerance_ppm
    if not _finite(tolerance) or not 0 < tolerance <= 10:
        raise ValueError("Screening tolerance must be positive and at most 10 ppm.")
    if not _finite(prominence_snr) or not 1 <= prominence_snr <= 100:
        raise ValueError("Peak prominence multiplier must be between 1 and 100.")
    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 3
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Screening needs matching finite 1D arrays with at least three samples.")
    delta = np.diff(x)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Screening ppm coordinates must be strictly monotonic.")
    exclusions = _windows(excluded_windows)
    original_axis_hash, original_data_hash = _hash_array(x), _hash_array(y)
    descending = delta[0] < 0
    if descending:
        x, y = x[::-1], y[::-1]
    # Chunk medians follow a slow baseline drift without filtering the sharp peaks.
    bins = min(32, max(1, len(x) // 128))
    chunks = np.array_split(np.arange(len(x)), bins)
    centers = [float(np.median(x[indices])) for indices in chunks]
    medians = [float(np.median(y[indices])) for indices in chunks]
    baseline = np.interp(x, centers, medians)
    corrected = y - baseline
    noise = noise_sd(corrected)
    scale = float(np.max(np.abs(y)))
    numerical_floor = max(np.finfo(float).tiny, scale * 1e-12)
    noise = max(noise, numerical_floor)
    threshold = float(prominence_snr) * noise
    separation = (max(float(np.median(np.diff(x))) * 2, .008 if isotope == "1H" else .12)
                  if peak_separation_ppm is None else peak_separation_ppm)
    if not _finite(separation) or separation < 0:
        raise ValueError("Peak separation must be nonnegative finite ppm.")
    # Baseline interpolation alone must not manufacture a local signal maximum.
    maxima = np.flatnonzero((y[1:-1] >= y[:-2])
                           & (y[1:-1] > y[2:])
                           & (corrected[1:-1] >= threshold)) + 1
    peaks, excluded_peaks = [], []
    radius = max(float(tolerance) * 2, .05 if isotope == "1H" else 1.)
    for index in maxima:
        # A flat maximum is represented by its central original sampled point.
        first = last = int(index)
        while first > 0 and y[first - 1] == y[index]:
            first -= 1
        index = (first + int(index)) // 2
        left = min(int(np.searchsorted(x, x[index] - radius)), max(0, first - 1))
        right = max(int(np.searchsorted(x, x[index] + radius, side="right")), min(len(x), last + 2))
        # each side's base is the lowest point before the first one higher than the peak (topographic prominence): a
        # window running past a taller line reached the baseline beyond it, and the noise on that line's flank was picked
        before, after = corrected[left:index + 1], corrected[index:right]
        higher = np.flatnonzero(before > corrected[index])
        before = before[higher[-1]:] if higher.size else before
        higher = np.flatnonzero(after > corrected[index])
        after = after[:higher[0] + 1] if higher.size else after
        prominence = float(corrected[index] - max(np.min(before), np.min(after)))
        if prominence < threshold:
            continue
        source_index = len(x) - 1 - int(index) if descending else int(index)
        peak = {"id": f"screen-peak-{experiment_id or original_data_hash[:12]}-{source_index}",
                "source_index": source_index, "ppm": float(x[index]), "intensity": float(y[index]),
                "baseline_corrected_intensity": float(corrected[index]), "prominence": prominence,
                "prominence_snr": prominence / noise}
        (excluded_peaks if _in_windows(peak["ppm"], exclusions) else peaks).append(peak)
    # Only retain the strongest nearby maximum; splitting is not independent proof.
    retained = []
    for peak in sorted(peaks, key=lambda p: (-p["prominence"], p["ppm"])):
        if all(abs(peak["ppm"] - kept["ppm"]) >= separation for kept in retained):
            retained.append(peak)
    return {"method": METHOD, "isotope": isotope, "experiment_id": experiment_id,
            "eligible": bool(eligible), "range_ppm": [float(x[0]), float(x[-1])],
            "tolerance_ppm": float(tolerance), "excluded_windows": exclusions,
            "peaks": sorted(retained, key=lambda p: p["ppm"]), "excluded_peaks": excluded_peaks,
            "noise_sigma": noise, "prominence_threshold": threshold,
            "parameters": {"baseline": "chunk-medians-linear-interpolation", "baseline_bins": bins,
                           "prominence_snr": float(prominence_snr),
                           "peak_separation_ppm": float(separation), "prominence_radius_ppm": radius},
            "provenance": {"data_hash": data_hash or original_data_hash, "axis_hash": axis_hash or original_axis_hash,
                           "original_array_fingerprint": original_data_hash,
                           "original_axis_fingerprint": original_axis_hash},
            "limitations": list(LIMITATIONS)}


def _expected_groups(rows, scan):
    usable, omitted, invalid = [], [], 0
    low, high = scan["range_ppm"]
    for index, row in enumerate(rows):
        ppm = row.get("shift_ppm")
        bounds = row.get("ppm_range")
        if bounds is not None:
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or not all(_finite(v) for v in bounds):
                invalid += 1
                continue
            start, end = sorted(float(v) for v in bounds)
            ppm = None  # A literature range does not invent a precise line center.
        elif _finite(ppm):
            start = end = float(ppm)
        else:
            invalid += 1
            continue
        record = {"predicted_ppm": float(ppm) if ppm is not None else None,
                  "predicted_range_ppm": [start, end], "marker_index": index,
                  "atom_ids": list(row.get("atom_ids", [])),
                  "provider_indices": list(row.get("provider_indices", [])),
                  "source": row.get("source")}
        # Only actually acquired expected regions enter the denominator.
        if end < low or start > high:
            omitted.append(dict(record, reason="Outside acquired ppm window"))
        elif any(a <= start and end <= b for a, b in scan["excluded_windows"]):
            omitted.append(dict(record, reason="Inside an excluded ppm window"))
        else:
            record["acquired_range_ppm"] = [max(start, low), min(end, high)]
            usable.append(record)
    groups = []
    # Near atom centers share an expected region. This is an explicit heuristic,
    # not chemical-equivalence grouping or simulated multiplet generation.
    grouping = scan["tolerance_ppm"]
    for row in sorted(usable, key=lambda r: r["predicted_range_ppm"]):
        start, end = row["acquired_range_ppm"]
        if groups and start - groups[-1]["range_ppm"][0] <= grouping:
            groups[-1]["rows"].append(row)
            groups[-1]["range_ppm"][1] = max(groups[-1]["range_ppm"][1], end)
        else:
            groups.append({"range_ppm": [start, end], "rows": [row]})
    return groups, omitted, invalid


def _distance(value, bounds):
    low, high = bounds
    return low - value if value < low else value - high if value > high else 0.


AREA_SHARE = .1   # a 1H peak fits a predicted signal when its height is at least this share of the compound's height per
# hydrogen times the signal's hydrogens (multiplets split a signal's height several-fold, so the share is lenient)


FOOT_PPM, FOOT_SHARE = .05, .02   # a peak this close to a taller one and under this share of it is that line's foot, shim
# or truncation ripple (0.3 to 1 % of a line 0.02 to 0.05 ppm away), never a compound's signal of its own


def _foot(peak, options):
    """Whether ``peak`` is the foot of a taller peak among ``options`` (``FOOT_PPM``, ``FOOT_SHARE``): the matcher takes
    it only when nothing else within tolerance is left (a minor isomer's methyl ester, whose every signal is shared with
    the major one's, took a 13-sigma ripple 0.025 ppm from its own line)."""
    return any(abs(other["ppm"] - peak["ppm"]) <= FOOT_PPM and peak["prominence"] < FOOT_SHARE * other["prominence"] for other in options)


def _hydrogens(group):
    """The hydrogens a group of predicted 1H rows stands for (one row per hydrogen, or a row naming several)."""
    return sum(max(1, len(row["atom_ids"])) for row in group["rows"])


def _height_per_hydrogen(scan, groups):
    """A compound's 1H height per hydrogen in one spectrum: the median over its distinctive signal groups (all of them
    when it has none) of the tallest peak within tolerance over the group's hydrogens; None for another nucleus or
    without a peak. A shared or aromatic group's tallest peak is often another compound's (a minor isomer beside its
    major one), which would make every peak of the minor one look too small."""
    if scan["isotope"] != "1H":
        return None
    shares = []
    for group in [group for group in groups if group.get("distinctive")] or groups:
        near = [peak["prominence"] for peak in scan["peaks"] if _distance(peak["ppm"], group["range_ppm"]) <= scan["tolerance_ppm"]]
        if near:
            shares.append(max(near) / _hydrogens(group))
    return float(np.median(shares)) if shares else None


def _group_match(group, peak, scan, prediction):
    rows = group["rows"]
    nearest = min(rows, key=lambda row: _distance(peak["ppm"], row["acquired_range_ppm"]))
    ppm = nearest["predicted_ppm"]
    closest = min(max(peak["ppm"], nearest["acquired_range_ppm"][0]), nearest["acquired_range_ppm"][1])
    return {"marker_index": nearest["marker_index"], "marker_indices": [row["marker_index"] for row in rows],
            "predicted_ppm": ppm, "predicted_range_ppm": group["range_ppm"],
            "observed_ppm": peak["ppm"], "delta_ppm": peak["ppm"] - (ppm if ppm is not None else closest),
            "tolerance_ppm": scan["tolerance_ppm"], "observed_peak_id": peak["id"],
            "source_index": peak["source_index"], "intensity": peak["intensity"], "prominence": peak["prominence"],
            "atom_ids": list(dict.fromkeys(v for row in rows for v in row["atom_ids"])),
            "provider_indices": list(dict.fromkeys(v for row in rows for v in row["provider_indices"])),
            "nearest_atom_ids": nearest["atom_ids"], "nearest_provider_indices": nearest["provider_indices"],
            "sources": [row["source"] for row in rows if row["source"] is not None],
            "isotope": scan["isotope"], "experiment_id": scan["experiment_id"], "prediction_id": prediction["id"],
            "shared": group["shared"], "distinctive": group["distinctive"],
            "aromatic_region": group["aromatic_region"], "grouped_expected_count": len(rows)}


def screen_candidates(candidates, predictions, scans):
    """Return reproducible tentative agreement for candidates with comparable coverage.

    ``predictions`` contains completed prediction records with ``bundle.resonances``;
    a sourced literature expectation may instead provide ``ppm_range`` in a row.
    ``scans`` are scan_spectrum outputs. Nothing is written to an analysis store.
    Ranks are assigned only within the same experiment/nucleus/method coverage.
    """
    scans = [scan for scan in scans if scan.get("eligible", True)]
    latest = {}
    for prediction in sorted(predictions, key=lambda p: (p.get("created_at", ""), p.get("id", ""))):
        if prediction.get("status") == "completed":
            latest[prediction.get("candidate_id")] = prediction
    prepared = {}
    for candidate in candidates:
        prediction = latest.get(candidate["id"])
        if not prediction or not candidate.get("included", True):
            continue
        spectra, solvent_conflicts, warnings = [], [], []
        for scan in scans:
            rows = prediction.get("bundle", {}).get("resonances", {}).get(scan["isotope"], [])
            if rows:
                source_solvent = _solvent_key(prediction.get("bundle", {}).get("accepted_solvent",
                                                                            prediction.get("bundle", {}).get("solvent")))
                target_solvent = _solvent_key(scan.get("solvent"))
                if source_solvent and target_solvent and source_solvent != target_solvent:
                    solvent_conflicts.append(f"Expected shifts use {source_solvent}; spectrum uses {target_solvent}.")
                    continue
                if not source_solvent or not target_solvent:
                    warnings.append("Solvent is unspecified for one side; solvent compatibility is unqualified.")
                groups, omitted, invalid = _expected_groups(rows, scan)
                spectra.append({"scan": scan, "groups": groups, "omitted": omitted, "invalid": invalid})
        prepared[candidate["id"]] = {"prediction": prediction, "spectra": spectra,
                                     "solvent_conflicts": solvent_conflicts, "warnings": warnings}
    results = []
    for candidate in candidates:
        state = prepared.get(candidate["id"])
        base = {"candidate_id": candidate["id"], "method": METHOD, "eligible": False,
                "screening_score": None, "screening_rank": None, "comparison_group": None,
                "score_unit": "screening points out of 100; not a probability or percentage presence",
                "matches": [], "missing": [], "omitted": [], "matched_group_count": 0,
                "total_group_count": 0, "distinctive_match_count": 0, "shared_match_count": 0,
                "dependent_group_count": 0, "missing_group_count": 0, "source_kind": None,
                "warnings": list(dict.fromkeys(state["warnings"])) if state else [],
                "limitations": list(LIMITATIONS)}
        if not state or not any(s["groups"] for s in state["spectra"]):
            base["reason"] = ("Excluded from candidate set" if not candidate.get("included", True)
                              else "No completed compatible prediction" if not state
                              else "No eligible acquired 1D trace matches the predicted nuclei" if not state["spectra"]
                              else "No expected shifts inside an eligible acquired 1D window")
            if state and state["solvent_conflicts"] and not state["spectra"]:
                base["reason"] = "Solvent mismatch: " + " ".join(dict.fromkeys(state["solvent_conflicts"]))
            results.append(base)
            continue
        prediction = state["prediction"]
        bundle = prediction.get("bundle", {})
        scores, matches, missing, omitted, independent, dependent = [], [], [], [], 0, 0
        coverage = []
        for entry in state["spectra"]:
            scan, groups = entry["scan"], entry["groups"]
            omitted.extend(dict(row, isotope=scan["isotope"], experiment_id=scan["experiment_id"]) for row in entry["omitted"])
            if not groups:
                continue
            coverage.append((scan["experiment_id"], scan["isotope"], scan["provenance"]["data_hash"],
                             tuple(scan["range_ppm"]), scan["tolerance_ppm"],
                             tuple(tuple(w) for w in scan["excluded_windows"])))
            for group in groups:
                start, end = group["range_ppm"]
                aromatic = scan["isotope"] == "1H" and start >= 6 and end <= 8.5
                competitors = []
                for other_id, other in prepared.items():
                    if other_id == candidate["id"]:
                        continue
                    for other_entry in other["spectra"]:
                        if other_entry["scan"] is not scan:
                            continue
                        if any(max(start, g["range_ppm"][0]) <= min(end, g["range_ppm"][1]) + 2 * scan["tolerance_ppm"]
                               for g in other_entry["groups"]):
                            competitors.append(other_id)
                group.update(shared=bool(competitors) or aromatic, aromatic_region=aromatic,
                             distinctive=not competitors and not aromatic, competitors=list(dict.fromkeys(competitors)))
                group["weight"] = .25 if aromatic else .65 if competitors else 2.
            used = {}
            matched_weight, total_weight, distinctive = 0., 0., 0
            per_hydrogen = _height_per_hydrogen(scan, groups)
            # Candidate-specific regions take precedence over common crowded regions.
            for group in sorted(groups, key=lambda g: (-g["weight"], g["range_ppm"])):
                options = [peak for peak in scan["peaks"]
                           if _distance(peak["ppm"], group["range_ppm"]) <= scan["tolerance_ppm"]]
                # a peak whose height fits the group's hydrogens before the nearest: a tall line's foot never takes a methyl
                # singlet from the line it is the foot of (the nearest peak alone took a 13-sigma foot for a methyl ester)
                least = AREA_SHARE * _hydrogens(group) * per_hydrogen if per_hydrogen else 0.
                options.sort(key=lambda p: (_foot(p, options), p["prominence"] < least, _distance(p["ppm"], group["range_ppm"]),
                                            -p["prominence"], p["ppm"]))
                unused = [peak for peak in options if peak["id"] not in used]
                if not unused and options:
                    # This observed signal already supports an overlapping region.
                    # Keep the relationship visible, but count it only once.
                    match = _group_match(group, options[0], scan, prediction)
                    match.update(independent_support=False, shared_within_candidate=True)
                    matches.append(match)
                    dependent += 1
                    continue
                independent += 1
                total_weight += group["weight"]
                if unused:
                    peak = unused[0]
                    used[peak["id"]] = group
                    match = _group_match(group, peak, scan, prediction)
                    match.update(independent_support=True, shared_within_candidate=False,
                                 competing_candidate_ids=group["competitors"])
                    matches.append(match)
                    matched_weight += group["weight"]
                    distinctive += int(group["distinctive"])
                else:
                    missing.append({"isotope": scan["isotope"], "experiment_id": scan["experiment_id"],
                                    "prediction_id": prediction["id"], "predicted_range_ppm": group["range_ppm"],
                                    "marker_indices": [r["marker_index"] for r in group["rows"]],
                                    "atom_ids": [v for r in group["rows"] for v in r["atom_ids"]],
                                    "tolerance_ppm": scan["tolerance_ppm"], "distinctive": group["distinctive"],
                                    "reason": "No detected positive signal within the screening tolerance"})
            # Common/aromatic-only agreement has a ceiling: it weakly distinguishes identity.
            specificity = .45 + .35 * min(distinctive, 1) + .20 * int(distinctive >= 2)
            scores.append(100 * specificity * matched_weight / total_weight if total_weight else 0.)
        independent_matches = [match for match in matches if match["independent_support"]]
        distinctive_count = sum(match["distinctive"] for match in independent_matches)
        score = sum(scores) / len(scores)
        method = (prediction.get("provider"), bundle.get("model"), bundle.get("workflow"),
                  bundle.get("model_revision"), _solvent_key(bundle.get("accepted_solvent", bundle.get("solvent"))))
        comparison = hashlib.sha256(repr((method, sorted(coverage, key=repr))).encode()).hexdigest()
        base.update(eligible=True, prediction_id=prediction["id"], screening_score=round(score, 1),
                    source_kind=prediction.get("source_kind", bundle.get("source_kind", "model-prediction")),
                    comparison_group=comparison, matches=matches, missing=missing, omitted=omitted,
                    matched_group_count=len(independent_matches), total_group_count=independent,
                    distinctive_match_count=distinctive_count,
                    shared_match_count=sum(match["shared"] for match in independent_matches),
                    dependent_group_count=dependent, missing_group_count=len(missing),
                    label="Tentative support" if distinctive_count else "Weak / shared support" if independent_matches
                          else "No detected positive match",
                    reason="Tentative spectral agreement; inspect possible matched peaks before recording evidence.",
                    provenance={"prediction_id": prediction["id"], "provider": prediction.get("provider"),
                                "model": bundle.get("model"), "model_revision": bundle.get("model_revision"),
                                "source": bundle.get("source", prediction.get("source")),
                                "ranking_parameters": {
                                    "grouping": "expected centers span at most the configured ppm tolerance",
                                    "distinctive": "no overlapping expected region in the current candidate set; not diagnostic evidence",
                                    "aromatic_shared_window_1H_ppm": [6., 8.5],
                                    "region_weights": {"aromatic": .25, "shared": .65, "distinctive": 2.},
                                    "score": "weighted matched fraction times specificity ceiling; common-only45,one distinctive80,two100",
                                    "aggregation": "mean across compatible acquired traces; not independence or abundance"},
                                "spectra": [{"experiment_id": entry["scan"]["experiment_id"],
                                             "isotope": entry["scan"]["isotope"],
                                             "range_ppm": entry["scan"]["range_ppm"],
                                             "tolerance_ppm": entry["scan"]["tolerance_ppm"],
                                             "excluded_windows": entry["scan"]["excluded_windows"],
                                             "parameters": entry["scan"]["parameters"],
                                             **entry["scan"]["provenance"]} for entry in state["spectra"]]})
        results.append(base)
    groups = {}
    for result in results:
        if result["eligible"]:
            groups.setdefault(result["comparison_group"], []).append(result)
    for group in groups.values():
        ordered = sorted(group, key=lambda r: (-r["screening_score"], r["candidate_id"]))
        for index, result in enumerate(ordered):
            result["screening_rank"] = next(i + 1 for i, other in enumerate(ordered[:index + 1])
                                             if other["screening_score"] == result["screening_score"])
            result["comparison_group_size"] = len(group)
    return results
