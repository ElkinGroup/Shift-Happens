"""Fit every candidate compound to one 1D spectrum at the same time.

Each compound has one concentration, so all of its proton groups must find
signal area in proportion to their proton counts. A group may sit away from its
predicted shift by an amount set by the predictor's own uncertainty. Signal that
no candidate explains is left as unexplained; it is not evidence against anyone.

The model follows Venetos et al., J. Chem. Inf. Model. 2024 (doi 10.1021/acs.jcim.3c01864).
"""
from __future__ import annotations

import math

import numpy as np

from .spectral_screen import noise_sd


METHOD = "joint-mixture-fit-v4"
DEFAULT_SD_PPM = 0.20   # used only when a predictor supplies no uncertainty
CARBON_SD_PPM = 1.5     # the same, for carbon shifts
CARBON_MIN_SD_PPM = 1.0   # carbon predictions err by about 1.1 ppm on real data, more than the models report
_Q05_TO_Q95_IN_SD = 2 * 1.6449


def proton_groups(rows, *, labile_parents=(), default_sd=DEFAULT_SD_PPM, merge_ppm=0.1):
    """Merge per-hydrogen prediction rows into the signals a compound is expected to show.

    Hydrogens on one heavy atom (a methyl, a CH2) are averaged. Groups predicted closer
    together than both ``merge_ppm`` and their own uncertainty are then joined, because the
    prediction cannot tell them apart (the four methyls of a pinacol boronate become one
    12-proton signal). Precisely known shifts are therefore never merged.
    Hydrogens on the listed labile parents (O-H, N-H, S-H) are dropped: their shift and
    visibility depend on concentration, water and exchange.
    """
    merged = {}
    for index, row in enumerate(rows):
        ppm = row.get("shift_ppm")
        if not isinstance(ppm, (int, float)) or not math.isfinite(ppm):
            continue
        atom_ids = list(row.get("atom_ids") or [])
        parent = atom_ids[0].split(":")[0] if atom_ids else f"row-{index}"
        if parent in labile_parents:
            continue
        low, high = row.get("shift_q05_ppm"), row.get("shift_q95_ppm")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)) and high > low:
            sd = (high - low) / _Q05_TO_Q95_IN_SD
        else:
            sd = row.get("uncertainty_ppm") or default_sd
        group = merged.setdefault(parent, {"shifts": [], "sds": [], "protons": 0., "atom_ids": []})
        group["shifts"].append(float(ppm))
        group["sds"].append(float(sd))
        group["protons"] += float(row.get("weight", 1) or 1)
        group["atom_ids"].extend(atom_ids)
    signals = []
    for group in sorted(merged.values(), key=lambda g: np.mean(g["shifts"])):
        ppm, sd = float(np.mean(group["shifts"])), float(np.mean(group["sds"]))
        if signals and ppm - signals[-1]["last_ppm"] <= min(merge_ppm, max(sd, signals[-1]["sd"])):
            previous = signals[-1]
            total = previous["protons"] + group["protons"]
            previous.update(ppm=(previous["ppm"] * previous["protons"] + ppm * group["protons"]) / total,
                            sd=(previous["sd"] * previous["protons"] + sd * group["protons"]) / total,
                            protons=total, last_ppm=ppm, atom_ids=previous["atom_ids"] + group["atom_ids"])
        else:
            signals.append({"ppm": ppm, "sd": sd, "protons": group["protons"], "atom_ids": group["atom_ids"], "last_ppm": ppm})
    for signal in signals:
        del signal["last_ppm"]
    return signals


def _line_width(x, y, threshold):
    """Median full width at half maximum, in ppm, of the ten tallest lines above the threshold."""
    tops = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > threshold)) + 1
    widths = []
    for top in tops[np.argsort(y[tops])[::-1]]:
        left = right = top
        while left > 0 and y[left - 1] > y[top] / 2:
            left -= 1
        while right < len(y) - 1 and y[right + 1] > y[top] / 2:
            right += 1
        if y[left:right + 1].max() <= y[top]:   # a line's own top, not a noise wiggle on a taller line's flank
            widths.append(x[right] - x[left] + (x[-1] - x[0]) / (len(x) - 1))
            if len(widths) == 10:
                break
    return float(np.median(widths)) if widths else 0.


def carbon_signals(rows, required_parents, *, default_sd=CARBON_SD_PPM, min_sd=CARBON_MIN_SD_PPM, merge_ppm=0.5):
    """Signals a compound is expected to show in a proton-decoupled 13C spectrum.

    One signal per carbon. Carbons predicted within ``merge_ppm`` of each other share one signal,
    as symmetry-equivalent carbons do. A signal is ``required`` when any of its carbons is listed in
    ``required_parents``: the carbons a compound that is present must show (protonated, not on boron).
    """
    carbons = []
    for row in rows:
        ppm = row.get("shift_ppm")
        if not isinstance(ppm, (int, float)) or not math.isfinite(ppm):
            continue
        low, high = row.get("shift_q05_ppm"), row.get("shift_q95_ppm")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)) and high > low:
            sd = (high - low) / _Q05_TO_Q95_IN_SD
        else:
            sd = row.get("uncertainty_ppm") or default_sd
        atom_ids = list(row.get("atom_ids") or [])
        carbons.append({"ppm": float(ppm), "sd": max(float(sd), min_sd), "carbons": 1, "atom_ids": atom_ids,
                        "required": any(atom_id in required_parents for atom_id in atom_ids)})
    signals = []
    for carbon in sorted(carbons, key=lambda c: c["ppm"]):
        if signals and carbon["ppm"] - signals[-1]["last_ppm"] <= merge_ppm:
            previous = signals[-1]
            total = previous["carbons"] + 1
            previous.update(ppm=(previous["ppm"] * previous["carbons"] + carbon["ppm"]) / total,
                            sd=max(previous["sd"], carbon["sd"]), carbons=total, last_ppm=carbon["ppm"],
                            atom_ids=previous["atom_ids"] + carbon["atom_ids"],
                            required=previous["required"] or carbon["required"])
        else:
            signals.append(dict(carbon, last_ppm=carbon["ppm"]))
    for signal in signals:
        del signal["last_ppm"]
    return signals


def carbon_check(signals, peaks_ppm, *, max_z=3.0):
    """Give each expected carbon signal its own detected peak within ``max_z`` standard deviations.

    Returns how many required signals found a peak, the predicted shifts of those that did not,
    and every match. A required signal is placed before an optional one that wants the same peak.
    """
    from scipy.optimize import linear_sum_assignment

    peaks_ppm = np.asarray(peaks_ppm, dtype=float)
    unmatched = 1e6
    # One spare column per signal, so that any signal can stay unmatched.
    cost = np.full((len(signals), len(peaks_ppm) + len(signals)), unmatched)
    for i, signal in enumerate(signals):
        z = np.abs(peaks_ppm - signal["ppm"]) / signal["sd"]
        reach = z <= max_z
        cost[i, :len(peaks_ppm)][reach] = z[reach] ** 2 + (0. if signal["required"] else 100.)
    result = {"required": sum(s["required"] for s in signals), "found": 0, "missing": [], "matches": []}
    for i, p in zip(*linear_sum_assignment(cost)):
        signal = signals[i]
        if cost[i, p] < unmatched:
            result["matches"].append({"ppm": signal["ppm"], "observed_ppm": float(peaks_ppm[p]), "peak": int(p),
                                      "carbons": signal["carbons"], "required": signal["required"]})
            result["found"] += signal["required"]
        elif signal["required"]:
            result["missing"].append(signal["ppm"])
    return result


def carbon_level(signals, peaks_ppm, heights, *, max_z=3.0):
    """Tallest height at which every required carbon signal still finds its own peak, or None.

    In a crowded spectrum a carbon's nearest peak often belongs to a minor compound. Asking for the
    tallest set of peaks that accounts for all of a compound's carbons at once recovers the height
    of that compound's own carbons.
    """
    peaks_ppm, heights = np.asarray(peaks_ppm, dtype=float), np.asarray(heights, dtype=float)
    required = [signal for signal in signals if signal["required"]]
    levels = np.unique(heights)
    low, high, best = 0, len(levels) - 1, None
    while required and low <= high:   # found/not found is monotonic in the height cut, so bisect
        middle = (low + high) // 2
        if carbon_check(required, peaks_ppm[heights >= levels[middle]], max_z=max_z)["found"] == len(required):
            best, low = float(levels[middle]), middle + 1
        else:
            high = middle - 1
    return best


def integrate_spectrum(axis, data, *, bin_ppm=0.004, excluded_windows=(), snr=5.0, pad_ppm=0.01):
    """Reduce a spectrum to signal area per small ppm bin, grouped into signal regions.

    A region is one contiguous stretch of signal above the noise floor (a multiplet
    or several overlapping ones). Points inside excluded windows are removed.
    Areas are scaled to sum to one; nothing here assigns a signal to a compound.
    ``line_area_at_threshold`` is the area, on the same scale, of one line of this spectrum's
    typical width whose top sits exactly at the detection threshold: the largest line that
    can go undetected.
    """
    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 16:
        raise ValueError("Integration needs matching 1D arrays.")
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    # Chunk medians follow a slow baseline without flattening narrow peaks.
    chunks = np.array_split(np.arange(len(x)), min(32, max(1, len(x) // 128)))
    baseline = np.interp(x, [np.median(x[c]) for c in chunks], [np.median(y[c]) for c in chunks])
    y = y - baseline
    noise = max(noise_sd(y), float(np.max(np.abs(y))) * 1e-12, np.finfo(float).tiny)
    spacing = float(np.median(np.diff(x)))
    line_width = _line_width(x, y, snr * noise)
    signal = y > snr * noise
    pad = max(1, int(round(pad_ppm / spacing)))
    signal = np.convolve(signal, np.ones(2 * pad + 1), mode="same") > 0   # keep peak tails
    for low, high in excluded_windows:
        signal &= ~((x >= min(low, high)) & (x <= max(low, high)))
    width = np.gradient(x)
    area = np.where(signal, np.clip(y, 0, None) * width, 0.)
    centers, areas, regions = [], [], []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], signal.astype(int), [0]))))
    for region, (start, stop) in enumerate(zip(edges[::2], edges[1::2])):
        pieces = max(1, int(math.ceil((x[stop - 1] - x[start]) / bin_ppm)))
        for part in np.array_split(np.arange(start, stop), pieces):
            total = float(area[part].sum())
            if len(part) and total > 0:
                centers.append(float(np.average(x[part], weights=area[part])))
                areas.append(total)
                regions.append(region)
    areas = np.asarray(areas)
    scale = float(areas.sum()) or 1.
    return {"centers": np.asarray(centers), "areas": areas / scale, "regions": np.asarray(regions, dtype=int),
            "noise_sigma": noise, "area_scale": scale, "bin_ppm": bin_ppm, "line_width_ppm": line_width,
            "line_area_at_threshold": math.pi / 2 * line_width * snr * noise / scale,   # Lorentzian line
            "range_ppm": [float(x[0]), float(x[-1])],
            "excluded_windows": [sorted(map(float, w)) for w in excluded_windows]}


def find_peaks(spectrum, *, multiplet_ppm=0.03, valley=0.5, min_area=3e-4):
    """Split each signal region into peaks, each a whole multiplet where possible.

    The profile is smoothed over ``multiplet_ppm`` so the lines of one multiplet merge.
    Two neighbouring maxima stay one peak unless the dip between them falls below
    ``valley`` times the smaller maximum. Peaks holding less than ``min_area`` of the
    total signal are noise-sized and dropped.
    """
    centers, areas, regions = (np.asarray(spectrum[key]) for key in ("centers", "areas", "regions"))
    ppm, area, low_edge, high_edge = [], [], [], []
    for region in np.unique(regions):
        index = np.flatnonzero(regions == region)
        index = index[np.argsort(centers[index])]
        height = areas[index]
        if len(index) > 1:
            step = (centers[index[-1]] - centers[index[0]]) / (len(index) - 1)
            window = max(1, int(round(multiplet_ppm / step))) if step > 0 else 1
            height = np.convolve(height, np.ones(window) / window, mode="same")
        tops = [i for i in range(len(index))
                if (i == 0 or height[i] >= height[i - 1]) and (i == len(index) - 1 or height[i] > height[i + 1])]
        cuts, current = [0], tops[0]
        for top in tops[1:]:
            low = current + int(np.argmin(height[current:top + 1]))
            if low > cuts[-1] and height[low] < valley * min(height[current], height[top]):
                cuts.append(low)
                current = top
            elif height[top] > height[current]:
                current = top
        for start, stop in zip(cuts, cuts[1:] + [len(index)]):
            part = index[start:stop]
            if areas[part].sum() >= min_area:
                ppm.append(float(np.average(centers[part], weights=areas[part])))
                area.append(float(areas[part].sum()))
                low_edge.append(float(centers[part[0]]))
                high_edge.append(float(centers[part[-1]]))
    return {"ppm": np.asarray(ppm), "area": np.asarray(area),
            "low": np.asarray(low_edge), "high": np.asarray(high_edge)}


def calls_of(low, high, family_share, ids, cutoff):
    """present, absent or undetermined for each id, from its share's bounds, or its family's (``family_share``) when it
    has forms in the fit."""
    calls = {}
    for i in ids:
        lowest, highest = family_share.get(i, (low[i], high[i]))
        calls[i] = "present" if lowest >= cutoff else "absent" if highest < cutoff else "undetermined"
    return calls


def fit_mixture(components, spectrum, *, max_z=3.0, tolerance=0.25, cutoff=0.05, slack=0.02, vote_area=0.005,
                multiplet_ppm=0.03, hidden_lines=2, known_slack=0.1, ranges=True, time_limit=20.,
                carbon=None, carbon_response=2.0, families=(), share_groups=()):
    """Find the amounts of all candidates that together explain the most peaks.

    components: [{"id": ..., "groups": [{"ppm", "sd", "protons"}, ...], "measured": bool,
                  "carbons": carbon_signals(...) (optional)}, ...]
    spectrum:   the output of integrate_spectrum.
    carbon:     detected peaks of a 13C spectrum of the same sample, {"ppm": [...], "height": [...],
                "threshold": smallest height the peak picking accepts}, or None.

    Compounds marked ``measured`` (their shifts come from a real spectrum, so they are known
    to a few hundredths of a ppm) are fitted first, each to the largest amount its own peaks
    allow. The predicted compounds are then fitted to what is left, with the measured ones
    held within ``known_slack`` of that amount.

    Rules of the fit:
    - a compound has one amount, so each of its groups receives area in proportion to its protons.
      A group may fall short by the area that could go undetected: ``hidden_lines`` lines, each with
      its top at the detection threshold (two lines: a doublet lost in the noise). A weak signal
      below the threshold is not evidence that its compound is absent;
    - a group may only draw from peaks within ``max_z`` standard deviations of its predicted shift,
      and a match counts for less the further the peak is from the prediction;
    - a peak is either claimed, and then the candidates must explain at least ``1 - tolerance``
      of its area, or left wholly unexplained. This stops a candidate from borrowing part of a
      peak that belongs to something else;
    - each fully explained peak counts about once, however large it is (a peak of area A counts
      A / (A + vote_area)). Counting raw area instead lets one large unknown singlet outweigh
      several resolved one-proton peaks.

    - with a 13C spectrum, a candidate whose required carbons do not each find their own peak
      (carbon_check) cannot exceed the share of the mixture at which its carbons would be visible.
      Carbon peak heights are not proportional to amounts, so that share is set generously: the
      tallest carbons of any candidate whose carbons are all found (carbon_level) are taken to belong
      to a compound making up the whole mixture, and a carbon may respond ``carbon_response`` times more weakly
      (protonated carbons of one compound differed by a factor of 1.3 in a real 100 MHz spectrum).
      Carbon evidence only lowers amounts; finding every carbon raises nothing.

    Returns each candidate's fraction of the fitted mixture, the lowest and highest fraction that
    fits almost as well (within ``slack`` of the best), and a call: present, absent or undetermined.
    ``families``: groups of ids that are one compound (a compound and its forms); for their members the call is made
    on the group's summed share (``family_share``: its lowest and highest), and they are not each other's rivals.
    ``share_groups``: further groups of ids whose summed share is wanted (``group_shares``, [lowest, highest] or None each);
    they change no call.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    peaks = find_peaks(spectrum, multiplet_ppm=multiplet_ppm)
    ppm, area = peaks["ppm"], peaks["area"]
    groups, links = [], []   # groups: (compound index, protons); links: (group, peak, quality)
    for k, component in enumerate(components):
        for group in component["groups"]:
            # Distance from the predicted shift to the peak's extent: zero anywhere inside the peak.
            z = np.maximum(0., np.maximum(peaks["low"] - group["ppm"], group["ppm"] - peaks["high"])) / group["sd"]
            links.extend((len(groups), int(p), math.exp(-z[p] ** 2 / 2)) for p in np.flatnonzero(z <= max_z))
            groups.append((k, group["protons"]))
    K, P, G, T = len(components), len(ppm), len(groups), len(links)
    hidden = hidden_lines * float(spectrum.get("line_area_at_threshold", 0.))
    if hidden < 1e-4:   # under 0.01% of the signal: too small to change a call, and bounds this close
        hidden = 0.     # to the solver's own tolerance (1e-7) made it return poor solutions
    ids = [component["id"] for component in components]
    empty = {"fractions": dict.fromkeys(ids, 0.), "low": dict.fromkeys(ids, 0.), "high": dict.fromkeys(ids, 0.),
             "calls": dict.fromkeys(ids, "absent"), "explained_area": 0., "matches": {i: [] for i in ids},
             "trades_with": {i: [] for i in ids}, "score": 0.,
             "peaks": P, "status": "no candidate signal within reach"}
    if not T:
        return empty
    # Variables: amounts c (K), peak claimed y (P), area moved from peak to group t (T),
    # area of each group taken to be hidden under the noise s (G).
    rows, cols, values = [], [], []
    for g, (k, protons) in enumerate(groups):          # sum_p t[g,p] + s[g] = protons * c[k]
        rows.extend((g, g)), cols.extend((k, K + P + T + g)), values.extend((-protons, 1.))
    for j, (g, p, _) in enumerate(links):
        rows.extend((g, G + p, G + P + p)), cols.extend((K + P + j,) * 3), values.extend((1., 1., 1.))
    for p in range(P):                                 # (1 - tolerance) * A[p] * y[p] <= sum_g t[g,p] <= A[p] * y[p]
        rows.extend((G + p, G + P + p)), cols.extend((K + p,) * 2)
        values.extend((-area[p], -(1 - tolerance) * area[p]))
    matrix = coo_matrix((values, (rows, cols)), shape=(G + 2 * P, K + P + T + G)).tocsr()
    lower = np.concatenate([np.zeros(G), np.full(P, -np.inf), np.zeros(P)])
    upper = np.concatenate([np.zeros(G), np.zeros(P), np.full(P, np.inf)])
    votes = np.array([q / (area[p] + vote_area) for _, p, q in links])
    objective = np.concatenate([np.zeros(K + P), -votes, np.zeros(G)])
    has_groups = np.isin(np.arange(K), [k for k, _ in groups])
    integrality = np.concatenate([np.zeros(K), np.ones(P), np.zeros(T + G)])
    free = np.concatenate([np.full(T, np.inf), np.full(G, hidden)])   # upper bounds of t and s
    options = {"time_limit": time_limit}
    amount_cap = np.where(has_groups, np.inf, 0.)
    floor = np.zeros(K)
    measured = np.array([bool(component.get("measured")) for component in components]) & has_groups
    if measured.any():
        # Known compounds first: capacity only, every peak open, nobody else present.
        alone = milp(objective, integrality=integrality, options=options,
                     constraints=LinearConstraint(matrix, np.concatenate([np.zeros(G), np.full(2 * P, -np.inf)]), upper),
                     bounds=Bounds(np.concatenate([np.zeros(K), np.ones(P), np.zeros(T + G)]),
                                   np.concatenate([np.where(measured, np.inf, 0.), np.ones(P), free])))
        if alone.x is not None:
            floor = (1 - known_slack) * alone.x[:K]

    caps, checks, visible = [], {}, None
    if carbon is not None:
        height = np.asarray(carbon["height"], dtype=float)
        checks = {k: carbon_check(component["carbons"], carbon["ppm"])
                  for k, component in enumerate(components) if component.get("carbons")}
        levels = [carbon_level(components[k]["carbons"], carbon["ppm"], height)
                  for k, check in checks.items() if check["required"] and check["found"] == check["required"]]
        failing = [k for k, check in checks.items() if check["found"] < check["required"]]
        if levels:
            visible = carbon_response * float(carbon["threshold"]) / max(levels)
        if failing and visible is not None and visible < 1:
            limit = np.zeros((len(failing), K + P + T + G))   # c[k] <= visible * sum of all amounts
            limit[:, :K] = -visible
            limit[np.arange(len(failing)), failing] += 1.
            caps = [LinearConstraint(limit, -np.inf, 0.)]

    def solve(cost, extra=(), floor=floor):
        bounds = Bounds(np.concatenate([floor, np.zeros(P + T + G)]), np.concatenate([amount_cap, np.ones(P), free]))
        return milp(cost, constraints=[LinearConstraint(matrix, lower, upper), *caps, *extra],
                    integrality=integrality, bounds=bounds, options=options)

    best = solve(objective)
    if best.x is None and floor.any():   # the measured amounts leave no consistent fit: drop the floor
        floor = np.zeros(K)
        best = solve(objective, floor=floor)
    if best.x is None:
        return dict(empty, status=best.message)
    amounts, moved = best.x[:K], best.x[K + P:K + P + T]
    total = float(amounts.sum())
    result = {"fractions": {i: float(a / total) if total else 0. for i, a in zip(ids, amounts)}, "score": float(-best.fun),
              "explained_area": float(moved.sum()), "peaks": P, "status": "optimal" if best.success else best.message,
              "matches": {i: [] for i in ids}}
    for g, (k, protons) in enumerate(groups):
        chosen = [(p, moved[j]) for j, (group, p, _) in enumerate(links) if group == g and moved[j] > 1e-12]
        if chosen:
            weight = sum(w for _, w in chosen)
            result["matches"][ids[k]].append({"protons": protons, "area": float(weight),
                                              "observed_ppm": float(sum(ppm[p] * w for p, w in chosen) / weight)})
    low, high = dict(result["fractions"]), dict(result["fractions"])
    trades_with, family_share = {i: [] for i in ids}, {}
    if ranges and total:
        # Keep the fit within `slack` of the best, then push each amount down and up.
        near_best = LinearConstraint(objective[None, :], -np.inf, best.fun * (1 - slack))
        for k, identifier in enumerate(ids):
            if not has_groups[k]:
                continue
            for sign, store in ((1., low), (-1., high)):
                cost = np.zeros(K + P + T + G)
                cost[k] = sign
                extreme = solve(cost, (near_best,), floor=floor)
                if extreme.x is None or not extreme.x[:K].sum() > 0:
                    continue
                shares = extreme.x[:K] / extreme.x[:K].sum()
                store[identifier] = float(shares[k])
                if sign < 0:   # which candidates give way when this one is pushed to its maximum
                    trades_with[identifier] = [ids[j] for j in range(K) if j != k
                                               and result["fractions"][ids[j]] - shares[j] >= cutoff]
    def span(group):
        """The lowest and highest summed share of these ids within ``slack`` of the best fit, or None."""
        members = [k for k, identifier in enumerate(ids) if identifier in group and has_groups[k]]
        found = {}
        for sign in ((1., -1.) if members and total else ()):
            cost = np.zeros(K + P + T + G)
            cost[members] = sign
            extreme = solve(cost, (LinearConstraint(objective[None, :], -np.inf, best.fun * (1 - slack)),), floor=floor)
            if extreme.x is None or not extreme.x[:K].sum() > 0:
                return None
            found[sign] = float(extreme.x[members].sum() / extreme.x[:K].sum())
        return [found[1.], found[-1.]] if len(found) == 2 else None
    if ranges and total:
        # a compound and its forms (a conjugate acid, an O-bound cation) are one compound: their shares trade freely
        # with each other, so each alone could fall to 0; their sum is pushed down and up instead, and decides the call
        for family in families:
            members = [identifier for identifier in ids if identifier in family]
            bounds = span(family) if len(members) > 1 else None
            if bounds:
                family_share.update({identifier: bounds for identifier in members})
                for identifier in members:   # a form gives way to its own compound: not a rival
                    trades_with[identifier] = [other for other in trades_with[identifier] if other not in family]
    result.update(low=low, high=high, trades_with=trades_with, family_share=family_share,
                  calls=calls_of(low, high, family_share, ids, cutoff), group_shares=[span(group) for group in share_groups])
    if carbon is not None:
        result["carbon"] = {"visible_fraction": visible, "checks": {
            ids[k]: {"required": check["required"], "found": check["found"], "missing": check["missing"],
                     "capped": bool(caps) and check["found"] < check["required"]} for k, check in checks.items()}}
    return result
