"""Relative amounts of the listed compounds from one 1H spectrum, as ratios to the compound the chemist sets to 1.

Every amount is an integral per hydrogen divided by that compound's integral per hydrogen (called the standard
below; without one, by the largest compound's), as an analyst reads it:

- a window that ends on a flank is moved to the valley there (``_valleys``), its reach set by the tube's line shape;
- a window that holds part of its HSQC-anchored multiplet is widened to all of it, and one that sits on another
  compound's line is moved to the multiplet (``overlap.widened``);
- like is compared with like: an aromatic hydrogen against the standard's aromatic hydrogens, an aliphatic one against
  its aliphatic ones, when the standard has both; the standard's two kinds are first checked against each other
  (mesitylene ArH / 3 against CH3 / 9 read 14 % apart at a 5 s repetition);
- a signal is *clean* when no other compound has a signal inside its window; where one does, the 1H mixture fit of the
  same spectrum decides (``fit``: that compound's share of the window), marked "joint fit";
- a compound's amount is the median of its per-hydrogen values, with their spread; a value more than ``OUTLIER``
  from the others is named and left out, never averaged in (two that disagree: the one nearer the fit is kept);
- exchangeable hydrogens never reach here (``joint_fit.proton_groups`` drops them).

All integrals share one straight baseline through the spectrum's two quietest stretches, so a signal's neighbours
never set its baseline; each is also integrated against a baseline taken beside it, and flagged when the two disagree.
Nothing here reads or writes a project (``tubes.py`` does).
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import overlap
from .spectral_screen import noise_sd

METHOD = "amounts-v15"   # v15: the joint fit does not decide a window holding a line of the internal standard; v14: a proton group sits on the peak its atoms are assigned to (tubes._follow_assignments); v13: a claimed multiplet read on its fitted lines, its own-type ones first (tubes._claimed_signals); v12: a window holds its HSQC-anchored multiplets whole (overlap.widened); v11: the signals agreeing with the smallest above the floor stand; v10: integrals read over the medium's pedestal; v9: a listed residue costs no other compound a signal; v8: the residual NMR solvent's fitted line is taken out before integrating; v7: no window takes a line the medium owns; v6: a peak two compounds share is no one's alone; a standard off beyond relaxation is not split; v5: the joint fit decides overlapped windows; like with like; outliers left out; flags
SPREAD_FLAG = .15          # a compound whose clean signals differ by more than this fraction is flagged
STANDARD_FLAG = .10        # the standard is held to a tighter agreement, since every amount is divided by it
RELAXATION = 1.43          # the standard's two kinds differ by relaxation within this factor; more is a misread signal
QUIET_PPM = .3             # width of the stretches searched for the baseline
SHIFT_STABLE_PPM = .03     # a standard's signals move less than this between two tubes of one reaction
BASELINE_FLAG = .15        # a signal whose whole-spectrum and beside-the-signal integrals differ by more than this is flagged
FLANK_PPM = .05            # the stretch on each side of a signal that sets its local baseline
ANCHOR_PPM = .03           # a proton shift seen in the HSQC names the 1H peak this close to it
REACH_SD = 3.              # otherwise a predicted signal takes the nearest peak within this many prediction sds
WITH_STANDARD = "the internal standard has a line in its window"   # an overlapped window the joint fit does not decide
PLACED_BY = ("prediction", "assignment", "HSQC")   # how a signal was placed, weakest first: the weakest of its groups' ways is the signal's
EDGE_PPM = .03             # a located peak's window reaches this far past its outermost points, or half-way to the next peak
AROMATIC_PPM = 6.          # a hydrogen at or above this shift is compared with the standard's aromatic hydrogens
OUTLIER = 1.3              # a per-hydrogen value this many times off its compound's other values is left out
FIT_DISAGREES = 1.5        # an amount this many times off the 1H mixture fit's (either way) is flagged
SIGNAL_FLOOR_SNR = 5.      # a compound's amount is the median of its signals within OUTLIER of its smallest one whose
# window's top stands this many times the noise (the peak finder's own floor, joint_fit.integrate_spectrum's snr) on the
# trace it was found on: overlap only adds area, so a signal far above the smallest is overlapped; signals that agree are
# averaged, since the smallest of several clean readings is biased low by their scatter (a published Wittig crude:
# benzaldehyde's three signals 0.641, 0.667, 0.700 per cinnamate, published 0.709). Scored on 27 real reactions against
# the analysts (36 compounds in their units; 4 read differently by the rules): within 1.25x of them 12, against 11 for
# the median after the outlier step and 13 for the smallest alone; mean |ln ratio| 0.651, 0.675, 0.646. Known limit: a
# slowly relaxing signal reads 10-20 % low and pulls the reading down
EQUAL = .02                # two compounds' amounts this close (relative), from one peak, are flagged as one signal read twice
T1_FAST_S, T1_SLOW_S = 1., 5.   # the two proton T1 values the quantitative check compares
SATURATION_FLAG = .05      # how far a slowly relaxing proton may read low before the spectrum is called not quantitative


def baseline(axis, data, quiet_ppm=QUIET_PPM):
    """The spectrum minus one straight line through the medians of its two quietest stretches, and those stretches.

    The quietest stretch is the one with the smallest spread of point-to-point differences; the second is the
    quietest one at least a fifth of the spectrum away, so the line is anchored on both sides of the signals.
    """
    x, y = np.asarray(axis, float), np.asarray(data, float)
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    width = max(8, int(round(quiet_ppm / float(np.median(np.diff(x))))))
    starts = np.arange(0, x.size - width, max(1, width // 2))
    rough = np.array([np.ptp(y[start:start + width]) for start in starts])
    first = int(np.argmin(rough))
    far = np.abs(x[starts] - x[starts[first]]) >= (x[-1] - x[0]) / 5
    second = int(np.flatnonzero(far)[np.argmin(rough[far])]) if far.any() else first
    points = sorted((float(np.mean(x[starts[i]:starts[i] + width])), float(np.median(y[starts[i]:starts[i] + width])))
                    for i in {first, second})
    slope = (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0]) if len(points) == 2 else 0.
    flat = y - (points[0][1] + slope * (x - points[0][0]))
    return x, flat, [[float(x[starts[i]]), float(x[starts[i] + width])] for i in sorted({first, second})]


def integral(x, flat, low, high):
    inside = (x >= low) & (x <= high)
    return float(np.trapezoid(flat[inside], x[inside])) if inside.sum() > 1 else 0.


def local_integral(x, flat, low, high, flank=FLANK_PPM):
    """The window's integral above a straight line through the medians of the stretches just outside it."""
    inside = (x >= low) & (x <= high)
    left, right = (x >= low - flank) & (x < low), (x > high) & (x <= high + flank)
    if inside.sum() < 2 or not left.any() or not right.any():
        return integral(x, flat, low, high)
    a, b = float(np.median(flat[left])), float(np.median(flat[right]))
    line = a + (b - a) * (x[inside] - (low - flank / 2)) / (high - low + flank)
    return float(np.trapezoid(flat[inside] - line, x[inside]))


def locate(groups, peaks, anchors=(), edge=EDGE_PPM):
    """Where a compound's predicted proton signals sit in one spectrum, as signals for ``measure``.

    ``groups`` are ``joint_fit.proton_groups`` (``ppm``, ``sd``, ``protons``); ``peaks`` is ``joint_fit.find_peaks``
    (whole multiplets with their edges). A group its atoms' assignment placed (``assigned_ppm``, ``assigned_by``:
    ``tubes._follow_assignments``) takes the peak at that shift and nothing else, so its window is where its marker
    is. ``anchors`` are ``(predicted 1H ppm, observed 1H ppm)`` pairs from the compound's HSQC match: an unassigned
    group predicted at an anchor takes the peak at the observed shift, which is far more exact than the prediction,
    and an assigned group whose anchor names the same peak is placed by the HSQC, unless the cross-peak went to
    another compound (``contested``). Any other group takes the nearest
    peak within ``REACH_SD`` of its uncertainty. Groups that land on one peak become one signal with their hydrogens
    added; the signal is placed by the weakest of their ways ("prediction", then "assignment", then "HSQC"). A group
    with no peak in reach is returned with ``range_ppm`` None, so that the caller can say it was not seen. Every
    window reaches the same distance past its peak (``edge``, or half-way to the neighbouring peak): a window that
    ended where the peak sinks into the noise would cut more of a small peak's tails than of a large one's. ``edge``
    is wider when the tube's lines are broad or shouldered (``tubes.measure_tube``).
    """
    centres = np.asarray(peaks["ppm"], float)
    lows, highs = np.asarray(peaks["low"], float), np.asarray(peaks["high"], float)

    def window(index):
        below = max((high for high in highs if high < lows[index]), default=None)
        above = min((low for low in lows if low > highs[index]), default=None)
        return [float(lows[index] - (edge if below is None else min(edge, (lows[index] - below) / 2))),
                float(highs[index] + (edge if above is None else min(edge, (above - highs[index]) / 2)))]

    placed, lost = {}, []
    for group in groups:
        anchor = min((pair for pair in anchors if abs(pair[0] - group["ppm"]) <= .02),
                     key=lambda pair: abs(pair[0] - group["ppm"]), default=None)
        target, reach, by = ((group["assigned_ppm"], ANCHOR_PPM, group["assigned_by"]) if "assigned_ppm" in group else
                             (anchor[1], ANCHOR_PPM, "HSQC") if anchor else (group["ppm"], REACH_SD * group["sd"], "prediction"))
        index = int(np.argmin(np.abs(centres - target))) if centres.size else None
        inside = index is not None and lows[index] - .01 <= target <= highs[index] + .01
        if index is None or not (inside or abs(centres[index] - target) <= reach):
            lost.append({"range_ppm": None, "hydrogens": group["protons"], "predicted_ppm": [group["ppm"]], "located_by": None,
                         "assigned_ppm": group.get("assigned_ppm")})
            continue
        seen = anchor is not None and int(np.argmin(np.abs(centres - anchor[1]))) == index and not group.get("contested")
        if seen:   # the group's HSQC anchor names this peak too: a 1H assignment there is established by the HSQC
            by = "HSQC"
        signal = placed.setdefault(index, {
            "range_ppm": window(index), "hydrogens": 0.,
            "observed_ppm": float(centres[index]), "predicted_ppm": [], "located_by": by, "groups": 0})
        if by == "HSQC":   # the HSQC's proton shifts of the group's protons: ``overlap.widened`` reads the multiplets there
            signal["anchors_ppm"] = sorted(set(signal.get("anchors_ppm", [])) | ({
                float(pair[1]) for pair in anchors if abs(pair[0] - group["ppm"]) <= overlap.GROUP_PPM} if seen else {float(target)}))
        signal["hydrogens"] += group["protons"]
        signal["predicted_ppm"].append(group["ppm"])
        signal["groups"] += 1
        signal["located_by"] = min(signal["located_by"], by, key=PLACED_BY.index)   # one predicted group makes the signal's place a predicted one
    return [placed[index] for index in sorted(placed)] + lost


def carbons_under(range_ppm, crosspeaks, merge_ppm=.3):
    """The distinct 13C shifts of the HSQC cross-peaks whose proton shift lies inside a 1H window.

    More carbons than the signal's own groups means another compound's proton sits under it: both failures of the
    internal standard in the first real test were of this kind.
    """
    low, high = sorted(range_ppm)
    carbons = []
    for carbon in sorted(c for h, c in crosspeaks if low <= h <= high):
        if not carbons or carbon - carbons[-1] > merge_ppm:
            carbons.append(float(carbon))
    return carbons


def saturation(repetition_s, t1_s, flip_degrees):
    """Steady-state signal of a proton as a fraction of its fully relaxed signal (Ernst)."""
    decay = math.exp(-repetition_s / t1_s)
    return (1 - decay) / (1 - decay * math.cos(math.radians(flip_degrees)))


def quantitative(acquisition):
    """Whether a 1H spectrum's integrals compare protons that relax at different rates, from its acquisition record.

    ``acquisition``: ``{"relaxation_delay_s", "acquisition_time_s", "pulse_program"}`` as the file reader stored
    them. The flip angle is read from the pulse program's name (zg30 = 30 degrees; no number = 90). Returns None
    when the delay is not recorded or the repetition is not positive (a file that records 0 aborted the workspace's
    build: code review 2026-11-30), else ``{"repetition_s", "flip_degrees", "undercount", "quantitative", "text"}``,
    where ``undercount`` is how much a proton with T1 = ``T1_SLOW_S`` reads low against one with ``T1_FAST_S``.
    """
    delay = (acquisition or {}).get("relaxation_delay_s")
    if not isinstance(delay, (int, float)):
        return None
    repetition = float(delay) + float(acquisition.get("acquisition_time_s") or 0.)
    if repetition <= 0:
        return None
    named = re.match(r"zg(\d+)?", str(acquisition.get("pulse_program") or "").lower())
    flip = float(named.group(1)) if named and named.group(1) else 90.
    undercount = 1 - saturation(repetition, T1_SLOW_S, flip) / saturation(repetition, T1_FAST_S, flip)
    fine = undercount <= SATURATION_FLAG
    text = (f"{flip:.0f}° pulse every {repetition:.1f} s: a proton with T1 = {T1_SLOW_S:.0f} s reads "
            f"{undercount:.0%} low against one with T1 = {T1_FAST_S:.0f} s. "
            + ("Integrals compare within that." if fine else
               "This spectrum is not quantitative: slowly relaxing protons (an isolated aromatic H) read low."))
    return {"repetition_s": repetition, "flip_degrees": flip, "undercount": undercount, "quantitative": fine, "text": text}


def clean_signals(compounds):
    """Each compound's signals that no other compound's signal window touches.

    ``compounds``: ``{"id", "signals": [{"range_ppm": [low, high], "hydrogens": n, ...}]}``. Returns
    ``{id: [signal, ...]}``; a signal overlapped by another compound's is left out, and so is one with no hydrogens,
    one that was not located (``range_ppm`` None) and one set aside with a reason (``skip``). Two windows that only
    share an end point do not overlap: the windows of two neighbouring peaks end at the point half-way between them
    (``locate``), and each peak is still its compound's own.
    """
    # a signal set aside claims no peak, unless it was set aside because another compound shares the peak (``shared``:
    # the HSQC shows a second carbon there): that peak is then no compound's alone (the internal standard's ArH, set
    # aside under a screen vial's styrene vinyl H, gave styrene the standard's area: 3.2 per standard against 0.8)
    # a listed residue (``yields``: the residue table's, a small molecule the knowns named) costs no other compound a
    # signal: its window counts against nobody, while every other compound's counts against it (acetic acid's window
    # took DBU's amount away in one crude and DMA's in another)
    windows = [(compound["id"], bool(compound.get("yields")), *sorted(signal["range_ppm"])) for compound in compounds for signal in compound["signals"]
               if signal.get("range_ppm") and (not signal.get("skip") or signal.get("shared"))]
    kept = {}
    for compound in compounds:
        kept[compound["id"]] = [
            signal for signal in compound["signals"] if signal.get("range_ppm") and not signal.get("skip")
            and signal.get("hydrogens", 0) > 0 and not any(
                other != compound["id"] and (compound.get("yields") or not yields) and low < max(signal["range_ppm"]) and high > min(signal["range_ppm"])
                for other, yields, low, high in windows)]
    return kept


def _fit_values(fit, compound_id, standard_id, region_of):
    """Per-hydrogen values of one compound's signals by the 1H mixture fit, as ratios to the standard's (region by
    region when the standard has both kinds): ``[(observed ppm, value)]``; [] without a fit of both."""
    mine, theirs = (fit or {}).get(compound_id), (fit or {}).get(standard_id)
    if not mine or not theirs:
        return []
    unit = {}
    for signal in theirs.get("signals") or []:
        if signal.get("protons"):
            unit.setdefault(region_of(signal["observed_ppm"]), []).append(signal["area"] / signal["protons"])
    unit = {region: float(np.median(values)) for region, values in unit.items() if np.median(values) > 0}
    if not unit:
        return []
    found = []
    for signal in mine.get("signals") or []:
        if signal.get("protons"):
            base = unit.get(region_of(signal["observed_ppm"])) or next(iter(unit.values()))
            found.append((float(signal["observed_ppm"]), signal["area"] / signal["protons"] / base))
    return found


def fit_amount(fit, compound_id, standard_id):
    """A compound's amount by the 1H mixture fit alone: its fraction over the standard's (fractions are moles)."""
    mine, theirs = (fit or {}).get(compound_id) or {}, (fit or {}).get(standard_id) or {}
    if mine.get("fraction") is None or not theirs.get("fraction"):
        return None
    return float(mine["fraction"]) / float(theirs["fraction"])


def _combine(values, by_fit=None):
    """The median of a compound's per-hydrogen values with the outliers left out: ``(kept, left)``, each a list of
    ``(signal, value)``. With three or more, a value more than ``OUTLIER`` from the median of the others is left out
    (once; the worst first); with two that disagree by more than that, the one the fit's amount agrees with (within
    ``FIT_DISAGREES``) is kept, and both stay when the fit agrees with neither (a solvent's fit amount can be far off:
    DMA's CH3CO read 36, its two NCH3 merged into one 6H group 18, the fit 4.6, the hand analysis 41)."""
    kept, left = list(values), []
    while len(kept) >= 3:
        worst, how_far = None, 1.
        for index, (signal, value) in enumerate(kept):
            others = float(np.median([v for i, (_, v) in enumerate(kept) if i != index]))
            if value > 0 and others > 0 and max(value / others, others / value) > max(how_far, OUTLIER):
                worst, how_far = index, max(value / others, others / value)
        if worst is None:
            break
        left.append(kept.pop(worst))
    if len(kept) == 2 and by_fit and by_fit > 0 and all(value > 0 for _, value in kept):
        a, b = kept[0][1], kept[1][1]
        near = [i for i in range(2) if max(kept[i][1] / by_fit, by_fit / kept[i][1]) < FIT_DISAGREES]
        if max(a / b, b / a) > OUTLIER and len(near) == 1:   # the fit vouches for one of them; else both stay
            left.append(kept.pop(1 - near[0]))
    return kept, left


def _summary(values, flag):
    if not values:
        return {"amount": None, "low": None, "high": None, "spread": None, "flagged": False}
    middle = float(np.median(values))
    spread = (max(values) - min(values)) / middle if middle > 0 else None
    return {"amount": middle, "low": float(min(values)), "high": float(max(values)), "spread": spread,
            "flagged": bool(spread is not None and spread > flag)}


FLANK_SHARE = .05          # a window end where the spectrum stands above this share of the signal's top is on a flank


def _valleys(x, flat, low, high, centre=None):
    """A window's end that sits on a flank (above ``FLANK_SHARE`` of the signal's top) moved to the lowest local minimum
    within half of ``EDGE_PPM`` of it, never past the signal's own top: a window that ended on the flank of a
    neighbouring line made a reference triplet 30 % too small (a crude of the study). An end in a tail or the baseline stays."""
    inside = (x >= low) & (x <= high)
    if not inside.any():
        return low, high
    top = float(flat[inside].max())
    reach = EDGE_PPM / 2
    ends = []
    for end in (low, high):
        here = int(np.argmin(np.abs(x - end)))
        if top <= 0 or flat[here] <= FLANK_SHARE * top:
            ends.append(end)
            continue
        lo, hi = end - reach, end + reach
        if centre is not None:   # never past the signal's own top
            lo, hi = (lo, min(hi, centre)) if end == low else (max(lo, centre), hi)
        near = [index for index in np.flatnonzero((x >= lo) & (x <= hi))
                if 0 < index < len(flat) - 1 and flat[index] <= flat[index - 1] and flat[index] <= flat[index + 1]]
        ends.append(float(x[min(near, key=lambda index: flat[index])]) if near else end)
    return min(ends), max(ends)


def _reading(values, standing):
    """A compound's reading from its signals' values: the median of those ``standing`` above the floor within ``OUTLIER``
    of their smallest, else the median of all."""
    return float(np.median([value for value in standing if value <= OUTLIER * min(standing)])) if standing else float(np.median(values))


def _top_snr(x, flat, noise, signal):
    """The top of a signal's window over the noise on ``flat`` (0 without a window)."""
    low, high = sorted(signal.get("range_ppm") or (0., 0.))
    inside = (x >= low) & (x <= high)
    return float(flat[inside].max()) / noise if inside.any() else 0.


def measure(axis, data, compounds, standard_id=None, fit=None, by_region=False, owned=(), located=None):
    """Amounts of ``compounds`` as ratios to the standard (= 1), or to the largest compound without one.

    ``fit``: the 1H mixture fit of the same spectrum, ``{compound id: {"fraction", "signals": [{"observed_ppm",
    "area", "protons"}]}}`` (the comparison's ``mixture_fit`` rows). With it, an overlapped signal takes the fit's
    value (``by`` "joint fit"), each row carries ``fit_amount``, and a row whose amount and fit amount differ by
    ``FIT_DISAGREES`` or more is flagged ("fit and integral disagree"). Rows carry ``flags`` (sentences), ``left_out``
    (the signals named and not averaged in) and ``by`` per signal ("integral" or "joint fit"). ``by_region``: compare
    like with like, for an internal standard, whose isolated signals differ only by relaxation; a compound of the
    reaction set to 1 has multiplets that other compounds' lines can sit in, and is not split by region. ``owned``:
    ``[(low, high, owner id or None, owner's name)]``, the stretches the medium's lines own (``tubes._owned``): a
    signal whose window reaches into one is not integrated, unless its compound is that owner (one signal, one owner:
    a pooled amide's N-CH3 window took dimethylacetamide's line and read 40 per standard). ``located``: the trace
    the signals were found on, when not ``data`` (``SIGNAL_FLOOR_SNR``).

    Returns ``{"method", "unit", "baseline_ppm", "standard", "rows": [...], "warnings": [...]}``. Each row has the
    compound ``id``, ``amount`` (median over its clean signals), ``low``/``high``, ``flagged`` when those signals
    disagree by more than ``SPREAD_FLAG``, and ``signals`` (every signal with ``per_hydrogen``, ``used`` and, when
    not used, ``why``). A compound with no clean signal has ``amount`` None. A signal may carry ``skip`` (a reason it
    is set aside: the user left it out, or the HSQC shows another compound under it), ``range_ppm`` None (not
    located) and ``baseline`` "local" (the user chose the baseline beside it); ``baseline_flagged`` marks a signal
    whose two baselines give areas more than ``BASELINE_FLAG`` apart.
    """
    x, flat, quiet = baseline(axis, data)
    found_x, found = baseline(axis, data if located is None else located)[:2]
    found_noise, noise = (max(noise_sd(trace), np.finfo(float).tiny) for trace in (found, flat))
    clean = clean_signals(compounds)
    lines = [(compound["id"], ppm) for compound in compounds
             for signal in compound["signals"] if signal.get("range_ppm") and (not signal.get("skip") or signal.get("shared"))
             for ppm in signal.get("anchors_ppm") or [signal.get("observed_ppm")] if ppm is not None]

    def region_of(ppm):
        return "aromatic" if ppm is not None and ppm >= AROMATIC_PPM else "aliphatic"
    rows = []
    for compound in compounds:
        usable = {id(signal) for signal in clean[compound["id"]]}
        signals = []
        for signal in compound["signals"]:
            hydrogens = signal.get("hydrogens", 0)
            used = id(signal) in usable
            if not signal.get("range_ppm"):
                signals.append(dict(signal, area=None, per_hydrogen=None, used=False, why=(
                    "no peak near its predicted position" if signal.get("assigned_ppm") is None else
                    f"no peak at {signal['assigned_ppm']:.2f} ppm, where it is assigned")))
                continue
            if signal.get("set_by") == "chemist":   # a window the chemist drew is integrated as drawn
                (low, high), moved_off = sorted(signal["range_ppm"]), False
            else:
                low, high = _valleys(x, flat, *sorted(signal["range_ppm"]), signal.get("observed_ppm"))
                (low, high), moved_off = overlap.widened(x, flat, low, high, signal.get("anchors_ppm", ()), noise,
                                                         [ppm for who, ppm in lines if who != compound["id"]])
            signal = dict(signal, range_ppm=[low, high])
            if moved_off and not used and not signal.get("skip") and hydrogens > 0 and not any(
                    who != compound["id"] and low <= ppm <= high for who, ppm in lines):
                used = True   # its window was on another compound's line; on its own multiplet no other compound's line is
            owner = next((label for start, end, who, label in owned if who != compound["id"] and start < high and low < end), None)
            if used and owner:
                used, signal["skip"] = False, f"a line of {owner} (the medium) is in its window"
            whole, beside = integral(x, flat, low, high), local_integral(x, flat, low, high)
            area = beside if signal.get("baseline") == "local" else whole
            fitted_line = signal.get("line_area") if signal.get("baseline") != "local" else None
            if fitted_line:   # a claimed multiplet's own fitted lines (signal_table): a singlet on another multiplet's base
                area = fitted_line   # read on its own line, not on the window's base (a starting material read 1.38 times high)
            larger = max(abs(whole), abs(beside))
            signals.append(dict(signal, area=area, whole_area=whole, local_area=beside, used=used, by="line fit" if fitted_line else "integral",
                                region=region_of(signal.get("observed_ppm")),
                                baseline_flagged=bool(larger > 0 and abs(whole - beside) / larger > BASELINE_FLAG),
                                why=None if used else signal.get("skip") or (
                                "no hydrogen count" if hydrogens <= 0 else WITH_STANDARD if signal.get("with_standard")
                                else "another compound has a signal here")))
            signals[-1]["per_hydrogen"] = area / hydrogens if hydrogens > 0 else None
            if used and area <= 0:   # on a sunken baseline (beside a large solvent or water peak): no amount, not a negative one
                signals[-1].update(used=False, why="no area above the baseline")
        rows.append({"id": compound["id"], "signals": signals})
    warnings = []
    by_id = {row["id"]: row for row in rows}
    units = {}   # region -> the standard's area per hydrogen there
    if standard_id is not None:
        own = [signal["per_hydrogen"] for signal in by_id[standard_id]["signals"] if signal["used"]]
        if not own or float(np.median(own)) <= 0:
            # Say the reason its signals carry (overlap, no HSQC cross-peak, no peak), most frequent first.
            reasons = [signal["why"] for signal in by_id[standard_id]["signals"] if signal.get("why")]
            raise ValueError("The compound set to 1 has no signal to integrate"
                             + (f": {max(set(reasons), key=reasons.count)}." if reasons else "."))
        unit_area = float(np.median(own))
        for region in ("aromatic", "aliphatic") if by_region else ():
            here = [signal["per_hydrogen"] for signal in by_id[standard_id]["signals"] if signal["used"] and signal["region"] == region]
            if here and float(np.median(here)) > 0:
                units[region] = float(np.median(here))
        if len(units) == 2:   # the standard's own two kinds checked against each other first
            ratio = units["aromatic"] / units["aliphatic"]
            if not 1 / RELAXATION <= ratio <= RELAXATION:   # beyond relaxation: one of them is overlapped or misread
                warnings.append(f"The standard's aromatic hydrogens read {ratio:.2f} times its aliphatic ones: more than "
                                "relaxation explains, so one of its signals is probably overlapped, and every amount is "
                                "taken against the median of its signals.")
                units = {}
            elif abs(ratio - 1) > STANDARD_FLAG:
                warnings.append(f"The standard's aromatic hydrogens read {ratio:.2f} times its aliphatic ones (relaxation "
                                "or overlap); each hydrogen is compared with the standard's of its own kind.")
        elif _summary(own, STANDARD_FLAG)["flagged"]:
            warnings.append("The signals of the compound set to 1 disagree with each other by more than "
                            f"{STANDARD_FLAG:.0%}: one of them is probably overlapped, and every amount depends on it.")
        unit = "relative to the chosen compound"
    else:
        largest = [_reading([s["per_hydrogen"] for s in row["signals"] if s["used"]],
                            [s["per_hydrogen"] for s in row["signals"] if s["used"] and s["per_hydrogen"] > 0
                             and _top_snr(found_x, found, found_noise, s) >= SIGNAL_FLOOR_SNR])
                   for row in rows if any(s["used"] for s in row["signals"])]   # as each compound's amount below
        if not largest or max(largest) <= 0:
            raise ValueError("No compound has a signal free of the other compounds' signals.")
        unit_area, unit = max(largest), "relative to the largest compound"
    for row in rows:
        by_fit = fit_amount(fit, row["id"], standard_id) if standard_id is not None else None
        fitted = _fit_values(fit, row["id"], standard_id, region_of) if standard_id is not None else []
        values = []
        for signal in row["signals"]:
            base = units.get(signal.get("region")) or unit_area
            signal["amount"] = signal["per_hydrogen"] / base if signal["per_hydrogen"] is not None else None
            if (not signal["used"] and fitted and row["id"] != standard_id and signal.get("range_ppm")
                    and signal.get("why") == "another compound has a signal here"):
                low, high = sorted(signal["range_ppm"])   # an overlapped window: the joint fit decides
                share = [value for ppm, value in fitted if low - .01 <= ppm <= high + .01]
                if share:
                    signal.update(amount=float(np.median(share)), used=True, by="joint fit", why=None)
            if signal["used"] and signal["amount"] is not None:
                values.append((signal, signal["amount"]))
        # the compound set to 1 is 1 by its integrated signals, the ones that define the unit; any other compound is its
        # signals agreeing with its smallest one above the floor (SIGNAL_FLOOR_SNR), the outlier step only when none stands above it
        kept, left, smallest = list(values), [], None
        own = [(signal, value) for signal, value in values if signal.get("own_type")]
        if row["id"] != standard_id and own and len(own) < len(values):
            # a multiplet of its own type (claims) first, a shared envelope last: a starting material's own singlet was set
            # aside as "3.1 times the smallest" against its 12 H ring envelope, which the joint fit had shared out low
            for signal, _ in values:
                if not signal.get("own_type"):
                    signal.update(used=False, why="not of its own type: the amount is read on its own-type multiplet")
            values = own
        if row["id"] != standard_id and values:
            standing = [(signal, value) for signal, value in values if value > 0 and _top_snr(found_x, found, found_noise, signal) >= SIGNAL_FLOOR_SNR]
            if standing:
                smallest = min(value for _, value in standing)
                kept = [(signal, value) for signal, value in standing if value <= OUTLIER * smallest]
                chosen = {id(signal) for signal, _ in kept}
                left = [(signal, value) for signal, value in values if id(signal) not in chosen]
                for signal, value in left:
                    signal.update(used=False, why=(f"reads {value / smallest:.3g} times the compound's smallest signal: overlapped"
                                                   if any(signal is other for other, _ in standing) else
                                                   f"not located: its window's top stands under {SIGNAL_FLOOR_SNR:g} times the noise "
                                                   f"({value:.3g} per standard)"))
            else:
                kept, left = _combine(values, by_fit)
                for signal, value in left:
                    signal.update(used=False, why=f"disagrees with its other signals ({value:.3g} per standard)")
        row.update(_summary([value for _, value in kept], SPREAD_FLAG))
        row["left_out"] = [{"ppm": signal.get("observed_ppm"), "amount": value} for signal, value in left]
        row["fit_amount"], row["flags"] = by_fit, []
        if by_fit is not None and row["amount"] is not None and row["id"] != standard_id and (
                (by_fit <= 0 and row["amount"] > .01) or (by_fit > 0 and max(row["amount"] / by_fit, by_fit / row["amount"]) >= FIT_DISAGREES)):
            row["flags"].append(f"fit and integral disagree (the 1H fit gives {by_fit:.2f}, the signals {row['amount']:.2f})")
            # the stated range is the amount's uncertainty: with two methods apart, it spans both (in a published
            # fraction the signals kept 0.17 to 0.19, the fit 0.40, the truth 0.318)
            row["low"], row["high"] = min(row["low"], by_fit), max(row["high"], by_fit)
    named = [row for row in rows if row["amount"] and row["id"] != standard_id]
    places = {row["id"]: [signal.get("observed_ppm") for signal in row["signals"] if signal["used"] and signal.get("observed_ppm") is not None]
              for row in named}
    for row in named:   # the same amount from the same peak: one signal read for both compounds
        for other in named:
            shared = any(abs(a - b) <= .01 for a in places[row["id"]] for b in places[other["id"]])
            if other is not row and shared and abs(row["amount"] - other["amount"]) <= EQUAL * max(row["amount"], other["amount"]):
                row["flags"].append(f"equal to {other['id']}'s amount: probably one signal read for both")
    return {"method": METHOD, "unit": unit, "unit_area": unit_area, "units": units, "baseline_ppm": quiet,
            "standard": standard_id, "rows": rows, "warnings": warnings}


def unassigned(axis, data, compounds, unit_area, regions, excluded=()):
    """Signal that no listed compound's window covers, per region, in hydrogens of one equivalent.

    ``unit_area`` is the area of one hydrogen of the compound set to 1. ``excluded`` are windows left
    out altogether, of the total too (solvent, water). A large value means a compound is missing from the list, not from the tube.
    """
    x, flat, _ = baseline(axis, data)
    covered = np.zeros(x.size, bool)
    for low, high in [sorted(signal["range_ppm"]) for compound in compounds for signal in compound["signals"]
                      if signal.get("range_ppm")] + [sorted(w) for w in excluded]:
        covered |= (x >= low) & (x <= high)
    left_out = np.zeros(x.size, bool)
    for low, high in (sorted(w) for w in excluded):
        left_out |= (x >= low) & (x <= high)
    rows = []
    for low, high in regions:
        inside = (x >= low) & (x <= high)
        total = float(np.trapezoid(np.where(left_out, 0., flat)[inside], x[inside]))
        free = np.where(inside & ~covered, flat, 0.)
        rows.append({"range_ppm": [low, high], "total_hydrogens": total / unit_area,
                     "unassigned_hydrogens": float(np.trapezoid(free[inside], x[inside])) / unit_area})
    return rows


def suggest_standard(start, later):
    """The compound that looks like an internal standard across two tubes, or None. The user confirms it.

    ``start`` and ``later`` are ``measure`` results without a standard. A standard has two or more clean signals in
    both tubes that agree with each other within ``STANDARD_FLAG`` and sit at the same shifts (their peaks) within
    ``SHIFT_STABLE_PPM``. Among such compounds the one whose signals moved least is suggested.
    """
    best = None
    later_rows = {row["id"]: row for row in later["rows"]}
    for row in start["rows"]:
        other = later_rows.get(row["id"])
        if other is None or row["amount"] is None or other["amount"] is None:
            continue
        if any(r["spread"] is not None and r["spread"] > STANDARD_FLAG for r in (row, other)):
            continue
        before = sorted(float(s.get("observed_ppm", np.mean(s["range_ppm"]))) for s in row["signals"] if s["used"])
        after = sorted(float(s.get("observed_ppm", np.mean(s["range_ppm"]))) for s in other["signals"] if s["used"])
        if len(before) != len(after) or len(before) < 2:   # one signal cannot show that it agrees with itself
            continue
        moved = max(abs(a - b) for a, b in zip(before, after))
        if moved <= SHIFT_STABLE_PPM and (best is None or moved < best[0]):
            best = (moved, row["id"])
    return best[1] if best else None

