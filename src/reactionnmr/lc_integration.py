"""Integration of one UV chromatogram: each peak's baseline, the rule that parted merged peaks, and the chemist's edits.

An integration is a plain dict, kept with the experiment as it is:

- ``anchors``: the baseline points ``{"t": min, "y": signal, "by": "app" or "chemist"}``, in time order;
- ``spans``: one flag per gap between two neighbouring anchors, True where that stretch is integrated. Its baseline is
  the straight line between the two anchors; two integrated spans that share an anchor are peaks parted valley to
  valley;
- ``drops``: ``{"t", "by"}``, perpendiculars dropped from the trace to the baseline inside an integrated span, each
  parting two peaks that share that baseline;
- ``skims``: ``{"a": {"t", "y"}, "b": {"t", "y"}, "valley": min, "by"}``, a tangent under a small peak that rides on a
  larger one's tail or front: the small peak lies between the trace and that line, and the larger one stops at it;
- ``edited``: whether the chemist changed anything.

Peaks are derived from it (``peaks``), so an edit changes these points and nothing else. Times are minutes, signals
the trace's own unit (mAU), areas that unit x seconds, as the instrument software reports them.
"""
from __future__ import annotations

import copy

import numpy as np

from . import lcms

FOOT_SHARE = .005    # a peak starts and ends where it has fallen to this share of its height (2 % sets the baseline high enough to lose 4-5 % of the area)
VALLEY_SHARE = .05   # two touching peaks are parted valley to valley when the valley between them is at most this share of the smaller
SKIM_SHARE = .1      # a peak at most this share of its neighbour's height, at the end of their group, is skimmed off on a tangent
NEAR_MIN = 1e-4      # two points closer than this in time are one point
RULES = {"baseline": "baseline to baseline", "valley": "valley to valley", "drop": "drop line", "skim": "tangent skim"}


def _smooth(time, values):
    """``values`` averaged over ``lcms.SMOOTH_MIN``, so that a point set on the trace does not land on a noise spike."""
    from scipy.ndimage import uniform_filter1d
    step = float(np.median(np.diff(time))) if len(time) > 1 else 1.
    return uniform_filter1d(np.asarray(values, dtype=float), max(1, int(round(lcms.SMOOTH_MIN / step))))


def _point(time, smooth, t, by="chemist"):
    return {"t": float(t), "y": float(np.interp(t, time, smooth)), "by": by}


def _line(a, b, t):
    """The straight line through points ``a`` and ``b`` at time(s) ``t``."""
    if b["t"] - a["t"] <= 0:
        return a["y"] + 0 * np.asarray(t, dtype=float)
    return a["y"] + (b["y"] - a["y"]) * (np.asarray(t, dtype=float) - a["t"]) / (b["t"] - a["t"])


# ---- the app's own integration ------------------------------------------------------------------------------------

def automatic(time, signal, zones=None) -> dict:
    """Integrate a trace by the app's rules.

    Peaks are those ``lcms.chromatogram_peaks`` finds (five times the ripple above a baseline that follows the
    gradient, narrower than 0.2 min at half height; ``lcms.UV_SNR`` times the ripple, no share of the tallest). Each starts and ends where the trace, less that baseline and averaged over 0.6 s, falls
    to ``FOOT_SHARE`` of its height (or to the ripple), or at the lowest point between it and a neighbour if it does
    not fall that far first: then the two touch. Only maxima are peaks: a shoulder with no maximum of its own is part
    of its neighbour until the chemist splits or skims it. Of two touching peaks: valley to valley when the valley is at most
    ``VALLEY_SHARE`` of the smaller one's height; a tangent skim when the smaller is at most ``SKIM_SHARE`` of the
    larger and is the first or last of its group; else a drop line. Baseline points sit on the averaged trace.
    """
    time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
    empty = {"anchors": [], "spans": [], "drops": [], "skims": [], "edited": False}
    if len(time) < 16:
        return empty
    found = lcms.chromatogram_peaks(time, signal)
    level = _smooth(time, signal - lcms.baseline(time, signal))
    raw = _smooth(time, signal)
    zones = zones or {"injection_until_min": None, "wash_from_min": None}
    edge = lcms.BASELINE_MIN / 2   # within this of either end the baseline estimate sags under a sloping trace: no peak is taken there
    tops = {}
    for peak in found["peaks"]:
        if time[0] + edge <= peak["retention_time_min"] <= time[-1] - edge:
            index = int(np.abs(time - peak["retention_time_min"]).argmin())
            tops[index] = max(tops.get(index, 0.), peak["height"])
    apexes = sorted(tops)
    if not apexes:
        return empty
    heights = [tops[index] for index in apexes]
    count = len(apexes)
    valleys = [first + int(np.argmin(level[first:second + 1])) for first, second in zip(apexes, apexes[1:])]
    left, right = [], []
    for number, apex in enumerate(apexes):
        foot = max(FOOT_SHARE * heights[number], found["ripple"])
        low = valleys[number - 1] if number else 0
        high = valleys[number] if number < count - 1 else len(time) - 1
        below = np.flatnonzero(level[low:apex + 1] <= foot)
        left.append(low + int(below[-1]) if len(below) else low)
        below = np.flatnonzero(level[apex:high + 1] <= foot)
        right.append(apex + int(below[0]) if len(below) else high)
    touching = [right[number] >= valleys[number] or left[number + 1] <= valleys[number] for number in range(count - 1)]
    kinds = []
    for number in range(count - 1):
        if touching[number]:
            right[number] = left[number + 1] = valleys[number]
            small = min(heights[number], heights[number + 1])
            kinds.append("valley" if level[valleys[number]] <= VALLEY_SHARE * small else "joined")
        else:
            kinds.append(None)
    groups, current = [], [0]
    for number in range(1, count):
        if kinds[number - 1] == "joined":
            current.append(number)
        else:
            groups.append(current)
            current = [number]
    groups.append(current)
    state = copy.deepcopy(empty)
    for group in groups:
        start, end = left[group[0]], right[group[-1]]
        if state["anchors"] and abs(state["anchors"][-1]["t"] - time[start]) <= NEAR_MIN:
            begin = state["anchors"][-1]                                         # shared with the group before: valley to valley
        else:
            if state["anchors"]:
                state["spans"].append(False)
            begin = _point(time, raw, time[start], "app")
            state["anchors"].append(begin)
        finish = _point(time, raw, time[end], "app")
        state["anchors"].append(finish)
        state["spans"].append(True)
        for place, number in enumerate(group[:-1]):
            valley = valleys[number]
            small, large = sorted((heights[number], heights[number + 1]))
            child = number if heights[number] < heights[number + 1] else number + 1
            at_end = (child == group[-1] and place == len(group) - 2) or (child == group[0] and place == 0)
            if small <= SKIM_SHARE * large and at_end:
                bottom = _point(time, raw, time[valley], "app")
                ends = (bottom, dict(finish)) if child == group[-1] else (dict(begin), bottom)
                state["skims"].append({"a": {key: ends[0][key] for key in ("t", "y")}, "b": {key: ends[1][key] for key in ("t", "y")},
                                       "valley": float(time[valley]), "by": "app"})
            else:
                state["drops"].append({"t": float(time[valley]), "by": "app"})
    return state


# ---- the peaks of an integration -------------------------------------------------------------------------------

def _measure(time, signal, start, end, lower, caps, rider=False):
    """(area, height, apex, times, upper edge) of the region between ``start`` and ``end`` above the line ``lower``.

    For a skimmed ``rider`` only what lies above its tangent counts: where the trace dips under the tangent that stretch
    belongs to the larger peak, which is capped by the tangent only where the trace is above it.
    """
    inside = (time > start) & (time < end)
    times = np.concatenate(([start], time[inside], [end]))
    upper = np.interp(times, time, signal)
    for cap in caps:
        within = (times >= cap["a"]["t"] - NEAR_MIN) & (times <= cap["b"]["t"] + NEAR_MIN)
        upper[within] = np.minimum(upper[within], _line(cap["a"], cap["b"], times[within]))
    value = upper - _line(*lower, times)
    if rider:
        value = np.maximum(value, 0.)
        upper = np.maximum(upper, _line(*lower, times))
    top = int(np.argmax(value))
    return float(np.trapezoid(value, times) * 60), float(value[top]), float(times[top]), times, upper


def peaks(time, signal, state, zones=None) -> list[dict]:
    """The integrated peaks, in time order.

    Each is ``{"start", "end", "apex", "height", "area", "share", "rule", "by", "base", "times", "upper", "zone"}``:
    ``rule`` a key of ``RULES``; ``by`` "chemist" when a point that bounds it was set or moved by the chemist; ``base``
    the baseline's two points under the peak's start and end (for a skimmed peak, the tangent's); ``ends`` the times of the
    two points that baseline is drawn between (a drop line parts a peak but is not one of them); ``times`` and
    ``upper`` the peak's top edge, to fill down to the baseline; ``zone`` None, "injection" or "wash" (at the apex);
    ``share`` its area as a share of all peak areas outside the zones (None for a peak inside one; 0 for one whose trace
    lies under its baseline, which the total does not count either).
    """
    time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
    zones = zones or {"injection_until_min": None, "wash_from_min": None}
    anchors, spans, found = state["anchors"], state["spans"], []
    for index, integrated in enumerate(spans):
        if not integrated:
            continue
        a, b = anchors[index], anchors[index + 1]
        drops = sorted((drop for drop in state["drops"] if a["t"] < drop["t"] < b["t"]), key=lambda drop: drop["t"])
        cuts = [a["t"]] + [drop["t"] for drop in drops] + [b["t"]]
        shared = (index > 0 and spans[index - 1]) or (index + 1 < len(spans) and spans[index + 1])
        skims = [skim for skim in state["skims"] if a["t"] - NEAR_MIN <= skim["a"]["t"] and skim["b"]["t"] <= b["t"] + NEAR_MIN]
        for start, end in zip(cuts, cuts[1:]):
            caps = [skim for skim in skims if start - NEAR_MIN <= skim["a"]["t"] and skim["b"]["t"] <= end + NEAR_MIN]
            bounds = [drop["by"] for drop in drops if drop["t"] in (start, end)]
            by = "chemist" if "chemist" in [a["by"], b["by"], *bounds, *(cap["by"] for cap in caps)] else "app"
            area, height, apex, times, upper = _measure(time, signal, start, end, (a, b), caps)
            base = ({"t": start, "y": float(_line(a, b, start))}, {"t": end, "y": float(_line(a, b, end))})
            found.append({"start": start, "end": end, "apex": apex, "height": height, "area": area, "rule": "drop" if drops
                          else "valley" if shared else "baseline", "by": by, "base": base, "ends": (a["t"], b["t"]),
                          "times": times, "upper": upper})
            for cap in caps:
                area, height, apex, times, upper = _measure(time, signal, cap["a"]["t"], cap["b"]["t"], (cap["a"], cap["b"]), [], rider=True)
                found.append({"start": cap["a"]["t"], "end": cap["b"]["t"], "apex": apex, "height": height, "area": area,
                              "rule": "skim", "by": cap["by"], "base": (dict(cap["a"]), dict(cap["b"])),
                              "ends": (cap["a"]["t"], cap["b"]["t"]), "times": times, "upper": upper})
    found.sort(key=lambda peak: peak["apex"])
    total = sum(peak["area"] for peak in found if lcms._zone(peak["apex"], zones) is None and peak["area"] > 0) or 1.
    for peak in found:
        peak["zone"] = lcms._zone(peak["apex"], zones)
        peak["share"] = max(peak["area"], 0.) / total if peak["zone"] is None else None
    return found


def boundaries(state) -> list[dict]:
    """Where two peaks meet: ``{"t", "kind"}`` with kind "drop", "valley" (a shared baseline point) or "skim", in time order."""
    found = [{"t": drop["t"], "kind": "drop"} for drop in state["drops"]]
    found += [{"t": anchor["t"], "kind": "valley", "anchor": index} for index, anchor in enumerate(state["anchors"])
              if 0 < index < len(state["spans"]) and state["spans"][index - 1] and state["spans"][index]]
    found += [{"t": skim["valley"], "kind": "skim"} for skim in state["skims"]]
    return sorted(found, key=lambda item: item["t"])


# ---- edits (each returns a new integration; the one given is left as it was) -------------------------------------

def _edited(state):
    new = copy.deepcopy(state)
    new["edited"] = True
    return new


def _flag_at(state, t):
    """Whether the stretch holding time ``t`` is integrated."""
    for index, integrated in enumerate(state["spans"]):
        if state["anchors"][index]["t"] <= t < state["anchors"][index + 1]["t"]:
            return integrated
    return False


def _span_at(state, t):
    for index, integrated in enumerate(state["spans"]):
        if state["anchors"][index]["t"] - NEAR_MIN <= t <= state["anchors"][index + 1]["t"] + NEAR_MIN:
            return index
    return None


def _insert(state, point):
    """Put a baseline point in its place (an existing one this close in time is kept); the stretch it falls in is split
    into two of the same kind. Returns its index."""
    times = [anchor["t"] for anchor in state["anchors"]]
    for index, t in enumerate(times):
        if abs(t - point["t"]) <= NEAR_MIN:
            return index
    index = int(np.searchsorted(times, point["t"]))
    if 0 < index < len(times):
        state["spans"].insert(index, state["spans"][index - 1])
    elif times:
        state["spans"].insert(0 if index == 0 else len(state["spans"]), False)
    state["anchors"].insert(index, point)
    return index


def _remove_anchor(state, index):
    """Take out a baseline point; the two stretches either side become one, integrated if either was."""
    spans = state["spans"]
    if 0 < index < len(state["anchors"]) - 1:
        spans[index - 1:index + 1] = [spans[index - 1] or spans[index]]
    elif index == 0 and spans:
        del spans[0]
    elif spans:
        del spans[-1]
    del state["anchors"][index]


def _tidy(state):
    """Drop what no longer lies inside one integrated stretch: a drop line, a skim."""
    def inside(start, end):
        index = _span_at(state, (start + end) / 2)
        return (index is not None and state["spans"][index] and state["anchors"][index]["t"] - NEAR_MIN <= start
                and end <= state["anchors"][index + 1]["t"] + NEAR_MIN)
    times = [anchor["t"] for anchor in state["anchors"]]
    state["drops"] = [drop for drop in state["drops"] if inside(drop["t"], drop["t"])
                      and all(abs(drop["t"] - t) > NEAR_MIN for t in times)]
    state["skims"] = [skim for skim in state["skims"] if inside(skim["a"]["t"], skim["b"]["t"])]
    return state


def add_point(state, time, signal, t):
    """A baseline point on the trace at ``t``. Inside an integrated stretch it parts the peaks there valley to valley."""
    new = _edited(state)
    _insert(new, _point(np.asarray(time, float), _smooth(time, signal), t))
    new["drops"] = [drop for drop in new["drops"] if abs(drop["t"] - t) > NEAR_MIN]
    new["skims"] = [skim for skim in new["skims"] if not skim["a"]["t"] < t < skim["b"]["t"]]
    return _tidy(new)


def move_point(state, index, t, y):
    """Move baseline point ``index`` to (``t``, ``y``), never past its neighbours."""
    new = _edited(state)
    anchors = new["anchors"]
    low = anchors[index - 1]["t"] + 2 * NEAR_MIN if index > 0 else -np.inf
    high = anchors[index + 1]["t"] - 2 * NEAR_MIN if index + 1 < len(anchors) else np.inf
    anchors[index] = {"t": float(np.clip(t, low, high)), "y": float(y), "by": "chemist"}
    for skim in new["skims"]:   # a tangent that started or ended on this point follows it
        for end in ("a", "b"):
            if abs(skim[end]["t"] - state["anchors"][index]["t"]) <= NEAR_MIN:
                skim[end] = {"t": anchors[index]["t"], "y": anchors[index]["y"]}
    return _tidy(new)


def can_delete_point(state, index) -> bool:
    """Whether a baseline point can go without taking a peak with it: one between two peaks, or one bounding none."""
    spans = state["spans"]
    left = index > 0 and spans[index - 1]
    right = index < len(spans) and spans[index]
    return left == right


def delete_point(state, index):
    """Remove a baseline point between two peaks: the baseline runs straight across and a drop line parts them."""
    if not can_delete_point(state, index):
        raise ValueError("This point ends a peak; delete the peak's integration instead.")
    new = _edited(state)
    t, joined = new["anchors"][index]["t"], index > 0 and new["spans"][index - 1]
    _remove_anchor(new, index)
    if joined:
        new["drops"].append({"t": t, "by": "chemist"})
    return _tidy(new)


def split(state, t):
    """Part the peak at ``t`` in two with a drop line."""
    index = _span_at(state, t)
    if index is None or not state["spans"][index]:
        raise ValueError("No integrated peak here to split.")
    if any(skim["a"]["t"] < t < skim["b"]["t"] for skim in state["skims"]):
        raise ValueError("A skimmed peak cannot be split; change its rule first.")
    new = _edited(state)
    if all(abs(drop["t"] - t) > NEAR_MIN for drop in new["drops"]):
        new["drops"].append({"t": float(t), "by": "chemist"})
    return _tidy(new)


def _boundary(state, t):
    found = boundaries(state)
    if not found:
        raise ValueError("No two peaks meet here.")
    return min(found, key=lambda item: abs(item["t"] - t))


def merge(state, t):
    """Join the two peaks that meet nearest ``t`` into one."""
    where = _boundary(state, t)
    new = _edited(state)
    if where["kind"] == "drop":
        new["drops"] = [drop for drop in new["drops"] if abs(drop["t"] - where["t"]) > NEAR_MIN]
    elif where["kind"] == "valley":
        _remove_anchor(new, where["anchor"])
    else:
        new["skims"] = [skim for skim in new["skims"] if abs(skim["valley"] - where["t"]) > NEAR_MIN]
    return _tidy(new)


def set_rule(state, time, signal, t, rule):
    """Part the two peaks that meet nearest ``t`` by ``rule``: "drop", "valley" or "skim".

    A skim takes the smaller of the two as the rider; it must be the first or last peak on its baseline.
    """
    if rule not in ("drop", "valley", "skim"):
        raise ValueError(f"Unknown rule {rule!r}.")
    time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
    where = _boundary(state, t)
    new = _edited(state)
    if where["kind"] == rule:
        return new
    if where["kind"] == "valley":                       # first to a drop line at the same place
        _remove_anchor(new, where["anchor"])
    elif where["kind"] == "skim":
        new["skims"] = [skim for skim in new["skims"] if abs(skim["valley"] - where["t"]) > NEAR_MIN]
    if rule == "drop":
        if all(abs(drop["t"] - where["t"]) > NEAR_MIN for drop in new["drops"]):
            new["drops"].append({"t": where["t"], "by": "chemist"})
        return _tidy(new)
    new["drops"] = [drop for drop in new["drops"] if abs(drop["t"] - where["t"]) > NEAR_MIN]
    smooth = _smooth(time, signal)
    if rule == "valley":
        _insert(new, _point(time, smooth, where["t"]))
        return _tidy(new)
    index = _span_at(new, where["t"])
    a, b = new["anchors"][index], new["anchors"][index + 1]
    cuts = sorted([a["t"], b["t"]] + [drop["t"] for drop in new["drops"] if a["t"] < drop["t"] < b["t"]] + [where["t"]])
    place = cuts.index(where["t"])
    sizes = [_measure(time, signal, cuts[place + side - 1], cuts[place + side], (a, b), [])[1] for side in (0, 1)]
    bottom = {key: value for key, value in _point(time, smooth, where["t"]).items() if key != "by"}
    if sizes[1] <= sizes[0] and place + 1 == len(cuts) - 1:
        ends = (bottom, {"t": b["t"], "y": b["y"]})
    elif sizes[0] < sizes[1] and place - 1 == 0:
        ends = ({"t": a["t"], "y": a["y"]}, bottom)
    else:
        raise ValueError("A tangent skim needs the smaller peak to be the first or last on its baseline.")
    new["skims"].append({"a": ends[0], "b": ends[1], "valley": where["t"], "by": "chemist"})
    return _tidy(new)


def delete_peak(state, t):
    """Take the peak at ``t`` out of the integration. Its neighbours keep the baseline they had."""
    new = _edited(state)
    for skim in new["skims"]:
        if skim["a"]["t"] <= t <= skim["b"]["t"]:        # the rider is the peak seen at t
            new["skims"].remove(skim)
            return _tidy(new)
    index = _span_at(new, t)
    if index is None or not new["spans"][index]:
        raise ValueError("No integrated peak here.")
    a, b = dict(new["anchors"][index]), dict(new["anchors"][index + 1])
    cuts = sorted([a["t"], b["t"]] + [drop["t"] for drop in new["drops"] if a["t"] < drop["t"] < b["t"]])
    place = max(0, min(int(np.searchsorted(cuts, t)) - 1, len(cuts) - 2))
    start, end = cuts[place], cuts[place + 1]
    first = _insert(new, {"t": start, "y": float(_line(a, b, start)), "by": "chemist"})
    last = _insert(new, {"t": end, "y": float(_line(a, b, end)), "by": "chemist"})
    for gap in range(first, last):
        new["spans"][gap] = False
    return _tidy(new)


def integrate(state, time, signal, start, end):
    """Integrate the stretch from ``start`` to ``end`` by hand, on a baseline from the trace at one end to the trace at
    the other; what was integrated inside it gives way."""
    start, end = sorted((float(start), float(end)))
    if end - start <= 2 * NEAR_MIN:
        raise ValueError("Drag over a stretch to integrate it.")
    time = np.asarray(time, dtype=float)
    smooth = _smooth(time, signal)
    new = _edited(state)
    before, after = _flag_at(state, start - NEAR_MIN), _flag_at(state, end + NEAR_MIN)
    anchors, spans = state["anchors"], state["spans"]
    left = [index for index, anchor in enumerate(anchors) if anchor["t"] < start - NEAR_MIN]
    right = [index for index, anchor in enumerate(anchors) if anchor["t"] > end + NEAR_MIN]
    new["anchors"] = ([copy.deepcopy(anchors[index]) for index in left] + [_point(time, smooth, start), _point(time, smooth, end)]
                      + [copy.deepcopy(anchors[index]) for index in right])
    new["spans"] = (list(spans[:max(len(left) - 1, 0)]) + ([before] if left else []) + [True] + ([after] if right else [])
                    + list(spans[right[0]:] if right else []))
    new["drops"] = [drop for drop in new["drops"] if not start - NEAR_MIN <= drop["t"] <= end + NEAR_MIN]
    new["skims"] = [skim for skim in new["skims"] if skim["b"]["t"] < start or skim["a"]["t"] > end]
    return _tidy(new)
