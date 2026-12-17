"""Integration of a UV trace on made-up chromatograms whose peak areas are known: the rules for touching peaks and every edit."""
import numpy as np
import pytest

from reactionnmr import lc_integration as integration

WIDTH = .02   # min, the standard deviation of every made-up peak


def trace(*peaks, slope=2., ripple=.05, noise=.01, seed=0):
    """(time, signal): Gaussian peaks (centre min, height mAU) on a rising baseline with a pump ripple (2.6 s period, as on
    the instrument) and fine noise, ten points a second."""
    time = np.arange(1, 3601) / 600.
    signal = slope * time + ripple * np.sin(2 * np.pi * time / .043) + np.random.default_rng(seed).normal(0, noise, len(time))
    for centre, height in peaks:
        signal = signal + height * np.exp(-((time - centre) / WIDTH) ** 2 / 2)
    return time, signal


def area(height):
    """The area of a made-up peak in mAU x s."""
    return height * WIDTH * np.sqrt(2 * np.pi) * 60


def summary(found):
    return [(round(peak["apex"], 2), peak["rule"]) for peak in found]


@pytest.mark.parametrize("gap, heights, rule", [
    (6., (40., 30.), "valley"),     # the valley falls to 2.6 % of the smaller: valley to valley
    (3., (40., 30.), "drop"),       # a shallow valley: one baseline, a perpendicular at the valley
    (4.2, (60., 5.), "skim"),       # a rider a twelfth of its neighbour, on its tail, its valley at 61 % of its height: tangent skim
])
def test_touching_peaks_are_parted_by_the_usual_rules(gap, heights, rule):
    time, signal = trace((2., heights[0]), (2. + gap * WIDTH, heights[1]))
    state = integration.automatic(time, signal)
    found = integration.peaks(time, signal, state)
    assert [peak["rule"] for peak in found] == ([rule, rule] if rule != "skim" else ["baseline", "skim"])
    assert sum(peak["area"] for peak in found) == pytest.approx(area(heights[0]) + area(heights[1]), rel=.05)
    assert [item["kind"] for item in integration.boundaries(state)] == [rule]


def test_a_rider_on_the_front_is_skimmed_too_and_a_middle_peak_is_dropped_instead():
    time, signal = trace((2. - 4.2 * WIDTH, 5.), (2., 60.))
    assert [peak["rule"] for peak in integration.peaks(time, signal, integration.automatic(time, signal))] == ["skim", "baseline"]
    time, signal = trace((2. - 4.2 * WIDTH, 40.), (2., 4.), (2. + 4.2 * WIDTH, 40.))   # small, but between two others: no tangent to draw
    kinds = [item["kind"] for item in integration.boundaries(integration.automatic(time, signal))]
    assert len(kinds) == 2 and "skim" not in kinds
    shoulder_time, shoulder = trace((2., 60.), (2. + 3.5 * WIDTH, 4.))   # no maximum of its own: part of the large peak
    assert len(integration.peaks(shoulder_time, shoulder, integration.automatic(shoulder_time, shoulder))) == 1


def test_points_added_moved_and_deleted_change_the_baseline_and_say_who_set_it():
    time, signal = trace((1., 50.), (2.5, 20.))
    state = integration.automatic(time, signal)
    first = integration.peaks(time, signal, state)[0]
    parted = integration.add_point(state, time, signal, first["apex"] + .5 * WIDTH)       # on the peak: two peaks valley to valley
    assert parted["edited"] and [peak["rule"] for peak in integration.peaks(time, signal, parted)][:2] == ["valley", "valley"]
    assert state["spans"] == [True, False, True]                                           # the original is left as it was
    index = next(place for place, anchor in enumerate(parted["anchors"]) if anchor["by"] == "chemist")
    assert integration.can_delete_point(parted, index) and not integration.can_delete_point(parted, 0)
    joined = integration.delete_point(parted, index)                                       # the baseline runs across; a drop parts them
    assert [peak["rule"] for peak in integration.peaks(time, signal, joined)][:2] == ["drop", "drop"]
    with pytest.raises(ValueError, match="ends a peak"):
        integration.delete_point(parted, 0)
    raised = integration.move_point(state, 0, first["start"], float(np.interp(first["start"], time, signal)) + 5.)
    moved = integration.peaks(time, signal, raised)[0]
    assert moved["area"] < first["area"] and moved["by"] == "chemist"                      # a higher baseline point, a smaller area
    squeezed = integration.move_point(state, 1, 3., 0.)                                    # never past its neighbour
    assert state["anchors"][1]["t"] < squeezed["anchors"][1]["t"] < state["anchors"][2]["t"]


def test_split_merge_and_each_rule_by_hand():
    time, signal = trace((2., 40.), (2. + 3 * WIDTH, 30.))
    state = integration.automatic(time, signal)
    where = integration.boundaries(state)[0]["t"]
    one = integration.merge(state, where)
    assert len(integration.peaks(time, signal, one)) == 1
    two = integration.split(one, where)
    assert summary(integration.peaks(time, signal, two)) == summary(integration.peaks(time, signal, state))
    total = sum(peak["area"] for peak in integration.peaks(time, signal, state))
    for rule in ("valley", "skim", "drop"):
        changed = integration.set_rule(state, time, signal, where, rule)
        found = integration.peaks(time, signal, changed)
        assert [item["kind"] for item in integration.boundaries(changed)] == [rule]
        assert {peak["rule"] for peak in found} == ({"drop"} if rule == "drop" else {"valley"} if rule == "valley" else {"baseline", "skim"})
        if rule == "valley":   # on a shallow valley the baseline is drawn up to it, and what lies under that line is left out
            assert sum(peak["area"] for peak in found) < .6 * total
        else:                  # one baseline under both: the same area, shared another way
            assert sum(peak["area"] for peak in found) == pytest.approx(total, rel=.01)
    assert integration.set_rule(integration.set_rule(state, time, signal, where, "valley"), time, signal, where, "drop")["drops"]
    parted = integration.peaks(time, signal, state)   # parted by a drop line: both on the baseline between the group's own two points
    assert parted[0]["ends"] == parted[1]["ends"] == (state["anchors"][0]["t"], state["anchors"][1]["t"])
    time3, signal3 = trace((2. - 4.2 * WIDTH, 40.), (2., 4.), (2. + 4.2 * WIDTH, 40.))
    middle = integration.automatic(time3, signal3)
    with pytest.raises(ValueError, match="first or last"):
        integration.set_rule(middle, time3, signal3, integration.boundaries(middle)[0]["t"], "skim")
    with pytest.raises(ValueError, match="No integrated peak"):
        integration.split(state, 5.)


def test_a_peak_deleted_or_integrated_by_hand_leaves_its_neighbours_as_they_were():
    time, signal = trace((2., 40.), (2. + 3 * WIDTH, 30.), (4., 25.))
    state = integration.automatic(time, signal)
    before = integration.peaks(time, signal, state)
    gone = integration.delete_peak(state, before[0]["apex"])
    after = integration.peaks(time, signal, gone)
    assert [round(peak["apex"], 2) for peak in after] == [round(peak["apex"], 2) for peak in before][1:]
    assert after[0]["area"] == pytest.approx(before[1]["area"], rel=1e-6)                  # on the same baseline as before
    hump = integration.integrate(gone, time, signal, 3.6, 4.4)                             # by hand, wider than the app took it
    found = integration.peaks(time, signal, hump)
    assert [round(peak["start"], 2) for peak in found][-1] == 3.6 and found[-1]["by"] == "chemist"
    assert found[-1]["area"] == pytest.approx(area(25.), rel=.05)
    assert found[0]["area"] == pytest.approx(after[0]["area"], rel=1e-6)
    over = integration.integrate(state, time, signal, 1.8, 2.3)                            # across the pair: one peak by hand
    assert summary(integration.peaks(time, signal, over))[0] == (2., "baseline")
    with pytest.raises(ValueError, match="Drag over a stretch"):
        integration.integrate(state, time, signal, 2., 2.)
    rider_time, rider_signal = trace((2., 60.), (2. + 4.2 * WIDTH, 5.))
    skimmed = integration.automatic(rider_time, rider_signal)
    assert [peak["rule"] for peak in integration.peaks(rider_time, rider_signal,
                                                       integration.delete_peak(skimmed, 2. + 4.2 * WIDTH))] == ["baseline"]


def test_peaks_in_the_injection_and_wash_zones_are_integrated_but_not_counted_in_shares():
    time, signal = trace((.3, 80.), (2., 30.), (5.6, 30.))
    zones = {"injection_until_min": .45, "wash_from_min": 5.2}
    found = integration.peaks(time, signal, integration.automatic(time, signal, zones), zones)
    assert [peak["zone"] for peak in found] == ["injection", None, "wash"]
    assert [peak["share"] for peak in found] == [None, pytest.approx(1.), None]
    assert integration.automatic(time[:10], signal[:10])["anchors"] == []
    edge_time, edge = trace((.1, 80.), (2., 30.))   # within the baseline window's half of the start: not taken
    assert [round(peak["apex"], 1) for peak in integration.peaks(edge_time, edge, integration.automatic(edge_time, edge))] == [2.]
