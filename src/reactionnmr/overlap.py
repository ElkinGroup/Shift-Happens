"""A signal's integration window from its own multiplet, found on the spectrum from the proton shift the HSQC gives.

The peak finder (``joint_fit.find_peaks``) splits or merges multiplets by its smoothing: it split a styrene vinyl dd
(four equal lines over 0.07 ppm) into three peaks, so the window held the inner two lines (47 % of the dd, half the
analysts' amount), and it merged that dd with mesitylene's ArH singlet 0.08 ppm away, so the window was narrowed onto
the singlet. An HSQC cross-peak places a group's protons near its multiplet, so the multiplet is read off the trace
itself: the tallest line within ``REACH_PPM`` of that shift (none there, as where a tube's HSQC sits 0.03-0.05 ppm off
its 1D: the window is left as it was), then outward every line of ``OWN_SHARE`` to ``TALLER`` times its height lying within ``GAP_PPM`` of the last
one (smaller lines between are passed over); a taller line is another compound's. A first-order multiplet is
symmetric about its centre, so the window reaches no further on one side than the other side's last line (plus
``MIRROR_PPM``): dicyanobenzene's singlet otherwise took phenylboronic acid's doublet 24 Hz away, and at 600 MHz an
acid's doublet took the standard's lines 0.07 ppm below it. Each end is the lowest point before the next line, or
``EDGE_PPM`` past the last line when none follows.
"""
from __future__ import annotations

import numpy as np

REACH_PPM = .02     # the multiplet's tallest line is looked for this close to the HSQC's proton shift
SPAN_PPM = .1       # its lines are looked for this far either side
BROAD_PPM = .02     # a tallest line wider than this at half height is not resolved into its multiplet (8 Hz at 400 MHz)
OWN_SHARE = .1      # a line of at least this share of the tallest is one of its own...
TALLER = 2.         # ...and of at most this many times it: a taller line is another compound's
GAP_PPM = .045      # neighbouring own lines lie at most this far apart (one coupling, 18 Hz at 400 MHz)
MIRROR_PPM = .005   # how much further one side may reach than the other (an offset anchor, a roofed line)
EDGE_PPM = .03      # with no line beyond, the window reaches this far past the outermost line (``amounts.EDGE_PPM``)
FLOOR_SNR = 5.      # a line must stand this many times the noise
GROUP_PPM = .05     # a group's protons are anchored by the HSQC shifts predicted this close to it (proton_groups
#                     merges shifts 0.1 apart: dimethylaniline's ortho and para H are one 3H group with two anchors)


def _tops(x, flat, low, high, noise):
    inside = np.flatnonzero((x >= low) & (x <= high))
    inside = inside[(inside > 0) & (inside < len(flat) - 1)]
    return [i for i in inside if flat[i] >= flat[i - 1] and flat[i] > flat[i + 1] and flat[i] > FLOOR_SNR * noise]


def _width(x, flat, top):
    """The full width at half height (ppm) of the line whose top is at index ``top``."""
    left = right = top
    while left > 0 and flat[left - 1] >= flat[top] / 2:
        left -= 1
    while right < len(flat) - 1 and flat[right + 1] >= flat[top] / 2:
        right += 1
    return float(x[right] - x[left])


def widened(x, flat, low, high, places, noise, others=()):
    """A window that holds each anchored multiplet whole: ``((low, high), moved_off)``. ``places``: the HSQC's proton
    shifts of the signal's groups; ``others``: the shifts of the other compounds' lines.

    With every place inside ``[low, high]`` and no other compound's line in it beyond the multiplets' own lines
    (``own_window``), the window only widens to those lines, never narrows (a 3H signal of two multiplets anchored once
    kept its other multiplet that way). With a place outside (merged peaks, the window narrowed onto the taller line)
    or another compound's line in the window beyond the multiplets (mesitylene's ArH in a styrene window 0.39 ppm
    wide), the window becomes the multiplets' own lines, and ``moved_off`` is True. With another compound's line within
    ``GAP_PPM`` of a place the multiplets overlap and the window is left as it was (a salt's CH2 0.006 ppm from an
    ester's line was cut to a sliver between them)."""
    if any(abs(ppm - place) <= GAP_PPM for place in places for ppm in others):
        return (low, high), False   # another compound's line within a coupling: the multiplets overlap, no own lines to read
    owns = [window for window in (own_window(x, flat, place, noise, others) for place in places) if window]
    if not owns:
        return (low, high), False
    start, end = min(window[0] for window in owns), max(window[1] for window in owns)
    if all(low <= place <= high for place in places) and not any(
            low <= ppm <= high and not start <= ppm <= end for ppm in others):
        return (min(low, start), max(high, end)), False
    return (start, end), True


def own_window(x, flat, place, noise, others=()):
    """``(low, high)`` of the multiplet centred near ``place`` (ppm), or None when no line of ``FLOOR_SNR`` times
    ``noise`` stands within ``REACH_PPM`` of it. ``x`` ascending, ``flat`` on the same axis. ``others``: the shifts of
    other compounds' lines; a line nearer one of them than ``place`` is theirs (at 600 MHz an ethoxy quartet's window
    otherwise took two isomers' quartets beside it)."""
    tops = _tops(x, flat, place - SPAN_PPM - EDGE_PPM, place + SPAN_PPM + EDGE_PPM, noise)
    near = [i for i in tops if abs(x[i] - place) <= REACH_PPM]
    if not near:
        return None
    tallest = max(near, key=lambda i: flat[i])
    if _width(x, flat, tallest) > BROAD_PPM:
        return None   # a broad line (a salt in fast exchange): its multiplet's lines cannot be told from wiggles on it
    order = sorted(tops, key=lambda i: x[i])
    at = order.index(tallest)
    last = {}
    for step in (-1, 1):   # outward: own lines within a coupling of the last one; smaller lines passed over
        index, edge = at + step, at
        while 0 <= index < len(order) and abs(x[order[index]] - x[order[edge]]) <= GAP_PPM:
            share = flat[order[index]] / flat[tallest]
            if share > TALLER or any(abs(x[order[index]] - ppm) < abs(x[order[index]] - place) for ppm in others):
                break
            if share >= OWN_SHARE and abs(x[order[index]] - place) <= SPAN_PPM:
                edge = index
            index += step
        last[step] = edge
    centre = place
    reach = min(centre - x[order[last[-1]]], x[order[last[1]]] - centre) + MIRROR_PPM
    for step in (-1, 1):   # symmetric about the centre: no further on one side than the other
        while step * (x[order[last[step]]] - centre) > max(reach, 0.) and last[step] != at:
            last[step] -= step
    ends = []
    for step in (-1, 1):
        edge = last[step]
        beyond = [i for i in (order[edge + 1:] if step > 0 else order[:edge][::-1])
                  if flat[i] >= OWN_SHARE * flat[tallest] or flat[i] > TALLER * flat[tallest]]
        if not beyond or abs(x[beyond[0]] - x[order[edge]]) > EDGE_PPM * 2:
            ends.append(float(x[order[edge]] + step * EDGE_PPM))
            continue
        a, b = sorted((order[edge], beyond[0]))
        ends.append(float(x[a + int(np.argmin(flat[a:b + 1]))]))
    return min(ends), max(ends)
