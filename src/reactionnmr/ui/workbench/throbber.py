"""What shows while an experiment is analyzed: a small moving spectrum, the stage sentence and the time so far.

The spectrum is one signal that splits into a multiplet and is then decoupled back to a singlet.
It runs a long cycle of simple and complex patterns (s, d, q, dd, tq, ddq, ...) in a set order rather than at random,
each with typical coupling constants, a few per name, one drawn at random. So the signal runs through
``SEQUENCE`` in four growing phrases from a phrase drawn at random, its name and J values centered under the axis, each multiplet
with one of its ``TYPICAL_J`` sets on one Hz scale. The drawing is a function of time alone,
so one frame can be drawn for the still version (reduced motion), a test or a picture.

The spectra are physically exact, the roofing of coupled signals included: each
multiplet is the exact spectrum of its spin system (``SpinSystem``): the proton named in ``TYPICAL_J`` and
its coupling partners at the shifts of ``SPIN_SYSTEMS``, at ``FIELD_MHZ``. Lines lean toward the partner they are
coupled to, more the nearer it resonates, and are drawn as on a spectrum, the higher shift to the left.
"""
from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from math import prod
import random
import re
import sys

import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..fonts import SEMIBOLD_FAMILIES
from ..theme import COLORS, GAP, set_role

# The multiplets in four phrases, each growing: a pattern the eye can follow, not a random order. No singlet is a
# mode of its own: every multiplet goes back to one, and a named singlet between them reads as a stutter.
PHRASES = (("d", "t", "q", "quint", "sext", "sept"),          # n + 1 lines for n neighbours: Pascal's triangle, 2 to 7
           ("d", "dd", "ddd"),                                # doublets stacked: 2, 4, 8 lines
           ("dt", "td", "dq", "qd", "tq", "qt"),              # mirror pairs, the larger J swapped: 6, 6, 8, 8, 12, 12
           ("ddt", "ddq"))                                    # the finale: 12 and 16 lines
SEQUENCE = tuple(name for phrase in PHRASES for name in phrase)
STEP = 1.1 / .85     # seconds for one coupling to open (eased over the first 60 %, then held)
WIDTH = .6           # the widest multiplet, as a share of the axis, centered
_SPINS = {"d": 1, "t": 2, "q": 3, "quint": 4, "sext": 5, "sept": 6}
# Common J sets (Hz) of each name, in the name's order, each from a proton that shows it: typical coupling
# constants, a few sets per name. One is drawn at random each
# time the name plays, the first in the still drawing. Every line of every set stays at
# least 1 Hz from the next: a set with J1 = J2 + J3 (an allyl CH=, a Z-2-alkenal H-2) merges two and is left out.
TYPICAL_J = {
    "d": ((7.0,),                # isopropyl CH3
          (6.5,),                # CH3 of 1-phenylethanol
          (8.5,),                # ring H with one ortho neighbour
          (4.9,)),               # N-methyl of a secondary amide
    "t": ((7.1,),                # ethyl CH3
          (7.4,),                # n-propyl CH3
          (6.6,),                # OCH2 next to a CH2
          (7.7,)),               # H-4 of 2,6-lutidine
    "q": ((7.1,),                # ethyl ester OCH2
          (7.6,),                # ArCH2 of ethylbenzene
          (6.5,)),               # CH of 1-phenylethanol
    "quint": ((7.0,),            # middle CH2 of 1,3-propanedithiol
              (7.7,),            # middle CH2 of 1,3-diphenylpropane
              (6.4,)),           # middle CH2 of OCH2CH2CH2O
    "sext": ((7.3,),             # middle CH2 of 1-bromopropane
             (7.0,),             # middle CH2 of an n-propyl ether
             (7.5,)),            # middle CH2 of n-propylbenzene
    "sept": ((6.9,),             # isopropyl CH of cumene
             (6.3,),             # isopropyl ester OCH
             (6.7,)),            # isopropyl CH of an amine
    "dd": ((8.4, 2.2),           # aromatic H: ortho, meta
           (17.6, 1.5),          # vinyl =CH2 H: trans, geminal
           (10.9, 1.4),          # vinyl =CH2 H: cis, geminal
           (14.0, 4.5)),         # diastereotopic CH2 H next to a CH
    "ddd": ((17.3, 10.4, 5.8),   # vinyl CH of 3-buten-2-ol
            (14.0, 9.0, 3.5),    # diastereotopic CH2 H between a CH and an NH
            (12.5, 10.5, 4.5)),  # axial ring H: geminal, axial-axial, axial-equatorial
    "dt": ((15.6, 6.8),          # E-alkene H next to a CH2
           (10.8, 7.4),          # Z-alkene H next to a CH2
           (7.8, 1.4)),          # aromatic H: one ortho, two meta
    "td": ((7.7, 1.3),           # aromatic H: two ortho, one meta
           (11.6, 4.2),          # axial cyclohexyl H
           (7.0, 2.6)),          # propargylic CH2 next to a CH2 and the alkyne H
    "dq": ((15.5, 6.6),          # E-crotyl H next to the CH3
           (10.9, 7.0)),         # Z-crotyl H next to the CH3
    "qd": ((7.0, 1.5),           # CH(CH3)-CHO
           (6.4, 4.2)),          # CH of 1-phenylethanol in DMSO, its OH coupled
    "tq": ((7.2, 1.4),           # H-2 of nerol: the CH2OH, the C-3 methyl
           (6.9, 1.3)),          # H-2 of geraniol
    "qt": ((6.8, 1.2),           # vinyl H with an allylic CH2
           (7.3, 1.6)),          # vinyl H of CH3CH=C(CH2R)R'
    "ddt": ((15.6, 7.9, 1.5),    # H-2 of an E-2-alkenal
            (15.4, 7.0, 1.3)),   # H next to the CH(OR) of an E-CH(OR)CH=CHCH2R
    "ddq": ((15.3, 7.6, 1.5),    # H-2 of crotonaldehyde: H-3, the CHO, the allylic CH3
            (15.3, 6.8, 1.6)),   # H next to the CH(OR) of an E-crotyl ether
}
HALF_WIDTH_HZ = .5   # a well-shimmed 1H line: half width at half height
FIELD_MHZ = 400.0    # the spectrometer the multiplets are drawn for: a shift difference in ppm times this is in Hz
# The spin system behind each J set, set for set as TYPICAL_J: (protons of the signal, its shift, where each coupling
# partner resonates in the name's order, couplings between the partners). Shifts in ppm, typical of the proton named
# there, in CDCl3 (DMSO where said). A partner is one shift, or ((protons, shift), ...) when the name's equal
# couplings are to protons at two shifts (the CH3 and the CH2 either side of a sextet). The couplings between partners
# are (partner, partner, J in Hz), counted in the order the partners are written; they change the signal only where
# a partner resonates near it. Protons further out and couplings under 1 Hz are left out. Each proton is one that
# shows the name's lines at this field: where the partners resonate much nearer (an aromatic H 0.2 ppm from its two
# ortho neighbours, the middle CH2 of a glutarate), lines split further and the name no longer says what is drawn.
SPIN_SYSTEMS = {
    "d": ((6, 1.25, (2.90,)),
          (3, 1.49, (4.89,)),
          (1, 7.38, (7.21,)),
          (3, 2.80, (5.80,))),
    "t": ((3, 1.26, (4.12,)),
          (3, 0.94, (1.65,)),
          (2, 3.64, (1.57,)),
          (1, 7.45, (6.94,))),
    "q": ((2, 4.12, (1.26,)),
          (2, 2.65, (1.24,)),
          (1, 4.89, (1.49,))),
    "quint": ((2, 1.88, (2.63,)),
              (2, 1.97, (2.65,)),
              (2, 1.83, (3.45,))),
    "sext": ((2, 1.88, (((3, 1.03), (2, 3.39)),)),
             (2, 1.59, (((3, 0.92), (2, 3.37)),)),
             (2, 1.64, (((3, 0.94), (2, 2.58)),))),
    "sept": ((1, 2.90, (1.25,)),
             (1, 5.00, (1.23,)),
             (1, 2.85, (1.05,))),
    "dd": ((1, 7.21, (7.38, 7.47)),
           (1, 5.74, (6.70, 5.23), ((0, 1, 10.9),)),          # the CH= and the other =CH2 H, cis to each other
           (1, 5.23, (6.70, 5.74), ((0, 1, 17.6),)),          # the same, trans to each other
           (1, 3.10, (2.85, 4.20), ((0, 1, 8.5),))),          # the other H of the CH2 couples to the CH too
    "ddd": ((1, 5.90, (5.20, 5.07, 4.30), ((0, 1, 1.5), (0, 2, 1.4), (1, 2, 1.4))),
            (1, 3.45, (3.20, 3.95, 6.10), ((0, 1, 5.0), (0, 2, 7.5))),
            (1, 1.45, (2.05, 3.60, 4.05), ((0, 1, 4.5), (0, 2, 2.5)))),
    "dt": ((1, 6.96, (5.81, 2.19), ((0, 1, 1.5),)),           # H-3 of an E-2-alkenoate: H-2, the allylic CH2
           (1, 6.22, (5.76, 2.64), ((0, 1, 1.7),)),           # H-3 of a Z-2-alkenoate
           (1, 7.72, (7.50, ((1, 7.20), (1, 8.55))), ((0, 1, 7.5), (0, 2, 1.8), (1, 2, 4.8)))),   # H-3 of a 2-substituted pyridine
    "td": ((1, 7.30, (((1, 7.18), (1, 7.52)), 7.60), ((1, 2, 7.8), (0, 1, 1.2))),
           (1, 3.55, (((1, 1.60), (1, 1.25)), 2.00), ((1, 2, 12.5),)),
           (2, 2.25, (1.75, 1.96))),
    "dq": ((1, 6.97, (5.84, 1.88), ((0, 1, 1.7),)),
           (1, 6.30, (5.78, 2.13), ((0, 1, 1.8),))),
    "qd": ((1, 3.62, (1.44, 9.68)),
           (1, 4.71, (1.31, 5.13))),
    "tq": ((1, 5.44, (4.09, 1.74)),
           (1, 5.41, (4.15, 1.68))),
    "qt": ((1, 5.20, (1.58, 2.00)),
           (1, 5.38, (1.62, 2.05))),
    "ddt": ((1, 6.12, (6.85, 9.50, 2.33), ((0, 2, 6.8),)),
            (1, 5.45, (5.68, 3.75, 2.02), ((0, 2, 6.8),))),
    "ddq": ((1, 6.13, (6.87, 9.49, 2.03), ((0, 2, 6.9),)),
            (1, 5.45, (5.68, 3.80, 1.70), ((0, 2, 6.4),))),
}
MERGE_HZ = .02       # transitions nearer than this are drawn as one line: a line is fifty times as wide


def _spins(name):
    parts = re.findall(r"quint|sext|sept|[dtq]", name)
    if "".join(parts) != name:
        raise ValueError(f"not a multiplicity: {name}")
    return [_SPINS[part] for part in parts]


# one Hz scale for every multiplet, as on a spectrum, so a septet is wider than a doublet: the widest fills WIDTH
HZ = WIDTH / max(sum(spins * j for spins, j in zip(_spins(name), js))
                 for name, sets in TYPICAL_J.items() for js in sets)
LINE_WIDTH = HALF_WIDTH_HZ * HZ


def couplings(name, choice=0):
    """[(equivalent spins, J as a share of the axis)] of a multiplet's name, as "dt" is a doublet of triplets, with
    the J set ``choice`` of ``TYPICAL_J[name]``."""
    spins = _spins(name)
    if name not in TYPICAL_J or any(len(js) != len(spins) for js in TYPICAL_J[name]):
        raise ValueError(f"no typical couplings for {name}")
    return [(n, j * HZ) for n, j in zip(spins, TYPICAL_J[name][choice])]


_MODES = [[couplings(name, k) for k in range(len(TYPICAL_J[name]))] for name in SEQUENCE]
_LENGTHS = [STEP * (len(sets[0]) + 2) for sets in _MODES]   # open one by one, hold, decouple
_STARTS = [0.0, *accumulate(_LENGTHS)][:-1]
CYCLE = sum(_LENGTHS)
PHRASE_STARTS = tuple(_STARTS[sum(len(phrase) for phrase in PHRASES[:k])] for k in range(len(PHRASES)))   # where each begins
# the moment shown when the drawing does not move: the ddq fully open
STILL = _STARTS[SEQUENCE.index("ddq")] + STEP * (len(_MODES[SEQUENCE.index("ddq")][0]) + .5)


def _ease(u):
    """Smooth step from 0 to 1."""
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _mode(t):
    """Which mode is drawn at time t, and the seconds since it began."""
    t %= CYCLE
    index = bisect_right(_STARTS, t) - 1
    return index, t - _STARTS[index]


def label(t):
    """The name of the multiplet drawn at time t."""
    return SEQUENCE[_mode(t)[0]]


def _choice(t, seed):
    """Which J set the mode at time t takes: the first with no seed (the still drawing, tests), else one drawn for
    this run (seed), this pass through the cycle and this mode, so a set holds while its mode plays."""
    index = _mode(t)[0]
    if seed is None:
        return 0
    return random.Random(f"{seed}:{int(t // CYCLE)}:{index}").randrange(len(_MODES[index]))


def _opened(count, since):
    """How far each of a mode's ``count`` groups of couplings is open (0 to 1), ``since`` seconds into it."""
    steps = since / STEP
    if steps < count:                                      # opening, one group of equal couplings at a time
        stage, within = divmod(steps, 1.0)
        return [1.0] * int(stage) + [_ease(within / .6)] + [0.0] * (count - int(stage) - 1)
    return [1 - _ease((steps - count - 1) / .6)] * count   # held open, then decoupled all together


class SpinSystem:
    """Protons as spins 1/2 with their shifts and scalar couplings, and the exact spectrum they give.

    ``offsets``: each spin's resonance in Hz from the signal's. ``pairs``: ``[(spin, spin, J in Hz, group)]``; the
    couplings of ``group`` 0, 1, ... are scaled by that group's share when the lines are asked for (the throbber opens
    them one after another), those of group None are always whole. The Hamiltonian, in Hz, is the sum of shift times Iz
    over the spins and of J times I.I over the pairs. It never mixes states of different total spin, so each block of
    equal total spin is diagonalized alone (35 states at most for seven protons), and a line joins two states that
    differ by one spin raised: its frequency their energy difference, its intensity the squared matrix element of
    the raising operator, scaled so that all lines together are the number of protons. Nothing is taken to first
    order: binomial multiplets are the limit of distant partners."""

    def __init__(self, offsets, pairs, groups):
        count = self.count = len(offsets)
        up = (np.arange(2 ** count)[:, None] >> np.arange(count)) & 1      # each product state: which spins are up
        z = up - .5
        self.blocks = [np.flatnonzero(up.sum(axis=1) == total) for total in range(count + 1)]
        self.fixed = np.diag(z @ np.asarray(offsets, float))
        self.opening = np.zeros((groups, 2 ** count, 2 ** count))
        for first, second, coupling, group in pairs:
            term = np.diag(z[:, first] * z[:, second])
            flip = np.flatnonzero(up[:, first] != up[:, second])           # the two spins exchange: half of I+I- + I-I+
            term[flip, flip ^ (1 << first | 1 << second)] = .5
            if group is None:
                self.fixed += coupling * term
            else:
                self.opening[group] += coupling * term
        self.raising = []                                                  # one spin raised: a block to the next
        for low, high in zip(self.blocks, self.blocks[1:]):
            place = {int(state): row for row, state in enumerate(high)}
            matrix = np.zeros((len(high), len(low)))
            for column, state in enumerate(low):
                for spin in range(count):
                    if not int(state) >> spin & 1:
                        matrix[place[int(state) | 1 << spin], column] = 1.
            self.raising.append(matrix)

    def lines(self, shares):
        """(Hz from the signal's shift, intensity) of every transition, as two arrays; one proton's lines sum to 1."""
        hamiltonian = self.fixed + np.tensordot(np.asarray(shares, float), self.opening, 1)
        levels = [np.linalg.eigh(hamiltonian[np.ix_(block, block)]) for block in self.blocks]
        frequencies, intensities = [], []
        for (low, low_states), (high, high_states), raising in zip(levels, levels[1:], self.raising):
            frequencies.append((high[:, None] - low[None, :]).ravel())
            intensities.append(((high_states.T @ raising @ low_states) ** 2).ravel())
        return np.concatenate(frequencies), np.concatenate(intensities) / 2 ** (self.count - 1)


@lru_cache(maxsize=None)
def spin_system(name, choice=0, field=FIELD_MHZ) -> SpinSystem:
    """The spin system of a multiplet's name with its J set ``choice``: the signal's protons, then each partner's."""
    protons, shift, partners, *among = SPIN_SYSTEMS[name][choice]
    offsets, parts, pairs = [0.] * protons, [], []
    for group, (spins, j, places) in enumerate(zip(_spins(name), TYPICAL_J[name][choice], partners, strict=True)):
        places = places if isinstance(places, tuple) else ((spins, places),)
        if sum(count for count, _ in places) != spins:
            raise ValueError(f"{name}, set {choice}: {spins} protons couple alike, {places} lists another number")
        for count, ppm in places:
            part = range(len(offsets), len(offsets) + count)
            offsets += [(ppm - shift) * field] * count
            pairs += [(own, other, j, group) for own in range(protons) for other in part]
            parts.append(part)
    pairs += [(own, other, j, None) for first, second, j in (among[0] if among else ()) for own in parts[first] for other in parts[second]]
    return SpinSystem(offsets, pairs, len(partners))


def _multiplet(x, t, choice=0):
    """Heights (0 to 1) along x (0 to 1) at time t, the mode drawn with its J set ``choice``."""
    index, since = _mode(t)
    frequencies, intensities = spin_system(SEQUENCE[index], choice).lines(_opened(len(_MODES[index][choice]), since))
    shown = (np.abs(frequencies) < .6 / HZ) & (intensities > 1e-9)        # a partner's own lines lie off the axis
    places, line = np.unique(np.round(frequencies[shown] / MERGE_HZ), return_inverse=True)
    heights = np.bincount(line, intensities[shown])
    # as on a spectrum: the higher frequency to the left
    values = (heights / (1 + ((x[:, None] - (.5 - places * MERGE_HZ * HZ)) / LINE_WIDTH) ** 2)).sum(axis=1)
    return values / values.max()                           # the tallest line always reaches the top


def line_count(name):
    """How many lines the multiplet has when fully open."""
    return prod(spins + 1 for spins, _ in couplings(name))


def _pen(colour, width):
    return QPen(QColor(COLORS[colour]), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)


_X = np.linspace(0, 1, 1201)    # 0.06 Hz a point: a 0.5 Hz line and a 1.2 Hz coupling drawn smoothly


def _path(x, y):
    """pyqtgraph's arrayToQPath, imported at the first frame, not with the window: pyqtgraph took 0.6-0.9 s of the
    app's start, and the start screen shows no throbber. The window's own imports of the pieces come
    first (``window.PIECES_IMPORTED``): a paint importing pyqtgraph while another thread did saw a half-made module
    ("partially initialized", cluster suite)."""
    from .window import PIECES_IMPORTED, PIECES_PATIENCE_S
    PIECES_IMPORTED.wait(PIECES_PATIENCE_S)
    from pyqtgraph.functions import arrayToQPath
    return arrayToQPath(x, y, connect="all")


class Canvas(QWidget):
    """The drawing. ``t`` is its time in seconds, ``fraction`` how far the analysis is (negative: unknown)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.t, self.fraction, self.seed = STILL, -1.0, None
        self.setMinimumSize(200, 128)
        # the name in 12 px semibold; on Windows Qt draws weight 600 as bold, so the semibold family is asked for
        self.name_font = QFont(self.font())
        self.name_font.setPixelSize(12)
        if sys.platform == "win32":
            self.name_font.setFamilies(list(SEMIBOLD_FAMILIES))
        else:
            self.name_font.setWeight(QFont.Weight.DemiBold)
        self.j_font = QFont(self.font())
        self.j_font.setPixelSize(12)

    def sizeHint(self):
        return QSize(340, 148)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right, top, floor = 12.0, self.width() - 12.0, 10.0, self.height() - 34.0   # the J line under it
        span, rise = right - left, floor - top
        # the axis with its ticks; the part in deep blue is how far the analysis is
        painter.setPen(_pen("grey_200", 1.5))
        painter.drawLine(QPointF(left, floor), QPointF(right, floor))
        for tick in range(11):
            x = left + span * tick / 10
            painter.drawLine(QPointF(x, floor), QPointF(x, floor + (5 if tick % 5 == 0 else 3)))
        if self.fraction >= 0:
            painter.setPen(_pen("brand_deep", 2.5))
            painter.drawLine(QPointF(left, floor), QPointF(left + span * min(1.0, self.fraction), floor))
        # the multiplet as an experimental section gives it, centered under the axis: "ddq, J = 15.3, 6.8, 1.6 Hz"
        # (the signal's abbreviation, then its J values, on one line); shown as far as the first
        # splitting is open, so a singlet never carries a name (it would read as a stutter)
        index, since = _mode(self.t)
        choice = _choice(self.t, self.seed)
        name = SEQUENCE[index]
        rest = ", J = " + ", ".join(f"{j:.1f}" for j in TYPICAL_J[name][choice]) + " Hz"
        name_width = QFontMetricsF(self.name_font).horizontalAdvance(name)
        x = left + (span - name_width - QFontMetricsF(self.j_font).horizontalAdvance(rest)) / 2
        painter.setOpacity(_opened(len(_MODES[index][choice]), since)[0])
        painter.setPen(QColor(COLORS["text_2"]))
        # on one baseline: the semibold family on Windows has its own ascent, and top-aligned text sat a pixel apart
        baseline = floor + 9 + max(QFontMetricsF(font).ascent() for font in (self.name_font, self.j_font))
        for font, words, at in ((self.name_font, name, x), (self.j_font, rest, x + name_width)):
            painter.setFont(font)
            painter.drawText(QPointF(at, baseline), words)
        painter.setOpacity(1.0)
        # From arrays in a few calls: a point at a time was about 480 calls into Qt a frame, each giving up the
        # interpreter lock, and a frame took up to 0.3 s while another thread ran Python
        heights = _multiplet(_X, self.t, choice)
        path = _path(left + span * _X, floor - 2 - rise * .96 * heights)
        # the spectrum in the logo's gradient, stopped at copper blue: cyan is too pale for a thin line on white
        ground = QLinearGradient(QPointF(left, 0), QPointF(right, 0))
        ground.setColorAt(0, QColor(COLORS["brand_deep"]))
        ground.setColorAt(1, QColor(COLORS["brand_blue"]))
        line = _pen("brand_deep", 2.0)
        line.setBrush(ground)
        painter.setPen(line)
        painter.drawPath(path)
        painter.end()


class Throbber(QWidget):
    """The drawing with the stage sentence and the time so far under it. It moves only while it is on screen."""

    def __init__(self, still=False, parent=None):
        super().__init__(parent)
        self.still = still
        self.canvas = Canvas()
        self.sentence = QLabel("Starting")
        self.sentence.setWordWrap(True)
        self.sentence.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.elapsed = QLabel()
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        set_role(self.elapsed, "caption")
        self.setAccessibleName("The analysis is running")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(GAP)
        layout.addWidget(self.canvas)
        layout.addWidget(self.sentence)
        layout.addWidget(self.elapsed)
        self._clock = QElapsedTimer()
        # A precise timer at a screen's 60 frames a second. Qt's ordinary (coarse) timer follows Windows' 15.6 ms
        # clock: asked for 33 ms it fired 21 times a second, 42 to 52 ms apart, on an idle computer, and the
        # drawing looked as if it stuttered; this one fires 62 times a second. A frame costs about 3 ms.
        self._frames = QTimer(self, interval=16, timeout=self._frame)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._seconds = QTimer(self, interval=1000, timeout=self._second)

    def show_stage(self, sentence, fraction=-1.0):
        """What the analysis is doing now (the runner's sentence) and how far it is.

        The axis never runs backwards: a stage that reports no fraction, or a smaller one (a second question to the
        consultation after the app's own comparison), leaves it where it was."""
        self.sentence.setText(sentence)
        self.canvas.fraction = max(self.canvas.fraction, fraction)
        self.canvas.update()

    def restart(self):
        """Count the time from now: a new analysis has started."""
        self._clock.start()
        self._new_run()
        self.canvas.fraction = -1.0
        self.show_stage("Starting")
        self._second()

    def _new_run(self):
        """Each run starts on a phrase drawn at random, and draws its J sets at random."""
        self._start, self._seed = random.choice(PHRASE_STARTS), random.getrandbits(32)

    def set_still(self, still):
        self.still = still
        self.canvas.t, self.canvas.seed = STILL, None
        self.canvas.update()
        self._frames.stop()
        if not still and self.isVisible():
            self._frames.start()

    def showEvent(self, event):
        if not self._clock.isValid():
            self._clock.start()
            self._new_run()
        self._seconds.start()
        self._second()
        self.set_still(self.still)
        super().showEvent(event)

    def hideEvent(self, event):
        # When the window is torn down at exit, Qt hides this widget after Python has already cleared its attributes
        for timer in (getattr(self, "_frames", None), getattr(self, "_seconds", None)):
            if timer is not None:
                timer.stop()
        super().hideEvent(event)

    def _frame(self):
        self.canvas.t, self.canvas.seed = self._start + self._clock.elapsed() / 1000, self._seed
        self.canvas.update()

    def _second(self):
        minutes, seconds = divmod(self._clock.elapsed() // 1000, 60)
        self.elapsed.setText(f"{minutes} min {seconds:02d} s" if minutes else f"{seconds} s")
