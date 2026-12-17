"""The NMR viewer's phase tool, for a spectrum the app transformed from its FID.

A strip of controls under the viewer's tools: zero order, first order and a pivot, tried live on the trace, then
applied or dropped. The strip holds the spectrum's real and imaginary parts and does the arithmetic; the viewer
draws what ``preview`` returns and hands what ``applied`` carries to the session.

``processing.rephase`` turns the first order about the tallest signal. The chemist may want another pivot (a signal
that is already in phase), so the strip keeps "zero order at the pivot" and converts: the phase at a point is the
zero order at the pivot plus the first order times the distance from the pivot, which is the same line as another
zero order at the tallest signal with the same first order.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDoubleSpinBox, QLabel, QPushButton, QWidget

from ...processing import rephase
from ..theme import set_role
from .nmr_plot import WrapLayout


class PhaseStrip(QWidget):
    changed = Signal()                 # an angle or the pivot changed: the trace is to be drawn again
    applied = Signal(float, float)     # zero and first order in degrees, as ``processing.rephase`` takes them
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.real = self.imaginary = None
        self.tallest = self.pivot = 0      # places in the stored arrays
        row = WrapLayout(self)   # in a narrow viewer the strip takes a second row
        self.zero, self.first = QDoubleSpinBox(), QDoubleSpinBox()
        for box, limit, step, name, tip in (
                (self.zero, 180., 1., "Zero order", "Turns every signal by the same angle. Set it on the signal at the pivot first."),
                (self.first, 3600., 5., "First order", "Turns signals more the further they are from the pivot.")):
            box.setRange(-limit, limit)
            box.setSingleStep(step)
            box.setDecimals(1)
            box.setPrefix(f"{name}  ")   # its name inside the box: a row that wraps cannot part them
            box.setSuffix("°")
            box.setAccessibleName(name)
            box.setToolTip(tip)
            box.valueChanged.connect(self.changed)
            row.addWidget(box)
        self.zero.setWrapping(True)        # 180° and -180° are the same phase
        self.pivot_label = set_role(QLabel(""), "muted")
        row.addWidget(self.pivot_label)
        self.apply_button = set_role(QPushButton("Apply"), "primary")
        self.reset_button = set_role(QPushButton("Automatic phase"), "ghost")
        self.close_button = set_role(QPushButton("Close"), "ghost")
        self.apply_button.setToolTip("Keep this phase for the spectrum; everything that reads it follows.")
        self.reset_button.setToolTip("Back to the phase found when the FID was transformed.")
        self.close_button.setToolTip("Leave the spectrum as it was.")
        self.apply_button.clicked.connect(self._apply)
        self.reset_button.clicked.connect(self.reset)
        self.close_button.clicked.connect(self.closed)
        for button in (self.apply_button, self.reset_button, self.close_button):
            row.addWidget(button)
        self.hide()

    def start(self, real, imaginary, zero, first):
        """Take a spectrum's two parts as stored and the phase saved for it; the pivot starts on the tallest signal."""
        self.real, self.imaginary = np.asarray(real, dtype=float), np.asarray(imaginary, dtype=float)
        self.tallest = self.pivot = int(np.hypot(self.real, self.imaginary).argmax())
        self._set(zero, first)
        self.changed.emit()

    def _set(self, zero, first):
        for box, value in ((self.zero, (zero + 180.) % 360. - 180.), (self.first, first)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def stored(self):
        """(zero order, first order) for ``processing.rephase``, which counts the first order from the tallest signal."""
        first = self.first.value()
        return self.zero.value() + first * (self.tallest - self.pivot) / len(self.real), first

    def preview(self):
        """The real part with the phase as the controls stand, in the stored order."""
        return rephase(self.real, self.imaginary, *self.stored())

    def set_pivot(self, place):
        """Move the pivot to a place in the stored arrays; the trace stays as it is, the zero order is said anew."""
        zero, first = self.stored()
        self.pivot = int(np.clip(place, 0, len(self.real) - 1))
        self._set(zero + first * (self.pivot - self.tallest) / len(self.real), first)
        self.changed.emit()

    def reset(self):
        self.pivot = self.tallest
        self._set(0., 0.)
        self.changed.emit()

    def _apply(self):
        self.applied.emit(*self.stored())
