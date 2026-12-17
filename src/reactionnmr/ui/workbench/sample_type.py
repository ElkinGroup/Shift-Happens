"""What the chemist says the sample is, chosen before Analyze: a control beside "Automatically analyze".

The choice is the experiment's setting ``sample_type`` (``headless.SAMPLE_TYPES``); the next analysis applies it.
"""
from __future__ import annotations

from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QMenu, QToolButton

from ...headless import SAMPLE_TYPES, sample_type
from ..theme import set_role

TIP = "What the analyzed sample is as a whole (not a section of the timepoints). It sets which side products are listed and whether the main compound and its share are reported."
MEANING = {
    "crude": "The reaction's likely side products are listed and compared.",
    "pure": "The main compound and its share are reported. Side products wait as suggestions unless their mass was seen.",
    "fraction": "A column fraction, listed as a crude is. The main compound and its share are reported.",
    "isolation": "No side products of a reaction are listed or proposed: only the structures you add, and a scheme's own.",
}


class SampleTypeButton(QToolButton):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        set_role(self, "ghost")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolTip(TIP)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        group = QActionGroup(menu)
        self.choices = {}
        for key, label in SAMPLE_TYPES.items():
            action = menu.addAction(label.capitalize())
            action.setCheckable(True)
            action.setToolTip(MEANING[key])
            group.addAction(action)
            action.triggered.connect(lambda _checked=False, key=key: self.session.set_setting("sample_type", key))
            self.choices[key] = action
        self.setMenu(menu)
        session.changed.connect(self._changed)
        self.show_choice()

    def _changed(self, kind):
        if kind == "settings":
            self.show_choice()

    def show_choice(self):
        key = sample_type({"sample_type": self.session.setting("sample_type")})
        self.choices[key].setChecked(True)
        self.setText(f"Sample: {SAMPLE_TYPES[key]}")
        self.setToolTip(f"{TIP}\n\n{SAMPLE_TYPES[key].capitalize()}: {MEANING[key]}")
