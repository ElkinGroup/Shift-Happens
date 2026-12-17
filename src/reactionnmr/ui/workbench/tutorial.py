"""Interactive 1-minute guided tour of Shift Happens (non-modal, clickable beside the live workspace).

Walks a new chemist through:
1. Loading spectra, LC-MS runs, and ChemDraw schemes (Ctrl+V / Cmd+V or drop).
2. MestReNova-style 1D and 2D NMR viewer tools (wheel, zoom, pick, integrate, undo).
3. Interactive compound <-> peak matching.
4. Reaction scheme, relative molar ratios, and Overview / next experiments.
5. Pre-saved Full analysis report and printable PDF report, plus optional API key setup.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout

from ..theme import COLORS, CTRL, GAP, GAP_LARGE, GAP_SMALL, PAD, set_role

TOUR_SEEN_KEY = "tour_seen_0_3_16"


def tour_seen() -> bool:
    """Whether this user has already seen or skipped the guided tutorial."""
    from . import release
    return release._settings().value(TOUR_SEEN_KEY, False, type=bool)


def mark_tour_seen() -> None:
    """Record that this user has opened or skipped the guided tutorial."""
    from . import release
    release._settings().setValue(TOUR_SEEN_KEY, True)

STEPS = (
    {
        "title": "1. Load an experiment in seconds",
        "body": (f"Drop raw Bruker, Varian, Spinsolve, Mnova, JCAMP-DX, JEOL, or Agilent LC-MS folders into the box — "
                 f"and press {CTRL}+V straight from ChemDraw (or upload a notebook photo) for the reaction scheme. "
                 "Click Next to open a pre-analyzed Mitsunobu crude reaction."),
        "action": None,
    },
    {
        "title": "2. Inspect spectra just like MestReNova",
        "body": (f"Scroll wheel adjusts vertical scale (or 2D contour depth), {CTRL}+wheel or drag zooms, double-click "
                 f"shows the full spectrum, K picks peaks with Hz couplings, I integrates, and {CTRL}+Z undoes any step."),
        "action": ("Try photoredox NMR + LC-MS example", "open_photoredox"),
    },
    {
        "title": "3. Click any compound or peak to cross-highlight",
        "body": ("Click a structure card on the left to highlight its predicted and matched signals on the spectrum — "
                 "or click any peak on the spectrum to see which compound and atom owns it."),
        "action": None,
    },
    {
        "title": "4. Reaction scheme, ratios and Overview",
        "body": ("Overview shows what happened in the flask, the mass balance, relative molar ratios from ¹H integrals, "
                 "and which follow-up NMR experiment settles open questions. The Reaction scheme switch at the top right "
                 "opens the scheme, its conditions and your notes."),
        "action": None,
    },
    {
        "title": "5. Pre-saved Full analysis & 1-click PDF report",
        "body": ("Even without an API key, you can inspect the pre-saved Full analysis report on this example or preview "
                 "the printable PDF report. When you are ready for your own reactions, add any LLM API key on the start screen."),
        "action": ("Open Full analysis report", "open_report"),
    },
)


class GuidedTour(QFrame):
    """Non-modal guided tour bar anchored at the top of the Workbench window."""

    finished = Signal()

    def __init__(self, workbench, parent=None):
        super().__init__(parent or workbench)
        self.workbench = workbench
        self.index = 0
        set_role(self, "card")
        self.setObjectName("guided-tour")
        self.setStyleSheet(
            f"QFrame#guided-tour {{ background: {COLORS['bg']}; border: 2px solid {COLORS['brand_blue']}; "
            f"border-radius: 10px; }}"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        outer.setSpacing(GAP_SMALL)

        top = QHBoxLayout()
        top.setSpacing(GAP)
        self.badge = set_role(QLabel("GUIDED TOUR"), "caption")
        self.badge.setStyleSheet(f"color: {COLORS['brand_deep']}; font-weight: 700;")
        self.title = set_role(QLabel(), "cardTitle")
        self.counter = set_role(QLabel(), "muted")
        top.addWidget(self.badge)
        top.addWidget(self.title, 1)
        top.addWidget(self.counter)
        self.dismiss_button = set_role(QToolButton(), "tool")
        self.dismiss_button.setText("×")
        self.dismiss_button.setFixedSize(24, 24)
        self.dismiss_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_button.setToolTip("Skip tutorial")
        self.dismiss_button.setAccessibleName("Skip tutorial")
        self.dismiss_button.clicked.connect(self.stop)
        top.addWidget(self.dismiss_button)
        outer.addLayout(top)

        self.body = set_role(QLabel(), "muted")
        self.body.setWordWrap(True)
        outer.addWidget(self.body)

        buttons = QHBoxLayout()
        buttons.setSpacing(GAP)
        self.action_button = set_role(QPushButton(), "accent")
        self.action_button.clicked.connect(self._run_action)
        self.print_button = set_role(QPushButton("Preview Print report"), "ghost")
        self.print_button.clicked.connect(self._open_print)
        buttons.addWidget(self.action_button)
        buttons.addWidget(self.print_button)
        buttons.addStretch(1)
        self.back_button = set_role(QPushButton("Back"), "ghost")
        self.back_button.clicked.connect(self.prev_step)
        self.next_button = set_role(QPushButton("Next"), "primary")
        self.next_button.clicked.connect(self.next_step)
        self.skip_button = QPushButton("Skip tutorial")
        self.skip_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skip_button.clicked.connect(self.stop)
        self.close_button = self.skip_button
        for widget in (self.back_button, self.next_button, self.skip_button):
            buttons.addWidget(widget)
        outer.addLayout(buttons)
        self.hide()

    def start(self):
        mark_tour_seen()
        self.index = 0
        self.workbench.show_start()
        self._render()
        self.show()

    def stop(self):
        mark_tour_seen()
        self.hide()
        self.finished.emit()

    def prev_step(self):
        if self.index > 0:
            self.index -= 1
            if self.index == 0:
                self.workbench.show_start()
            self._render()

    def next_step(self):
        if self.index + 1 >= len(STEPS):
            self.stop()
            return
        self.index += 1
        self._apply_step()
        self._render()

    def _ensure_showcase(self):
        from ... import example
        path = example.example_path(name="mitsunobu")
        if self.workbench.session is None or self.workbench.session.path.resolve() != path.resolve():
            self.workbench.open_experiment(path)

    def _apply_step(self):
        if self.index == 1:
            self._ensure_showcase()
        elif self.index == 2:
            self._ensure_showcase()
            QTimer.singleShot(50, self, self._select_first_compound)
        elif self.index == 3:
            self._ensure_showcase()
            if self.workbench.bench is not None and "overview" in self.workbench.bench.docks:
                self.workbench.bench.show_panel("overview")
        elif self.index == 4:
            self._ensure_showcase()

    def _select_first_compound(self):
        session = self.workbench.session
        if session is None:
            return
        listed = [row for row in session.structures() if row.get("listed")]
        if listed:
            session.focus(listed[0]["id"])

    def _run_action(self):
        action = STEPS[self.index]["action"]
        if not action:
            return
        kind = action[1]
        if kind == "open_photoredox":
            from ... import example
            self.workbench.open_experiment(example.example_path(name="photoredox"))
        elif kind == "open_report":
            self._ensure_showcase()
            if self.workbench.bench is not None:
                self.workbench.bench.open_detailed()

    def _open_print(self):
        self._ensure_showcase()
        if self.workbench.bench is not None:
            self.workbench.bench.toggle_report()

    def _render(self):
        step = STEPS[self.index]
        self.title.setText(step["title"])
        self.body.setText(step["body"])
        self.counter.setText(f"{self.index + 1} of {len(STEPS)}")
        action = step["action"]
        self.action_button.setVisible(bool(action))
        if action:
            self.action_button.setText(action[0])
        self.print_button.setVisible(self.index == len(STEPS) - 1)
        self.back_button.setEnabled(self.index > 0)
        self.next_button.setText("Done" if self.index == len(STEPS) - 1 else "Next")
        self.close_button.setVisible(self.index < len(STEPS) - 1)
