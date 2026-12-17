"""The consultation in the window: its setting for the start screen, the copy-and-paste dialogs, Spectrum from a
picture, Scheme from a picture and Ask about these signals.

The choice (API key, copy and paste, or none) is kept per user; the key itself only in the operating system's
credential store. ``mode`` and ``stored_key`` are what the runner of "Automatically analyze" asks.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
from html import escape
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QMimeData, QObject, QPoint, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ... import APP_NAME, ai_services, consult, scheme_picture, spectrum_picture
from ...adapters import credentials
from ..theme import COLORS, GAP, GAP_LARGE, PAD, Callout, set_role
from . import signal_links
from .nmr_plot import WrapLayout

SETTING = "consultation"
LIMIT = "consultation_monthly_limit"   # US dollars a month after which each call asks first; 0 for no limit
# The only two options are an API key or copy and paste
CHOICES = (("key", "API key"), ("paste", "Copy and paste"))
# Where a key is stored (the last entry of the route button's menu), for the sentences that send the chemist there;
# each ends it with where the button stands.
WHERE_KEY = f'"Key and what is sent…", in the menu of the {" / ".join(words for _route, words in CHOICES)} button'
KEYCHAIN = "Windows Credential Manager" if sys.platform == "win32" else "the macOS Keychain"
SENT = ("Sends the reaction scheme with its conditions and your notes, the listed structures with their names, pictures of the "
        "spectra and the peak tables of an analysis to the AI service, under your key. Spectra files and file paths stay on this computer.")
BY_HAND = ("After an analysis, Consult shows the question to copy into an LLM chat and reads the reply you "
           "paste back. The question holds the reaction scheme with its conditions and your notes, the listed structures with their "
           "names and the peak tables; pictures of the spectra go with it.")
# The route in words, for every place that names it: the folded setting and the control beside "Automatically analyze".
ROUTES = {"key": f"with {ai_services.LLM}", "paste": "by copy and paste"}

# Checked against platform.claude.com/docs/en/get-api-key, .../manage-claude/authentication (a key
# without a workspace needs a workspace id on every request), .../about-claude/api-credits-for-subscribers and the
# Help Center articles 9876003 (the API is billed apart from a Claude plan) and 8977456 (prepaid credits).
HOW_TO_GET_A_KEY = f"""\
<p><b>Important, not required.</b> With a key, “Quick analysis” also asks the LLM for compounds
that are not on your list. The app runs without one.</p>
<p><b>How to get a key</b>: an API key from your LLM provider (for example Anthropic or OpenAI; other services
are below). For an Anthropic key:</p>
<ol>
<li>Open <a href="https://platform.claude.com/">platform.claude.com</a> and sign in, or create an Anthropic Console
account. It is a separate account from a chat subscription.</li>
<li>Pay for use. The API is billed by use, apart from any chat subscription: on
<a href="https://platform.claude.com/settings/billing">Billing</a>, choose Buy credits. Max, Ultra and Team plans
include monthly API credits; claim them on claude.ai under Settings &gt; Billing &gt; API credits. Free, Pro and
Enterprise plans include none.</li>
<li>On <a href="https://platform.claude.com/settings/keys">API keys</a>, click Create key. Name it, choose an
expiration, set Linked account to yourself and select a workspace (the Default workspace will do). A key without a
workspace is refused here.</li>
<li>Copy the key. It starts with sk-ant- and the Console shows it only once.</li>
<li>Paste it into the field and press Save.</li>
</ol>
<p><b>A chat subscription does not pay for it by itself.</b> The key draws on the Console account's credits;
only Max, Ultra and Team plans add monthly API credits (step 2).</p>
<p><b>What a run costs</b> (Anthropic's default model: ${consult.PRICES[consult.QUICK_MODEL]['input']:g} per million tokens
sent, ${consult.PRICES[consult.QUICK_MODEL]['output']:g} per million received, checked
{consult.PRICES[consult.QUICK_MODEL]['checked']})</p>
<ul>
<li>One “Quick analysis”: a first question, and a second when something is left open. Typically about 40 cents
and 2 to 3 minutes a sample.</li>
<li>“Ask where this came from” for one structure: a few cents.</li>
</ul>
<p>Before each analysis the app shows its estimate for that experiment, adds up what this computer spent this month,
and can ask first above a monthly limit you set.</p>
<p>The key is kept in {KEYCHAIN} and nowhere else: not in an experiment, a log or a report.</p>
<p><b>Another AI service</b>: paste its key the same way. The key says which service it is for (MIT Parley, OpenAI,
Google Gemini, OpenRouter, xAI); for a key that does not, the app asks. The app then chooses each part's model from
the models the key may use: a frontier model for the Full analysis, and Claude Opus 5.5 or its equal for Quick
analysis and reading pictures. Under Models you can choose another model or effort for each. The app was measured
with Anthropic's models only; another model may find less.</p>
<ul>
<li><b>MIT Parley</b>, MIT's AI service: sign in at <a href="https://parley.mit.edu/">parley.mit.edu</a> with your MIT
account, open Parley API and copy your key under My Keys (it starts with sk-parley-v1-). Students start with $10 of
free credit, faculty and staff with $30.</li>
<li><b>OpenAI</b>: create a key at <a href="https://platform.openai.com/api-keys">platform.openai.com/api-keys</a>.</li>
<li><b>Google Gemini</b>: create a key at <a href="https://aistudio.google.com/apikey">aistudio.google.com/apikey</a>.</li>
<li><b>OpenRouter</b>: create a key at <a href="https://openrouter.ai/keys">openrouter.ai/keys</a>.</li>
<li><b>xAI</b>: create a key at <a href="https://console.x.ai/">console.x.ai</a>.</li>
</ul>
<p>The app knows the prices of the models it chooses; for any other model it says the cost is unknown.</p>"""


def _settings():
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


def stored_key() -> str | None:
    """The API key in the credential store, or None when there is none or the store cannot be read."""
    try:
        return credentials.get_credential(ai_services.key_name())   # the chosen service's own key
    except RuntimeError:
        return None


def chosen() -> str:
    """The route in the setting: "key" or "paste".

    Before any choice it is "paste" (copy and paste is on by default without a key), also with a key already
    stored: a stored key is used only after that route was chosen on this computer, and saving a key chooses it. So a
    key left in the credential store is not spent by a fresh settings folder, a trial or a script.
    """
    value = _settings().value(SETTING, "")
    return value if value in dict(CHOICES) else "paste"


def mode() -> str:
    """What an analysis does: "key" (a key is chosen and stored), else "paste" (the key route without a key asks by
    copy and paste until one is stored)."""
    return "key" if chosen() == "key" and stored_key() else "paste"


def choose(route: str) -> None:
    """Record the chemist's choice of route ("key" or "paste"), as the setting's own buttons do."""
    if route not in dict(CHOICES):
        raise ValueError(f"A route is one of: {', '.join(dict(CHOICES))}.")
    _settings().setValue(SETTING, route)


def route_line(route: str | None = None) -> str:
    """The route as one line: "Consultation: with the LLM", "Consultation: by copy and paste" or
    "Consultation: without"; of ``route``, or of what an analysis does now. With the key route chosen and no key
    stored, what it does now reads "Consultation: no key stored", since nothing is asked until one is."""
    if route is None and chosen() == "key" and not stored_key():
        return "Consultation: no key stored"
    route = route or mode()   # the key route names the model asked: "with gpt-5.5 (OpenAI)" on another service
    return f"Consultation: with {ai_services.name()}" if route == "key" else f"Consultation: {ROUTES[route]}"


def advice(store) -> dict:
    """``consult.advice(store)`` for a panel: the experiments the consultation proposes for the open experiment (each
    ``{experiment, setting, settles: [candidate ids], shows: {candidate id: phrase}}``), ``findings`` (its summary of
    what the measurements show, at most three sentences, "" when it gave none), ``scheme_differs``, and in
    ``why_none`` the one sentence to show when there are none, which here also knows when no key is stored."""
    heard = consult.advice(store)
    if not heard["experiments"] and chosen() == "key" and not stored_key():
        heard["why_none"] = "The consultation proposes the experiments, and no API key is stored for it."
    return heard


def proposals_line(store) -> str:
    """``consult.proposals_line`` with the route an analysis takes on this computer now."""
    return consult.proposals_line(store, "no key" if chosen() == "key" and not stored_key() else mode())


def limit() -> float:
    """The monthly limit in US dollars the chemist set, 0 when none."""
    try:
        return max(0., float(_settings().value(LIMIT, 0) or 0))
    except (TypeError, ValueError):
        return 0.


def set_limit(dollars: float) -> None:
    _settings().setValue(LIMIT, max(0., float(dollars)))


def over_limit() -> bool:
    """Whether this month's calls have cost at least the limit the chemist set."""
    return 0 < limit() <= consult.spent()["dollars"]


def confirm_spend(parent, cost: str = "") -> bool:
    """Whether a call may go: at once while under the monthly limit; above it, only when the chemist says yes.

    ``cost`` is the estimate of this call ("about 4–8 cents"). Call it on the window's thread, before the call.
    """
    if not over_limit():
        return True
    spent = consult.spent()
    asked = QMessageBox.question(
        parent, "Consultation over the monthly limit",
        f"{spent['words']}, which reaches the limit of ${limit():.2f} you set. Send this question anyway"
        + (f"? It costs {cost}." if cost else "?"),
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
    return asked == QMessageBox.StandardButton.Yes


def analysis_estimate(store) -> dict:
    """``consult.analysis_estimate`` of this experiment (it opens a connection of its own; see there)."""
    return consult.analysis_estimate(store.path)


def explain_estimate(store, candidate_id: str, smiles: str = "") -> dict:
    """What "Ask where this came from" would cost for one structure (``consult.estimate``)."""
    return consult.estimate(consult.explain_question(store, candidate_id, smiles), "explanation")


KIND_LABELS = {"detailed analysis": "full analysis"}   # ``consult.KINDS`` as stored in this computer's ledger -> the mode's name on screen


def spending_line() -> str:
    """"This month: 23 calls, $1.12 · 10 first looks, 9 second looks, 4 explanations"."""
    spent = consult.spent()
    def named(kind, calls):   # "2 first looks", "2 full analyses": a kind is said by the name its button has now, and stored as it was
        kind = KIND_LABELS.get(kind, kind)
        return f"{calls} {kind if calls == 1 else kind[:-2] + 'es' if kind.endswith('is') else kind + 's'}"

    parts = [named(kind, spent["by_kind"][kind]["calls"]) for kind in consult.KINDS if spent["by_kind"][kind]["calls"]]
    return spent["words"] + (" · " + ", ".join(parts) if parts else "")


class RouteOption(QFrame):
    """One route as a large card to click: its name and one line on what it does. Chosen, it wears the selected edge."""
    clicked = Signal()

    def __init__(self, title: str, line: str, parent=None):
        super().__init__(parent)
        set_role(self, "card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        layout.setSpacing(4)
        self.title = set_role(QLabel(title), "cardTitle")
        layout.addWidget(self.title)
        self.line = set_role(QLabel(line), "muted")
        self.line.setWordWrap(True)
        layout.addWidget(self.line)

    def set_chosen(self, chosen: bool):
        set_role(self, "card", selected="true" if chosen else "false")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit()
        else:
            super().keyPressEvent(event)


# What the two routes do, for the (i) of the folded switch: the cards' own sentences.
ROUTES_TEXT = (f"<p><b>Copy and paste</b><br>{BY_HAND}</p>"
               f"<p><b>API key</b><br>Quick analysis asks the LLM itself, under your key. {SENT}</p>")


PROVIDER_GUIDES = {
    "anthropic": ('1. <a href="https://platform.claude.com/settings/billing">Add $10 prepaid API credit ↗</a> '
                  '(chat plans do not fund API keys) · '
                  '2. <a href="https://platform.claude.com/settings/keys">Create API key ↗</a> (<code>sk-ant-…</code>)'),
    "openai": '<a href="https://platform.openai.com/api-keys">Create OpenAI API key ↗</a> (<code>sk-proj-…</code>, requires prepaid API billing)',
    "gemini": '<a href="https://aistudio.google.com/apikey">Get Google Gemini API key ↗</a> (<code>AIza…</code>, free or paid tier)',
    "openrouter": '<a href="https://openrouter.ai/keys">Create OpenRouter key ↗</a> (<code>sk-or-…</code>, works with Claude, GPT &amp; Gemini)',
    "parley": '<a href="https://parley.mit.edu/">Open MIT Parley ↗</a> → Parley API → My Keys (<code>sk-parley-v1-…</code>, $10–$30 free MIT credit)',
    "xai": '<a href="https://console.x.ai/">Create xAI API key ↗</a> (<code>xai-…</code>)',
    "custom": "Enter your OpenAI-compatible <code>/v1</code> URL above, then paste its key.",
}


class _VerifyRelay(QObject):
    finished = Signal(bool, str)


class ConsultSetting(QWidget):
    """The consultation's setting: the two routes, the key field and what leaves the machine.

    With ``folds`` (the start screen) it is a large card, "Set up the LLM", until the setup is complete on this
    computer: a route chosen, and for the API key route a key stored, so that an unfinished setup stays large and
    clear. There
    the routes are two option cards, and one sentence says what is missing. Once complete it folds to a two-way
    switch, "LLM [API key | Copy and paste] (i)", whose (i) says what each route does; with the key route, "Key and
    spending…" opens the card again, and Done folds it. Without ``folds`` it is always the full card, as a dialog
    shows it.
    """

    changed = Signal(str)   # the mode an analysis will use

    def __init__(self, parent: QWidget | None = None, folds: bool = False):
        super().__init__(parent)
        self._folds = folds
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        self.said = ""                   # the route in words ("Consultation: by copy and paste")
        self.line = QWidget()            # folded: the route as a two-way switch, centred
        closed = QHBoxLayout(self.line)
        closed.setContentsMargins(0, 0, 0, 0)
        closed.setSpacing(GAP)
        closed.addStretch(1)
        closed.addWidget(set_role(QLabel("LLM"), "muted"))
        switch = set_role(QFrame(), "note")
        segments = QHBoxLayout(switch)
        segments.setContentsMargins(2, 2, 2, 2)
        segments.setSpacing(2)
        self.segments = {}
        for name, label in CHOICES:
            button = set_role(QPushButton(label), "segment")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, name=name: self._picked(self.buttons[name]))
            segments.addWidget(button)
            self.segments[name] = button
        closed.addWidget(switch)
        self.explain = set_role(QToolButton(), "info")
        self.explain.setText("i")
        self.explain.setAccessibleName("What each route does")
        self.explain.setToolTip(ROUTES_TEXT)
        self.explain.setCursor(Qt.CursorShape.PointingHandCursor)
        self.explain.clicked.connect(self._show_routes)
        closed.addWidget(self.explain)
        self.key_link = set_role(QPushButton("Key and spending…"), "link")
        self.key_link.setStyleSheet("padding-left: 4px; padding-right: 4px;")
        self.key_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_link.clicked.connect(self.change)
        closed.addWidget(self.key_link)
        closed.addStretch(1)
        self.popover = None   # the (i)'s card, made on the first click
        outer.addWidget(self.line)
        self.card = QWidget()            # open: the heading, the routes and the key
        outer.addWidget(self.card)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.heading = set_role(QLabel("Set up the LLM" if folds else "Consult the LLM"), "sectionTitle")
        self.open_button = set_role(QPushButton("Done"), "accent")   # the card opened again from the switch
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.setToolTip("Fold the consultation's settings.")
        self.open_button.clicked.connect(lambda: self._fold(True))
        self.info = set_role(QToolButton(), "info")
        self.info.setText("i")
        self.info.setAccessibleName("Why a key matters and how to get one")
        self.info.setToolTip(HOW_TO_GET_A_KEY)
        self.info.setToolTipDuration(120000)
        self.info.setCursor(Qt.CursorShape.PointingHandCursor)
        self.info.clicked.connect(self.show_help)
        panel = set_role(QWidget(), "card")
        if folds:   # the heading inside the card, at its top left, with the sentence of what is missing under it
            self.heading.setStyleSheet("font-size: 16px;")
            heading = QHBoxLayout()
            heading.setSpacing(6)
            heading.addWidget(self.heading)
            heading.addWidget(self.info)
            heading.addStretch(1)
            heading.addWidget(self.open_button)
        else:
            layout.addLayout(self._centred(self.heading, self.open_button, self.info))
        layout.addWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(*((PAD + 4, PAD, PAD + 4, PAD + 4) if folds else (14, 12, 14, 12)))
        layout.setSpacing(GAP_LARGE if folds else 8)
        self.missing = self._sentence("")
        self.options = {}
        if folds:
            layout.addLayout(heading)
            layout.addWidget(self.missing)
            choices = QHBoxLayout()
            choices.setSpacing(GAP_LARGE)
            for name, title, line in (("key", "API key", "Analyses run here and ask the LLM themselves. Needs a key."),
                                      ("paste", "Copy and paste", "You paste questions into an LLM chat and the replies back.")):
                option = RouteOption(title, line)
                option.clicked.connect(lambda name=name: self._picked(self.buttons[name]))
                choices.addWidget(option, 1)
                self.options[name] = option
            layout.addLayout(choices)

        routes = QHBoxLayout()
        routes.setSpacing(16)
        self.routes = QButtonGroup(self)
        self.buttons = {}
        for name, label in CHOICES:
            self.buttons[name] = QRadioButton(label)
            self.routes.addButton(self.buttons[name])
            routes.addWidget(self.buttons[name])
            if folds:   # the option cards stand for them (hidden, never shown: unparented, a shown button is a window)
                self.buttons[name].hide()
        routes.addStretch(1)
        layout.addLayout(routes)

        self.pages = QStackedWidget()
        with_key = QWidget()
        key_layout = QVBoxLayout(with_key)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.setSpacing(6)
        # The key says its service (ai_services.service_for); the service is asked only of a key that does not say it,
        # and of a service at a typed address, so that for most keys pasting the key in the box is all there is to do
        self._asking = False
        self.service_row = QWidget()
        service = QHBoxLayout(self.service_row)
        service.setContentsMargins(0, 0, 0, 0)
        service.addWidget(set_role(QLabel("Service"), "muted"))
        self.service = QComboBox()
        for name, preset in ai_services.PRESETS.items():
            self.service.addItem(preset["name"], name)
        self.service.setAccessibleName("AI service")
        service.addWidget(self.service, 1)
        key_layout.addWidget(self.service_row)
        self.address = QLineEdit()
        self.address.setPlaceholderText("The service's address, as https://…/v1")
        self.address.setAccessibleName("Service address")
        key_layout.addWidget(self.address)
        self.measured = set_role(QLabel(ai_services.MEASURED + "; another model may find less."), "muted")
        key_layout.addWidget(self.measured)
        picked = ai_services.current()
        self.service.setCurrentIndex(list(ai_services.PRESETS).index(picked["provider"]))
        if picked["provider"] == "custom":
            self.address.setText(picked["base_url"])
        self.service.currentIndexChanged.connect(lambda _: self._service())
        self.address.editingFinished.connect(self._service)
        # Each role's model and effort: the app's choice from what the key may use, or the chemist's own
        self.models = QWidget()
        grid = QGridLayout(self.models)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(set_role(QLabel("Models"), "cardTitle"), 0, 0, 1, 3)
        self.role_model, self.role_effort = {}, {}
        for row, (role, (said, _measured)) in enumerate(ai_services.ROLES.items(), start=1):
            grid.addWidget(set_role(QLabel(said), "muted"), row, 0)
            self.role_model[role], self.role_effort[role] = QComboBox(), QComboBox()
            self.role_model[role].setAccessibleName(f"{said} model")
            self.role_effort[role].setAccessibleName(f"{said} effort")
            self.role_effort[role].addItem("The app's effort", "")
            for effort in ai_services.EFFORTS:
                self.role_effort[role].addItem(effort.capitalize(), effort)
            grid.addWidget(self.role_model[role], row, 1)
            grid.addWidget(self.role_effort[role], row, 2)
            for box in (self.role_model[role], self.role_effort[role]):
                box.activated.connect(lambda _index, role=role: self._own_model(role))
        self.no_frontier = Callout("", "warning")
        grid.addWidget(self.no_frontier, len(ai_services.ROLES) + 1, 0, 1, 3)
        key_layout.addWidget(self.models)
        self.provider_guide = set_role(QLabel(), "muted")
        self.provider_guide.setWordWrap(True)
        self.provider_guide.setOpenExternalLinks(True)
        key_layout.addWidget(self.provider_guide)
        row = QHBoxLayout()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setAccessibleName("API key")
        self.key.returnPressed.connect(self.save)
        self.paste_button = set_role(QPushButton("Paste"), "ghost")
        self.paste_button.setToolTip("Paste and clean an API key from the clipboard")
        self.paste_button.clicked.connect(self.paste_key)
        self.reveal = set_role(QToolButton(), "ghost")
        self.reveal.setCheckable(True)
        self.reveal.setText("Show")
        self.reveal.toggled.connect(self._reveal)
        self.save_button = set_role(QPushButton("Save"), "secondary")
        self.save_button.clicked.connect(self.save)
        self.test_button = set_role(QPushButton("Test key"), "ghost")
        self.test_button.setToolTip("Verify this key with a free ($0, 0-token) connection check")
        self.test_button.clicked.connect(self.test_key)
        self.remove_button = set_role(QPushButton("Remove"), "ghost")
        self.remove_button.clicked.connect(self.remove)
        for widget in (self.key, self.paste_button, self.reveal, self.save_button, self.test_button, self.remove_button):
            row.addWidget(widget, 1 if widget is self.key else 0)
        key_layout.addLayout(row)
        self._verify_relay = _VerifyRelay(self)
        self._verify_relay.finished.connect(self._verified)
        self.status = set_role(QLabel(), "muted")
        key_layout.addWidget(self.status)
        self.how = QLabel('<a href="help">How to get a key, and what a run costs</a>')   # the "i" alone was not found
        self.how.linkActivated.connect(lambda _: self.show_help())
        key_layout.addWidget(self.how)
        key_layout.addWidget(self._sentence(SENT))
        capped = QHBoxLayout()   # what this month's calls cost (by kind on hover), and the limit after which to ask
        self.spending = set_role(QLabel(""), "muted")
        capped.addWidget(self.spending, 1)
        capped.addWidget(set_role(QLabel("Ask first above"), "muted"))
        self.limit_box = QDoubleSpinBox()
        self.limit_box.setPrefix("$")
        self.limit_box.setRange(0, 1000)
        self.limit_box.setDecimals(2)
        self.limit_box.setSingleStep(1)
        self.limit_box.setSpecialValueText("no limit")
        self.limit_box.setAccessibleName("Monthly limit in US dollars")
        self.limit_box.setToolTip("Once this month's calls have cost this much, the app asks before each further call.")
        self.limit_box.setValue(limit())
        self.limit_box.valueChanged.connect(set_limit)
        capped.addWidget(self.limit_box)
        key_layout.addLayout(capped)
        key_layout.addStretch(1)
        self.pages.addWidget(with_key)
        self.by_hand = self._sentence(BY_HAND)
        self.pages.addWidget(self.by_hand)
        layout.addWidget(self.pages)
        layout.addStretch(1)
        self.setMinimumWidth(420)

        self.buttons[chosen()].setChecked(True)
        self.routes.buttonClicked.connect(self._picked)   # a click records the route, even on the one already shown
        self._show()
        self._fold(self._settled())

    def showEvent(self, event):
        """Each time the setting comes into view it shows the route as it is now: it may have been chosen elsewhere
        (the control beside "Automatically analyze"), and a card left open folds again."""
        super().showEvent(event)
        self._show()
        self._fold(self._settled())

    @staticmethod
    def _centred(*widgets):
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addStretch(1)
        for widget in widgets:
            row.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        return row

    def change(self):
        """Open the full card from the closed button."""
        self._fold(False)

    def _settled(self) -> bool:
        """Whether a route was chosen here and needs nothing more: any recorded choice, the key route only with a key."""
        recorded = _settings().value(SETTING, "")
        return self._folds and recorded in dict(CHOICES) and (recorded != "key" or bool(stored_key()))

    def _fold(self, folded: bool):
        """Show the switch or the open card: the card stays open while the setup is not complete."""
        settled = self._settled()
        folded = folded and settled
        self.said = route_line(chosen())
        self.line.setVisible(folded)
        self.card.setVisible(not folded)
        self.open_button.setVisible(self._folds and settled)
        recorded = _settings().value(SETTING, "")
        self.missing.setText("" if not self._folds or settled else
                             "Choose how the LLM is consulted after an analysis. Until you choose, analyses use copy and paste."
                             if recorded not in dict(CHOICES) else
                             "API key is chosen, but no key is stored yet. Paste your key below and save it, or choose "
                             "Copy and paste.")
        self.missing.setVisible(bool(self.missing.text()))
        for name, option in self.options.items():
            option.set_chosen(recorded == name)
        # On the start page the key's page shows only for the key route: the paste card says what that route does.
        self.pages.setVisible(not self._folds or recorded == "key")

    def _show_routes(self):
        """The (i) of the switch: what each route does, in a small card under it that closes on the next click."""
        if self.popover is None:
            self.popover = set_role(QFrame(self, Qt.WindowType.Popup), "popup")
            layout = QVBoxLayout(self.popover)
            layout.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
            text = QLabel(ROUTES_TEXT)
            text.setWordWrap(True)
            text.setFixedWidth(400)
            layout.addWidget(text)
            self.popover.adjustSize()
        corner = self.explain.mapToGlobal(QPoint(self.explain.width() // 2, self.explain.height() + GAP))
        self.popover.move(corner.x() - self.popover.width() // 2, corner.y())
        self.popover.show()

    @staticmethod
    def _sentence(text):
        label = set_role(QLabel(text), "muted")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        return label

    def _reveal(self, shown):
        self.key.setEchoMode(QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password)
        self.reveal.setText("Hide" if shown else "Show")

    def _picked(self, button, checked=True):
        if checked:
            route = next(name for name, item in self.buttons.items() if item is button)
            _settings().setValue(SETTING, route)
            self._show()
            self._fold(True)   # chosen: one line from now on
            self.changed.emit(mode())

    def _service(self):
        """Record the service and address as shown, and show what belongs to that service."""
        ai_services.choose(self.service.currentData(), self.address.text())
        self._show()
        self.changed.emit(mode())

    def _show(self, said=""):
        route, current_key = chosen(), stored_key()
        stored = bool(current_key)
        picked = ai_services.current()
        self.service_row.setVisible(self._asking or picked["provider"] == "custom")
        self.address.setVisible(picked["provider"] == "custom")
        self.measured.setVisible(stored and bool(ai_services.note(picked)))
        self.provider_guide.setText(PROVIDER_GUIDES.get(picked["provider"], ""))
        self.routes.blockSignals(True)   # the route can change without a click: before any choice it follows the key
        self.buttons[route].setChecked(True)
        self.routes.blockSignals(False)
        self.segments[route].setChecked(True)
        self.key_link.setVisible(route == "key")
        self.pages.setCurrentIndex([name for name, _ in CHOICES].index(route))
        self.key.setPlaceholderText(
            f"Stored ({ai_services.mask_key(current_key)}) — paste a key to replace it" if stored else
            "Paste your API key (Anthropic, OpenAI, Google Gemini, MIT Parley, OpenRouter, xAI or another)")
        self.test_button.setVisible(stored or bool(self.key.text().strip()))
        self.remove_button.setVisible(stored)
        self.status.setText(said or (f"A key is stored in {KEYCHAIN}." if stored else "No key is stored yet."))
        self._fill_models(stored)
        spent = consult.spent()
        self.spending.setText(spent["words"])
        self.spending.setToolTip(spending_line())

    def _fill_models(self, stored: bool):
        """Each role's model menu from what the key may use, the app's choice first, and the chemist's own choices
        shown; the frontier warning when the Full analysis has no frontier model."""
        self.models.setVisible(stored)
        if not stored:
            return
        picked, ids = ai_services.current(), ai_services.listed()
        for role, box in self.role_model.items():
            own, recommended = ai_services._own(role, "model"), ai_services.recommended(role, ids, picked)
            box.clear()
            box.addItem(f"The app's choice: {recommended}", "")
            for item in ids or ([own] if own else []):
                box.addItem(item, item)
            box.setCurrentIndex(max(0, box.findData(own)) if own else 0)
            effort = self.role_effort[role]
            effort.setCurrentIndex(max(0, effort.findData(ai_services._own(role, "effort"))))
        full = ai_services.pick("full", "", picked)
        self.no_frontier.setText(ai_services.NO_FRONTIER.format(model=full["model"]))
        self.no_frontier.setVisible(not full["frontier"])

    def _own_model(self, role: str):
        """The chemist chose a role's model or effort: kept, and the warning said again."""
        ai_services.set_own(role, self.role_model[role].currentData() or "", self.role_effort[role].currentData() or "")
        self._show()
        self.changed.emit(mode())

    def _detected(self, key: str) -> str | None:
        """The key's service, recorded and shown; None when the key does not say it and no service is shown to choose."""
        picked, service = ai_services.current(), ai_services.service_for(key)
        if service is None:
            if not self.service_row.isHidden():   # the chemist sees the services: the one shown is theirs
                return picked["provider"]
            self._asking = True
            self._show(ai_services.UNKNOWN_KEY)
            return None
        self._asking = False
        if service != picked["provider"]:
            ai_services.choose(service, "")
            self.service.blockSignals(True)
            self.service.setCurrentIndex(list(ai_services.PRESETS).index(service))
            self.service.blockSignals(False)
        return service

    def paste_key(self):
        """Paste an API key from the clipboard, strip quotes/Bearer/env prefixes, and detect the provider."""
        cleaned = ai_services.clean_key(QGuiApplication.clipboard().text() or "")
        if not cleaned:
            return self._show("The clipboard is empty. Copy your API key from your provider's page first.")
        self.key.setText(cleaned)
        if self._detected(cleaned):
            self._show(f"Pasted key ({ai_services.mask_key(cleaned)}) — click Save.")

    def test_key(self):
        """Verify the typed or stored API key with a $0 / 0-token GET /models request on a worker thread; the models
        it lists are kept, and each role's model is chosen from them."""
        key = ai_services.clean_key(self.key.text()) or (stored_key() or "")
        if not key:
            return self._show("Paste or save an API key first.")
        picked = ai_services.current()
        self.test_button.setEnabled(False)
        self.status.setText(f"Checking the key with {picked['name']}…")

        def work():
            ok, msg = ai_services.verify_key(key, picked)
            try:
                self._verify_relay.finished.emit(ok, msg)
            except RuntimeError:
                pass
        threading.Thread(target=work, name="verify api key", daemon=True).start()

    def _verified(self, ok: bool, msg: str):
        self.test_button.setEnabled(True)
        self._show(("✓ " if ok else "") + msg)

    def save(self):
        """Keep the typed key in the credential store; the field is emptied so the key is nowhere else. Its service is
        what the key says, and the models it may use are listed at once (``test_key``)."""
        key = ai_services.clean_key(self.key.text())
        if not key:
            return
        if key.startswith("sk-ant-admin"):
            return self._show("This is an Admin key. Create an API key on the API keys page instead.")
        if any(ch.isspace() for ch in key):
            return self._show("An API key has no spaces. Copy only the key itself and try again.")
        service = self._detected(key)
        if service is None:
            return
        try:
            credentials.set_credential(ai_services.key_name(), key)
        except RuntimeError as error:
            return self._show(str(error))
        _settings().setValue(SETTING, "key")   # saving a key is choosing this route
        self.key.clear()
        self.reveal.setChecked(False)
        now = ai_services.current()
        self._show(f"Key saved in {KEYCHAIN}, for {now['name']}." + ("" if now["base_url"] or service == "anthropic"
                                                                     else " Type the service's address above."))
        self._fold(bool(now["base_url"]) or service == "anthropic")   # a service at a typed address needs it first
        self.changed.emit(mode())
        self.list_models()

    def list_models(self):
        """List the models the stored key may use, off the window's thread (tests replace it: no network there)."""
        self.test_key()

    def remove(self):
        try:
            credentials.delete_credential(ai_services.key_name())
        except RuntimeError as error:
            return self._show(str(error))
        self._show("The key was removed.")
        self._fold(False)
        self.changed.emit(mode())

    def show_help(self):
        """The hover text in a window of its own, where its links open and its text can be copied."""
        dialog = QDialog(self)
        dialog.setWindowTitle("An API key for the consultation")
        layout = QVBoxLayout(dialog)
        text = QLabel(HOW_TO_GET_A_KEY)
        text.setWordWrap(True)
        text.setOpenExternalLinks(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        text.setMinimumWidth(460)
        layout.addWidget(text)
        close = set_role(QPushButton("Close"), "secondary")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        self.help = dialog
        dialog.show()


class PasteDialog(QDialog):
    """A question to copy, a box for the pasted reply, and one line saying what was read from it."""

    def __init__(self, session, title, asked, placeholder, parent: QWidget | None = None, kind: str = "first look"):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle(title)
        self.resize(720, 640)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        first = QHBoxLayout()
        self.step1_label = set_role(QLabel("1. Copy this question into an LLM chat."), "sectionTitle")
        first.addWidget(self.step1_label, 1)
        self.copy_button = set_role(QPushButton("Copy"), "secondary")
        self.copy_button.clicked.connect(self.copy)
        first.addWidget(self.copy_button)
        self.step1_row = first
        layout.addLayout(first)
        layout.addWidget(ConsultSetting._sentence("It holds the reaction scheme, the listed structures and the peak "
                                                  "tables. Nothing else leaves this computer."))
        self.question = QPlainTextEdit(asked)
        self.question.setReadOnly(True)
        layout.addWidget(self.question, 3)
        self.estimate = consult.estimate(asked, kind)
        self.cost = ConsultSetting._sentence(f"Sent through the API with a key instead, this question would cost "
                                             f"{self.estimate['words']}.")
        self.cost.setToolTip(self.estimate["basis"])
        layout.addWidget(self.cost)
        layout.addWidget(set_role(QLabel("2. Paste the reply here."), "sectionTitle"))
        self.reply = QPlainTextEdit()
        self.reply.setPlaceholderText(placeholder)
        layout.addWidget(self.reply, 2)
        last = QHBoxLayout()
        self.status = ConsultSetting._sentence("")
        last.addWidget(self.status, 1)
        close = set_role(QPushButton("Close"), "secondary")
        close.clicked.connect(self.reject)
        self.use_button = set_role(QPushButton("Use this reply"), "primary")
        self.use_button.clicked.connect(self.use)
        last.addWidget(close)
        last.addWidget(self.use_button)
        layout.addLayout(last)
        self.button_row = last

    def copy(self):
        QGuiApplication.clipboard().setText(self.question.toPlainText())
        self.status.setText("Copied.")

    def use(self):
        """Read the pasted reply; when something in it can be used, keep it and close."""
        if not self.reply.toPlainText().strip():
            return self.status.setText("Paste the reply first.")
        try:
            said = self.take(self.reply.toPlainText())
        except Exception:   # never a traceback in the window: one sentence, and the pasted text stays for another try
            logging.getLogger(__name__).exception("A pasted consultation reply could not be used")
            return self.status.setText("This reply could not be used, and nothing more was added. The pasted text is kept; "
                                       "you can correct it or paste another reply.")
        if said:
            return self.status.setText(said)
        self.accept()

    def reject(self):
        if getattr(self, "weighing", None) is not None:   # the check is on its way: closing would lose the reply
            return self.status.setText("Still checking the proposals against the spectra…")
        super().reject()

    def take(self, reply: str) -> str:
        """Keep what the reply holds; a sentence when nothing in it could be used, else ""."""
        raise NotImplementedError


class ConsultDialog(PasteDialog):
    """Consultation by copy and paste. Before the experiment was compared it asks the first question; after, the
    Quick analysis the key route makes: one question with the spectrum pictures, whose pasted reply is kept
    (``consult.quick_apply``). Where that reply asks for measurements (``consult.more_requests``) the app makes them
    on a worker thread and shows a second text for the same chat, whose reply is kept in its place."""

    suggested = Signal(list)   # ids of the structures added to the list

    PREPARING = "Preparing the sheet…"

    def __init__(self, session, parent: QWidget | None = None, predict=None):
        self.predict, self.weighing, self.outcome = predict, None, None   # ``predict``: CSP5 unless a test gives one
        self.first_reply, self.between = "", None   # the reply that asked for measurements; the thread making them
        self.listed, self.labels, self.runs, self.look = [], {}, [], None   # set once the question is built (``_prepared``)
        self.data, self._questions = None, []
        self.pictures: list[Path] = []
        self.picture_dir: Path | None = None
        super().__init__(session, "Consult by copy and paste", self.PREPARING, "", parent, "second look")
        self.copy_pictures_button = set_role(QPushButton("Copy pictures"), "secondary")
        self.copy_pictures_button.setToolTip("Copy all spectrum PNGs to the clipboard so Ctrl+V attaches them in your LLM chat")
        self.copy_pictures_button.clicked.connect(self.copy_pictures)
        self.copy_pictures_button.hide()
        self.open_pictures_button = set_role(QPushButton("Open pictures folder"), "ghost")
        self.open_pictures_button.setToolTip("Open the folder containing the spectrum PNGs for drag-and-drop")
        self.open_pictures_button.clicked.connect(self.open_pictures_folder)
        self.open_pictures_button.hide()
        self.step1_row.insertWidget(1, self.open_pictures_button)
        self.step1_row.insertWidget(1, self.copy_pictures_button)
        self.copy_button.setEnabled(False)
        self.use_button.setEnabled(False)
        self.status.setText("The app is preparing the spectrum pictures and question…")
        box, path = {}, session.store.path

        def prepare():
            from ...analysis import AnalysisController
            from ...store import Store
            try:
                with Store(path) as store:
                    data = consult.packet(store, unexplained=False)
                    look = 2 if any(item["word"] for item in data["listed"]) else 1
                    pdir = Path(store.path) / "consultation_pictures"
                    if look == 2:
                        prep = consult.quick_prepare(AnalysisController(store), data=data, picture_dir=pdir)
                        asked, data = prep["text"], prep["data"]
                        pics = [Path(img["path"]) for img in prep["images"] if img.get("path")]
                    else:
                        asked, pics = consult.question(data), []
                    box["asked"], box["data"], box["look"], box["pictures"], box["picture_dir"] = asked, data, look, pics, pdir
            except Exception:   # said in the window
                logging.getLogger(__name__).exception("The question for the consultation could not be prepared")
        self.preparing = threading.Thread(target=prepare, name="consultation question", daemon=True)
        self.box = box
        self.preparing.start()
        QTimer.singleShot(100, self._prepared)

    def _prepared(self):
        """The question, once the worker thread has built it: shown, priced and ready to copy."""
        if self.preparing.is_alive():
            return QTimer.singleShot(100, self._prepared)
        self.preparing = None
        if "asked" not in self.box:
            return self.status.setText("The question could not be prepared; close this and try again.")
        data, self.look, asked = self.box["data"], self.box["look"], self.box["asked"]
        self.pictures = list(self.box.get("pictures") or [])
        self.picture_dir = self.box.get("picture_dir")
        self.data, self._questions = data, [asked]
        self.listed = [item["smiles"] for item in data["listed"]]
        self.labels = {item["label"]: item["id"] for item in data["listed"]}
        self.runs = data["lcms"]   # what the reply's claimed LC-MS peaks are checked against
        self.question.setPlainText(asked)
        self.reply.setPlaceholderText('{"unit": "C2", "compounds": [ … ]}' if self.look == 2 else '{"structures": [ … ]}')
        if self.pictures:
            self.step1_label.setText(f"1. Paste the {len(self.pictures)} spectrum pictures and copy this question into an LLM chat.")
            self.copy_pictures_button.show()
            self.open_pictures_button.show()
        self.estimate = consult.estimate(asked, "second look" if self.look == 2 else "first look")
        self.cost.setText(f"Sent through the API with a key instead, this question would cost {self.estimate['words']}.")
        self.cost.setToolTip(self.estimate["basis"])
        self.copy_button.setEnabled(True)
        self.use_button.setEnabled(True)
        self.status.setText("")

    def copy_pictures(self):
        """Place all rendered spectrum PNGs on the clipboard as file URLs for 1-step Ctrl+V attachment."""
        if not self.pictures:
            return self.status.setText("No spectrum pictures were generated for this experiment.")
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in self.pictures])
        QGuiApplication.clipboard().setMimeData(mime)
        self.status.setText(f"Copied {len(self.pictures)} spectrum pictures — paste them (Ctrl+V) into your LLM chat, then click Copy.")

    def open_pictures_folder(self):
        """Open the folder holding the rendered spectrum PNGs in the system file manager."""
        if self.picture_dir and self.picture_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.picture_dir)))

    def _next(self):
        """The second question, once the app's measurements are back (a worker thread made them)."""
        if self.between.is_alive():
            return QTimer.singleShot(100, self._next)
        self.between = None
        self.use_button.setEnabled(True)
        if self.box.get("text"):
            self._questions.append(self.box["text"])
            self.question.setPlainText(self.box["text"])
            self.reply.clear()
            return self.status.setText("The app's measurements are above: copy them into the same chat and paste the reply.")
        self.status.setText("The measurements could not be made; click Use again to keep the reply as it is.")

    def _measure(self, reply):
        """Make the measurements a reply asked for on a worker thread (``consult.quick_second``), then show them."""
        box, path, data = {}, self.session.store.path, self.data

        def measure():
            from ...analysis import AnalysisController
            from ...store import Store
            try:
                with Store(path) as store:
                    box["text"] = consult.quick_second(AnalysisController(store), reply, data=data)
            except Exception:   # said in the window; the reply is kept
                logging.getLogger(__name__).exception("The measurements the reply asked for could not be made")
        self.box, self.between = box, threading.Thread(target=measure, name="quick analysis measurements", daemon=True)
        self.use_button.setEnabled(False)
        self.between.start()
        QTimer.singleShot(100, self._next)
        return "Making the measurements the reply asked for…"

    def take(self, reply):
        """Read the reply; the check of its structures against the spectra (``consult.weigh``: predictions take
        seconds) runs on a worker thread with its own connection, and the list changes when it is done."""
        if self.weighing is not None:
            return "Still checking the proposals against the spectra…"
        if self.look is None:
            return "The question is still being prepared; copy it once it is shown."
        if self.between is not None:
            return "The app is making the measurements asked for…"
        if self.look == 2:   # Quick analysis: kept as the key route keeps it (consult.quick_apply)
            if not consult.quick_table(reply) and not self.first_reply:
                return "Nothing in this reply could be used: it holds no complete compounds table."
            if not self.first_reply and consult.more_requests(reply):   # asked once: the app measures, then one more paste
                self.first_reply = reply
                return self._measure(reply)
            kept = consult.quick_apply(self.session.controller, reply, session=self.session,
                                       asked="\n\n".join(self._questions), data=self.data, first=self.first_reply)
            self.suggested.emit(kept["added"])
            return ""
        outcome = consult.pasted(reply, self.listed, self.labels, self.look, self.runs)
        if not (outcome["structures"] or outcome["experiments"] or outcome["scheme_differs"] or outcome.get("judged")):
            return outcome["message"] or "Nothing in this reply could be used."
        waiting, box, path = outcome["structures"], {}, self.session.store.path

        def weigh():
            from ...store import Store
            try:
                with Store(path) as store:
                    box["weighed"] = consult.weigh(store, waiting, self.predict)
            except Exception:   # never a lost reply: the structures are then listed unchecked
                logging.getLogger(__name__).exception("The proposals could not be checked against the spectra")
                box["weighed"] = {"kept": waiting, "dropped": [], "checked": False,
                                  "why": "The proposals could not be checked against the spectra."}

        self.outcome, self.weighing = outcome, threading.Thread(target=weigh, name="weigh proposals", daemon=True)
        self.box = box
        self.use_button.setEnabled(False)
        self.weighing.start()
        QTimer.singleShot(100, self._weighed)
        return "Checking the proposals against the spectra…"

    def _weighed(self):
        if self.weighing.is_alive():
            return QTimer.singleShot(100, self._weighed)
        self.weighing = None
        self.use_button.setEnabled(True)
        try:
            added = consult.suggest(self.session, self.outcome, self.question.toPlainText(), weighed=self.box["weighed"])
        except Exception:
            logging.getLogger(__name__).exception("A pasted consultation reply could not be used")
            return self.status.setText("This reply could not be used, and nothing more was added. The pasted text is kept.")
        self.suggested.emit(added)
        self.accept()



class ExplainDialog(PasteDialog):
    """"Ask where this came from" by copy and paste: how one listed structure could form."""

    explained = Signal(str)   # the candidate id whose account was kept (``consult.formations``)

    def __init__(self, session, candidate_id: str, parent: QWidget | None = None, smiles: str = ""):
        self.candidate_id, self.smiles = candidate_id, smiles   # ``smiles``: for a suggestion that is not listed yet
        super().__init__(session, "Ask where this came from", consult.explain_question(session.store, candidate_id, smiles),
                         '{"formation": { … }}', parent, "explanation")

    def take(self, reply):
        outcome = consult.pasted_formation(reply, self.candidate_id, self.smiles)
        if outcome["message"]:
            return outcome["message"]
        consult.keep_formation(self.session.controller, outcome, self.question.toPlainText())
        self.explained.emit(self.candidate_id)
        return ""


def picture_bytes(image: QImage) -> tuple[bytes, str]:
    """A picture as the API takes it: no larger than 1568 px on its long edge (the size the model reads at), as a PNG,
    or a JPEG when the PNG would pass the 5 MB limit."""
    if max(image.width(), image.height()) > 1568:
        image = image.scaled(1568, 1568, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    for kind, media in (("PNG", "image/png"), ("JPG", "image/jpeg")):
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, kind, 90)
        data = bytes(buffer.data())
        if len(data) <= spectrum_picture.MOST_BYTES:
            break
    return data, media


class PictureDialog(QDialog):
    """Spectrum from a picture: the chemist drops, pastes or chooses a screenshot or photo of a 1D spectrum;
    Claude Opus 5.5 reads its peaks (with a key), or the chemist asks a Claude chat with the picture attached and
    pastes the reply (by copy and paste); the same checks in ``spectrum_picture`` look at the reading, and "Add as a
    spectrum" adds it to the selected timepoint, named "... (read from a picture)". ``SchemePictureDialog`` is the
    same dialog for a notebook page; the class attributes are what differs."""

    added = Signal(str)   # the path of the spectrum file handed to ``Session.import_paths``
    READER = spectrum_picture
    TITLE, PICTURE_OF, READ_WORDS, ADD_WORDS = "Spectrum from a picture", "a spectrum", "Read the spectrum", "Add as a spectrum"
    WHAT = "a 1D ¹H, ¹³C, ¹⁹F or ³¹P spectrum"
    DOES = "The LLM reads its peaks"
    THEN = f"The app draws the peaks as a spectrum marked “{spectrum_picture.MARK}”."
    REPLY_FORM = '{"readable": true, … "peaks": [ … ]}'

    def __init__(self, session, parent: QWidget | None = None, client=None):
        super().__init__(parent)
        self.session, self._client, self.handle, self.outcome, self.picture = session, client, None, None, None
        self.by_hand = mode() == "paste"
        reader = self.READER
        self.setWindowTitle(self.TITLE)
        self.setAcceptDrops(True)
        self.resize(640, 560)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(ConsultSetting._sentence(
            f"Drop a screenshot or photo of {self.WHAT} here, paste one (Ctrl+V), or choose a file. "
            + ("Then open a new LLM chat, attach the same picture, paste the question below, and paste "
               "the reply here. " if self.by_hand else
               f"{self.DOES}; only the picture is sent to your LLM provider, under your key. ") + self.THEN))
        self.view = set_role(QLabel("No picture yet"), "muted")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumHeight(240)
        layout.addWidget(self.view, 1)
        row = QHBoxLayout()
        choose = set_role(QPushButton("Choose a picture…"), "secondary")
        choose.clicked.connect(self.choose)
        row.addWidget(choose)
        self.name = QLineEdit()
        if reader is spectrum_picture:   # a page's reaction is named in its review
            row.addWidget(QLabel("Name"))
            self.name.setPlaceholderText("optional, such as Crude, from the SI")
            row.addWidget(self.name, 1)
        else:
            row.addStretch(1)
        layout.addLayout(row)
        if self.by_hand:   # the question to ask with the picture, and the box for the reply
            ask = QHBoxLayout()
            heading = set_role(QLabel("The question, to paste with the picture"), "sectionTitle")
            ask.addWidget(heading, 1)
            copy = set_role(QPushButton("Copy"), "secondary")
            copy.clicked.connect(lambda: (QGuiApplication.clipboard().setText(reader.PASTE_QUESTION),
                                          self.status.setText("Copied.")))
            ask.addWidget(copy)
            layout.addLayout(ask)
            self.question = QPlainTextEdit(reader.PASTE_QUESTION)
            self.question.setReadOnly(True)
            self.question.setMaximumHeight(120)
            layout.addWidget(self.question)
            self.reply = QPlainTextEdit()
            self.reply.setPlaceholderText(f"Paste the reply here: {self.REPLY_FORM}")
            self.reply.setMaximumHeight(120)
            layout.addWidget(self.reply)
            self.asking = (heading, copy, self.question, self.reply)   # the question and the reply, done with once read
        else:
            cost = reader.estimate()
            self.cost = ConsultSetting._sentence(f"Reading one picture costs {cost['words']}.")
            self.cost.setToolTip(cost["basis"])
            layout.addWidget(self.cost)
            self.asking = (self.cost,)
        self.status = ConsultSetting._sentence("")
        layout.addWidget(self.status)
        last = QHBoxLayout()
        last.addStretch(1)
        close = set_role(QPushButton("Close"), "secondary")
        close.clicked.connect(self.reject)
        self.read_button = set_role(QPushButton("Use the reply" if self.by_hand else self.READ_WORDS), "primary")
        self.read_button.clicked.connect(self.read)
        self.add_button = set_role(QPushButton(self.ADD_WORDS), "primary")
        self.add_button.clicked.connect(self.add)
        for button in (close, self.read_button, self.add_button):
            last.addWidget(button)
        layout.addLayout(last)
        self._timer = QTimer(self, interval=200)
        self._timer.timeout.connect(self._poll)
        self._show()

    def _show(self):
        reading = bool(self.handle and not self.outcome)
        self.read_button.setEnabled(self.picture is not None and not reading)
        addable = bool(self.outcome and self.outcome["status"] == "answered")
        self.add_button.setVisible(addable)
        self.read_button.setVisible(not addable)
        if addable:
            self._answered(self.outcome)

    def _answered(self, outcome):
        """A reading that passed its checks, to show before it is added (the scheme's review)."""

    def take(self, image: QImage) -> bool:
        """Show a picture and hold it for reading; False when it is no picture."""
        if image.isNull():
            self.status.setText("That is not a picture the app can open (PNG, JPEG, GIF or WebP).")
            return False
        self.picture = picture_bytes(image)
        self.view.setPixmap(QPixmap.fromImage(image).scaled(max(self.view.width(), 320), max(self.view.height(), 240),
                                                            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self._unused()
        self.outcome, self.handle = None, None
        self.status.setText("")
        self._show()
        return True

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, f"A picture of {self.PICTURE_OF}", "", "Pictures (*.png *.jpg *.jpeg *.gif *.webp *.bmp)")
        if path:
            self.take(QImage(path))

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Paste):
            self.take(QGuiApplication.clipboard().image())
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasImage() or event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        data = event.mimeData()
        image = (QImage(data.imageData()) if data.hasImage() else
                 QImage(data.urls()[0].toLocalFile()) if data.hasUrls() else QImage())
        if self.take(image):
            event.acceptProposedAction()

    def read(self):
        if self.by_hand:   # the reply pasted from the chat, read as the key route reads its reply
            if self.picture is None:
                return self.status.setText("Add the picture first: it is kept with the spectrum.")
            if not self.reply.toPlainText().strip():
                return self.status.setText("Paste the reply first.")
            self.outcome = self.READER.pasted(self.reply.toPlainText())
            self.status.setText(" ".join([self.outcome["message"]] + (["Check it against the picture before you rely on it."]
                                                                     if self.outcome["status"] == "answered" else [])))
            return self._show()
        if self.picture is None or not confirm_spend(self, self.READER.estimate()["words"]):
            return
        try:
            self.handle = self.READER.begin(*self.picture, stored_key(), client=self._client)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.status.setText(f"Sent to {ai_services.name()}; reading {self.PICTURE_OF}…")
        self._timer.start()
        self._show()

    def _poll(self):
        if self.handle is None or not self.handle.ready():
            return
        self._timer.stop()
        self.outcome = self.handle.result()
        said = [self.outcome["message"]]
        if self.outcome["status"] == "answered":
            said.append("Check it against the picture before you rely on it.")
        else:   # a reading that is not added was billed all the same; one that is added is recorded by keep()
            consult._record_cost(self.outcome, self.READER.ASK, "picture")
        self.status.setText(" ".join(said))
        self._show()

    def add(self):
        suffix = ".png" if self.picture[1] == "image/png" else ".jpg"
        path = spectrum_picture.keep(self.session.store, self.outcome, self.picture[0], suffix, self.name.text().strip())
        self.session.import_paths([path])
        self.added.emit(str(path))
        self.accept()

    def _unused(self):
        """A reading that was answered and is dropped (the window closed, another picture taken) was billed all the
        same: it goes on the ledger here, as one that is added does in ``keep``."""
        if self.outcome and self.outcome["status"] == "answered":
            consult._record_cost(self.outcome, self.READER.ASK, "picture")

    def reject(self):
        if self.handle is not None:
            self.handle.cancel()
        self._unused()
        super().reject()


# ---- Scheme from a picture -------------------------------------------------------------------------------------
# The scheme on a photo or screenshot of a lab notebook page, read by the language model. Read as a spectrum is (``PictureDialog``), then reviewed: nothing
# is taken until the chemist has seen each compound and pressed "Use this scheme".

def structure_picture(smiles: str, size=(150, 90)) -> QPixmap:
    """A small drawing of a structure for the review, by RDKit; an empty picture for none."""
    from PySide6.QtGui import QPainter
    from PySide6.QtSvg import QSvgRenderer
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    picture = QPixmap(*size)
    picture.fill(Qt.GlobalColor.transparent)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return picture
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    painter = QPainter(picture)
    QSvgRenderer(drawer.GetDrawingText().encode()).render(painter)
    painter.end()
    return picture


class SchemePictureDialog(PictureDialog):
    """Scheme from a picture: a photo or screenshot of a lab notebook page, read by Claude Opus 5.5 (with a key) or in
    a Claude chat (by copy and paste) into the reaction's compounds, amounts and conditions, then reviewed here beside
    the picture. Each compound shows the structure the app would list, from RDKit's reading of the model's SMILES or
    from the app's name and CAS table, never one taken unchecked; a compound that could not be turned into a structure
    with confidence is flagged and waits for the chemist. Every field can be edited; a compound can be left out.
    "Use this scheme" emits ``chosen`` with the reaction as ``scheme.txt`` text (``scheme_picture.scheme_text``)."""

    chosen = Signal(str)
    READER = scheme_picture
    TITLE, PICTURE_OF, READ_WORDS, ADD_WORDS = "Scheme from a picture", "a notebook page", "Read the page", "Use this scheme"
    WHAT = "a lab notebook page with one reaction"
    DOES = "The LLM reads its compounds, amounts and conditions"
    THEN = "You check and correct what was read before anything is added."
    REPLY_FORM = '{"readable": true, … "compounds": [ … ], "conditions": { … }}'
    COLUMNS = ("Use", "Role", "Name as written", "Structure", "Check", "SMILES", "Amount", "Equiv.")
    USE, ROLE, NAME, DRAWING, CHECK, SMILES, AMOUNT, EQUIV = range(8)   # the columns, by place

    def __init__(self, session=None, parent: QWidget | None = None, client=None):
        super().__init__(session, parent, client)
        self.resize(1280, 700)
        self.compounds, self._reviewed, self._filling = [], None, False
        # the picture beside what was read: the review takes the room right of the picture once there is a reading
        beside = QHBoxLayout()
        self.layout().replaceWidget(self.view, holder := QWidget())
        holder.setLayout(beside)
        beside.setContentsMargins(0, 0, 0, 0)
        beside.addWidget(self.view, 2)
        self.layout().setStretchFactor(holder, 1)
        self.review = QWidget()
        column = QVBoxLayout(self.review)
        column.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(self.CHECK, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(self.CHECK, 230)
        self.table.setWordWrap(True)
        self.table.itemChanged.connect(self._edited)
        self.table.itemClicked.connect(self._confirmed)
        column.addWidget(self.table, 1)
        self.table.setIconSize(QSize(150, 90))
        form = QGridLayout()      # the reaction's name and its conditions, two to a line
        self.title = QLineEdit()
        form.addWidget(QLabel("Reaction"), 0, 0)
        form.addWidget(self.title, 0, 1, 1, 3)
        self.fields = {}
        for place, key in enumerate(scheme_picture.CONDITIONS):
            self.fields[key] = QLineEdit()
            form.addWidget(QLabel(key.capitalize()), 1 + place // 2, 2 * (place % 2))
            form.addWidget(self.fields[key], 1 + place // 2, 2 * (place % 2) + 1)
        column.addLayout(form)
        beside.addWidget(self.review, 5)
        self.review.hide()

    def _answered(self, outcome):
        if self._reviewed is outcome:
            return
        self._reviewed = outcome
        reading = outcome["reading"]
        self.title.setText(reading["title"])
        for key, field in self.fields.items():
            field.setText(reading["conditions"][key])
        self.compounds = [dict(compound) for compound in reading["compounds"]]
        self._filling = True
        self.table.setRowCount(len(self.compounds))
        for row, compound in enumerate(self.compounds):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            use.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, self.USE, use)
            role = QComboBox()
            role.addItems(scheme_picture.ROLES)
            role.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            role.setCurrentText(compound["role"])
            role.currentTextChanged.connect(lambda text, row=row: self.compounds[row].update(role=text))
            self.table.setCellWidget(row, 1, role)
            for place, key in ((self.NAME, "name"), (self.SMILES, "smiles"), (self.AMOUNT, "amount")):
                self.table.setItem(row, place, QTableWidgetItem(compound[key]))
            self.table.setItem(row, self.EQUIV, QTableWidgetItem("" if compound["equivalents"] is None else f"{compound['equivalents']:g}"))
            drawing = QTableWidgetItem()
            drawing.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, self.DRAWING, drawing)
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, self.CHECK, check)
            self._resolve(row, mine=False)
        self._filling = False
        self.table.resizeRowsToContents()
        for widget in self.asking:
            widget.hide()
        self.review.show()
        self._usable()

    def _resolve(self, row, mine):
        compound = self.compounds[row]
        found = scheme_picture.resolve(compound, mine=mine)
        compound.update(listed=found["smiles"], flagged=found["flagged"])
        self._filling, was = True, self._filling
        self.table.item(row, self.DRAWING).setData(Qt.ItemDataRole.DecorationRole, structure_picture(found["smiles"]))
        check = self.table.item(row, self.CHECK)
        confirm = found["flagged"] and found["smiles"]   # a structure to confirm against the page, or to correct
        check.setText(("Settle this: " if found["flagged"] else "") + found["said"] + (" Click here once it is right." if confirm else ""))
        check.setToolTip(found["said"])
        check.setForeground(QColor(COLORS["red"] if found["flagged"] else COLORS["text_2"]))
        self._filling = was

    def _confirmed(self, item):
        """A click on a flagged structure's check: the chemist has compared it with the page, and it is theirs."""
        if item.column() == self.CHECK and self.compounds[item.row()]["flagged"] and self.compounds[item.row()]["listed"]:
            self.compounds[item.row()]["smiles"] = self.compounds[item.row()]["listed"]
            self._resolve(item.row(), mine=True)
            self._usable()

    def _edited(self, item):
        """A field the chemist changed: a name or SMILES they wrote is theirs, checked again for being a structure."""
        if self._filling or not self.compounds:
            return
        row, place = item.row(), item.column()
        compound = self.compounds[row]
        if place == self.SMILES:        # a SMILES the chemist wrote: theirs
            compound["smiles"] = "".join(item.text().split())
            self._resolve(row, mine=True)
        elif place == self.NAME:      # a name the chemist wrote: looked up in the app's table, and its structure shown
            compound.update(name=" ".join(item.text().split()), smiles="")
            self._resolve(row, mine=False)
            self._filling = True
            self.table.item(row, self.SMILES).setText(compound["listed"])
            self._filling = False
        elif place == self.AMOUNT:
            compound["amount"] = " ".join(item.text().split())
        elif place == self.EQUIV:
            try:
                compound["equivalents"] = float(item.text()) if item.text().strip() else None
            except ValueError:
                compound["equivalents"] = None
                self.status.setText("Equivalents take a number, such as 1.2.")
        self._usable()

    def _used(self):
        return [compound for row, compound in enumerate(self.compounds)
                if self.table.item(row, self.USE).checkState() == Qt.CheckState.Checked]

    def _usable(self):
        """"Use this scheme" once every compound kept has a structure nobody has to settle."""
        used = self._used()
        open_ = [compound for compound in used if compound["flagged"] or not compound["listed"]]
        self.add_button.setEnabled(bool(used) and not open_)
        if open_:
            self.status.setText(f"{len(open_)} compound{'' if len(open_) == 1 else 's'} still to settle: write its SMILES, "
                                "name or CAS number, or untick Use to leave it out.")
        elif used:
            self.status.setText("Check each compound against the page, then Use this scheme.")

    def add(self):
        """The reviewed reaction, as scheme.txt text: only now does anything leave the dialog."""
        compounds = [dict(compound, smiles=compound["listed"]) for compound in self._used()]
        conditions = {key: " ".join(field.text().split()) for key, field in self.fields.items()}
        text = scheme_picture.scheme_text(" ".join(self.title.text().split()), compounds, conditions)
        consult._record_cost(self.outcome, scheme_picture.ASK, "picture")   # the key's reading on the ledger; a pasted one costs nothing here
        self.chosen.emit(text)
        self.accept()

    def reject(self):
        if self.outcome and self.outcome["status"] == "answered":   # read (and, with the key, paid for), not used
            consult._record_cost(self.outcome, scheme_picture.ASK, "picture")
        super().reject()


def keep_scheme_text(text: str, folder) -> Path:
    """Write a scheme read from a picture where the timepoint bar and the start screen take a ``scheme.txt``: in a
    folder of its own named "<reaction> (read from a picture)", which the bar takes without asking again
    (``timepoint_bar.take_paths``), since the chemist accepted it in the review."""
    title = next((line[5:].strip() for line in text.splitlines() if line.startswith("name:")), "") or "Notebook page"
    place = Path(folder) / f"{re.sub(r'[^A-Za-z0-9 ._-]+', ' ', title).strip()[:60] or 'Notebook page'} ({scheme_picture.MARK})"
    place.mkdir(parents=True, exist_ok=True)
    (place / "scheme.txt").write_text(text, encoding="utf-8")
    return place / "scheme.txt"


# ---- "Ask about these signals" ---------------------------------------------------------------------------------
# The viewers offer
# "Ask about this signal…" on a right-click and call ``ask_about``; one window per session
# gathers the signals, so several right-clicks make one question.

_ASKING = {}   # id(session) -> that session's open SignalsDialog

# The follow-up questions open in a pane of the main window with a tab per question. The pane can be opened, and a
# question asked in it, without a peak selected, and it lists some example questions (``EXAMPLES``). Every question,
# from a peak, a compound's card, a proposed experiment or the summary, comes to the workbench through this relay.
EXAMPLES = {
    "": ("Why is it this compound and not the other one?", "What does the largest unexplained peak belong to?",
         "Where did the rest of the starting material go?", "What is the weakest conclusion of this analysis?",
         "Which single experiment would settle what is still open?"),
    "compound": ("Why is it {name} and not another isomer?", "Which signals show that {name} is here?",
                 "How could {name} form under these conditions?", "Is the amount of {name} reliable?"),
    "experiment": ("What would this experiment show for each compound?", "Is there a quicker experiment that settles the same thing?",
                   "What settings matter most for this experiment?"),
    "summary": ("Why is the main product assigned this way?", "What is the weakest part of this summary?",
                "Does the mass balance close, and if not, where is the rest?"),
}


class _Relay(QObject):
    asked = Signal(object, object)     # the session and what the question is about ({kind, title, text, name}), or None
    opened = Signal(object, object)    # the session and a question's widget made elsewhere, for the workbench's pane


_RELAY = _Relay()


def relay() -> _Relay:
    """What the workbench listens to, to show every question about this experiment in its pane."""
    return _RELAY


def request_question(session, about: dict | None = None) -> None:
    """Ask the workbench of ``session`` for a new question: free (``about`` None), or about a compound, a proposed
    experiment or the summary (``{"kind", "title", "text", "name"?}``: ``text`` is sent with the question)."""
    _RELAY.asked.emit(session, about)


def asking(session) -> bool:
    """Whether the session has an "Ask about these signals" window or a chat open, which a right-click adds to."""
    from . import chat_view
    return id(session) in _ASKING or chat_view.current(session) is not None


def ask_about(session, experiment_id: str, signal: dict, parent: QWidget | None = None) -> "SignalsDialog":
    """Open "Ask about these signals" with this signal, or add it to the window already open. ``signal`` is what the
    viewers select: ``{ppm, ppm2, range?, range2?}`` for an NMR peak, region or cross-peak, ``{minutes, mz, start?,
    end?}`` for an LC-MS peak or stretch. With a key the signal goes to the chat shown last, or to a new one, to be
    sent with its next message; a single question already gathering signals still takes it."""
    from . import chat_view
    dialog = chat_view.current(session)
    if dialog is None and id(session) not in _ASKING and mode() == "key":
        dialog = chat_view.ChatTab(session, parent)
    if dialog is not None:
        dialog.add_signal(experiment_id, signal)
        dialog.show()
        return dialog
    dialog = _ASKING.get(id(session))
    if dialog is None:
        dialog = _ASKING[id(session)] = SignalsDialog(session, parent)
        dialog.finished.connect(lambda _code, key=id(session): _ASKING.pop(key, None))
    dialog.add_signal(experiment_id, signal)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def open_asked(session, record_id: str, parent: QWidget | None = None) -> "SignalsDialog":
    """Reopen a kept question about signals with its answer exactly as it was shown (``SignalsDialog.reopen``), in
    a window of its own: a right-click on a signal still starts a new question."""
    dialog = SignalsDialog(session, parent)
    dialog.reopen(session.store.list(consult.SIGNALS_KIND, id=record_id)[-1])
    _RELAY.opened.emit(session, dialog)   # the workbench takes it into its pane, before it is ever shown as a window
    if dialog.isWindow():
        dialog.show()
        dialog.raise_()
    return dialog


def _rich(html: str) -> QLabel:
    """A wrapped label of rich text that can be selected and copied: the answer's words."""
    label = QLabel(html)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction if "<a " in html
                                  else Qt.TextInteractionFlag.TextSelectableByMouse)   # a link in it can be clicked
    return label


class SignalsDialog(QDialog):
    """Ask about these signals: the chosen signals, an optional question, the cost, the route's controls (Ask with
    a key; copy the question and paste the reply; or the consultation setting when there is neither), and the
    answer for each signal with Keep on every structure it proposes. Each question and its answer are kept with
    the experiment (``consult.keep_signals``)."""

    kept = Signal(str)   # the id a kept structure was listed under

    def __init__(self, session, parent: QWidget | None = None, client=None, about: dict | None = None):
        super().__init__(parent)
        self.session, self._client, self.about = session, client, about
        self.chosen, self.handle, self.outcome, self.record_id, self.asked = [], None, None, None, None
        self.reopened = False   # a kept question shown again: its answer only, nothing to send
        self.prepared, self._building = None, None   # (text, signals, typed words, packet); (thread, box, then, signals, words)
        self.keep_buttons = {}   # SMILES -> its Keep buttons (a structure proposed for two signals has two)
        self.banked, self.numbered = {}, {}   # SMILES -> its candidate id in the bank; -> "name (number)"
        self.setWindowTitle("Ask about these signals")
        self.setModal(False)
        self.resize(720, 760)
        # Everything in one scroll area: in a low pane (the window's bottom band on a laptop) the question scrolls
        # instead of asking the window for 460 px more than the screen has (which cut off the
        # bottom and hid Use this reply under the taskbar).
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.body_scroll = QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self.body_scroll)
        body = QWidget()
        self.body_scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        layout.setSpacing(GAP)
        intro = set_role(QLabel("Right-click signals in the spectra or the LC-MS run to add them to the question."), "caption")
        intro.setWordWrap(True)
        intro.setToolTip("Ask the LLM anything about this experiment; for each signal added it says what "
                         "it likely is and how to confirm it.")
        layout.addWidget(intro)
        if about:   # what the question was asked from: said, and sent with it
            subject = Callout(f"About {about['title']}", "note")
            subject.setToolTip(about.get("text") or "")
            layout.addWidget(subject)
        self.listing = QListWidget()   # kept synced for accessibility/tests; visually rendered as chips_bar pills
        self.listing.hide()
        layout.addWidget(self.listing)
        self.chips_bar = QWidget()
        self.chips_layout = WrapLayout(self.chips_bar, gap=6)
        self.chips_bar.hide()
        layout.addWidget(self.chips_bar)
        self._pending_peak: tuple[str, dict] | None = None
        self.quick_add_chip = QPushButton()
        self.quick_add_chip.setObjectName("quick_add_chip")
        self.quick_add_chip.setStyleSheet(
            "QPushButton#quick_add_chip {"
            " background: transparent; color: #2563eb; border: 1px dashed #93c5fd; border-radius: 11px;"
            " padding: 2px 10px; font-size: 11px; }"
            "QPushButton#quick_add_chip:hover { background: #eff6ff; }"
        )
        self.quick_add_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.quick_add_chip.clicked.connect(self._attach_pending_peak)
        self.quick_add_chip.hide()
        self.session.peak_selected.connect(self._on_session_peak)
        # The question and what sends it, on one line: the field, the example questions, then Ask (with a key) or Copy
        # the question (by copy and paste).
        row = QHBoxLayout()
        row.setSpacing(GAP)
        self.remove_button = set_role(QPushButton("Remove signal"), "secondary")
        self.remove_button.clicked.connect(self.remove_signal)
        row.addWidget(self.remove_button)
        self.typed = QLineEdit()
        self.typed.setPlaceholderText("Ask the LLM about this experiment")
        self.typed.setMaxLength(consult.MOST_ASKED)
        self.typed.textChanged.connect(self._changed)
        self.typed.returnPressed.connect(lambda: (self.ask if mode() == "key" else self.copy)())
        row.addWidget(self.typed, 1)
        self.examples = set_role(QToolButton(), "secondary")   # example questions: one picked goes into the field
        self.examples.setText("Examples")
        self.examples.setToolTip("Example questions: pick one to put it in the field")
        self.examples.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        examples = QMenu(self.examples)
        name = (about or {}).get("name") or "this compound"
        for example in EXAMPLES[(about or {}).get("kind", "")]:
            words = example.format(name=name)
            examples.addAction(words, lambda words=words: self.typed_example(words))
        self.examples.setMenu(examples)
        row.addWidget(self.examples)
        self.copy_button = set_role(QPushButton("Copy the question"), "primary")
        self.copy_button.clicked.connect(self.copy)
        row.addWidget(self.copy_button)
        self.ask_button = set_role(QPushButton("Ask"), "primary")
        self.ask_button.clicked.connect(self.ask)
        row.addWidget(self.ask_button)
        self.typed.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)   # as high as the pills beside it
        layout.addLayout(row)
        self.cost = set_role(QLabel(""), "caption")
        self.cost.setWordWrap(True)
        layout.addWidget(self.cost)
        self.setting = ConsultSetting(self)   # shown only while there is no route to ask by
        self.setting.changed.connect(lambda _route: self._refresh())
        layout.addWidget(self.setting)
        # By copy and paste: the reply goes in its own box, read with the button beside it.
        self.paste_hint = set_role(QLabel("Paste the question into an LLM chat, then its reply here:"), "caption")
        self.paste_hint.setWordWrap(True)
        layout.addWidget(self.paste_hint)
        pasted = QHBoxLayout()
        pasted.setSpacing(GAP)
        self.reply = QPlainTextEdit()
        self.reply.setPlaceholderText("The LLM's reply")
        self.reply.setMaximumHeight(88)
        pasted.addWidget(self.reply, 1)
        self.use_button = set_role(QPushButton("Use this reply"), "primary")
        self.use_button.clicked.connect(self.use)
        pasted.addWidget(self.use_button, 0, Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(pasted)
        self.status = ConsultSetting._sentence("")
        layout.addWidget(self.status)
        self.rule = QFrame()   # the answer apart from the question
        self.rule.setFrameShape(QFrame.Shape.HLine)
        self.rule.setFrameShadow(QFrame.Shadow.Plain)
        layout.addWidget(self.rule)
        self.answer = QWidget()
        self.answer_layout = QVBoxLayout(self.answer)
        self.answer_layout.setContentsMargins(0, 0, 0, 0)
        self.answer_layout.setSpacing(GAP)
        layout.addWidget(self.answer, 1)
        last = QHBoxLayout()   # Close, only for the question in a window of its own: in the pane its tab closes it
        last.addStretch(1)
        self.close_button = set_role(QPushButton("Close"), "secondary")
        self.close_button.clicked.connect(self.reject)
        last.addWidget(self.close_button)
        outer.addLayout(last)
        outer.setContentsMargins(0, 0, 0, 0)
        self._timer = QTimer(self, interval=200)
        self._timer.timeout.connect(self._poll)
        self._refresh()

    def typed_example(self, words: str):
        if not self.reopened:
            self.typed.setText(words)
            self.typed.setFocus()

    # ---- the signals -----------------------------------------------------------------------------------------

    def add_signal(self, experiment_id: str, signal: dict) -> bool:
        """Add a chosen signal; False when it is there already or the question holds as many as it may."""
        place = {key: signal.get(key) for key in ("ppm", "ppm2", "range", "range2", "minutes", "mz", "start", "end")
                 if signal.get(key) is not None}
        if any(item["experiment_id"] == experiment_id and item["signal"] == place for item in self.chosen):
            return False
        if len(self.chosen) >= consult.MOST_SIGNALS:
            self.status.setText(f"One question asks about at most {consult.MOST_SIGNALS} signals.")
            return False
        self.chosen.append({"experiment_id": experiment_id, "signal": place})
        self.listing.addItem(f"Q{len(self.chosen)}  " + consult.signal_name(self.session.store, experiment_id, place))
        self._rebuild_chips()
        self._changed()
        return True

    def remove_at(self, row: int):
        if not (0 <= row < len(self.chosen)):
            return
        del self.chosen[row]
        self.listing.clear()
        for number, item in enumerate(self.chosen, 1):
            self.listing.addItem(f"Q{number}  " + consult.signal_name(self.session.store, item["experiment_id"], item["signal"]))
        self._rebuild_chips()
        self._changed()

    def remove_signal(self):
        row = self.listing.currentRow()
        if row < 0 and self.listing.count():
            row = self.listing.count() - 1
        self.remove_at(row)

    def _on_session_peak(self, experiment_id: str, peak: dict):
        if self.reopened or not experiment_id or not peak:
            self._pending_peak = None
            self._rebuild_chips()
            return
        place = {key: peak.get(key) for key in ("ppm", "ppm2", "range", "range2", "minutes", "mz", "start", "end")
                 if peak.get(key) is not None}
        if not place or any(item["experiment_id"] == experiment_id and item["signal"] == place for item in self.chosen):
            self._pending_peak = None
        else:
            self._pending_peak = (experiment_id, place)
        self._rebuild_chips()

    def _attach_pending_peak(self):
        if self._pending_peak:
            exp_id, place = self._pending_peak
            self._pending_peak = None
            self.add_signal(exp_id, place)

    def _rebuild_chips(self):
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.quick_add_chip:
                widget.deleteLater()
        self.chips: list[QFrame] = []
        for idx, item in enumerate(self.chosen):
            name = consult.signal_name(self.session.store, item["experiment_id"], item["signal"])
            chip = QFrame()
            chip.setObjectName("signal_chip")
            chip.setStyleSheet(
                "QFrame#signal_chip { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 11px; }"
            )
            row = QHBoxLayout(chip)
            row.setContentsMargins(8, 2, 4, 2)
            row.setSpacing(4)
            jump_btn = QPushButton(f"Q{idx + 1} · {name}")
            jump_btn.setFlat(True)
            jump_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            jump_btn.setStyleSheet("QPushButton { border: none; color: #1e40af; font-size: 11px; padding: 0; }")
            jump_btn.setToolTip("Jump to this signal in the spectrum.")
            jump_btn.clicked.connect(lambda _=False, e=item["experiment_id"], s=item["signal"]: self.session.jump_to_signal(e, s))
            row.addWidget(jump_btn)
            if not self.reopened:
                close_btn = QPushButton("×")
                close_btn.setFlat(True)
                close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                close_btn.setFixedSize(16, 16)
                close_btn.setStyleSheet("QPushButton { border: none; color: #64748b; font-size: 12px; font-weight: bold; padding: 0; }"
                                        "QPushButton:hover { color: #dc2626; }")
                close_btn.setToolTip("Remove this signal from the question.")
                close_btn.clicked.connect(lambda _=False, i=idx: self.remove_at(i))
                row.addWidget(close_btn)
            self.chips.append(chip)
            self.chips_layout.addWidget(chip)
        if self._pending_peak and not self.reopened and len(self.chosen) < consult.MOST_SIGNALS:
            exp_id, place = self._pending_peak
            self.quick_add_chip.setText("+ Add " + consult.signal_name(self.session.store, exp_id, place))
            self.quick_add_chip.show()
            self.chips_layout.addWidget(self.quick_add_chip)
        else:
            self.quick_add_chip.hide()
        self.chips_bar.setVisible(bool(self.chosen) or self.quick_add_chip.isVisible())
        self.chips_bar.updateGeometry()

    # ---- the question ----------------------------------------------------------------------------------------
    # The question is built only when the chemist asks or copies, once, on a worker thread with a connection of its
    # own: building the packet took up to 29 s on a real experiment with 2D maps, and the
    # window must not stall while signals are gathered. Ask then shows the cost; a second press sends.

    def _changed(self):
        """The signals or the typed question changed: a question prepared before is no longer this one."""
        self.prepared = None
        self._refresh()

    def _refresh(self):
        """Show the route's controls and, once a question is prepared, what sending it costs."""
        rows = min(max(self.listing.count(), 1), 4)
        self.listing.setFixedHeight(rows * max(self.listing.sizeHintForRow(0), 18) + 2 * self.listing.frameWidth() + 4)
        if self.reopened:
            for widget in (self.setting, self.cost, self.copy_button, self.paste_hint, self.reply, self.use_button,
                           self.ask_button, self.remove_button, self.examples):
                widget.setVisible(False)
            self.rule.setVisible(self.answer_layout.count() > 0)
            return
        route = mode()
        busy = bool(self._building or (self.handle and self.outcome is None))
        askable = bool(self.chosen or self.typed.text().strip())   # a signal, or the chemist's own words
        self.listing.setVisible(False)
        self.remove_button.setVisible(bool(self.chosen))
        self.examples.setVisible(self.outcome is None)
        self.rule.setVisible(self.answer_layout.count() > 0)
        self.setting.setVisible(route != chosen())   # the key route with no key stored: where the key goes
        for widget in (self.copy_button, self.paste_hint, self.reply, self.use_button):
            widget.setVisible(route == "paste")
        self.ask_button.setVisible(route != "paste")
        self.ask_button.setEnabled(route == "key" and askable and not busy)
        self.copy_button.setEnabled(askable and not busy)
        estimate = consult.estimate(self.prepared[0], "signal question") if self.prepared else None
        self.ask_button.setText(f"Send, {estimate['words']}" if estimate and route == "key" else "Ask")
        if route != chosen():
            self.cost.setText("No API key is stored: store one above to send the question, or copy it.")
        elif not askable:   # the line above the field already says how to add signals
            self.cost.setText("")
        elif estimate:
            self.cost.setText(f"Sending this question costs {estimate['words']}." if route == "key" else
                              f"Sent through the API with a key instead, this question would cost {estimate['words']}.")
        else:
            self.cost.setText("Ask shows what the question costs before anything is sent." if route == "key" else "")
        self.cost.setToolTip(estimate["basis"] if estimate else "")
        self.cost.setVisible(bool(self.cost.text()))

    def _prepare(self, then):
        """Build the question for the signals and words as they are now, then call ``then``."""
        from ...store import Store

        chosen_now, typed, folder, box = list(self.chosen), self.typed.text(), self.session.store.path, {}
        about = (self.about or {}).get("text") or ""

        def build():
            try:
                with Store(folder) as store:
                    box["built"] = consult.signals_question(store, chosen_now, typed, about)
            except Exception as error:   # said in one sentence by _poll
                box["error"] = error

        self._building = (threading.Thread(target=build, name="signal question", daemon=True), box, then, chosen_now, typed)
        self._building[0].start()
        self.status.setText("Preparing the question…")
        self._timer.start()
        self._refresh()

    def _prepared(self, box, then, chosen_now, typed):
        if "error" in box:
            logging.getLogger(__name__).error("A question about signals could not be built", exc_info=box["error"])
            self.status.setText("The question could not be prepared from this experiment.")
            return
        text, data = box["built"]
        self.prepared = (text, chosen_now, typed, data)
        self.status.setText("")
        then()

    def copy(self):
        if self.prepared is None:
            return self._prepare(self.copy)
        QGuiApplication.clipboard().setText(self.prepared[0])
        self.asked = self.prepared
        self.status.setText("Copied.")
        self._refresh()

    def ask(self):
        """The first press prepares the question and shows its cost; the next sends it."""
        if not (self.chosen or self.typed.text().strip()) or mode() != "key":
            return
        if self.prepared is None:
            return self._prepare(self._refresh)
        text, chosen_now, typed, data = self.prepared
        if not confirm_spend(self, consult.estimate(text, "signal question")["words"]):
            return
        self.handle = consult.ask_signals(self.session.controller, chosen_now, typed, stored_key(), client=self._client,
                                          built=(text, data))
        self.asked, self.outcome, self.prepared = (text, chosen_now, typed, data), None, None
        self.status.setText(f"Sent to {ai_services.name()}; waiting for the answer…")
        self._timer.start()
        self._refresh()

    def _poll(self):
        if self._building:
            thread, box, then, chosen_now, typed = self._building
            if thread.is_alive():
                return
            self._building = None
            if self.handle is None or self.outcome is not None:
                self._timer.stop()
            self._prepared(box, then, chosen_now, typed)
            self._refresh()
            return
        if self.handle is None or not self.handle.ready():
            return
        self._timer.stop()
        self.outcome = self.handle.result()
        if self.outcome["status"] != "cancelled":
            text, chosen_now, typed, data = self.asked
            self.record_id = consult.keep_signals(self.session.controller, self.outcome, text, chosen_now, typed, data["listed"], "key")
            self.banked = consult.bank_signal_structures(self.session, self.record_id)
            self.session.changed.emit("questions")
        self.status.setText(self.outcome["message"])
        self._refresh()
        self._show_answer()

    def use(self):
        """Read a pasted reply to the question last copied; keep it with the experiment when anything could be read."""
        if not self.reply.toPlainText().strip():
            return self.status.setText("Paste the reply first.")
        if self.asked is None:
            return self.status.setText("Copy the question first, so that the reply can be read against it.")
        text, chosen_now, typed, data = self.asked
        try:
            outcome = consult.pasted_signals(self.reply.toPlainText(), chosen_now, [item["smiles"] for item in data["listed"]],
                                             {item["label"]: item["id"] for item in data["listed"]}, data["lcms"])
            if not (outcome["structures"] or outcome["answer"] or any(item["likely"] for item in outcome["signals"])):
                return self.status.setText("Nothing could be read from this reply. The pasted text is kept; you can "
                                           "correct it or paste another reply.")
            self.record_id = consult.keep_signals(self.session.controller, outcome, text, chosen_now, typed, data["listed"], "paste")
            self.banked = consult.bank_signal_structures(self.session, self.record_id)
            self.session.changed.emit("questions")
        except Exception:   # never a traceback in the window: one sentence, and the pasted text stays for another try
            logging.getLogger(__name__).exception("A pasted reply about signals could not be used")
            return self.status.setText("This reply could not be used. The pasted text is kept; you can correct it or "
                                       "paste another reply.")
        self.outcome = outcome
        self.status.setText(outcome["message"])
        self._show_answer()

    def reopen(self, record: dict):
        """Show a kept question (``consult.keep_signals``) as its answer was shown: its signals, the chemist's words,
        the answer for each signal with Keep on every structure (Kept on those kept since), and when it was asked;
        stale when the spectra or the listed structures changed since. Nothing can be sent from it."""
        self.reopened, self.record_id, self.outcome, self.banked = True, record["id"], record, dict(record.get("banked") or {})
        self.chosen = [{"experiment_id": item.get("experiment_id") or "", "signal": dict(item["signal"])} for item in record.get("chosen") or []]
        self.asked = (record.get("question") or "", self.chosen, record.get("asked") or "", {"listed": record.get("listed") or []})
        for number, item in enumerate(self.chosen, 1):
            self.listing.addItem(f"Q{number}  " + consult.signal_name(self.session.store, item["experiment_id"], item["signal"]))
        self.typed.setText(record.get("asked") or "")
        self.typed.setReadOnly(True)
        self.setWindowTitle("Question asked about signals")
        stale = next((item["stale"] for item in self.session.questions_asked() if item["id"] == record["id"]), False)
        self.status.setText(f"Asked {(record.get('created_at') or '')[:16].replace('T', ' ')}"
                            + (" by copy and paste" if record.get("route") == "paste" else f" of {ai_services.LLM}" if record.get("route") else "")
                            + (". The spectra or the listed structures have changed since: this answer is from before." if stale else ".")
                            + (f" {record['message']}" if record.get("message") else ""))
        self._refresh()
        self._show_answer()
        kept = {row["id"] for row in self.session.structures() if row["kept"]}   # in the bank since it was read: kept, or not yet
        for identifier, item in (record.get("by_candidate") or {}).items():
            for button in self.keep_buttons.get(item.get("smiles"), []) if identifier in kept else ():
                button.setText("Kept")
                button.setEnabled(False)

    # ---- the answer ------------------------------------------------------------------------------------------

    def _show_answer(self):
        while self.answer_layout.count():
            widget = self.answer_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        self.keep_buttons = {}
        outcome = self.outcome or {}
        _, chosen_now, _, _ = self.asked
        names = {item["label"]: item["name"] for item in self._listed_names()}
        numbers = {row["id"]: row["number"] for row in self.session.structures()}
        # each proposed structure as the bank numbers it: its number in parentheses after its name
        self.numbered = {item["smiles"]: f"{item['name']} ({numbers[identifier]})" for item in [*(outcome.get("structures") or []), *(outcome.get("alternatives") or [])]
                         for identifier in [self.banked.get(item["smiles"])] if identifier in numbers}
        said_new = {item["name"]: numbers[self.banked[item["smiles"]]] for item in [*(outcome.get("structures") or []), *(outcome.get("alternatives") or [])]
                    if self.banked.get(item["smiles"]) in numbers}

        def told(text):
            linked, _ = signal_links.linkify_signals(consult.numbered(text, said_new))
            return linked

        def _on_jump(link: str):
            data = signal_links.decode_jump(link)
            if not data:
                return
            exp_id, peak = signal_links.resolve_experiment(self.session, data["kind"], data["pos"], experiment_id=data.get("exp"))
            if exp_id:
                self.session.jump_to_signal(exp_id, peak)

        def _rich_jump(html_text: str):
            label = _rich(html_text)
            label.linkActivated.connect(_on_jump)
            signal_links.install_preview(label, self.session)
            return label

        if outcome.get("answer"):
            self.answer_layout.addWidget(_rich_jump(f"<b>Answer.</b> {told(outcome['answer'])}"))
        if outcome.get("scheme_differs"):
            self.answer_layout.addWidget(_rich_jump(f"<b>The scheme.</b> {told(outcome['scheme_differs'])}"))
        structures = {item["smiles"]: item for item in outcome.get("structures") or []}
        alternatives = {item["smiles"]: item for item in outcome.get("alternatives") or [] if item["smiles"] not in structures}
        ids = {item["label"]: item["id"] for item in self.asked[3]["listed"]}
        placed = set()
        for item, asked in zip(outcome.get("signals") or [], chosen_now):
            heading = f"{item['signal']} · {consult.signal_name(self.session.store, asked['experiment_id'], asked['signal'])}"
            head_label = set_role(QLabel(f'{escape(heading)} <a href="jump" style="{signal_links.DEFAULT_LINK_STYLE}">↗</a>'), "sectionTitle")
            head_label.setTextFormat(Qt.TextFormat.RichText)
            head_label.linkActivated.connect(lambda _l, exp=asked["experiment_id"], sig=asked["signal"]: self.session.jump_to_signal(exp, sig))
            self.answer_layout.addWidget(head_label)
            said = [("Likely", item["likely"]),
                    ("Listed compounds that could give it", ", ".join(names.get(label, label) for label in item["listed"])),
                    ("To show what it is", item["confirm_by"])]
            lines = [f"{words}: {told(phrase)}" for words, phrase in said if phrase]
            self.answer_layout.addWidget(_rich_jump("<br>".join(lines) or "The reply says nothing of this signal."))
            for smiles in item["smiles"]:
                self.answer_layout.addWidget(self._structure_row(structures[smiles]))
                placed.add(smiles)
            # every other structure it named for this signal says why it has no Keep here (a proposal named
            # with nothing to keep and no reason)
            for other in item.get("others") or []:
                self.answer_layout.addWidget(self._other_row(other, names, ids, structures, alternatives))
            named = item["smiles"] or any(other["kind"] in ("listed", "alternative") for other in item.get("others") or [])
            if item["likely"] and not named:   # a compound named in words with no structure: look it up by name
                find = _rich(f'<a href="find">Find this structure</a> by name: {escape(item["likely"])}')
                find.setToolTip("Opens the name search (common compounds by name, abbreviation or CAS number) with these "
                                "words, to add the structure from there.")
                find.linkActivated.connect(lambda _link, words=item["likely"]: self.find_structure(words))
                self.answer_layout.addWidget(find)
        others = [item for smiles, item in structures.items() if smiles not in placed] + list(alternatives.values())
        if others:
            self.answer_layout.addWidget(set_role(QLabel("Other structures it proposed"), "sectionTitle"))
            for item in others:
                self.answer_layout.addWidget(self._structure_row(item))
        self.answer_layout.addStretch(1)
        self.rule.setVisible(True)

    def _other_row(self, other: dict, names: dict, ids: dict, structures: dict, alternatives: dict) -> QWidget:
        """One structure the answer named for a signal without a Keep there, and why: already listed (with a link that
        shows it), set aside beyond the two shown (kept below, or under another signal), or not usable."""
        if other["kind"] == "listed":
            row = _rich(f"Already listed: <b>{escape(names.get(other['label'], other['label']))}</b>. "
                        '<a href="show">Show it in the structures</a>')
            if other["label"] in ids:
                row.linkActivated.connect(lambda _link, key=ids[other["label"]]: self.session.focus(key))
            return row
        if other["kind"] == "alternative":
            where = ("under another signal above" if other["smiles"] in structures else
                     "under Other structures it proposed, below" if other["smiles"] in alternatives else "in the saved answer")
            return _rich(f"Also proposed: <b>{escape(self.numbered.get(other['smiles']) or other.get('name') or other['smiles'])}</b>, set aside beyond the two "
                         f"shown for this signal; Keep it {where}.")
        return _rich(f"Also proposed: <b>{escape(other.get('text') or '')}</b>. Nothing to keep: {escape(other['why'])}.")

    def find_structure(self, words: str) -> QDialog:
        """The structure editor with its name search filled in with these words (a "Likely" phrase that names a compound
        with no structure): the chemist picks the compound there and adds it."""
        from .structure_editor import StructureEditor
        editor = StructureEditor(self.session, self)
        editor.search.field.setText(words)
        editor.open()
        return editor

    def _listed_names(self):
        named = {item["id"]: f"{item['name']} ({item['number']})" for item in self.session.structures()}
        return [{"label": item["label"], "name": named.get(item["id"]) or item["label"]} for item in self.asked[3]["listed"]]

    def _structure_row(self, item: dict) -> QWidget:
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(12, 0, 0, 0)
        said = [f"<b>{escape(self.numbered.get(item['smiles']) or item['name'])}</b> <span style='color: gray'>{escape(item['smiles'])}</span>"]
        said += [f"{words}: {escape(item.get(key) or '')}" for words, key in
                 (("Would explain", "explains"), ("Could form by", "forms_by"), ("To confirm", "confirm_by")) if item.get(key)]
        said += [f"LC-MS peak: {escape(consult.lc_words(claim))}" for claim in item.get("lc_peaks") or []]
        line.addWidget(_rich("<br>".join(said)), 1)
        button = set_role(QPushButton("Keep"), "secondary")
        button.setToolTip("List this structure as one of yours; Analyze then compares it with the spectra.")
        button.clicked.connect(lambda _=False, smiles=item["smiles"]: self.keep(smiles))
        self.keep_buttons.setdefault(item["smiles"], []).append(button)
        line.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        return row

    def keep(self, smiles: str) -> str | None:
        """List one proposed structure as the chemist's (``consult.keep_signal_structure``); its Keep buttons say Kept."""
        if self.record_id is None:   # never silent: why nothing was kept
            self.status.setText("Nothing was kept: this answer is not saved with the experiment (the question was canceled "
                                "or its reply was not read), so its structures cannot be listed. Ask again to keep one.")
            return None
        try:
            kept = consult.keep_signal_structure(self.session, self.record_id, smiles)
        except ValueError as error:   # the app's structure reader refused it
            self.status.setText(f"Nothing was kept: this structure could not be listed ({error}).")
            return None
        except StopIteration:   # an answer saved before its set-aside structures were kept with it
            self.status.setText("Nothing was kept: this structure is not in the saved answer. Ask again to keep it.")
            return None
        for button in self.keep_buttons.get(smiles, []):
            button.setText("Kept")
            button.setEnabled(False)
        self.status.setText("Kept. Analyze to compare it with the spectra.")
        self.kept.emit(kept)
        return kept

    def showEvent(self, event):
        self.close_button.setVisible(self.isWindow())
        super().showEvent(event)

    def reject(self):
        if self.handle is not None and self.outcome is None:
            self.handle.cancel()
        super().reject()
