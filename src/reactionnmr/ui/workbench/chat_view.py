"""The pane "Ask the LLM" as a chat (``chat.Chat``): a conversation that scrolls, a box to type in, and, while the
conversation is empty, sample questions that drift about and go into the box when clicked.

The pane works as the chat of a desktop assistant does: a clicked sample fills the box, Enter
sends and Shift+Enter starts a new line; the model's steps (data it read, searches it ran) show in the conversation;
a proposed structure has a Keep button; the conversation's cost shows under the box. Without a key the pane keeps
its single question by copy and paste (``consult_widgets.SignalsDialog``).
"""
from __future__ import annotations

import random
from html import escape

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFontMetricsF, QPainter, QPen
from shiboken6 import isValid
from PySide6.QtWidgets import (QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QTextEdit, QToolButton, QVBoxLayout, QWidget)

from ... import ai_services, chat, consult
from ..theme import COLORS, GAP, GAP_LARGE, GAP_SMALL, PAD, Callout, motion_off, set_role
from . import consult_widgets
from .nmr_plot import WrapLayout

MOST_TYPED = 20000        # characters of one message: room for a pasted procedure, not for a file
MOST_LINES = 8            # lines the box grows to before it scrolls
POLL_MS = 50              # how often a running reply's new words are drawn
OPTIMIZE = "What can I do to optimize this reaction if I give you my procedure?"   # the two fixed sample questions
PRECEDENT = "Is there any literature precedent for compound {number}?"
PRECEDENT_REACTION = "Is there any literature precedent for this reaction?"

NO_SEARCH = "This service cannot search the web here: what it says of the literature is recalled, not looked up."
HINT = "Enter sends, Shift+Enter starts a new line."
NARROW = 470              # a pane under this width has no room for the Examples button beside the box
CHIP = (f"QToolButton {{ background: {COLORS['brand_tint']}; border: 1px solid {COLORS['brand_rule']}; border-radius: 11px; "
        f"color: {COLORS['brand_dark']}; padding: 2px 9px; }} QToolButton:hover {{ border-color: {COLORS['brand_deep']}; }}")

_OPEN = {}   # id(session) -> its chat tabs in the order they were last shown: a right-clicked signal goes to the last


def current(session):
    """The chat tab of ``session`` shown last, or None: where a signal chosen in a viewer goes. A tab whose window
    was taken down without being closed (the experiment was closed) is forgotten here, never handed out."""
    tabs = [tab for tab in _OPEN.get(id(session)) or [] if isValid(tab) and tab.session is session]
    if tabs:
        _OPEN[id(session)] = tabs
    else:
        _OPEN.pop(id(session), None)
    return tabs[-1] if tabs else None


def samples(session, about: dict | None = None) -> list[str]:
    """The sample questions of a new chat: the two fixed ones, then the pane's examples for what the chat is about."""
    kind, name = (about or {}).get("kind", ""), (about or {}).get("name") or "this compound"
    own = [words.format(name=name) for words in consult_widgets.EXAMPLES.get(kind, ())] if kind else []
    listed = [item for item in session.structures() if item.get("listed") and item.get("number")]
    product = next((item for item in listed if item.get("role") == "product"), None)
    number = (product or (listed[-1] if listed else {})).get("number")
    general = [OPTIMIZE, PRECEDENT.format(number=number) if number else PRECEDENT_REACTION, *consult_widgets.EXAMPLES[""]]
    return list(dict.fromkeys(own + general))


class FloatingQuestions(QWidget):
    """Sample questions as pills that drift slowly, turn at the edges and at each other, and stop under the pointer.
    One clicked is ``picked``. It moves only while it is shown, and not at all with motion reduced; a pane too
    small for every question shows the first that fit."""

    picked = Signal(str)
    SPEED = (7., 13.)      # pixels a second: slow enough to read and to click
    WIDTH = 230            # a pill's text wraps at this width
    SHARE = .65            # of the places a pane has, how many hold a pill: the rest is room to move
    FADE_MS = 350

    def __init__(self, questions, parent: QWidget | None = None):
        super().__init__(parent)
        self._questions, self._pills, self._hovered, self._grid = list(questions), [], None, None
        self._random = random.Random(7)   # the same start every time: a picture of it can be compared
        self._clock, self._last = QElapsedTimer(), 0
        self._timer = QTimer(self, interval=16)
        self._timer.timeout.connect(self._step)
        self.setMouseTracking(True)
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Sample questions")
        self.setAccessibleDescription("; ".join(self._questions))

    def shown(self) -> list[str]:
        return [pill["text"] for pill in self._pills]

    def rect_of(self, text: str) -> QRectF:
        return next(QRectF(pill["rect"]) for pill in self._pills if pill["text"] == text)

    def moving(self) -> bool:
        return self._timer.isActive()

    def _size(self, text: str):
        metrics = QFontMetricsF(self.font())
        width = max(80., min(self.WIDTH, self.width() - 2 * PAD - 28.))
        words = metrics.boundingRect(QRectF(0, 0, width, 1000), int(Qt.TextFlag.TextWordWrap), text)
        return words.width() + 28., words.height() + 16.

    def _place(self) -> None:
        """Lay the pane out as places of one pill each and put the first questions into some of them, each a little
        off its place. A pill is wide and low, so places are found by rows and columns: thrown at random, four fill
        a pane that holds eight. Done again when the pane holds a different number; else the pills are kept in it."""
        area = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        sizes = [self._size(text) for text in self._questions]
        if not sizes or area.width() < 60 or area.height() < 30:
            return
        wide, high = max(width for width, _ in sizes) + 14, max(height for _, height in sizes) + 12
        columns, rows = max(1, int(area.width() // wide)), max(1, int(area.height() // high))
        count = min(len(sizes), max(min(3, columns * rows), int(columns * rows * self.SHARE)))
        if count == len(self._pills) and (columns, rows) == self._grid:
            for pill in self._pills:   # the same pills in a pane of another size: none is left outside it
                rect = pill["rect"]
                rect.moveLeft(max(area.left(), min(rect.left(), area.right() - rect.width())))
                rect.moveTop(max(area.top(), min(rect.top(), area.bottom() - rect.height())))
            self.update()
            return
        self._grid, self._pills, self._hovered = (columns, rows), [], None
        places = [(column, row) for row in range(rows) for column in range(columns)]
        self._random.shuffle(places)
        cell_wide, cell_high = area.width() / columns, area.height() / rows
        taken = sorted(places[:count], key=lambda place: (place[1], place[0]))
        for text, (width, height), (column, row) in zip(self._questions, sizes, taken):
            left = area.left() + column * cell_wide + 4 + self._random.random() * max(0., cell_wide - width - 8)   # 8 px between two
            top = area.top() + row * cell_high + 4 + self._random.random() * max(0., cell_high - height - 8)
            speed, share = self._random.uniform(*self.SPEED), self._random.uniform(.45, .9)   # mostly sideways: a pill is wider than it is high
            self._pills.append({"text": text, "rect": QRectF(left, top, min(width, area.width()), height), "born": self._clock.elapsed() + 70 * len(self._pills),
                                "velocity": QPointF(self._random.choice((-1, 1)) * speed * share,
                                                    self._random.choice((-1, 1)) * speed * (1 - share ** 2) ** .5)})
        self.update()

    def _step(self) -> None:
        now = self._clock.elapsed()
        seconds, self._last = min((now - self._last) / 1000., .05), now
        area = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        for index, pill in enumerate(self._pills):
            if index == self._hovered:
                continue
            rect, velocity = pill["rect"], pill["velocity"]
            rect.translate(velocity.x() * seconds, velocity.y() * seconds)
            if rect.left() < area.left() or rect.right() > area.right():
                velocity.setX(abs(velocity.x()) if rect.left() < area.left() else -abs(velocity.x()))
            if rect.top() < area.top() or rect.bottom() > area.bottom():
                velocity.setY(abs(velocity.y()) if rect.top() < area.top() else -abs(velocity.y()))
        for first in range(len(self._pills)):   # two that meet turn away from each other
            for second in range(first + 1, len(self._pills)):
                one, other = self._pills[first], self._pills[second]
                if not one["rect"].adjusted(-4, -4, 4, 4).intersects(other["rect"]):
                    continue
                across = one["rect"].center().x() - other["rect"].center().x()
                down = one["rect"].center().y() - other["rect"].center().y()
                overlap_x = (one["rect"].width() + other["rect"].width()) / 2 + 8 - abs(across)
                overlap_y = (one["rect"].height() + other["rect"].height()) / 2 + 8 - abs(down)
                sideways = overlap_x < overlap_y
                held = self._hovered in (first, second)   # the one under the pointer stays; the other gives way alone
                for index, pill, sign in ((first, one, 1), (second, other, -1)):
                    way = sign * (1 if (across if sideways else down) >= 0 else -1)
                    if index == self._hovered:
                        continue
                    apart = way * max(0., (overlap_x if sideways else overlap_y) - 4) * (1. if held else .5)   # never drawn over each other
                    if sideways:
                        pill["velocity"].setX(way * abs(pill["velocity"].x()))
                        pill["rect"].translate(apart, 0)
                    else:
                        pill["velocity"].setY(way * abs(pill["velocity"].y()))
                        pill["rect"].translate(0, apart)
        self.update()

    def _at(self, position) -> int | None:
        return next((index for index, pill in enumerate(self._pills) if pill["rect"].contains(QPointF(position))), None)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._clock.isValid():
            self._clock.start()
        self._last = self._clock.elapsed()
        self._place()
        if not motion_off():
            self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()   # nothing is worked out for what nobody sees
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible():
            self._place()

    def mouseMoveEvent(self, event):
        hovered = self._at(event.position())
        if hovered != self._hovered:
            self._hovered = hovered
            self.setCursor(Qt.CursorShape.PointingHandCursor if hovered is not None else Qt.CursorShape.ArrowCursor)
            self.update()

    def leaveEvent(self, event):
        self._hovered = None
        self.unsetCursor()
        self.update()

    def mouseReleaseEvent(self, event):
        index = self._at(event.position()) if event.button() == Qt.MouseButton.LeftButton else None
        if index is not None:
            self.picked.emit(self._pills[index]["text"])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        now, still = self._clock.elapsed() if self._clock.isValid() else 0, not self._timer.isActive()
        for index, pill in enumerate(self._pills):
            hovered = index == self._hovered
            painter.setOpacity(1. if still else max(0., min(1., (now - pill["born"]) / self.FADE_MS)))
            radius = min(pill["rect"].height() / 2, 18.)
            painter.setPen(QPen(QColor(COLORS["brand_deep" if hovered else "rule"]), 1))
            painter.setBrush(QColor(COLORS["brand_tint" if hovered else "bg"]))
            painter.drawRoundedRect(pill["rect"], radius, radius)
            painter.setPen(QColor(COLORS["brand_dark" if hovered else "text"]))
            painter.drawText(pill["rect"].adjusted(14, 8, -14, -8), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), pill["text"])


class Composer(QTextEdit):
    """The box a message is typed in: Enter sends it (``submitted``), Shift+Enter starts a new line; it grows with
    its text up to ``MOST_LINES`` lines. Plain text only: what is pasted loses its formatting."""

    submitted = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        self.setPlaceholderText("Ask about this experiment")
        self.setToolTip("Enter sends; Shift+Enter starts a new line")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, words: str) -> None:   # as the single question's field, which the window and the tests write to
        self.setPlainText(words)
        cursor = self.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.setTextCursor(cursor)

    def _fit(self, *_):
        line = self.fontMetrics().lineSpacing()
        frame = 2 * self.frameWidth() + self.contentsMargins().top() + self.contentsMargins().bottom() + 2 * int(self.document().documentMargin())
        wanted = max(line, min(int(self.document().size().height()) - 2 * int(self.document().documentMargin()), MOST_LINES * line))
        self.setFixedHeight(wanted + frame)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & (
                Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


def _open_link(url: str) -> None:
    """Open a link of a reply in the browser: a web address only (a reply's words are the model's, not the app's)."""
    address = QUrl(url)
    if address.scheme() in ("http", "https"):
        QDesktopServices.openUrl(address)


def _words(text: str = "", markdown: bool = False) -> QLabel:
    """A wrapped label whose text can be selected and whose links say where they lead before they are opened."""
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.MarkdownText if markdown else Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse
                                  | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
    label.linkActivated.connect(_open_link)
    label.linkHovered.connect(label.setToolTip)
    return label


class Reply(QWidget):
    """One reply as it is written: its words (markdown), the steps the model took between them, the structures it
    proposed, its sources, and what stopped it when it did not end by itself."""

    def __init__(self, tab, turn: dict | None = None):
        super().__init__(tab)
        self._tab, self._raw, self._label, self._steps, self._sources, self._dirty = tab, "", None, None, None, False
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(GAP_SMALL)
        for part in (turn or {}).get("parts") or []:   # a saved reply, drawn at once
            {"text": lambda: self.add_text(part["text"]), "step": lambda: self.add_step(part["text"]),
             "structures": lambda: self.add_structures(part["items"])}[part["kind"]]()
        if turn:
            self.set_sources(turn.get("sources") or [])
            self.finish(turn.get("status") or "answered", turn.get("message") or "")

    def add_text(self, text: str) -> None:
        if self._label is None:
            self._label, self._raw, self._steps = _words(markdown=True), "", None
            self._layout.addWidget(self._label)
        self._raw += text
        self._dirty = True

    def flush(self) -> None:
        """Draw the words that came since the last call: once for many pieces, not once for each."""
        if self._dirty and self._label is not None:
            self._label.setText(self._raw.strip())
        self._dirty = False

    def add_step(self, text: str) -> None:
        self.flush()
        if self._steps is None:
            self._steps, self._label = set_role(_words(), "caption"), None
            self._steps.lines = []
            self._layout.addWidget(self._steps)
        self._steps.lines.append(text)
        self._steps.setText("<br>".join("· " + escape(line) for line in self._steps.lines))

    def add_structures(self, items) -> None:
        self.flush()
        self._label = self._steps = None
        for item in items:
            self._layout.addWidget(self._tab.structure_card(item))

    def set_sources(self, items) -> None:
        if not items:
            return
        if self._sources is None:
            self._sources = set_role(_words(), "caption")
        self._sources.setText("Sources<br>" + "<br>".join(
            f'{number}. <a href="{escape(item["url"], quote=True)}">{escape(item.get("title") or item["url"])}</a> '
            f'<span style="color: {COLORS["text_2"]}">{escape(QUrl(item["url"]).host())}</span>' for number, item in enumerate(items, 1)))

    def finish(self, status: str, message: str) -> None:
        self.flush()
        if self._sources is not None:
            self._layout.addWidget(self._sources)   # under everything the reply wrote
        if status == "cancelled":
            self._layout.addWidget(set_role(_words("Stopped."), "caption"))
        elif message:
            self._layout.addWidget(Callout(message, "warning"))

    def text(self) -> str:
        return self._raw


class ChatTab(QDialog):
    """One conversation in the pane: the sample questions while it is empty, then the messages; under them the
    signals chosen for the next message, the box, Send (Stop while a reply runs) and the conversation's cost."""

    kept = Signal(str)   # the id a kept structure was listed under

    def __init__(self, session, parent: QWidget | None = None, client=None, about: dict | None = None, record: dict | None = None):
        super().__init__(parent)
        self.session, self._client, self.about = session, client, about or (record or {}).get("about")
        self.chat, self.chosen, self._pending_peak, self._reply, self._record = None, [], None, None, record
        self.keep_buttons, self.replies = {}, []
        self.setWindowTitle("Chat")
        self.setModal(False)
        self.resize(720, 620)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)

        self.welcome = QWidget()   # an empty conversation: what can be asked
        first = QVBoxLayout(self.welcome)
        first.setContentsMargins(PAD, GAP_LARGE, PAD, 0)
        first.setSpacing(GAP_SMALL)
        head = QHBoxLayout()
        head.addWidget(set_role(QLabel("Ask about this experiment" if not self.about else f"Ask about {self.about.get('title') or 'this'}"), "sectionTitle"), 1)
        self.earlier = set_role(QToolButton(), "ghost")
        self.earlier.setText("Earlier chats")
        self.earlier.setToolTip("Open a chat saved with this experiment")
        self.earlier.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.earlier.setMenu(QMenu(self.earlier))
        self.earlier.menu().aboutToShow.connect(self._list_earlier)
        head.addWidget(self.earlier)
        first.addLayout(head)
        hint = set_role(QLabel("Click a question to put it in the box, or type your own. Right-click a signal in a spectrum or an "
                               "LC-MS run to ask about it."), "caption")
        hint.setWordWrap(True)
        first.addWidget(hint)
        self.floating = FloatingQuestions(samples(session, self.about))
        self.floating.picked.connect(self.typed_example)
        first.addWidget(self.floating, 1)
        self.stack.addWidget(self.welcome)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        self.messages = QVBoxLayout(page)
        self.messages.setContentsMargins(PAD, GAP_LARGE, PAD, GAP_LARGE)
        self.messages.setSpacing(GAP_LARGE)
        self.messages.addStretch(1)
        self.scroll.setWidget(page)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._follow)
        self.stack.addWidget(self.scroll)
        self._pinned = True

        foot = QVBoxLayout()
        foot.setContentsMargins(PAD, GAP, PAD, GAP_LARGE)
        foot.setSpacing(GAP_SMALL)
        self.chips_bar = QWidget()
        self.chips_layout = WrapLayout(self.chips_bar, gap=6)
        self.chips_bar.hide()
        foot.addWidget(self.chips_bar)
        row = QHBoxLayout()
        row.setSpacing(GAP)
        self.typed = Composer()
        self.typed.submitted.connect(self.send)
        self.typed.textChanged.connect(self._refresh)
        row.addWidget(self.typed, 1)
        self.examples = set_role(QToolButton(), "secondary")   # the same questions by keyboard
        self.examples.setText("Examples")
        self.examples.setToolTip("Sample questions: pick one to put it in the box")
        self.examples.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.examples)
        for words in samples(session, self.about):
            menu.addAction(words, lambda words=words: self.typed_example(words))
        self.examples.setMenu(menu)
        row.addWidget(self.examples, 0, Qt.AlignmentFlag.AlignBottom)
        self.send_button = set_role(QPushButton("Send"), "primary")
        self.send_button.clicked.connect(self.send)
        row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        foot.addLayout(row)
        under = QHBoxLayout()
        under.setSpacing(GAP)
        self.web_box = QCheckBox("Search the web")
        self.web_box.setChecked(True)
        self.web_box.setToolTip("For questions about the literature the model searches the web and cites what it found. Each search "
                                f"costs {chat.SEARCH_USD * 100:g} cent on your key, and its search words go to the provider's search "
                                "service. Chosen with a chat's first message.")
        under.addWidget(self.web_box)
        self.status = set_role(QLabel(""), "caption")
        self.status.setWordWrap(True)
        under.addWidget(self.status, 1)
        self.cost = set_role(QLabel(""), "caption")
        self.cost.setToolTip(chat.SENT)
        self.cost.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cost.setMinimumWidth(1)   # a narrow pane cuts the model's name, at the left, before it is made wider for this line
        under.addWidget(self.cost)
        foot.addLayout(under)
        outer.addLayout(foot)

        self._timer = QTimer(self, interval=POLL_MS)
        self._timer.timeout.connect(self._poll)
        _OPEN.setdefault(id(session), []).append(self)
        self.finished.connect(self._closed)
        session.peak_selected.connect(self._on_session_peak)
        if record:
            self._reopen(record)
        self._refresh()

    # ---- what the window asks of a tab -------------------------------------------------------------------------

    def title(self) -> str:
        """The tab's words: the chat's first message, shortened; "New chat" before one."""
        words = (self.chat.title if self.chat is not None else (self._record or {}).get("title")) or (self.about or {}).get("name") or ""
        return (words if len(words) <= 24 else words[:23] + "…") or "New chat"

    def busy(self) -> bool:
        return self.chat is not None and self.chat.busy()

    def typed_example(self, words: str) -> None:
        """A sample question goes into the box, to be changed or sent."""
        self.typed.setText(words)
        self.typed.setFocus()

    # ---- the signals of the next message -------------------------------------------------------------------------

    def add_signal(self, experiment_id: str, signal: dict) -> bool:
        """Attach a chosen signal to the next message; False when it is there already or there are as many as may be."""
        place = {key: signal.get(key) for key in ("ppm", "ppm2", "range", "range2", "minutes", "mz", "start", "end") if signal.get(key) is not None}
        if any(item["experiment_id"] == experiment_id and item["signal"] == place for item in self.chosen):
            return False
        if len(self.chosen) >= consult.MOST_SIGNALS:
            self.status.setText(f"One message asks about at most {consult.MOST_SIGNALS} signals.")
            return False
        self.chosen.append({"experiment_id": experiment_id, "signal": place, "name": consult.signal_name(self.session.store, experiment_id, place)})
        self._pending_peak = None
        self._chips()
        return True

    def remove_at(self, row: int) -> None:
        if 0 <= row < len(self.chosen):
            del self.chosen[row]
            self._chips()

    def _on_session_peak(self, experiment_id: str, peak: dict) -> None:
        """A signal selected in a viewer is offered as "+ Add" beside the chosen ones."""
        place = {key: peak.get(key) for key in ("ppm", "ppm2", "range", "range2", "minutes", "mz", "start", "end") if peak.get(key) is not None} if peak else {}
        taken = any(item["experiment_id"] == experiment_id and item["signal"] == place for item in self.chosen)
        self._pending_peak = (experiment_id, place) if experiment_id and place and not taken else None
        self._chips()

    def _chips(self) -> None:
        while self.chips_layout.count():
            widget = self.chips_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        for row, item in enumerate(self.chosen):
            chip = QToolButton()
            chip.setStyleSheet(CHIP)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setText(f"{item['name']}  ×")
            chip.setToolTip("Goes with your next message. Click to take it off.")
            chip.clicked.connect(lambda _=False, row=row: self.remove_at(row))
            self.chips_layout.addWidget(chip)
        if self._pending_peak is not None:
            experiment_id, place = self._pending_peak
            offer = set_role(QToolButton(), "ghost")
            offer.setText("+ Add " + consult.signal_name(self.session.store, experiment_id, place))
            offer.setToolTip("Ask about the signal selected in the viewer")
            offer.clicked.connect(lambda _=False: self.add_signal(experiment_id, place))
            self.chips_layout.addWidget(offer)
        self.chips_bar.setVisible(bool(self.chosen) or self._pending_peak is not None)
        self._refresh()

    # ---- sending ---------------------------------------------------------------------------------------------

    def send(self) -> None:
        """Send what is in the box with the chosen signals; while a reply runs, the same button stops it."""
        if self.busy():
            self.chat.cancel()
            return
        text = self.typed.toPlainText().strip()
        if not text and not self.chosen:
            return
        if len(text) > MOST_TYPED:
            self.status.setText(f"A message holds at most {MOST_TYPED:,} characters; this one has {len(text):,}.")
            return
        key = consult_widgets.stored_key()
        if self._client is None and not key:
            self.status.setText(f"No key is stored: add one under {consult_widgets.WHERE_KEY} in the top row.")
            return
        if not consult_widgets.confirm_spend(self):
            return
        if self.chat is None:
            self.chat = chat.Chat(self.session.controller, key, client=self._client, web=self.web_box.isChecked(), about=self.about, record=self._record)
            self.destroyed.connect(self.chat.cancel)   # a tab taken down with its window stops its reply
        if not self.chat.send(text, self.chosen):
            return
        self._asked(self.chat.turns[-2])
        self._reply = self._answer()
        self.typed.clear()
        self.chosen, self._pending_peak = [], None
        self._chips()
        self.status.setText("")
        self.stack.setCurrentWidget(self.scroll)
        self._pinned = True
        self.web_box.setChecked(self.chat.web)
        self._timer.start()
        self._refresh()
        self._retitle()

    def _asked(self, turn: dict) -> None:
        """The chemist's message in the conversation: its words, the signals that went with it."""
        box = set_role(QFrame(), "subject")
        inside = QVBoxLayout(box)
        inside.setContentsMargins(GAP_LARGE, GAP, GAP_LARGE, GAP)
        inside.setSpacing(GAP_SMALL)
        if turn.get("signals"):
            inside.addWidget(set_role(_words(escape(" · ".join(turn["signals"]))), "caption"))
        if turn.get("text"):
            words = _words(escape(turn["text"]).replace("\n", "<br>"))
            inside.addWidget(words)
        self.messages.insertWidget(self.messages.count() - 1, box)

    def _answer(self, turn: dict | None = None) -> Reply:
        reply = Reply(self, turn)
        self.replies.append(reply)
        self.messages.insertWidget(self.messages.count() - 1, reply)
        return reply

    def _poll(self) -> None:
        done = False
        for event in self.chat.events():
            kind = event["type"]
            if kind == "text":
                self._reply.add_text(event["text"])
            elif kind == "step":
                self._reply.add_step(event["text"])
            elif kind == "structures":
                self._bank(event["items"])
                self._reply.add_structures(event["items"])
            elif kind == "sources":
                self._reply.set_sources(event["items"])
            elif kind == "done":
                self._reply.finish(event["status"], event["message"])
                done = True
        self._reply.flush()
        if done:
            self._timer.stop()
            self.web_box.setChecked(self.chat.web)   # a key whose organization turned search off
            self.typed.setFocus()
        self._refresh()

    def _follow(self, _low: int, high: int) -> None:
        """A growing reply stays in view while the reader is at its end; one who scrolled up is left there."""
        bar = self.scroll.verticalScrollBar()
        if self._pinned:
            bar.setValue(high)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        bar = self.scroll.verticalScrollBar()
        self._pinned = bar.value() >= bar.maximum() - 4

    # ---- structures ------------------------------------------------------------------------------------------

    def _bank(self, items) -> None:
        """What a reply names as a structure is in the structure bank, as a suggestion, not kept."""
        self.session.add_structures([{"text": item["smiles"], "name": item["name"], "origin": consult.ORIGIN, "note": item.get("explains") or ""}
                                     for item in items])

    def structure_card(self, item: dict) -> QWidget:
        card = set_role(QFrame(), "card")
        line = QHBoxLayout(card)
        line.setContentsMargins(GAP, GAP, GAP_LARGE, GAP)
        line.setSpacing(GAP_LARGE)
        picture = QLabel()
        picture.setPixmap(consult_widgets.structure_picture(item["smiles"], (130, 78)))
        line.addWidget(picture)
        said = [f"<b>{escape(item['name'])}</b>", f"<span style='color: {COLORS['text_2']}'>{escape(item['smiles'])}</span>"]
        if item.get("explains"):
            said.append("Would explain: " + escape(item["explains"]))
        line.addWidget(_words("<br>".join(said)), 1)
        kept = self._is_kept(item["smiles"])
        button = set_role(QPushButton("Kept" if kept else "Keep"), "secondary")
        button.setEnabled(not kept)
        button.setToolTip("List this structure as one of yours; Analyze then compares it with the spectra.")
        button.clicked.connect(lambda _=False, item=item: self.keep(item))
        self.keep_buttons.setdefault(item["smiles"], []).append(button)
        line.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        return card

    def _is_kept(self, smiles: str) -> bool:
        wanted = chat._canonical(smiles)
        return any(record.get("kept") and chat._canonical(record.get("smiles")) == wanted
                   for record in self.session.store.list("candidate") if record.get("included", True))

    def keep(self, item: dict) -> str | None:
        """List one proposed structure as the chemist's; its Keep buttons say Kept."""
        try:
            kept = self.session.keep_structure(self.session.add_structure(item["smiles"], item["name"], origin=consult.ORIGIN, note=item.get("explains") or ""))
        except ValueError as error:   # the app's structure reader refused it
            self.status.setText(f"Nothing was kept: this structure could not be listed ({error}).")
            return None
        for button in self.keep_buttons.get(item["smiles"], []):
            button.setText("Kept")
            button.setEnabled(False)
        self.status.setText("Kept. Analyze to compare it with the spectra.")
        self.kept.emit(kept)
        return kept

    # ---- saved chats -----------------------------------------------------------------------------------------

    def _list_earlier(self) -> None:
        menu = self.earlier.menu()
        menu.clear()
        for item in chat.kept(self.session.store)[:20]:
            words = item["title"] if len(item["title"]) <= 60 else item["title"][:59] + "…"
            menu.addAction(f"{words}   ({item['updated_at'][:10]})", lambda identifier=item["id"]: self.open_saved(identifier))

    def open_saved(self, identifier: str) -> None:
        """Show a saved chat in this tab, to be read and continued."""
        self._record = self.session.store.list(chat.KIND, id=identifier)[-1]
        self.about = self._record.get("about")
        self._reopen(self._record)
        self._refresh()
        self._retitle()

    def _reopen(self, record: dict) -> None:
        for turn in record.get("turns") or []:
            if turn["role"] == "user":
                self._asked(turn)
            else:
                self._answer(turn)
        self.web_box.setChecked(bool(record.get("web")))
        self.stack.setCurrentWidget(self.scroll)

    def _retitle(self) -> None:
        tabs = self.parent()
        while tabs is not None and not hasattr(tabs, "setTabText"):
            tabs = tabs.parent()
        if tabs is not None and tabs.indexOf(self) >= 0:
            tabs.setTabText(tabs.indexOf(self), self.title())
            tabs.setTabToolTip(tabs.indexOf(self), self.chat.title if self.chat is not None else "")

    # ---- state -----------------------------------------------------------------------------------------------

    def _refresh(self) -> None:
        busy, started = self.busy(), self.chat is not None or self._record is not None
        self.send_button.setText("Stop" if busy else "Send")
        self.send_button.setToolTip("Stop this reply; what it wrote stays" if busy else "Send (Enter)")
        self.send_button.setEnabled(busy or bool(self.typed.toPlainText().strip() or self.chosen))
        self.earlier.setVisible(not started and self.session.store.has(chat.KIND))
        able = chat.can_search()
        self.web_box.setVisible(able)
        self.web_box.setEnabled(not started)
        dollars = self.chat.dollars if self.chat is not None else (self._record or {}).get("dollars") or 0.
        model = self.chat.model if self.chat is not None else (self._record or {}).get("model")
        priced = consult.PRICES.get(ai_services.base(model or consult.MODEL)) is not None
        spent = (f"This chat: ${dollars:.2f} · " if priced else "This chat: cost not known · ") if started else ""
        self.cost.setText(f"{self.chat.name if self.chat is not None else ai_services.name()} · {spent}{consult.spent()['words']}")
        if self.status.text() in ("", HINT, NO_SEARCH):   # nothing else to say: how to send, or what this service cannot do
            self.status.setText(HINT if able else NO_SEARCH)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.examples.setVisible(self.width() >= NARROW)

    def showEvent(self, event):
        super().showEvent(event)
        tabs = _OPEN.setdefault(id(self.session), [])
        if self in tabs:
            tabs.remove(self)
        tabs.append(self)   # the tab looked at last takes the next signal chosen in a viewer

    def _closed(self, *_):
        tabs = _OPEN.get(id(self.session)) or []
        if self in tabs:
            tabs.remove(self)
        if not tabs:
            _OPEN.pop(id(self.session), None)

    def reject(self):
        if self.busy():
            self.chat.cancel()   # a closed tab's reply is stopped; what it wrote is saved with the experiment
        self._timer.stop()
        super().reject()
