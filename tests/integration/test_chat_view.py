"""The chat tab of the pane "Ask the LLM" (chat_view), as the chemist uses it, on a stand-in client: nothing is sent."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr import chat, consult
from reactionnmr.ui import theme
from reactionnmr.ui.workbench import chat_view, consult_widgets
from reactionnmr.ui.workbench.session import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detailed_stand_in import Client, ask, block  # noqa: E402
from detailed_stand_in import Turn as Answer  # noqa: E402

OPUS = "claude-opus-5-5"   # the chat's model


class Turn(Answer):
    """A stand-in reply from the chat's own model."""

    def __init__(self, content, stop_reason, **fields):
        super().__init__(content, stop_reason, **{"model": OPUS, **fields})

ACID = {"name": "Cinnamic acid", "smiles": "O=C(O)/C=C/c1ccccc1", "explains": "the broad signal at 11.9 ppm"}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def example(app, tmp_path):
    session = Session.example(tmp_path)
    yield session
    session.close()


@pytest.fixture
def moving(monkeypatch):
    monkeypatch.setattr(chat_view, "motion_off", lambda: False)


def said(text, **fields):
    return block("text", text=text, **fields)


def opened(session, turns=(), **options):
    for widget in QApplication.topLevelWidgets():   # a dialog or menu that an earlier test file left open takes the pointer
        if widget.isVisible():
            widget.hide()
    client = Client(list(turns))
    tab = chat_view.ChatTab(session, client=client, **options)
    tab.resize(640, 560)
    tab.show()
    QApplication.processEvents()
    return tab, client


def answered(app, tab):
    """Wait until the running reply is drawn."""
    for _ in range(1200):
        app.processEvents()
        if not tab.busy() and not tab._timer.isActive():
            return
        time.sleep(.01)
    raise AssertionError("the reply did not end")


def shown(tab):
    """Every word the conversation shows, as plain text."""
    return "\n".join(label.text() for label in tab.scroll.widget().findChildren(QLabel))


def test_a_new_chat_floats_sample_questions_and_a_clicked_one_fills_the_box(app, example, moving):
    tab, client = opened(example)
    floating = tab.floating
    assert tab.stack.currentWidget() is tab.welcome and floating.moving()
    questions = chat_view.samples(example)
    assert questions[0] == "What can I do to optimize this reaction if I give you my procedure?"   # the two fixed ones, first
    assert questions[1] == "Is there any literature precedent for compound 4?"   # the intended product's number in the bank
    assert floating.shown() == questions[:len(floating.shown())] and len(floating.shown()) >= 3
    before = floating.rect_of(questions[0])
    deadline = time.monotonic() + 5   # windows left by earlier test files can hold its timer up
    while floating.rect_of(questions[0]) == before and time.monotonic() < deadline:
        QTest.qWait(20)
    assert floating.rect_of(questions[0]) != before   # it drifts
    pills = [floating.rect_of(words) for words in floating.shown()]
    assert all(floating.rect().contains(pill.toRect()) for pill in pills)
    assert not any(one.intersects(other) for place, one in enumerate(pills) for other in pills[place + 1:])
    QTest.mouseMove(floating, floating.rect_of(questions[1]).center().toPoint())
    held = floating.rect_of(questions[1])
    QTest.qWait(80)
    assert floating.rect_of(questions[1]) == held   # the one under the pointer waits to be clicked
    QTest.mouseClick(floating, Qt.MouseButton.LeftButton, pos=floating.rect_of(questions[1]).center().toPoint())
    assert tab.typed.toPlainText() == questions[1] and client.requests == [] and tab.chat is None   # in the box, not sent
    assert [action.text() for action in tab.examples.menu().actions()] == questions   # the same by keyboard
    tab.hide()
    assert not floating.moving()   # nothing is worked out for a tab nobody sees
    tab.close()


def test_the_questions_stand_still_when_motion_is_reduced(app, example, monkeypatch):
    monkeypatch.setattr(chat_view, "motion_off", lambda: True)
    tab, _ = opened(example)
    assert not tab.floating.moving() and len(tab.floating.shown()) >= 3
    QTest.mouseClick(tab.floating, Qt.MouseButton.LeftButton, pos=tab.floating.rect_of(chat_view.OPTIMIZE).center().toPoint())
    assert tab.typed.toPlainText() == chat_view.OPTIMIZE
    tab.close()


def test_a_chat_about_a_compound_offers_its_questions_first(app, example):
    about = {"kind": "compound", "title": "Benzaldehyde (1)", "name": "Benzaldehyde", "text": "Found, 0.2 per product."}
    assert chat_view.samples(example, about)[0] == "Why is it Benzaldehyde and not another isomer?"
    tab, client = opened(example, [Turn([said("It is the aldehyde.")], "end_turn")], about=about)
    tab.typed.setText("Why?")
    tab.send()
    answered(app, tab)
    assert "THE QUESTION IS ABOUT Benzaldehyde (1)\nFound, 0.2 per product." in client.requests[0]["messages"][0]["content"][1]["text"]
    tab.close()


def test_enter_sends_and_shift_enter_starts_a_new_line(app, example):
    tab, client = opened(example, [Turn([said("**Mostly E.** The doublet at 7.70 ppm has J = 16.0 Hz.")], "end_turn", usage=(9000, 400, 0, 0))])
    QTest.keyClicks(tab.typed, "Which isomer")
    QTest.keyClick(tab.typed, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(tab.typed, "is it?")
    assert tab.typed.toPlainText() == "Which isomer\nis it?" and client.requests == []
    low = tab.typed.height()
    tab.typed.setText("\n".join(["line"] * 30))
    assert low < tab.typed.height() <= (chat_view.MOST_LINES + 2) * tab.typed.fontMetrics().lineSpacing()   # it grows, then scrolls
    tab.typed.setText("Which isomer\nis it?")
    QTest.keyClick(tab.typed, Qt.Key.Key_Return)
    assert tab.busy() and tab.send_button.text() == "Stop" and tab.typed.toPlainText() == ""
    answered(app, tab)
    assert tab.stack.currentWidget() is tab.scroll and tab.send_button.text() == "Send" and not tab.send_button.isEnabled()
    assert "Which isomer<br>is it?" in shown(tab) and "**Mostly E.** The doublet at 7.70 ppm has J = 16.0 Hz." in shown(tab)
    assert tab.replies[0]._label.textFormat() == Qt.TextFormat.MarkdownText
    assert client.requests[0]["messages"][0]["content"][1]["text"] == "Which isomer\nis it?"
    cost = consult.price(9000, 400, OPUS, 0, 0)
    assert f"This chat: ${cost:.2f}" in tab.cost.text() and "This month: 1 call" in tab.cost.text()   # the running cost, under the box
    assert tab.title() == "Which isomer is it?" and not tab.web_box.isEnabled()   # search is chosen with the first message
    tab.close()


def test_a_reply_shows_its_steps_its_structures_with_keep_and_its_sources(app, example, monkeypatch):
    opened_links = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_links.append(url.toString()))
    cited = SimpleNamespace(type="web_search_result_location", url="https://example.org/wittig", title="Wittig reactions in water", cited_text="")
    tab, client = opened(example, [
        Turn([said("I will measure it."), ask("a", "inventory"), ask("p", "propose_structures", structures=[ACID])], "tool_use"),
        Turn([said("The acid would explain it", citations=[cited]), said(".")], "end_turn")])
    tab.typed.setText("What is at 11.9 ppm?")
    tab.send()
    answered(app, tab)
    words = shown(tab)
    assert "· Listed the spectra and runs" in words and "<b>Cinnamic acid</b>" in words and "Would explain: the broad signal at 11.9 ppm" in words
    assert 'Sources<br>1. <a href="https://example.org/wittig">Wittig reactions in water</a>' in words and "example.org" in words
    suggested = next(item for item in example.structures() if item["name"] == "Cinnamic acid")   # in the bank at once, as a suggestion
    assert suggested["origin"] == consult.ORIGIN and not suggested["kept"]
    button, = tab.keep_buttons[ACID["smiles"]]
    assert button.text() == "Keep"
    button.click()
    assert button.text() == "Kept" and not button.isEnabled() and tab.status.text() == "Kept. Analyze to compare it with the spectra."
    assert next(item for item in example.structures() if item["name"] == "Cinnamic acid")["kept"]
    chat_view._open_link("https://example.org/wittig")
    chat_view._open_link("file:///C:/Windows/notepad.exe")   # a reply's link opens a web page, nothing else
    assert opened_links == ["https://example.org/wittig"]
    tab.close()


def test_a_running_reply_is_stopped_with_the_same_button(app, example):
    waiting = Turn([said("Part of the reply")], "end_turn", wait=True)
    tab, client = opened(example, [waiting])
    tab.typed.setText("First?")
    tab.send()
    for _ in range(600):
        app.processEvents()
        if tab.replies[0].text():
            break
        time.sleep(.01)
    assert tab.send_button.text() == "Stop" and tab.send_button.isEnabled()
    tab.send_button.click()
    answered(app, tab)
    assert tab.chat.turns[-1]["status"] == "cancelled" and "Part of the reply" in shown(tab) and "Stopped." in shown(tab)
    assert tab.send_button.text() == "Send"
    tab.close()


def test_a_failed_request_is_said_in_the_conversation(app, example):
    def then(request):
        raise RuntimeError("the service is down")
    tab = chat_view.ChatTab(example, client=Client([], then))
    tab.show()
    tab.typed.setText("First?")
    tab.send()
    answered(app, tab)
    assert "The request failed: the service is down" in shown(tab) and tab.send_button.text() == "Send"
    tab.close()


def test_nothing_is_sent_over_the_limit_without_a_yes_or_when_too_long(app, example, monkeypatch):
    tab, client = opened(example, [Turn([said("One.")], "end_turn")])
    asked = []
    monkeypatch.setattr(consult_widgets, "confirm_spend", lambda parent, cost="": asked.append(parent) or False)
    tab.typed.setText("First?")
    tab.send()
    assert asked == [tab] and client.requests == [] and tab.chat is None and tab.typed.toPlainText() == "First?"
    monkeypatch.setattr(consult_widgets, "confirm_spend", lambda parent, cost="": True)
    tab.typed.setText("x" * (chat_view.MOST_TYPED + 1))
    tab.send()
    assert tab.chat is None and "at most 20,000 characters" in tab.status.text()
    tab.close()


def test_a_right_clicked_signal_goes_with_the_next_message_of_the_chat_shown_last(app, example, monkeypatch):
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    experiment = next(item for item in example.store.list("experiment"))
    assert not consult_widgets.asking(example)
    tab = consult_widgets.ask_about(example, experiment["id"], {"ppm": 9.98, "ppm2": None})   # no chat yet: a new one
    assert isinstance(tab, chat_view.ChatTab) and consult_widgets.asking(example) and chat_view.current(example) is tab
    tab._client = Client([Turn([said("The aldehyde.")], "end_turn")])
    assert consult_widgets.ask_about(example, experiment["id"], {"ppm": 7.70, "ppm2": None}) is tab   # added to it
    assert not tab.add_signal(experiment["id"], {"ppm": 7.70, "ppm2": None}) and len(tab.chosen) == 2
    assert not tab.chips_bar.isHidden() and tab.send_button.isEnabled()   # signals alone can be sent
    tab.remove_at(1)
    example.peak_selected.emit(experiment["id"], {"ppm": 3.81, "ppm2": None})   # one selected in a viewer is offered
    offer = tab.chips_layout.itemAt(1).widget()
    assert offer.text().startswith("+ Add ") and "3.81" in offer.text()
    offer.click()
    assert [item["signal"]["ppm"] for item in tab.chosen] == [9.98, 3.81]
    tab.send()
    answered(app, tab)
    question = tab._client.requests[0]["messages"][0]["content"][1]["text"]
    assert question.startswith("THE SIGNALS THE CHEMIST CHOSE FOR THIS MESSAGE\nQ1") and "Q2" in question
    assert tab.chosen == [] and tab.chips_bar.isHidden() and "9.98" in shown(tab)
    tab.close()
    app.processEvents()
    assert chat_view.current(example) is None and not consult_widgets.asking(example)


def test_a_saved_chat_is_opened_again_and_continued(app, example):
    tab, client = opened(example, [Turn([said("I will show it."), ask("p", "propose_structures", structures=[ACID])], "tool_use"),
                                   Turn([said("One.")], "end_turn")])
    assert tab.earlier.isHidden()   # nothing saved yet
    tab.typed.setText("First?")
    tab.send()
    answered(app, tab)
    tab.keep(ACID)
    tab.close()
    again, client = opened(example, [Turn([said("Two.")], "end_turn")])
    assert not again.earlier.isHidden()
    again._list_earlier()
    action, = again.earlier.menu().actions()
    assert action.text().startswith("First?")
    action.trigger()
    assert again.stack.currentWidget() is again.scroll and "First?" in shown(again) and "One." in shown(again)
    assert again.keep_buttons[ACID["smiles"]][0].text() == "Kept" and again.title() == "First?"
    again.typed.setText("Second?")
    again.send()
    answered(app, again)
    assert [message["role"] for message in client.requests[0]["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert len(example.store.list(chat.KIND)) == 1 and "Two." in shown(again)
    again.close()


def test_another_service_says_it_cannot_search(app, example, monkeypatch):
    from reactionnmr import ai_services
    monkeypatch.setattr(ai_services, "current", lambda: {"provider": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1"})
    tab, _ = opened(example)
    assert tab.web_box.isHidden() and tab.status.text() == chat_view.NO_SEARCH
    tab.close()


def test_a_narrow_pane_keeps_the_box_wide(app, example):
    tab, _ = opened(example)
    assert not tab.examples.isHidden()
    tab.resize(380, 520)
    app.processEvents()
    assert tab.examples.isHidden() and len(tab.floating.shown()) >= 3
    assert all(tab.floating.rect().contains(tab.floating.rect_of(words).toRect()) for words in tab.floating.shown())
    tab.close()


def test_the_theme_is_not_needed_to_draw_a_pill(app, example):
    tab, _ = opened(example)
    picture = tab.floating.grab()
    assert not picture.isNull() and theme.COLORS["brand_tint"]
    QTest.mouseMove(tab.floating, QPoint(1, 1))
    tab.close()
