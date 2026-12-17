"""The consultation's setting and its copy-and-paste dialog, as the chemist uses them."""
import json
import re
from pathlib import Path

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox

from reactionnmr import consult
from reactionnmr.ui.workbench import consult_widgets
from reactionnmr.ui.workbench.consult_widgets import ConsultDialog, ConsultSetting, ExplainDialog, PictureDialog
from reactionnmr.ui.workbench.session import Session

REPLY = (Path(__file__).parents[1] / "fixtures" / "consult" / "reply_chat.txt").read_text(encoding="utf-8")
SECOND = (Path(__file__).parents[1] / "fixtures" / "consult" / "reply_second_look.txt").read_text(encoding="utf-8")
FORMATION = (Path(__file__).parents[1] / "fixtures" / "consult" / "reply_formation.txt").read_text(encoding="utf-8")
REPLY_SIGNALS = (Path(__file__).parents[1] / "fixtures" / "consult" / "reply_signals.txt").read_text(encoding="utf-8")


def _proposing(*structures):
    """A Quick analysis reply whose compounds are structures that are not listed: (name, SMILES, why)."""
    return json.dumps({"findings": "f", "unit": "", "ruled_out": [], "ledger": [], "next_experiment": "", "compounds": [
        {"label": name, "name": name, "smiles": smiles, "word": "Likely", "amount": .1, "why": why} for name, smiles, why in structures]})


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def unweighed(monkeypatch):
    """Every pasted proposal is listed: the check against the spectra (tests/unit/test_consult.py) needs predictions."""
    monkeypatch.setattr(consult, "weigh", lambda store, structures, predict=None: {"kept": list(structures), "dropped": [],
                                                                                    "checked": False, "why": ""})


@pytest.fixture
def example(app, tmp_path):
    session = Session.example(tmp_path)
    yield session
    session.close()


@pytest.fixture
def unreviewed(app, tmp_path):
    """The tarragon example: compared by the app, and no language model has looked at it."""
    session = Session.example(tmp_path, "tarragon")
    yield session
    session.close()


def test_a_key_goes_to_the_credential_store_only_and_decides_what_analyse_does(app, no_stored_credentials, isolated_settings):
    setting = ConsultSetting()
    modes = []
    setting.changed.connect(modes.append)
    assert consult_widgets.chosen() == consult_widgets.mode() == "paste"   # without a key, copy and paste is on
    assert setting.buttons["paste"].isChecked()
    setting.buttons["key"].click()
    assert setting.status.text() == "No key is stored yet."
    assert setting.key.echoMode() == QLineEdit.EchoMode.Password and setting.remove_button.isHidden()
    setting.reveal.click()
    assert setting.key.echoMode() == QLineEdit.EchoMode.Normal and setting.reveal.text() == "Hide"

    setting.key.setText("sk-ant-admin01-abc")
    setting.save()
    assert setting.status.text().startswith("This is an Admin key.") and not no_stored_credentials

    setting.key.setText("  sk-ant-api03-test-key  ")
    setting.save()
    assert no_stored_credentials == {"anthropic": "sk-ant-api03-test-key"} and consult_widgets.stored_key() == "sk-ant-api03-test-key"
    assert setting.key.text() == "" and setting.key.echoMode() == QLineEdit.EchoMode.Password   # the field forgets it
    assert setting.status.text().startswith("Key saved in ") and not setting.remove_button.isHidden()
    assert consult_widgets.mode() == "key" and modes == ["paste", "key"]   # chosen without a key: copy and paste until one is stored
    assert consult_widgets._settings().value(consult_widgets.SETTING) == "key"   # saving a key chooses its route
    settings_text = "".join(path.read_text(encoding="utf-8", errors="replace") for path in Path(isolated_settings).rglob("*") if path.is_file())
    assert "sk-ant-api03-test-key" not in settings_text   # the per-user settings hold the choice, never the key

    setting.remove()
    assert not no_stored_credentials and consult_widgets.mode() == "paste" and setting.status.text() == "The key was removed."


def test_a_key_of_another_service_is_saved_for_that_service_never_refused(app, no_stored_credentials, monkeypatch):
    """Any service's key works. With Anthropic shown, a Parley key is not refused as a malformed Anthropic key
    ("An Anthropic API key starts with sk-ant-"): its start names its service."""
    from reactionnmr import ai_services
    setting = ConsultSetting()
    setting.key.setText("sk-parley-v1-test")
    setting.save()
    assert no_stored_credentials == {"parley": "sk-parley-v1-test"} and ai_services.current()["provider"] == "parley"
    assert setting.service.currentData() == "parley" and setting.status.text().endswith("for MIT Parley.")
    assert consult_widgets.mode() == "key"
    assert setting.service_row.isHidden()          # the key said its service: nothing to choose
    setting.key.setText("sk-proj-openai")
    setting.save()
    assert no_stored_credentials["openai"] == "sk-proj-openai" and ai_services.current()["provider"] == "openai"
    setting.key.setText("sk-0123456789abcdef")    # a bare sk- key of some other service: asked, not guessed
    setting.save()
    assert "sk-0123456789abcdef" not in no_stored_credentials.values() and not setting.service_row.isHidden()
    assert setting.status.text() == ai_services.UNKNOWN_KEY
    setting.service.setCurrentIndex(list(ai_services.PRESETS).index("custom"))
    setting.address.setText("https://llm.example.org/v1")
    setting.address.editingFinished.emit()
    setting.key.setText("sk-0123456789abcdef")
    setting.save()
    assert no_stored_credentials["custom"] == "sk-0123456789abcdef" and ai_services.current()["base_url"] == "https://llm.example.org/v1"


def test_a_key_already_stored_is_not_used_until_its_route_is_chosen_here(app, no_stored_credentials):
    no_stored_credentials["anthropic"] = "sk-ant-api03-left-earlier"   # in the credential store; no choice in these settings
    assert consult_widgets.chosen() == "paste" and consult_widgets.mode() == "paste"
    setting = ConsultSetting()
    setting.show()
    assert setting.buttons["paste"].isChecked() and list(setting.buttons) == ["key", "paste"]   # only these two
    setting.buttons["key"].click()
    assert consult_widgets.mode() == "key" and setting.status.text().startswith("A key is stored in ")
    setting.remove()
    assert consult_widgets.mode() == "paste" and setting.buttons["key"].isChecked()


def test_the_hover_text_says_important_not_required_and_gives_the_steps_as_the_documentation_has_them(app):
    setting = ConsultSetting()
    help_text = setting.info.toolTip()
    assert "<b>Important, not required.</b>" in help_text and "The app runs without one." in help_text
    for step in ("https://platform.claude.com/", "https://platform.claude.com/settings/billing", "Buy credits",
                 "apart from any chat subscription", "Max, Ultra and Team plans", "Free, Pro and\nEnterprise plans include none",
                 "https://platform.claude.com/settings/keys", "Create key", "Linked account", "select a workspace",
                 "starts with sk-ant-", "shows it only once", "nowhere else"):
        assert step in help_text, step
    assert consult_widgets.SENT in [label.text() for label in setting.findChildren(type(setting.status))]
    assert "structures with their names" in consult_widgets.SENT and "names stay" not in consult_widgets.SENT   # the names are sent
    for said in ("A chat subscription does not pay for it by itself.", "What a run costs", "$4 per million tokens", "$20 per million",
                 "about 40 cents", "monthly limit"):   # what a run costs, in the app
        assert said in help_text, said
    setting.how.linkActivated.emit("help")   # the link under the key field opens the same text where its links work
    assert setting.help.isVisible() and "What a run costs" in setting.help.findChild(type(setting.status)).text()
    setting.help.close()


def test_the_report_and_the_window_say_when_no_language_model_proposed_structures(unreviewed, no_stored_credentials, isolated_settings):
    store = unreviewed.store
    consult_widgets.choose("key")   # chosen, but no key stored
    assert consult_widgets.proposals_line(store) == "No language model proposed structures: no API key is stored for the consultation."
    consult_widgets.choose("paste")
    assert "(Consult) was not used" in consult_widgets.proposals_line(store)
    consult.suggest(unreviewed, consult.Consultation("q", None).result(), "q")   # no key: the outcome says so in one sentence
    assert consult_widgets.proposals_line(store) == ("No language model proposed structures: No API key is stored for the "
                                                       "consultation. The analysis continues without it.")
    added = consult.suggest(unreviewed, consult.pasted(REPLY))
    assert consult_widgets.proposals_line(store).startswith(f"{len(added)} listed structures were proposed by an LLM")
    assert len(added) > 1


def test_copy_and_paste_shows_the_question_reads_the_reply_and_lists_the_structures(app, example, monkeypatch):
    monkeypatch.setattr("reactionnmr.knowns.explained", lambda store, sample, screen=None: [])   # the example's 2.168 dd stays open
    dialog = ConsultDialog(example)
    # the question is built on a worker thread: the window shows that it is being prepared, and nothing can be copied yet
    assert dialog.question.toPlainText() == ConsultDialog.PREPARING and not dialog.copy_button.isEnabled()
    assert dialog.take("{}").startswith("The question is still being prepared")
    _prepared(app, dialog)
    heard = []
    dialog.suggested.connect(heard.append)
    # the example was compared: the dialog asks the 1-pass multimodal question (consult.quick_prepare)
    text = dialog.question.toPlainText()
    assert text == consult.quick_prepare(example.controller)["text"] and text.startswith("The attached pictures show the NMR spectra")
    assert dialog.pictures and all(p.is_file() for p in dialog.pictures)
    dialog.copy_pictures()
    assert len(QGuiApplication.clipboard().mimeData().urls()) == len(dialog.pictures)
    assert dialog.look == 2 and dialog.question.isReadOnly()
    dialog.copy()
    assert QGuiApplication.clipboard().text() == dialog.question.toPlainText()
    dialog.use()
    assert dialog.status.text() == "Paste the reply first."
    dialog.reply.setPlainText("Sorry, I cannot see any spectra.")
    dialog.use()
    assert dialog.status.text() == "Nothing in this reply could be used: it holds no complete compounds table." and not heard

    # a reply that proposes structures: they are listed with what the reply said of them
    reply = _proposing(("(Z)-Cinnamic acid", "OC(=O)/C=C\\c1ccccc1", "1H 6.94 d and 5.94 d, J 12.6"), ("Benzoic acid", "OC(=O)c1ccccc1", "1H 8.08 m"))
    dialog.reply.setPlainText(reply)
    dialog.use()
    _wait(app, lambda: heard)
    (added,), listed = heard, {item["id"]: item for item in example.structures()}
    assert sorted((listed[key]["name"], listed[key]["origin"], listed[key]["note"]) for key in added) == [
        ("(Z)-Cinnamic acid", "suggested by the consultation", "1H 6.94 d and 5.94 d, J 12.6"),
        ("Benzoic acid", "suggested by the consultation", "1H 8.08 m")]
    record = example.store.list("consultation")[-1]   # beside the one the example ships with
    assert len(example.store.list("consultation")) == 2 and record["model"] is None and record["seconds"] is None and record["candidate_ids"] == added
    assert record["question"].startswith("The attached pictures show the NMR spectra") and record["two_pass"]["replies"] == [reply]
    assert dialog.result() == ConsultDialog.DialogCode.Accepted


def test_a_pasted_reply_with_a_wildcard_structure_keeps_the_others_and_an_error_is_one_sentence(app, example, tmp_path, monkeypatch):
    """A lab tester's reply held one structure with a query atom: the others are listed, and nothing reaches the window as a traceback."""
    dialog = _prepared(app, ConsultDialog(example))
    heard = []
    dialog.suggested.connect(heard.append)
    dialog.reply.setPlainText(_proposing(("Benzoic acid", "OC(=O)c1ccccc1", "1H 8.08 m"), ("an aryl", "*c1ccccc1", "7.3 m"),
                                         ("Methyl acetate", "COC(C)=O", "3.67 s and 2.05 s")))
    dialog.use()
    _wait(app, lambda: heard)
    (added,) = heard
    assert [item["name"] for item in example.structures() if item["id"] in added] == ["Benzoic acid", "Methyl acetate"]
    new = Session(tmp_path / "new.rnmr")   # nothing compared yet: the question is a first look, answered with structures
    try:
        new.add_structure("O=Cc1ccccc1")
        again = _prepared(app, ConsultDialog(new))
        monkeypatch.setattr(consult, "suggest", lambda *arguments: (_ for _ in ()).throw(RuntimeError("a fault deep in the app")))
        again.reply.setPlainText(REPLY)
        again.use()
        _wait(app, lambda: again.weighing is None)
        assert again.status.text().startswith("This reply could not be used") and "fault" not in again.status.text()
        assert again.reply.toPlainText() == REPLY and again.result() != ConsultDialog.DialogCode.Accepted   # the pasted text stays
    finally:
        new.close()


def test_ask_where_this_came_from_by_copy_and_paste_keeps_the_account_with_the_experiment(app, example):
    oxide = next(item["id"] for item in example.structures() if item["name"] == "Phosphine oxide")
    dialog = ExplainDialog(example, oxide)
    heard = []
    dialog.explained.connect(heard.append)
    assert dialog.question.toPlainText() == consult.explain_question(example.store, oxide) and dialog.windowTitle() == "Ask where this came from"
    dialog.reply.setPlainText("I am not sure.")
    dialog.use()
    assert dialog.status.text() == "No way for this structure to form could be read from the reply." and not heard
    dialog.reply.setPlainText(FORMATION)
    dialog.use()
    assert heard == [oxide] and consult.formations(example.store)[oxide]["from"] == ["C4", "C1", "water"]
    assert consult.formations(example.store)[oxide]["model"] is None and dialog.result() == ExplainDialog.DialogCode.Accepted


def test_on_the_start_page_the_setup_card_folds_to_a_switch_once_a_route_is_chosen(app, no_stored_credentials):
    setting = ConsultSetting(folds=True)
    setting.show()
    assert setting.card.isVisible() and not setting.line.isVisible() and not setting.open_button.isVisible()   # a new user: the full card
    assert setting.heading.isVisible() and setting.heading.text() == "Set up the LLM"
    assert setting.missing.text().startswith("Choose how the LLM is consulted") and not setting.pages.isVisible()
    assert not setting.buttons["key"].isVisible()                        # the two option cards stand for the routes
    setting.options["paste"].clicked.emit()
    assert setting.line.isVisible() and not setting.card.isVisible() and setting.segments["paste"].isChecked()
    said = "Consultation: by copy and paste"
    assert setting.said == said and not setting.key_link.isVisible()

    later = ConsultSetting(folds=True)   # the next time the page is built: the switch alone
    later.show()
    assert later.line.isVisible() and not later.card.isVisible() and later.said == said
    later.change()
    assert later.card.isVisible() and not later.line.isVisible() and later.open_button.isVisible() and not later.missing.isVisible()
    later.open_button.click()
    assert later.line.isVisible() and not later.card.isVisible()
    later.explain.click()                                                # the (i): what each route does
    assert later.popover.isVisible() and consult_widgets.BY_HAND in consult_widgets.ROUTES_TEXT
    later.popover.hide()
    assert consult_widgets.route_line() == said


def test_the_key_route_folds_only_once_a_key_is_stored(app, no_stored_credentials):
    setting = ConsultSetting(folds=True)
    setting.show()
    setting.buttons["paste"].click()
    setting.segments["key"].click()                                     # on the switch: no key yet, so the card opens again
    assert setting.card.isVisible() and not setting.line.isVisible() and setting.pages.isVisible()
    assert setting.missing.text().startswith("API key is chosen, but no key is stored yet")
    assert setting.options["key"].property("selected") == "true"
    assert consult_widgets.route_line() == "Consultation: no key stored" and consult_widgets.route_line("key") == "Consultation: with the LLM"
    setting.key.setText("sk-ant-api03-test-key")
    setting.save()
    assert setting.line.isVisible() and setting.said == "Consultation: with the LLM" and setting.key_link.isVisible()
    setting.key_link.click()
    setting.remove()
    assert setting.card.isVisible() and not setting.line.isVisible()
    again = ConsultSetting(folds=True)
    again.show()
    assert again.card.isVisible() and not again.line.isVisible()        # "With my API key" without a key is not settled


def test_a_route_chosen_elsewhere_is_recorded_and_shown_when_the_setting_comes_back_into_view(app, no_stored_credentials):
    setting = ConsultSetting(folds=True)
    setting.show()
    assert setting.card.isVisible()                      # nothing chosen yet
    setting.hide()
    consult_widgets.choose("paste")                      # the control beside "Automatically analyze"
    assert consult_widgets.chosen() == consult_widgets.mode() == "paste"
    setting.show()
    assert setting.line.isVisible() and setting.said == "Consultation: by copy and paste" and setting.buttons["paste"].isChecked()
    consult_widgets.choose("key")
    assert consult_widgets.mode() == "paste" and consult_widgets.route_line() == "Consultation: no key stored"
    with pytest.raises(ValueError, match="A route is one of"):
        consult_widgets.choose("fallback")


def test_the_card_shows_this_month_s_spending_and_keeps_a_monthly_limit(app, monkeypatch, no_stored_credentials):
    consult._record_cost({"request_id": "r", "input_tokens": 1300, "output_tokens": 700}, "x" * 2400)
    consult._record_cost({"request_id": "r", "input_tokens": 1500, "output_tokens": 2400, "look": 2}, "x" * 2900)
    setting = ConsultSetting()
    assert setting.spending.text() == "This month: 2 calls, $0.15"
    assert setting.spending.toolTip() == "This month: 2 calls, $0.15 · 1 first look, 1 second look"
    assert setting.limit_box.value() == 0 and setting.limit_box.text() == "no limit" and not consult_widgets.over_limit()
    setting.limit_box.setValue(0.10)
    assert consult_widgets.limit() == pytest.approx(.10) and consult_widgets.over_limit()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: asked.append(args[2]) or QMessageBox.StandardButton.No)
    assert not consult_widgets.confirm_spend(None, "about 4–8 cents")
    assert asked[0] == ("This month: 2 calls, $0.15, which reaches the limit of $0.10 you set. Send this question anyway? "
                        "It costs about 4–8 cents.")
    setting.limit_box.setValue(0)
    assert consult_widgets.confirm_spend(None) and len(asked) == 1   # under no limit nothing is asked


def test_the_analysis_estimate_runs_on_a_worker_thread_beside_the_session_and_is_kept_per_revision(app, example):
    import threading
    import time
    got = {}
    worker = threading.Thread(target=lambda: got.update(consult.analysis_estimate(example.path)))
    worker.start()
    example.structures()                         # the window keeps reading its own session meanwhile
    worker.join(30)
    assert got["words"].startswith("about ") and got == consult_widgets.analysis_estimate(example.store)
    started = time.perf_counter()
    again = consult.analysis_estimate(example.path)
    assert again == got and time.perf_counter() - started < .1   # the same state: kept, not built again
    example.add_structure("CCO", "Ethanol")      # a new revision: built again, and only the latest is kept
    assert consult.analysis_estimate(example.path)["words"].startswith("about ") and len(consult._ESTIMATES) == 1


def test_the_window_works_out_the_estimate_in_a_process_of_its_own(app, example):
    """Built on a thread of the window's process, the estimate held the interpreter lock in pieces of up to 0.6 s:
    the window's estimate comes from the analysis process's code, the same as worked out here."""
    import json
    from reactionnmr.ui.workbench import runner
    assert runner.estimate(example.path) == json.loads(json.dumps(consult.analysis_estimate(example.path)))   # tuples come as lists


def test_the_analysis_estimate_never_recreates_a_deleted_experiment(tmp_path):
    from reactionnmr.ui.workbench import runner
    gone = tmp_path / "deleted.rnmr"
    with pytest.raises(FileNotFoundError, match="No experiment is kept in"):
        consult.analysis_estimate(gone)
    with pytest.raises(FileNotFoundError, match="No experiment is kept in"):
        runner.estimate(gone)
    assert not gone.exists()


def test_a_picture_of_a_spectrum_is_offered_with_a_key_read_and_added_marked_as_read(app, example, no_stored_credentials, isolated_settings, tmp_path):
    import threading
    from types import SimpleNamespace

    from PySide6.QtGui import QColor, QImage

    reply = (Path(__file__).parents[1] / "fixtures" / "consult" / "picture_reply.json").read_text(encoding="utf-8")

    class Stream:
        request_id = "req_picture"
        final = SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5", usage=SimpleNamespace(input_tokens=1650, output_tokens=900))
        text_stream = [reply]

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def get_final_message(self):
            return self.final

        def close(self):
            pass

    no_stored_credentials["anthropic"] = "sk-ant-test"
    consult_widgets.choose("key")
    sent = []
    client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **request: sent.append(request) or Stream()))
    dialog = PictureDialog(example, client=client)
    assert not dialog.read_button.isEnabled() and dialog.cost.text().startswith("Reading one picture costs about ")
    image = QImage(2400, 1200, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert dialog.take(image) and dialog.read_button.isEnabled()
    picture, media = dialog.picture
    assert media == "image/png" and QImage.fromData(picture).width() == 1568   # shrunk to the size the model reads at
    dialog.name.setText("From the SI")
    imported = []
    example.imported.connect(imported.append)
    dialog.read()
    deadline = threading.Event()
    for _ in range(100):
        app.processEvents()
        if dialog.outcome is not None:
            break
        deadline.wait(.05)
    assert len(sent) == 1 and not dialog.add_button.isHidden() and dialog.read_button.isHidden() and "read 8 peaks" in dialog.status.text()
    dialog.add()
    for _ in range(200):
        app.processEvents()
        if imported:
            break
        deadline.wait(.05)
    added, = imported
    spectrum, = added["experiment_ids"]
    assert [item["name"] for item in example.experiments(added["timepoint_id"]) if item["id"] == spectrum] == ["From the SI (read from a picture)"]


def _stream(text, model="claude-fable-5-2"):
    from types import SimpleNamespace

    class Stream:
        request_id = "req_signals"
        final = SimpleNamespace(stop_reason="end_turn", model=model, usage=SimpleNamespace(input_tokens=3000, output_tokens=1500))
        text_stream = [text]

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def get_final_message(self):
            return self.final

        def close(self):
            pass

    return Stream()


def _prepared(app, dialog):
    """The dialog once its question is built (a worker thread builds it)."""
    for _ in range(12):
        _wait(app, lambda: dialog.look is not None)
    assert dialog.look is not None and dialog.copy_button.isEnabled()
    return dialog


def _wait(app, done):
    import threading
    pause = threading.Event()
    for _ in range(200):
        app.processEvents()
        if done():
            return
        pause.wait(.05)


def test_ask_about_these_signals_gathers_right_clicked_signals_asks_with_a_key_and_keeps_a_structure(app, example, no_stored_credentials, isolated_settings):
    from types import SimpleNamespace

    spectrum = consult.packet(example.store)["spectra"][0]["experiment_id"]
    assert not consult_widgets.asking(example)
    dialog = consult_widgets.ask_about(example, spectrum, {"ppm": 8.08, "ppm2": None})   # without a key: the single question
    no_stored_credentials["anthropic"] = "sk-ant-test"   # a key stored while it is open: it asks with the key, and
    consult_widgets.choose("key")                         # the next right-click still adds to it, not to a new chat
    again = consult_widgets.ask_about(example, spectrum, {"ppm": 5.94, "ppm2": None, "range": [5.90, 5.98]})
    assert consult_widgets.asking(example) and dialog.isVisible() and dialog.setting.isHidden()
    consult_widgets.ask_about(example, spectrum, {"ppm": 8.08, "ppm2": None})   # the same signal twice is asked about once
    assert again is dialog and [dialog.listing.item(row).text() for row in range(dialog.listing.count())] == [
        "Q1  1H 8.080 ppm", "Q2  1H 5.940 ppm"]
    assert dialog.cost.text() == "Ask shows what the question costs before anything is sent."   # nothing built yet
    sent = []
    dialog._client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **request: sent.append(request) or _stream(REPLY_SIGNALS)))
    dialog.typed.setText("is this a vinyl?")
    dialog.ask()   # the first press prepares the question on a worker thread and shows its cost
    _wait(app, lambda: dialog.prepared is not None)
    assert not sent and dialog.ask_button.text().startswith("Send, about ") and "a guess" in dialog.cost.toolTip()
    dialog.ask()
    _wait(app, lambda: dialog.outcome is not None)
    assert len(sent) == 1 and sent[0]["messages"][0]["content"].endswith("THE CHEMIST ASKS\nis this a vinyl?")
    record, = example.store.list(consult.SIGNALS_KIND)
    assert record["asked"] == "is this a vinyl?" and record["status"] == "answered" and dialog.record_id == record["id"]
    shown = " ".join(label.text() for label in dialog.answer.findChildren(QLabel))
    assert "Q2 is not a vinyl group" in shown and "cis CH=CH of a cinnamate" in shown and "Methyl (Z)-cinnamate" in shown   # C3 by name
    assert set(dialog.keep_buttons) == {item["smiles"] for item in record["structures"]}   # the wildcard and the listed ester are left out
    benzoic = consult._canonical("OC(=O)c1ccccc1")
    kept = []
    dialog.kept.connect(kept.append)
    dialog.keep_buttons[benzoic][0].click()
    listed = {item["id"]: item for item in example.structures()}
    assert len(kept) == 1 and listed[kept[0]]["name"] == "Benzoic acid" and listed[kept[0]]["kept"]
    assert listed[kept[0]]["origin"] == consult.ORIGIN and consult.said(example.store)[kept[0]]["forms_by"] == "air oxidation of benzaldehyde"
    assert dialog.keep_buttons[benzoic][0].text() == "Kept" and not dialog.keep_buttons[benzoic][0].isEnabled()
    dialog.reject()
    assert not consult_widgets.asking(example)
    assert record["route"] == "key"
    # reopened from the consultation panel's list: the answer as it was shown, with Kept where kept, nothing to send
    from reactionnmr.ui.workbench.next_steps import NextSteps
    steps = NextSteps(example)
    steps.list_questions()
    assert steps.asked.count() == 1 and steps.asked.item(0).text().startswith("1H 8.080 ppm, 1H 5.940 ppm: is this a vinyl?")
    opened, selected = [], []
    example.question_opened.connect(opened.append)
    example.peak_selected.connect(lambda experiment_id, peak: selected.append((experiment_id, peak)))
    steps.asked.itemClicked.emit(steps.asked.item(0))
    assert opened == [record["id"]] and selected[0][0] == spectrum and selected[0][1]["ppm"] == 8.08   # its signals selected
    shown_again = consult_widgets.open_asked(example, record["id"])
    again_text = " ".join(label.text() for label in shown_again.answer.findChildren(QLabel))
    assert "Q2 is not a vinyl group" in again_text and "Methyl (Z)-cinnamate" in again_text
    assert shown_again.ask_button.isHidden() and shown_again.reply.isHidden() and shown_again.typed.isReadOnly()
    assert shown_again.keep_buttons[benzoic][0].text() == "Kept" and shown_again.status.text().startswith("Asked ")
    assert [item["record_id"] for item in example.asked_marks(spectrum)] == [record["id"], record["id"]]
    shown_again.reject()


def test_ask_about_these_signals_by_copy_and_paste_and_without_a_key(app, example, no_stored_credentials, isolated_settings):
    spectrum = consult.packet(example.store)["spectra"][0]["experiment_id"]
    consult_widgets.choose("key")
    dialog = consult_widgets.SignalsDialog(example)   # no key stored: the setting is shown, the question can be copied
    dialog.add_signal(spectrum, {"ppm": 8.08, "ppm2": None})
    assert not dialog.setting.isHidden() and dialog.ask_button.isHidden() and not dialog.copy_button.isHidden()
    assert dialog.cost.text() == "No API key is stored: store one above to send the question, or copy it."
    consult_widgets.choose("paste")
    dialog._refresh()
    assert dialog.setting.isHidden() and dialog.ask_button.isHidden() and not dialog.reply.isHidden()
    dialog.reply.setPlainText(REPLY_SIGNALS)
    dialog.use()
    assert dialog.status.text().startswith("Copy the question first")
    dialog.copy()
    _wait(app, lambda: dialog.asked is not None)
    assert QGuiApplication.clipboard().text() == dialog.asked[0] and "Q1: spectrum S1" in dialog.asked[0]
    dialog.reply.setPlainText("I cannot tell.")
    dialog.use()
    assert dialog.status.text().startswith("Nothing could be read from this reply") and not example.store.list(consult.SIGNALS_KIND)
    dialog.reply.setPlainText(REPLY_SIGNALS)
    dialog.use()
    record, = example.store.list(consult.SIGNALS_KIND)
    assert record["model"] is None and record["cost"] is None and [item["signal"] for item in record["signals"]] == ["Q1"]
    assert consult._canonical("OC(=O)c1ccccc1") in dialog.keep_buttons   # Q2 of the reply was not asked about here
    assert record["route"] == "paste" and record["listed"]   # kept the moment the reply was read
    shown_again = consult_widgets.open_asked(example, record["id"])
    assert shown_again.reopened and shown_again.use_button.isHidden() and consult._canonical("OC(=O)c1ccccc1") in shown_again.keep_buttons
    shown_again.reject()


def test_a_question_without_a_signal_about_a_compound_offers_examples_and_sends_what_it_is_about(app, example, no_stored_credentials, isolated_settings):
    """A question is asked with no peak selected, with example questions on offer; a compound's "Ask a question"."""
    consult_widgets.choose("paste")
    asked = []
    consult_widgets.relay().asked.connect(lambda session, about: asked.append((session, about)))
    about = {"kind": "compound", "title": "Benzaldehyde", "name": "Benzaldehyde", "text": "Benzaldehyde (O=Cc1ccccc1)"}
    consult_widgets.request_question(example, about)
    assert asked == [(example, about)]
    dialog = consult_widgets.SignalsDialog(example, about=about)
    assert dialog.listing.isHidden() and not dialog.copy_button.isEnabled()   # nothing to ask yet
    picks = [action.text() for action in dialog.examples.menu().actions()]
    assert "Why is it Benzaldehyde and not another isomer?" in picks
    dialog.typed_example("Why is it Benzaldehyde and not another isomer?")
    assert dialog.copy_button.isEnabled()
    dialog.copy()
    _wait(app, lambda: dialog.asked is not None)
    text = dialog.asked[0]
    assert "NO SIGNAL WAS CHOSEN" in text and "THE QUESTION IS ABOUT\nBenzaldehyde (O=Cc1ccccc1)" in text
    assert "THE SIGNALS ASKED ABOUT" not in text and text.rstrip().endswith("Why is it Benzaldehyde and not another isomer?")
    dialog.reject()


def test_a_picture_reading_that_is_closed_without_adding_it_goes_on_the_ledger(app, example, no_stored_credentials, isolated_settings):
    dialog = PictureDialog(example)
    dialog.outcome = {"status": "answered", "request_id": "req_picture", "model": "claude-opus-5-5",
                      "input_tokens": 1650, "output_tokens": 900}
    before = len(consult.calls())
    dialog.reject()
    made = consult.calls()
    assert len(made) == before + 1 and made[-1]["kind"] == "picture" and made[-1]["dollars"] > 0


def test_a_picture_of_a_spectrum_by_copy_and_paste_shows_the_question_reads_the_reply_and_adds_it(app, example, no_stored_credentials, isolated_settings):
    """Everything works just as well with the copy and paste mode."""
    import threading

    from PySide6.QtGui import QColor, QImage

    from reactionnmr import spectrum_picture

    consult_widgets.choose("paste")   # no key needed
    dialog = PictureDialog(example)
    assert dialog.by_hand and dialog.question.toPlainText() == spectrum_picture.PASTE_QUESTION and dialog.read_button.text() == "Use the reply"
    dialog.read()
    assert dialog.status.text() == "Add the picture first: it is kept with the spectrum."
    image = QImage(800, 400, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert dialog.take(image)
    dialog.read()
    assert dialog.status.text() == "Paste the reply first."
    dialog.reply.setPlainText((Path(__file__).parents[1] / "fixtures" / "consult" / "picture_reply.json").read_text(encoding="utf-8"))
    dialog.read()
    assert not dialog.add_button.isHidden() and dialog.status.text().startswith("The reply read 8 peaks")
    imported = []
    example.imported.connect(imported.append)
    dialog.add()
    pause = threading.Event()
    for _ in range(200):
        app.processEvents()
        if imported:
            break
        pause.wait(.05)
    added, = imported
    assert any(item["name"].endswith("(read from a picture)") for item in example.experiments(added["timepoint_id"]))
    assert consult.calls() == []   # nothing was sent from here, so nothing is billed


def _quick_reply(label, word="Likely", **beside):
    return json.dumps({"findings": "Mainly the cinnamate.", "unit": label, "ruled_out": [], "ledger": [], "next_experiment": "a COSY",
                       "compounds": [{"label": label, "word": word, "amount": 1.0, "why": "its 10.0 s"}], **beside})


def test_by_copy_and_paste_quick_analysis_is_one_question_and_one_pasted_reply(app, example):
    """One question with the spectrum pictures, by key or by copy and paste alike."""
    from reactionnmr.ui.workbench.runner import Consulting
    assert not hasattr(consult_widgets, "tool_look") and not hasattr(Consulting(example, "key"), "tools")
    dialog = _prepared(app, ConsultDialog(example))
    heard = []
    dialog.suggested.connect(heard.append)
    assert '"more_requests"' in dialog.question.toPlainText() and dialog.pictures
    dialog.reply.setPlainText("Sorry, I cannot.")
    dialog.use()
    assert dialog.status.text() == "Nothing in this reply could be used: it holds no complete compounds table." and not heard
    label = consult.packet(example.store)["listed"][0]["label"]
    dialog.reply.setPlainText(_quick_reply(label, ledger=[{"signal": "S1 2.17", "is": "a sideband"}]))
    dialog.use()
    _wait(app, lambda: heard)
    record = example.store.list("consultation")[-1]
    assert record["two_pass"]["more_requests"] == [] and record["two_pass"]["next_experiment"] == "a COSY"
    assert record["judged"][0]["word"] == "Likely" and dialog.result() == ConsultDialog.DialogCode.Accepted


def test_by_copy_and_paste_a_reply_that_asks_for_measurements_gets_them_and_one_more_paste(app, example):
    """The extra round of the key route works by copy and paste too;
    only beside an answer, naming the word it would change."""
    dialog = _prepared(app, ConsultDialog(example))
    heard = []
    dialog.suggested.connect(heard.append)
    label = consult.packet(example.store)["listed"][0]["label"]
    first = _quick_reply(label, more_requests=[{"tool": "zoom_1h", "arguments": {"spectrum": "S1", "low_ppm": 2.1, "high_ppm": 2.25},
                                               "would_change": f"{label} Likely to Found"}])
    dialog.reply.setPlainText(first)
    dialog.use()
    assert dialog.status.text() == "Making the measurements the reply asked for…"   # off the window's thread
    _wait(app, lambda: dialog.question.toPlainText().startswith("The app made the measurements"))
    assert dialog.question.toPlainText() == consult.quick_second(example.controller, first) and "S1 1H, 2.100 to 2.250 ppm:" in dialog.question.toPlainText()
    assert dialog.status.text().startswith("The app's measurements are above") and not heard and dialog.reply.toPlainText() == ""
    dialog.reply.setPlainText(_quick_reply(label, "Found", next_experiment="an HMBC"))
    dialog.use()
    _wait(app, lambda: heard)
    record = example.store.list("consultation")[-1]
    assert record["two_pass"]["more_requests"][0]["tool"] == "zoom_1h" and record["two_pass"]["next_experiment"] == "an HMBC"
    assert record["two_pass"]["replies"][0] == first and "The app made the measurements" in record["question"]
    assert record["judged"][0]["word"] == "Found" and dialog.result() == ConsultDialog.DialogCode.Accepted


def test_an_answer_about_a_signal_gives_each_proposal_a_keep_or_a_reason_also_reopened(app, example, no_stored_credentials, isolated_settings):
    """A question about a peak got an answer that proposed a structure, and no Keep button was shown. Each structure it
    named has a Keep or says why not: already listed (with a link that shows it), set aside beyond the two shown
    (Keep under "Other structures it proposed"), unreadable; a compound named in words only offers the name search."""
    from PySide6.QtWidgets import QLabel
    spectrum = consult.packet(example.store)["spectra"][0]["experiment_id"]
    consult_widgets.choose("paste")
    dialog = consult_widgets.SignalsDialog(example)
    dialog.add_signal(spectrum, {"ppm": 8.08, "ppm2": None})
    dialog.add_signal(spectrum, {"ppm": 3.80, "ppm2": None})
    nothing = dialog.keep(consult._canonical("CCOC(=O)c1ccccc1"))      # before any answer is kept: said, not silent
    assert nothing is None and dialog.status.text().startswith("Nothing was kept: this answer is not saved")
    dialog.copy()
    _wait(app, lambda: dialog.asked is not None)
    listed = dialog.asked[3]["listed"][0]                              # a compound already in the list, by its label
    named = {item["id"]: item for item in example.structures()}[listed["id"]]
    dialog.reply.setPlainText(json.dumps({"signals": [
        {"signal": "Q1", "likely": "a benzoyl CH", "listed": [], "confirm_by": "", "structures": [
            {"smiles": "OC(=O)c1ccccc1", "name": "Benzoic acid"}, {"smiles": "COC(=O)c1ccccc1", "name": "Methyl benzoate"},
            {"smiles": "CCOC(=O)c1ccccc1", "name": "Ethyl benzoate"}, {"smiles": "C1CC(", "name": "A broken ring"},
            {"smiles": named["smiles"], "name": "the listed one"}]},
        {"signal": "Q2", "likely": "anisole", "listed": [], "confirm_by": "", "structures": []}]}))
    dialog.use()
    ethyl = consult._canonical("CCOC(=O)c1ccccc1")

    def shown(where):
        return [label.text() for label in where.findChildren(QLabel)]

    for view in (dialog, consult_widgets.open_asked(example, dialog.record_id)):   # as answered, and reopened from its "?"
        texts = shown(view)
        assert ethyl in view.keep_buttons                                          # set aside, with a Keep below
        assert any("Other structures it proposed" in text for text in texts)
        assert any(re.search(r"Ethyl benzoate \(\d+\)</b>, set aside beyond the two shown", text) for text in texts)   # numbered: in the bank
        assert any("A broken ring</b>. Nothing to keep: the structure it wrote could not be read" in text for text in texts)
        already = next(label for label in view.findChildren(QLabel) if label.text().startswith("Already listed:"))
        assert named["name"] in already.text()
        focused = []
        example.select_structure("")                                              # selected anew each time
        example.structure_selected.connect(focused.append)
        already.linkActivated.emit("show")
        assert focused[-1] == named["id"]
        find = next(label for label in view.findChildren(QLabel) if "Find this structure" in label.text())
        assert "anisole" in find.text()
    editor = dialog.find_structure("anisole")                                 # the name search, filled in
    assert editor.search.field.text() == "anisole"
    editor.reject()
    kept = dialog.keep(ethyl)                                                  # an alternative can be kept
    assert kept and next(item for item in example.structures() if item["id"] == kept)["smiles"] == ethyl
    assert dialog.status.text().startswith("Kept.")
    dialog.reject()


def test_an_answer_names_compounds_by_their_bank_numbers_and_adds_what_it_proposes_to_the_bank(app, example, no_stored_credentials, isolated_settings):
    """Every structure in the bank has a number, a reply gives it in parentheses each time it names the compound,
    and a structure a reply refers to is in the bank.
    The question lists each compound by label, name and number and asks for "name (n)"; a proposed structure is
    listed as a suggestion (Keep or Dismiss in the bank) and its "(new)" becomes its number."""
    from PySide6.QtWidgets import QLabel
    spectrum = consult.packet(example.store)["spectra"][0]["experiment_id"]
    consult_widgets.choose("paste")
    dialog = consult_widgets.SignalsDialog(example)
    dialog.add_signal(spectrum, {"ppm": 8.08, "ppm2": None})
    dialog.copy()
    _wait(app, lambda: dialog.asked is not None)
    text, listed = dialog.asked[0], dialog.asked[3]["listed"][0]
    named = {item["id"]: item for item in example.structures()}[listed["id"]]
    assert consult.NAMING in text and f"{listed['label']} = {named['name']} ({named['number']}): " in text
    assert listed["label"] == f"C{named['number']}"
    dialog.reply.setPlainText(json.dumps({"answer": "Benzoic acid (new) gives it, not the ester.", "signals": [
        {"signal": "Q1", "likely": "the ortho CH of benzoic acid (new)", "listed": [listed["label"]], "confirm_by": "", "structures": [
            {"smiles": "OC(=O)c1ccccc1", "name": "Benzoic acid", "explains": "1H 8.08"}]}]}))
    dialog.use()
    acid = next(row for row in example.structures() if row["smiles"] == consult._canonical("OC(=O)c1ccccc1"))
    assert not acid["kept"] and acid["origin"] == consult.ORIGIN and acid["number"] > named["number"]
    for view in (dialog, consult_widgets.open_asked(example, dialog.record_id)):   # as answered, and reopened
        texts = [label.text() for label in view.findChildren(QLabel)]
        assert any(f"Benzoic acid ({acid['number']}) gives it" in text for text in texts)
        assert any(f"benzoic acid ({acid['number']})" in text for text in texts)   # the name as written, its number added
        assert any(f"could give it: {named['name']} ({named['number']})" in text for text in texts)
        assert [button.text() for button in view.keep_buttons[acid["smiles"]]] == ["Keep"]   # in the bank, not kept yet
    assert not next(item for item in consult.questions_asked(example.store) if item["id"] == dialog.record_id)["stale"]
    dialog.reject()


def test_a_notebook_page_is_read_reviewed_beside_the_picture_and_nothing_leaves_until_the_chemist_accepts(
        app, no_stored_credentials, isolated_settings):
    """A scheme from an image or a screenshot of a lab notebook page. A made-up page's reply, from a
    stand-in client: what could not be turned into a structure with confidence is flagged and blocks Use this scheme."""
    import threading
    from types import SimpleNamespace

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QImage

    from reactionnmr import batch, scheme_picture
    from reactionnmr.ui.workbench.consult_widgets import SchemePictureDialog, keep_scheme_text

    reply = (Path(__file__).parents[1] / "fixtures" / "consult" / "scheme_picture_reply.json").read_text(encoding="utf-8")

    class Stream:
        request_id = "req_page"
        final = SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5", usage=SimpleNamespace(input_tokens=1700, output_tokens=1200))
        text_stream = [reply]

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def get_final_message(self):
            return self.final

        def close(self):
            pass

    no_stored_credentials["anthropic"] = "sk-ant-test"
    consult_widgets.choose("key")
    sent = []
    dialog = SchemePictureDialog(client=SimpleNamespace(messages=SimpleNamespace(stream=lambda **request: sent.append(request) or Stream())))
    assert "only the picture is sent to your LLM provider, under your key" in dialog.findChildren(QLabel)[0].text()
    assert dialog.cost.text().startswith("Reading one picture costs about ") and dialog.read_button.text() == "Read the page"
    image = QImage(1200, 900, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert dialog.take(image) and dialog.review.isHidden()
    chosen = []
    dialog.chosen.connect(chosen.append)
    dialog.read()
    pause = threading.Event()
    for _ in range(100):
        app.processEvents()
        if dialog.outcome is not None:
            break
        pause.wait(.05)
    assert len(sent) == 1 and sent[0]["messages"][0]["content"][1]["text"] == scheme_picture.ASK
    table = dialog.table
    assert not dialog.review.isHidden() and table.rowCount() == 6 and dialog.view.parentWidget() is dialog.review.parentWidget()
    checks = [table.item(row, dialog.CHECK).text() for row in range(6)]
    assert checks[0] == "Name and structure agree." and checks[2] == "Found by its name."
    assert checks[1].startswith("Settle this: Read from the name without certainty") and checks[5].startswith("Settle this: No structure")
    assert not table.item(0, dialog.DRAWING).data(Qt.ItemDataRole.DecorationRole).isNull()        # the structure the app would list, drawn
    assert not dialog.add_button.isEnabled() and dialog.status.text().startswith("2 compounds still to settle")
    assert chosen == [] and consult.calls() == []                                    # nothing taken, nothing billed yet
    assert checks[1].endswith("Click here once it is right.")
    table.itemClicked.emit(table.item(1, dialog.CHECK))                                         # the chemist confirms the ylide
    assert table.item(1, dialog.CHECK).text() == "As you wrote it." and not dialog.add_button.isEnabled()
    table.item(5, dialog.USE).setCheckState(Qt.CheckState.Unchecked)                          # and leaves the unreadable one out
    table.item(5, dialog.SMILES).setText("")
    dialog._usable()
    assert dialog.add_button.isEnabled()
    table.item(4, dialog.AMOUNT).setText("0.20 mmol")                                            # every field can be changed
    dialog.fields["temperature"].setText("0 °C to rt")
    dialog.add()
    text, = chosen
    read = batch.read_scheme(text)
    assert [item["name"] for item in read["compounds"]] == ["benzaldehyde", "Ph3P=CHCO2Me", "DCM", "methyl cinnamate", "TMB"]
    assert read["conditions"].startswith("0 °C to rt; 16 h") and batch.standard_mmol(read["conditions"]) == .2
    assert [call["kind"] for call in consult.calls()] == ["picture"]                 # billed once, when used
    assert keep_scheme_text(text, isolated_settings).parent.name == "Wittig test page (read from a picture)"


def test_a_notebook_page_by_copy_and_paste_reads_the_pasted_reply_into_the_same_review(app, isolated_settings):
    from PySide6.QtGui import QColor, QImage

    from reactionnmr import scheme_picture
    from reactionnmr.ui.workbench.consult_widgets import SchemePictureDialog

    consult_widgets.choose("paste")
    dialog = SchemePictureDialog()
    assert dialog.by_hand and dialog.question.toPlainText() == scheme_picture.PASTE_QUESTION
    image = QImage(600, 400, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    dialog.take(image)
    dialog.reply.setPlainText((Path(__file__).parents[1] / "fixtures" / "consult" / "scheme_picture_reply.json").read_text(encoding="utf-8"))
    dialog.read()
    assert dialog.table.rowCount() == 6 and not dialog.add_button.isEnabled() and dialog.outcome["model"] is None
    dialog.reject()
    assert consult.calls() == []                                                     # nothing was sent from here


def test_a_question_scrolls_in_a_low_pane_with_its_reply_box_and_use_this_reply_on_one_line(app, example, no_stored_credentials, isolated_settings):
    """The Ask Claude pane was cut off at the bottom of a laptop's screen, Use this reply under the
    taskbar: the question asked the window for 396 px at least. Now it scrolls, and copy and paste reads as two steps."""
    consult_widgets.choose("paste")
    dialog = consult_widgets.SignalsDialog(example)
    assert dialog.minimumSizeHint().height() < 120
    assert dialog.body_scroll.widget().isAncestorOf(dialog.use_button)
    dialog.show()
    app.processEvents()
    assert dialog.copy_button.parentWidget() is dialog.typed.parentWidget()        # the field and Copy the question together
    assert abs(dialog.use_button.geometry().bottom() - dialog.reply.geometry().bottom()) <= 2   # Use beside the reply
    assert dialog.rule.isHidden()                                                  # no answer yet: no line above it
    dialog.reject()



def test_each_role_shows_the_apps_model_and_takes_the_chemists_own(app, no_stored_credentials, isolated_settings):
    """The app chooses each part's default model from what the key can reach, and the chemist may
    change it; a Full analysis without a frontier model is warned of in Settings."""
    import json
    from reactionnmr import ai_services
    setting = ConsultSetting()
    assert setting.models.isHidden()                        # no key: nothing to choose from
    setting.key.setText("sk-parley-v1-abc")
    setting.save()
    consult_widgets._settings().setValue(ai_services.PREFIX + "listed/parley", json.dumps(
        ["claude-opus-5-5", "openai/gpt-6.2-sol", "google/gemini-4-neon"]))   # as the key's list would come back
    setting._show()
    assert not setting.models.isHidden() and not setting.no_frontier.isHidden()   # no frontier model on this key
    assert "runs on claude-opus-5-5" in setting.no_frontier.text()
    assert setting.role_model["quick"].currentText() == "The app's choice: claude-opus-5-5"
    assert setting.measured.isHidden()                      # a Claude model
    box = setting.role_model["full"]
    box.setCurrentIndex(box.findData("openai/gpt-6.2-sol"))
    box.activated.emit(box.currentIndex())
    assert ai_services.pick("full", "high")["model"] == "openai/gpt-6.2-sol" and not setting.measured.isHidden()
    effort = setting.role_effort["full"]
    effort.setCurrentIndex(effort.findData("medium"))
    effort.activated.emit(effort.currentIndex())
    assert ai_services.pick("full", "high")["effort"] == "medium"
    setting.service.setCurrentIndex(list(ai_services.PRESETS).index("custom"))
    assert not setting.address.isHidden() and not setting.service_row.isHidden()


def test_the_route_line_names_the_model_of_the_chosen_service(app, no_stored_credentials, isolated_settings):
    from reactionnmr import ai_services
    ai_services.choose("parley")
    assert consult_widgets.route_line("key") == "Consultation: with claude-fable-5-2 (MIT Parley)"


def test_quick_api_and_copy_paste_give_identical_results(app, tmp_path):
    """API Quick (consult.two_pass) and Copy-Paste (ConsultDialog) must send identical prompt text and identical
    spectrum PNG bytes, and applying the same JSON reply must yield identical Session structures, words, amounts,
    and spectrum assignments."""
    import base64
    from types import SimpleNamespace
    from reactionnmr import assignments

    s_api = Session.example(tmp_path / "api")
    s_paste = Session.example(tmp_path / "paste")
    try:
        for session in (s_api, s_paste):   # the example ships with a Full analysis, whose words and amounts would lead in the rows
            for record in session.store.list("detailed-analysis"):
                session.store.delete("detailed-analysis", record["id"])
        listed = consult.packet(s_api.store)["listed"]
        c1, c2 = listed[0]["label"], listed[1]["label"]
        reply = json.dumps({
            "findings": f"{c2} is the major product with minor {c1} and benzoic acid.",
            "scheme_differs": "",
            "unit": c2,
            "compounds": [
                {"label": c2, "name": listed[1]["name"], "smiles": listed[1]["smiles"],
                 "word": "Found", "amount": 1.0, "from": "3.80 s (3 H)", "why": "clear product signals",
                 "assignments": [{"nucleus": "1H", "shift": 3.80, "atoms": "OCH3"}]},
                {"label": c1, "name": listed[0]["name"], "smiles": listed[0]["smiles"],
                 "word": "Likely", "amount": 0.25, "from": "10.02 s (1 H)", "why": "residual aldehyde singlet",
                 "assignments": [{"nucleus": "1H", "shift": 10.02, "atoms": "CHO"}]},
                {"label": "", "name": "Benzoic acid", "smiles": "OC(=O)c1ccccc1",
                 "word": "Likely", "amount": 0.12, "from": "8.08 m (2 H)", "why": "oxidized byproduct",
                 "assignments": [{"nucleus": "1H", "shift": 8.08, "atoms": "ortho-ArH"}]},
            ],
            "ruled_out": [],
            "ledger": [{"signal": "S1 7.26", "is": "CDCl3 residual solvent"}],
            "next_experiment": "Run HMBC to confirm carbonyl shift.",
        })

        # 1. Run API Quick with a mocked stream capturing the exact multimodal request
        sent = []
        client = SimpleNamespace(messages=SimpleNamespace(
            stream=lambda **req: sent.append(req) or _stream(reply, model="claude-opus-5-5")))
        kept_api = consult.two_pass(s_api.controller, "sk-ant-test", client=client, session=s_api)
        assert kept_api is not None and kept_api["statuses"] == ["answered"]
        content_blocks = sent[0]["messages"][0]["content"]
        api_text = next(b["text"] for b in content_blocks if b["type"] == "text")
        api_pngs = [base64.standard_b64decode(b["source"]["data"]) for b in content_blocks if b["type"] == "image"]

        # 2. Run Copy-Paste ConsultDialog with the exact same reply
        dialog = _prepared(app, ConsultDialog(s_paste))
        paste_text = dialog.question.toPlainText()
        paste_pngs = [p.read_bytes() for p in dialog.pictures]

        # Exact input parity: identical prompt text and byte-for-byte identical PNGs
        assert paste_text == api_text
        assert len(paste_pngs) == len(api_pngs) and paste_pngs == api_pngs

        heard = []
        dialog.suggested.connect(heard.append)
        dialog.reply.setPlainText(reply)
        dialog.use()
        assert dialog.result() == ConsultDialog.DialogCode.Accepted
        assert len(heard) == 1

        # Exact output parity: identical structures (smiles, origin, word, ratio, source) and assignments
        def _summary(sess):
            rows = []
            for item in sess.structures():
                res = item.get("result") or {}
                rows.append((item["smiles"], item["origin"], res.get("word"), res.get("ratio"), res.get("source")))
            return sorted(rows, key=lambda r: (r[0] or "", r[1] or ""))

        assert _summary(s_paste) == _summary(s_api)
        # Verify Benzoic acid was added with Likely & ratio 0.12 in both
        for sess in (s_api, s_paste):
            ba = next(it for it in sess.structures() if it["smiles"] == consult._canonical("OC(=O)c1ccccc1"))
            assert ba["result"]["word"] == "Likely" and ba["result"]["ratio"] == pytest.approx(0.12)
        # Verify the spectrum assignments were credited identically in both
        asgn_api = sorted((a["peak"]["ppm"], a.get("source")) for a in assignments.from_analysis(s_api.store))
        asgn_paste = sorted((a["peak"]["ppm"], a.get("source")) for a in assignments.from_analysis(s_paste.store))
        assert asgn_paste == asgn_api and len(asgn_api) >= 1
    finally:
        s_api.close()
        s_paste.close()
