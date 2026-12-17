"""The structure bank and the editor on the shipped example: tiles, counts, details, keeping, assigning, and lighting
atoms and peaks."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPlainTextEdit, QVBoxLayout, QWidget

from reactionnmr.ui import theme
from reactionnmr.ui.workbench.session import Session
from reactionnmr.ui.workbench.structure_bank import (Claim, Details, Heading, StructureBank, marker_index, order_key,
                                                     reference_choices)
from reactionnmr.ui.workbench.structure_editor import StructureEditor, clipboard_structure, read_structures


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app)   # the real font and sizes: offscreen Qt starts with no font, and widths mean nothing without one
    return app


@pytest.fixture
def session(app, tmp_path, monkeypatch):
    """The shipped example. Its amounts are not measured again when it opens (``Session._measure_amounts`` starts a
    process of its own and announces new results half a minute into a test)."""
    monkeypatch.setattr(Session, "_measure_amounts", lambda self, screen=None: None)
    session = Session.example(tmp_path)
    yield session
    session.close()


@pytest.fixture
def bank(app, session):
    bank = StructureBank(session)
    bank.resize(400, 900)   # beside the spectra: narrow and tall
    bank.show()
    app.processEvents()
    yield bank
    bank.close()


def tile(bank, name):
    return next(tile for tile in bank.cards.values() if tile.row["name"] == name)


def select(app, bank, session, name):
    """Select a structure by name and return its details (built on the bank's next turn of the event loop, and again
    once its evidence table has been read on the session's worker thread)."""
    session.select_structure(next(row["id"] for row in session.structures() if row["name"] == name))
    evidence_read(app, session)
    return bank.details


def evidence_read(app, session):
    """Wait until every evidence table the session started reading on its worker thread has arrived and the bank has
    laid out the details made again with it (``Session.evidence_table(wait=False)``). On the cluster's Linux the layout
    of the details made again was not settled four turns later, and was 200 ms later."""
    def reads():
        return {key for key in session._cache if isinstance(key, tuple) and key[0] == "evidence pending"}
    before = reads()
    for _ in range(4):
        app.processEvents()
    for _ in range(3000):
        pending = [key for key in reads() if ("evidence", *key[1:]) not in session._cache]
        if not pending:
            break
        QTest.qWait(10)
    else:
        raise AssertionError(f"evidence tables still being read after 30 s: {pending}")
    if reads() - before:   # a table arrived since the call: the details were made again with it
        QTest.qWait(theme.PANEL_MS + 120)
    for _ in range(4):
        app.processEvents()


def faded(app):
    """Wait for a dismissed row to fade out and go."""
    QTest.qWait(theme.PANEL_MS + 120)
    for _ in range(3):
        app.processEvents()


def texts(widget):
    return [label.text() for label in widget.findChildren(QLabel)]


def click_atom(app, bank, atom):
    """Click an atom on the large drawing of the selected structure."""
    view = bank.details.view
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.atom_place(atom).toPoint())
    app.processEvents()


def consultation(session, candidate_id, **phrases):
    """Record what a consultation said of one structure, as ``consult.suggest`` keeps it."""
    session.store.put("consultation", {"id": "consultation-1", "created_at": "2026-11-21T19:30:00+00:00", "look": 1,
                                       "model": "claude-fable-5-2", "by_candidate": {candidate_id: phrases}})
    session.changed.emit("structures")


def test_an_empty_bank_says_how_structures_get_there(app, tmp_path):
    session = Session(tmp_path / "new.rnmr")
    bank = StructureBank(session)
    assert bank.cards == {} and bank.empty.text().startswith("No structures yet.")
    assert bank.bar.isHidden() and bank.details is None and bank.chips == {}
    session.close()


def test_a_tick_on_a_row_says_whether_its_compound_is_drawn_on_the_spectra(app, bank, session):
    shown = {row["name"]: row["shown"] for row in session.structures()}
    # what the full analysis found or called likely starts ticked
    assert {name for name, on in shown.items() if on} == {
        "N-alkyl N-tosyl amide", "O-alkyl N-tosyl imidate, (R*)", "Phosphine oxide", "Reduced azodicarboxylate", "4-phenylbutan-2-ol",
        "O-propyl N-tosyl cyclobutanecarboximidate", "N-propyl N-tosyl cyclobutanecarboxamide", "(E)-1-phenylbut-2-ene", "Water"}
    assert all(made.tick.isChecked() == shown[made.row["name"]] for made in bank.cards.values())
    tile(bank, "triphenylphosphine").tick.click()   # a click on the box, not on the row: nothing is selected
    for _ in range(3):
        app.processEvents()
    # it was not ticked (not found); the click ticks it
    assert session.selected_structure() == "" and tile(bank, "triphenylphosphine").tick.isChecked()
    assert [row["shown"] for row in session.structures() if row["name"] == "triphenylphosphine"] == [True]


def test_only_found_and_likely_compounds_start_on_the_spectra(app, bank, session, monkeypatch):
    """Every compound's marks at once is overwhelming; Found and Likely start shown, the rest not."""
    rows = session.structures()
    words = dict(zip([row["id"] for row in rows if row["listed"]], ["Found", "Likely", "Possibly", "Possibly (mass only)"]))
    real = session.result
    monkeypatch.setattr(session, "result", lambda candidate_id, timepoint_id=None: dict(
        real(candidate_id, timepoint_id) or {}, word=words.get(candidate_id, "Not found")))
    session._cache.clear()
    shown = {row["id"]: row["shown"] for row in session.structures() if row["listed"]}
    assert {key for key, on in shown.items() if on} == {key for key, word in words.items() if word in ("Found", "Likely")}


def test_a_click_on_the_open_card_closes_it_but_not_on_its_controls(app, bank, session):
    """Clicking the expanded card closes it, as clicking an open row does; its controls keep theirs."""
    name = "4-phenylbutan-2-ol"
    wanted = next(row["id"] for row in session.structures() if row["name"] == name)

    def click(widget, pos=None):
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=pos if pos is not None else widget.rect().center())
        for _ in range(3):
            app.processEvents()

    details = select(app, bank, session, name)
    click(details.view, details.view.atom_place(0).toPoint())          # an atom: assigning, the card stays open
    assert session.selected_structure() == wanted
    click(details.view, QPoint(1, 1))   # the drawing's background, no atom there
    assert session.selected_structure() == wanted
    assert details.role is not None and details.role.menu() is not None   # the Role menu's button
    details.role.menu().aboutToShow.connect(lambda: QTimer.singleShot(0, details.role.menu().close))
    click(details.role)
    assert session.selected_structure() == wanted
    click(details.name)                                                  # the heading: the card closes
    assert session.selected_structure() == ""
    details = select(app, bank, session, name)
    plain = next(label for label in details.findChildren(QLabel) if label.isVisible() and label.text()
                 and "<a " not in label.text() and not details.frame.isAncestorOf(label) and label is not details.name)
    click(plain)                                                         # its text: closes too
    assert session.selected_structure() == ""


def test_the_list_runs_found_likely_possibly_and_the_larger_ratio_first():
    def row(name, state=None, ratio=None, word=None):
        return {"name": name, "result": None if state is None else {"state": state, "ratio": ratio, "word": word}}
    rows = [row("unanalysed"), row("not found", "not_found"), row("found, small", "found", 0.2), row("tentative", "tentative", 3.0),
            row("found, no ratio", "found"), row("found, large", "found", 0.9), row("cannot tell apart", "apart"),
            row("likely", "tentative", 0.1, "Likely")]   # Claude's word for a tentative structure: after Found, before Possibly
    assert [item["name"] for item in sorted(rows, key=order_key)] == [
        "found, large", "found, small", "found, no ratio", "likely", "tentative", "cannot tell apart", "not found", "unanalysed"]


def test_the_list_is_in_sections_by_word_each_row_with_its_role_and_no_new_tag(app, bank):
    """Found items are listed first, then likely, and so on; the New tag and the pill-shaped words were
    confusing."""
    sections = [widget for widget in bank.keys if isinstance(widget, Heading)]
    assert [(heading.label.text(), heading.number.text()) for heading in sorted(sections, key=lambda widget: widget.y())] == [
        ("Found", "5"), ("Likely", "4"), ("Possibly", "6"), ("Not analyzed yet", "5"),
        ("Solvents and impurities", "1")]   # solvents and impurities last, whatever their word
    order = [made for made in sorted(bank.cards.values(), key=lambda made: made.y()) if made.row["result"]]   # the rows with a word
    assert [(made.row["name"], made.tag, made.word.text()) for made in order] == [
        ("N-alkyl N-tosyl amide", "product", "Found"), ("Phosphine oxide", "suggested (app)", "Found"),
        ("Reduced azodicarboxylate", "suggested (app)", "Found"),
        ("4-phenylbutan-2-ol", "starting material", "Likely"), ("O-propyl N-tosyl cyclobutanecarboximidate", "suggested (LLM)", "Likely"),
        ("N-propyl N-tosyl cyclobutanecarboxamide", "suggested (LLM)", "Likely"), ("(E)-1-phenylbut-2-ene", "other", "Likely"),
        ("N-sulfinyl-p-toluenesulfonamide", "starting material", "Possibly"), ("triphenylphosphine", "reagent", "Possibly"),
        ("Conjugate acid of the base", "suggested (app)", "Possibly"), ("Ir(ppy)2(dtbbpy)PF6", "other", "Possibly"),
        ("N-tosyl triphenylphosphine imide (Ph3P=N-Ts)", "suggested (Full analysis)", "Possibly"),
        ("(Z)-1-phenylbut-2-ene", "other", "Possibly"), ("Water", "other", "Likely")]
    assert all(made.word.property("role") == "word" for made in order)   # plain colored text, not a badge
    assert "New" not in texts(bank) and "new" not in bank.chips


def test_the_counts_say_what_was_found_and_each_is_a_filter(app, bank):
    assert {key: chip.text() for key, chip in bank.chips.items()} == {
        "found": "5 found", "likely": "5 likely", "tentative": "6 possibly", "not_found": "12 not found"}   # tentative and apart: one chip
    shown = len(bank.cards)
    bank.chips["tentative"].click()
    app.processEvents()
    assert sorted(made.row["name"] for made in bank.cards.values()) == [
        "(Z)-1-phenylbut-2-ene", "Conjugate acid of the base", "Ir(ppy)2(dtbbpy)PF6", "N-sulfinyl-p-toluenesulfonamide",
        "N-tosyl triphenylphosphine imide (Ph3P=N-Ts)", "triphenylphosphine"]
    assert bank.chips["tentative"].isChecked()
    bank.chips["tentative"].click()   # again: all of them
    app.processEvents()
    assert len(bank.cards) == shown == 19 and not any(chip.isChecked() for chip in bank.chips.values())


def test_the_counts_are_the_verdict_words_alone_and_what_was_not_checked_stands_last(app, bank, session):
    """The counts above the list are the verdict words alone (found, likely, possibly, not found), one set: labels
    of another kind (suggested, not checked, from NMR) are not among them, and what was not checked is a section
    at the end of the list."""
    rows = session.structures()
    unchecked = {"triphenylphosphine", "Water"}   # a reagent, and water: it stays with the solvents and impurities
    changed = [dict(row, result=dict(row["result"], state="not_checked", word="Not checked")) if row["name"] in unchecked else row
               for row in rows]
    session.structures = lambda: changed
    bank.refresh()
    for _ in range(3):
        app.processEvents()
    assert {chip.text().split(" ", 1)[1] for chip in bank.chips.values()} <= {
        "found", "likely", "possibly", "possibly (mass only)", "not found"}
    assert set(bank.chips) == {"found", "likely", "tentative", "not_found"} and bank.dismiss_action.isEnabled()
    sections = sorted((widget for widget in bank.keys if isinstance(widget, Heading)), key=lambda widget: widget.y())
    assert [(heading.label.text(), heading.number.text()) for heading in sections] == [
        ("Found", "5"), ("Likely", "4"), ("Possibly", "5"), ("Not analyzed yet", "5"), ("Solvents and impurities", "1"),
        ("Could not be checked", "1")]
    last = [made for made in bank.cards.values() if made.y() > sections[-1].y()]
    assert [made.row["name"] for made in last] == ["triphenylphosphine"]


def test_a_suggested_structure_is_the_chemists_only_once_kept(app, bank, session):
    assert "Keep" in tile(bank, "Conjugate acid of the base").links.text() and "Dismiss" in tile(bank, "Reduced azodicarboxylate").links.text()
    tile(bank, "Conjugate acid of the base").links.linkActivated.emit("keep")
    app.processEvents()
    assert tile(bank, "Conjugate acid of the base").links is None and tile(bank, "Conjugate acid of the base").tag == "other"
    assert bank.headings["Possibly"].number.text() == "6"   # the word's section, whoever's it is
    tile(bank, "Reduced azodicarboxylate").links.linkActivated.emit("dismiss")   # on the row itself, without opening it
    faded(app)
    assert bank.headings["Found"].number.text() == "4" and "Reduced azodicarboxylate" not in [row["name"] for row in session.structures()]


def test_a_suggestion_that_was_not_checked_says_how_it_gets_checked(app, session):
    row = dict(next(row for row in session.structures() if row["name"] == "Reduced azodicarboxylate"), result=None)
    assert Details(row, [], kept=False).unchecked.text() == "Keep it, then Analyze, to have it compared with the spectra."
    judged = dict(row, result={"word": "Not checked", "state": "not_checked", "reason": "It has no predicted shifts yet.", "evidence": []})
    assert Details(judged, [], kept=False).unchecked.text().startswith("Keep it")
    assert not hasattr(Details(judged, [], kept=True), "unchecked")   # kept and compared: its reason says why it was not checked
    kept_since = dict(row, result=dict(judged["result"], stale=True))   # kept after the analysis: the next one compares it
    assert Details(kept_since, [], kept=True).unchecked.text() == "Analyze to include it: it has not been compared with the spectra yet."


def test_selecting_a_tile_opens_its_details_and_a_second_click_closes_them(app, bank, session):
    made = tile(bank, "N-alkyl N-tosyl amide")
    QTest.mouseClick(made, Qt.MouseButton.LeftButton)
    app.processEvents()
    details = bank.details
    assert session.selected_structure() == made.row["id"] and details.isVisible()
    # Like a folder: the details stand in the list straight under their row, and scroll with the rows.
    assert details.parentWidget() is bank.body and bank.flow.indexOf(details) == bank.flow.indexOf(made) + 1
    assert details.geometry().top() > made.geometry().bottom() and details.width() >= made.width()
    assert details.word.text() == "Found" and not hasattr(details, "origin")
    assert details.evidence.text().startswith("The full analysis (certain): N-CH on a carbon at 56.1 with HMBC to the carbonyl 175.23")
    assert details.summary.text() == "8 signals assigned by the analysis" and len(details.assignment_rows) == 8
    assert details.remove is not None and details.keep is None and details.hint.text().startswith("Click atoms")
    QTest.mouseClick(tile(bank, "N-alkyl N-tosyl amide"), Qt.MouseButton.LeftButton)
    evidence_read(app, session)   # the evidence read on a worker thread may arrive first and move the refresh one turn later
    assert session.selected_structure() == "" and bank.details is None and not [shown for shown in bank.body.findChildren(Details) if shown.isVisible()]


def test_a_selection_or_a_tick_changes_only_the_rows_it_concerns(app, bank, session):
    """Selecting and unselecting in the structures panel does not lag.
    A click changes only what it concerns: the two rows' marks and the details for a selection, the one box for a tick.
    No other row is made again or marked, the list is not rebuilt, and a tick reads no compound again."""
    tiles = dict(bank.cards)
    first, second = list(tiles)[:2]
    marked, rebuilt, read = [], [], []
    for candidate_id, row in tiles.items():
        row.mark = lambda selected, candidate_id=candidate_id, mark=row.mark: (marked.append(candidate_id), mark(selected))
    bank.refresh = lambda: rebuilt.append(True)
    reading = session._structures
    session._structures = lambda: (read.append(True), reading())[1]

    QTest.mouseClick(tiles[first], Qt.MouseButton.LeftButton)
    evidence_read(app, session)
    assert bank.details.row["id"] == first and marked == [first] and bank.cards == tiles and not rebuilt
    assert bank.flow.indexOf(bank.details) == bank.flow.indexOf(tiles[first]) + 1
    shown = bank.details
    QTest.mouseClick(tiles[second], Qt.MouseButton.LeftButton)   # another: its details replace the first's
    evidence_read(app, session)
    assert bank.details.row["id"] == second and bank.details is not shown
    assert marked == [first, first, second] and bank.cards == tiles and not rebuilt
    QTest.mouseClick(tiles[second], Qt.MouseButton.LeftButton)   # again: closed
    evidence_read(app, session)
    assert bank.details is None and marked == [first, first, second, second] and not rebuilt

    read.clear()
    ticked = tiles[first].tick.isChecked()
    tiles[first].tick.click()
    app.processEvents()
    assert tiles[first].tick.isChecked() != ticked and bank.cards == tiles and not rebuilt and not read
    assert next(row for row in session.structures() if row["id"] == first)["shown"] == (not ticked)
    assert len(marked) == 4

    del bank.refresh   # a count's filter lays the list out again, and the rows it hides come back as they were
    chip = next(chip for chip in bank.chips.values() if 0 < int(chip.text().split()[0]) < len(tiles))
    chip.click()
    app.processEvents()
    assert 0 < len(bank.cards) < len(tiles)
    chip.click()
    app.processEvents()
    assert bank.cards == tiles and all(shiboken6.isValid(row) and row.isVisible() for row in tiles.values())
    QTest.mouseClick(tiles[first], Qt.MouseButton.LeftButton)   # opened before: its details come back, not made again
    evidence_read(app, session)
    assert bank.details is shown and shown.isVisible() and bank.flow.indexOf(shown) == bank.flow.indexOf(tiles[first]) + 1


def test_a_compound_s_evidence_is_read_off_the_window_thread_and_announced(app, session):
    """The detection reach of each spectrum under ``evidence.table`` held the window 0.2 to 0.3 s at the first opening of
    a compound's details after an analysis: a widget asks without waiting, and hears ``changed("evidence")``."""
    candidate = next(row["id"] for row in session.structures() if row["name"] == "N-alkyl N-tosyl amide")
    heard = []
    session.changed.connect(heard.append)
    assert session.evidence_table(candidate, wait=False) is None
    for _ in range(3000):
        app.processEvents()
        if "evidence" in heard:
            break
        QTest.qWait(10)
    assert "evidence" in heard
    assert session.evidence_table(candidate, wait=False) == session.evidence_table(candidate) is not None


def test_a_structure_the_consultation_suggests_keeps_the_models_phrases_without_a_heading(app, bank, session):
    added = session.add_structure("NCCCN1CCCCCC1=O", "opened DBU amide", origin="suggested by the consultation",
                                  note="1H 7.30 m; m/z 263.1")
    consultation(session, added, explains="1H 7.30 m; m/z 263.1", forms_by="reduction of the oxide", confirm_by="31P near -5 ppm")
    app.processEvents()
    suggested = tile(bank, "opened DBU amide")   # the model's own short name stays
    assert suggested.facts.text() == "suggested (LLM)" and suggested.links is not None   # its tag says who suggested it
    details = select(app, bank, session, "opened DBU amide")
    assert not any("uggested by" in text for text in texts(bank))   # where it came from is not written out
    assert details.phrases.text().splitlines() == [
        "Would explain: 1H 7.30 m; m/z 263.1", "Could form by: reduction of the oxide", "To confirm: 31P near -5 ppm"]
    assert not any("model" in text.lower() for text in texts(bank))   # no line says whose finding it is not


def test_only_the_phrases_a_consultation_gave_are_shown(app, session):
    row = dict(next(row for row in session.structures() if row["name"] == "Conjugate acid of the base"),
               origin="suggested by the consultation", note="1H 4.12 q and 2.05 s")
    only = Details(dict(row, note=""), [], kept=False, consulted={"confirm_by": "a 13C signal near 171 ppm"})
    assert only.phrases.text() == "To confirm: a 13C signal near 171 ppm" and only.word.text() == "Possibly"
    pasted = Details(row, [], kept=False)   # an older record: the note is what it would explain
    assert pasted.phrases.text() == "Would explain: 1H 4.12 q and 2.05 s"
    assert not hasattr(Details(dict(row, note=""), [], kept=False), "phrases")
    # one compound entered twice (stereo_duplicates: the consultation's (E) isomer and the app's unmarked one) is one
    # row with both origins; the consultation's phrases stay
    twice = Details(dict(row, origin="suggested by the consultation; suggested by the app"), [], kept=False,
                    consulted={"confirm_by": "a 13C signal near 171 ppm"})
    assert twice.phrases.text().splitlines() == ["Would explain: 1H 4.12 q and 2.05 s", "To confirm: a 13C signal near 171 ppm"]
    by_the_app = Details(dict(row, origin="suggested by the app"), [], kept=False, consulted={"forms_by": "never shown"})
    assert by_the_app.note.text() == "1H 4.12 q and 2.05 s" and not hasattr(by_the_app, "phrases")


def test_every_tile_carries_its_compounds_marker(app, bank, session):
    rows = [(place, row) for place, row in enumerate(session.structures()) if row["id"] in bank.cards]   # the rows on the list
    assert len(rows) == len(bank.cards)
    for place, row in rows:   # the session's own number when it gives one, else the place in the list
        made = bank.cards[row["id"]]
        assert made.marker_index == marker_index(row, place) and not made.marker.pixmap().isNull()
        assert made.view.colour == theme.marker(made.marker_index).line   # the rings on its atoms: the marker colour, dark enough for a thin line
    assert marker_index({"marker": 7}, 2) == 7 and marker_index({}, 2) == 2 and marker_index({"marker": None}, 3) == 3
    details = select(app, bank, session, "4-phenylbutan-2-ol")
    assert not details.marker.pixmap().isNull() and details.view.colour == tile(bank, "4-phenylbutan-2-ol").view.colour


def test_a_role_is_corrected_in_the_details(app, bank, session):
    details = select(app, bank, session, "triphenylphosphine")
    assert [action.text() for action in details.role.menu().actions()] == ["Starting material", "Reagent", "Solvent", "Product",
                                                                          "Standard", "None"]
    assert details.role_actions["reagent"].isChecked() and not details.role_actions["product"].isChecked()
    details.role_actions["product"].trigger()   # the scheme read it wrongly: it is a product
    app.processEvents()
    assert tile(bank, "triphenylphosphine").tag == "product"   # its tag says the role; its section stays its word's
    assert bank.details.role_actions["product"].isChecked() and not bank.details.role_actions["reagent"].isChecked()
    bank.details.role_actions["starting material"].trigger()
    app.processEvents()
    assert tile(bank, "triphenylphosphine").tag == "starting material"
    assert bank.details.role_actions["starting material"].isChecked()


def test_suggestions_can_be_dismissed_together_after_one_question(app, bank, session, monkeypatch):
    assert bank.dismiss_action.isEnabled() and bank.dismiss_action in bank.more_menu.actions()
    before = session.structures()
    kept = [row["name"] for row in before if row["kept"]]
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    bank.dismiss_action.trigger()
    app.processEvents()
    assert bank.dismiss_action.isEnabled() and len(session.structures()) == len(before) == 33
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    bank.dismiss_action.trigger()
    app.processEvents()
    assert not bank.dismiss_action.isEnabled()
    assert [row["name"] for row in session.structures()] == kept and len(kept) == 20   # the chemist's own stay


def test_structures_that_share_a_name_are_told_apart_by_their_formula(app, bank, session):
    for smiles in ("OC(=O)/C=C/c1ccccc1", "CO"):   # the acid and the alcohol of one ester hydrolysis
        session.add_structure(smiles, "Ester hydrolysis product", origin="suggested by the app")
    app.processEvents()
    assert sorted(made.facts.text() for made in bank.cards.values() if made.row["name"].startswith("Ester")) == [
        "suggested (app) · C9H8O2", "suggested (app) · CH4O"]
    assert tile(bank, "4-phenylbutan-2-ol").facts.text() == "starting material"   # a name of its own needs no formula
    details = select(app, bank, session, "Ester hydrolysis product")
    assert details.name.text().split(") ", 1)[1] in ("Ester hydrolysis product (C9H8O2)", "Ester hydrolysis product (CH4O)")


def test_no_word_of_the_bank_is_cut_off_from_its_least_width_up(app, bank, session):
    from reactionnmr.ui.workbench.window import clipped_text
    for smiles, name in (("OC(=O)c1ccccc1", "Benzoic acid"), ("OCc1ccccc1", "Benzyl alcohol"), ("CO", "Methanol")):
        session.add_structure(smiles, name, origin="suggested by the app", note="Proposed for: 1H 6.45 d.")
    least = bank.minimumWidth()
    assert 280 < least < 400   # worked out from the font, once: the frame never makes the bank narrower
    spectrum = session.selected_spectrum()
    ids = {row["name"]: row["id"] for row in session.structures()}
    shared = {"ppm": 9.99, "ppm2": None}   # a peak three structures are assigned to
    for name, atom in (("N-alkyl N-tosyl amide", 11), ("4-phenylbutan-2-ol", 0), ("triphenylphosphine", 0)):
        session.assign(spectrum, shared, ids[name], [atom])
    for selected in ("", "N-alkyl N-tosyl amide", "Benzoic acid"):
        session.select_structure(next((row["id"] for row in session.structures() if row["name"] == selected), ""))
        for width in (200, least, 400, 700):
            bank.resize(width, 780)
            for _ in range(4):
                app.processEvents()
            assert bank.width() >= least and clipped_text(bank) == [], (selected, width)
    bank.resize(least, 780)
    session.set_ratio_standard(ids["triphenylphosphine"])
    session.select_peak(spectrum, shared)   # the line above the rows, the strip of three structures and the details at once
    for _ in range(4):
        app.processEvents()
    assert len(bank.claims) == 3 and clipped_text(bank) == []
    assert bank.minimumWidth() == least   # it does not move with what the bank shows
    session.set_ratio_standard(None)
    session.select_structure("")
    for _ in range(4):
        app.processEvents()
    # At its least width the control's usual words are whole, not shortened, and its caption is whole beside it.
    assert bank.width() == least and bank.relative.text() == "the largest compound"
    assert bank.relative_caption.width() >= bank.relative_caption.sizeHint().width() and clipped_text(bank) == []


def test_with_motion_reduced_a_dismissed_row_goes_at_once_and_the_details_do_not_flash(app, bank, session, monkeypatch):
    monkeypatch.setattr(theme, "system_animations_off", lambda: False)
    theme.set_reduced_motion(True)   # the experiment's Reduce motion, as the frame sets it
    try:
        details = select(app, bank, session, "Reduced azodicarboxylate")
        assert details.graphicsEffect() is None   # no flash
        bank.cards[details.row["id"]].chosen.emit(details.row["id"], "dismiss")
        assert "Reduced azodicarboxylate" not in [row["name"] for row in session.structures()]   # gone at once, no fade
    finally:
        theme.set_reduced_motion(False)


def test_compounds_not_found_leave_the_list_and_their_count_shows_them(app, bank, session):
    """Structures that are "not found" do not appear in the structure section."""
    rows = session.structures()
    gone = next(row for row in rows if row["name"] == "Phosphine oxide")
    changed = [dict(row, result=dict(row["result"], state="not_found", word="Not found")) if row["id"] == gone["id"] else row
               for row in rows]
    session.structures = lambda: changed   # as after an analysis that did not find it
    bank.refresh()
    assert "Phosphine oxide" not in [made.row["name"] for made in bank.cards.values()]
    assert bank.chips["not_found"].text() == "13 not found" and "Left off the list" in bank.chips["not_found"].toolTip()
    assert bank.headings["Found"].number.text() == "4"
    bank.chips["not_found"].click()   # the count shows them
    for _ in range(3):
        app.processEvents()
    assert len(bank.cards) == 13 and "Phosphine oxide" in [made.row["name"] for made in bank.cards.values()]
    bank.chips["not_found"].click()   # and hides them again
    for _ in range(3):
        app.processEvents()
    assert "Phosphine oxide" not in [made.row["name"] for made in bank.cards.values()]
    session.structures = lambda: rows   # a later analysis finds it: it is back
    bank.refresh()
    assert "Phosphine oxide" in [made.row["name"] for made in bank.cards.values()] and bank.chips["not_found"].text() == "12 not found"


def test_a_long_molecule_is_drawn_at_full_bond_length_and_scrolls_sideways_in_the_details(app, session):
    """A long molecule (N-nitroso-N-(3-phenylpropyl)-4-bromobenzamide) is not shrunk until it is too small to read."""
    from reactionnmr.ui.theme import BOND
    from reactionnmr.ui.workbench.structure_bank import DrawingFrame
    bank = StructureBank(session)
    bank.resize(bank.minimumWidth(), 780)
    bank.show()
    added = session.add_structure("O=NN(CCCc1ccccc1)C(=O)c1ccc(Br)cc1", "N-nitroso-N-(3-phenylpropyl)-4-bromobenzamide", origin="drawn")
    session.select_structure(added)
    evidence_read(app, session)
    view = bank.details.view
    assert isinstance(bank.details.frame, DrawingFrame) and view.scale == 1 and view.bond == BOND
    assert view.width() == int(view.extent[0]) + 8 and view.height() == int(view.extent[1]) + 8   # never shrunk to the panel

    def bond(view, a, b):
        first, second = view.atom_place(a), view.atom_place(b)
        return ((first.x() - second.x()) ** 2 + (first.y() - second.y()) ** 2) ** .5

    assert abs(bond(view, 0, 1) - BOND) < .03 * BOND   # O=N: drawn at the bank's bond length (RDKit draws it a little under)
    from reactionnmr.ui.workbench.window import clipped_text
    assert clipped_text(bank) == []
    long = session.add_structure("CCCCCCCCCCCCCCCCCC(=O)OCc1ccc(Br)cc1", "Benzyl stearate", origin="drawn")   # wider than the panel
    session.select_structure(long)
    evidence_read(app, session)
    assert bank.details.view.width() > bank.details.frame.width() and bank.details.frame.horizontalScrollBar().maximum() > 0
    assert abs(bond(bank.details.view, 0, 1) - BOND) < .03 * BOND and clipped_text(bank) == []   # it scrolls sideways; nothing shrinks
    bank.close()


def test_atoms_then_their_peak_makes_the_assignment_and_undo_takes_it_back(app, bank, session):
    spectrum = session.selected_spectrum()
    select(app, bank, session, "N-alkyl N-tosyl amide")
    click_atom(app, bank, 0)
    assert bank.details.view.picked == {0} and bank.assign_button.isHidden()
    assert bank.bar.text() == "H on C1 of N-alkyl N-tosyl amide. Now click its peak in the spectrum."
    session.select_peak(spectrum, {"ppm": 2.4354, "ppm2": None})   # the second click: no button in between
    app.processEvents()
    amide = bank.details.row["id"]
    mine = [row for row in session.assignments(candidate_id=amide) if row["by"] == "chemist"]
    assert [(row["atom_ids"], round(row["peak"]["ppm"], 2)) for row in mine] == [([0], 2.44)]
    assert bank.bar.text() == "Assigned H on C1 of N-alkyl N-tosyl amide to 2.44 ppm (¹H)."
    assert not bank.undo_button.isHidden() and bank.assign_button.isHidden()
    assert bank.details.view.marks[0] == "chemist" and bank.details.view.picked == set()
    assert bank.details.summary.text() == "1 signal assigned by you, 8 signals assigned by the analysis"
    assert bank.details.word.text() == "Found"   # an assignment moves no result
    assert tile(bank, "N-alkyl N-tosyl amide").facts.text() == "product · 1 assigned"
    bank.undo_button.click()
    app.processEvents()
    assert not any(row["by"] == "chemist" for row in session.assignments(candidate_id=amide)) and bank.bar.isHidden()


def test_a_peak_first_asks_for_its_atoms_and_then_for_a_yes(app, bank, session):
    session.select_peak(session.selected_spectrum(), {"ppm": 9.99, "ppm2": None})
    assert bank.bar.text() == ("Peak at 9.99 ppm (¹H): no structure is assigned or matched to it. To assign it, "
                               "select a structure and click its atoms.")
    select(app, bank, session, "4-phenylbutan-2-ol")
    assert bank.bar.text().endswith("To assign it, click its atoms in the drawing.")
    click_atom(app, bank, 1)
    assert bank.bar.text() == "Assign H on C2 of 4-phenylbutan-2-ol to 9.99 ppm (¹H)?" and not bank.assign_button.isHidden()
    assert not any(row["by"] == "chemist" for row in session.assignments(candidate_id=bank.details.row["id"]))   # nothing is made yet
    bank.escape()   # Esc drops what was being assigned, and the details stay
    assert bank.bar.isHidden() and bank.details.view.picked == set()
    bank.escape()   # Esc again, with nothing being assigned, closes the details
    app.processEvents()
    assert bank.details is None and session.selected_structure() == ""
    select(app, bank, session, "4-phenylbutan-2-ol")
    session.select_peak(session.selected_spectrum(), {"ppm": 9.99, "ppm2": None})
    click_atom(app, bank, 1)
    bank.assign_button.click()
    app.processEvents()
    assert [row["atom_ids"] for row in session.assignments(candidate_id=bank.details.row["id"]) if row["by"] == "chemist"] == [[1]]


def test_only_atoms_the_spectrum_can_show_answer_a_click(app, bank, session):
    view = select(app, bank, session, "N-alkyl N-tosyl amide").view
    assert view.atom_at(view.atom_place(0)) == 0
    assert view.atom_at(view.atom_place(1)) == -1   # the ring carbon that holds the methyl carries no hydrogen
    click_atom(app, bank, 1)
    assert bank.picked == ("", [])
    assert tile(bank, "N-alkyl N-tosyl amide").view.pickable == set()   # atoms are picked on the large drawing only


def test_an_assignment_the_spectrum_refuses_is_explained(app, bank, session):
    select(app, bank, session, "N-alkyl N-tosyl amide")
    click_atom(app, bank, 0)
    session.select_peak(session.selected_spectrum(), {"ppm": 40.0, "ppm2": None})
    assert "outside the ¹H range" in bank.bar.text() and bank.assign_button.isHidden() and bank.undo_button.isHidden()
    assert not any(row["by"] == "chemist" for row in session.assignments())


def test_clicking_an_assigned_signal_shows_its_peak_in_the_spectrum(app, bank, session):
    heard = []
    session.peak_selected.connect(lambda experiment, peak: heard.append((experiment, peak)))
    details = select(app, bank, session, "N-alkyl N-tosyl amide")
    line = next(line for line in details.assignment_rows if line.row["atom_ids"] == [11])
    assert not line.shown
    QTest.mouseClick(line, Qt.MouseButton.LeftButton)
    for _ in range(3):
        app.processEvents()
    assert heard == [(session.selected_spectrum(), line.row["peak"])]   # the viewers select the peak and bring it into view
    again = next(line for line in bank.details.assignment_rows if line.row["atom_ids"] == [11])
    assert again.shown and bank.details.view.lit == {11}        # the line and its atom are marked
    assert bank.bar.isHidden() and not any(row["by"] == "chemist" for row in session.assignments())   # a look assigns nothing
    click_atom(app, bank, 0)   # atoms picked after a look start an assignment to that peak, with a question
    assert bank.bar.text() == "Assign H on C1 of N-alkyl N-tosyl amide to 3.43–3.47 ppm (¹H)?" and not bank.assign_button.isHidden()
    bank.escape()
    session.select_peak(session.selected_spectrum(), {"ppm": 9.99, "ppm2": None})   # a peak picked in a viewer ends the look
    for _ in range(3):
        app.processEvents()
    assert bank.looked == "" and not any(line.shown for line in bank.details.assignment_rows)


def test_pointing_at_an_atom_tells_the_viewers_and_a_selected_peak_lights_its_atoms(app, bank, session):
    heard = []
    session.atoms_highlighted.connect(lambda candidate, atoms: heard.append((candidate, atoms)))
    details = select(app, bank, session, "N-alkyl N-tosyl amide")
    details.view.atom_hovered.emit(0)
    assert heard[-1] == (details.row["id"], [0]) and details.view.lit == {0}
    details.view.atom_hovered.emit(-1)
    assert heard[-1] == ("", []) and details.view.lit == set()
    assigned = next(row["peak"] for row in session.assignments(candidate_id=details.row["id"]) if row["atom_ids"] == [11])
    session.select_peak(session.selected_spectrum(), assigned)   # the analysis assigned the cyclobutane CH here
    assert bank.details.view.lit == {11} and tile(bank, "N-alkyl N-tosyl amide").view.lit == {11}
    assert tile(bank, "4-phenylbutan-2-ol").view.lit == set()


def test_an_amount_below_one_hundredth_keeps_its_first_digit():
    from reactionnmr.ui.workbench.structure_bank import amount_text as said
    assert [said(value) for value in (1, .48, .0149, .006, .002, .0004, 0)] == ["1.00", "0.48", "0.01", "0.01", "0.002", "0.0004", "0.00"]


def test_the_compound_set_to_1_is_chosen_in_its_details(app, bank, session):
    details = select(app, bank, session, "4-phenylbutan-2-ol")
    alcohol = details.row["id"]
    offer = '<a href="relative">Make the amounts relative to this compound</a>'
    assert details.standard.text() == offer and not hasattr(tile(bank, "4-phenylbutan-2-ol"), "ratio")
    details.standard.linkActivated.emit("relative")
    for _ in range(3):
        app.processEvents()
    assert session.ratio_standard()["id"] == alcohol
    assert bank.details.standard.text().startswith("The amounts are relative to this compound.")
    assert tile(bank, "4-phenylbutan-2-ol").ratio.text() == "ratio 1 (reference)"
    assert bank.relative.text() == "4-phenylbutan-2-ol"   # the header's control says the same
    bank.details.standard.linkActivated.emit("not relative")
    for _ in range(3):
        app.processEvents()
    assert session.ratio_standard()["id"] is None and bank.details.standard.text() == offer
    assert getattr(tile(bank, "4-phenylbutan-2-ol"), "ratio", None) is None or tile(bank, "4-phenylbutan-2-ol").ratio.text() != "ratio 1 (reference)"
    assert not hasattr(select(app, bank, session, "Conjugate acid of the base"), "standard")   # only one of the chemist's own


def test_a_compound_whose_signals_do_not_change_is_offered_as_the_one_to_set_to_1(app, session):
    row = next(row for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    offered = Details(row, [], kept=True, standard={"id": None, "suggested_id": row["id"]})
    assert offered.standard.text().startswith("Its signals do not change between timepoints.")
    chosen_elsewhere = Details(row, [], kept=True, standard={"id": "another", "suggested_id": row["id"]})
    assert chosen_elsewhere.standard.text() == '<a href="relative">Make the amounts relative to this compound</a>'


def test_the_compounds_amounts_can_be_relative_to_are_listed_with_the_starting_materials_first():
    def row(name, role="", state="tentative", origin="drawn", **more):
        return {"id": name, "name": name, "role": role, "origin": origin, "result": {"state": state, "ratio": None}, **more}
    rows = [row("product", "product", "found"), row("aldehyde", "reactant", "found"), row("base", "reagent", "not_found"),
            row("DCM", "solvent"), row("by-product", "", "found"), row("mesitylene"), row("waiting", "", "found", listed=False),
            row("idea", "", "found", origin="suggested by the app", kept=False), row("other", "product")]
    listed = reference_choices(rows, "other", "mesitylene")
    assert [(heading, [item["name"] for item in items]) for heading, items in listed] == [
        ("Starting materials and reagents", ["aldehyde", "base"]), ("Found", ["product", "by-product"]),
        ("Internal standard", ["mesitylene"]), ("Chosen before", ["other"])]
    assert [heading for heading, _ in reference_choices(rows, None)] == ["Starting materials and reagents", "Found"]
    # A standard the scheme also has among its reagents is listed once, under its own heading.
    assert [(heading, [item["name"] for item in items]) for heading, items in reference_choices(rows, None, "base")] == [
        ("Starting materials and reagents", ["aldehyde"]), ("Found", ["product", "by-product"]), ("Internal standard", ["base"])]


def test_a_peak_shared_by_several_structures_shows_each_small_and_opens_the_first(app, bank, session):
    spectrum = session.selected_spectrum()
    ids = {row["name"]: row["id"] for row in session.structures()}
    peak = {"ppm": 9.99, "ppm2": None}
    session.assign(spectrum, peak, ids["4-phenylbutan-2-ol"], [1])
    session.assign(spectrum, peak, ids["Phosphine oxide"], [4])
    app.processEvents()
    session.select_peak(spectrum, peak)
    app.processEvents()
    claims = bank.shared.findChildren(Claim)
    assert not bank.shared.isHidden() and len(claims) == 2
    assert {claim.row["name"]: claim.view.lit for claim in claims} == {"4-phenylbutan-2-ol": {1}, "Phosphine oxide": {4}}
    opened = session.selected_structure()
    assert opened == bank.claims[0] and bank.details.row["id"] == opened   # the first is opened in full
    assert bank.bar.text() == "Peak at 9.99 ppm (¹H): assigned or matched to 2 structures."
    other = next(claim for claim in bank.shared.findChildren(Claim) if claim.row["id"] != opened)
    QTest.mouseClick(other, Qt.MouseButton.LeftButton)   # a click on a small one opens it; the click outlives the rebuild
    for _ in range(3):
        app.processEvents()
    assert session.selected_structure() == other.row["id"] != opened
    assert bank.details.view.lit == ({4} if bank.details.row["name"] == "Phosphine oxide" else {1})
    assert len(bank.shared.findChildren(Claim)) == 2 and not bank.shared.isHidden()
    session.select_peak(spectrum, {"ppm": 0.5, "ppm2": None})   # a peak nobody has: the small drawings go, the details stay
    app.processEvents()
    assert bank.shared.isHidden() and bank.details is not None
    assert bank.bar.text() == ("Peak at 0.50 ppm (¹H): no structure is assigned or matched to it. To assign it, "
                               "click its atoms in the drawing.")
    bank.clear()
    assert bank.shared.isHidden() and bank.claims == []


def test_a_found_compounds_shifts_can_be_kept_and_forgotten(app, bank, session, monkeypatch):
    row = next(row for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    entry = {"id": "entry-1", "candidate_id": row["id"], "name": "4-phenylbutan-2-ol", "smiles": row["smiles"], "molblock": row["molblock"],
             "solvent": "CDCl3", "carried_solvent": None, "carbons": 5, "hydrogens": 4, "from_analysis": "Mitsunobu",
             "from_spectra": [], "stored_at": "2026-11-22T01:00:00+00:00"}
    keepable = dict(row, result=dict(row["result"], keepable=True))
    assert Details(keepable, [], kept=True).shifts.text() == '<a href="keep shifts">Confirm and keep its shifts</a>'
    kept = Details(keepable, [], kept=True, shifts=entry)
    assert kept.shifts.text() == 'Kept: 5 ¹³C and 4 ¹H shifts in CDCl3. <a href="forget shifts">Forget them</a>'
    assert not hasattr(Details(row, [], kept=True), "shifts")   # the app's own comparison did not find it: nothing to keep

    calls, entries = [], []
    monkeypatch.setattr(session, "kept_compounds", lambda: list(entries))
    monkeypatch.setattr(session, "keep_shifts", lambda candidate_id: (calls.append(("keep", candidate_id)), entries.append(entry), entry)[2])
    monkeypatch.setattr(session, "forget_shifts", lambda entry_id: (calls.append(("forget", entry_id)), entries.clear()))
    select(app, bank, session, "4-phenylbutan-2-ol")
    bank._asked("keep shifts")
    bank.refresh()
    assert calls == [("keep", row["id"])] and bank.details.shifts.text().startswith("Kept: 5 ¹³C")
    bank.details.shifts.linkActivated.emit("forget shifts")
    assert calls[-1] == ("forget", "entry-1")
    monkeypatch.setattr(session, "keep_shifts", lambda candidate_id: None)   # the comparison gave it too few peaks after all
    bank._asked("keep shifts")
    assert "Too few of its HSQC or ¹³C peaks" in bank.bar.text()


def test_the_compounds_measured_before_are_listed_and_can_be_forgotten(app, session, monkeypatch):
    from reactionnmr.ui.workbench.structure_library import KeptCompounds, kept_text
    row = next(row for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    entries = [{"id": "entry-1", "candidate_id": row["id"], "name": "4-phenylbutan-2-ol", "smiles": row["smiles"], "molblock": row["molblock"],
                "solvent": "CDCl3", "carried_solvent": None, "carbons": 5, "hydrogens": 4, "from_analysis": "Mitsunobu",
                "from_spectra": [], "stored_at": "2026-11-22T01:00:00+00:00"}]
    forgotten = []
    monkeypatch.setattr(session, "kept_compounds", lambda: list(entries))
    monkeypatch.setattr(session, "forget_shifts", lambda entry_id: (forgotten.append(entry_id), entries.clear(), session.changed.emit("results")))
    assert kept_text(entries[0]) == "5 ¹³C and 4 ¹H shifts in CDCl3" and kept_text({"carbons": 3, "solvent": "DMSO-d6"}) == "3 ¹³C shifts in DMSO-d6"
    dialog = KeptCompounds(session)
    assert list(dialog.rows) == ["entry-1"] and dialog.note.text().startswith("Kept on this computer")
    dialog.rows["entry-1"].linkActivated.emit("forget")
    app.processEvents()
    assert forgotten == ["entry-1"] and dialog.rows == {} and dialog.note.text().startswith("No compound has been kept yet")
    dialog.close()


def test_the_internal_standard_is_chosen_from_the_more_menu(app, bank, session):
    bank._tick_standard()   # what opening the menu does
    assert [action.text() for action in bank.more_menu.actions()] == ["Internal standard", "Compounds measured before…",
                                                                 "Dismiss all suggestions…"]
    assert list(bank.standard_actions) == ["", *(item["name"] for item in session.internal_standards())]
    assert bank.standard_actions[""].text() == "None" and bank.standard_actions[""].isChecked()
    bank.standard_actions["Mesitylene"].trigger()
    for _ in range(3):
        app.processEvents()
    assert session.internal_standard() == "Mesitylene"
    listed = next(row for row in session.structures() if row["smiles"] == "Cc1cc(C)cc(C)c1")
    assert bank.cards[listed["id"]].links is None   # listed as one of the chemist's structures, not as a suggestion
    for _ in range(3):   # opened again and again, the menu stays the one menu with the chosen standard ticked
        bank._tick_standard()
    assert bank.standard_actions["Mesitylene"].isChecked() and not bank.standard_actions[""].isChecked()
    assert len(bank.standards.actions()) == len(bank.standard_actions) and len(bank.more_menu.actions()) == 3


class Asked:
    """A stand-in for the consultation's handle: no request is made in a test."""

    def __init__(self, about, formation, status="answered", message=""):
        self.question, self.cancelled, self.answered = "HOW DOES IT FORM", False, False
        self.outcome = {"about": about, "formation": formation, "status": status, "message": message, "text": "{}", "model": "test"}

    def ready(self):
        return self.answered or self.cancelled

    def result(self):
        return dict(self.outcome, status="cancelled", message="The consultation was stopped.") if self.cancelled else self.outcome

    def cancel(self):
        self.cancelled = True


def test_an_account_of_how_a_structure_forms_reads_as_lines():
    from reactionnmr.ui.workbench.structure_bank import formation_lines, listed_words
    account = {"from": ["C1", "water"], "steps": ["hydride shift", "loss of water"], "supports": ["1H 9.8 s is gone"],
               "refutes": ["no m/z 121"], "status": "answered", "message": ""}
    assert formation_lines(account, {"C1": "Benzaldehyde"}) == [
        "Forms from: Benzaldehyde, water", "1. hydride shift", "2. loss of water", "Fits: 1H 9.8 s is gone", "Would rule it out: no m/z 121"]
    declined = {"from": [], "steps": [], "supports": [], "refutes": [], "status": "declined", "message": "The model declined this consultation."}
    assert formation_lines(declined) == ["The model declined this consultation."]
    assert [listed_words(words) for words in (["Br"], ["Br", "Si"], ["Br", "Cl", "Si"])] == ["Br", "Br and Si", "Br, Cl and Si"]


def test_where_this_came_from_is_offered_on_proposed_structures_by_the_route_chosen(app, session):
    row = next(row for row in session.structures() if row["name"] == "Conjugate acid of the base")   # suggested by the app
    by_key = Details(row, [], kept=False, route="key")
    assert by_key.ask.text() == "Ask where this came from" and by_key.ask.isEnabled() and "one request to the AI service" in by_key.ask.toolTip()
    assert Details(row, [], kept=False, route="paste").ask.isEnabled()
    assert Details(dict(row, listed=False), [], kept=False, route="key").ask.isEnabled()   # a suggestion that waits, too
    asking = Details(row, [], kept=False, route="key", asking=True)
    assert asking.ask is None and asking.throbber.sentence.text() == "Asking how it could form…"   # the throbber shows again
    assert asking.formation.text() == '<a href="stop asking">Stop</a>'
    assert Details(row, [], kept=False, route="key", asking=True, still=True).throbber.still   # motion reduced: it stands still
    account = {"from": ["C2"], "steps": ["protonation by the acidic amide"], "supports": [], "refutes": [], "status": "answered", "message": ""}
    answered = Details(row, [], kept=False, route="key", formation=account, names={"C2": "N,N-diisopropylethylamine"})
    assert answered.ask is None and answered.formation.text().splitlines() == ["Forms from: N,N-diisopropylethylamine", "1. protonation by the acidic amide"]
    failed = Details(row, [], kept=False, route="key", formation={"status": "failed", "message": "Anthropic could not be reached."})
    assert failed.formation.text() == "Anthropic could not be reached." and failed.ask.text() == "Ask again"
    scheme = next(row for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    assert Details(scheme, [], kept=True, route="key").ask is None   # drawn in the scheme: nothing to explain


def test_where_this_came_from_says_what_it_costs_and_asks_first_above_the_monthly_limit(app, bank, session, monkeypatch):
    """A cost estimate for every call to the model."""
    from reactionnmr import consult
    from reactionnmr.ui.workbench import consult_widgets
    estimates, asked, spends = [], [], []
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    monkeypatch.setattr(consult_widgets, "stored_key", lambda: "not a key")
    monkeypatch.setattr(consult_widgets, "explain_estimate", lambda store, candidate_id, smiles="": (
        estimates.append(candidate_id), {"words": "about 2–4 cents", "basis": "An estimate: a guess."})[1])
    monkeypatch.setattr(consult_widgets, "confirm_spend", lambda parent, cost="": spends.append(cost) or False)
    monkeypatch.setattr(consult, "explain", lambda *args, **kwargs: asked.append(args) or Asked(args[1], {}))
    details = select(app, bank, session, "Conjugate acid of the base")
    app.processEvents()
    assert estimates == []               # nothing worked out until the pointer comes onto the button
    details.ask.pointed.emit()
    details.ask.pointed.emit()           # asked once
    end = time.monotonic() + 30          # worked out on a worker thread, then brought to the details
    while details.estimate is None and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    assert details.ask.toolTip().startswith("Asks the consultation once: one request to your LLM provider under your key, about 2–4 cents.")
    assert "a guess" in details.ask.toolTip() and estimates == [details.row["id"]]
    bank.refresh()   # the same details: no new estimate (it builds the whole question)
    assert len(estimates) == 1
    assert select(app, bank, session, "4-phenylbutan-2-ol").ask is None and len(estimates) == 1   # no button, no estimate
    details = select(app, bank, session, "Conjugate acid of the base")
    details.ask.pointed.emit()           # the pointer on the button before the click: the cost is there to be said
    end = time.monotonic() + 30
    while details.estimate is None and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    details.ask.click()   # over the limit, and the chemist says no
    assert spends == ["about 2–4 cents"] and asked == [] and bank.asking == {}
    monkeypatch.setattr(consult_widgets, "confirm_spend", lambda parent, cost="": spends.append(cost) or True)
    bank.details.ask.click()   # under the limit: it goes at once
    assert len(asked) == 1 and len(spends) == 2


def test_an_account_asked_before_a_suggestion_was_kept_is_found_by_its_structure(app, bank, session):
    from reactionnmr import consult
    from reactionnmr.tubes import _canonical
    added = session.add_structure("OCc1ccccc1", "Benzyl alcohol", origin="suggested by the app")
    consult.keep_formation(session.controller, {   # asked while it had another id, as a suggestion that waited has
        "about": "the id it had while it waited", "smiles": _canonical("OCc1ccccc1"), "status": "answered", "message": "", "text": "",
        "formation": {"from": ["C3"], "steps": ["cleavage of the side chain"], "supports": [], "refutes": []}}, "asked earlier")
    details = select(app, bank, session, "Benzyl alcohol")
    assert details.row["id"] == added and details.ask is None
    assert details.formation.text().splitlines() == ["Forms from: 4-phenylbutan-2-ol", "1. cleavage of the side chain"]


def test_a_question_can_be_stopped_and_none_outlives_the_bank(app, session, monkeypatch):

    from reactionnmr import consult
    from reactionnmr.ui.workbench import consult_widgets
    handles = []
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    monkeypatch.setattr(consult_widgets, "stored_key", lambda: "not a key")
    monkeypatch.setattr(consult, "explain", lambda controller, candidate_id, key, smiles="": handles.append(
        Asked(candidate_id, {"from": [], "steps": [], "supports": [], "refutes": []})) or handles[-1])
    bank = StructureBank(session)
    details = select(app, bank, session, "Reduced azodicarboxylate")
    details.ask.click()
    bank.details.formation.linkActivated.emit("stop asking")
    assert handles[0].cancelled
    bank._collect()
    for _ in range(3):
        app.processEvents()
    assert bank.details.formation.text() == "The consultation was stopped." and bank.details.ask.text() == "Ask again"
    bank.details.ask.click()
    assert len(handles) == 2 and not handles[1].cancelled
    shiboken6.delete(bank)   # the experiment is closed while the second question is out
    assert handles[1].cancelled


def test_the_consultations_sentence_on_the_scheme_stands_over_the_list(app, bank, session):
    said = "the data fit a different starting material: an aryl bromide"
    assert not hasattr(bank, "differs") or bank.differs.text() != said
    session.store.put("consultation", {"id": "second-look", "created_at": "2099-01-01T00:00:00+00:00", "look": 1, "by_candidate": {},
                                       "scheme_differs": said})
    bank.refresh()
    app.processEvents()
    assert bank.differs.text() == said
    assert bank.differs.y() < bank.headings["Found"].y()


def test_text_is_read_into_structures_with_a_sentence_for_what_is_not_one():
    found = read_structures("O=Cc1ccccc1 benzaldehyde\n\nCCO")
    assert [(item["text"], item["name"], item["formula"]) for item in found] == [
        ("O=Cc1ccccc1", "benzaldehyde", "C7H6O"), ("CCO", "", "C2H6O")]
    with pytest.raises(ValueError, match="Line 2 is not a structure the app can read: C1CC"):
        read_structures("CCO\nC1CC")
    with pytest.raises(ValueError, match="not a structure the app can read"):
        read_structures("<CDXML")
    assert read_structures("  ") == []


def test_the_editor_draws_what_is_typed_and_adds_it_as_drawn(app, bank, session):
    editor = StructureEditor(session)
    assert not editor.add_button.isEnabled()
    editor.take("O=C(c1ccccc1)c1ccccc1")
    editor.name.setText("Benzophenone")
    assert editor.add_button.isEnabled() and len(editor.structures) == 1
    editor.take("not a structure")
    assert not editor.add_button.isEnabled() and "not a structure the app can read" in editor.message.text()
    editor.take("O=C(c1ccccc1)c1ccccc1")
    editor.accept()
    app.processEvents()
    added = next(row for row in session.structures() if row["id"] == editor.added[0])
    assert (added["name"], added["origin"], added["role"]) == ("Benzophenone", "drawn", "")
    assert session.selected_structure() == added["id"] and tile(bank, "Benzophenone").links is None
    assert bank.details.row["id"] == added["id"]   # what was just added is the one shown in full


def test_the_clipboard_gives_chemdraws_own_drawing_when_it_is_there():
    mime = QMimeData()
    mime.setText(" CCO ")
    assert clipboard_structure(mime) == ("CCO", b"")
    mime.setData('application/x-qt-windows-mime;value="ChemDraw Interchange Format"', b"VjCD0100")
    assert clipboard_structure(mime) == ("CCO", b"VjCD0100")


def drawn(smiles, complete=True):
    """A MOL block as the drawing canvas reports one; ``complete`` False for a drawing with an impossible atom."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    mol = Chem.MolFromSmiles(smiles, sanitize=complete)
    mol.UpdatePropertyCache(strict=False)
    rdDepictor.Compute2DCoords(mol)
    return Chem.MolToMolBlock(mol, kekulize=complete)


def test_molecules_drawn_apart_are_separate_structures_and_a_salt_is_one():
    from reactionnmr.ui.workbench.structure_editor import read_drawn
    assert [item["formula"] for item in read_drawn(drawn("CCO.c1ccccc1"))] == ["C2H6O", "C6H6"]
    assert [item["formula"] for item in read_drawn(drawn("[Na+].CC(=O)[O-]"))] == ["C2H3NaO2"]
    assert read_drawn(drawn("CCO"))[0]["text"] == drawn("CCO")   # one molecule keeps the chemist's own drawing
    assert read_drawn("\n  Ketcher\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n") == []
    with pytest.raises(ValueError, match="The drawing cannot be read as a structure yet"):
        read_drawn(drawn("CC(C)(C)(C)(C)C", complete=False))   # a carbon with six bonds


def test_without_the_drawing_files_the_editor_only_reads_text(session, monkeypatch, tmp_path):
    from reactionnmr.ui.workbench import structure_editor
    monkeypatch.setattr(structure_editor, "KETCHER", tmp_path / "missing" / "index.html")
    editor = StructureEditor(session)
    assert editor.canvas is None and [editor.tabs.tabText(place) for place in range(editor.tabs.count())] == ["Search by name", "Type or paste"]
    assert editor.tabs.currentWidget() is editor.typed   # ready to type or paste, as before


def test_the_drawing_tab_starts_no_browser_until_shown_and_reads_what_the_canvas_reports(app, session, monkeypatch, tmp_path):
    from reactionnmr.ui.workbench import structure_editor
    page = tmp_path / "index.html"
    page.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(structure_editor, "KETCHER", page)
    editor = StructureEditor(session)
    assert editor.tabs.tabText(0) == "Draw" and editor.drawing() and editor.canvas.view is None
    assert not editor.add_button.isEnabled()
    editor.canvas.heard("drawn:" + drawn("CCO.c1ccccc1"))
    assert editor.add_button.text() == "Add 2 structures" and editor.message.text() == "2 structures will be added."
    editor.take("CCO")   # pasted text goes to the typing tab, which is then the one that is read
    assert not editor.drawing() and len(editor.structures) == 1
    editor.tabs.setCurrentIndex(0)
    assert len(editor.structures) == 2
    editor.accept()
    app.processEvents()
    assert [row["origin"] for row in session.structures() if row["id"] in editor.added] == ["drawn", "drawn"]


def test_the_canvas_starts_only_after_the_dialog_has_painted(app, session, monkeypatch, tmp_path):
    from PySide6.QtCore import QEvent, QObject
    from reactionnmr.ui.workbench import structure_editor
    page = tmp_path / "index.html"
    page.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(structure_editor, "KETCHER", page)
    events = []
    monkeypatch.setattr(structure_editor.DrawingCanvas, "start", lambda canvas: events.append("start"))

    class Painted(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.Paint:
                events.append("painted")
            return False

    editor = StructureEditor(session)
    spy = Painted()
    editor.canvas.status.installEventFilter(spy)
    editor.show()   # the browser part holds the window 1 to 2.5 s the first time: the dialog must be on screen before it
    for _ in range(5):
        app.processEvents()
    assert events[0] == "painted" and events.count("start") == 1
    editor.close()


def test_a_drawn_scheme_comes_back_as_a_reaction_the_scheme_reader_takes(app, monkeypatch, tmp_path):
    from reactionnmr.adapters.scheme_files import scheme_from_text
    from reactionnmr.ui.workbench import structure_editor
    monkeypatch.setattr(structure_editor, "KETCHER", tmp_path / "missing" / "index.html")
    assert not structure_editor.can_draw() and structure_editor.draw_scheme() == ""   # no canvas here: nothing to draw on
    page = tmp_path / "index.html"
    page.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(structure_editor, "KETCHER", page)
    assert structure_editor.can_draw()
    editor = structure_editor.SchemeEditor()
    assert editor.canvas.view is None and not editor.use_button.isEnabled()   # no browser until it is shown
    editor.canvas.heard("drawn:structures:CCO.CC(=O)O")
    assert editor.use_button.isEnabled() and editor.message.text().startswith("No arrow is drawn yet")
    editor.canvas.heard("drawn:reaction:CCO.CC(=O)O>OS(=O)(=O)O>CC(OCC)=O")   # as Ketcher writes an esterification
    assert editor.text == "CCO.CC(=O)O>OS(=O)(=O)O>CC(OCC)=O" and editor.message.isHidden()
    scheme = scheme_from_text(editor.text)
    assert (len(scheme["reactants"]), len(scheme["reagents"]), len(scheme["products"])) == (2, 1, 1)
    editor.canvas.heard("drawn:structures:")   # everything deleted again
    assert editor.text == "" and not editor.use_button.isEnabled()
    editor.canvas.heard("drawn:structures:CCO.CC(=O)O")   # molecules drawn apart without an arrow: one per line
    assert [len(scheme_from_text(editor.text)[key]) for key in ("reactants", "others")] == [0, 2]
    editor.canvas.heard("drawn:structures:[Na+].CC(=O)[O-]")   # a salt stays one species
    assert scheme_from_text(editor.text)["others"] == ["CC(=O)[O-].[Na+]"]
    monkeypatch.setattr(structure_editor.SchemeEditor, "exec", lambda self: (self.take_drawing("reaction:CCO>>CC=O"), self.accept(), self.result())[2])
    assert structure_editor.draw_scheme() == "CCO>>CC=O"
    monkeypatch.setattr(structure_editor.SchemeEditor, "exec", lambda self: (self.take_drawing("reaction:CCO>>CC=O"), self.reject(), self.result())[2])
    assert structure_editor.draw_scheme() == ""


def test_the_scheme_editor_opens_with_the_current_scheme_and_keeps_an_isotope_label(app, monkeypatch, tmp_path):
    from reactionnmr.adapters.scheme_files import scheme_from_text
    from reactionnmr.ui.workbench import structure_editor
    page = tmp_path / "index.html"
    page.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(structure_editor, "KETCHER", page)
    current = "CC(=O)Cl.Nc1ccccc1>CCN(CC)CC.ClCCl>CC(=O)Nc1ccccc1"
    editor = structure_editor.SchemeEditor(None, current)
    assert editor.canvas.opening == current   # loaded into Ketcher once it is ready (setMolecule)
    assert editor.text == current and editor.use_button.isEnabled()   # usable unchanged before the canvas reports
    labeled = "CC(Cl)=O.c1c([15NH2])cccc1>CCN(CC)CC.ClCCl>CC([15NH]c1ccccc1)=O"   # as Ketcher wrote it, 15N set on the N
    editor.canvas.heard("drawn:reaction:" + labeled)
    assert scheme_from_text(editor.text)["products"] == ["CC(=O)[15NH]c1ccccc1"]
    editor.close()


CANVAS_KEYS = """
import json, os, time
# As app.main: Chromium slows the timers and the drawing of a page that is on no screen.
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = ("--disable-background-timer-throttling --disable-renderer-backgrounding "
                                            "--disable-backgrounding-occluded-windows")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from reactionnmr.ui.workbench import structure_editor
app = QApplication([])
editor = structure_editor.SchemeEditor(None, "CCO>>CC=O")
editor.show()
editor.activateWindow()
canvas, board, seen = editor.canvas, QApplication.clipboard(), {}

def wait(ready, seconds=15):
    deadline = time.monotonic() + seconds
    while not ready() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    return ready()

def page(script):
    answer = []
    canvas.page.runJavaScript(script, 0, answer.append)
    wait(lambda: answer, 5)
    return answer[0] if answer else None

def atoms():
    return page("window.ketcher.editor.struct().atoms.size")

def select_all(button):
    # Ketcher drops the key of an action its toolbar shows as unavailable, and the toolbar follows the selection a
    # moment later: the key is pressed once the button is lit, as it is by the time a chemist's hand gets there.
    lit = "!document.querySelector('[data-testid=%s-button]').disabled" % button
    wait(lambda: not page(lit), 5)
    QTest.keySequence(keys, QKeySequence(QKeySequence.StandardKey.SelectAll))
    wait(lambda: page(lit), 5)

if wait(lambda: canvas.page is not None and canvas.page.ready, 45) and wait(lambda: atoms() == 6):
    keys = canvas.view.focusProxy()   # the page's own widget, which takes the web view's mouse and keys
    # a click on an empty part of the canvas, as a chemist at work has made
    QTest.mouseClick(keys, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(keys.width() // 2, keys.height() - 60))
    select_all("copy")
    QTest.keySequence(keys, QKeySequence(QKeySequence.StandardKey.Copy))
    wait(lambda: "M  END" in board.text())
    seen["copied"] = board.text()
    board.clear()
    select_all("cut")
    QTest.keySequence(keys, QKeySequence(QKeySequence.StandardKey.Cut))
    wait(lambda: atoms() == 0 and "M  END" in board.text())
    seen["left by the cut"], seen["cut"] = atoms(), board.text()
    QTest.keySequence(keys, QKeySequence(QKeySequence.StandardKey.Paste))
    wait(lambda: atoms() == 6)
    seen["pasted"] = atoms()
print(json.dumps(seen), flush=True)
editor.close()
structure_editor._release()
wait(lambda: False, .5)
"""


def test_the_copy_cut_and_paste_keys_work_on_the_drawing_canvas():
    """Ctrl+C, Ctrl+X and Ctrl+V (the platform's own keys) on the real canvas, in a process of its own: Qt's browser
    part with Ketcher, offscreen, with the offscreen platform's clipboard and never this computer's.

    Ketcher copies by writing to the browser's clipboard, for which Qt asks the program's leave. Nothing answered, so
    the write never finished: nothing was copied and Ctrl+V had nothing to paste, while the canvas's
    own copy button worked. Skipped where the canvas does not start.
    """
    from reactionnmr.adapters.scheme_files import scheme_from_text
    from reactionnmr.ui.workbench import structure_editor
    if not structure_editor.can_draw():
        pytest.skip("No drawing canvas on this computer.")
    source = str(Path(__file__).resolve().parents[2] / "src")   # this checkout, however the suite was started
    try:
        ended = subprocess.run([sys.executable, "-c", CANVAS_KEYS], capture_output=True, text=True, timeout=150,
                               env=dict(os.environ, PYTHONPATH=source, QT_QPA_PLATFORM="offscreen"))
    except subprocess.TimeoutExpired:
        pytest.skip("Qt's browser part did not start here.")
    seen = json.loads(next((line for line in reversed(ended.stdout.splitlines()) if line.startswith("{")), "{}"))
    if not seen:
        pytest.skip("The drawing canvas did not start here: " + ended.stderr[-300:])
    assert seen["copied"] and seen["cut"], "the copy or the cut key put nothing on the clipboard"
    for copied in (seen["copied"], seen["cut"]):   # the app's own paste of a scheme reads it, as Ketcher's does
        scheme = scheme_from_text(copied)
        assert (scheme["reactants"], scheme["products"]) == (["CCO"], ["CC=O"])
    assert seen["left by the cut"] == 0 and seen["pasted"] == 6


def test_a_compound_is_found_by_name_or_abbreviation_whatever_the_case_and_hyphens():
    from reactionnmr.ui.workbench import name_search
    compounds = name_search.named_compounds()
    assert len(compounds) > 15000 and len({compound["smiles"] for compound in compounds}) == len(compounds)
    held = {number for compound in compounds for number in compound["cas"]}
    assert all(number in held for number, _, _ in name_search.SHORTHAND)   # every abbreviation points at a compound held
    for typed, name in (("DCM", "dichloromethane"), ("dcm", "dichloromethane"), ("t-buoh", "tert-butyl alcohol"),
                        ("TBUOH", "tert-butyl alcohol"), ("Et₂O", "diethyl ether"), ("thf", "tetrahydrofuran"),
                        ("tri ethyl amine", "triethylamine"), ("dioxane", "1,4-dioxane"), ("Et3N", "triethylamine"),
                        ("DBU", "1,8-diazabicyclo[5.4.0]undec-7-ene"), ("HATU", "HATU")):
        assert name_search.search(typed)[0]["name"] == name, typed
    # The shorthand's meaning wins a whole abbreviation: TMB is the internal standard, not tetramethylbenzidine.
    assert [compound["name"] for compound in name_search.search("TMB")][:2] == ["1,3,5-Trimethoxybenzene", "3,3',5,5'-tetramethylbenzidine"]
    assert name_search.search("DCM")[0]["matched"] == "DCM" and "M  END" in name_search.molblock(name_search.search("DCM")[0]["smiles"])
    # A compound's own name that starts with the text comes before an alias that does ("dihydridooxygen" is water).
    assert [compound["name"] for compound in name_search.search("di")][:4] == ["dichloromethane", "dimethylformamide", "diethyl ether", "dimethyl sulfoxide"]
    assert name_search.search("") == [] and name_search.search("xyzzq") == []
    assert len(name_search.search("e")) <= name_search.MOST


def test_a_cas_number_is_read_with_or_without_hyphens_and_its_check_digit_is_tested(monkeypatch):
    from reactionnmr.ui.workbench import name_search
    assert [name_search.cas_number(text) for text in ("75-09-2", "75092", " 75 09 2 ", "7732-18-5", "1310-73-2")] == [
        "75-09-2", "75-09-2", "75-09-2", "7732-18-5", "1310-73-2"]
    assert [name_search.cas_number(text) for text in ("75-09-3", "7732-18-4")] == ["", ""]   # the last digit does not fit
    assert [name_search.cas_number(text) for text in ("DCM", "18-crown-6", "1234", "12345678901", "")] == [None] * 5
    assert [(compound["name"], compound["matched"]) for compound in name_search.search("75-09-2")] == [("dichloromethane", "75-09-2")]
    compounds = name_search.named_compounds()
    assert all(len(compound["keys"]) == len(compound["names"]) for compound in compounds)
    assert sum(bool(compound["cas"]) for compound in compounds) > .99 * len(compounds)
    # A table with synonyms and CAS numbers joins the index through the same entry: a new compound, and more for a known one.
    found = {}
    name_search._entry(found, "dichloromethane", "ClCCl", "solvent")
    name_search._entry(found, "1,8-diazabicyclo[5.4.0]undec-7-ene", "C1CCC2=NCCCN2CC1", "reagent", synonyms=("DBU",), cas=("6674-22-2", "6674-22-3"))
    name_search._entry(found, "methylene dichloride", "C(Cl)Cl", "reagent", cas=("75092",))
    name_search._entry(found, "a name without a structure", "", "reagent", cas=("64-17-5",))
    table = tuple(dict(entry, keys=tuple(map(name_search._key, entry["names"]))) for entry in found.values())
    assert [(entry["name"], entry["cas"]) for entry in table] == [("dichloromethane", ["75-09-2"]),
                                                                 ("1,8-diazabicyclo[5.4.0]undec-7-ene", ["6674-22-2"])]
    assert "methylene dichloride" in table[0]["names"]
    monkeypatch.setattr(name_search, "named_compounds", lambda: table)
    assert [(compound["name"], compound["matched"]) for compound in name_search.search("6674222")] == [
        ("1,8-diazabicyclo[5.4.0]undec-7-ene", "6674-22-2")]
    assert name_search.search("dbu")[0]["matched"] == "DBU" and name_search.search("64-17-5") == []


def typing(app, search, text):
    """Type into a search that is shown, as a chemist does: the dropdown follows once the typing pauses."""
    from reactionnmr.ui.workbench.name_search import PAUSE_MS
    search.field.setFocus()
    search.field.clear()
    QTest.keyClicks(search.field, text)
    QTest.qWait(PAUSE_MS + 60)
    app.processEvents()


def test_a_dropdown_of_three_suggests_while_typing_each_with_its_drawing(app):
    from reactionnmr.ui.workbench.name_search import SCHEME_ROLES, SHOWN, Match, NameSearch, search as find
    holder = QWidget()   # the dialog the search stands in: the dropdown is laid over it, under the field
    QVBoxLayout(holder).addWidget(search := NameSearch(), 0, Qt.AlignmentFlag.AlignTop)
    holder.resize(520, 640)
    holder.show()
    picked = []
    search.picked.connect(lambda compound, role: picked.append((compound["name"], role)))
    assert search.popup.isHidden() and SHOWN == 3
    typing(app, search, "t")   # from the first character
    assert search.popup.isVisible() and len(search.matches) == 3
    assert search.popup.height() >= 3 * search.matches[0].height() and all(match.isVisible() for match in search.matches)
    assert all(match.compound["matched"].lower().startswith("t") for match in search.matches)   # names or abbreviations that start with it
    assert search.popup.parentWidget() is holder and search.popup.width() == search.field.width()
    assert search.popup.y() >= search.field.mapTo(holder, search.field.rect().bottomLeft()).y()   # under the field
    assert holder.layout().count() == 1 and search.height() == search.field.height()   # nothing in the dialog moved
    typing(app, search, "Et3N")
    assert [match.compound["name"] for match in search.matches] == ["triethylamine"]
    assert search.matches[0].height() <= search.popup.height() < 2 * search.matches[0].height()   # as high as its one row
    row = search.matches[0]
    assert (row.name.text(), row.matched.text()) == ("triethylamine", "Et3N") and row.view.points   # what matched, and its drawing
    assert search.none.isHidden() and search.more.isHidden()
    typing(app, search, "benz")   # more than three: the three best, and a quiet line for the rest
    assert len(search.matches) == 3 and search.more.isVisible() and "more" in search.more.text()
    search.more.linkActivated.emit("more")
    assert len(search.matches) == 10 and search.more.isHidden()
    typing(app, search, "xyzzq")
    assert search.matches == [] and search.popup.isVisible()
    assert search.none.text().startswith("The app knows no compound of that name among its")
    assert "sent anywhere" in search.field.toolTip() and search.field.placeholderText() == "Name, abbreviation or CAS number"
    typing(app, search, "75-09")   # a CAS number as far as it is typed suggests the numbers that begin so
    assert "dichloromethane" in [match.compound["name"] for match in search.matches]
    typing(app, search, "0123")   # and says nothing when none does (no CAS number begins with 0): it may not be typed out yet
    assert search.popup.isHidden()
    typing(app, search, "75-09-3")   # a mistyped CAS number is called not valid, and not merely unknown
    assert search.none.text().startswith("75-09-3 is not a valid CAS number")
    typing(app, search, "75092")   # without its hyphens
    assert [(match.compound["name"], match.matched.text()) for match in search.matches] == [("dichloromethane", "75-09-2")]
    typing(app, search, "1234567-89-5")   # valid, and not held
    assert search.matches == [] and search.none.text().startswith("No compound with CAS number 1234567-89-5")
    for_scheme = Match(find("DCM")[0], SCHEME_ROLES)
    for_scheme.chosen.connect(lambda compound, role: picked.append((compound["name"], role)))
    for_scheme.choose("reagent")   # the role its menu gives
    assert picked[-1] == ("dichloromethane", "reagent") and "its place in the scheme" in for_scheme.toolTip()
    typing(app, search, "t")
    search.hide()   # another tab, or the dialog closed: the dropdown goes with it
    assert search.popup.isHidden()
    popup = search.popup
    shiboken6.delete(search)   # and it does not stay behind in the dialog when the search is gone
    app.processEvents()
    assert popup not in holder.findChildren(QWidget) or not shiboken6.isValid(popup) or popup.isHidden()


def test_arrow_keys_enter_tab_and_escape_work_the_dropdown_and_do_not_reach_the_dialog(app):
    from PySide6.QtWidgets import QDialog, QPushButton

    from reactionnmr.ui.workbench.name_search import NameSearch
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    search = NameSearch()
    layout.addWidget(search)
    button = QPushButton("Use this scheme")
    button.setDefault(True)
    button.clicked.connect(dialog.accept)
    layout.addWidget(button)
    dialog.resize(520, 420)
    dialog.show()
    picked = []
    search.picked.connect(lambda compound, role: picked.append(compound["name"]))
    typing(app, search, "di")
    names = [match.compound["name"] for match in search.matches]
    assert len(names) == 3 and search.current == 0 and search.matches[0].property("selected") == "true"
    QTest.keyClick(search.field, Qt.Key.Key_Down)
    assert search.current == 1 and search.matches[1].property("selected") == "true" and search.matches[0].property("selected") == "false"
    QTest.keyClick(search.field, Qt.Key.Key_Up)
    QTest.keyClick(search.field, Qt.Key.Key_Up)   # from the first row, Up goes round to the last
    assert search.current == 2
    QTest.keyClick(search.field, Qt.Key.Key_Return)   # Enter picks the marked row, and the dialog's own button is not pressed
    assert picked == [names[2]] and search.field.text() == "" and search.popup.isHidden() and dialog.result() == 0 and dialog.isVisible()
    typing(app, search, "di")
    QTest.keyClick(search.field, Qt.Key.Key_Down)
    QTest.keyClick(search.field, Qt.Key.Key_Tab)   # Tab takes the first match, whatever row is marked
    assert picked == [names[2], names[0]] and search.field.hasFocus()
    typing(app, search, "di")
    QTest.keyClick(search.field, Qt.Key.Key_Escape)   # Escape closes the dropdown and leaves the dialog and the text
    assert search.popup.isHidden() and dialog.isVisible() and search.field.text() == "di"
    QTest.mouseClick(search.matches[1], Qt.MouseButton.LeftButton)   # a click picks a row
    assert picked[-1] == names[1]
    dialog.close()


def test_matches_are_ordered_by_what_matched_and_then_by_how_common_the_compound_is(monkeypatch):
    from reactionnmr.ui.workbench import name_search
    found = {}
    name_search._entry(found, "benzyl bromide", "BrCc1ccccc1", "reagent", cas=("100-39-0",), common=50)
    name_search._entry(found, "benzyl alcohol", "OCc1ccccc1", "reagent", synonyms=("BnOH",), cas=("100-51-6",), common=900)
    name_search._entry(found, "benzylamine", "NCc1ccccc1", "reagent", cas=("100-46-9",), common=300)
    name_search._entry(found, "dibenzyl ether", "C(OCc1ccccc1)c1ccccc1", "reagent", cas=("103-50-4",), common=5000)
    name_search._entry(found, "BnOH-d7 (a made-up entry)", "[2H]C([2H])(O)c1ccccc1", "reagent", common=9000)
    table = tuple(dict(entry, keys=tuple(map(name_search._key, entry["names"]))) for entry in found.values())
    monkeypatch.setattr(name_search, "named_compounds", lambda: table)
    names = lambda text: [compound["name"] for compound in name_search.search(text)]   # noqa: E731
    # Names that start with the text come before a name that holds it, however common that one is; among those
    # that start with it, the more common compound comes first.
    assert names("benzyl") == ["benzyl alcohol", "benzylamine", "benzyl bromide", "dibenzyl ether"]
    assert names("bnoh") == ["benzyl alcohol", "BnOH-d7 (a made-up entry)"]   # a whole abbreviation before a name that starts with it
    assert names("100") == ["benzyl alcohol", "benzylamine", "benzyl bromide"]   # CAS numbers as far as they are typed, by how common
    assert names("100-39") == ["benzyl bromide"] and name_search.search("100390")[0]["matched"] == "100-39-0"
    assert names("10051") == ["benzyl alcohol"] and names("9") == []


def test_compounds_picked_by_name_are_added_with_their_names(app, bank, session):
    from reactionnmr.ui.workbench.name_search import search
    editor = StructureEditor(session)
    editor.tabs.setCurrentWidget(editor.by_name)
    assert not editor.add_button.isEnabled()
    editor.search.picked.emit(search("THF")[0], "")
    editor.search.picked.emit(search("triethylamine")[0], "")
    editor.search.picked.emit(search("thf")[0], "")   # picked twice is added once
    assert editor.add_button.text() == "Add 2 structures" and [item["name"] for item in editor.structures] == ["tetrahydrofuran", "triethylamine"]
    editor.drop_named(search("THF")[0]["smiles"])
    assert editor.add_button.text() == "Add" and len(editor.structures) == 1
    editor.accept()
    app.processEvents()
    added = next(row for row in session.structures() if row["id"] == editor.added[0])
    assert (added["name"], added["origin"]) == ("triethylamine", "drawn") and tile(bank, "triethylamine")


def test_compounds_picked_by_name_take_their_place_in_a_drawn_scheme(app, monkeypatch, tmp_path):
    from reactionnmr.adapters.scheme_files import scheme_from_text
    from reactionnmr.ui.workbench import structure_editor
    from reactionnmr.ui.workbench.name_search import search
    dcm, amine, aldehyde = search("DCM")[0], search("Et3N")[0], search("benzaldehyde")[0]
    named = [(dcm, "reagent"), (amine, "reagent"), (aldehyde, "reactant")]
    assert structure_editor.with_named("reaction", "CCO>>CC=O", named) == f"CCO.{aldehyde['smiles']}>{dcm['smiles']}.{amine['smiles']}>CC=O"
    assert structure_editor.with_named("reaction", "CCO>O>CC=O", [(dcm, "product")]) == f"CCO>O>CC=O.{dcm['smiles']}"
    assert structure_editor.with_named("", "", [(aldehyde, "reactant"), (dcm, "reagent")]) == f"{aldehyde['smiles']}>{dcm['smiles']}>"
    assert structure_editor.with_named("structures", "CCO", [(dcm, "reagent")]) == f"CCO\n{dcm['smiles']}"   # no arrow, no roles
    assert structure_editor.with_named("reaction", "CCO>>CC=O", []) == "CCO>>CC=O"
    page = tmp_path / "index.html"
    page.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(structure_editor, "KETCHER", page)
    editor = structure_editor.SchemeEditor()
    assert editor.chosen.isHidden()
    editor.search.picked.emit(dcm, "reagent")   # nothing is drawn yet: the scheme is what was picked
    assert editor.use_button.isEnabled() and editor.text == f">{dcm['smiles']}>"
    assert editor.chosen.text().startswith("Added by name: dichloromethane, reagent or solvent (")
    editor.canvas.heard("drawn:reaction:O=Cc1ccccc1>>OCc1ccccc1")
    scheme = scheme_from_text(editor.text)
    assert (scheme["reactants"], scheme["reagents"], scheme["products"]) == (["O=Cc1ccccc1"], [dcm["smiles"]], ["OCc1ccccc1"])
    editor.search.picked.emit(dcm, "product")   # picked again with another role: it moves, it is not doubled
    assert editor.text == f"O=Cc1ccccc1>>OCc1ccccc1.{dcm['smiles']}"
    editor.chosen.linkActivated.emit(dcm["smiles"])
    assert editor.text == "O=Cc1ccccc1>>OCc1ccccc1" and editor.chosen.isHidden()


def test_keep_says_what_it_did_and_why_the_word_stays(app, bank, session):
    """Keep changes no result word, which without a word of explanation looks as if the button did nothing.
    Keeping is a choice, not evidence: the bank says so, and says when Analyze is needed."""
    from reactionnmr.ui.workbench.structure_bank import kept_sentence
    details = select(app, bank, session, "Conjugate acid of the base")   # a suggestion the spectra leave undecided
    word = details.word.text()
    details.keep.click()
    for _ in range(3):
        app.processEvents()
    kept = next(row for row in session.structures() if row["name"] == "Conjugate acid of the base")
    assert kept["kept"] and kept["result"]["word"] == word == "Possibly"   # keeping moves no result
    assert bank.bar.isVisible() and bank.bar.text() == ("Kept Conjugate acid of the base as one of your structures. Its word stays Possibly: it "
                                                        "comes from the spectra, and keeping adds no evidence. Next experiments says "
                                                        "which spectrum would.")
    assert bank.clear_button.text() == "Close" and bank.details.row["id"] == kept["id"]
    view = bank.scroll.viewport().rect().translated(0, bank.scroll.verticalScrollBar().value())
    assert view.contains(bank.cards[kept["id"]].geometry())   # followed to its new group
    bank.clear_button.click()
    assert bank.bar.isHidden()
    waiting = {"name": "Benzyl alcohol", "listed": False, "result": None}
    assert kept_sentence(waiting) == "Kept Benzyl alcohol. Analyze to include it: it has not been compared with the spectra yet."
    added_since = {"name": "X", "listed": True, "result": {"word": "Not checked", "state": "not_checked", "reason": "r.", "stale": True}}
    assert kept_sentence(added_since).endswith("Analyze to include it: it has not been compared with the spectra yet.")
    no_shifts = dict(added_since, result=dict(added_since["result"], stale=False, reason="It has no predicted shifts yet."))
    assert kept_sentence(no_shifts) == "Kept X. It stays not checked: It has no predicted shifts yet."
    select(app, bank, session, "4-phenylbutan-2-ol")   # another structure opened: the sentence goes
    assert bank.bar.isHidden()


def test_keeping_the_apps_assignment_says_it_moves_no_result(app, bank, session):
    details = select(app, bank, session, "N-alkyl N-tosyl amide")
    line = next(line for line in details.assignment_rows if line.verb == "Keep")
    line.acted.emit()
    for _ in range(3):
        app.processEvents()
    assert bank.bar.text() == "Kept as your assignment. Your assignments are shown beside the app's result and do not change it."


def test_the_role_standard_makes_a_compound_the_internal_standard_listed_once(app, bank, session):
    details = select(app, bank, session, "triphenylphosphine")
    phosphine = details.row["id"]
    details.role_actions["standard"].trigger()
    for _ in range(3):
        app.processEvents()
    assert session.internal_standard() == "triphenylphosphine" and session.internal_standard_id() == phosphine
    assert bank.details.role_actions["standard"].isChecked() and not bank.details.role_actions["reagent"].isChecked()
    assert bank.cards[phosphine].facts.text() == "internal standard"
    assert all(phosphine not in [row["id"] for row in rows] for heading, rows in
               reference_choices(session.structures(), None, phosphine) if heading != "Internal standard")
    bank.relative.fill()
    offered = [action.text() for action in bank.relative.choices.actions()]
    assert offered.count("triphenylphosphine") == 1 and offered[offered.index("triphenylphosphine") - 1] == "Internal standard"
    bank._tick_standard()   # the More menu ticks a standard chosen through its Role
    assert bank.standard_actions["triphenylphosphine"].isChecked()
    bank.details.role_actions["reagent"].trigger()   # given another role, it is no longer the standard
    for _ in range(3):
        app.processEvents()
    assert session.internal_standard() == "" and bank.details.role_actions["reagent"].isChecked()


def test_an_amount_per_declared_standard_reads_as_an_nmr_yield_once_the_starting_material_is_stated(app, tmp_path, monkeypatch):
    """Amounts are NMR yields only if the user specifies the standard and starting material. Read on the example as
    the app alone analyzed it: where a full analysis judged, its own amounts lead."""
    from reactionnmr import detailed
    from reactionnmr.example import example_path
    from reactionnmr.store import Store
    monkeypatch.setattr(Session, "_measure_amounts", lambda self, screen=None: None)
    path = example_path(tmp_path / "alone")
    with Store(path) as store:
        for kind in (detailed.KIND, "consultation"):
            for record in store.list(kind):
                store.delete(kind, record["id"])
    session = Session(path)
    try:
        ids = {row["name"]: row["id"] for row in session.structures()}
        measured = session._result
        monkeypatch.setattr(session, "_result", lambda candidate_id, timepoint_id: dict(   # the standard set to 1 by the chemist's own choice
            measured(candidate_id, timepoint_id), ratio=.62, low=.6, high=.64,
            ratio_reference={"id": ids["Reduced azodicarboxylate"], "by": "chosen"}))
        session._cache.clear()
        assert "percent_words" not in session.result(ids["N-alkyl N-tosyl amide"])          # no standard stated: a ratio only
        assert session.set_standard("reduced azodicarboxylate 0.5 equiv") == "Internal standard: reduced azodicarboxylate, 0.5 equiv"
        session._cache.clear()
        assert session.nmr_yield()["sentence"] == ("NMR yields are against N-sulfinyl-p-toluenesulfonamide (1 equiv), with reduced "
                                                   "azodicarboxylate at 0.5 equiv, as the conditions state.")
        assert session.result(ids["N-alkyl N-tosyl amide"])["percent_words"] == "31 % NMR yield"
        assert session.result(ids["4-phenylbutan-2-ol"])["percent_words"] == "31 % left"          # of a starting material: what is left
        assert "percent_words" not in session.result(ids["tetrahydrofuran"])               # put in, its own charge not stated: no percent
        assert "percent_words" not in session.result(ids["Reduced azodicarboxylate"])      # the standard itself has no yield
    finally:
        session.close()


def test_a_standard_drawn_in_the_scheme_and_picked_from_the_list_is_one_structure(app, bank, session):
    tmb = session.add_structure("COc1cc(OC)cc(OC)c1", "TMB")
    session.set_structure_role(tmb, "reagent")
    listed = session.set_internal_standard("1,3,5-Trimethoxybenzene")
    for _ in range(3):
        app.processEvents()
    same = [row for row in session.structures() if row["smiles"] == "COc1cc(OC)cc(OC)c1"]
    assert listed == tmb and len(same) == 1 and session.internal_standard_id() == tmb
    choices = reference_choices(session.structures(), None, session.internal_standard_id())
    assert sum(tmb in [row["id"] for row in rows] for _, rows in choices) == 1 and ("Internal standard", [same[0]]) in [
        (heading, rows) for heading, rows in choices]
    assert session.ratio_references()["choices"][-1]["group"] in ("internal standard", "other") and any(
        choice["id"] == tmb and choice["group"] == "internal standard" for choice in session.ratio_references()["choices"])


def test_the_search_waits_for_a_pause_in_the_typing_and_enter_acts_on_what_is_typed(app):
    from reactionnmr.ui.workbench.name_search import NameSearch
    holder = QWidget()
    QVBoxLayout(holder).addWidget(search := NameSearch(), 0, Qt.AlignmentFlag.AlignTop)
    holder.resize(520, 640)
    holder.show()
    picked = []
    search.picked.connect(lambda compound, role: picked.append(compound["name"]))
    searches = []
    original = search.find
    search.find = lambda: (searches.append(search.field.text()), original())[1]
    search.field.setFocus()
    QTest.keyClicks(search.field, "toluene")
    assert searches == [] and search.pause.isActive()   # seven keys, no search yet
    QTest.keyClick(search.field, Qt.Key.Key_Return)    # Enter before the pause ends: the rows of "toluene", not of nothing
    assert searches == ["toluene"] and picked == ["toluene"]
    holder.close()


# ---- look-alikes: one folded row per set of shared signals, and the model's proposals nothing speaks for -----------

CROWD = (("OC1CCN(C(=O)OC(C)(C)C)CC1", "Boc piperidinol"), ("OC1CCNCC1", "Piperidinol"),
         ("CC(=O)OC1CCN(C(=O)OC(C)(C)C)CC1", "Boc piperidinyl acetate"), ("O=C(c1ccccc1)OC1CCNCC1", "Piperidinyl benzoate"),
         ("O=C1CCC(O)CC1", "Hydroxycyclohexanone"), ("CS(=O)(=O)N1CCC(O)CC1", "Mesyl piperidinol"))


def crowded(app, session, bank):
    """A made-up crowded run: six structures a consultation proposed beside the example's, four of them Cannot tell
    apart sharing one signal set, two with no evidence at all, and the example's own suggestion in the same group."""
    ids = [session.add_structure(smiles, name, origin="suggested by the consultation") for smiles, name in CROWD]
    rows = session.structures()
    apart = {*ids[:4], next(row["id"] for row in rows if row["name"] == "Conjugate acid of the base")}
    changed = [dict(row, result={"word": "Possibly", "state": "apart", "reason": "", "ratio": None, "stale": False})
               if row["id"] in apart | set(ids[4:]) else row for row in rows]
    session.structures = lambda: changed
    group = [row["id"] for row in changed if row["id"] in apart]
    session.lookalikes = lambda timepoint_id=None: {"groups": [{"kind": "19F", "ids": group, "shared": "their ¹⁹F signal: −165.07 ppm"}],
                                                    "no_evidence": ids[4:]}
    bank.refresh()
    for _ in range(3):
        app.processEvents()
    return ids


def folds(bank):
    from reactionnmr.ui.workbench.structure_bank import GroupRow
    return {row.key: row for row in bank.body.findChildren(GroupRow) if row.isVisible()}


def test_look_alikes_are_one_folded_row_and_proposals_with_no_evidence_one_fold(app, bank, session):
    """Look-alikes grouped: 23 cards of Cannot tell apart buried the few compounds that mattered."""
    ids = crowded(app, session, bank)
    rows = folds(bank)
    assert set(rows) == {next(key for key in rows if key.startswith("19F:")), "no evidence"}
    group = rows[next(key for key in rows if key.startswith("19F:"))]
    assert group.text.text() == "5 compounds share their ¹⁹F signal: −165.07 ppm" and group.word.text() == "Possibly"
    assert len([label for label in group.findChildren(QLabel) if label.pixmap() is not None and not label.pixmap().isNull()]) == 5
    assert rows["no evidence"].text.text() == "Considered, no evidence (2)" and rows["no evidence"].link is not None
    assert not set(ids) & set(bank.cards)   # folded: no member has a row of its own
    assert bank.headings["Possibly"].number.text() == "12"   # the section still counts every member (6 + 6)

    group.toggled.emit(group.key)   # a click opens it: its members' rows stand in under it
    for _ in range(3):
        app.processEvents()
    assert set(ids[:4]) <= set(bank.cards) and all(bank.cards[key].property("indent") for key in ids[:4])
    assert all(bank.cards[key].y() > folds(bank)[group.key].y() for key in ids[:4])
    assert not set(ids[4:]) & set(bank.cards)


def test_opening_a_structure_inside_a_fold_opens_the_fold_and_folding_it_closes_the_structure(app, bank, session):
    ids = crowded(app, session, bank)
    session.select_structure(ids[5])   # as a click on its peak in a viewer would
    for _ in range(4):
        app.processEvents()
    assert ids[5] in bank.cards and bank.details is not None and bank.details.row["id"] == ids[5]
    assert bank.cards[ids[5]].tick is not None and bank.details.keep is not None   # the row keeps its box, Keep and Dismiss
    folds(bank)["no evidence"].toggled.emit("no evidence")
    for _ in range(4):
        app.processEvents()
    assert session.selected_structure() == "" and ids[5] not in bank.cards


def test_the_session_gathers_what_it_cannot_tell_apart_from_the_saved_comparison(session):
    """``Session.lookalikes`` reads the comparison's rows and the 19F evidence; a model's proposal with no own signal and
    no mass is set apart, the others are grouped by the 19F signals they fit."""
    ids = [session.add_structure(smiles, name, origin="suggested by the consultation") for smiles, name in CROWD[:3]]
    scheme = next(row["id"] for row in session.structures() if row["name"] == "N-alkyl N-tosyl amide")
    rows = [{"candidate_id": key, "eligible": True, "mixture_fit": {"call": "undetermined", "trades_with": []},
             "fluorine": {"status": "fits", "signals": ["F1"]}} for key in (scheme, ids[0])]
    session._screen = lambda timepoint_id=None: {"results": rows, "stale": False, "fluorine": {"signals": [{"id": "F1", "ppm": -165.07}]}}
    session.result = lambda key, timepoint_id=None: {"state": "apart" if key in (scheme, *ids) else "found", "stale": False}
    found = session.lookalikes()
    assert found["groups"][0] == {"kind": "19F", "ids": [scheme], "shared": "their ¹⁹F signal: −165.07 ppm, and their ¹H signals"}
    assert found["no_evidence"] == ids   # none was kept, no mass was typed


def test_after_an_analysis_from_lc_ms_only_the_counts_say_the_words_about_masses(app, tmp_path):
    from made_up_samples import lcms_only_store
    from reactionnmr import headless
    store, controller = lcms_only_store(tmp_path)
    assert headless.analyse(store, controller, say=lambda line: None) is None
    path = store.path
    store.close()
    session = Session(path)
    bank = StructureBank(session)
    try:
        bank.resize(400, 900)
        bank.show()
        app.processEvents()
        assert {key: chip.text() for key, chip in bank.chips.items()} == {
            "tentative": "1 mass seen", "apart": "2 same mass", "not_checked": "1 mass not seen"}
        assert not bank.relative.isVisible()   # no NMR words, no ratios
    finally:
        bank.close()
        session.close()


def test_an_alternative_that_shares_a_compounds_signals_is_a_line_under_its_card_and_no_card_of_its_own(app, bank, session):
    """The guard keeps a proposal with no NMR signal of its own as the compound's alternative."""
    product = next(row["id"] for row in session.structures() if row["name"] == "N-alkyl N-tosyl amide")
    session.alternatives = lambda: {product: [{"id": "alt", "name": "triflyl enamine", "smiles": "C", "from": "consultation",
                                               "shares": ["1H 6.44"], "own": {"lcms": "m/z 260.1 [M+H]+ at 3.14 min", "mass": 259.0854}}]}
    bank.refresh()
    for _ in range(3):
        app.processEvents()
    lines = [label for label in bank.body.findChildren(QLabel) if label.text().startswith("An alternative that shares its signals")]
    assert len(lines) == 1 and "triflyl enamine (shares 1H 6.44); its own: m/z 260.1" in lines[0].text()
    assert lines[0].y() > tile(bank, "N-alkyl N-tosyl amide").y() and lines[0].property("indent")
    assert "triflyl enamine" not in [made.row["name"] for made in bank.cards.values()]   # no card of its own


def test_the_details_say_what_a_structure_was_proposed_for_by_nmr_and_by_mass_spec(app, bank, session):
    """What a structure was proposed for comes from the records that say so; a scheme compound counts under neither,
    whatever is recorded. Its counts above the list went on 2026-12-03 (the verdict words alone)."""
    from reactionnmr import candidate_pool
    from reactionnmr.tubes import _canonical
    from reactionnmr.ui.workbench.session import proposal_targets
    consulted = session.add_structure("COC(=O)C=Cc1ccc(Br)cc1", "Bromo ester", origin="suggested by the consultation")
    examined = session.add_structure("COC(=O)CC(O)c1ccccc1", "Aldol ester", origin="suggested by the detailed analysis")
    made = session.add_structure("OC(c1ccccc1)C(O)c1ccccc1", "Hydrobenzoin")
    pooled = session.add_structure("CC(=O)c1ccccc1", "Acetophenone")
    session.store.put("candidate", dict(session.store.get("candidate", made), origin="by mechanism",
                                        source="by mechanism for M 214.1 (2 x PhCHO + 2 H)"))
    session.store.put("candidate", dict(session.store.get("candidate", pooled), origin="pooled", source="pooled from another reaction"))
    scheme = next(row["id"] for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    session.store.put("consultation", {"id": "look-1", "look": 1, "by_candidate": {
        consulted: {"smiles": "COC(=O)C=Cc1ccc(Br)cc1", "explains": "the doublet at 6.4", "lc_peaks": [{"mz": 241.0, "retention_time_min": 2.1, "timepoint": "T1", "adduct": "[M+H]+"}],
                    "evidence": {"explains": ["1H 6.41", "m/z 241.0"]}},
        scheme: {"smiles": "CC(O)CCc1ccccc1", "explains": "", "evidence": {"explains": ["1H 3.79"]}}}})
    session.store.put("detailed-analysis", {"id": "detailed-1", "by_candidate": {
        examined: {"evidence": [{"technique": "HSQC", "observed": "4.95/70.4"}, {"technique": "UV", "observed": "254 nm"}]}}})
    session.store.put(candidate_pool.KIND, {"id": "candidate-proposals-1", "families": [],
                                            "masses": [{"mz": 121.1, "proposals": [{"smiles": "CC(=O)c1ccccc1"}]}]})
    by_id, by_pool = proposal_targets(session.store)
    assert by_id[consulted] == {"nmr": ["1H 6.41"], "mass": ["m/z 241.0"]}
    assert by_id[examined] == {"nmr": ["HSQC 4.95/70.4"]} and by_id[made] == {"mass": ["M 214.1"]}
    assert pooled not in by_id and by_pool[_canonical("CC(=O)c1ccccc1")] == {"mass": ["m/z 121.1"]}
    session._changed("structures")
    app.processEvents()
    rows = {row["name"]: row["proposed_for"] for row in session.structures()}
    assert rows["4-phenylbutan-2-ol"] == {"nmr": [], "mass": []}               # a scheme compound: neither
    assert rows["Acetophenone"] == {"nmr": [], "mass": []}                     # pooled from another reaction: nothing says what for
    assert rows["Hydrobenzoin"] == {"nmr": [], "mass": ["M 214.1"]} and rows["Aldol ester"] == {"nmr": ["HSQC 4.95/70.4"], "mass": []}
    details = select(app, bank, session, "Bromo ester")
    assert details.proposed.text() == "Proposed for: 1H 6.41, m/z 241.0"


def test_every_structure_carries_a_number_that_is_never_given_again(app, bank, session):
    """Every structure in the bank has a number: shown on each row and in the details, the
    label every question to a model gives it (C3 is (3)), and never reused, so that old answers keep naming the same compound."""
    from reactionnmr import consult
    numbers = {row["id"]: row["number"] for row in session.structures()}
    assert len(set(numbers.values())) == len(numbers) and min(numbers.values()) == 1   # the example's own gaps: structures removed before
    assert all(made.number.text() == f"({numbers[key]})" for key, made in bank.cards.items())
    listed = {item["id"]: item for item in consult.packet(session.store, unexplained=False)["listed"]}
    assert all(listed[row["id"]]["label"] == f"C{row['number']}" for row in session.structures() if row["listed"])
    gone = next(row for row in session.structures() if row["name"] == "4-phenylbutan-2-ol")
    session.remove_structure(gone["id"])
    added = session.add_structure("CCCCO", "1-Butanol")
    after = {row["id"]: row["number"] for row in session.structures()}
    assert after[added] == max(numbers.values()) + 1   # the number of the removed compound is not given again
    assert session.add_structure("CC(O)CCc1ccccc1", "4-phenylbutan-2-ol") == gone["id"]
    assert next(row["number"] for row in session.structures() if row["id"] == gone["id"]) == gone["number"]
    select(app, bank, session, "1-Butanol")
    assert bank.details.name.text().startswith(f"({after[added]}) ")


def test_a_found_compound_shows_its_assignments_as_an_si_listing(app, bank, session):
    """A compound that is Found or Likely has a button in its details that shows its assignments in the form of a
    paper's Supporting Information; a compound that is only Possibly has none."""
    select(app, bank, session, "N-alkyl N-tosyl amide")
    assert bank.details.si is not None
    dialog = bank._si(bank.details.row)
    box = dialog.findChild(QPlainTextEdit)
    assert box.toPlainText().startswith("Reading")   # made on a worker thread: the window is not held
    end = time.monotonic() + 60
    while box.toPlainText().startswith("Reading") and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    text = box.toPlainText()
    assert text.startswith("1H NMR (") and " δ " in text and "H)" in text
    shifts = [float(item.split(" (")[0].split("–")[0]) for item in text.split(" δ ", 1)[1].split(";")[0].rstrip(".").split("), ")]
    assert shifts == sorted(shifts, reverse=True)
    dialog.close()
    select(app, bank, session, "triphenylphosphine")   # Possibly: no button
    assert bank.details.si is None


def pubchem(monkeypatch, held):
    """Stand in for PubChem, which holds the compounds whose InChIKey begins with one of ``held``; returns the list the
    requests are written to. A compound it holds has 3 papers and 12 patents."""
    from reactionnmr import known_compounds
    from reactionnmr.ui.workbench import release
    asked = []

    def fetch(path, timeout=0.):
        asked.append(path)
        if "/property/" in path:
            return {"PropertyTable": {"Properties": [{"CID": 240, "PatentCount": 12, "LiteratureCount": 3}]}} if any(key in path for key in held) else {}
        if "/xrefs/" in path:
            return {"InformationList": {"Information": [{"CID": 240, "SourceCategory": ["Chemical Vendors"]}]}}
        return {"Record": {}}
    monkeypatch.setattr(known_compounds, "fetch", fetch)
    monkeypatch.setattr(known_compounds, "PAUSE_S", 0.)
    release.set_lookups(True)   # the chemist said yes
    return asked


def answered(app, session, count):
    """Wait until PubChem's stand-in has answered for ``count`` structures and the bank has followed."""
    deadline = time.monotonic() + 10
    while len(session._known) < count and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    QTest.qWait(100)


def test_after_the_results_each_known_compound_s_row_carries_the_symbol(app, session, monkeypatch):
    asked = pubchem(monkeypatch, held=["GDWRKZLROIFUML"])   # 4-phenylbutan-2-ol alone
    bank = StructureBank(session)
    assert tile(bank, "4-phenylbutan-2-ol").known.isHidden()   # nothing is shown before PubChem answered
    bank.resize(400, 900)
    bank.show()
    made = dict(bank.cards)
    answered(app, session, 28)
    assert not tile(bank, "4-phenylbutan-2-ol").known.isHidden() and "3 papers, 12 patents" in tile(bank, "4-phenylbutan-2-ol").known.toolTip()
    assert all(row.known.isHidden() for row in bank.cards.values() if row.row["name"] != "4-phenylbutan-2-ol")
    assert bank.cards == made   # the symbol is set in place: no row was made again
    # each listed structure's InChIKey, then PubChem's own number for the one it holds: nothing else is sent
    assert sum("/property/" in path for path in asked) == 28 and len(asked) == 30
    assert all(path.startswith("pug/compound/inchikey/") or "/cid/240/" in path or "/compound/240/" in path for path in asked)
    details = select(app, bank, session, "4-phenylbutan-2-ol")
    assert "In PubChem: 3 papers, 12 patents" in details.known.text() and 'href="pubchem"' in details.known.text()
    details = select(app, bank, session, "Reduced azodicarboxylate")
    assert "Not in PubChem" in details.known.text() and "href" not in details.known.text()
    bank.refresh()   # asked once in a session, and kept on this computer
    QTest.qWait(100)
    assert len(asked) == 30
    bank.close()


def test_with_the_lookup_switched_off_nothing_is_sent_and_kept_answers_still_show(app, session, monkeypatch):
    from datetime import date

    from reactionnmr import known_compounds, reported
    from reactionnmr.ui.workbench import release
    asked = pubchem(monkeypatch, held=["GDWRKZLROIFUML"])
    release.set_lookups(False)
    bank = StructureBank(session)
    QTest.qWait(50)
    assert session._known_thread is None and asked == []   # no kept answers either: not even a thread
    bank.close()
    known_compounds.keep(reported.key("CC(O)CCc1ccccc1"), {"cid": 240, "papers": 5, "patents": 0, "vendors": 0, "nmr": [],
                                                           "asked_on": date.today().isoformat()})
    bank = StructureBank(session)
    bank.show()
    answered(app, session, 1)
    assert not tile(bank, "4-phenylbutan-2-ol").known.isHidden() and asked == []
    bank.close()


def test_pubchem_is_asked_only_after_the_chemist_says_yes_to_the_question_put_once(app, session, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from reactionnmr.ui.workbench import release
    asked = pubchem(monkeypatch, held=["GDWRKZLROIFUML"])
    release._settings().remove(release.LOOKUP_SETTING)   # a fresh install: never asked
    assert not release.lookups_on()
    bank = StructureBank(session)
    bank.show()
    QTest.qWait(50)
    question = release._question
    assert isinstance(question, QMessageBox) and question.isVisible() and asked == []   # nothing sent before the answer
    assert app.activeModalWidget() is None and not question.isModal()   # the window still takes clicks and drags
    bank.refresh()
    QTest.qWait(50)
    assert release._question is question   # put once, however often the bank is built again
    yes = next(button for button in question.buttons() if button.text() == "Ask PubChem")
    yes.click()
    answered(app, session, 28)
    assert release.lookups_on() and release._question is None and sum("/property/" in path for path in asked) == 28
    assert not tile(bank, "4-phenylbutan-2-ol").known.isHidden()
    bank.close()


def test_closing_the_pubchem_question_counts_as_no_and_it_is_not_put_again(app, session, monkeypatch):
    from reactionnmr.ui.workbench import release
    asked = pubchem(monkeypatch, held=["GDWRKZLROIFUML"])
    release._settings().remove(release.LOOKUP_SETTING)
    bank = StructureBank(session)
    bank.show()
    QTest.qWait(50)
    release._question.reject()   # Escape or the window's close button
    QTest.qWait(50)
    assert release.lookups_asked() and not release.lookups_on() and release._question is None
    bank.refresh()
    QTest.qWait(100)
    assert release._question is None and asked == [] and session._known_thread is None
    bank.close()


def test_reported_data_pasted_for_a_compound_are_kept_shown_and_given_to_claude(app, bank, session):
    from reactionnmr import consult
    from reactionnmr.ui.workbench.structure_library import ReportedDialog
    words = {row["id"]: row["result"]["word"] for row in session.structures() if row["result"]}
    details = select(app, bank, session, "4-phenylbutan-2-ol")
    assert '<a href="reported">Add reported data</a>' in details.reported.text()
    chosen = session.selected_structure()
    dialog = ReportedDialog("4-phenylbutan-2-ol", session.reported(chosen))
    assert dialog.entry() == ("", "")
    dialog.text.setPlainText("¹H NMR (CDCl3) δ 3.83 (m, 1H),\n1.23 (d, 3H)")
    dialog.source.setText("doi:10.0000/example")
    session.set_reported(chosen, *dialog.entry())
    evidence_read(app, session)
    QTest.qWait(150)
    kept = {"text": "¹H NMR (CDCl3) δ 3.83 (m, 1H), 1.23 (d, 3H)", "source": "doi:10.0000/example"}
    assert session.store.get("candidate", chosen)["reported"] == kept == session.reported(chosen)
    assert "Reported data (doi:10.0000/example): ¹H NMR (CDCl3) δ 3.83 (m, 1H), 1.23 (d, 3H)" in bank.details.reported.text()
    assert ReportedDialog("4-phenylbutan-2-ol", session.reported(chosen)).entry() == (kept["text"], kept["source"])   # Edit starts from it
    told = consult._told(consult.packet(session.store))
    assert any(line.endswith(f"from the chemist (doi:10.0000/example): {kept['text']}") for line in told)
    assert {row["id"]: row["result"]["word"] for row in session.structures() if row["result"]} == words   # no word reads it
    session.set_reported(chosen, "")
    evidence_read(app, session)
    QTest.qWait(150)
    assert "reported" not in session.store.get("candidate", chosen) and session.reported(chosen) is None
    assert '<a href="reported">Add reported data</a>' in bank.details.reported.text()
