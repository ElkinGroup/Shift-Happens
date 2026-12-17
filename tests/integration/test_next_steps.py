"""The band under the viewers: the findings in plain sentences, the consultation's reading, and what to run next."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import re
from html import escape

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

from reactionnmr import consult
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import consult_widgets, next_steps
from reactionnmr.ui.workbench.experiment_window import FROM_MODEL
from reactionnmr.ui.workbench.next_steps import (CONSULTATION, ESSENTIALS, FINDINGS, GENERAL, HAPPENED, NOTHING_OPEN, STALE, THE_MODELS,
                                                 TURN_ON, TWO_COLUMNS, amount_tip, story_html,
                                                 NextSteps, essentials, findings, shift_of,
                                                 spectrum_for, steps)
from reactionnmr.ui.workbench.session import Session
from reactionnmr.ui.workbench.window import clipped_text

NAMES = {"e": "methyl (E)-cinnamate", "z": "methyl (Z)-cinnamate", "ylide": "Wittig reagent", "tppo": "triphenylphosphine oxide",
         "acid": "cinnamic acid"}
FIRST = "methyl (E)-cinnamate, methyl (Z)-cinnamate, Wittig reagent share every predicted signal in the spectra acquired."
SECOND = "cinnamic acid, triphenylphosphine oxide explain the same ¹H signals."
HSQC_CHECKED = "What the recommendation was checked on, as a row of advice carries it."
SOLVENT_CHECKED = "On a public table of 49 small compounds, two overlapping signals were measured apart in 204 of 245 cases."
ONLY_PROTON = "The ¹H fit needs it to explain the spectrum, and a ¹H spectrum alone cannot confirm it. An HSQC or ¹³C spectrum would."


def row(kind, run, sentence, open_text, open_ids, helps=(), details=(), time="", checked="", stale=False):
    """One row of the app's own advice as ``Session.next_steps`` gives it."""
    return {"kind": kind, "run": run, "sentence": sentence, "details": list(details), "open": open_text, "open_ids": list(open_ids),
            "compound_ids": list(helps), "signals": [], "time": time, "checked": checked, "timepoint_id": "sample-1", "stale": stale}


def advice():
    first, second = ["e", "z", "ylide"], ["acid", "tppo"]
    return [
        row("experiment", "HSQC", "HSQC (tens of minutes): predicted to help with 2 of 3 compounds.", FIRST, first, ["e", "z"],
            ["methyl (E)-cinnamate: =CH predicted at 6.44 / 117.9 ppm.", "No signal of their own there: Wittig reagent."],
            "tens of minutes", HSQC_CHECKED),
        row("solvent", "benzene-d₆", "benzene-d₆: predicted to pull a ¹H signal of 1 of 3 compounds clear of the others.", FIRST, first,
            ["e"], ["methyl (E)-cinnamate: =CH H, now predicted at 6.44 ppm; there 0.22 ppm clear."], checked=SOLVENT_CHECKED),
        row("other", "LC-MS", "Wittig reagent (334.11 Da) differs in mass from the others, so an observed mass would tell them apart.",
            FIRST, first),
        row("experiment", "HSQC", "HSQC (tens of minutes): predicted to help with 1 of 2 compounds.", SECOND, second, ["acid"],
            ["cinnamic acid: =CH predicted at 6.45 / 117.3 ppm."], "tens of minutes", HSQC_CHECKED),
        row("other", "Authentic material", "no experiment here is predicted to give triphenylphosphine oxide a signal of its own.",
            SECOND, second),
        row("none", "", SECOND + " No further NMR experiment in this solvent is predicted to help.", SECOND, second),
    ]


def structure(key, name, state, reason="", role="", ratio=None, reference="", origin="scheme", kept=True, stale=False):
    """One row of ``Session.structures`` as far as the findings read it."""
    words = {"found": "Found", "tentative": "Possibly", "apart": "Possibly", "not_found": "Not found", "not_checked": "Not checked"}
    return {"id": key, "name": name, "role": role, "origin": origin, "kept": kept, "marker": 0,
            "result": {"state": state, "word": words[state], "reason": reason, "ratio": ratio, "stale": stale,
                       "ratio_reference": {"id": reference, "by": "intended product"} if reference else None}}


def keep_reply(session, experiments, findings=""):
    """Keep a hand-written second-look reply with the experiment, as the copy-and-paste route does."""
    data = consult.packet(session.store)
    labels = {item["label"]: item["id"] for item in data["listed"]}
    reply = json.dumps({"scheme_differs": "", "findings": findings, "structures": [], "experiments": experiments})
    consult.suggest(session, consult.pasted(reply, [item["smiles"] for item in data["listed"]], labels, look=2))
    return labels


@pytest.fixture
def example(tmp_path):
    """The tarragon example as it ships: analyzed by the app alone, no reply of a model kept, ¹H and two maps."""
    from reactionnmr.example import example_path
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    session = Session(example_path(tmp_path, "tarragon"))
    yield session
    session.close()
    app.processEvents()


def band_in_a_window(session, width=1200):
    from PySide6.QtWidgets import QScrollArea
    session.story()                         # read here: the band reads it on a worker thread and shows it when there
    holder = QWidget()                      # as in the frame: the Overview in a scroll area, in a place that is shown
    layout = QVBoxLayout(holder)
    band = NextSteps(session)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(band)
    band.refresh()   # setWidget shows it; the piece hides itself again before an analysis
    layout.addWidget(scroll)
    holder.resize(width, 400)
    holder.show()
    QApplication.processEvents()
    return holder, band


def test_the_findings_say_what_was_found_what_is_open_and_why_and_whether_the_scheme_fits():
    said = findings([
        structure("e", "methyl (E)-cinnamate", "found", role="product", ratio=1.0, reference="e"),
        structure("tppo", "triphenylphosphine oxide", "found", ratio=0.874, reference="e"),
        structure("ald", "benzaldehyde", "tentative", ONLY_PROTON, role="reactant", ratio=0.21, reference="e"),
        structure("z", "methyl (Z)-cinnamate", "tentative", ONLY_PROTON),
        structure("acid", "cinnamic acid", "tentative", "Its own signal is only near a peak."),
        structure("ylide", "Wittig reagent", "apart", "Its ¹H signals coincide with those of methyl (E)-cinnamate."),
        structure("water", "water", "not_found"),
        structure("new", "ethyl acetate", "tentative", ONLY_PROTON, origin="suggested by the app", kept=False)])
    assert said == [
        "Found: methyl (E)-cinnamate (1) and triphenylphosphine oxide (0.87).",
        f"Possibly: benzaldehyde (0.21), methyl (Z)-cinnamate and 2 more. Reason for 3 of them: {ONLY_PROTON}",
        "Possibly: Wittig reagent. Its ¹H signals coincide with those of methyl (E)-cinnamate.",
        "Not found: water.",
        "Amounts in brackets are ¹H ratios to methyl (E)-cinnamate = 1, not yields.",
        "The data fit the scheme as drawn: the product is found; the starting material is possibly there.",
        "Newly suggested, to keep or dismiss under Structures: ethyl acetate."]
    assert findings([]) == [] and findings([{"id": "a", "name": "A", "result": None}]) == []


def test_findings_without_anything_found_say_so_and_results_out_of_date_come_first():
    said = findings([structure("p", "product A", "not_found", role="product", stale=True),
                     structure("q", "product B", "not_found", role="product"),
                     structure("s", "the aldehyde", "tentative", "Only the ¹H spectrum speaks for it.", role="reactant")])
    assert said == [STALE, "None of the 3 compounds compared is found.",
                    "Possibly: the aldehyde. Only the ¹H spectrum speaks for it.", "Not found: product A and product B.",
                    "The data do not show the product of the scheme as drawn: the 2 products are not found; the starting material is possibly there."]
    mixed = findings([structure("p", "A", "found", role="product"), structure("q", "B", "tentative", "Too few signals.", role="product")])
    assert mixed[-1] == "Whether the reaction went as drawn is open: A is found; B is possibly there."


def test_a_setting_that_names_one_shift_gives_the_position_and_the_spectrum_to_show(example):
    assert shift_of("irradiate 6.44 ppm") == 6.44 and shift_of("a correlation 3.79 / 167.4") is None
    assert shift_of("irradiate 6.44 ppm, mixing 500 ms, then 5.94 ppm") is None and shift_of("") is None
    proton = example.experiments(example.selected_timepoint())[0]["id"]
    assert spectrum_for(example, "irradiate 6.44 ppm") == proton
    assert spectrum_for(example, "the ¹³C signal near 167.4 ppm") is None     # the example holds no 1D ¹³C spectrum


def test_each_proposed_experiment_is_a_small_card_that_opens_and_the_consultations_reading_stands_apart(example):
    listed = consult.packet(example.store)["listed"]
    one, two = listed[1], listed[2]
    reading = "The fraction is mainly DMC-2. Its regioisomer cannot be ruled out from the proton spectrum alone."
    labels = keep_reply(example, [
        {"experiment": "selective 1D NOESY", "setting": "irradiate 6.44 ppm", "settles": [one["label"], two["label"]],
         "shows": {one["label"]: "enhancement of the ortho aromatic H only", two["label"]: "enhancement of the other vinyl H at 5.94"}},
        {"experiment": "HMBC", "setting": "a correlation 3.79 / 167.4", "settles": [one["label"]],
         "shows": {one["label"]: "methyl H to the ester carbonyl"}}], reading)
    holder, band = band_in_a_window(example, width=1500)            # the whole band: both summaries side by side
    chosen, peaks = [], []
    example.structure_selected.connect(chosen.append)
    example.peak_selected.connect(lambda spectrum, peak: peaks.append((spectrum, peak)))
    assert band.isVisible() and band.source.text() == THE_MODELS and len(band.cards) == 2
    assert band.rows == [] and not band.note.isVisible()            # the app's own advice is not shown beside the proposals
    # the app's own account is the story (what happened in this reaction), apart from the model's reading
    told = [(place, item) for place, item in enumerate(band.story) if item.get("kind") != "caution"]
    assert band.sentences.found_title.text() == HAPPENED and told and band.summary.text() == story_html(told, {
        item["id"]: item["name"] for item in example.structures()})
    assert band.heard.isVisible() and band.reading.text() == reading and reading not in band.summary.text()
    card, second = band.cards
    names = {item["id"]: item["name"] for item in example.structures()}
    first_id, second_id = labels[one["label"]], labels[two["label"]]
    assert card.title.text() == "Selective 1D NOESY" and "irradiate 6.44 ppm" in card.line.text() and list(card.names) == [first_id, second_id]
    assert names[second_id] in card.names[second_id].text()
    assert "enhancement of the other vinyl H at 5.94" in card.toolTip()      # what each would show: on hover
    card.names[second_id].linkActivated.emit(second_id)             # a click on a compound selects it
    assert chosen == [second_id]
    card.line.linkActivated.emit("#")                               # a click on the setting shows its shift in the viewer
    assert peaks == [(example.experiments(example.selected_timepoint())[0]["id"], {"ppm": 6.44, "ppm2": None})]
    assert second.title.text() == "HMBC" and second.shift is None and second.line.text() == "a correlation 3.79 / 167.4"
    card.opened.emit()                                              # opened in full, in a window of its band's window
    window = band._window
    assert window.isVisible() and window.parent() is holder and window.windowTitle() == "Selective 1D NOESY"
    assert "enhancement of the other vinyl H at 5.94" in window.texts and "irradiate 6.44 ppm" in window.texts
    assert FROM_MODEL in window.texts
    next(button for button in window.findChildren(QPushButton) if button.text() == names[first_id]).click()
    assert chosen == [second_id, first_id]                          # a compound's name selects it
    second.opened.emit()                                            # another card replaces what the one window shows
    assert band._window is window and window.windowTitle() == "HMBC" and "methyl H to the ester carbonyl" in window.texts
    window.close_button.click()
    assert not window.isVisible()
    assert clipped_text(band) == []                                 # no word of the Overview is cut off (it scrolls in its panel)
    keep_reply(example, [])                                         # a later consultation that proposes none leaves the earlier ones
    example.changed.emit("results")
    assert len(band.cards) == 2
    holder.close()


def test_without_proposals_one_quiet_line_says_why_in_the_consultations_words_and_the_apps_advice_is_marked_as_general(example, monkeypatch):
    route = {"is": "key"}   # chosen, with no key stored: copy and paste until one is
    monkeypatch.setattr(consult_widgets, "mode", lambda: "paste")
    monkeypatch.setattr(consult_widgets, "chosen", lambda: route["is"])
    monkeypatch.setattr(consult_widgets, "stored_key", lambda: None)
    holder, band = band_in_a_window(example)
    assert band.isVisible() and band.cards == [] and band.rows == [] and not band.heard.isVisible() and not band.scroll.isVisible()
    assert not band.sentences.switch.isVisible() and clipped_text(band) == []     # no reading: the findings alone, under their heading
    assert band.sentences.found_title.text() == HAPPENED and 'href="compound:' in band.summary.text()   # it needs no consultation
    assert not band.source.isVisible() and band.note.isVisible()
    assert band.note.text() == "The consultation proposes the experiments, and no API key is stored for it. " + TURN_ON
    route["is"] = "paste"                                           # a route that asks: why none, and nothing about a key
    example.changed.emit("results")
    assert band.note.text() == consult.advice(example.store)["why_none"] != ""
    keep_reply(example, [])                                         # a second look that answered and proposed nothing
    example.changed.emit("results")
    assert band.note.text() == "The consultation proposed no experiment." and band.cards == []
    known = {item["name"]: item["id"] for item in example.structures()}
    ids = list(known.values())[:2]
    monkeypatch.setattr(example, "next_steps", lambda timepoint_id=None, wait=True: [
        row("experiment", "HSQC", "HSQC (tens of minutes): predicted to help with 2 of 2 compounds.", "", ids, ids,
            ["a signal of its own"], "tens of minutes", HSQC_CHECKED)])
    asked = []
    original = example.next_steps
    monkeypatch.setattr(example, "next_steps", lambda timepoint_id=None, wait=True: asked.append(wait) or original())
    example.changed.emit("results")
    names = {value: key for key, value in known.items()}
    assert band.handle.isVisible() and band.handle.text() == f"{GENERAL} ‹" and not band.side.isVisible()   # closed at first
    assert asked == [] and band.rows == []                          # and the slow advice is not worked out until asked for
    assert not band.scroll.isVisible() and band.cards == [] and band.note.isVisible()            # the quiet line stays
    band.handle.click()                                             # opened with its handle: the short lines, the rest on hover
    assert asked == [False] and band.rows == [f"HSQC (tens of minutes): {names[ids[0]]} and {names[ids[1]]}"]   # never waited for
    assert band.side.isVisible() and band.side_lines.text() == f'<a href="0">· {escape(band.rows[0])}</a>' and HSQC_CHECKED in band.side_lines.toolTip()
    band.side_lines.linkActivated.emit("0")                         # a click on a line: that advice in full, in a window
    assert band._window.isVisible() and band._window.windowTitle() == "HSQC" and HSQC_CHECKED in band._window.texts
    assert names[ids[0]] in band._window.texts and "Takes tens of minutes." in band._window.texts
    QTest.keyClick(band._window, Qt.Key.Key_Escape)                 # Esc closes it
    assert not band._window.isVisible()
    assert band.handle.text() == f"{GENERAL} ›"
    example.changed.emit("results")                                 # while open it is read again with the results
    example.changed.emit("next steps")                              # and when the session's worker has it ready
    assert asked == [False, False, False]
    band.handle.click()
    assert not band.side.isVisible()
    example.changed.emit("results")
    example.changed.emit("next steps")
    assert asked == [False, False, False]                           # closed: not read
    monkeypatch.setattr(next_steps, "OPEN_STATES", ())              # as if every compound were found or not found
    example.changed.emit("results")
    assert band.note.text() == NOTHING_OPEN and band.rows == [] and not band.handle.isVisible()
    holder.close()


def test_the_general_advice_is_cut_to_a_few_short_lines():
    found = steps(advice(), NAMES)
    lines = essentials(found, NAMES)
    assert lines[:2] == ["HSQC (tens of minutes): methyl (E)-cinnamate, methyl (Z)-cinnamate and cinnamic acid",
                         "benzene-d₆ as the NMR solvent: methyl (E)-cinnamate"]
    assert lines[2].startswith("LC-MS: Wittig reagent (334.11 Da) differs") and lines[2].endswith("…")
    assert len(lines) <= ESSENTIALS and not any(line.startswith(("cinnamic acid, triphenylphosphine oxide explain",)) for line in lines)


def test_in_a_narrow_place_a_switch_shows_the_findings_or_the_consultations_reading(example):
    keep_reply(example, [], "The fraction is mainly DMC-2.")
    holder, band = band_in_a_window(example, width=500)             # a narrow Overview: one at a time
    sentences = band.sentences
    assert sentences.viewport().width() < TWO_COLUMNS and sentences.switch.isVisible()
    assert sentences.found.isVisible() and not band.heard.isVisible() and not sentences.found_title.isVisible()
    next(button for button in sentences.choice.buttons() if button.text() == CONSULTATION).click()
    assert band.heard.isVisible() and not sentences.found.isVisible() and band.reading.text() == "The fraction is mainly DMC-2."
    assert clipped_text(band) == []
    holder.resize(1500, 400)                                        # the whole band: side by side, each under its heading
    QApplication.processEvents()
    assert not sentences.switch.isVisible() and sentences.found.isVisible() and band.heard.isVisible()
    assert sentences.found_title.isVisible() and sentences.heard_title.isVisible() and clipped_text(band) == []
    holder.resize(452, 152)                                         # the least the frame gives: the sentences fit their width
    QApplication.processEvents()
    assert sentences.widget().width() <= sentences.viewport().width() and sentences.switch.isVisible()
    holder.close()


def test_before_an_analysis_the_band_is_hidden(tmp_path):
    QApplication.instance() or QApplication([])
    session = Session(tmp_path / "New.rnmr")
    holder, band = band_in_a_window(session)
    try:
        assert not band.isVisible() and band.cards == []
    finally:
        holder.close()
        session.close()


@pytest.fixture
def tarragon(example):
    """The tarragon example with its HMBC taken out, compared again: the advice then offers the HMBC."""
    from reactionnmr import headless, next_experiment
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    session = example
    session.remove_spectrum(next(item["id"] for item in session.experiments() if item["kind"] == "HMBC"))
    captured = capture_screen_inputs(session.store)
    screen = compute_screen(session.store, captured)
    with session.store.transaction():
        session.store.put("spectral-screen", screen)
        session.store.put(headless.LAST_SCREEN, {"id": session.selected_timepoint(), "screen_id": screen["id"]})
    next_experiment.compute(session.store, captured, screen)
    session._changed("results")
    return session


def test_an_experiment_opens_in_full_with_its_compounds_drawn_and_the_shifts_that_decide_them(tarragon):
    """A click on an experiment opens a window with its whole text, the structures it concerns and their shifts.
    On the tarragon isomers the HMBC row names the methoxy correlation that tells DMC-1 from DMC-2."""
    from PySide6.QtWidgets import QLabel
    holder, band = band_in_a_window(tarragon)
    names = {item["id"]: item["name"] for item in tarragon.structures()}
    found = steps(tarragon.next_steps(), names)
    assert found[0]["kind"] == "sample" and "fifth strongest cross-peak" in found[0]["settles"]   # the HSQC's own weakness first
    hmbc = next(step for step in found if step["run"].startswith("HMBC"))
    band.open_advice(hmbc)
    window = band._window
    assert window.isVisible() and window.parent() is holder and window.windowTitle() == "HMBC"
    text = "\n".join(window.texts)
    # with the 1H spectrum and HSQC alone (HMBC and COSY on the 1D scale) one isomer is tentative (which of the two
    # is read from the example, not assumed): the HMBC row names its OMe's correlation to its aromatic C (C-4' or
    # C-4) against the other isomer's, several prediction errors apart
    tentative = names[hmbc["helps"][0]]
    other = next(name for name in names.values() if name.startswith("DMC-") and name != tentative)
    assert "Takes tens of minutes to an hour." in text and tentative in text and "Now: Possibly" in text
    methoxy = re.search(r"HMBC: ¹H 3\.[6-9]\d / ¹³C 1[56]\d\.\d ppm \(aromatic C\)\. Nearest other signal: "
                        + re.escape(other) + r"'s aromatic C at ¹H 3\.[6-9]\d / ¹³C 1[56]\d\.\d ppm, (\d+\.\d) prediction errors away\.", text)
    assert methoxy and float(methoxy.group(1)) > 5
    assert "An HMBC can confirm a compound; a missing cross-peak does not rule one out." in text
    drawings = [label for label in window.findChildren(QLabel) if not label.pixmap().isNull() and label.width() > 20]
    assert len(drawings) == len(hmbc["helps"])   # each compound drawn, once, as a picture (not an SVG redrawn per paint)
    band.open_advice(found[0])                                       # another row (the sample's) replaces the content of the one window
    assert band._window is window and window.windowTitle() != "HMBC" and window.isVisible()
    holder.close()


def test_a_solvent_line_says_where_the_signal_lies_now_beside_what_and_how_far_clear_it_comes():
    from reactionnmr.ui.workbench.experiment_window import signal_lines
    row = {"kind": "solvent", "run": "benzene-d₆", "signals": [
        {"candidate_id": "e", "what": "alkene CH", "peak": {"ppm": 7.18, "ppm2": None}, "gap": .31,
         "now": {"ppm": 7.68, "gap": .02, "with": {"candidate_id": "z", "what": "alkene CH", "ppm": 7.66}}}]}
    assert signal_lines(row, "e", NAMES) == [
        "In benzene-d₆: ¹H 7.18 ppm (alkene CH), 0.31 ppm clear of the other compounds. Now at 7.68 ppm, 0.02 ppm from "
        "methyl (Z)-cinnamate's alkene CH at 7.66 ppm."]
    assert signal_lines(row, "z", NAMES) == []


def test_from_a_floating_panel_the_window_belongs_to_the_main_window(tarragon):
    """Next experiments is a dock the chemist can float out; the window must not belong to the floating dock."""
    from PySide6.QtWidgets import QDockWidget, QMainWindow
    main, dock = QMainWindow(), QDockWidget("Next experiments")
    dock.setWidget(band := NextSteps(tarragon))
    main.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
    main.show()
    dock.setFloating(True)
    QApplication.processEvents()
    assert band.window() is dock
    band.open_advice(steps(tarragon.next_steps(), {item["id"]: item["name"] for item in tarragon.structures()})[0])
    assert band._window.parent() is main and band._window.isVisible()
    dock.close()   # the panel closed: the window stays the main window's, still usable
    assert band._window.parent() is main
    main.close()


def test_what_happened_leads_with_its_cautions_apart_and_each_compound_named_selects_it(example, monkeypatch):
    """The summary of the reaction stands out and explains what is going on in the sample.
    The story (batch.summarize, no model) is titled, its cautions boxed above it, the headline bold,
    each compound it names a link that selects the compound everywhere, its amount and basis on hover."""
    names = {item["name"]: item["id"] for item in example.structures()}
    major, minor = names["DMC-2 (4-O-methyldavidigenin)"], names["DMC-1 (4'-O-methyldavidigenin)"]
    spectrum = example.experiments()[0]["id"]
    story = [{"text": "The amount of DMC-1 (4'-O-methyldavidigenin) is in doubt.", "kind": "caution", "compounds": [minor], "signals": []},
             {"text": "DMC-2 (4-O-methyldavidigenin) formed: 1.00 per itself.", "kind": "headline", "compounds": [major], "signals": []},
             {"text": "Water is left.", "kind": "left", "compounds": [names["Water"]], "signals": []},
             {"text": "A signal at 8.08 ppm is open.", "kind": "open", "compounds": [], "signals": [{"experiment_id": spectrum, "ppm": 8.08, "ppm2": None}]}]
    monkeypatch.setattr(example, "story", lambda wait=True: story)
    holder, band = band_in_a_window(example, width=1500)
    text, cautions = band.summary.text(), band.sentences.cautions
    assert band.sentences.found_title.text() == HAPPENED and cautions.isVisible() and "in doubt" in cautions.label.text()
    assert "in doubt" not in text and f'<b><a href="compound:{major}">DMC-2 (4-O-methyldavidigenin)</a> formed' in text
    assert 'A signal at 8.08 ppm is open. <a href="signals:3">Show them</a>' in text
    assert band.summary.font().pointSizeF() >= band.font().pointSizeF()      # reading size, not a caption
    focused, chosen = [], []
    example.focused.connect(focused.append)
    example.structure_selected.connect(chosen.append)
    band.summary.linkActivated.emit(f"compound:{major}")
    assert chosen[-1] == major
    band.summary.linkActivated.emit("signals:3")
    assert focused[-1] == {spectrum: [[8.08, 8.08]]}
    assert amount_tip(example.composition() or {}, major) == (
        "DMC-2 (4-O-methyldavidigenin): 1.00 per DMC-2 (4-O-methyldavidigenin) by NMR (4 signals, spread 63 %)")
    assert amount_tip({"rows": [{"id": "e", "name": "E", "amount": None}]}, "e") == "E: no amount"   # none measured
    flask = {"basis": {"short": "per mesitylene"}, "rows": [{"id": "e", "name": "E", "amount": .4, "how": "by NMR (2 signals)",
                                                            "forms": [{"id": "z"}]}]}
    assert amount_tip(flask, "e") == amount_tip(flask, "z") == "E: 0.40 per mesitylene by NMR (2 signals)"   # a form: its parent's
    assert amount_tip({}, major) == "Not in the flask at this timepoint"
    monkeypatch.setattr(example, "story", lambda wait=True: [])                  # before the story is saved: the findings, as before
    band.refresh()
    assert band.sentences.found_title.text() == FINDINGS and band.summary.text().startswith(
        "Found: DMC-1 (4'-O-methyldavidigenin) (0.2), DMC-2 (4-O-methyldavidigenin) (1) and 2 more.")
    assert not band.sentences.cautions.isVisible()
    holder.close()


def test_story_html_links_each_named_compound_once_and_leaves_names_it_does_not_hold():
    html = story_html([(0, {"text": "A & B made C.", "kind": "product", "compounds": ["c", "x"], "signals": []})], {"c": "C", "x": "Z"})
    assert html == '<p style="margin: 0 0 4px 0;">A &amp; B made <a href="compound:c">C</a>.</p>'
    # the longer name is linked whole, the shorter one inside it is linked where it stands alone, not inside the other
    html = story_html([(1, {"text": "R (unreacted) is left; R was used.", "kind": "left", "compounds": ["r", "u"], "signals": []})],
                      {"r": "R", "u": "R (unreacted)"})
    assert html == ('<p style="margin: 0 0 4px 0;"><a href="compound:u">R (unreacted)</a> is left; <a href="compound:r">R</a> '
                    "was used.</p>")
