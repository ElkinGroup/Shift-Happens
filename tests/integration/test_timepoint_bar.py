"""The timepoint bar on a real session: adding, naming, ordering, stacking, and files dropped onto timepoints."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
import zipfile
from pathlib import Path

import made_up_result_set
import pytest
from chosen_paths import answer_with
from made_up_samples import WITTIG, bruker_sample, pack
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr.ui import theme
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import timepoint_bar
from reactionnmr.ui.workbench.session import Session
from reactionnmr.ui.workbench.timepoint_bar import CHIP_MIME, SPECTRUM_MIME, TimepointBar, guess_role, kind_names, section_choices, source_of


@pytest.fixture
def bar(tmp_path):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    theme.set_reduced_motion(True)   # popups appear and go at once, so a test sees the state a click leaves
    session = Session(tmp_path / "Wittig.rnmr")
    widget = TimepointBar(session)
    widget.resize(1100, 90)
    widget.show()
    widget.imports = []
    session.imported.connect(widget.imports.append)
    app.processEvents()
    yield widget
    widget.close()
    session.close()
    app.processEvents()
    theme.set_reduced_motion(False)


def read(bar, count):
    """Wait until ``count`` imports have reported; they run on the session's worker thread."""
    deadline = time.monotonic() + 20
    while len(bar.imports) < count and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.01)
    QApplication.processEvents()
    assert len(bar.imports) == count, f"{len(bar.imports)} of {count} imports reported"


def shown(bar):
    return [(chip.name.text(), chip.held.text()) for chip in bar.chips.values()]


def chip(bar, name):
    return next(chip for chip in bar.chips.values() if chip.timepoint["name"] == name)


def order(bar):
    return [(item["name"], item["role"]) for item in bar.session.timepoints()]


def drop_files(widget, paths, where=None):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    where = QPointF(where) if where is not None else QPointF(widget.width() / 2, widget.height() / 2)
    widget.dropEvent(QDropEvent(where, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))


def test_a_timepoint_is_added_by_name_and_role_selected_and_renamed_in_place(bar):
    session = bar.session
    assert shown(bar) == [("Reaction mixture", "empty")] and chip(bar, "Reaction mixture").property("selected") == "true"
    assert bar.add_button.isVisible() and not bar.form.isVisible()
    bar.add_button.click()
    assert bar.form.isVisible() and not bar.add_button.isVisible() and bar.new_role.currentText() == "Crude"
    bar.new_name.setText("Benzaldehyde")
    bar.new_role.setCurrentIndex(bar.new_role.findData("starting material"))
    bar.confirm_add.click()
    assert order(bar) == [("Benzaldehyde", "starting material"), ("Reaction mixture", "reaction")]   # the session's order, by what each is
    added = chip(bar, "Benzaldehyde")
    assert session.selected_timepoint() == added.id and session.shown_timepoints() == [added.id] and bar.add_button.isVisible()
    assert added.property("selected") == "true" and chip(bar, "Reaction mixture").property("selected") == "false"
    bar.add_button.click()
    bar.cancel_add.click()
    bar.add_button.click()
    bar.new_role.setCurrentIndex(bar.new_role.findData("after workup"))
    bar.confirm_add.click()                                   # no name typed: it is named after what it is
    assert order(bar)[-1] == ("After workup", "after workup")
    added = chip(bar, "Benzaldehyde")
    added.start_rename()
    assert added.editor.isVisible() and not added.name.isVisible()
    added.editor.setText("  PhCHO  ")
    added.editor.editingFinished.emit()
    assert order(bar)[0] == ("PhCHO", "starting material") and chip(bar, "PhCHO").name.text() == "PhCHO"
    chip(bar, "PhCHO").role_actions.actions()[0].trigger()     # Crude, Clean reference, Column fraction group, After workup
    assert ("PhCHO", "reaction") in order(bar)


def test_a_click_shows_one_timepoint_and_ticks_stack_several_in_the_bars_order(bar):
    session = bar.session
    first = session.selected_timepoint()
    second, third = session.add_timepoint("30 min"), session.add_timepoint("2 h")
    chip(bar, "2 h").clicked.emit(third)
    assert (session.selected_timepoint(), session.shown_timepoints()) == (third, [third])
    chip(bar, "Reaction mixture").tick.click()
    assert session.shown_timepoints() == [first, third] and session.selected_timepoint() == third   # stacked in the bar's order
    assert [item.tick.isChecked() for item in bar.chips.values()] == [True, False, True]
    chip(bar, "Reaction mixture").clicked.emit(first)          # one of the stacked ones becomes the current one
    assert (session.selected_timepoint(), session.shown_timepoints()) == (first, [first, third])
    chip(bar, "Reaction mixture").tick.click()                 # the current one is taken out: another becomes current
    assert (session.selected_timepoint(), session.shown_timepoints()) == (third, [third])
    chip(bar, "2 h").tick.click()                              # the last one shown stays
    assert session.shown_timepoints() == [third] and chip(bar, "2 h").tick.isChecked()
    chip(bar, "30 min").clicked.emit(second)                   # one outside the stack is shown alone
    assert (session.selected_timepoint(), session.shown_timepoints()) == (second, [second])


def test_timepoints_are_reordered_by_the_menu_and_by_dragging_one_onto_another(bar):
    session = bar.session
    session.add_timepoint("30 min")
    session.add_timepoint("2 h")

    def names():
        return [item["name"] for item in session.timepoints()]

    assert names() == ["Reaction mixture", "30 min", "2 h"]
    assert not chip(bar, "Reaction mixture").left_action.isEnabled() and not chip(bar, "2 h").right_action.isEnabled()
    chip(bar, "2 h").left_action.trigger()
    assert names() == ["Reaction mixture", "2 h", "30 min"]
    chip(bar, "Reaction mixture").right_action.trigger()
    assert names() == ["2 h", "Reaction mixture", "30 min"] and [item.name.text() for item in bar.chips.values()] == names()
    mime = QMimeData()
    mime.setData(CHIP_MIME, chip(bar, "30 min").id.encode("utf-8"))
    target = chip(bar, "2 h")
    target.dropEvent(QDropEvent(QPointF(2, 5), Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert names() == ["30 min", "2 h", "Reaction mixture"]     # dropped on its left half: before it
    target = chip(bar, "Reaction mixture")
    target.dropEvent(QDropEvent(QPointF(target.width() - 2, 5), Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton,
                                Qt.KeyboardModifier.NoModifier))
    assert names() == ["2 h", "Reaction mixture", "30 min"]     # on its right half: after it


def test_files_go_to_the_timepoint_they_are_dropped_on_and_notes_stay_until_dismissed(bar, tmp_path):
    session = bar.session
    own, later = session.selected_timepoint(), session.add_timepoint("2 h")
    sample, scheme = bruker_sample(tmp_path / "crude", ("1H", "13C")), tmp_path / "wittig.smi"
    scheme.write_text(WITTIG, encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    drop_files(chip(bar, "2 h"), [sample, scheme, tmp_path / "notes.txt"])
    assert bar.reading.isVisible() and session.selected_timepoint() == later
    read(bar, 2)
    assert not bar.reading.isVisible() and shown(bar) == [("Reaction mixture", "empty"), ("2 h", "2 spectra")]
    assert [item["timepoint_id"] for item in session.experiments()] == [later, later] and bar.imports[0]["scheme"]
    assert bar.notice.isVisible() and bar.notice.property("role") == "warning" and bar.cautions == [
        "notes.txt is not a file this app reads. Add a Bruker sample folder or its .zip, an Mnova document (.mnova), "
        "or a JCAMP-DX file (.jdx)."]
    assert len(bar.notes) == 2 and "taken as the residual solvent signal" in bar.notes[1]   # a remark, shown after the caution
    bar.add_notes(["another remark"])
    assert bar.notice_text.text() == bar.cautions[0] and bar.more.text() == "and 2 more"     # one line: the caution first
    broken = tmp_path / "broken sample" / "1"
    broken.mkdir(parents=True)
    (broken / "acqus").write_text("not a parameter file", encoding="utf-8")
    bar.take_paths([tmp_path / "broken sample"], own)            # what the session could not read is said too
    read(bar, 3)
    assert "broken sample/1" in bar.cautions[-1] and len(bar.cautions) == 2 and chip(bar, "Reaction mixture").held.text() == "empty"
    assert bar.notice_text.text() == bar.cautions[0] and all(note in bar.notice_text.toolTip() for note in bar.notes)
    bar.more.click()                                                # every sentence, in a box under the line
    assert bar._all.isVisible() and all(note in bar._all.findChild(QLabel).text() for note in bar.notes)
    bar._all.close()
    bar.clear_notes()
    assert not bar.notice.isVisible() and bar.notes == [] and bar.cautions == []
    session.select_timepoint(own)
    drop_files(bar, [sample / "1"], QPointF(2, 2))               # on the bar itself: the selected timepoint
    read(bar, 4)
    assert chip(bar, "Reaction mixture").held.text() == "1 spectrum"
    where = bar.add_button.mapTo(bar, bar.add_button.rect().center())
    assert bar.childAt(where) is bar.add_button
    drop_files(bar, [bruker_sample(tmp_path / "SM benzaldehyde")], where)   # on "Add timepoint": a new one
    read(bar, 5)
    assert ("SM benzaldehyde", "starting material") in order(bar) and chip(bar, "SM benzaldehyde").held.text() == "1 spectrum"
    assert session.selected_timepoint() == chip(bar, "SM benzaldehyde").id
    before = order(bar)
    drop_files(bar, [tmp_path / "broken sample"], where)         # a new timepoint whose files cannot be read is not kept
    read(bar, 6)
    assert order(bar) == before and "broken sample/1" in bar.cautions[-1]


def test_several_samples_at_once_are_offered_as_separate_timepoints(bar, tmp_path, monkeypatch):
    session = bar.session
    samples = [bruker_sample(tmp_path / name) for name in ("30 min", "2 h", "after workup")]
    asked, answer = [], {"is": None}
    monkeypatch.setattr(timepoint_bar, "ask_separate", lambda parent, names, target: asked.append((names, target)) or answer["is"])
    bar.take_paths(samples)
    assert asked == [(["30 min", "2 h", "after workup"], "Reaction mixture")] and not bar.reading.isVisible()   # cancelled: nothing added
    answer["is"] = "separate"
    bar.take_paths(samples)
    read(bar, 3)
    assert order(bar) == [("30 min", "reaction"), ("2 h", "reaction"), ("after workup", "after workup")]   # the empty first timepoint took a sample
    assert all(held == "1 spectrum" for _name, held in shown(bar)) and session.selected_timepoint() == chip(bar, "30 min").id
    workup = chip(bar, "after workup").id
    answer["is"] = "together"
    bar.take_paths(samples[:2], workup)
    read(bar, 4)
    assert asked[-1] == (["30 min", "2 h"], "after workup") and chip(bar, "after workup").held.text() == "3 spectra"
    answer["is"] = "separate"
    bar.take_paths(samples[:2], workup)                          # a timepoint that holds spectra is not reused
    read(bar, 6)
    assert [name for name, _role in order(bar)].count("30 min") == 2 and len(order(bar)) == 5
    bar.take_paths([samples[0] / "1", samples[0] / "1" / "pdata" / "1"])   # two parts of one sample: no question
    read(bar, 7)
    assert len(asked) == 4 and bar.cautions == [] and bar.notice.property("role") == "panel"   # only remarks: the line is grey
    # one per sample about its solvent signal, and one for the experiment read again into "30 min", which holds it (its
    # pdata folder, inside the experiment folder, is not read a second time: start_screen.without_nested)
    assert len(bar.notes) == 4 and bar.more.text() == "and 3 more" and sum("not added again" in note for note in bar.notes) == 1
    bar.add_notes([f"remark {number}" for number in range(5)])
    assert bar.notice_text.text() == bar.notes[0] and bar.more.text() == "and 8 more" and "remark 4" in bar.notice_text.toolTip()
    assert bar.notice.height() <= 48                                # one line, however many sentences


def test_files_are_chosen_for_a_timepoint_from_its_menu_and_roles_are_guessed_from_names(bar, tmp_path, monkeypatch):
    sample = bruker_sample(tmp_path / "crude")
    actions = {action.text(): action for action in chip(bar, "Reaction mixture").menu.actions()}
    assert "Add a folder…" not in actions                                  # one item for files and folders
    answer_with(monkeypatch, [])                                           # cancelled
    actions["Add files or folders…"].trigger()
    assert not bar.reading.isVisible()
    answer_with(monkeypatch, [sample])
    actions["Add files or folders…"].trigger()
    read(bar, 1)
    assert shown(bar) == [("Reaction mixture", "1 spectrum")]
    assert [guess_role(name) for name in ("Run-5 SM", "starting material", "crude 30 min", "Run-5 work-up", "after workup", "smooth")] == [
        "starting material", "starting material", "reaction", "after workup", "after workup", "reaction"]


def test_a_timepoint_is_removed_after_a_yes_and_the_experiments_own_one_is_kept(bar, tmp_path, monkeypatch):
    session = bar.session
    empty, filled = session.add_timepoint("mistake"), session.add_timepoint("2 h")
    bar.take_paths([bruker_sample(tmp_path / "crude")], filled)
    read(bar, 1)
    asked, answer = [], {"yes": False}
    monkeypatch.setattr(timepoint_bar, "confirm_remove", lambda parent, name, held: asked.append((name, held)) or answer["yes"])
    chip(bar, "mistake").remove_action.trigger()                  # empty: no question
    assert asked == [] and [name for name, _role in order(bar)] == ["Reaction mixture", "2 h"]
    chip(bar, "2 h").remove_action.trigger()
    assert asked == [("2 h", "1 spectrum")] and len(order(bar)) == 2 and len(session.experiments()) == 1
    answer["yes"] = True
    chip(bar, "2 h").remove_action.trigger()
    assert order(bar) == [("Reaction mixture", "reaction")] and session.experiments() == []
    chip(bar, "Reaction mixture").remove_action.trigger()
    assert order(bar) == [("Reaction mixture", "reaction")]
    assert bar.cautions[-1] == "The reaction timepoint is the experiment's own and cannot be removed." and empty not in bar.chips


def test_the_bar_cautions_in_a_closable_box_while_the_scheme_cannot_be_right(bar, tmp_path):
    session = bar.session
    assert not bar.caution_button.isVisible() and not bar.scheme_caution.isVisible()   # no scheme yet
    pasted = tmp_path / "Pasted scheme.smi"       # one structure before the first > and after the last
    pasted.write_text("CC(=O)Oc1ccccc1>CCN(CC)CC.ClCCl>CC(=O)Oc1ccccc1", encoding="utf-8")
    bar.take_paths([pasted])
    read(bar, 1)
    assert bar.scheme_caution.isVisible() and bar.scheme_text.text().startswith(
        "The product was read as the same structure as a starting material (C8H8O2)")
    assert bar.scheme_text.text().endswith("select its card under Structures and use Role.")
    assert bar.caution_button.isVisible() and bar.layout().indexOf(bar.scheme_caution) == -1   # over the window, in no layout
    height = bar.sizeHint().height()
    bar.caution_close.click()                                       # closed with its x; the sign stays while it is true
    assert not bar.scheme_caution.isVisible() and bar.caution_button.isVisible() and bar.sizeHint().height() == height
    bar.clear_notes()
    bar.show_scheme()                                               # the same caution does not open by itself again
    assert not bar.scheme_caution.isVisible()
    bar.caution_button.click()                                      # the sign opens it again
    assert bar.scheme_caution.isVisible()
    ids = {item["smiles"]: item["id"] for item in session.structures()}
    session.set_structure_role(ids["ClCCl"], "solvent")             # what the Role menu on a structure's card calls
    product = session.add_structure("CC(=O)Nc1ccccc1", "Acetanilide")
    session.set_structure_role(product, "product")
    assert bar.scheme_caution.isVisible()                           # the starting material still stands after the arrow too
    session.set_structure_role(ids["CC(=O)Oc1ccccc1"], "starting material")
    assert not bar.scheme_caution.isVisible() and session.scheme()["products"] == ["CC(=O)Nc1ccccc1"]
    assert not bar.caution_button.isVisible()
    session.set_structure_role(product, "")                         # taken out of the scheme again: allowed, not flagged
    assert not bar.scheme_caution.isVisible() and not bar.caution_button.isVisible()


def drop_spectrum(widget, experiment_id, where=None):
    mime = QMimeData()
    mime.setData(SPECTRUM_MIME, experiment_id.encode("utf-8"))
    where = QPointF(where) if where is not None else QPointF(widget.width() / 2, widget.height() / 2)
    widget.dropEvent(QDropEvent(where, Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))


def test_a_spectrum_is_named_by_its_kind_and_where_it_came_from():
    proton, carbon = {"id": "a", "kind": "1H", "source_name": "Run-1-30min/1"}, {"id": "b", "kind": "13C", "source_name": "Run-1-30min/2"}
    file = {"id": "c", "kind": "1H", "source_name": "crude.jdx", "name": "crude"}
    assert source_of(proton) == ("Run-1-30min", "1") and source_of(file) == ("", "crude.jdx")
    assert source_of({"id": "d", "kind": "1H", "name": "Wittig crude 1H"}) == ("", "Wittig crude 1H")     # a record that names no source
    again = {"id": "e", "kind": "1H", "source_name": "Run-1-30min/3"}
    assert kind_names([proton, carbon, again]) == {"a": "¹H", "b": "¹³C", "e": "¹H 2"}


def test_a_timepoint_is_one_line_that_names_its_spectra_on_hover_and_shows_one_from_its_menu(bar, tmp_path):
    session = bar.session
    sample = bruker_sample(tmp_path / "Run-1-30min", ("1H", "13C"))
    bar.take_paths([sample])
    read(bar, 1)
    own = chip(bar, "Reaction mixture")
    assert own.held.text() == "2 spectra" and own.height() <= 56                # one line: the spectrum keeps the height
    assert "¹H · Run-1-30min/1" in own.toolTip() and str(sample / "2") in own.toolTip()   # each spectrum and its path on hover
    proton, carbon = own.spectra
    assert [menu.title() for menu in own.spectra.values()][1] == "¹³C · Run-1-30min/2"
    own.spectra[carbon].actions()[0].trigger()                       # "Show"
    assert session.selected_spectrum() == carbon and chip(bar, "Reaction mixture").spectra[carbon].title().endswith("(on show)")
    later = session.add_timepoint("2 h")
    bar.take_paths([bruker_sample(tmp_path / "Run-1-2h", ("1H",))], later)
    read(bar, 2)
    session.select_timepoint(session.timepoints()[0]["id"])
    late, = chip(bar, "2 h").spectra
    made = dict(bar.chips)
    chip(bar, "2 h").spectra[late].actions()[0].trigger()            # a spectrum of another timepoint: that timepoint too
    assert session.selected_timepoint() == later and session.selected_spectrum() == late
    # Choosing restyles and retitles the chips there are, it makes none anew (that held the window 110-180 ms a switch)
    assert bar.chips == made and chip(bar, "2 h").selected and not chip(bar, "Reaction mixture").selected
    assert chip(bar, "2 h").spectra[late].title().endswith("(on show)") and not chip(bar, "Reaction mixture").spectra[carbon].title().endswith("(on show)")


def test_a_spectrum_dropped_on_a_timepoint_or_on_add_timepoint_is_asked_of_the_session(bar, tmp_path, monkeypatch):
    session = bar.session
    bar.take_paths([bruker_sample(tmp_path / "Run-1", ("1H", "13C"))])
    read(bar, 1)
    own, later = session.selected_timepoint(), session.add_timepoint("2 h")
    proton, carbon = [item["id"] for item in session.experiments()]
    asked = []
    monkeypatch.setattr(session, "move_spectrum", lambda experiment_id, timepoint_id: asked.append((experiment_id, timepoint_id)),
                        raising=False)
    drop_spectrum(chip(bar, "2 h"), carbon)
    assert asked == [(carbon, later)]
    drop_spectrum(chip(bar, "Reaction mixture"), carbon)            # onto the timepoint it is in: nothing to do
    assert asked == [(carbon, later)]
    entry = chip(bar, "Reaction mixture").spectra[proton]
    assert [action.text() for action in entry.actions() if action.text()] == ["Show", "Move to 2 h", "Move to a new timepoint",
                                                                                 "Remove this spectrum…"]
    next(action for action in entry.actions() if action.text() == "Move to 2 h").trigger()   # the same from the chip's menu
    assert asked[-1] == (proton, later)
    QApplication.processEvents()
    drop_spectrum(bar, carbon, bar.add_button.geometry().center())  # onto "Add timepoint": a new one, named at once
    made = [item for item in session.timepoints() if item["id"] not in (own, later)]
    assert len(made) == 1 and made[0]["name"] == "New timepoint" and asked[-1] == (carbon, made[0]["id"])
    assert not bar.chips[made[0]["id"]].editor.isHidden()

    def refuse(experiment_id, timepoint_id):
        raise ValueError("Wait until the analysis has finished.")

    monkeypatch.setattr(session, "move_spectrum", refuse)
    next(action for action in chip(bar, "Reaction mixture").spectra[proton].actions() if action.text() == "Move to a new timepoint").trigger()
    assert bar.cautions == ["Wait until the analysis has finished."]       # said under the bar, and no empty timepoint is left
    assert [item["id"] for item in session.timepoints()] == [own, later, made[0]["id"]]


def test_one_spectrum_is_removed_from_its_menu_after_a_yes(bar, tmp_path, monkeypatch):
    session = bar.session
    bar.take_paths([bruker_sample(tmp_path / "Sample-7-RP1", ("1H", "13C"))])
    read(bar, 1)
    proton, carbon = [item["id"] for item in session.experiments()]
    asked = []
    monkeypatch.setattr(timepoint_bar, "confirm_remove_spectrum", lambda parent, label: asked.append(label) or answer["is"])
    answer = {"is": False}
    entry = chip(bar, "Reaction mixture").spectra[carbon]
    assert [action.text() for action in entry.actions() if action.text()][-1] == "Remove this spectrum…"
    entry.actions()[-1].trigger()
    assert asked == ["¹³C · Sample-7-RP1/2"] and len(session.experiments()) == 2   # "Cancel": nothing is removed
    answer["is"] = True
    entry.actions()[-1].trigger()                                   # the session's own remove_spectrum
    assert [item["id"] for item in session.experiments()] == [proton] and list(chip(bar, "Reaction mixture").spectra) == [proton]
    chip(bar, "Reaction mixture").spectra[proton].actions()[-1].trigger()   # the timepoint's only spectrum: refused, and said
    assert bar.cautions and bar.cautions[-1].startswith("This is the reaction timepoint's only spectrum")
    assert [item["id"] for item in session.experiments()] == [proton]


def test_a_folder_of_spectra_in_two_solvents_is_split_into_a_timepoint_per_solvent_after_a_yes(bar, tmp_path, monkeypatch):
    def mixed(name):
        sample = bruker_sample(tmp_path / name, ("1H", "13C"))
        bruker_sample(sample / "in methanol", ("1H",), peaks=(7.1, 3.3, int(name[-2:]) / 10))   # not read as a duplicate
        acqus = sample / "in methanol" / "1" / "acqus"
        acqus.write_text(acqus.read_text(encoding="utf-8").replace("<CDCl3>", "<MeOD>"), encoding="utf-8")
        return sample
    asked, answer = [], {"is": False}
    monkeypatch.setattr(timepoint_bar, "ask_split",
                        lambda parent, name, groups: asked.append((name, {k: len(v) for k, v in groups.items()})) or answer["is"])
    bar.take_paths([mixed("fraction 18")])
    read(bar, 1)
    assert asked == [("fraction 18", {"CDCl3": 2, "CD3OD": 1})] and len(bar.session.timepoints()) == 1   # "Keep together"
    assert any("holds spectra in 2 NMR solvents: CDCl3 (2), CD3OD (1)" in note for note in bar.notes)
    answer["is"] = True
    bar.take_paths([mixed("fraction 19")])
    read(bar, 2)
    held = {item["name"]: len(item["experiment_ids"]) for item in bar.session.timepoints()}
    assert held == {"Reaction mixture": 5, "Reaction mixture · CD3OD": 1}   # the solvent with the most spectra stays
    assert {item["solvent"] for item in bar.session.experiments(chip(bar, "Reaction mixture · CD3OD").id)} == {"CD3OD"}


EXAMPLES = Path(__file__).resolve().parents[1] / "fixtures" / "examples"
MITSUNOBU = Path(__file__).resolve().parents[2] / "examples" / "mitsunobu-crude.zip"


def nested_bundle(folder):
    """A made-up batch bundle laid out as chemists keep them: scheme.txt, a sample folder with two
    experiments, a sample two folders down, a spectrum record from the shipped terpene example (public), a sample its
    scheme.txt puts in a timepoint of its own, and files that are not data."""
    bruker_sample(folder / "crude", ("1H", "13C"))
    bruker_sample(folder / "more" / "crude-C13", ("13C",))
    bruker_sample(folder / "sm")
    with zipfile.ZipFile(EXAMPLES / "terpene-mixture.zip") as archive:
        (folder / "spectra").mkdir()
        (folder / "spectra" / "mixture-1H.json").write_bytes(archive.read("terpene-mixture/mixture-1H.json"))
    (folder / "notes.docx").write_bytes(b"PK not a spectrum")
    (folder / "batch.json").write_text('{"reactions": []}', encoding="utf-8")
    (folder / "scheme.txt").write_text("name: Wittig 22 Nov\nstarting material: benzaldehyde\n"
                                       "reagent: COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1\nproduct: COC(=O)/C=C/c1ccccc1\n"
                                       "timepoint: crude (reaction): crude, more, spectra\n"
                                       "timepoint: before (starting material): sm\n", encoding="utf-8")
    return folder


def test_a_bundle_folder_brings_its_conditions_and_asks_which_compound_is_the_standard_when_unclear(bar, tmp_path, monkeypatch):
    bundle = nested_bundle(tmp_path / "Screen bundle")
    with (bundle / "scheme.txt").open("a", encoding="utf-8") as scheme:
        scheme.write("conditions: DMA 0.4 mL, blue lamp; internal standard added; NMR in CDCl3\n"
                     "compound: Cc1cc(C)cc(C)c1 mesitylene\ncompound: COc1cc(OC)cc(OC)c1 TMB\n")
    asked = []
    monkeypatch.setattr(timepoint_bar, "ask_scheme", lambda parent, name, replace: True)
    monkeypatch.setattr(timepoint_bar, "ask_standard", lambda parent, choices: asked.append(choices) or choices[1])
    bar.take_paths([bundle], bar.session.timepoints()[0]["id"])
    read(bar, 3)
    assert [choice["name"] for choice in asked[0]] == ["mesitylene", "TMB"]
    assert bar.session.internal_standard() == "TMB" and bar.session.internal_standard_id()
    assert bar.session.store.list("reaction")[-1]["conditions"] == "DMA 0.4 mL, blue lamp; internal standard added; NMR in CDCl3"


def test_over_an_existing_scheme_keeping_it_is_the_default(bar, tmp_path, monkeypatch):
    (tmp_path / "wittig.smi").write_text(WITTIG, encoding="utf-8")
    bar.take_paths([tmp_path / "wittig.smi"], bar.session.timepoints()[0]["id"])
    read(bar, 1)
    reactions = len(bar.session.store.list("reaction"))
    asked = []
    monkeypatch.setattr(timepoint_bar, "ask_scheme", lambda parent, name, replace: asked.append(replace) or False)
    bar.take_paths([nested_bundle(tmp_path / "bundle")], bar.session.timepoints()[0]["id"])
    read(bar, 3)
    assert asked == [True] and len(bar.session.store.list("reaction")) == reactions   # declined: the scheme is the old one


def test_a_scheme_txt_chosen_with_add_files_is_offered_and_a_zipped_bundle_is_read_like_its_folder(bar, tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(timepoint_bar, "ask_scheme", lambda parent, name, replace: True)
    bundle = nested_bundle(tmp_path / "bundle")
    bar.take_paths([bundle / "scheme.txt"], bar.session.timepoints()[0]["id"])
    read(bar, 1)
    assert bar.session.scheme() is not None and "benzaldehyde" in [row["name"] for row in bar.session.structures()]
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    bar.take_paths([MITSUNOBU], bar.session.timepoints()[0]["id"])
    read(bar, 3)
    assert any(note.startswith("From mitsunobu-crude.zip: crude-1H.json") for note in bar.notes)
    assert sorted(Path(item["source_path"]) for item in bar.session.experiments()) == [
        MITSUNOBU / "mitsunobu-crude" / name for name in ("crude-1H.json", "crude-HSQC.json")]
    assert not list(unpacked.iterdir())   # the unpacked copy and the scheme file written for the reading are gone


RUN = [{"rt": 2.0, "uv": 120., "uv_210": 300., "ions": {"+": {250.1: 4e5}}}]


def test_an_archive_of_a_sample_a_run_and_a_scheme_adds_all_three_and_leaves_no_copy_behind(bar, tmp_path, monkeypatch):
    import tempfile
    from rdkit.Chem import rdChemReactions
    folder = tmp_path / "wittig 12 nov"
    bruker_sample(folder / "nmr" / "crude")
    made_up_result_set.write(folder / "lcms", "crude-7", RUN, polarities=("+",))
    (folder / "scheme.rxn").write_text(rdChemReactions.ReactionToRxnBlock(rdChemReactions.ReactionFromSmarts(WITTIG, useSmiles=True)),
                                       encoding="utf-8")
    archive = pack(tmp_path / "upload.tar.gz", folder)
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    drop_files(chip(bar, "Reaction mixture"), [archive])
    read(bar, 2)
    held = bar.session.experiments(bar.session.selected_timepoint())
    assert sorted(item["kind"] for item in held) == ["1H", "LC-MS"] and bar.session.scheme() is not None and not bar.cautions
    assert {Path(item["source_path"]) for item in held} == {      # each names the archive that was added, never its copy
        archive / "wittig 12 nov" / "nmr" / "crude" / "1" / "pdata" / "1", archive / "wittig 12 nov" / "lcms" / "crude-7.rslt"}
    assert not list(unpacked.iterdir())


def test_of_a_sequences_runs_the_chemist_says_which_timepoint_each_goes_to(bar, tmp_path, monkeypatch):
    session = bar.session
    own = session.selected_timepoint()
    queue = made_up_result_set.write(tmp_path, "night queue", RUN, polarities=("+",),
                                     samples=[("blank", "Blank", "P1-A1"), ("XY-2-17", "Sample", "P1-A2"), ("XY-2-18", "Sample", "P1-A3")])
    files = sorted(queue.glob("*.dx"))
    asked, answer = [], {"is": None}
    monkeypatch.setattr(timepoint_bar, "ask_runs", lambda parent, found, guessed, places:
                        asked.append(([run["name"] for run in found], dict(guessed), [name for _key, name in places])) or answer["is"])
    bar.take_paths([queue], own)
    assert asked == [(["blank", "XY-2-17", "XY-2-18"], {}, ["Reaction mixture"])] and not bar.reading.isVisible()   # cancelled: nothing added
    answer["is"] = {1: timepoint_bar.HERE, 2: timepoint_bar.NEW}
    bar.take_paths([queue], own)
    read(bar, 2)
    assert order(bar) == [("Reaction mixture", "reaction"), ("XY-2-18", "reaction")]   # a run of its own timepoint names it
    held = {item["timepoint_id"]: item for item in session.experiments()}
    assert held[own]["name"] == "XY-2-17 (night queue.rslt)" and Path(held[own]["source_path"]) == files[1]
    assert held[chip(bar, "XY-2-18").id]["name"] == "XY-2-18 (night queue.rslt)" and len(held) == 2
    drop_files(chip(bar, "XY-2-18"), [queue])      # on a timepoint named like one of its samples: that run, without a question
    read(bar, 3)
    assert len(asked) == 2 and bar.notes[0] == ("Of the 3 LC-MS runs added, XY-2-18 was read: it is named like this timepoint or "
                                                "experiment. Add another by its own file.")
    bar.take_paths([files[0]], own)                # one injection's own file is read as it always was
    read(bar, 4)
    assert len(asked) == 2 and session.experiments(own)[0]["name"] == "blank (night queue.rslt)"
    pair = made_up_result_set.write(tmp_path / "pair", "pair", RUN, polarities=("+",), samples=[("blank", "Blank", "A1"), ("crude", "Sample", "A2")])
    bar.take_paths([pair], own)                    # one sample beside a blank: no question either
    read(bar, 5)
    assert len(asked) == 2 and session.experiments(own)[0]["name"] == "crude (pair.rslt)"
    assert any("crude was read: it is the only one its sequence calls a sample" in note for note in bar.notes)
    answer["is"] = {0: timepoint_bar.HERE}
    bar.take_paths(files[1:], own)                 # two runs' own files at once are two runs for one timepoint: asked as well
    read(bar, 6)
    # a timepoint that holds a run says so, and no run is put with it before the chemist says
    assert asked[-1] == (["XY-2-17", "XY-2-18"], {}, ["Reaction mixture (replaces its run)", "XY-2-18 (replaces its run)"])
    assert session.experiments(own)[0]["name"] == "XY-2-17 (night queue.rslt)" and len(order(bar)) == 2 and not bar.cautions
    twins = made_up_result_set.write(tmp_path / "twins", "twins", RUN, polarities=("+",),
                                     samples=[("crude", "Sample", "A1"), ("wash", "Sample", "A2"), ("wash", "Sample", "A3")])
    answer["is"] = {0: timepoint_bar.HERE, 1: timepoint_bar.NEW, 2: timepoint_bar.NEW}
    bar.take_paths([twins], own)                   # two runs named alike are two samples: a timepoint each
    read(bar, 9)
    assert [name for name, _role in order(bar)] == ["Reaction mixture", "XY-2-18", "wash", "wash"]
    assert sum(item["kind"] == "LC-MS" for item in session.experiments()) == 4 and not bar.cautions


def test_runs_beside_several_samples_go_to_the_samples_named_like_them_and_a_loose_name_is_asked(bar, tmp_path, monkeypatch):
    """The NMR and LC-MS files of one sample, named a little differently, became two samples."""
    session = bar.session
    own = session.selected_timepoint()
    asked = []
    monkeypatch.setattr(timepoint_bar, "ask_separate", lambda *given: "separate")
    monkeypatch.setattr(timepoint_bar, "ask_runs", lambda parent, found, guessed, places:
                        asked.append((dict(guessed), [name for _key, name in places])) or guessed)
    queue = made_up_result_set.write(tmp_path / "queue", "queue", RUN, polarities=("+",),
                                     samples=[("blank", "Blank", "A1"), ("xy_2_17", "Sample", "A2"), ("XY-2-18", "Sample", "A3")])
    bar.take_paths([bruker_sample(tmp_path / name) for name in ("XY-2-17", "XY-2-18")] + [queue], own)
    read(bar, 4)

    def kinds(name):
        return sorted(item["kind"] for item in session.experiments(chip(bar, name).id))

    assert not asked and "Each LC-MS run was put with the sample named like it: xy_2_17, XY-2-18." in bar.notes
    assert kinds("XY-2-17") == kinds("XY-2-18") == ["1H", "LC-MS"] and len(order(bar)) == 2
    loose = made_up_result_set.write(tmp_path / "loose", "loose", RUN, polarities=("+",), samples=[("XY-2-19 crude", "Sample", "A1")])
    bar.take_paths([bruker_sample(tmp_path / name) for name in ("XY-2-19", "XY-2-20")] + [loose], own)
    read(bar, 7)
    assert asked == [({0: "sample:XY-2-19"}, ["XY-2-19", "XY-2-20", "XY-2-17 (replaces its run)", "XY-2-18 (replaces its run)"])]
    assert kinds("XY-2-19") == ["1H", "LC-MS"] and kinds("XY-2-20") == ["1H"] and len(order(bar)) == 4 and not bar.cautions


def test_the_question_about_several_runs_lists_each_with_its_vial_and_time_and_the_timepoint_it_goes_to(bar, tmp_path):
    from reactionnmr.adapters.chromatography import runs
    queue = made_up_result_set.write(tmp_path, "night queue", polarities=(), samples=[("blank", "Blank", "P1-A1"), ("XY-2-17", "Sample", "P1-A2")])
    dialog = timepoint_bar.RunsDialog(runs(queue), {1: timepoint_bar.HERE}, [(timepoint_bar.HERE, "Reaction mixture"), ("t2", "2 h")], bar)
    assert [box.currentText() for box in dialog.boxes] == ["Do not add", "Reaction mixture"]
    assert [dialog.boxes[0].itemText(index) for index in range(dialog.boxes[0].count())] == ["Do not add", "Reaction mixture", "2 h", "A new timepoint"]
    assert dialog.placed() == {1: timepoint_bar.HERE} and dialog.add.isEnabled()
    words = [label.text() for label in dialog.findChildren(QLabel)]
    assert {"blank", "XY-2-17", "vial P1-A1", "vial P1-A2", "Blank", timepoint_bar.acquired_words("2026-01-01T12:01:00Z")} <= set(words)
    assert "Jan 2026" in timepoint_bar.acquired_words("2026-01-01T12:01:00Z") and timepoint_bar.acquired_words("") == ""
    dialog.boxes[1].setCurrentIndex(0)
    assert dialog.placed() == {} and not dialog.add.isEnabled() and dialog.add.toolTip() == "Choose a timepoint for the runs to add first"
    dialog.boxes[0].setCurrentIndex(2)
    dialog.boxes[1].setCurrentIndex(2)
    assert not dialog.add.isEnabled() and dialog.add.toolTip() == "Two runs go to 2 h, and a timepoint holds one run"
    dialog.boxes[1].setCurrentIndex(3)
    assert dialog.placed() == {0: "t2", 1: timepoint_bar.NEW} and dialog.add.isEnabled()
    dialog.deleteLater()


def test_a_scheme_read_from_a_notebook_page_is_taken_without_asking_again_with_its_names_amounts_and_standard(bar, tmp_path, monkeypatch):
    """The chemist accepted the page in its review (``SchemePictureDialog``); the bar lists it as a scheme.txt."""
    from reactionnmr import batch, scheme_picture
    from reactionnmr.ui.workbench.consult_widgets import keep_scheme_text
    monkeypatch.setattr(timepoint_bar, "ask_scheme", lambda *given: pytest.fail("asked again"))
    compounds = [{"role": "starting material", "name": "benzaldehyde", "smiles": "O=Cc1ccccc1", "amount": "0.50 mmol", "equivalents": 1.0},
                 {"role": "reagent", "name": "the ylide", "smiles": "COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1", "amount": "", "equivalents": 1.2},
                 {"role": "internal standard", "name": "TMB", "smiles": "COc1cc(OC)cc(OC)c1", "amount": "0.10 mmol", "equivalents": None}]
    conditions = dict.fromkeys(scheme_picture.CONDITIONS, "") | {"temperature": "rt", "atmosphere": "N2"}
    path = keep_scheme_text(scheme_picture.scheme_text("Page 12", compounds, conditions), tmp_path)
    bar.take_paths([path])
    read(bar, 1)
    session = bar.session
    assert session.scheme()["reactants"] == ["O=Cc1ccccc1"] and session.scheme()["products"] == []   # no product drawn: allowed
    names = {row["smiles"]: row["name"] for row in session.structures()}
    assert names["COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1"] == "the ylide"                      # the name as written
    conditions = session.store.list("reaction")[-1]["conditions"]
    assert conditions.startswith("rt; N2; benzaldehyde 0.50 mmol (1 equiv)") and batch.standard_mmol(conditions) == .1
    assert batch.loading_mmol(conditions) == .5
    assert session.internal_standard_id() and names["COc1cc(OC)cc(OC)c1"] == "TMB"


def test_an_exported_experiment_dropped_on_the_bar_is_handed_to_the_window_to_open(bar, tmp_path):
    archive = tmp_path / "loratidine check.shexp"
    archive.write_bytes(b"PK")   # what it holds is checked as it is imported, not here
    handed = []
    bar.exports_dropped.connect(handed.append)
    bar.take_paths([archive])
    assert handed == [[archive]] and not bar.cautions   # opened, not said to be unreadable


def test_added_spectra_are_filed_in_the_section_the_chemist_chooses(bar, tmp_path, monkeypatch):
    session = bar.session
    own = session.selected_timepoint()
    offered = []

    def choose(answer):
        monkeypatch.setattr(timepoint_bar, "ask_section", lambda parent, choices, chosen: offered.append((choices, chosen)) or answer)

    choose(None)
    bar.take_paths([bruker_sample(tmp_path / "crude")])           # cancelled: nothing added
    assert offered[-1] == ([("Crude", own), ("Crude 2 (new)", "new:reaction"), ("Clean reference (new)", "new:starting material"),
                            ("Column fraction group 1 (new)", "new:fraction"), ("After workup (new)", "new:after workup")], own)
    assert not bar.reading.isVisible() and session.experiments() == []
    choose(own)
    bar.take_paths([bruker_sample(tmp_path / "crude again")])
    read(bar, 1)
    choose("new:fraction")
    bar.take_paths([bruker_sample(tmp_path / "fractions 3-5")])
    read(bar, 2)
    choose("new:reaction")
    bar.take_paths([bruker_sample(tmp_path / "2 h")])
    read(bar, 3)
    assert [(item["section"], len(item["experiment_ids"])) for item in session.timepoints()] == [
        ("Crude", 1), ("Crude 2", 1), ("Column fraction group 1", 1)]
    assert [item.section.text() for item in bar.chips.values()] == ["Crude", "Crude 2", "Column fraction group 1"]
    assert section_choices(session.timepoints())[1] == own and "Column fraction group 2 (new)" in [label for label, _key in section_choices(session.timepoints())[0]]
    assert section_choices(session.timepoints(), "starting material")[1] == "new:starting material"   # an "SM" folder
    drop_files(chip(bar, "Reaction mixture"), [bruker_sample(tmp_path / "more")])   # on a chip: its section, no question
    read(bar, 4)
    assert len(offered) == 4 and len(session.experiments(own)) == 2
