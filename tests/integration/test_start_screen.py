"""The first screen: data and schemes go in by drop, by choosing or by pasting, and earlier experiments open from it."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import time

import pytest
from chosen_paths import answer_with
import made_up_result_set
from made_up_samples import WITTIG, bruker_sample, pack
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QFileDialog

from reactionnmr.adapters import archives
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import experiments_menu, start_screen
from reactionnmr.ui.workbench.consult_widgets import ConsultSetting
from reactionnmr.ui.workbench.start_screen import (StartScreen)


@pytest.fixture
def screen(isolated_settings):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    widget = StartScreen()
    widget.resize(1200, 760)
    widget.show()
    app.processEvents()
    widget.opened, widget.made = [], []
    widget.open_requested.connect(widget.opened.append)
    widget.new_requested.connect(lambda name, paths: widget.made.append((name, paths)))
    yield widget
    widget.close()
    app.processEvents()


def files(paths):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    return mime


def drop(widget, paths):
    """Send the events a drag from the file manager gives: enter, then drop."""
    mime, where = files(paths), QPointF(widget.width() / 2, widget.height() / 2)
    enter = QDragEnterEvent(where.toPoint(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    widget.dragEnterEvent(enter)
    entered = widget.area.property("active")
    widget.dropEvent(QDropEvent(where, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    return enter.isAccepted(), entered


def texts(widget):
    return [row.text.text() for row in widget.rows]


def test_a_drop_is_sorted_shown_as_what_it_is_and_opened_under_the_samples_name(screen, tmp_path):
    assert not screen.staged.isVisible() and screen.area.heading.text() == "Drop your data and reaction scheme"
    sample = bruker_sample(tmp_path / "XY-1 crude", ("1H", "13C"))
    scheme = tmp_path / "wittig.smi"
    scheme.write_text(WITTIG, encoding="utf-8")
    picture = tmp_path / "scheme.png"
    picture.write_bytes(b"\x89PNG")
    accepted, highlighted = drop(screen, [picture, sample, scheme])
    assert accepted and highlighted == "true" and screen.area.property("active") == "false"
    assert screen.staged.isVisible() and screen.open_button.isEnabled()
    assert texts(screen) == ["wittig.smi · 2 starting materials, 1 product", "XY-1 crude · 2 spectra",
                             "scheme.png is a picture or a document, and structures are not read from those. Open the "
                             "scheme in ChemDraw, save it as .cdxml and add that file."]
    assert screen.name.text() == "XY-1 crude" and not screen.hint.isVisible()
    screen.rows[2].remove.click()                           # the sentence about the picture is dismissed
    assert len(screen.rows) == 2
    screen.name.setText("Wittig 12 Nov")
    screen.name.textEdited.emit("Wittig 12 Nov")
    drop(screen, [sample])                                  # the same folder again adds nothing and keeps the typed name
    assert len(screen.rows) == 2 and screen.name.text() == "Wittig 12 Nov"
    screen.open_button.click()
    assert screen.made == [("Wittig 12 Nov", [str(scheme), str(sample)])]
    assert not screen.staged.isVisible() and screen.items == [] and screen.name.text() == ""


def test_a_dropped_archive_is_staged_as_what_it_holds_and_each_row_names_the_archive(screen, tmp_path, monkeypatch):
    import tempfile
    folder = tmp_path / "wittig 12 nov"
    bruker_sample(folder / "nmr" / "XY-1 crude", ("1H", "13C"))
    made_up_result_set.write(folder / "lcms", "night queue", polarities=(), samples=[("blank", "Blank", "A1"), ("XY-1 crude", "Sample", "A2")])
    archive = pack(tmp_path / "upload.tar.gz", folder)
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    listed = dict(start_screen.supported_types())["Archives"]
    assert all(ending in listed for ending in (".zip", ".tar.gz", ".7z", ".rar", ".gz"))
    drop(screen, [archive])
    assert texts(screen) == ["XY-1 crude · 2 spectra", "night queue.rslt · 2 injections: blank, XY-1 crude"]
    assert [row.text.toolTip() for row in screen.rows] == [str(archive / "wittig 12 nov" / "nmr" / "XY-1 crude"),
                                                           str(archive / "wittig 12 nov" / "lcms" / "night queue.rslt")]
    assert screen.name.text() == "XY-1 crude" and screen.open_button.isEnabled()
    screen.rows[1].remove.click()                           # the copy stays while another row is read from it
    assert len(screen.rows) == 1 and len(list(unpacked.iterdir())) == 1
    screen.open_button.click()                              # handed on as its unpacked copy, which the timepoint bar removes
    name, paths = screen.made[0]
    assert name == "XY-1 crude" and [archives.origin(path) for path in paths] == [archive / "wittig 12 nov" / "nmr" / "XY-1 crude"]
    archives.discard(*paths)
    drop(screen, [archive])
    for row in list(screen.rows):                           # nothing of it is wanted any more: its copy goes with the last row
        row.remove.click()
    assert screen.items == [] and not list(unpacked.iterdir())


def test_only_unreadable_files_leave_the_screen_as_it_is_with_the_reason(screen, tmp_path):
    notes = tmp_path / "notes.docx"
    notes.write_text("x", encoding="utf-8")
    drop(screen, [notes, tmp_path / "missing.jdx"])
    assert screen.staged.isVisible() and not screen.open_button.isEnabled() and not screen.name.isEnabled()
    assert texts(screen)[1] == "missing.jdx was not found."
    screen.open_button.click()
    screen.open_new()
    assert screen.made == []


def test_hints_say_what_is_still_missing_and_that_several_samples_can_be_timepoints(screen, tmp_path):
    scheme = tmp_path / "wittig.smi"
    scheme.write_text(WITTIG, encoding="utf-8")
    screen.add_paths([scheme])
    assert screen.hint.text() == "No spectra yet. You can also add them after opening."
    screen.add_paths([bruker_sample(tmp_path / "30 min")])
    assert not screen.hint.isVisible()
    screen.add_paths([bruker_sample(tmp_path / "2 h")])
    assert screen.hint.text() == "2 samples: when the experiment opens you can keep them as separate timepoints."
    screen.rows[0].remove.click()
    screen.rows[1].remove.click()
    assert screen.hint.text() == "No reaction scheme yet. You can also add or draw it after opening."


def test_files_and_folders_are_chosen_together_with_one_button_and_the_place_is_remembered(screen, tmp_path, monkeypatch):
    """Files and folders are chosen with one button, not with a button for each."""
    sample = bruker_sample(tmp_path / "data" / "crude")
    scheme = tmp_path / "data" / "wittig.smi"
    scheme.write_text(WITTIG, encoding="utf-8")
    assert screen.area.add_button.text() == "Add files or folders…" and not hasattr(screen.area, "folder_button")
    asked = []
    answer_with(monkeypatch, [sample, scheme], asked)                       # a sample folder and a file at once
    screen.area.add_button.click()
    assert sorted(row.item["kind"] for row in screen.rows) == ["nmr", "scheme"]
    assert asked[0][0].startswith("Choose spectra, sample folders")
    answer_with(monkeypatch, [], asked)                                     # cancelled, from where the last were chosen
    screen.choose_paths()
    assert len(screen.rows) == 2 and Path(asked[1][1]) == tmp_path / "data"


def test_a_scheme_is_pasted_as_text_and_an_empty_clipboard_is_answered(screen):
    QApplication.clipboard().setText(WITTIG)
    screen.area.paste_action.trigger()                        # Scheme ▾, Paste a scheme
    assert [row.item["kind"] for row in screen.rows] == ["scheme"] and screen.rows[0].item["reaction"]["reactants"]
    pasted = screen.rows[0].item["path"]
    assert pasted.name == "Pasted scheme.smi" and pasted.read_text(encoding="utf-8") == WITTIG
    assert screen.name.text() == ""                          # a pasted scheme gives the experiment no name
    QApplication.clipboard().clear()
    screen.paste()
    assert texts(screen)[-1].startswith("The clipboard holds no structure.")
    screen.open_button.click()
    assert screen.made == [("", [str(pasted)])]


def test_a_scheme_drawn_on_the_start_page_lands_exactly_like_a_pasted_one(screen, monkeypatch):
    from reactionnmr.ui.workbench import structure_editor
    assert screen.area.draw_action.isVisible() == structure_editor.can_draw()
    drawn = iter(["", "CCO.CC(=O)O>OS(=O)(=O)O>CC(OCC)=O", "CC(=O)Oc1ccccc1>>CC(=O)Oc1ccccc1"])
    asked = []
    monkeypatch.setattr(structure_editor, "draw_scheme", lambda parent=None: asked.append(parent) or next(drawn))
    screen.area.draw_requested.emit()                               # cancelled, or nothing drawn: nothing is added
    assert asked == [screen] and screen.rows == []
    screen.draw()
    row = screen.rows[0]
    assert row.item["kind"] == "scheme" and row.item["path"].name == "Drawn scheme.smi"
    assert row.text.text() == "Drawn scheme.smi · 2 starting materials, 1 reagent, 1 product" and row.caution is None
    assert row.item["reaction"]["products"] == ["CCOC(C)=O"] and screen.name.text() == ""   # a drawn scheme names no experiment
    screen.draw()                                                   # the same reader, so the same caution as for a paste
    second = screen.rows[1]
    assert second.item["path"].name == "Drawn scheme 2.smi" and second.caution.text().startswith(
        "The product was read as the same structure as a starting material (C8H8O2)")
    screen.open_button.click()
    assert screen.made == [("", [str(row.item["path"]), str(second.item["path"])])]
    monkeypatch.setattr(structure_editor, "can_draw", lambda: False)   # no drawing canvas on this computer: no button
    assert not StartScreen().area.draw_action.isVisible()


def test_files_copied_in_the_file_manager_are_pasted_like_a_drop(screen, tmp_path):
    QApplication.clipboard().setMimeData(files([bruker_sample(tmp_path / "crude")]))
    screen.paste()
    QApplication.clipboard().clear()   # the clipboard owns the data: left there, it is freed twice when Python exits
    assert texts(screen) == ["crude · 1 spectrum"]


def test_an_experiments_folder_the_example_and_an_earlier_experiment_open_at_once(screen, isolated_settings, tmp_path):
    AnalysisController(Store(tmp_path / "Elsewhere.rnmr")).store.close()
    drop(screen, [tmp_path / "Elsewhere.rnmr"])
    assert screen.opened == [str(tmp_path / "Elsewhere.rnmr")] and not screen.staged.isVisible()
    screen.example_button.click()
    assert Path(screen.opened[1]).name.startswith("Mitsunobu example") and (Path(screen.opened[1]) / "analysis.sqlite").is_file()
    AnalysisController(Store(isolated_settings / "analyses" / "Aldol.rnmr")).store.close()
    screen.refresh()
    assert screen.experiments.wait()
    assert [card.record["name"] for card in screen.experiments.cards] == ["Aldol"]
    QApplication.processEvents()
    line = screen.experiments.cards[0].state                        # the date line is read in full in the left column
    assert line.text().endswith("Not analyzed yet") and line.sizeHint().width() <= line.width()
    screen.experiments.cards[0].open_requested.emit(screen.experiments.cards[0].path)
    assert Path(screen.opened[2]) == (isolated_settings / "analyses" / "Aldol.rnmr").resolve()


def settled(condition, seconds=30):
    """Let the window's thread run until ``condition()`` holds (an import runs on a thread of its own)."""
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.01)
    assert condition()


def test_an_exported_experiment_is_unpacked_listed_opened_and_never_written_over_one_of_the_same_name(screen, isolated_settings, tmp_path):
    from reactionnmr import sharing
    with Store(tmp_path / "source" / "Wittig 12 Nov.rnmr") as made:
        AnalysisController(made).import_scheme(text=WITTIG)
        exported = sharing.export_experiment(made, tmp_path / "exports" / "Wittig 12 Nov.shexp")
    folder = isolated_settings / "analyses"
    drop(screen, [exported])                                        # the only thing added: unpacked and opened
    first = folder / "Wittig 12 Nov.rnmr"
    settled(lambda: screen.opened)
    assert screen.experiments.wait()
    assert screen.opened == [str(first)] and (first / "analysis.sqlite").is_file() and not screen.staged.isVisible()
    assert [card.record["name"] for card in screen.experiments.cards] == ["Wittig 12 Nov"]
    before = (first / "analysis.sqlite").read_bytes()
    sample = bruker_sample(tmp_path / "crude")
    drop(screen, [exported, sample])                                # with other things: kept under a clear name, and said
    second = folder / "Wittig 12 Nov (imported).rnmr"
    settled(lambda: any(row.item["kind"] == "imported" for row in screen.rows))
    assert screen.experiments.wait()
    assert (second / "analysis.sqlite").is_file() and (first / "analysis.sqlite").read_bytes() == before
    assert len(screen.opened) == 1 and len(screen.experiments.cards) == 2
    rows = {row.item["kind"]: row for row in screen.rows}
    assert rows["imported"].property("role") == "subject" and rows["imported"].text.text() == (
        "Wittig 12 Nov.shexp was imported and is listed under earlier experiments. An experiment called “Wittig 12 Nov” "
        "was already there and is untouched; this one is kept as “Wittig 12 Nov (imported)”.")
    assert sorted(card.record["name"] for card in screen.experiments.cards) == ["Wittig 12 Nov", "Wittig 12 Nov (imported)"]
    assert [item["kind"] for item in screen.readable()] == ["nmr"] and screen.name.text() == "crude"
    screen.open_button.click()
    assert screen.made == [("crude", [str(sample)])]                # the import is not part of the new experiment
    newer = tmp_path / "exports" / "Newer.shexp"
    with __import__("zipfile").ZipFile(newer, "w") as archive:
        archive.writestr(sharing.MANIFEST, '{"format": 99}')
    screen.add_paths([newer])                                       # refused at once, in one sentence
    assert screen.rows[-1].item["kind"] == "unreadable" and screen.rows[-1].text.text() == (
        f"Newer.shexp was exported by a newer Shift Happens (file format 99); this one reads format {sharing.FORMAT}. "
        "Update Shift Happens to open it.")
    assert not (folder / "Newer.rnmr").exists()


def test_the_drop_area_keeps_its_size_and_place_whether_the_consultation_is_open_or_folded(screen, tmp_path):
    def settle():
        for _turn in range(12):   # the card's wrapped sentences take a few layout passes to reach their height
            QApplication.processEvents()
        return screen.area.mapTo(screen, screen.area.rect().topLeft()).y(), screen.area.size()

    screen.resize(1440, 900)                                        # the frame's own size
    full = settle()                                                 # a new user: no route chosen yet, so the full card
    assert screen.consult.card.isVisible() and not screen.consult.line.isVisible()
    assert screen.consult.mapTo(screen, screen.consult.rect().topLeft()).y() > screen.area.mapTo(screen, screen.area.rect().bottomLeft()).y()
    screen.consult.buttons["paste"].click()                         # a route is chosen: the card folds to one line
    assert screen.consult.line.isVisible() and not screen.consult.card.isVisible() and settle() == full
    screen.consult.change()                                         # opened again, and nothing moves or grows
    assert screen.consult.card.isVisible() and settle() == full
    screen.consult.open_button.click()
    top = screen.logo.mapTo(screen, screen.logo.rect().topLeft()).y()   # the logo and the box, around 40 % of the height
    assert settle() == full and abs((top + full[0] + full[1].height()) / 2 - start_screen.AREA_AT * screen.height()) < 60
    screen.add_paths([bruker_sample(tmp_path / "crude")])           # once something was added the list takes the room
    settle()
    assert screen.above.height() == 0 and screen.area.height() >= screen.area.layout().totalMinimumSize().height()
    for button in (screen.area.add_button, screen.area.scheme_button):   # the compact area's row, words whole
        assert button.height() >= button.sizeHint().height()
    screen.items.clear()
    screen._show_items()
    screen.resize(1000, 480)                                        # a short window: the page scrolls, the drop area keeps its size
    closed = settle()
    screen.consult.change()
    assert settle() == closed and closed[1].height() == start_screen.EMPTY_AREA
    assert screen.page_scroll.verticalScrollBar().maximum() > 0     # the open card is reached by scrolling, not squeezed


def test_the_save_location_can_be_changed_and_the_consultation_setting_is_on_the_screen(screen, tmp_path, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *arguments: str(tmp_path / "elsewhere")))
    screen.location_button.click()
    assert experiments_menu.experiments_folder() == tmp_path / "elsewhere"
    assert isinstance(screen.consult, ConsultSetting) and screen.consult.isVisible()


def test_from_the_first_screen_to_a_spectrum_that_can_be_drawn(screen, tmp_path):
    """What the frame does with ``new_requested``: make the experiment and hand the paths to the timepoint bar."""
    import time

    from reactionnmr.ui.workbench.session import Session
    from reactionnmr.ui.workbench.timepoint_bar import TimepointBar
    scheme = tmp_path / "wittig.smi"
    scheme.write_text(WITTIG, encoding="utf-8")
    drop(screen, [bruker_sample(tmp_path / "XY-1 crude", ("1H", "13C")), scheme])
    screen.open_button.click()
    name, paths = screen.made[0]
    session = Session(experiments_menu.new_experiment_path(name))
    bar, done = TimepointBar(session), []
    try:
        session.imported.connect(done.append)
        bar.take_paths(paths)
        deadline = time.monotonic() + 20
        while len(done) < 2 and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(.01)
        assert len(done) == 2 and bar.cautions == []
        spectrum = session.spectrum(session.selected_spectrum())
        axis, data = spectrum["axes"][0], spectrum["data"]
        assert len(axis) == 4096 and data[abs(axis - 7.26).argmin()] > .5 * data.max() > 0   # the made-up peak is there to draw
        assert [item["kind"] for item in session.experiments()] == ["1H", "13C"] and done[0]["scheme"]
    finally:
        bar.deleteLater()
        QApplication.processEvents()
        session.close()
    screen.refresh()
    assert screen.experiments.wait()
    card = screen.experiments.cards[0]
    assert card.record["name"] == "XY-1 crude" and card.state.text().endswith("Not analyzed yet") and card.record["reaction"]


def test_a_synced_experiments_folder_is_said_once_with_a_way_to_choose_another(screen, tmp_path, monkeypatch):
    from reactionnmr.ui.workbench import start_screen as page
    assert not screen.sync_note.isVisible()                          # a folder no sync client watches: nothing is said
    monkeypatch.setattr(experiments_menu, "synced_by", lambda folder: "OneDrive" if "OneDrive" in str(folder) else "")
    synced = tmp_path / "OneDrive" / "Shift Happens"
    experiments_menu.set_experiments_folder(synced)
    screen.refresh()
    assert screen.sync_note.isVisible() and screen.sync_text.text().startswith("New experiments are saved in a folder OneDrive copies")
    screen.sync_keep.click()                                         # kept: not said again for this folder
    screen.refresh()
    assert not screen.sync_note.isVisible()
    experiments_menu.settings().remove("sync_note_kept")
    screen.refresh()
    AnalysisController(Store(synced / "Aldol.rnmr")).store.close()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *arguments: str(tmp_path / "local")))
    asked = []
    monkeypatch.setattr(page, "ask_move", lambda parent, count, old, new: asked.append(count) or False)
    screen.sync_choose.click()                                       # another folder; the experiment stays unless asked
    assert experiments_menu.experiments_folder() == tmp_path / "local" and asked == [1]
    assert (synced / "Aldol.rnmr" / "analysis.sqlite").is_file() and not screen.sync_note.isVisible()
    moved, kept = page.move_experiments([synced / "Aldol.rnmr"], tmp_path / "local")
    assert (moved, kept) == (1, []) and (tmp_path / "local" / "Aldol.rnmr" / "analysis.sqlite").is_file()


def test_a_quiet_batch_button_opens_one_batch_window_whose_reactions_open_here(screen, tmp_path, monkeypatch):
    from batch_stand_in import QuickBatch
    from reactionnmr.ui.workbench import batch_window
    made, original = [], batch_window.BatchWindow
    monkeypatch.setattr(batch_window, "BatchWindow", lambda: made.append(original(tmp_path / "batch", QuickBatch)) or made[-1])
    assert screen.batch_button.property("role") == "ghost" and screen.batch_button.isVisible()
    screen.batch_button.click()
    screen.batch_button.click()                                      # the same window again, not a second one
    assert len(made) == 1 and made[0].isVisible() and made[0].isWindow()
    made[0].open_requested.emit(str(tmp_path / "Wittig.rnmr"))        # a reaction opened from it opens in the workbench
    assert screen.opened == [str(tmp_path / "Wittig.rnmr")]
    made[0].close()


def test_the_version_and_about_are_reachable_before_any_experiment(screen, monkeypatch):
    from reactionnmr.ui.workbench import release
    from reactionnmr.ui.workbench.window import clipped_text
    called = []
    monkeypatch.setattr(release, "show_about", lambda parent, session=None: called.append(("about", parent)))
    assert screen.about_line.isVisible() and release.version_line() in screen.about_line.text()
    screen.about_button.click()
    assert called == [("about", screen)]
    assert clipped_text(screen.about_line.parentWidget()) == []


EXAMPLES = Path(__file__).resolve().parents[1] / "fixtures" / "examples"
MITSUNOBU = Path(__file__).resolve().parents[2] / "examples" / "mitsunobu-crude.zip"


def test_one_batch_bundle_dropped_here_opens_as_an_experiment(screen, monkeypatch):
    asked = []
    monkeypatch.setattr(start_screen, "ask_bundles", lambda parent, names: asked.append(names) or "experiment")
    screen.add_paths([MITSUNOBU])                                    # a shipped bundle: scheme.txt and two JSON spectra
    assert asked == [["Mitsunobu coupling in THF"]] and len(screen.opened) == 1 and screen.items == []
    with Store(Path(screen.opened[0])) as store:
        assert sorted(row["kind"] for row in store.list("experiment")) == ["1H", "HSQC"] and store.list("candidate")


def test_several_bundles_go_to_the_batch_window(screen, tmp_path, monkeypatch):
    from batch_stand_in import QuickBatch
    from reactionnmr.ui.workbench import batch_window
    original = batch_window.BatchWindow
    monkeypatch.setattr(batch_window, "BatchWindow", lambda: original(tmp_path / "batch", QuickBatch))
    monkeypatch.setattr(start_screen, "ask_bundles", lambda parent, names: "batch" if len(names) == 2 else None)
    screen.add_paths([MITSUNOBU, EXAMPLES / "terpene-mixture.zip"])
    deadline = time.monotonic() + 40
    while screen.batch.reading and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    assert sorted(row.row["name"] for row in screen.batch.rows.values()) == ["Mitsunobu coupling in THF", "Terpene mixture 1 (published)"]
    assert screen.opened == [] and screen.items == []
    screen.batch.close()


def test_a_json_spectrum_from_a_bundle_is_read_when_dropped_alone(screen, tmp_path):
    import zipfile
    with zipfile.ZipFile(EXAMPLES / "terpene-mixture.zip") as bundle:
        bundle.extractall(tmp_path)
    spectra = sorted((tmp_path / "terpene-mixture").glob("*.json"))
    assert [item["kind"] for item in start_screen.sort_paths(spectra)] == ["nmr", "nmr"]
    with Store(tmp_path / "check.rnmr") as store:
        controller = AnalysisController(store)
        for path in spectra:
            assert controller.import_path(path)["experiment_ids"]
        assert sorted(row["kind"] for row in store.list("experiment")) == ["1H", "HSQC"]


def test_a_scheme_read_from_a_notebook_page_is_staged_as_a_scheme_and_names_the_experiment(screen, tmp_path):
    from reactionnmr import scheme_picture
    from reactionnmr.ui.workbench.consult_widgets import keep_scheme_text
    from reactionnmr.ui.workbench.start_screen import suggested_name
    compounds = [{"role": "starting material", "name": "benzaldehyde", "smiles": "O=Cc1ccccc1", "amount": "", "equivalents": None},
                 {"role": "solvent", "name": "DCM", "smiles": "ClCCl", "amount": "2 mL", "equivalents": None}]
    path = keep_scheme_text(scheme_picture.scheme_text("Page 12", compounds, dict.fromkeys(scheme_picture.CONDITIONS, "")), tmp_path)
    screen.add_paths([path])
    row, = screen.rows
    assert row.item["kind"] == "scheme" and row.text.text() == "Page 12 (read from a picture) · 1 starting material, 1 solvent, no product"
    assert row.caution is None and suggested_name(screen.readable()) == "Page 12" and screen.open_button.isEnabled()


def test_an_exported_experiment_dragged_onto_the_drop_box_opens_it_through_qts_own_routing(screen, isolated_settings, tmp_path):
    """Delivered to the window as the file manager's drag is, so Qt picks the widget under the cursor (the box's heading),
    not the screen's handlers called by hand."""
    from PySide6.QtGui import QDragMoveEvent
    from reactionnmr import sharing
    with Store(tmp_path / "source" / "Dragged.rnmr") as made:
        AnalysisController(made).import_scheme(text=WITTIG)
        exported = sharing.export_experiment(made, tmp_path / "exports" / "Dragged.shexp")
    handle, mime = screen.windowHandle(), files([exported])
    where = QPointF(screen.area.heading.mapTo(screen, screen.area.heading.rect().center()))
    for event in (QDragEnterEvent(where.toPoint(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier),
                  QDragMoveEvent(where.toPoint(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier),
                  QDropEvent(where, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)):
        QApplication.sendEvent(handle, event)
    settled(lambda: screen.opened)
    assert screen.opened == [str(isolated_settings / "analyses" / "Dragged.rnmr")]
    assert ("Experiments", "exported from Shift Happens (.shexp)") in start_screen.supported_types()   # and the box says so
    screen.area.formats_button.click()                              # one click away: "All formats"
    shown = [label.text() for label in screen.area.formats.findChildren(start_screen.QLabel)]
    assert screen.area.formats.isVisible() and "exported from Shift Happens (.shexp)" in shown
    screen.area.formats.hide()


def test_work_at_the_door_runs_off_the_windows_thread_while_the_window_answers(screen):
    """Unpacking a 378 MB archive on the window's thread held the window 8.2 s (``start_screen.while_painting``)."""
    import threading
    import time

    from PySide6.QtCore import QTimer

    from reactionnmr.models import BridgeError

    ticks = []
    timer = QTimer(interval=5)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()

    def slow(word):
        time.sleep(.3)
        return word, threading.current_thread() is threading.main_thread()

    assert start_screen.while_painting(slow, "sorted") == ("sorted", False)
    timer.stop()
    assert len(ticks) >= 10                                            # its timers ran: the window was not held
    assert QApplication.overrideCursor() is None                      # the wait cursor is taken off again

    def refuse():
        raise BridgeError("It is protected by a password.")

    with pytest.raises(BridgeError, match="password"):                # said where it was asked for
        start_screen.while_painting(refuse)
    assert QApplication.overrideCursor() is None
