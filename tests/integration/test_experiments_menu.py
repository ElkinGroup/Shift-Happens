"""The list of earlier experiments: what it knows of each, searching, opening, showing the folder and deleting."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
from pathlib import Path

import pytest
from made_up_samples import WITTIG
from PySide6.QtCore import QFile, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from reactionnmr import example
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import experiments_menu
from reactionnmr.ui.workbench.experiments_menu import ExperimentsMenu, ExperimentsPanel


def make(path: Path, scheme: str = "") -> Path:
    controller = AnalysisController(Store(path))
    if scheme:
        controller.import_scheme(text=scheme)
    controller.store.close()
    return path.resolve()


@pytest.fixture
def folder(isolated_settings):
    QApplication.instance() or QApplication([])
    apply_theme(QApplication.instance())
    return isolated_settings / "analyses"


def test_experiments_are_found_in_the_folder_and_where_they_were_opened_the_last_changed_first(folder, tmp_path):
    assert experiments_menu.known_experiments() == []
    first, elsewhere = make(folder / "Aldol.rnmr"), make(tmp_path / "Suzuki.rnmr")
    (folder / "not an experiment.rnmr").mkdir()
    assert experiments_menu.known_experiments() == [first]
    experiments_menu.remember(elsewhere)
    experiments_menu.remember(tmp_path / "gone.rnmr")
    os.utime(first / "analysis.sqlite", (2_000_000_000, 2_000_000_000))
    assert experiments_menu.known_experiments() == [first, elsewhere]
    experiments_menu.forget(elsewhere)
    assert experiments_menu.known_experiments() == [first]
    assert experiments_menu.new_experiment_path("Aldol") == folder / "Aldol 2.rnmr"
    assert experiments_menu.new_experiment_path('a/b: "c"?').name == "a b   c.rnmr"
    assert experiments_menu.new_experiment_path("").name == "Experiment.rnmr"


def test_a_summary_gives_name_date_scheme_and_whether_it_was_analyzed_without_changing_the_experiment(folder):
    plain, analyzed = make(folder / "Wittig 12 Nov.rnmr", WITTIG), example.unpack_example(folder / "Example.rnmr")
    before = (plain / "analysis.sqlite").stat().st_mtime
    record = experiments_menu.summary(plain)
    assert (record["name"], record["analysed"], record["spectra"]) == ("Wittig 12 Nov", False, 0)
    assert record["reaction"]["products"] == ["COC(=O)/C=C/c1ccccc1"] and record["reaction"]["reagents"] == []
    assert experiments_menu.date_text(record["date"]) == f"{record['date'].day} {record['date']:%b %Y}"
    assert (plain / "analysis.sqlite").stat().st_mtime == before
    shipped = experiments_menu.summary(analyzed)
    assert shipped["analysed"] and shipped["spectra"] == 9 and shipped["reaction"]["reactants"]
    assert experiments_menu.structure_svg(shipped["reaction"]["reactants"][0]).startswith(b"<?xml")
    assert experiments_menu.structure_svg("not a molecule") == b""
    (folder / "Broken.rnmr").mkdir()
    (folder / "Broken.rnmr" / "analysis.sqlite").write_text("not a database", encoding="utf-8")
    assert experiments_menu.summary(folder / "Broken.rnmr")["name"] == "Broken"


def test_the_panel_lists_searches_opens_and_shows_the_folder(folder, monkeypatch):
    for name in ("Aldol", "Wittig 12 Nov", "Wittig 19 Nov", "Suzuki", "Heck"):
        make(folder / f"{name}.rnmr", WITTIG if name.startswith("Wittig") else "")
    example.unpack_example(folder / "Example.rnmr")
    panel = ExperimentsPanel()
    panel.resize(460, 500)
    panel.show()
    assert panel.wait()                               # read on a worker thread
    opened, revealed = [], []
    panel.open_requested.connect(opened.append)
    monkeypatch.setattr(experiments_menu, "reveal", revealed.append)
    states = {card.record["name"]: card.state.text().split(" · ")[1] for card in panel.cards}
    assert len(panel.cards) == 6 and panel.search.isVisible() and not panel.message.isVisible()
    assert states["Aldol"] == "Not analyzed yet" and states["Mitsunobu coupling in THF"] == "Analyzed"
    panel.search.setText("wittig nov")
    assert sorted(card.record["name"] for card in panel.cards if card.isVisible()) == ["Wittig 12 Nov", "Wittig 19 Nov"]
    panel.search.setText("grignard")
    assert panel.message.text() == "No experiment is called “grignard”." and not panel.scroll.isVisible()
    panel.search.clear()
    card = next(card for card in panel.cards if card.record["name"] == "Suzuki")
    assert not card.delete_button.isVisible()
    QTest.mouseMove(card, QPoint(20, 10))
    card.enterEvent(None)
    assert card.delete_button.isVisible() and card.folder_button.isVisible()
    QTest.mouseClick(card, Qt.MouseButton.LeftButton, pos=QPoint(20, 10))
    card.folder_button.click()
    QTest.keyClick(card, Qt.Key.Key_Return)
    assert opened == [card.path, card.path] and revealed == [Path(card.path)]
    panel.close()


def test_a_card_in_a_330_px_column_shows_its_three_actions_whole_under_the_pointer(folder):
    from datetime import datetime
    apply_theme(QApplication.instance())
    card = experiments_menu.ExperimentCard(dict(path=folder / "Aldol.rnmr", name="Aldol", date=datetime(2026, 11, 30),
                                                analysed=True, reaction=None))
    card.resize(300, card.sizeHint().height())     # a 330 px column less its margins: 'Show in folder' was cut here
    card.show()
    card.enterEvent(None)
    QApplication.processEvents()
    for button in (card.folder_button, card.export_button, card.delete_button):
        assert button.isVisible() and button.sizeHint().width() <= button.width(), button.text()   # never cut
    card.close()


def test_nothing_is_deleted_without_a_yes_and_the_open_experiment_cannot_be_deleted(folder, monkeypatch):
    kept, doomed = make(folder / "Aldol.rnmr"), make(folder / "Suzuki.rnmr")
    panel = ExperimentsPanel()
    assert panel.wait()
    asked, binned = [], []
    answer = {"yes": False}
    monkeypatch.setattr(experiments_menu, "confirm_delete", lambda parent, name: asked.append(name) or answer["yes"])
    monkeypatch.setattr(QFile, "moveToTrash", staticmethod(lambda path: binned.append(path) or not shutil.rmtree(path)))

    def by_name(name):
        return next(card for card in panel.cards if card.record["name"] == name)

    by_name("Suzuki").delete_button.click()
    assert asked == ["Suzuki"] and binned == [] and doomed.is_dir() and len(panel.cards) == 2
    answer["yes"] = True
    by_name("Suzuki").delete_button.click()
    assert panel.wait()
    assert binned == [str(doomed)] and not doomed.exists() and [card.record["name"] for card in panel.cards] == ["Aldol"]
    panel.set_current(kept)
    assert panel.wait()
    assert not by_name("Aldol").delete_button.isEnabled() and by_name("Aldol").state.text().endswith("Open now")
    panel.delete(str(kept))
    assert asked == ["Suzuki", "Suzuki"] and kept.is_dir()
    monkeypatch.setattr(QFile, "moveToTrash", staticmethod(lambda path: False))   # a file of it is in use
    panel.set_current(None)
    assert panel.wait()
    by_name("Aldol").delete_button.click()
    assert kept.is_dir() and panel.message.text().startswith("Aldol could not be deleted")


def test_the_menu_holds_the_panel_reads_only_when_shown_and_closes_on_open(folder, monkeypatch):
    path = make(folder / "Aldol.rnmr")
    read = []
    summary = experiments_menu.summary
    monkeypatch.setattr(experiments_menu, "summary", lambda where: read.append(where) or summary(where))
    menu = ExperimentsMenu()
    opened = []
    menu.open_requested.connect(opened.append)
    menu.set_current(path)
    assert read == [] and menu.panel.cards == []      # built with the workbench, it reads nothing until it opens
    menu.aboutToShow.emit()
    assert menu.panel.wait()
    assert menu.panel.cards[0].delete_button.isEnabled() is False   # the open experiment is not offered for deletion
    assert [card.record["name"] for card in menu.panel.cards] == ["Aldol"] and not menu.panel.search.isVisible()
    menu.panel.cards[0].open_requested.emit(str(path))
    assert opened == [str(path)]


def test_a_scheme_icon_keeps_one_bond_length_when_it_fits_and_shrinks_whole_never_cut_when_it_does_not():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    small, large = experiments_menu.SchemeIcon({"reactants": ["CC(=O)O", "CCO"], "products": ["CCOC(C)=O"]}), \
        experiments_menu.SchemeIcon({"reactants": ["O=Cc1ccccc1", "COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1"],
                                     "products": ["COC(=O)/C=C/c1ccccc1", "COC(=O)/C=C\\c1ccccc1"]})
    acid, ethanol, ester = (renderer.defaultSize().width() for renderer in small.drawings)
    benzaldehyde = large.drawings[0].defaultSize().width()
    assert len(small.drawings) == 3 and len(large.drawings) == 4 and acid < benzaldehyde      # sizes follow the molecules
    alone = experiments_menu.SchemeIcon({"reactants": ["CC(=O)O"], "products": []})
    assert alone.drawings[0].defaultSize().width() == acid                                       # the same structure is the same size anywhere
    assert [kind for kind, _ in alone.items] == ["svg"]                                          # no products: no arrow
    assert [item for kind, item in small.items if kind == "text"] == ["+", "\u2192"]
    small.resize(312, experiments_menu.ICON_HEIGHT)
    assert small.scale() == 1 and small.drawn_width() < 312                                      # it fits: the standard size
    large.resize(312, experiments_menu.ICON_HEIGHT)
    assert large.sizeHint().width() > 312 and large.scale() < 1 and large.drawn_width() <= 312    # shrunk whole, never cut
    assert experiments_menu.SchemeIcon(None).drawings == []


def test_a_scheme_icon_draws_its_structures_once_not_on_every_paint_of_a_scrolled_list():
    QApplication.instance() or QApplication([])
    icon = experiments_menu.SchemeIcon({"reactants": ["CC(=O)O", "CCO"], "products": ["CCOC(C)=O"]})
    icon.resize(312, experiments_menu.ICON_HEIGHT)
    icon.grab()
    drawn = {place: found[1].cacheKey() for place, found in icon._pictures.items()}
    assert len(drawn) == 3
    icon.grab()                                                       # a scroll step paints it again: from the pictures
    assert {place: found[1].cacheKey() for place, found in icon._pictures.items()} == drawn
    icon.resize(150, experiments_menu.ICON_HEIGHT)                    # shrunk to a narrower place: drawn again, sharp
    icon.grab()
    assert all(icon._pictures[place][1].cacheKey() != key for place, key in drawn.items())


def test_a_new_user_saves_experiments_in_their_own_folder_and_an_earlier_user_keeps_documents(isolated_settings, tmp_path, monkeypatch):
    experiments_menu.settings().remove("analyses_folder")             # nobody chose a folder
    monkeypatch.setattr(experiments_menu.Path, "home", staticmethod(lambda: tmp_path / "home"))
    documents = tmp_path / "OneDrive" / "Documents" / "Shift Happens"
    monkeypatch.setattr(experiments_menu, "_documents_folder", lambda: documents)
    assert experiments_menu.experiments_folder() == tmp_path / "home" / "Shift Happens"   # not Documents, which OneDrive may hold
    make(documents / "Wittig 12 Nov.rnmr", WITTIG)                   # someone who saved there under the earlier default
    assert experiments_menu.experiments_folder() == documents
    experiments_menu.set_experiments_folder(tmp_path / "chosen")     # a folder the user chose is kept as it is
    assert experiments_menu.experiments_folder() == tmp_path / "chosen"


def test_a_folder_a_sync_client_watches_is_named(tmp_path, monkeypatch):
    for name in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    assert experiments_menu.synced_by(tmp_path / "Shift Happens") == ""
    monkeypatch.setenv("OneDrive", str(tmp_path / "Personal cloud"))   # OneDrive's own folder, whatever its name
    assert experiments_menu.synced_by(tmp_path / "Personal cloud" / "Documents" / "Shift Happens") == "OneDrive"
    appdata = tmp_path / "appdata"
    (appdata / "Dropbox").mkdir(parents=True)
    (appdata / "Dropbox" / "info.json").write_text('{"business": {"path": "%s"}}' % str(tmp_path / "Lab files").replace("\\", "/"),
                                                   encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(appdata))                      # Dropbox says where its folder is
    assert experiments_menu.synced_by(tmp_path / "Lab files" / "Shift Happens") == "Dropbox"
    assert experiments_menu.synced_by(Path("C:/Users/x/Lab Dropbox/Data")) == "Dropbox"            # and by name
    assert experiments_menu.synced_by(Path("G:/My Drive/Shift Happens")) == "Google Drive"
    assert experiments_menu.synced_by(Path("/Users/x/Library/Mobile Documents/com~apple~CloudDocs")) == "iCloud"


def test_on_a_mac_dropbox_is_found_from_its_home_folder_and_the_bin_is_the_trash(tmp_path, monkeypatch):
    for name in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".dropbox").mkdir()                                 # where the Mac and Linux clients keep info.json
    (tmp_path / ".dropbox" / "info.json").write_text('{"personal": {"path": "%s"}}' % str(tmp_path / "Shared").replace("\\", "/"),
                                                     encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert experiments_menu.synced_by(tmp_path / "Shared" / "Shift Happens") == "Dropbox"
    started = []
    monkeypatch.setattr(experiments_menu.subprocess, "Popen", started.append)
    monkeypatch.setattr(experiments_menu.sys, "platform", "darwin")
    experiments_menu.reveal(tmp_path / "Wittig.rnmr")                # Finder opens with the experiment selected
    assert started == [["open", "-R", str(tmp_path / "Wittig.rnmr")]] and experiments_menu.trash_name() == "Trash"
    monkeypatch.setattr(experiments_menu.sys, "platform", "win32")
    assert experiments_menu.trash_name() == "Recycle Bin"


def test_a_batchs_reactions_are_listed_under_their_batch_with_their_states_and_not_twice(folder):
    """Reactions processed in a batch are saved as processed and appear in the experiments sidebar. They are
    saved in the batch's folder, so the list reads that folder too, not only the experiments folder's top level."""
    import json
    batch = folder / "Batch"
    done, failed = make(batch / "Alkene-ab12cd.rnmr"), make(batch / "Amide-ef34gh.rnmr")
    (batch / "batch.json").write_text(json.dumps({"reactions": [
        {"name": "Alkene", "experiment": str(done), "state": "done", "error": "", "added_at": "2026-11-23T09:00:00+00:00"},
        {"name": "Amide", "experiment": str(failed), "state": "failed", "error": "No 1H spectrum.", "added_at": "2026-11-23T09:01:00+00:00"},
        {"name": "Unread", "experiment": "", "state": "failed", "error": "The bundle could not be read."}]}), encoding="utf-8")
    own = make(folder / "By hand.rnmr")
    experiments_menu.remember(done)                                      # opened from the batch window once
    assert experiments_menu.known_experiments() == [own]                 # a batch's reactions only under their batch
    groups = experiments_menu.batch_groups()
    assert [(item["name"], item["state"], item["why"]) for item in groups[0]["reactions"]] == [
        ("Alkene", "Analyzed", ""), ("Amide", "Failed", "No 1H spectrum.")]
    panel = ExperimentsPanel()
    try:
        assert panel.wait()
        texts = [card.state.text() for card in panel.cards]
        assert len(panel.cards) == 3 and any(text.endswith("Failed: No 1H spectrum.") for text in texts)
        header, cards = panel.headers[0]
        assert header.text().startswith("Batch · ") and header.text().endswith("2 reactions") and len(cards) == 2
        panel.search.setText("Amide")
        assert not header.isHidden() and cards[0].isHidden() and not cards[1].isHidden()
        panel.search.setText("By hand")
        assert header.isHidden()
    finally:
        panel.deleteLater()
