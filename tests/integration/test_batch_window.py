"""The batch window: bundles in, one row per reaction, process all, summaries out. Bundles are read by the batch engine
itself (the two shipped examples and made-up Bruker folders); only its analyses are a quick stand-in."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv
import time
from pathlib import Path

import pytest
from batch_stand_in import QuickBatch
from chosen_paths import answer_with
from made_up_samples import WITTIG, bruker_sample, pack
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QLabel

from reactionnmr.ui import theme
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import consult_widgets
from reactionnmr.ui.workbench.batch_window import BatchWindow, csv_rows, order_key, problem_of, scheme_drawing, scheme_text_of
from reactionnmr.ui.workbench.window import clipped_text

EXAMPLES = Path(__file__).resolve().parents[1] / "fixtures" / "examples"
MITSUNOBU = Path(__file__).resolve().parents[2] / "examples" / "mitsunobu-crude.zip"
SUMMARIES = {
    "Mitsunobu coupling in THF": {"found": [{"id": "a", "name": "N-alkyl N-tosyl amide", "marker": 0, "ratio": 1.0}],
                                  "tentative": [{"id": "b", "name": "O-alkyl N-tosyl imidate", "marker": 1, "ratio": .12}],
                                  "unexpected": [{"id": "c", "name": "Triphenylphosphine oxide", "marker": 2, "why": "suggested by the app"}],
                                  "suggested": ["Ethyl acetate"], "next_experiment": "HMBC, to tell the amide from the imidate",
                                  "minutes": 6.5},
    "Terpene mixture 1 (published)": {"found": [{"id": "d", "name": "Limonene", "marker": 0, "ratio": 1.0}], "minutes": 3.0},
}


def bundle(folder, name, scheme=WITTIG, nuclei=("1H", "13C")):
    """A made-up reaction bundle: a Bruker sample folder with scheme.txt beside it."""
    bruker_sample(folder / "crude", nuclei)
    if scheme is not None:
        (folder / "scheme.txt").write_text(f"name: {name}\nreaction: {scheme}\n", encoding="utf-8")
    return folder


def settle(window, seconds=40):
    """Wait until every bundle has been read (the engine reads them on a thread of its own)."""
    deadline = time.monotonic() + seconds
    while (window.reading or any(row.state.text() == "Reading…" for row in window.rows.values())) and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    for _turn in range(5):
        QApplication.processEvents()
    assert not window.reading, "the bundles were not read in time"


def by_name(window, name):
    return next(row for row in window.rows.values() if row.row["name"] == name)


@pytest.fixture
def window(isolated_settings, tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    theme.set_reduced_motion(True)
    monkeypatch.setattr(consult_widgets, "mode", lambda: "paste")
    QuickBatch.summaries, QuickBatch.started = SUMMARIES, []
    QuickBatch.failures = {"Aldol 18 Nov": "The analysis stopped: the 13C file is cut short."}
    widget = BatchWindow(tmp_path / "batch", QuickBatch)
    widget.resize(1000, 740)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()
    app.processEvents()
    theme.set_reduced_motion(False)


def test_bundles_are_listed_at_once_then_read_one_row_each_with_what_was_read_and_any_problem(window, tmp_path):
    assert window.empty.isVisible() and not window.process.isEnabled()
    paths = [MITSUNOBU, EXAMPLES / "terpene-mixture.zip", bundle(tmp_path / "Aldol", "Aldol 18 Nov", scheme=None)]
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    window.dropEvent(QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert len(window.rows) == 3 and {row.state.text() for row in window.rows.values()} <= {"Reading…", "Waiting", "Not ready"}
    settle(window)
    mitsunobu, terpenes, aldol = (by_name(window, name) for name in ("Mitsunobu coupling in THF", "Terpene mixture 1 (published)", "Aldol"))
    assert mitsunobu.read.text() == "¹H, HSQC" and mitsunobu.scheme.drawings and mitsunobu.state.text() == "Waiting"
    assert terpenes.read.text() == "¹H, HSQC" and terpenes.state.text() == "Waiting"   # compounds to look for, no reaction drawn
    assert aldol.state.text() == "Not ready" and aldol.problem.isVisible() and "scheme" in aldol.problem.text() and aldol.fix.isVisible()
    assert window.count.text() == "3 reactions · 1 with a problem" and window.process.isEnabled()
    assert window.estimate.text().startswith("About ") and "for 2 reactions" in window.estimate.text()
    assert clipped_text(window) == []


def test_zipped_bundles_and_folders_are_chosen_together_with_one_button(window, tmp_path, monkeypatch):
    """One button chooses zipped bundles and folders together, in one dialog."""
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    zipped = chosen / "mitsunobu-crude.zip"
    zipped.write_bytes(MITSUNOBU.read_bytes())
    packed = pack(chosen / "Michael.tgz", bundle(tmp_path / "Michael", "Michael 20 Nov"))   # any archive is chosen like a zip
    assert scheme_text_of(packed).startswith("name: Michael 20 Nov")
    answer_with(monkeypatch, [zipped, packed, bundle(chosen / "Aldol", "Aldol 18 Nov")])
    assert window.add_button.text() == "Add files or folders…"
    window.add_button.click()
    settle(window)
    assert sorted(row.row["name"] for row in window.rows.values()) == ["Aldol 18 Nov", "Michael 20 Nov", "Mitsunobu coupling in THF"]


def test_a_scheme_is_corrected_and_a_row_removed(window, tmp_path, monkeypatch):
    window.add_paths([bundle(tmp_path / "Aldol", "Aldol 18 Nov", scheme=None), MITSUNOBU])
    settle(window)
    aldol = by_name(window, "Aldol")
    monkeypatch.setattr(QInputDialog, "getMultiLineText", staticmethod(
        lambda *arguments, **words: ("name: Aldol 18 Nov\nreaction: CC(C)=O.O=Cc1ccccc1>>CC(=O)/C=C/c1ccccc1\n", True)))
    aldol.fix.click()                                               # the bundle is read again with the corrected scheme
    deadline = time.monotonic() + 30
    while by_name_or_none(window, "Aldol 18 Nov") is None and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    fixed = by_name(window, "Aldol 18 Nov")
    assert fixed.state.text() == "Waiting" and not fixed.problem.isVisible() and fixed.scheme.drawings
    by_name(window, "Mitsunobu coupling in THF").remove.click()
    assert [row.row["name"] for row in window.rows.values()] == ["Aldol 18 Nov"] and window.count.text() == "1 reaction"


def test_the_window_asks_once_which_compound_is_the_standard_when_the_conditions_leave_it_unclear(window, tmp_path, monkeypatch):
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    from reactionnmr.ui.workbench import timepoint_bar
    asked = []
    monkeypatch.setattr(timepoint_bar, "ask_standard", lambda parent, choices: asked.append(choices) or choices[1])
    screen = bundle(tmp_path / "Screen", "Screen")
    with (screen / "scheme.txt").open("a", encoding="utf-8") as scheme:
        scheme.write("conditions: blue lamp; internal standard added\n"
                     "compound: Cc1cc(C)cc(C)c1 mesitylene\ncompound: COc1cc(OC)cc(OC)c1 TMB\n")
    window.add_paths([screen])
    settle(window)
    QApplication.processEvents()
    row = by_name(window, "Screen").row
    assert [[choice["name"] for choice in choices] for choices in asked] == [["mesitylene", "TMB"]]
    assert row["standard_choices"] == []                                  # answered: not asked again
    with Store(Path(row["experiment"])) as store:
        assert load_settings(store)["internal_standard"]["name"] == "TMB"


def by_name_or_none(window, name):
    return next((row for row in window.rows.values() if row.row["name"] == name), None)


def test_process_all_shows_each_summary_and_a_click_opens_the_experiment(window, tmp_path):
    window.add_paths([MITSUNOBU, bundle(tmp_path / "Aldol", "Aldol 18 Nov"), EXAMPLES / "terpene-mixture.zip"])
    settle(window)
    opened = []
    window.open_requested.connect(opened.append)
    window.process.click()
    QApplication.processEvents()
    assert QuickBatch.started == [None]                              # copy and paste: no key is passed
    mitsunobu, aldol = by_name(window, "Mitsunobu coupling in THF"), by_name(window, "Aldol 18 Nov")
    assert mitsunobu.state.text() == "Done" and mitsunobu.summary.isVisible()
    texts = [label.text() for label in mitsunobu.summary.findChildren(QLabel)]
    assert "Unexpected: Triphenylphosphine oxide (suggested by the app)" in texts and "N-alkyl N-tosyl amide (1)" in texts
    assert "Next: HMBC, to tell the amide from the imidate" in texts
    assert "Suggested, to keep or dismiss in the workbench: Ethyl acetate" in texts
    assert aldol.state.text() == "Failed" and "cut short" in aldol.problem.text() and aldol.retry.isVisible()
    assert window.count.text() == "3 reactions · 2 done · 1 with a problem" and window.export.isEnabled()
    QApplication.sendEvent(mitsunobu, QMouseEvent(QMouseEvent.Type.MouseButtonRelease, QPoint(5, 5), mitsunobu.mapToGlobal(QPoint(5, 5)),
                                               Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert opened == [mitsunobu.row["experiment"]] and Path(opened[0]).is_dir()
    window.order.setCurrentIndex([window.order.itemData(index) for index in range(window.order.count())].index("unexpected"))
    placed = [window.row_layout.itemAt(index).widget().row["name"] for index in range(window.row_layout.count() - 1)]
    assert placed[0] == "Mitsunobu coupling in THF"                  # the reaction with something unexpected comes first
    aldol.retry.click()                                             # the failed one back in the queue
    assert by_name(window, "Aldol 18 Nov").state.text() == "Waiting" and window.process.text() == "Process the rest"


def test_the_summary_is_exported_as_csv_and_rows_are_ordered_for_triage(window, monkeypatch, tmp_path):
    window.add_paths([MITSUNOBU, EXAMPLES / "terpene-mixture.zip"])
    settle(window)
    window.process.click()
    out = tmp_path / "summary.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *arguments: (str(out), "")))
    window.export.click()
    with open(out, encoding="utf-8-sig", newline="") as file:
        lines = {line[0]: line for line in csv.reader(file)}
    assert lines["reaction"][:3] == ["reaction", "state", "found"]
    mitsunobu = lines["Mitsunobu coupling in THF"]
    assert mitsunobu[1:3] == ["Done", "N-alkyl N-tosyl amide"] and mitsunobu[4] == "Triphenylphosphine oxide (suggested by the app)"
    assert mitsunobu[7] == "6.5" and Path(mitsunobu[9]).is_dir()
    rows = window.batch.reactions()
    assert sorted(rows, key=lambda row: order_key("minutes", row, 0))[0]["name"] == "Mitsunobu coupling in THF"
    assert csv_rows([])[0][0] == "reaction" and problem_of({"state": "not ready", "notes": ["a", "why"]}) == "why"
    assert scheme_drawing({"reaction": "CCO>>CC=O"}) == {"reactants": ["CCO"], "products": ["CC=O"]} and scheme_drawing(None) is None


def test_the_estimate_counts_the_consultation_only_with_the_key(window, monkeypatch):
    window.add_paths([MITSUNOBU])
    settle(window)
    asked = []
    real = window.batch.estimate
    monkeypatch.setattr(window.batch, "estimate", lambda *arguments, **words: asked.append(words.get("with_key")) or real(*arguments, **words))
    window._tell(estimate=True)
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    window._tell(estimate=True)
    assert asked == [False, True]


def test_the_screen_table_sits_above_the_list_with_the_shared_masses_folded_and_asks_the_standards_amount(window, tmp_path, monkeypatch):
    from tests.unit.test_batch import made_up_screen
    from reactionnmr import batch
    rows = made_up_screen(tmp_path / "screen", monkeypatch)
    monkeypatch.setattr(window.batch, "compare", lambda: batch.compare(rows, window.batch.standard_amount))
    monkeypatch.setattr(window.batch, "reactions", lambda: [dict(row, id=row["name"], state="done") for row in rows])
    window.resize(1100, 1000)     # a laptop screen's height: the table and the list both have room
    window.compare(again=True)
    screen = window.screen
    deadline = time.monotonic() + 20     # compared on a thread of its own
    while not screen.isVisible() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    QApplication.processEvents()
    assert screen.isVisible() and window.layout().indexOf(screen) < window.layout().indexOf(window.list)   # above the list
    cells = [[screen.grid.itemAtPosition(row, column).widget().text() for column in range(5)] for row in range(1, 7)]
    assert cells[0][:2] == ["A: X + Y", "Trace"] and cells[0][3] == "293, 192"
    assert cells[1][1] == "Hit" and cells[1][4] == "the product 100 %"
    assert cells[3][1] == "Nothing"
    assert screen.fold.isVisible() and not screen.shared.isVisible()
    screen.fold.click()
    assert screen.shared.isVisible() and " at 4.46 min appears in most of the 7 reactions" in screen.shared.text()
    assert screen.amount.isVisible() and screen.amount.text() == "Give the amount of mesitylene…"
    monkeypatch.setattr(QInputDialog, "getDouble", staticmethod(lambda *arguments, **words: (.05, True)))
    screen.amount.click()
    deadline = time.monotonic() + 20
    while screen.amount.isVisible() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    QApplication.processEvents()
    assert window.batch.standard_amount == .05 and not screen.amount.isVisible()
    assert screen.grid.itemAtPosition(6, 4).widget().text() == "No loading in the conditions"   # F: amounts, no yield
    assert clipped_text(window) == []


def test_the_screen_map_shows_compounds_by_vial_and_a_cell_opens_that_vial_at_its_compound(window, tmp_path, monkeypatch):
    """The screen map: amounts per internal standard by NMR, UV shares where only the LC-MS run shows a compound, the background last
    and grey, and a click on a cell asks the workbench to open that vial there."""
    from tests.unit.test_batch import made_up_screen
    from reactionnmr import batch
    rows = made_up_screen(tmp_path / "screen", monkeypatch)
    monkeypatch.setattr(window.batch, "compare", lambda: batch.compare(rows, window.batch.standard_amount))
    monkeypatch.setattr(window.batch, "reactions", lambda: [dict(row, id=row["name"], state="done") for row in rows])
    window.resize(1100, 1000)
    window.compare(again=True)
    deadline = time.monotonic() + 20     # compared on a thread of its own
    while not window.map.isVisible() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.02)
    table = window.map.table
    vials = [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())]
    names = [table.verticalHeaderItem(row).text() for row in range(table.rowCount())]
    assert vials == ["A: X + Y", "B: X + Z", "C: X\ncontrol\n2× X", "D: Y\ncontrol", "E: Z\ncontrol", "F: Y + Z", "G: X + Y"]
    assert table.horizontalHeaderItem(6).toolTip().startswith("G: X + Y: X, Y (combination). Its controls: C: X, D: Y. Duplicate of A: X + Y.")
    product, catalyst, shared = names.index("the product"), names.index("the photocatalyst cation named in the conditions"), len(names) - 1
    assert table.item(product, 1).text() == "2.00" and "per mesitylene by NMR" in table.item(product, 1).toolTip()
    assert [table.item(catalyst, column).text() for column in range(5)] == ["UV 20 %", "UV 20 %", "UV 20 %", "", "UV 20 %"]
    assert names[shared] == "m/z 296 at 4.46 min" and table.item(shared, 0).foreground().color().name().upper() == theme.COLORS["grey_400"]
    opened = []
    window.open_at_requested.connect(lambda folder, place: opened.append((folder, place)))
    table.cellClicked.emit(product, 1)                         # the product in vial B
    table.cellClicked.emit(product, 0)                         # nothing measured in A: no vial opens
    assert opened == [(str(rows[1]["experiment"]), {"smiles": window.map.found["rows"][product]["smiles"]})]
