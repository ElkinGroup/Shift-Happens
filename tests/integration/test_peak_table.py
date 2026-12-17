"""The Peaks panel: the app's peaks and the chemist's of the selected spectrum, "Clear all peaks", and the warning before
an analysis that reads the chemist's picks alone."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import peak_table
from reactionnmr.ui.workbench.session import Session


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


@pytest.fixture
def example(app, tmp_path):
    session = Session.example(tmp_path)
    yield session
    session.close()


def wait_until(app, condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        app.processEvents()
        time.sleep(.01)


def column(panel, number):
    return [panel.model.index(row, number).data() for row in range(panel.model.rowCount())]


def test_the_panel_lists_the_apps_peaks_and_the_chemists_and_clears_the_apps(app, example):
    spectrum = example.selected_spectrum()
    panel = peak_table.PeakTable(example)
    panel.show()
    wait_until(app, lambda: panel.model.rowCount())
    assert set(column(panel, 5)) == {"App"} and any(column(panel, 2)) and any(column(panel, 1))   # multiplicity, integral
    assert panel.clear_button.isVisible() and not panel.include_button.isVisible()
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    wait_until(app, lambda: "You" in column(panel, 5))
    assert column(panel, 0)[column(panel, 5).index("You")] == "3.800"
    panel.clear_button.click()
    wait_until(app, lambda: column(panel, 5) == ["You"])
    assert example.app_peaks_cleared(spectrum) and panel.include_button.isVisible() and not panel.clear_button.isVisible()
    assert panel.note.text() == peak_table.cleared_caption(1)
    selected = []
    example.peak_selected.connect(lambda experiment_id, peak: selected.append((experiment_id, peak)))
    panel.table.clicked.emit(panel.model.index(0, 0))
    assert selected == [(spectrum, {"ppm": 3.8, "ppm2": None})]
    panel.include_button.click()
    wait_until(app, lambda: "App" in column(panel, 5))
    assert not example.app_peaks_cleared(spectrum) and not panel.note.isVisible()


@pytest.mark.parametrize("button", [peak_table.ANALYZE_MINE, peak_table.INCLUDE_ALL, None])
def test_the_warning_before_an_analysis_keeps_or_undoes_the_clear(app, example, monkeypatch, button):
    spectrum = example.selected_spectrum()
    assert peak_table.focus_settled(None, example)      # nothing cleared: nothing asked
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    example.clear_app_peaks(spectrum)
    asked = []

    def answered(box):
        asked.append(box.text())
        if button:
            next(item for item in box.buttons() if item.text() == button).click()

    monkeypatch.setattr(QMessageBox, "exec", answered)
    assert peak_table.focus_settled(None, example) is (button is not None)   # closed unanswered: nothing starts
    name = example.experiments()[0]["name"]
    assert asked == [f"Only your 1 picked peak on {name} will be analyzed. Include everything instead?"]
    assert example.app_peaks_cleared(spectrum) is (button != peak_table.INCLUDE_ALL)


def test_the_panel_reads_nothing_while_closed_and_rebuilds_no_unchanged_rows(app, example, monkeypatch):
    """A change that leaves the rows as they were resets nothing (a table rebuilt item by item held the
    window 7 s on 107 rows), and a closed panel reads nothing until it is shown again."""
    panel = peak_table.PeakTable(example)
    panel.show()
    wait_until(app, lambda: panel.model.rowCount())
    resets = []
    panel.model.modelReset.connect(lambda: resets.append(1))
    example.changed.emit("results")
    assert resets == []
    panel.hide()
    asked = []
    monkeypatch.setattr(example, "peak_table", lambda *args, **kwargs: asked.append(args))
    example.add_peak(example.selected_spectrum(), {"ppm": 3.8, "ppm2": None})
    app.processEvents()
    assert asked == []
    panel.show()
    assert len(asked) == 1
