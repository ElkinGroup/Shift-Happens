"""The report page: what it says is what is saved, how it is laid out, and what its buttons write."""
import base64
import math
import re
import struct
import time

import numpy as np
import pytest
from PySide6.QtCore import QBuffer, QByteArray, Qt
from PySide6.QtGui import QFontInfo, QImage, QPageLayout, QPdfWriter
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication, QFileDialog
from rdkit import Chem

from reactionnmr import consult, result_text, tubes
from reactionnmr.ui.workbench import report_document
from reactionnmr.ui.workbench.report_view import ReportView
from reactionnmr.ui.workbench.session import Session


@pytest.fixture(scope="module")
def app():
    from reactionnmr.ui.theme import apply_theme
    app = QApplication.instance() or QApplication([])
    apply_theme(app)   # Arial: offscreen Qt starts with no font at all
    return app


@pytest.fixture
def example(app, tmp_path):
    session = Session.example(tmp_path)
    yield session
    session.close()


@pytest.fixture
def unjudged(app, tmp_path):
    """The shipped example as the app alone compared it: its Full analysis and the consultation's reply taken out, so
    the app's own words and amounts lead."""
    from reactionnmr import detailed
    from reactionnmr.example import unpack_example
    from reactionnmr.store import Store
    path = unpack_example(tmp_path / "unjudged.rnmr")
    with Store(path) as store:
        for kind in (detailed.KIND, "consultation"):
            for record in store.list(kind):
                store.delete(kind, record["id"])
    session = Session(path)
    yield session
    session.close()


@pytest.fixture
def tarragon(app, tmp_path):
    """The tarragon example: two isomers on ¹H, HSQC and HMBC, compared by the app alone, its amounts measured."""
    from reactionnmr.example import example_path
    session = Session(example_path(tmp_path, name="tarragon"))
    yield session
    session.close()


def measure(session):
    """What "Automatically analyze" saves beside the comparison: the amounts."""
    from reactionnmr.processed_spectra import ensure_processing
    for tube in tubes.tubes(session.store):
        for experiment in tube["experiments"]:
            ensure_processing(session.store, experiment["id"])
    tubes.compute(session.store)
    session._changed("results")


def wait_until(app, condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "it did not happen"
        app.processEvents()
        time.sleep(.01)


def pdf_text(path):
    document = QPdfDocument()
    document.load(str(path))
    return [document.getAllText(index).text() for index in range(document.pageCount())]


# ---- what the report says ----------------------------------------------------------------------------------------


def test_the_shift_table_says_who_assigned_each_shift(tarragon):
    report = report_document.collect(tarragon, full=True)
    product = next(compound for compound in report["compounds"] if compound["name"].startswith("DMC-2"))
    methyl = next(row for row in product["shifts"] if row["atoms"] == "C1")
    assert methyl["h_predicted"] == "3.75, 3.74, 3.61" and methyl["by"] == "app" and methyl["h_measured"] == "3.75, 3.74"
    assert (methyl["c_predicted"], methyl["c_measured"]) == ("55.3", "54.9")   # its carbon from the HSQC
    spectrum = tarragon.experiments(tarragon.selected_timepoint())[0]["id"]
    tarragon.assign(spectrum, {"ppm": 3.81, "ppm2": None}, product["id"], [0])
    again = next(compound for compound in report_document.collect(tarragon, full=True)["compounds"] if compound["id"] == product["id"])
    methyl = next(row for row in again["shifts"] if row["atoms"] == "C1")
    # the chemist's assignment replaces the app's in that spectrum; the HSQC's match is still the app's
    assert (methyl["h_measured"], methyl["by"], methyl["stale"]) == ("3.81, 3.74", "chemist, app", False)
    assert again["assigned"].startswith("1 signal assigned by the chemist, ") and again["assigned"].endswith(" signals matched by the app")
    text = report_document.html(dict(report, compounds=[again]))
    assert "assigned by the chemist" in text and "matched by the app" in text and "¹³C PREDICTED" in text
    protons = dict(again, shifts=[dict(row, c_predicted="", c_measured="") for row in again["shifts"]])   # as with no carbon data
    assert "¹³C PREDICTED" not in report_document.html(dict(report, compounds=[protons]))
    methyl["stale"] = True
    assert "assigned by the chemist (check: the spectrum has changed)" in report_document.html(dict(report, compounds=[again]))
    assert report_document.assigned_text([]) == "" and report_document.assigned_text([{"by": "app"}]) == "1 signal matched by the app"


def test_regions_are_the_signals_the_rule_judged_or_the_fit_placed():
    spectra = [{"id": "h", "dimension": 1, "isotopes": ["1H"], "kind": "1H"}, {"id": "c", "dimension": 1, "isotopes": ["13C"], "kind": "13C"},
               {"id": "hsqc", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC"}]
    signal = {"kind": "HSQC", "position": [7.08, 129.5]}
    row = {"distinct": {"status": "unclear", "seen": [signal], "near": [{"kind": "13C", "position": [64.0]}],
                        "missing": [{"kind": "HSQC", "position": [2.1, 30.]}, {"kind": "HMBC", "position": [2.1, 170.]}],
                        "assigned": [dict(signal, experiment_id="hsqc", peak=[7.10, 129.9])]}}
    assert report_document.regions(row, spectra) == [
        {"experiment_id": "hsqc", "kind": "HSQC", "predicted": [7.08, 129.5], "peak": [7.10, 129.9], "state": "seen"},
        {"experiment_id": "c", "kind": "13C", "predicted": [64.0], "peak": None, "state": "near"},
        {"experiment_id": "hsqc", "kind": "HSQC", "predicted": [2.1, 30.], "peak": None, "state": "missing"}]   # no HMBC here: left out
    fitted = {"mixture_fit": {"experiment_id": "h", "signals": [{"observed_ppm": 2.6, "area": .1}, {"observed_ppm": 7.9, "area": .4}]}}
    assert [(item["peak"], item["state"]) for item in report_document.regions(fitted, spectra)] == [([7.9], "fitted"), ([2.6], "fitted")]
    assert report_document.regions(None, spectra) == []


def test_a_region_is_drawn_from_a_trace_or_a_map_and_not_outside_the_spectrum():
    x = np.linspace(12, 0, 24001)
    trace = {"experiment": {"axes": [{"isotope": "1H"}]}, "axes": [x], "data": np.exp(-((x - 3.79) / .003) ** 2)}
    region = {"experiment_id": "h", "kind": "1H", "predicted": None, "peak": [3.79], "state": "fitted", "marks": [[3.80], [7.4]]}
    assert report_document.region_png(trace, region)[:8] == b"\x89PNG\r\n\x1a\n"
    assert report_document.region_png(trace, dict(region, peak=[14.2])) is None
    carbon, proton = np.linspace(160, 0, 321), np.linspace(10, 0, 501)   # a map stored with ¹³C first is drawn with ¹H across
    data = np.exp(-((carbon[:, None] - 129.9) / .8) ** 2 - ((proton[None, :] - 7.10) / .02) ** 2) + 1e-4
    crossed = {"experiment": {"axes": [{"isotope": "13C"}, {"isotope": "1H"}]}, "axes": [carbon, proton], "data": data.T}
    region = {"experiment_id": "hsqc", "kind": "HSQC", "predicted": [7.08, 129.5], "peak": [7.10, 129.9], "state": "seen", "marks": [[7.08, 129.5]]}
    assert report_document.region_png(crossed, region)[:8] == b"\x89PNG\r\n\x1a\n"


def two_timepoints():
    def tube(sample, name, start, rows):
        return {"sample_id": sample, "name": name, "start": start, "quantitative": None, "warnings": ["One signal overlaps."] if start else [],
                "unassigned": [], "measured": {"standard": "amide", "rows": [
                    {"id": identifier, "amount": amount, "low": amount and amount - .02, "high": amount and amount + .02, "flagged": identifier == "nitroso"}
                    for identifier, amount in rows]}}
    structures = [{"id": name, "name": name, "smiles": smiles, "origin": "scheme", "marker": index} for index, (name, smiles) in
                  enumerate((("amide", "CC(=O)Nc1ccccc1"), ("nitroso", "CC(=O)N(N=O)c1ccccc1"), ("acid", "CC(=O)O")))]
    amounts = {"standard_id": "amide", "tubes": [tube("t30", "30 min", False, [("amide", 1.), ("nitroso", .4), ("acid", None)]),
                                                tube("t0", "Start", True, [("amide", 1.)])]}
    timepoints = [{"id": "t0", "name": "Starting material", "order": 0}, {"id": "t30", "name": "After 30 min", "order": 1}]
    return timepoints, structures, amounts, {"reactants": ["CC(=O)Nc1ccccc1"], "products": ["CC(=O)N(N=O)c1ccccc1"]}


# ---- the pages ---------------------------------------------------------------------------------------------------

def synthetic_report(compounds=9, full=True):
    from reactionnmr import result_scheme
    timepoints, structures, amounts, reaction = two_timepoints()
    structures += [{"id": f"c{index}", "name": f"A side product with a long name {index}", "smiles": "c1ccccc1" + "C" * index + "O",
                    "origin": "suggested by the app", "marker": 3 + index} for index in range(compounds)]
    rows = [{"candidate_id": item["id"], "eligible": True, "mixture_fit": {"call": "present", "low": .1, "high": .2}} for item in structures[:-2]]
    screen = {"results": rows + [{"candidate_id": item["id"], "eligible": False} for item in structures[-2:]]}
    scheme = result_scheme.build(reaction, structures, screen, amounts, {item["id"]: item["origin"] for item in structures})
    marks = {item["id"]: item["marker"] for item in structures}
    for item in scheme["left"] + scheme["right"] + scheme["more"]:
        item["marker"] = marks[item["id"]]
    made = [{**item, "molblock": "", "note": "", "counts": result_text.counts(next(row for row in screen["results"] if row["candidate_id"] == item["id"])),
             "evidence": [{"kind": "1H fit", "text": "A sentence of evidence."}], "assigned": "", "said": {}, "own_page": item in scheme["right"], "shifts": [], "regions": []}
            for item in scheme["right"] + scheme["more"]]
    return {"title": "Nitrosation", "date": "2026-11-21", "scheme": scheme, "compounds": made, "analyzed": True, "ranked": "After 30 min",
            "spectra": ["1H"], "full": full, "unexplained": [{"where": "LC-MS", "text": "4.31 min: m/z 163.1+ fits no listed compound."}],
            "timepoints": report_document.timepoint_amounts(timepoints, structures, amounts)}


def test_the_pages_fit_the_paper_and_hold_every_compound(app, tmp_path):
    report = synthetic_report()
    layout = report_document.page_layout()
    made = report_document.document(report, report_document.html(report, width=report_document.page_width(layout)), layout)
    page = layout.paintRect(QPageLayout.Unit.Point)
    assert made.pageSize().width() == page.width() and made.idealWidth() <= page.width() + .5   # nothing runs past the right edge
    report_document.save_pdf(made, tmp_path / "report.pdf")
    pages = pdf_text(tmp_path / "report.pdf")
    assert len(pages) == made.pageCount() >= 12   # scheme, results, one page per drawn compound, the rest
    assert pages[0].startswith("Nitrosation") and "amide" in pages[0] and "Possibly" in pages[0] and "1 of " in pages[0]
    everything = " ".join(" ".join(pages).split())
    for compound in report["compounds"]:
        assert compound["name"] in everything
    assert "no percentage of confidence is given" in everything and "Not shown in the scheme" in everything
    assert "Cannot tell apart" not in everything or "Cannot tell apar t" not in everything
    assert "Amounts in each timepoint" in everything and "m/z 163.1+ fits no listed compound" in everything
    picture = report_document.page_image(made, 0, 1100)
    assert picture.width() == 1100 and abs(picture.height() / picture.width() - layout.fullRect().height() / layout.fullRect().width()) < .01


def black(data):
    """Where a picture the report drew is black: a structure's lines and atom labels (an atom's number is grey)."""
    image = QImage.fromData(data).convertToFormat(QImage.Format.Format_ARGB32)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :4 * image.width()]
    pixels = pixels.reshape(image.height(), image.width(), 4)
    return (pixels[:, :, 3] > 127) & (pixels[:, :, 2] < 50)


def extent(mask):
    """The width and height in points of what is black."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (columns[-1] - columns[0] + 1) / report_document.DENSITY, (rows[-1] - rows[0] + 1) / report_document.DENSITY


def test_every_structure_is_drawn_at_one_bond_length_and_line_width_and_placed_at_its_own_size(app, example):
    """All bond lengths are the same. The length is read from the ink of structures of
    very different sizes: a zigzag chain of n carbons is n - 1 bonds times cos 30° wide, a benzene ring two bonds
    high. Then no picture of a report is placed at another size than it was drawn at."""
    png, bond, line, pixel = report_document.structure_png, report_document.BOND, report_document.LINE, 1 / report_document.DENSITY
    for carbons in (2, 6, 20, 40):   # 12 to 486 points wide
        assert abs(extent(black(png("C" * carbons)))[0] - (carbons - 1) * bond * math.cos(math.pi / 6)) <= line + pixel
    ring = black(png("c1ccccc1"))
    assert abs(max(extent(ring)) - (2 * bond + line)) <= pixel and extent(black(png("C1CCCCC1"))) == extent(ring)
    across = ring[ring.shape[0] // 2]   # the middle row crosses the ring's left bond, which is upright
    first = int(np.flatnonzero(across)[0])
    assert abs(int(np.argmin(across[first:])) * pixel - line) <= pixel   # every line as thick
    chain = Chem.MolFromSmiles("CCCCCC")
    Chem.rdDepictor.Compute2DCoords(chain)
    conformer = chain.GetConformer()
    for index in range(chain.GetNumAtoms()):   # a drawing saved at another scale, and numbered as on a structure's page
        place = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, (.4 * place.x, .4 * place.y, 0.))
    numbered = png("CCCCCC", Chem.MolToMolBlock(chain), range(6))
    assert numbered != png("CCCCCC") and np.allclose(extent(black(numbered)), extent(black(png("CCCCCC"))), atol=pixel)
    assert png("O") and png("[Na+]")   # no bond to measure: drawn all the same

    report = report_document.collect(example, full=True)
    text = report_document.html(report, example.spectrum, report_document.page_width())
    pictures = re.findall(r'<img [^>]*?src="data:image/png;base64,([^"]+)" width="(\d+)" height="(\d+)"', text)
    assert len(pictures) > 20 and text.count("<img ") == len(pictures)
    for data, wide, high in pictures:
        size = struct.unpack(">II", base64.b64decode(data)[16:24])
        assert abs(int(wide) - size[0] * pixel) <= .5 and abs(int(high) - size[1] * pixel) <= .5
    placed = {data for data, _, _ in pictures}
    for item in report["scheme"]["left"] + report["scheme"]["right"]:   # the scheme's structures are those drawings
        assert base64.b64encode(png(item["smiles"])).decode() in placed
    pages = [item for item in report["compounds"] if item["own_page"]]
    for item in pages:   # and so are the numbered ones of the structures' pages
        assert base64.b64encode(png(item["smiles"], item["molblock"], [index for row in item["shifts"] for index in row["indices"]])).decode() in placed
    assert len(pages) >= 4


def test_the_short_report_of_a_small_experiment_is_one_page(app, tarragon):
    if QFontInfo(report_document._font(9)).family() != "Arial":
        pytest.skip("a wider typeface than Arial may need a second page")
    report = report_document.collect(tarragon)
    made = report_document.document(report, report_document.html(report, tarragon.spectrum, report_document.page_width()))
    assert made.pageCount() == 1 and made.idealWidth() <= made.pageSize().width() + .5


def test_no_row_of_a_table_is_cut_by_the_foot_of_a_page_and_no_heading_is_left_behind(app):
    report = synthetic_report(compounds=14)
    made = report_document.document(report, report_document.html(report, width=report_document.page_width()))
    layout, high = made.documentLayout(), made.pageSize().height()
    tables = [frame for frame in made.rootFrame().childFrames() if hasattr(frame, "cellAt")]
    rows = 0
    for table in tables:
        for row in range(table.rows()):
            cells = [table.cellAt(row, column) for column in range(table.columns())]
            top = min(layout.blockBoundingRect(cell.firstCursorPosition().block()).top() for cell in cells)
            bottom = max(layout.blockBoundingRect(cell.lastCursorPosition().block()).bottom() for cell in cells)
            assert bottom - top > high or top // high == (bottom - .5) // high, (table.rows(), row)
            rows += 1
    assert rows > 60 and any(layout.frameBoundingRect(table).height() > high for table in tables)   # a table runs on to a second page
    block = made.begin()
    while block.isValid():   # a heading stands on the page of the line that follows it
        after = block.next()
        if block.blockFormat().headingLevel() and after.isValid() and after.layout().lineCount():
            line = after.layout().lineAt(0)
            assert layout.blockBoundingRect(block).top() // high == (layout.blockBoundingRect(after).top() + line.y() + line.height() - .5) // high, block.text()
        block = block.next()


def test_the_headline_of_a_look_alike_block_is_not_left_behind_by_its_structures(app):
    from PySide6.QtGui import QTextFormat
    report = synthetic_report(compounds=9, full=False)
    grouped = [item["id"] for item in report["scheme"]["right"] if item["name"].startswith("A side product")][:3]
    report["lookalikes"] = {"groups": [{"ids": grouped, "shared": "their ¹H signals", "split": "HSQC is predicted to help.",
                                        "names": {key: key for key in grouped}}], "no_evidence": []}
    text = report_document.html(report, width=report_document.page_width())
    place = text.rindex("<p", 0, text.index("3 compounds share"))
    moved = 0
    for lines in range(40):   # the block ever lower, over more than a page: its structures no longer fit under it, then it does not fit itself
        made = report_document.document(report, text[:place] + "<p>A line.</p>" * lines + text[place:])
        layout, high = made.documentLayout(), made.pageSize().height()
        lead = made.begin()
        while lead.isValid() and lead.userState() != report_document.LEAD:
            lead = lead.next()
        drawing = lead.next()   # the first cell of the row of structures under the headline
        assert lead.isValid() and "3 compounds share" in lead.text() and "\ufffc" in drawing.text()
        assert layout.blockBoundingRect(lead).top() // high == (layout.blockBoundingRect(drawing).bottom() - .5) // high, lines
        sizes = {part.format.font().pixelSize() for part in lead.textFormats()}
        assert sizes == {8, 9}, sizes   # the result word and what would tell them apart are smaller than the headline
        moved += lead.blockFormat().pageBreakPolicy() == QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore
    assert 0 < moved < 40


# ---- the page in the window --------------------------------------------------------------------------------------

@pytest.fixture
def view(app, example, tmp_path, monkeypatch):
    widget = ReportView(example)
    widget.resize(1100, 800)
    widget.show()
    wait_until(app, lambda: widget.document is not None and not widget.busy())   # every redraw asked for so far is shown
    yield widget
    from PySide6.QtCore import QEvent
    widget.close()
    widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)   # deleted here, not by the garbage collector later (see close)


def test_the_page_shows_the_report_and_redraws_when_results_change(app, view, example):
    laid = view.pages.itemAt(0).widget()
    for _ in range(40):   # the scroll bar the pages bring in does not lay them out a second time (that flickered)
        app.processEvents()
        time.sleep(.01)
    assert view.scroll.verticalScrollBar().isVisible() and view.pages.itemAt(0).widget() is laid
    count = view.document.pageCount()   # one page where Arial is installed; a wider font may need two (see the one-page test)
    assert view.pages.count() == count and view.status.text() == f"{count} page{'' if count == 1 else 's'}" and view.save_pdf_button.isEnabled()
    first = view.pages.itemAt(0).widget().pixmap()
    assert not first.isNull() and first.width() >= 400
    before = view.document
    assert "No ratios" in " ".join(view.report["scheme"]["notes"])
    measure(example)   # emits changed("results"), as an analysis does
    wait_until(app, lambda: view.document is not before and not view.busy())
    assert any(item["amount"] for item in view.report["scheme"]["right"])
    example.changed.emit("peaks")   # nothing the report shows
    assert view._stale is False
    short = view.document
    asked = []
    advice = example.next_steps
    example.next_steps = lambda timepoint_id=None, wait=True: asked.append(wait) or advice(timepoint_id, wait=wait)
    view.full.setChecked(True)   # the details behind the one page
    wait_until(app, lambda: view.document is not short and not view.busy())
    assert asked and not any(asked)   # the window never waits for the advice: the session works it out on its worker
    example.next_steps = advice
    assert view.document.pageCount() >= 8 and view.pages.count() == view.document.pageCount()


def test_save_as_pdf_and_the_scheme_for_chemdraw(app, view, tmp_path, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "out.pdf"), "")))
    view.save_pdf()
    pages = pdf_text(tmp_path / "out.pdf")
    assert len(pages) == view.document.pageCount() and "Mitsunobu coupling" in pages[0] and view.status.text().startswith("Saved ")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "scheme.cdxml"), "")))
    assert view.chemdraw_button.text() == "Export to ChemDraw…" and "ticked" in view.chemdraw_button.toolTip()
    view.save_chemdraw()
    written = (tmp_path / "scheme.cdxml").read_text(encoding="utf-8")
    drawn = Chem.MolsFromCDXML(written)
    right = view.report["scheme"]["right"]
    assert len(drawn) == len(view.report["scheme"]["left"]) + len(right) and "Mitsunobu coupling" not in written   # no title
    assert all(item["word"] in written for item in right) and view.status.text().endswith(f"{len(right)} ticked structures after the arrow")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    view.save_pdf()   # cancelled: nothing happens


def test_the_bar_shows_every_button_whole_in_a_narrow_window(app, view):
    view.resize(900, 700)
    view.status.setText("Saved " + "a long folder name/" * 12 + "report.pdf")   # a long path is shortened; it pushes no button out
    for _ in range(20):
        app.processEvents()
    bar = view.save_pdf_button.parentWidget()
    buttons = [view.save_pdf_button, view.print_button, view.chemdraw_button, view.export_button, view.html_button, view.copy_button]
    assert [button.x() for button in buttons] == sorted(button.x() for button in buttons)   # the page on paper, then the files
    assert view.save_pdf_button.property("role") == "primary" and not view.chemdraw_button.icon().isNull()
    for widget in buttons + [view.full]:
        assert widget.width() >= widget.sizeHint().width() and widget.x() >= 0 and widget.geometry().right() < bar.width(), widget.text()
    assert view.status.shortened() and view.minimumSizeHint().width() <= 900


def test_the_data_files_stay_one_click_away(app, view, tmp_path, monkeypatch):
    folder = tmp_path / "data"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder)))
    view.export_data()
    wait_until(app, lambda: view.status.text().startswith("Data files saved"))
    assert {path.suffix for path in folder.iterdir()} >= {".csv", ".json", ".sdf", ".npz"} and view.export_button.isEnabled()


def test_print_asks_for_the_printer_off_the_windows_thread_and_draws_the_same_pages(app, view, tmp_path, monkeypatch):
    from PySide6 import QtPrintSupport
    made = {}

    class Printer(QPdfWriter):   # a real QPrinter asks Windows for its default printer, which can take a minute
        PrinterMode = QtPrintSupport.QPrinter.PrinterMode

        def __init__(self, mode):
            import threading
            made["thread"] = threading.current_thread().name
            self.buffer = QBuffer()
            self.buffer.setData(QByteArray())
            self.buffer.open(QBuffer.OpenModeFlag.WriteOnly)
            super().__init__(self.buffer)
            made["printer"] = self

        def printerName(self):
            return "Test printer"

    class Dialog:
        DialogCode = QtPrintSupport.QPrintDialog.DialogCode

        def __init__(self, printer, parent):
            made["dialog"] = printer

        def setWindowTitle(self, title):
            made["title"] = title

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(QtPrintSupport, "QPrinter", Printer)
    monkeypatch.setattr(QtPrintSupport, "QPrintDialog", Dialog)
    pages = view.document.pageCount()
    view.print_report()
    assert not view.print_button.isEnabled() and "printers" in view.status.text()
    wait_until(app, lambda: "dialog" in made and view.print_button.isEnabled())   # the dialog was shown and printed
    assert made["thread"] == "printer" and made["dialog"] is made["printer"]
    assert view.status.text() == "Sent to Test printer" or view.busy()   # a later redraw may have taken the status line
    (tmp_path / "printed.pdf").write_bytes(bytes(made["printer"].buffer.data()))
    assert len(pdf_text(tmp_path / "printed.pdf")) == pages   # the pages shown are the pages printed


def test_what_to_run_next_is_the_apps_saved_advice_and_is_left_out_when_there_is_none(app, tarragon):
    from reactionnmr import headless, next_experiment
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    example = tarragon
    report = report_document.collect(example, full=True)
    assert report["next"] == {} and "What to run next" not in report_document.html(report)   # nothing is open in the example as it ships
    example.remove_spectrum(next(item["id"] for item in example.experiments() if item["kind"] == "HMBC"))   # without it an isomer is open
    captured = capture_screen_inputs(example.store)
    screen = compute_screen(example.store, captured)
    with example.store.transaction():
        example.store.put("spectral-screen", screen)
        example.store.put(headless.LAST_SCREEN, {"id": example.selected_timepoint(), "screen_id": screen["id"]})
    record = next_experiment.compute(example.store, captured, screen)   # what an analysis saves
    example._changed("results")
    report = report_document.collect(example, full=True)
    rows = example.next_steps()
    assert rows and [case["open"] for case in report["next"]["cases"]] == list(dict.fromkeys(row["open"] for row in rows if row["open"]))
    steps = [step for case in report["next"]["cases"] for step in case["steps"]]
    assert {step["head"] for step in steps} >= {row["sentence"] for row in rows if row["kind"] == "experiment"}   # the window's sentences
    assert any("predicted to help" in step["head"] and step["checked"] for step in steps) and not report["next"]["stale"]
    assert len(record["cases"]) == len(report["next"]["cases"])
    text = report_document.html(report)
    assert text.index("What to run next") > text.index("Not explained") and "none is certain to" in text
    assert report_document.next_steps([]) == {}
    first = next(row for row in rows if row["open"])
    other = dict(first, kind="other", run="LC-MS", sentence="a mass would tell them apart.", details=[], checked="")
    none = dict(first, kind="none", run="", sentence=first["open"] + " No further NMR experiment is predicted to help.", details=[])
    late = dict(first, kind="acquisition", run="¹H with a longer relaxation delay", sentence="the delay was 1 s.", open="", stale=True)
    grouped = report_document.next_steps([other, none, late])
    assert [step["head"] for step in grouped["cases"][0]["steps"]] == ["LC-MS: a mass would tell them apart.", "No further NMR experiment is predicted to help."]
    assert grouped["acquisition"] == ["¹H with a longer relaxation delay: the delay was 1 s."] and grouped["stale"]


def test_what_the_consultation_said_of_its_suggestion_is_printed_under_its_origin_without_a_heading(app, tarragon, monkeypatch):
    from reactionnmr import consult
    example = tarragon
    acid = example.add_structure("O=C(O)c1ccccc1", "Benzoic acid", origin="suggested by the consultation", note="1H 8.08 m")
    example.add_structure("CCO", "Ethanol")
    monkeypatch.setattr(consult, "said", lambda store: {acid: {
        "explains": "1H 8.08 m", "forms_by": "air oxidation of benzaldehyde", "confirm_by": "13C peak near 172", "look": 1,
        "lc_text": "1.55 min (T1), m/z 123.0 as [M+H]+", "model": consult.MODEL, "at": "2026-11-21T19:30:00"}})
    report = report_document.collect(example, full=True)
    by_name = {compound["name"]: compound for compound in report["compounds"]}
    assert by_name["Benzoic acid"]["said"] == {"explains": "1H 8.08 m", "forms_by": "air oxidation of benzaldehyde",
                                               "confirm_by": "13C peak near 172", "lc_text": "1.55 min (T1), m/z 123.0 as [M+H]+"}
    assert by_name["Ethanol"]["said"] == {} and by_name["DMC-2 (4-O-methyldavidigenin)"]["said"] == {}
    text = report_document.html(report)
    assert "Would explain: 1H 8.08 m" in text and "Could form by: air oxidation of benzaldehyde" in text and "To confirm: 13C peak near 172" in text
    assert "LC-MS peaks: 1.55 min (T1), m/z 123.0 as [M+H]+" in text   # the LC-MS peaks the model assigned, checked against the run
    assert "not a finding" not in text and "model's suggestion" not in text   # the origin word is enough
    assert "1 listed structure was proposed by an LLM, marked" in text
    said = text[text.index("Would explain: 1H 8.08 m") - 400:text.index("To confirm: 13C peak near 172")]
    assert "suggested by the consultation" in said and by_name["Benzoic acid"]["reason"] in said   # under its own structure
    monkeypatch.setattr(consult, "said", lambda store: {acid: {"explains": "", "forms_by": "", "confirm_by": "from a pasted reply", "model": None}})
    pasted = report_document.html(report_document.collect(example, full=True))
    assert "To confirm: from a pasted reply" in pasted and "Could form by" not in pasted and "Would explain" not in pasted


def test_two_structures_with_one_name_are_told_apart_by_formula_as_in_the_structure_bank():
    rows = [{"name": "Ester hydrolysis product", "smiles": "O=C(O)C=Cc1ccccc1"}, {"name": "Ester hydrolysis product", "smiles": "CO"},
            {"name": "Benzaldehyde", "smiles": "O=Cc1ccccc1"}]
    assert [item["name"] for item in report_document.named_apart(rows)] == [
        "Ester hydrolysis product (C9H8O2)", "Ester hydrolysis product (CH4O)", "Benzaldehyde"]


# ---- the short report and the strip under the viewers --------------------------------------------------------------


def test_structures_stand_in_one_line_when_they_fit_and_else_in_a_grid_where_none_is_made_smaller():
    grid = report_document.structure_grid

    def sizes(widths, width, start):
        return [len(row) for row in grid(widths, width, start)[2]]

    # the arrow ends 250 points in: one line, each structure at its own width, when that fits the page
    assert grid([100., 140., 90.], 720., 250.) == (0., 250., [[(0, 1), (1, 1), (2, 1)]]) and grid([], 720., 250.)[2] == [[]]
    assert grid([100.] * 8, 720., 250.)[:2] == (100., 250.) and sizes([100.] * 8, 720., 250.) == [4, 4]   # else rows under the first compound
    assert grid([100.] * 14, 720., 250.)[:2] == (100., 50.) and sizes([100.] * 14, 720., 250.) == [4, 6, 4]   # or further left, in the same columns
    assert grid([100.] * 8, 400., 250.)[1] == 0. and sizes([100.] * 8, 400., 250.) == [1, 4, 3]   # a narrow place is filled from its left edge
    assert sizes([100.] * 5, 300., 250.) == [0, 3, 2]   # nothing fits after the arrow
    column, indent, rows = grid([100., 100., 260., 100., 100., 100.], 720., 250.)   # a wide structure takes the columns it needs
    assert (column, indent) == (100., 50.) and rows[1][0] == (2, 3)
    for widths, width, start in (([100.] * 9, 720., 250.), ([60., 300., 90., 700., 120.], 720., 250.), ([90., 400., 110.], 420., 180.),
                                 ([float(90 + 5 * (place % 7)) for place in range(30)], 500., 170.)):
        column, indent, rows = grid(widths, width, start)
        assert [place for row in rows for place, _ in row] == list(range(len(widths)))   # every structure once, in its order
        for number, row in enumerate(rows):   # no row runs past the right edge with every structure at its own width or more
            assert (indent if number else start) + sum(max(column * span, widths[place]) for place, span in row) <= width + 1e-6
    assert all(len(row) == 4 for row in rows[1:-1])   # thirty in a narrow place: never two in a row beside empty space


def strip_of(app, session, width):
    from reactionnmr.ui.workbench.scheme_strip import SchemeStrip
    strip = SchemeStrip(session)
    strip.resize(width, 100)
    strip.show()
    wait_until(app, lambda: strip.report is not None and strip.tiles)
    strip.resize(width, strip.sizeHint().height())
    for _ in range(20):
        app.processEvents()
        time.sleep(.01)
    return strip


def close(app, strip):
    """Delete the strip now. processEvents does not carry out deleteLater: a strip left to Python's garbage collector
    was torn down in a later test, which crashed the full suite on the cluster (and only there)."""
    from PySide6.QtCore import QEvent
    strip.close()
    strip.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def after_the_arrow(strip):
    return [part for key, part in strip.parts.items() if key[0] == "right"]


def tile_named(strip, name):
    return next(tile for tile in after_the_arrow(strip) if tile.item["caption"][0] == name)


def test_each_ticked_structure_shows_its_amount_against_the_compound_set_to_1(app, unjudged):
    example = unjudged
    strip = strip_of(app, example, 1600)            # before the amounts are measured: one line says so
    assert strip.note.isVisibleTo(strip) and "analyzed" in strip.note.text()
    assert all(not tile.ratio.isVisibleTo(strip) for tile in strip.tiles)
    measure(example)
    example.changed.emit("results")
    wait_until(app, lambda: not strip.note.isVisibleTo(strip))
    timepoint = strip.report["timepoint_id"]
    from reactionnmr.result_scheme import ratio_text

    def said(tile):
        return tile.ratio.text().replace("\u200b", "")

    def written(result):
        return ratio_text({"amount": result["ratio"], "low": result["low"], "high": result["high"]})

    without = {}
    for tile in after_the_arrow(strip):             # the session's own ratios, against the compound whose ratio is 1
        result = example.result(tile.item["id"], timepoint) or {}
        if result.get("ratio") is None:             # and why there is none, in a few words
            without[tile.item["caption"][0]] = said(tile)
        elif result["ratio"] == 1.:
            assert said(tile) == "1.00 · the compound set to 1"
        else:
            assert said(tile) == f"{written(result)} · relative to N-alkyl N-tosyl amide"
    assert without == {"triphenylphosphine (unreacted)": "no ratio: no ¹H signal of its own"}
    product = tile_named(strip, "N-alkyl N-tosyl amide")   # with its range, as the printed report has it
    assert said(product) == "1.00 · the compound set to 1"   # the intended product, found
    assert product.word.text() == "Found"     # the result word, seen without hovering
    imidate = tile_named(strip, "O-alkyl N-tosyl imidate, (R*) (C22H27NO3S)").item["id"]
    strip.relative.actions_by_id[imidate].trigger()   # the bank's own control and menu
    # The amounts are measured again in the background and announced when they are saved; the strip may draw once in
    # between, so wait for the drawing that names the new compound set to 1.
    wait_until(app, lambda: said(tile_named(strip, "O-alkyl N-tosyl imidate, (R*) (C22H27NO3S)")).startswith("1.00")
               and said(tile_named(strip, "N-alkyl N-tosyl amide")).endswith("relative to O-alkyl N-tosyl imidate, (R*)"), seconds=60)
    product = tile_named(strip, "N-alkyl N-tosyl amide")
    assert said(product) == f"{written(example.result(product.item['id'], timepoint))} · relative to O-alkyl N-tosyl imidate, (R*)"
    assert strip.relative.text() == "O-alkyl N-tosyl imidate, (R*)" and strip.relative_caption.text() == "Amounts relative to"
    close(app, strip)


def test_a_tiles_card_opens_at_once_is_laid_out_once_and_a_click_pins_it(app, unjudged):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtTest import QTest
    measure(unjudged)
    strip = strip_of(app, unjudged, 1600)
    product, other = tile_named(strip, "Phosphine oxide"), tile_named(strip, "N-alkyl N-tosyl amide")

    def enter(tile):
        QApplication.sendEvent(tile, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))

    def leave(tile):
        from PySide6.QtCore import QEvent
        QApplication.sendEvent(tile, QEvent(QEvent.Type.Leave))

    enter(product)                                   # no timer between the pointer and the card
    card = product.card
    assert card is not None and card.isVisible() and product.toolTip() == ""   # not Qt's delayed tooltip
    told = card.text()
    assert product.item["reason"] in told and all(entry["text"] in told.replace("&#x27;", "'") for entry in product.item["evidence"])
    assert "integrated per hydrogen" in told and "Ratios are not yields" in told
    size = card.size()
    leave(product)
    wait_until(app, lambda: not card.isVisible(), seconds=5)   # it fades out
    enter(product)
    assert product.card is card and card.size() == size and card.isVisible()   # the same card, not laid out again
    QTest.mouseClick(product, Qt.MouseButton.LeftButton)                     # a click pins it
    leave(product)
    enter(other)
    assert card.isVisible() and strip.pinned is product and other.card is None
    QTest.mouseClick(product, Qt.MouseButton.LeftButton)                     # a second click closes it
    assert strip.pinned is None
    wait_until(app, lambda: not card.isVisible(), seconds=5)
    QTest.mouseClick(product, Qt.MouseButton.LeftButton)
    QTest.mouseClick(strip.relative, Qt.MouseButton.LeftButton, pos=strip.relative.rect().center())   # a click elsewhere closes it
    assert strip.pinned is None
    wait_until(app, lambda: not card.isVisible(), seconds=5)
    close(app, strip)


def test_the_strip_follows_ticks(app, unjudged, monkeypatch):
    example = unjudged
    measure(example)
    strip = strip_of(app, example, 800)
    before = len(strip.report["scheme"]["left"])
    assert before == 7   # what went in
    rows = example.structures()
    monkeypatch.setattr(example, "structures", lambda: [dict(item, shown=item.get("listed", True)) for item in rows])
    example.changed.emit("structures")   # every box ticked: one row, longer
    wait_until(app, lambda: len(strip.shown_ids()) == sum(1 for item in rows if item.get("listed", True)))
    assert len(strip.tiles) == before + len(strip.shown_ids())
    hidden = strip.shown_ids()[0]
    kept = dict(strip.parts)
    monkeypatch.setattr(example, "structures", lambda: [dict(item, shown=item.get("listed", True) and item["id"] != hidden) for item in rows])
    example.changed.emit("structures")   # a box unticked in the bank
    wait_until(app, lambda: hidden not in strip.shown_ids())
    assert set(strip.parts) == set(kept) - {("right", hidden)}   # its tile went; nothing was built again (a rebuild flashes)
    assert all(strip.parts[key] is kept[key] for key in strip.parts)
    monkeypatch.setattr(example, "structures", lambda: [dict(item, shown=False) for item in rows])
    example.changed.emit("structures")
    wait_until(app, lambda: strip.shown_ids() == [])
    assert len(strip.tiles) == before   # what went in stays; nothing after the arrow
    close(app, strip)


def test_full_details_print_the_lc_ms_viewer_s_integration_with_each_peak_s_structure(app, tmp_path):
    """The report prints the integration the chemist sees and edits in the LC-MS viewer (``lc_table``), not the run's
    own area shares; the short report does not read it."""
    import made_up_result_set
    from reactionnmr import lc_table
    from reactionnmr.ions import family
    from reactionnmr.ui.workbench.session import LCMS_ID
    aldehyde, cinnamate = "O=Cc1ccccc1", "COC(=O)/C=C/c1ccccc1"

    def ions(smiles, heights):
        found = {"+": {}, "-": {}}
        for ion in family(smiles):
            if ion["ion"] in heights:
                found[ion["polarity"]][ion["mz"]] = heights[ion["ion"]]
        return found

    peaks = [{"rt": 1.35, "uv": 30., "uv_210": 60., "uv_max": 248., "ions": ions(aldehyde, {"[M+H]+": 6e4})},
             {"rt": 2.0, "uv": 120., "uv_210": 300., "uv_max": 277., "ions": ions(cinnamate, {"[M+H]+": 4e5})},
             {"rt": 3.5, "uv": 25., "uv_210": 40., "uv_max": 230., "ions": {"+": {276.3: 3e5}}}]
    crude = made_up_result_set.write(tmp_path, "crude 30 min", peaks, gradient_back_min=5.2)
    session = Session(tmp_path / "made-up.rnmr")
    try:
        session.controller.import_scheme(text=f"{aldehyde}>>{cinnamate}")
        for smiles, name in ((aldehyde, "Benzaldehyde"), (cinnamate, "Methyl cinnamate")):
            session.controller.add_structure(smiles, name)
        session.controller.import_path(crude)
        session._changed("spectra", "structures")
        assert report_document.collect(session)["lc"] == []   # the short report and the strip do not read it
        report = report_document.collect(session, full=True)
        table = lc_table.integration_table(session, LCMS_ID)
        assert [row["apex"] for row in report["lc"][0]["rows"]] == [row["apex"] for row in table["rows"]]
        product = next(item for item in report["compounds"] if item["name"] == "Methyl cinnamate")
        assert product["lc_share"]["share"] == pytest.approx(lc_table.area_shares(table)[product["id"]])
        text = report_document.html(report).replace("&#x27;", "'")
        assert "LC-MS: " in text and "Methyl cinnamate" in text and "the app's integration" in text
        assigned = session.assign(LCMS_ID, {"minutes": 3.5, "mz": 276.3}, product["id"], [])   # the chemist assigns a peak
        text = report_document.html(report_document.collect(session, full=True)).replace("&#x27;", "'")
        assert "Methyl cinnamate (assigned by you)" in text
        session.unassign(assigned)
    finally:
        session.close()


def test_look_alikes_are_one_block_per_shared_signal_set_and_proposals_with_no_evidence_one_line(app):
    """Look-alikes grouped: a block per set of shared signals, with the members small and what
    would tell them apart, and the consultation's proposals nothing speaks for as a line of names."""
    report = synthetic_report(compounds=9, full=False)
    drawn = [item["id"] for item in report["scheme"]["right"] if item["name"].startswith("A side product")]
    grouped, idle = drawn[0:3], drawn[3:5]
    report["lookalikes"] = {"groups": [{"ids": grouped + ["not drawn"], "shared": "their ¹⁹F signal: −165.07 ppm", "split": "HSQC is predicted to help.",
                                        "names": {**{key: key for key in grouped}, "not drawn": "Product 1"}},
                                       {"ids": [drawn[5]], "shared": "their ¹H signals with other listed compounds", "split": "", "names": {}}],
                            "no_evidence": idle}
    names = {item["id"]: item["name"] for item in report["scheme"]["right"]}
    text = report_document.html(report, width=report_document.page_width())
    words = " ".join(QTextDocument_text(text).split())
    assert "3 compounds share their ¹⁹F signal: −165.07 ppm, as does Product 1" in words and "HSQC is predicted to help." in words
    assert f"Considered, no evidence (2): {names[idle[0]]}, {names[idle[1]]}." in words
    assert words.count(names[grouped[0]]) == 1   # in its block, not also in the scheme's grid
    assert names[drawn[5]] in words and "1 compound shares" not in words   # one alone keeps its place in the scheme
    plain = dict(report, lookalikes={})
    assert report_document.document(report, text).pageCount() <= report_document.document(
        plain, report_document.html(plain, width=report_document.page_width())).pageCount()   # folding never adds a page


def QTextDocument_text(html):
    from PySide6.QtGui import QTextDocument
    document = QTextDocument()
    document.setHtml(html)
    return document.toPlainText()


def test_after_an_analysis_from_lc_ms_only_the_scheme_shows_uv_shares_and_no_ratios(app, tmp_path):
    from made_up_samples import lcms_only_store
    from reactionnmr import headless
    from reactionnmr.ui.workbench.scheme_strip import FROM_LCMS
    from reactionnmr.ui.workbench.session import Session
    store, controller = lcms_only_store(tmp_path)
    assert headless.analyse(store, controller, say=lambda line: None) is None
    path = store.path
    store.close()
    session = Session(path)
    try:
        strip = strip_of(app, session, 1200)
        assert strip.note.text() == FROM_LCMS and not strip.relative.isVisible() and not strip.relative_caption.isVisible()
        oxide = next(tile for tile in strip.tiles if tile.item["name"] == "Triphenylphosphine oxide")
        assert "UV 30%" in oxide.ratio.text().replace("\u200b", "") and "not a mole ratio" in oxide.ratio.text().replace("\u200b", "")
        strip.close()
    finally:
        session.close()


def test_the_full_report_lists_what_each_distinctive_signal_was_taken_for_and_the_short_one_says_where(example, monkeypatch):
    import json
    monkeypatch.setattr(consult, "weigh", lambda store, structures, predict=None: {"kept": list(structures), "dropped": [], "checked": False, "why": ""})
    data = consult.packet(example.store)
    batches = consult.focused_batches(example.store, data)
    said = {f"Q{n}": entry["text"] for n, entry in enumerate(consult.distinctive(data), 1)}
    reply = {"signals": [{"signal": "Q1", "likely": "cannot tell: too weak", "listed": [], "structures": []}]}
    consult.suggest(example, consult.pasted_focused(json.dumps(reply), batches, said))
    report = report_document.collect(example)
    # the signal the reply spoke of, then the others asked counted in one line
    line, rest = report["explained"]
    assert line.startswith("1H multiplet") and line.endswith("→ cannot tell: too weak")
    asked = len(consult.explained_signals(example.store))
    assert asked > 1 and rest == f"{asked - 1} more signal{'' if asked == 2 else 's'} asked about: the reply said nothing of {'it' if asked == 2 else 'them'}."
    assert "in the list above" not in " ".join(report["explained"])
    short = report_document.html(report)
    assert f"asked about {asked} distinctive signals no listed compound explained; Full details gives what each was taken for." in short
    assert line not in short
    full = report_document.html(dict(report, full=True))
    assert "Distinctive signals the consultation explained" in full and line.replace(">", "&gt;") in full


def test_full_details_give_a_compounds_alternatives_beside_it(app, example):
    product = next(item["id"] for item in example.structures() if item["name"] == "N-alkyl N-tosyl amide")
    example.alternatives = lambda: {product: [{"id": "alt", "name": "triflyl enamine", "smiles": "C", "from": "consultation",
                                               "shares": ["1H 6.44"], "own": {"lcms": "", "mass": 259.0854}}]}
    report = report_document.collect(example, full=True)
    text = report_document.html(report, example.spectrum, report_document.page_width())
    assert "An alternative that shares its signals: triflyl enamine (shares 1H 6.44); its own: no LC-MS peak of its own, M 259.09." in text
    assert report_document.collect(example)["compounds"][0]["alternatives"] == []   # the short report leaves them out


def test_the_full_report_lists_the_questions_asked_about_signals_and_the_short_one_does_not(app, example):
    from reactionnmr import consult
    spectrum = consult.packet(example.store)["spectra"][0]["experiment_id"]
    chosen = [{"experiment_id": spectrum, "signal": {"ppm": 8.08}}]
    outcome = consult.pasted_signals('{"answer": "an aromatic CH ortho to a carbonyl", "signals": [{"signal": "Q1", "likely": '
                                     '"ArH ortho to C=O", "listed": [], "confirm_by": "HMBC", "structures": []}]}', chosen)
    consult.keep_signals(example.controller, outcome, "the question", chosen, "what is this?", [], "paste")
    full = report_document.html(report_document.collect(example, full=True))
    assert "Questions asked about signals" in full and "1H 8.080 ppm: what is this?" in full and "an aromatic CH ortho to a carbonyl" in full
    assert "Questions asked about signals" not in report_document.html(report_document.collect(example))


def test_full_details_lead_with_what_happened_and_the_short_report_keeps_its_line(example, monkeypatch):
    """The story (what happened in this reaction, no model) leads Full details, its cautions first and red; the
    one-page report keeps its one-line flask summary."""
    measure(example)
    story = [{"text": "The scheme check failed.", "kind": "caution", "compounds": [], "signals": []},
             {"text": "N-alkyl N-tosyl amide formed, 1.00.", "kind": "headline", "compounds": [], "signals": []},
             {"text": "5 % of the 1H signal is open.", "kind": "open", "compounds": [], "signals": []}]
    monkeypatch.setattr(example, "story", lambda wait=True: story)
    full = report_document.html(report_document.collect(example, full=True), example.spectrum, report_document.page_width())
    happened = full.index("<h3>What happened in this reaction</h3>")
    assert happened < full.index("The scheme check failed.") < full.index("<b>N-alkyl N-tosyl amide formed, 1.00.</b>")
    assert full.index("5 % of the 1H signal is open.") < full.index("<h3>In the flask</h3>")
    short = report_document.html(report_document.collect(example), example.spectrum, report_document.page_width())
    assert "What happened in this reaction" not in short and "<b>In the flask:</b>" in short


def test_a_medium_row_carries_the_word_of_the_structure_bank(tarragon):
    """Water and grease have no row of the comparison: their word is the knowns', in the report as in the bank."""
    report = report_document.collect(tarragon)
    ranked = tarragon.selected_timepoint()
    medium = {item["id"] for item in tarragon.store.list("candidate") if item.get("known_word")}
    compounds = [compound for compound in report["compounds"] if compound["id"] in medium]
    assert compounds   # the example lists water
    for compound in compounds:
        assert compound["word"] == tarragon.result(compound["id"], ranked)["word"] != "Not checked"


def test_long_chemical_names_never_wrap_mid_word_on_report_tiles(app):
    """Long chemical names get enough cell width (with slack) and chemical break hints so QTextDocument never splits a
    word mid-syllable, while ordinary names stay untouched without zero-width spaces."""
    assert "\u200b" not in report_document.breakable_name("Methyl (E)-cinnamate")
    broken = report_document.breakable_name("2-methyl-3-(4-nitrophenyl)propanal")
    assert "\u200b" in broken
    for name, smiles in (("cyclobutanecarboxylic acid", "O=C(O)C1CCC1"),
                         ("tetrahydrofuran", "C1CCOC1"),
                         ("triphenylphosphine oxide", "O=P(c1ccccc1)(c1ccccc1)c1ccccc1")):
        wide = report_document._cell_width({"smiles": smiles}, name)
        inner = wide - report_document.GAP
        for word in name.split():
            assert inner >= report_document._text_width(word, 9, True) + report_document.WORD_SLACK
