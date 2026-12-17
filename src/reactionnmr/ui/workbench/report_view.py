"""The report page of the workbench: the experiment's report as pages, with Save as PDF, Print and the data exports.

The report is short, the scheme of the ticked structures on one page; "Full details" adds the pages behind it.

``ReportView(session)`` shows what ``report_document`` lays out and redraws when the session says something
changed. The pages are drawn off the window's thread. No printer is asked for until Print is clicked: on a computer
whose default printer is a network printer out of reach, Windows takes about a minute to answer, so that question
is asked on a worker thread too.
"""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout,
                               QWidget)

from ... import result_scheme
from ..theme import GAP_LARGE, Elided, set_role
from . import report_document
from .nmr_icons import line_icon

WIDEST_PAGE = 1200   # pixels a page is drawn at most, however wide the window
def _tell(signal, *values):
    """Emit from a worker thread; a page closed while its worker ran has nobody left to tell."""
    try:
        signal.emit(*values)
    except RuntimeError:
        pass


REDRAWS = ("timepoints", "structures", "shown structures", "results", "assignments", "settings", "next steps",
           "composition", "story")   # kinds of change the report shows ("shown structures": a tick in the bank)


class ReportView(QWidget):
    _laid_out = Signal(int, object, str)   # request number, the collected report, its HTML
    _printer_ready = Signal(object)
    _exported = Signal(str)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session, self.report, self.document = session, None, None
        self._grouped = False   # the last report collected has look-alike groups
        self._partial = False   # the last report collected waits for the flask the session is reading
        self._request, self._shown, self._stale, self._drawn_width = 0, 0, True, 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = set_role(QWidget(), "header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 8, 16, 8)
        self.save_pdf_button = set_role(QPushButton("Save as PDF…"), "primary")
        self.print_button = QPushButton("Print…")
        self.chemdraw_button = QPushButton("Export to ChemDraw…")
        self.chemdraw_button.setIcon(line_icon("structure", "ink"))   # the colour of a button's words
        self.chemdraw_button.setIconSize(QSize(18, 18))
        self.chemdraw_button.setToolTip("The reaction scheme as an editable ChemDraw file: the starting materials, the arrow with the "
                                        "conditions, then each structure ticked in the Structures panel with its word and amount")
        self.export_button = QPushButton("Export data…")
        self.export_button.setToolTip("The compounds, results and spectra as csv, json, sdf and npz files, for other programs")
        self.html_button = QPushButton("HTML…")
        self.html_button.setIcon(line_icon("browser", "ink"))
        self.html_button.setIconSize(QSize(16, 16))
        self.html_button.setToolTip("One self-contained offline HTML file to open in any browser with interactive spectra and structures")
        self.copy_button = QPushButton()    # its picture alone: with a sixth word the bar needed 913 px of a 900 px window
        self.copy_button.setAccessibleName("Copy the report as a picture")
        self.copy_button.setIcon(line_icon("copy", "ink"))
        self.copy_button.setIconSize(QSize(16, 16))
        self.copy_button.setToolTip("Copy the report slide (reaction scheme and results) to the clipboard as a high-resolution image")
        for button, call in ((self.save_pdf_button, self.save_pdf), (self.print_button, self.print_report),
                             (self.chemdraw_button, self.save_chemdraw), (self.export_button, self.export_data),
                             (self.html_button, self.save_html), (self.copy_button, self.copy_figure)):
            button.clicked.connect(call)
            row.addWidget(button)
            if button is self.print_button:   # the page on paper, then the files for other programs
                row.addSpacing(GAP_LARGE)
        self.full = QCheckBox("Full details")
        self.full.setToolTip("Add the results table, a page for each structure with its shifts and spectrum regions, "
                             "what is not explained and what to run next")
        self.full.toggled.connect(lambda _: self.refresh())
        row.addWidget(self.full)
        self.status = set_role(Elided(""), "muted")   # a long path is cut, and never pushes a button out of the bar
        row.addWidget(self.status, 1)
        layout.addWidget(bar)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.sheet = set_role(QWidget(), "panel")
        self.pages = QVBoxLayout(self.sheet)
        self.pages.setContentsMargins(24, 20, 24, 20)
        self.pages.setSpacing(16)
        self.pages.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.sheet)
        layout.addWidget(self.scroll, 1)
        self._resized = QTimer(self, singleShot=True, interval=150)
        self._resized.timeout.connect(self.draw_pages)
        self._refresh_soon = QTimer(self, singleShot=True, interval=0)   # an import or an analysis says "changed" several times in a row
        self._refresh_soon.timeout.connect(self.refresh)
        self._laid_out.connect(self._show)
        self._printer_ready.connect(self._print)
        self._exported.connect(self._export_done)
        session.changed.connect(self._changed)
        self._enable(False)

    # ---- building the pages -------------------------------------------------------------------------------------

    def _changed(self, kind):
        # Only Full details prints the advice, and a short report's look-alike groups say what would tell them apart
        if kind == "next steps" and not self.full.isChecked() and not self._grouped:
            return
        if kind in REDRAWS:
            self._stale = True
            if self.isVisible():
                self._refresh_soon.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resized.start()

    def _enable(self, ready):
        for button in (self.save_pdf_button, self.print_button, self.chemdraw_button, self.export_button,
                       self.html_button, self.copy_button):
            button.setEnabled(ready)

    def refresh(self):
        """Read the report from the session and lay it out again; the pictures are drawn on a worker thread."""
        self._stale = False
        self._request += 1
        request, report = self._request, report_document.collect(self.session, full=self.full.isChecked(), wait=False)
        self._grouped = bool(report["lookalikes"]["groups"])   # the advice, when it comes, is drawn under them
        self._partial = report["analyzed"] and report["flask"] is None   # the session reads the flask: a redraw follows
        self.status.setText("Drawing the report…")
        width, spectrum = report_document.page_width(), self.session.spectrum

        def work():
            try:
                text = report_document.html(report, spectrum, width)
            except Exception as error:   # a spectrum that cannot be read must not leave the page waiting for ever
                text = f"<p>The report could not be drawn: {error}</p>"
            _tell(self._laid_out, request, report, text)

        threading.Thread(target=work, name="report", daemon=True).start()

    def busy(self) -> bool:
        """Whether the page is still to change: a redraw asked for, or a report being laid out, not shown yet."""
        return (self._stale and self.isVisible() or self._refresh_soon.isActive() or self._shown != self._request
                or self._partial)

    def _show(self, request, report, text):
        if request != self._request:   # a newer report is on its way
            return
        self._shown = request
        self.report, self.document = report, report_document.document(report, text)
        self._enable(True)
        self.chemdraw_button.setEnabled(bool(report["scheme"]["left"] or report["scheme"]["right"]))
        count = self.document.pageCount()
        self.status.setText(f"{count} page{'' if count == 1 else 's'}")
        self.draw_pages(force=True)

    def draw_pages(self, force=False):
        """Draw the pages as wide as the window allows; called again when the window's width has changed."""
        if self.document is None:
            return
        # The pages are taller than the view, so the first layout brings in the vertical scroll bar, which narrows the
        # view and would lay the pages out a second time a moment later (a visible flicker): keep its width from the start.
        bar = self.scroll.verticalScrollBar()   # its own width: the theme's style sheet sets it
        bar = 0 if bar.isVisible() else bar.sizeHint().width()
        width = max(400, min(WIDEST_PAGE, self.scroll.viewport().width() - bar - 48))
        if width == self._drawn_width and not force:
            return
        self._drawn_width = width
        while self.pages.count():
            self.pages.takeAt(0).widget().deleteLater()
        ratio = max(1., self.devicePixelRatioF())
        for index in range(self.document.pageCount()):
            picture = QPixmap.fromImage(report_document.page_image(self.document, index, int(width * ratio)))
            picture.setDevicePixelRatio(ratio)
            page = QLabel()
            page.setPixmap(picture)
            page.setFixedSize(picture.deviceIndependentSize().toSize())
            page.setAccessibleName(f"Report page {index + 1}")
            self.pages.addWidget(page)

    # ---- what the buttons do ------------------------------------------------------------------------------------

    def _file_name(self, ending):
        safe = "".join(character if character.isalnum() or character in " -_()" else "_" for character in self.report["title"]).strip()
        return str(Path.home() / "Documents" / f"{safe or 'Report'}{ending}")

    def save_pdf(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save the report as PDF", self._file_name(".pdf"), "PDF (*.pdf)")
        if not path:
            return
        self.status.setText("Writing the PDF…")       # said, and the cursor busy, while it is written
        self.status.repaint()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report_document.save_pdf(self.document, path)
        except OSError as error:
            self.status.setText(f"The PDF could not be written: {error}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"Saved {path}")

    def print_report(self):
        """Ask Windows for its printers on a worker thread, then show the print dialog."""
        self.print_button.setEnabled(False)
        self.status.setText("Asking the computer for its printers… (a network printer out of reach can take a minute)")

        def work():
            from PySide6.QtPrintSupport import QPrinter
            printer = QPrinter(QPrinter.PrinterMode.HighResolution)
            printer.setPageLayout(self.document.property("layout"))
            _tell(self._printer_ready, printer)

        threading.Thread(target=work, name="printer", daemon=True).start()

    def _print(self, printer):
        from PySide6.QtPrintSupport import QPrintDialog
        self.print_button.setEnabled(True)
        dialog = QPrintDialog(printer, self)
        dialog.setWindowTitle("Print the report")
        if dialog.exec() != QPrintDialog.DialogCode.Accepted:
            self.status.setText("")
            return
        if printer.pageLayout().orientation() != self.document.property("layout").orientation():
            printer.setPageOrientation(self.document.property("layout").orientation())   # the pages are laid out for it
        report_document.paint(self.document, printer)
        self.status.setText(f"Sent to {printer.printerName() or 'the printer'}")

    def save_chemdraw(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export the scheme to ChemDraw", self._file_name(" scheme.cdxml"), "ChemDraw file (*.cdxml)")
        if not path:
            return
        try:
            Path(path).write_text(result_scheme.cdxml(self.report["scheme"]), encoding="utf-8")
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        count = len(self.report["scheme"]["right"])
        self.status.setText(f"Saved {path}: " + (f"the scheme with {count} ticked structure{'' if count == 1 else 's'} after the arrow"
                                                 if count else "the reactants and the arrow; no structure is ticked in the Structures panel"))

    def _export_done(self, text):
        self.export_button.setEnabled(True)
        self.html_button.setEnabled(True)
        self.status.setText(text)

    def copy_figure(self):
        """Copy page 1 of the report to the clipboard at high resolution for slides or Slack."""
        if self.document is None or self.document.pageCount() == 0:
            return None
        image = report_document.page_image(self.document, 0, 1920)
        QApplication.clipboard().setImage(image)
        self.status.setText("Copied report image to clipboard")
        return image

    def save_html(self):
        """Write a single-file offline interactive HTML viewing copy on a worker thread."""
        path, _ = QFileDialog.getSaveFileName(self, "Export interactive HTML", self._file_name(" viewing copy.html"),
                                              "Interactive HTML (*.html)")
        if not path:
            return
        self.html_button.setEnabled(False)
        self.status.setText("Writing interactive HTML…")
        folder = self.session.path

        def work():
            from ...html_export import export_html
            try:
                export_html(folder, Path(path))
                _tell(self._exported, f"Interactive HTML saved to {path}")
            except Exception as error:   # said, whatever it is: the button is enabled again only by this
                _tell(self._exported, f"The interactive HTML could not be written: {error}")

        threading.Thread(target=work, daemon=True).start()

    def export_data(self):
        """Write the csv, json, sdf and npz files of the experiment into a folder the chemist picks."""
        folder = QFileDialog.getExistingDirectory(self, "Export the data to a folder", str(Path.home() / "Documents"))
        if not folder:
            return
        self.export_button.setEnabled(False)
        self.status.setText("Writing the data files…")
        store = self.session.store

        def work():
            from ...exports import export_data
            try:
                export_data(store, Path(folder))
                _tell(self._exported, f"Data files saved in {folder}")
            except (OSError, ValueError, RuntimeError) as error:
                _tell(self._exported, f"The data could not be written: {error}")

        threading.Thread(target=work, name="export", daemon=True).start()
