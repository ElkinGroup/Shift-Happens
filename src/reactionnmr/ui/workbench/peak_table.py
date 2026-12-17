"""The Peaks panel: the peaks of the selected spectrum, the app's and the chemist's, and "Clear all peaks".

Each row says whether the app or the chemist picked the peak, with its integral, splitting and coupling values. After
"Clear all peaks" an analysis reads only the peaks the chemist then picks, and says so. The rows are
``Session.peak_table``'s; a cleared spectrum is read by every analysis through ``screening_workflow.focus``.
``focus_settled`` is the warning, asked when Quick analysis or Full analysis is started.
"""
from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QTableView,
                               QVBoxLayout, QWidget)

from ..theme import COLORS, GAP, GAP_SMALL, set_role

COLUMNS = ("δ (ppm)", "Integral", "Multiplicity", "J (Hz)", "S/N", "Picked by")
BY = {"app": "App", "chemist": "You"}
WAITING = "Analyze to list the app's peaks. The peaks you pick are listed here as you pick them."
READING = "Reading the peaks…"
NOT_NMR = "Select an NMR spectrum to list its peaks."
ANALYZE_MINE, INCLUDE_ALL = "Analyze my peaks", "Include everything"
CHANGES = ("peak table", "peaks", "spectra", "results", "timepoints")   # the session's changes that can change the rows
CELL_PAD = 24   # px beside a cell's text: the theme's 4 px padding each side, the focus frame, and room
DISPLAY, FOREGROUND, TIP = Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ForegroundRole, Qt.ItemDataRole.ToolTipRole


def cleared_caption(count: int) -> str:
    return (f"Analyses read only your {count} picked peak{'' if count == 1 else 's'} on this spectrum. The solvent's and "
            "the standard's own lines are still recognized.")


def focus_question(cleared) -> str:
    """The warning before an analysis, for ``Session.cleared_spectra``: "Only your 3 picked peaks on 1H will be analyzed.
    Include everything instead?"."""
    if len(cleared) == 1:
        count = cleared[0]["picks"]
        return (f"Only your {count} picked peak{'' if count == 1 else 's'} on {cleared[0]['name']} will be analyzed. "
                "Include everything instead?")
    said = [f"{item['picks']} on {item['name']}" for item in cleared]
    return f"Only your picked peaks will be analyzed: {', '.join(said[:-1])} and {said[-1]}. Include everything instead?"


def focus_settled(parent, session) -> bool:
    """Whether to go on with an analysis, asked when the chemist cleared the app's peaks on a spectrum: "Analyze my
    peaks" goes on with the chemist's picks alone there, "Include everything" brings the app's peaks back (undoes the
    clear) and goes on; closing the question starts nothing."""
    cleared = session.cleared_spectra()
    if not cleared:
        return True
    box = QMessageBox(QMessageBox.Icon.Question, "Your picked peaks only", focus_question(cleared), parent=parent)
    mine = box.addButton(ANALYZE_MINE, QMessageBox.ButtonRole.AcceptRole)
    everything = box.addButton(INCLUDE_ALL, QMessageBox.ButtonRole.ActionRole)
    box.setDefaultButton(mine)
    box.exec()
    if box.clickedButton() is everything:
        for item in cleared:
            session.restore_app_peaks(item["id"])
        return True
    return box.clickedButton() is mine


def _texts(row, places) -> tuple:
    """A row's cells as shown."""
    shift = f"{row['ppm']:.3f}" if row["ppm2"] is None else f"{row['ppm']:.2f} / {row['ppm2']:.{places}f}"
    return (shift, "" if row["integral"] is None else f"{row['integral']:.3g}", row["multiplicity"] or "",
            ", ".join(f"{value:.1f}" for value in dict.fromkeys(row["couplings_hz"])),
            "" if row["snr"] is None else f"{row['snr']:.0f}", BY[row["by"]])


class _Rows(QAbstractTableModel):
    """The panel's cells, given whole (``put``). A table of widget items, filled one item at a time with its columns
    sized to their contents, measured every column again (through the theme's style, in Python) at each item: 107 rows
    held the window 7.6 s, 150 rows 15 s, 77 s in efficiency mode."""

    def __init__(self, parent):
        super().__init__(parent)
        self.cells, self.app = [], []
        self.grey = QBrush(QColor(COLORS["text_2"]))

    def put(self, cells, app) -> None:
        """Show these cells; nothing is done (the selection kept) when they are the ones shown."""
        if cells == self.cells and app == self.app:
            return
        self.beginResetModel()
        self.cells, self.app = cells, app
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.cells)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def data(self, index, role=DISPLAY):
        if role == DISPLAY:
            return self.cells[index.row()][index.column()]
        if role == FOREGROUND and self.app[index.row()]:
            return self.grey
        return None

    def headerData(self, section, orientation, role=DISPLAY):
        if orientation != Qt.Orientation.Horizontal:
            return None
        if role == DISPLAY:
            return COLUMNS[section]
        if role == TIP and section == 1:
            return "Relative area, the largest of the app's rows = 100 (1H, 19F and 31P)"
        return None


class PeakTable(QWidget):
    """The selected spectrum's peaks; a click on a row selects that peak in the spectra."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.rows = []
        self._stale = True
        self._shown = None   # (spectrum, rows read) last shown: the same again changes nothing
        layout = QVBoxLayout(self)
        layout.setContentsMargins(GAP, GAP, GAP, GAP)
        layout.setSpacing(GAP_SMALL)
        self.title = QLabel()
        layout.addWidget(self.title)
        self.model = _Rows(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)   # sized by ``_fit_columns``
        header.setStretchLastSection(True)
        self.table.clicked.connect(self._clicked)
        layout.addWidget(self.table, 1)
        self.note = set_role(QLabel(), "caption")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QHBoxLayout()
        buttons.setSpacing(GAP)
        self.clear_button = set_role(QPushButton("Clear all peaks"), "secondary")
        self.clear_button.setToolTip("Set the app's peaks of this spectrum aside: every analysis then reads only the "
                                     "peaks you pick here")
        self.clear_button.clicked.connect(self._clear)
        self.include_button = set_role(QPushButton("Include the app's peaks"), "secondary")
        self.include_button.setToolTip("Bring back the peaks the app picked on this spectrum, beside yours")
        self.include_button.clicked.connect(self._include)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.include_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        # methods, not lambdas: Qt drops a method's connection when the panel dies, while a lambda on the session's
        # signal outlived it and called into the deleted panel (a segfault in the next test that built a window)
        session.spectrum_selected.connect(self._selected)
        session.changed.connect(self._changed)

    def _clear(self):
        self.session.clear_app_peaks(self.session.selected_spectrum())

    def _include(self):
        self.session.restore_app_peaks(self.session.selected_spectrum())

    def _selected(self, _experiment_id):
        self.refresh()

    def _changed(self, kind):
        if kind in CHANGES:
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def refresh(self):
        """Show the selected spectrum's rows (``Session.peak_table``, read on a worker thread); only while shown."""
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        experiment_id = self.session.selected_spectrum()
        experiment = self.session.nmr_spectrum(experiment_id)
        if experiment is None:
            self._show(None, NOT_NMR, None)
            return
        found = self.session.peak_table(experiment_id, wait=False)
        if found is None:
            self.note.setText(READING)
            return
        self._show(found, experiment["name"], experiment["isotopes"])

    def _show(self, found, name, isotopes):
        if found is not None and self._shown is not None and self._shown[0] == name and self._shown[1] is found:
            return   # the kept read shown already: a change that leaves this spectrum's rows alone costs nothing
        self._shown = (name, found)
        self.title.setText(f"<b>{name}</b>" if found is not None else name)
        places = 1 if "13C" in (isotopes or ()) else 2   # a map's second axis: 13C to 0.1 ppm, 1H to 0.01
        self.rows = (found or {}).get("rows", [])
        cleared = bool(found and found["cleared"])
        self.model.put([_texts(row, places) for row in self.rows], [row["by"] == "app" for row in self.rows])
        self._fit_columns()
        mine = sum(row["by"] == "chemist" for row in self.rows)
        self.note.setText(cleared_caption(mine) if cleared else WAITING if found is not None and not found["listed"] else "")
        self.note.setVisible(bool(self.note.text()))
        self.clear_button.setVisible(found is not None and not cleared)   # before an analysis too: the first one reads yours alone
        self.include_button.setVisible(cleared)

    def _fit_columns(self):
        """Each column as wide as its title or its widest text, measured here: the header's own measure of the
        contents asked the theme's style about every cell, in Python, 140 ms on 107 rows at each change of the
        caption's lines."""
        header, metrics = self.table.horizontalHeader(), self.table.fontMetrics()
        for column in range(len(COLUMNS) - 1):   # the last one stretches
            texts = {cells[column] for cells in self.model.cells}
            widest = max((metrics.horizontalAdvance(text) for text in texts), default=0)
            header.resizeSection(column, max(header.sectionSizeHint(column), widest + CELL_PAD))

    def _clicked(self, index):
        row = self.rows[index.row()]
        self.session.select_peak(self.session.selected_spectrum(), {"ppm": row["ppm"], "ppm2": row["ppm2"]})
