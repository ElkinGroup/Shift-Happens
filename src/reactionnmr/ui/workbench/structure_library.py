"""The compounds measured before: those whose shifts the chemist confirmed and kept on this computer.

Later analyses in the same NMR solvent look for such a compound at its kept shifts in place of predicted ones. The
list shows each with its drawing, solvent, how many shifts are kept and where they were measured, and lets one be
forgotten, after which the compound is compared through its prediction again.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from ..theme import BOND_SMALL, set_role
from .structure_bank import ROW_DRAWING, Elided, MoleculeView


def kept_text(entry: dict) -> str:
    """What is kept for a compound: "12 ¹³C and 8 ¹H shifts in CDCl3"."""
    counts = [f"{entry[key]} {nucleus}" for key, nucleus in (("carbons", "¹³C"), ("hydrogens", "¹H")) if entry.get(key)]
    return f"{' and '.join(counts) or 'No'} shifts in {entry.get('solvent') or 'an unnamed solvent'}"


class ReportedDialog(QDialog):
    """The NMR data reported for one compound, pasted as written (``Session.set_reported``)."""

    def __init__(self, name: str, entry: dict | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Reported data of {name}")
        self.resize(520, 320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        self.note = set_role(QLabel("Paste the NMR data reported for this compound in a paper or a database, as written. The LLM reads it "
                                    "beside the predicted shifts in the next Quick analysis or Full analysis. It is kept with this experiment, "
                                    "and on this computer for the next experiment that lists the compound."), "muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.text = QPlainTextEdit((entry or {}).get("text") or "")
        self.text.setPlaceholderText("¹H NMR (400 MHz, CDCl3) δ 7.70 (d, J = 16.0 Hz, 1H), 7.53–7.51 (m, 2H), …")
        self.text.setAccessibleName("Reported data")
        self.text.setTabChangesFocus(True)
        layout.addWidget(self.text, 1)
        self.source = QLineEdit((entry or {}).get("source") or "")
        self.source.setPlaceholderText("Where it is from: a DOI, a reference, a database (optional)")
        self.source.setAccessibleName("Source of the reported data")
        layout.addWidget(self.source)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def entry(self) -> tuple[str, str]:
        """(the data, where it is from) as typed; empty data means none is kept."""
        return self.text.toPlainText().strip(), self.source.text().strip()


class KeptCompounds(QDialog):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.rows = {}   # entry id -> the "Forget" label of its row
        self.setWindowTitle("Compounds measured before")
        self.resize(520, 440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        self.note = set_role(QLabel(), "muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self.scroll, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        session.changed.connect(self._changed)
        self.refresh()

    def _changed(self, kind):
        if kind == "results":   # keeping and forgetting announce it
            self.refresh()

    def refresh(self):
        entries = self.session.kept_compounds()
        self.note.setText(
            "Kept on this computer. In the same NMR solvent, an analysis looks for these compounds at the shifts "
            "measured for them in place of predicted ones." if entries else
            "No compound has been kept yet. Select a compound the analysis found and choose "
            "\"Confirm and keep its shifts\".")
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 6, 0)
        column.setSpacing(6)
        self.rows = {}
        for entry in entries:
            row = QFrame()
            set_role(row, "card")
            row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            line = QHBoxLayout(row)
            line.setContentsMargins(8, 4, 8, 4)
            line.setSpacing(8)
            view = MoleculeView(entry["molblock"], bond=BOND_SMALL, widest=ROW_DRAWING)
            view.setFixedWidth(ROW_DRAWING + 8)
            line.addWidget(view)
            text = QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(set_role(Elided(entry["name"] or entry["smiles"]), "cardTitle"))
            where = " · ".join(part for part in (kept_text(entry), entry["from_analysis"], entry["stored_at"][:10]) if part)
            text.addWidget(set_role(Elided(where), "caption"))
            line.addLayout(text, 1)
            forget = QLabel('<a href="forget">Forget</a>')
            forget.setToolTip("Remove its kept shifts from this computer; it is compared through its prediction again.")
            forget.linkActivated.connect(lambda _, entry_id=entry["id"]: self.session.forget_shifts(entry_id))
            line.addWidget(forget)
            column.addWidget(row)
            self.rows[entry["id"]] = forget
        column.addStretch()
        old = self.scroll.takeWidget()   # a "Forget" link may be handling the click that led here
        if old is not None:
            old.hide()
            old.setParent(None)
            old.deleteLater()
        self.scroll.setWidget(body)
