"""What the workbench's Options menu opens and no piece shows: masses typed by hand, the residual-solvent peak of the
selected spectrum, an experiment as one file to hand on, and the report on this computer's setup.

Each function takes the window it belongs to and the session, asks, and changes things only through the session.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QRadioButton, QTextBrowser, QVBoxLayout)

from ..theme import GAP_LARGE, GUTTER, PAD, set_role


def _dialog(parent, title):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(GUTTER, GUTTER, GUTTER, PAD)
    layout.setSpacing(GAP_LARGE)
    return dialog, layout


def _buttons(dialog, layout, kinds=QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel):
    box = QDialogButtonBox(kinds)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    layout.addWidget(box)


def _sentence(layout, text, role="muted"):
    label = set_role(QLabel(text), role)
    label.setWordWrap(True)
    layout.addWidget(label)
    return label


def observed_masses(parent, session):
    """The m/z values seen for the mixture, typed by hand when there is no LC-MS run to read them from, with the
    tolerance and the ion polarity they are matched at. An LC-MS run added to a timepoint brings its own masses."""
    from_run = any(item.get("kind") == "LC-MS" for item in session.experiments())
    dialog, layout = _dialog(parent, "Observed masses")
    _sentence(layout, "Each structure says whether its ions fit a mass seen for this mixture (adducts such as [M+H]+ and "
                      "[M+Na]+, dimers, and losses such as Boc or water), and the app uses the masses when it lists what "
                      "the reaction can give. A mass supports a molecular formula, not one isomer; a missing mass does "
                      "not show absence.")
    form = QFormLayout()
    values = QLineEdit(", ".join(f"{mz:g}" for mz in session.setting("observed_mz", ())))
    values.setPlaceholderText("163.1, 185.1")
    values.setReadOnly(from_run)
    form.addRow("Observed m/z", values)
    tolerance = QDoubleSpinBox()
    tolerance.setDecimals(3)
    tolerance.setRange(.001, 1.0)
    tolerance.setSingleStep(.05)
    tolerance.setSuffix(" Da")
    tolerance.setValue(session.setting("mz_tolerance_da", .3))
    tolerance.setToolTip("About 0.3 Da for unit-resolution LC-MS, 0.005 Da for accurate mass.")
    form.addRow("Tolerance ±", tolerance)
    polarity = QComboBox()
    for label, value in (("Positive (ESI+)", "+"), ("Negative (ESI−)", "-"), ("Both, or not known", "both")):
        polarity.addItem(label, value)
    polarity.setCurrentIndex(max(0, polarity.findData(session.setting("ms_polarity", "+"))))
    polarity.setToolTip("The mode the masses were recorded in. Only that mode's ions are matched; with both, more masses "
                        "fit a compound by chance.")
    form.addRow("Ion polarity", polarity)
    layout.addLayout(form)
    _sentence(layout, "These masses come from this experiment's LC-MS run and are read from it, not typed." if from_run else
              "Type the masses here when you have no LC-MS run file. Adding a run to a timepoint reads them from the run.")
    _buttons(dialog, layout)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return
    if not from_run:
        session.set_setting("observed_mz", [float(number) for number in re.findall(r"\d+(?:\.\d+)?", values.text())])
    session.set_setting("mz_tolerance_da", tolerance.value())
    session.set_setting("ms_polarity", polarity.currentData())


def solvent_peak(parent, session):
    """Which signal of the selected 1H spectrum is the residual solvent, where the app had more than one to choose
    from: the spectrum's ppm scale is set by it."""
    spectrum = session.selected_spectrum()
    found = session.solvent_peak(spectrum) if spectrum else None
    if not found or not found["choices"]:
        QMessageBox.information(parent, "Residual-solvent peak", "The selected spectrum is referenced as its file gives it: "
                                "the app found no residual-solvent signal to choose between.")
        return
    dialog, layout = _dialog(parent, "Residual-solvent peak")
    _sentence(layout, f"Which signal is the residual solvent? It is expected near {found['expected_ppm']:.2f} ppm, and the "
                      "spectrum's ppm scale is set by the one you choose. Positions are as the file gives them."
              + (" The app chose the one ticked." if found["by"] == "app" else ""), role="")
    picks = []
    for choice in found["choices"]:
        lines = choice.get("lines")
        button = QRadioButton(f"{choice['ppm']:.3f} ppm" + (f" · {lines} line{'s' if lines != 1 else ''}" if lines else ""))
        button.setChecked(found["ppm"] is not None and abs(choice["ppm"] - found["ppm"]) < 1e-6)
        picks.append((button, choice["ppm"]))
        layout.addWidget(button)
    none = QRadioButton("None of these: keep the file's own scale")
    none.setChecked(found["ppm"] is None)
    picks.append((none, None))
    layout.addWidget(none)
    _buttons(dialog, layout)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        chosen = next((ppm for button, ppm in picks if button.isChecked()), found["ppm"])
        if chosen != found["ppm"] or found["by"] == "app":
            session.set_solvent_peak(spectrum, chosen)


class _Arrived(QObject):
    """Hands what a worker thread read to the window's thread."""
    done = Signal(object)


def diagnostics(parent, session):
    """What is installed on this computer and what the app can do with it, to read or to save for a bug report. Read
    on a worker thread while the dialog says so: it held the window 0.3-0.5 s (the credential store, the installed
    programs)."""
    from ...diagnostics import build_diagnostics
    dialog, layout = _dialog(parent, "Setup diagnostics")
    dialog.resize(720, 520)
    view = QTextBrowser()
    view.setHtml("<p>Reading what is installed…</p>")
    layout.addWidget(view)
    save = QPushButton("Save diagnostic report…")
    save.setEnabled(False)
    held = {}

    def write():
        path, _ = QFileDialog.getSaveFileName(dialog, "Save setup diagnostics", "setup-diagnostics.json", "Diagnostic report (*.json)")
        if path:
            Path(path).write_text(json.dumps(held["report"], indent=2), encoding="utf-8")
    save.clicked.connect(write)
    layout.addWidget(save)
    _buttons(dialog, layout, QDialogButtonBox.StandardButton.Close)
    arrived = _Arrived(dialog)

    def show(report):
        held["report"] = report
        view.setHtml(_diagnostics_html(report))
        save.setEnabled(True)
    arrived.done.connect(show)
    store = session.reader

    def read():
        report = build_diagnostics(store)
        try:
            arrived.done.emit(report)
        except RuntimeError:   # the dialog was closed first
            pass
    threading.Thread(target=read, name="diagnostics", daemon=True).start()
    dialog.exec()


def _diagnostics_html(report) -> str:
    parts = []
    for group in ("vendors", "dependencies", "credentials", "capabilities", "issues"):
        entries = report.get(group, [])
        if isinstance(entries, dict):
            entries = [{"id": key, **value} if isinstance(value, dict) else {"id": key, "summary": str(value)}
                       for key, value in entries.items()]
        for row in entries:
            summary = row.get("summary", "")
            if group == "vendors":
                summary = "; ".join(f"{item.get('name', '')} {item.get('version') or 'unknown version'}"
                                    for item in row.get("installations", []))
                summary += ". License: " + str(row.get("license", {}).get("state", "unknown"))
            elif group == "dependencies":
                summary = "Version " + str(row.get("version") or "unknown")
            parts.append("<p><b>" + html.escape(str(row.get("id", group))) + "</b>: " + html.escape(str(row.get("state", "")))
                         + "<br>" + html.escape(str(summary)) + "<br>" + html.escape(str(row.get("recovery", ""))) + "</p>")
    return "".join(parts)
