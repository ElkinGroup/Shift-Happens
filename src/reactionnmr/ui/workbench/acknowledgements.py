"""Acknowledgements: the models, data and software the app uses directly, with their citations and licenses,
opened from a small button on the start screen and from Options.

The list is ``data/acknowledgements.json`` (each reference matched to its Crossref or DataCite
record), one file, so the dialog, the report's notes and the paper agree. Each item says what it is, what the app
uses it for, its citations in ACS style (the DOI or address in each made a link) and its license in a few words; the
license texts are in the installed program's licenses folder, which the dialog links to.
"""
from __future__ import annotations

import json
import sys
from html import escape
from importlib import resources
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from ..theme import GAP, GAP_LARGE, GAP_SMALL, PAD, logo_pixmap, set_role

DIALOG_SIZE = (720, 640)
TILE = 44   # the logo's tile beside the title, in pixels (32 and up: the tile with the fine peak)
STATUS_WORDS = {"called": "Reached over the internet only when the chemist chooses it.",
                "optional": "Code present; needs a separate runtime, not reachable from the current window."}


def load() -> dict:
    """The acknowledgements as ``{"groups": [{"title", "items": [{name, use, status, licence, citations, note?}]}]}``,
    each citation ``{acs, doi or url, key}``."""
    return json.loads(resources.files("reactionnmr").joinpath("data", "acknowledgements.json").read_text(encoding="utf-8"))


def licences_folder() -> Path | None:
    """The folder with the full licence texts: beside the installed program on Windows, in its Resources on a Mac, in
    the source tree's packaging/licenses when run from a checkout; None when none is found."""
    executable = Path(sys.executable).resolve()
    places = [executable.parent / "licenses", executable.parent.parent / "Resources" / "licenses",
              Path(__file__).resolve().parents[4] / "packaging" / "licenses"]
    return next((place for place in places if place.is_dir()), None)


def citation_html(citation: dict) -> str:
    """One ACS citation, its text unchanged, with the DOI (or, without one, the address) in it made a link; appended
    as a link when the text does not contain it."""
    text = escape(citation["acs"])
    if citation.get("doi"):
        target, shown = f"https://doi.org/{citation['doi']}", escape(citation["doi"])
    elif citation.get("url"):
        target = citation["url"]
        shown = escape(target)
    else:
        return text
    link = f'<a href="{escape(target)}">{shown}</a>'
    return text.replace(shown, link, 1) if shown in text else f"{text} {link}"


def entry_html(item: dict) -> str:
    """One item as rich text: name and use, then each citation, then its licence (and how it is reached, when it is
    not inside the installer)."""
    lines = [f"<b>{escape(item['name'])}</b>: {escape(item['use'])}"]
    lines += [citation_html(citation) for citation in item.get("citations", [])]
    if item.get("note"):
        lines.append(f"<i>{escape(item['note'])}</i>")
    tail = f"License: {escape(item['licence'])}"
    if item.get("status") in STATUS_WORDS:
        tail += f" · {STATUS_WORDS[item['status']]}"
    lines.append(tail)
    return "<br>".join(lines)


class AcknowledgementsDialog(QDialog):
    """The groups of acknowledgements, one entry under another, the links live; the licences folder at the foot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Acknowledgements")
        self.resize(*DIALOG_SIZE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(PAD, PAD, PAD, PAD)
        outer.setSpacing(GAP_LARGE)
        top = QHBoxLayout()
        top.setSpacing(GAP_LARGE)
        self.tile = QLabel()   # the logo's tile, drawn for this display's pixel ratio
        self.tile.setPixmap(logo_pixmap(TILE, self.devicePixelRatioF()))
        self.tile.setFixedSize(TILE, TILE)
        top.addWidget(self.tile)
        top.addWidget(set_role(QLabel("Acknowledgements"), "pageTitle"), 1)
        outer.addLayout(top)
        intro = set_role(QLabel("The models, data and software Shift Happens uses directly. Please cite them with work that "
                                "relies on the app's results."), "muted")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, GAP, 0)
        column.setSpacing(GAP)
        self.entries = []   # the entries' labels, in order
        for group in load()["groups"]:
            column.addSpacing(GAP_SMALL)
            title = set_role(QLabel(group["title"]), "sectionTitle")
            title.setWordWrap(True)   # a long title on one line widened the whole list past the scroll bar
            column.addWidget(title)
            if group.get("note"):
                note = set_role(QLabel(group["note"]), "muted")
                note.setWordWrap(True)
                column.addWidget(note)
            for item in group["items"]:
                label = QLabel(entry_html(item))
                label.setWordWrap(True)
                label.setTextFormat(Qt.TextFormat.RichText)
                label.setOpenExternalLinks(True)
                label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
                column.addWidget(label)
                self.entries.append(label)
        column.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        folder = licences_folder()
        self.licences = set_role(QLabel(), "caption")
        self.licences.setWordWrap(True)
        if folder is not None:
            self.licences.setText(f'The full license texts are in <a href="{QUrl.fromLocalFile(str(folder)).toString()}">'
                                  f"{escape(str(folder))}</a>.")
            self.licences.linkActivated.connect(lambda link: QDesktopServices.openUrl(QUrl(link)))
        else:
            self.licences.setText("The full license texts are in the installed program's licenses folder.")
        outer.addWidget(self.licences)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def showEvent(self, event):
        """Draw the tile again once on a screen: before that the display's pixel ratio is not known."""
        self.tile.setPixmap(logo_pixmap(TILE, self.devicePixelRatioF()))
        super().showEvent(event)


def show_acknowledgements(parent=None) -> AcknowledgementsDialog:
    """Open the acknowledgements, from the start screen or from the workbench's Options menu."""
    dialog = AcknowledgementsDialog(parent)
    dialog.open()
    return dialog
