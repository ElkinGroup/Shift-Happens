"""The acknowledgements: every item of the data file listed under its group, citations unchanged with their DOI or
address a live link, the licences folder linked; opened from a quiet button on the start screen."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
from html import unescape

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr.ui import theme
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import acknowledgements
from reactionnmr.ui.workbench.acknowledgements import AcknowledgementsDialog, citation_html, licences_folder, load
from reactionnmr.ui.workbench.start_screen import StartScreen
from reactionnmr.ui.workbench.window import clipped_text


def plain(html):
    return unescape(re.sub(r"<[^>]+>", "", html))


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    apply_theme(application)
    theme.set_reduced_motion(True)
    yield application
    theme.set_reduced_motion(False)


def test_every_item_is_listed_under_its_group_with_its_citations_and_licence(app):
    dialog = AcknowledgementsDialog()
    dialog.show()
    app.processEvents()
    groups = load()["groups"]
    items = [item for group in groups for item in group["items"]]
    titles = {label.text() for label in dialog.findChildren(QLabel)}
    assert all(group["title"] in titles for group in groups) and len(dialog.entries) == len(items)
    assert all(group["note"] in titles for group in groups if group.get("note"))   # e.g. where other licences are
    assert not dialog.tile.pixmap().isNull() and dialog.tile.width() == 44         # the logo's tile beside the title
    for label, item in zip(dialog.entries, items):
        shown = plain(label.text())
        assert shown.startswith(item["name"]) and f"License: {item['licence']}" in shown
        for citation in item["citations"]:
            assert citation["acs"] in shown                                   # the checked text, not reworded
            target = f"https://doi.org/{citation['doi']}" if citation.get("doi") else citation["url"]
            assert f'href="{target}"' in label.text().replace("&amp;", "&")
    fable = next(plain(label.text()) for label, item in zip(dialog.entries, items) if item["status"] == "called")
    assert "only when the chemist chooses it" in fable
    assert clipped_text(dialog) == []
    dialog.close()


def test_a_doi_is_linked_where_the_citation_names_it_and_appended_where_it_does_not():
    assert citation_html({"acs": "A. B. 2020. DOI: 10.1/x.", "doi": "10.1/x"}) == 'A. B. 2020. DOI: <a href="https://doi.org/10.1/x">10.1/x</a>.'
    assert citation_html({"acs": "A. B. 2020.", "doi": "10.1/x"}) == 'A. B. 2020. <a href="https://doi.org/10.1/x">10.1/x</a>'
    assert citation_html({"acs": "A & B."}) == "A &amp; B."


def test_the_licences_folder_of_a_checkout_is_found_and_linked(app):
    folder = licences_folder()
    assert folder is not None and (folder / "LGPL-3.0.txt").is_file()
    dialog = AcknowledgementsDialog()
    assert folder.name in dialog.licences.text() and "file:" in dialog.licences.text()
    dialog.close()


def test_a_quiet_button_on_the_start_screen_s_version_line_opens_them(app, isolated_settings, monkeypatch):
    screen = StartScreen()
    screen.resize(1200, 760)
    screen.show()
    app.processEvents()
    opened = []
    monkeypatch.setattr(acknowledgements, "show_acknowledgements", lambda parent: opened.append(parent))
    assert screen.thanks_button.property("role") == "text" and screen.thanks_button.isVisible()
    assert screen.thanks_button.y() > screen.batch_button.y()                                    # at the sidebar's foot
    assert isinstance(screen.title, theme.Lockup) and screen.title.accessibleName() == "Shift Happens"   # the logo heads the page
    screen.thanks_button.click()
    assert opened == [screen] and clipped_text(screen.thanks_button.parentWidget()) == []
    screen.close()
