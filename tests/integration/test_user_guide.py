"""The user guide shipped with the app, and the kits' START-HERE page beside it: every picture, stylesheet and page
they name is there, every link inside a page lands on a heading, and the start screen opens the guide."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
from pathlib import Path

from PySide6.QtWidgets import QApplication

from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import guide
from reactionnmr.ui.workbench.start_screen import StartScreen

FOLDER = guide.guide_path().parent
# The kits' page: packaging/windows/make_delivery.py fills it in and puts it beside a copy of FOLDER named user-guide.
START_HERE = Path(__file__).resolve().parents[2] / "packaging" / "START-HERE.html"
PAGES = (FOLDER / "index.html", FOLDER / "quick-start.html", START_HERE)
REFERENCE = re.compile(r'(?:src|href)="([^"#:]+)(?:#([^"]*))?"')


def test_every_file_a_page_names_is_there_and_every_inner_link_lands():
    missing = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        ids = set(re.findall(r'id="([^"]+)"', text))
        for target, anchor in REFERENCE.findall(text):
            file = FOLDER / (target.removeprefix("user-guide/") if page == START_HERE else target)
            if not file.is_file():
                missing.append(f"{page.name}: {target}")
        missing += [f"{page.name}: #{anchor}" for anchor in re.findall(r'href="#([^"]+)"', text) if anchor not in ids]
    assert missing == [] and (FOLDER / "quick-start.pdf").is_file()


def test_the_download_page_keeps_what_make_delivery_fills_in_and_the_guide_holds_nothing_to_fill_in():
    text = START_HERE.read_text(encoding="utf-8")
    assert "{{VERSION}}" in text and "<!--windows-->" not in text   # the kits are the only routes
    assert all(f"<!--{mark}-->" in text and f"<!--/{mark}-->" in text for mark in ("windows-kit", "macos"))
    # The guide folder goes into the wheel and the kits as it is: a template in it shipped with "{{VERSION}}" unfilled.
    assert not [page.name for page in FOLDER.glob("*.html") if "{{" in page.read_text(encoding="utf-8")]


def test_the_start_screen_links_to_the_guide(isolated_settings, monkeypatch):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    opened = []
    monkeypatch.setattr(guide, "open_guide", lambda page="index.html": opened.append(page) or True)
    screen = StartScreen()
    screen.show()
    app.processEvents()
    assert screen.area.guide_button.text().startswith("User guide") and screen.area.guide_button.isVisible()   # in the drop area
    screen.area.guide_button.click()
    assert opened == ["index.html"]
    screen.close()


def test_no_page_or_pdf_names_a_file_on_this_computer():
    """A browser printing a page opened from disk writes its links as absolute file:// addresses, which once put this
    laptop's user folder into the shipped quick-start.pdf (scripts/user_guide_pictures.py now prints without links)."""
    home = str(Path.home())
    forbidden = [re.compile(rb"file:///"), re.compile(rb"[A-Za-z]:[\/]+Users[\/]"), re.compile(rb"/(?:Users|home)/[A-Za-z0-9._-]+/"),
                 *(re.compile(re.escape(form.encode("utf-8")), re.I) for form in {home, home.replace("\\", "/")})]
    found = [f"{path.name}: {pattern.pattern!r}" for path in sorted(FOLDER.glob("*.*")) if path.suffix in (".pdf", ".html", ".css")
             for pattern in forbidden if pattern.search(path.read_bytes())]
    assert found == []
