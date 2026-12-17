"""Retake the user guide's pictures of the window (src/reactionnmr/user_guide/images) and rebuild its quick-start PDF.

The pictures are the current window at 100 %, offscreen, on the shipped example and made-up spectra only (never anyone's
data); settings, experiments and the stored key are a temporary folder's own. Run it after the window changes:

    QT_QPA_PLATFORM=offscreen QT_SCALE_FACTOR=1 python scripts/user_guide_pictures.py [name ...] [--pdf]

With names, only those pictures are retaken. --pdf alone only prints quick-start.html to quick-start.pdf with Chrome
or Edge (headless); check that it is still one page. The pictures of Windows' own prompts (SmartScreen, the installer) are not
made here.
"""
import faulthandler
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "src" / "reactionnmr" / "user_guide"
BROWSERS = (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
wanted = {name for name in sys.argv[1:] if not name.startswith("--")}


def print_pdf():
    """Print quick-start.html to quick-start.pdf from a copy whose links are plain text: a browser writes every link of
    a page opened from disk as an absolute file:// address, which named this computer's user folder in the shipped PDF."""
    browser = next((path for path in BROWSERS if Path(path).is_file()), None)
    if browser is None:
        sys.exit("No Chrome or Edge found to print the quick start")
    page = re.sub(r"<a\b[^>]*>(.*?)</a>", r"\1", (GUIDE / "quick-start.html").read_text(encoding="utf-8"), flags=re.S)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "images").mkdir()
        shutil.copy(GUIDE / "guide.css", folder)
        shutil.copy(GUIDE / "images" / "logo.svg", folder / "images")
        (folder / "quick-start.html").write_text(page, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={folder / 'profile'}",
                        f"--print-to-pdf={(GUIDE / 'quick-start.pdf').as_posix()}", (folder / "quick-start.html").as_uri()],
                       check=True, timeout=120, capture_output=True)
    print("quick-start.pdf")


def main():
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox, QTabBar

    data = Path(tempfile.mkdtemp(prefix="guide-pictures-"))
    os.environ["SHIFT_HAPPENS_COSTS"] = str(data / "costs")   # the consultation's ledger too: never this computer's spending
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(data / "settings"))

    from made_up_samples import bruker_sample

    from reactionnmr.adapters import credentials
    from reactionnmr.ui.theme import apply_theme, set_reduced_motion
    from reactionnmr.ui.workbench import experiments_menu
    from reactionnmr.ui.workbench.structure_editor import StructureEditor
    from reactionnmr.ui.workbench.timepoint_bar import TimepointChip
    from reactionnmr.ui.workbench.window import Workbench

    credentials.get_credential = lambda *arguments, **words: None     # never the stored key
    app = QApplication([])
    apply_theme(app)
    set_reduced_motion(True)
    for kind in ("information", "warning", "critical"):
        setattr(QMessageBox, kind, staticmethod(lambda parent, title, text, *rest: print("box:", text)))
    from PySide6.QtWidgets import QInputDialog
    # "Add spectra: Section" (a second sample folder): the section offered is taken, as a chemist pressing Enter would
    QInputDialog.getItem = staticmethod(lambda parent, title, label, items, current=0, *rest, **words: (items[current], True))
    experiments_menu.set_experiments_folder(data / "experiments")
    window = Workbench()
    window.resize(1280, 800)
    window.show()


    def settle(seconds=.4):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.02)


    def save(name, widget=None):
        if wanted and name not in wanted:
            return
        settle()
        (widget or window).grab().save(str(GUIDE / "images" / f"{name}.png"))
        print(name)


    def popped(menu, name):
        """A menu is a window of its own: pop it up and grab it alone."""
        menu.popup(QPoint(0, 0))
        settle()
        save(name, menu)
        menu.hide()


    def shown_then_default(box):
        """The real question, grabbed, then answered with its default button."""
        box.show()
        settle()
        save("several-samples", box)
        box.defaultButton().click()
        return 0


    faulthandler.dump_traceback_later(600, exit=True)   # a question nobody answers offscreen would otherwise wait for ever
    settle(1)
    save("start-screen")

    # First analysis: the shipped Mitsunobu coupling example (1D + 2D NMR, pre-saved Full analysis).
    window.start.open_example("mitsunobu")
    settle(8)
    save("workbench-example")
    save("bank", window.bench.bank_column)
    popped(window.bench.route.menu(), "route-menu")
    window.bench.show_panel("overview")     # on top of the stack, the spectrum under it
    settle(2)
    save("next-experiments")
    editor = StructureEditor(window.session, window)
    editor.show()
    settle(2)
    tabs = next(bar for bar in editor.findChildren(QTabBar) if any(bar.tabText(i) == "Search by name" for i in range(bar.count())))
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == "Search by name"))
    settle(1)
    field = [child for child in editor.findChildren(QLineEdit) if child.isVisible()][-1]
    field.setFocus()
    field.setText("ethyl acet")
    settle(2)
    save("structure-editor", editor)
    editor.close()
    window.bench.report.click()
    settle(6)
    save("report")
    window.bench.report.click()
    settle(1)

    # Your own data: made-up Bruker samples and a Mitsunobu reaction scheme as SMILES.
    drop = data / "drop"
    drop.mkdir()
    (drop / "mitsunobu.smi").write_text(
        "Cc1ccc(S(=O)(=O)NC(=O)C2CCC2)cc1.CC(O)CCc1ccccc1>>Cc1ccc(S(=O)(=O)N(C(C)CCc2ccccc2)C(=O)C2CCC2)cc1",
        encoding="utf-8",
    )
    window.show_start()
    settle(1)
    window.start.add_paths([drop / "mitsunobu.smi", bruker_sample(drop / "Mitsunobu crude 30 min", ("1H", "13C")),
                            bruker_sample(drop / "Mitsunobu crude 2 h")])
    settle(3)
    save("start-staged")
    window.start.name.setText("Mitsunobu coupling")
    original_exec = QMessageBox.exec
    QMessageBox.exec = shown_then_default
    window.start.open_button.click()
    QMessageBox.exec = original_exec
    settle(8)
    chip = next(chip for chip in window.bench.timepoints.findChildren(TimepointChip) if chip.isVisible())
    popped(chip.menu, "timepoint-menu")

    # Batch: the two shipped bundles listed and read by the batch engine (not analyzed: that takes minutes each).
    window.show_start()
    settle(1)
    window.start.open_batch()
    batch = window.start.batch
    batch.resize(1000, 640)
    batch.add_paths([ROOT / "examples" / "mitsunobu-crude.zip", ROOT / "examples" / "photoredox-crude.zip"])
    deadline = time.monotonic() + 60
    while batch.reading and time.monotonic() < deadline:
        settle(.2)
    save("batch", batch)
    batch.close()
    window.close()
    shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    if "--pdf" in sys.argv:
        print_pdf()
        if not wanted:
            sys.exit(0)
    main()
