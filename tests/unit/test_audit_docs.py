"""What the repository says and ships outside the app's code: the one-line Windows installer, the kit's pages and
the texts a chemist reads."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pytest

from reactionnmr import ai_services
from reactionnmr.adapters import chromatography, scheme_files
from reactionnmr.models import BridgeError

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "src" / "reactionnmr" / "user_guide"
FORMATS = REPO / "docs" / "file-formats.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
def test_the_one_line_windows_installer_runs_the_kit_script_where_scripts_are_not_allowed(tmp_path):
    """When Windows refuses to start the installer window, the one-liner runs kit\\install.ps1 itself. A computer's
    default execution policy refuses script files, so the script is started as Setup.cs starts it, with its own
    policy; called in place it stopped with "running scripts is disabled on this system"."""
    release = tmp_path / "release"
    release.mkdir()
    kit = release / "ShiftHappens-windows-kit.zip"
    with zipfile.ZipFile(kit, "w") as archive:
        archive.writestr("Install Shift Happens.exe", b"not a program")       # Windows refuses to start it
        archive.writestr("kit/install.ps1", "Set-Content -LiteralPath $env:INSTALL_MARKER -Value ran\r\n")
    (release / "SHA256SUMS.txt").write_text(f"{hashlib.sha256(kit.read_bytes()).hexdigest()}  {kit.name}\n")
    marker = tmp_path / "ran.txt"
    environment = dict(os.environ, LOCALAPPDATA=str(tmp_path / "local"), INSTALL_MARKER=str(marker),
                       SHIFT_HAPPENS_RELEASE_BASE=release.as_uri())
    script = REPO / "packaging" / "windows" / "install-windows.ps1"
    powershell = Path(os.environ["SystemRoot"]) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    # As "irm ... | iex" runs it: the text, not a script file, in a session whose policy is the default one.
    result = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Restricted",
                             "-Command", f"Get-Content -Raw -LiteralPath '{script}' | Invoke-Expression"],
                            env=environment, capture_output=True, text=True, timeout=120)
    assert marker.is_file(), result.stdout + result.stderr
    assert "running PowerShell installer directly" in result.stdout


def test_the_acknowledgements_name_every_model_a_part_of_the_app_asks():
    """Quick analysis, the chat and picture reading ask another model than the Full analysis; both are credited."""
    listed = json.loads(_text(REPO / "src/reactionnmr/data/acknowledgements.json"))
    models = next(group for group in listed["groups"] if group["title"] == "Language model")["items"]
    notes = " ".join(item.get("note", "") for item in models)
    assert len({model for _, model in ai_services.ROLES.values()}) == 2
    assert all(f"Model identifier {model}." in notes for _, model in ai_services.ROLES.values())


def test_the_guide_opens_an_example_with_a_button_the_start_screen_has():
    start_screen = _text(REPO / "src/reactionnmr/ui/workbench/start_screen.py")
    buttons = set(re.findall(r'QPushButton\("([^"]*example[^"]*)"\)', start_screen))
    assert len(buttons) == 2
    for page in ("index.html", "quick-start.html"):
        named = set(re.findall(r'<span class="ui">([^<]*example[^<]*)</span>', _text(GUIDE / page)))
        assert named and named <= buttons, (page, named - buttons)


def test_the_windows_steps_give_the_download_the_installer_counts():
    """install.ps1 plans its progress from the sizes of what it fetches; the pages give their sum."""
    sizes = dict(re.findall(r"(\w+) = (\d+e\d+)", re.search(r"\$Sizes = @\{(.*?)\}",
                                                             _text(REPO / "packaging/windows/kit/install.ps1")).group(1)))
    fetched = sum(float(size) for part, size in sizes.items() if part != "nmrnetZenodo")   # NMRNet's other source
    words = f"{fetched / 1e9:.1f} GB"
    guide = _text(GUIDE / "index.html")
    windows = (guide[guide.index('<section id="windows">'):guide.index('<section id="mac">')],
               _text(GUIDE / "quick-start.html").split("Install on a Mac")[0],
               _text(REPO / "README.md"), _text(REPO / "packaging" / "START-HERE.html").split("<!--macos-->")[0])
    assert words == "1.3 GB" and all(words in page for page in windows)
    downloads = [size for page in windows for size in re.findall(r"(\d\.\d GB) (?:of )?download", page)]
    assert downloads and set(downloads) == {words}


def test_the_pages_that_say_what_an_analysis_costs_say_the_same():
    ranges = set()
    for page in (REPO / "README.md", REPO / "docs" / "llm.md", GUIDE / "index.html", GUIDE / "quick-start.html"):
        assert "40 cents" in _text(page), page.name                                    # a Quick analysis
        ranges |= set(re.findall(r"\$(\d+)(?:–| to )\$?(\d+)", _text(page)))            # a Full analysis
    assert ranges == {("5", "6")}


def test_the_formats_page_lists_the_scheme_files_the_app_reads_and_what_it_does_with_the_others(tmp_path):
    formats = _text(FORMATS)
    assert all(f"`{suffix}`" in formats for suffix in scheme_files.STRUCTURE_SUFFIXES)
    assert "PDF and Office files are not read" in formats and {".pdf", ".docx", ".pptx"} <= scheme_files.PICTURE_SUFFIXES
    for name in ("scheme.pdf", "scheme.docx"):
        (tmp_path / name).write_bytes(b"")
        with pytest.raises(BridgeError, match="structures are not read from those"):
            scheme_files.read_scheme(tmp_path / name)


def test_the_pages_say_what_the_app_says_of_a_masshunter_folder(tmp_path):
    (tmp_path / "run.D" / "AcqData").mkdir(parents=True)
    with pytest.raises(BridgeError, match=r"Export it as \.mzML"):
        chromatography.read_chromatography(tmp_path / "run.D")
    for page in (FORMATS, GUIDE / "index.html"):
        assert re.search(r"MassHunter\s+`?\.D`? folder is not read: export the run as `?\.mzML`?", _text(page)), page.name


def test_the_inventory_names_every_license_text_a_kit_carries_and_the_bridge_as_compiled():
    inventory = _text(REPO / "packaging" / "licenses" / "INVENTORY.md")
    texts = ["LICENSE.txt", *(path.name for path in (REPO / "packaging" / "licenses").glob("*") if path.name != "INVENTORY.md")]
    assert [name for name in texts if Path(name).stem not in inventory] == []
    for group in ("java8", "java17"):   # the classes the kits carry, so that an install compiles nothing
        assert list((REPO / "scripts" / "bridge" / group).glob("*.class")) and f"`bridge/{group}/`" in inventory


def test_the_terpene_bundle_credits_the_dataset_as_the_table_made_from_it_does():
    table = json.loads(_text(REPO / "tests" / "fixtures" / "terpene_mixtures.json"))["cases"][0]["source"]
    with zipfile.ZipFile(REPO / "tests" / "fixtures" / "examples" / "terpene-mixture.zip") as bundle:
        note = " ".join(bundle.read("terpene-mixture/SOURCE.txt").decode("utf-8").split())
    credit = ("Chaux", "Piersanti", "Shintu", "Yemloul", "10.5281/zenodo.4897295", "CC BY 4.0",
              "Cherni et al., Faraday Discuss. 2019, 218, 459")
    assert all(part in table for part in credit) and all(part in note for part in credit)
