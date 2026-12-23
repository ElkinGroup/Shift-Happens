"""The macOS kit and its install.sh, checked without a Mac: the kit's contents (the installer app's bundle, its
Info.plist and the Unix modes in the zip), the apps' executable (launcher.sh, with stand-ins for osascript and open:
a window that reports, one that never does, one that fails, Cancel), the script's refusals (with uname, sw_vers, id and df stubbed on PATH) and,
in the script's test mode with stand-ins for curl, uv, micromamba and Python, a whole install, repair and uninstall on
each route (Apple silicon, Intel), the progress file the window reads, resumed downloads, the lock, Cancel, and the
app's staged update and switch. window.js itself runs only on a Mac: here only its syntax is checked, by node when
there is one."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "packaging" / "macos" / "install.sh"
LAUNCHER = REPO / "packaging" / "macos" / "launcher.sh"
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
BASH = (str(GIT_BASH) if GIT_BASH.is_file() else None) if sys.platform == "win32" else shutil.which("bash")
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash on this computer")
PROGRAM = Path("home/Library/Application Support/Shift Happens/program")
APP = Path("home/Applications/Shift Happens.app")
UNINSTALLER = Path("home/Applications/Uninstall Shift Happens.app")
needs_pgrep = pytest.mark.skipif(shutil.which("pgrep") is None, reason="no pgrep here (Git Bash has none)")
needs_links = pytest.mark.skipif(sys.platform == "win32", reason="Git Bash's ln -s copies instead of linking")
KIT_JSON = {"version": "9.9.9", "python": "3.13.1", "packages": {"macos-arm64": "a"}, "models": {"csp5": "b"}}

STUBS = {
    "id": 'echo "${FAKE_UID:-501}"',
    "uname": 'case "$1" in -s) echo "${FAKE_SYSTEM:-Darwin}" ;; -m) echo "${FAKE_MACHINE:-arm64}" ;; *) echo fake ;; esac',
    "sw_vers": 'echo "${FAKE_MACOS:-15.1}"',
    "sysctl": "exit 1",
    "df": "echo header; echo 'disk 999999999 1 99999999 1% /'",
    "curl": 'source=$FAKE_UV; while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; case "$1" in *micromamba*) source=$FAKE_MM ;; esac;'
            ' shift; done; cat "$source" >"$out"',
    "codesign": 'echo "$*" >>"$HOME/../codesign.calls"',
}
# The environment's Python, as uv's venv or micromamba makes it: -c succeeds (importing reactionnmr fails with
# FAKE_IMPORT_FAILS); a setup script notes its start, takes a
# second, fails if it is FAKE_SETUP_FAILS, else writes its manifest and notes its end.
FAKE_PYTHON = ("printf '%s\\n' '#!/bin/bash' "
               "'[ \"$2\" = -c ] && { case \"$3\" in *reactionnmr*) [ -z \"${FAKE_IMPORT_FAILS:-}\" ] || exit 1 ;; esac; exit 0; }' "
               "'name=$(basename \"$2\" .py); mkdir -p \"$4\"; echo \"start $name\" >>\"$4/../setup-runs\"' "
               "'sleep ${FAKE_SETUP_SLEEP:-1}; [ \"$name\" = \"${FAKE_SETUP_FAILS:-}\" ] && { echo \"$name: no connection\" >&2; exit 1; }' "
               "'echo \"{}\" >\"$4/${name#setup_}.json\"; echo \"end $name\" >>\"$4/../setup-runs\"'")
# uv's stand-in: records what it was asked and makes a "python" that writes the manifest a setup script would.
FAKE_UV = r"""#!/bin/bash
echo "$*" >>"$UV_CACHE_DIR.calls"
case "$1 $2" in
  "--version ") echo "uv 0.13.7 (fake)" ;;
  "python install") dir="$UV_PYTHON_INSTALL_DIR/cpython-3.13.1-test"
                    [ -d "$dir" ] && { echo "Python 3.13.1 is already installed"; exit 0; }    # as uv does
                    mkdir -p "$dir/bin" "$dir/lib"
                    echo stand-in >"$dir/lib/libpython3.13.dylib"
                    printf '%s\n' '#!/bin/bash' 'starts="$UV_PYTHON_INSTALL_DIR/../python-starts"; echo x >>"$starts"' \
                      '[ $(( $(wc -l <"$starts") )) -gt "${FAKE_PYTHON_DIES:-0}" ] || kill -9 $$' >"$dir/bin/python3.13"
                    chmod 755 "$dir/bin/python3.13" ;;
  "python find") py=$(ls "$UV_PYTHON_INSTALL_DIR"/cpython-*/bin/python3.13 2>/dev/null) && "$py" -c "" && echo "$py" ;;
  venv*) for last; do :; done; rm -rf "$last"; mkdir -p "$last/bin"
         PYTHON_STUB >"$last/bin/python"
         chmod 755 "$last/bin/python" ;;
esac
""".replace("PYTHON_STUB", FAKE_PYTHON)
# micromamba's stand-in: records what it was asked; "create --prefix P" makes P/bin/python.
FAKE_MM = r"""#!/bin/bash
echo "$*" >>"$MAMBA_ROOT_PREFIX.calls"
case "$1" in
  --version) echo "0.0.0" ;;
  create) while [ $# -gt 0 ]; do [ "$1" = --prefix ] && prefix=$2; shift; done; mkdir -p "$prefix/bin"
          PYTHON_STUB >"$prefix/bin/python"; chmod 755 "$prefix/bin/python" ;;
esac
""".replace("PYTHON_STUB", FAKE_PYTHON)


def run(folder: Path, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
    """install.sh from folder/kit with HOME=folder/home and the stubs first on PATH (paths given in bash's own form).
    Git Bash keeps shasum in /usr/bin/core_perl, which its non-login shell leaves off PATH."""
    wrapper = ('export HOME="$PWD/home" PATH="$PWD/stubs:$PATH:/usr/bin/core_perl" FAKE_UV="$PWD/uv.tar.gz" '
               'FAKE_MM="$PWD/micromamba"; '
               'exec bash kit/install.sh "$@"')
    return subprocess.run([BASH, "-c", wrapper, "install.sh", *arguments], cwd=folder, capture_output=True, text=True,
                          env={**os.environ, **environment}, timeout=120)


@pytest.fixture
def folder(tmp_path):
    """A kit with stand-in contents, the stubs, and a uv archive with the uv stand-in."""
    kit = tmp_path / "kit"
    kit.mkdir()
    shutil.copyfile(INSTALL, kit / "install.sh")
    shutil.copyfile(LAUNCHER, kit / "launcher.sh")
    for name in ("requirements-macos-arm64.txt", "requirements-macos-x86_64.txt", "environment-macos-x86_64.txt",
                 "reactionnmr_bridge-9.9.9-py3-none-any.whl", "rainbow_api-1.5.5-py3-none-any.whl", "setup_csp5.py",
                 "setup_nmrnet.py", "setup_shiftdb.py", "ShiftdbBridge.java", "ShiftHappens.icns", "window.js"):
        (kit / name).write_bytes(f"stand-in {name}\n".encode())
    (kit / "licenses").mkdir()
    (kit / "licenses" / "GPL-3.0.txt").write_text("stand-in licence\n", encoding="utf-8")
    (kit / "update-token").write_text("stand-in token\n")
    (kit / "kit.json").write_text(json.dumps(KIT_JSON))
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in STUBS.items():
        (stubs / name).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8", newline="\n")
        (stubs / name).chmod(0o755)
    (tmp_path / "home").mkdir()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        data = FAKE_UV.encode()
        info = tarfile.TarInfo("uv-fake/uv")
        info.size, info.mode = len(data), 0o755
        archive.addfile(info, io.BytesIO(data))
    (tmp_path / "uv.tar.gz").write_bytes(packed.getvalue())
    (tmp_path / "micromamba").write_text(FAKE_MM, encoding="utf-8", newline="\n")
    return tmp_path


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def in_test_mode(folder: Path, **more: str) -> dict:
    """The environment of install.sh's test mode on the Apple-silicon route, with no waits between tries."""
    return {"SHIFT_HAPPENS_INSTALL_TEST": "1", "FAKE_SYSTEM": "Linux", "FAKE_MACHINE": "x86_64",
            "SHIFT_HAPPENS_RETRY_WAIT": "0",
            "SHIFT_HAPPENS_UV_SHA256": hashlib.sha256((folder / "uv.tar.gz").read_bytes()).hexdigest(), **more}


def test_kit_holds_the_installer_and_its_files(tmp_path):
    sys.path.insert(0, str(REPO / "packaging" / "macos"))
    try:
        from make_kit import make_kit
        from make_delivery import guide_files
    finally:
        sys.path.pop(0)
    token = "github_pat_" + "A1b2C3d4" * 10                         # made up, written in parts: no file holds one
    (tmp_path / "token.txt").write_text(token)
    kit = make_kit(tmp_path / "out", tmp_path / "token.txt")
    version = kit.name.removeprefix("ShiftHappens-").removesuffix("-macos-kit.zip")
    top = f"ShiftHappens-{version}-macos-kit/"
    contents = "installer/Install Shift Happens.app/Contents/"
    resources = contents + "Resources/"
    with zipfile.ZipFile(kit) as archive:
        members = {info.filename: info for info in archive.infolist()}
        files = {name.removeprefix(top) for name in members if not name.endswith("/")}
        assert files == {"START-HERE.html", *guide_files(REPO), contents + "Info.plist",
                         contents + "MacOS/Install Shift Happens", *(resources + name for name in (
            "install.sh", "window.js", "launcher.sh", "kit.json", "requirements-macos-arm64.txt",
            "requirements-macos-x86_64.txt",
            "environment-macos-x86_64.txt", f"reactionnmr_bridge-{version}-py3-none-any.whl",
            "rainbow_api-1.5.5-py3-none-any.whl", "setup_csp5.py", "setup_nmrnet.py", "setup_shiftdb.py",
            "ShiftdbBridge.java", "ShiftHappens.icns", "update-token", "licenses/LICENSE.txt",
            *(f"licenses/{path.name}" for path in (REPO / "packaging" / "licenses").glob("*")),
            "bridge/java17/ShiftdbBridge.class", "bridge/java17/ShiftdbBridge$Match.class"))}
        # Unix modes the Archive Utility applies: the app's script and install.sh executable, every folder listed.
        assert all(info.create_system == 3 for info in members.values())
        modes = {name.removeprefix(top): info.external_attr >> 16 for name, info in members.items() if not info.is_dir()}
        assert modes.pop(contents + "MacOS/Install Shift Happens") == 0o100755
        assert modes.pop(resources + "install.sh") == 0o100755
        assert set(modes.values()) == {0o100644}
        folders = {name.removeprefix(top).rstrip("/") for name, info in members.items() if info.is_dir()}
        assert {info.external_attr >> 16 for info in members.values() if info.is_dir()} == {0o40755}
        assert {Path(name).parent.as_posix() for name in files} - {"."} <= folders and top in members
        script = archive.read(top + resources + "install.sh")
        assert b"\r" not in script and script == INSTALL.read_bytes().replace(b"\r\n", b"\n")
        # the app's executable is launcher.sh, which Resources holds once more for the uninstaller install.sh makes
        launcher = archive.read(top + contents + "MacOS/Install Shift Happens")
        assert launcher.startswith(b"#!/bin/bash\n") and b"\r" not in launcher
        assert launcher == LAUNCHER.read_bytes().replace(b"\r\n", b"\n") == archive.read(top + resources + "launcher.sh")
        assert b'/usr/bin/osascript -l JavaScript "$R/window.js" "$MODE" "$R/install.sh" "$STATUS"' in launcher
        assert b'open -a Terminal "$IN_TERMINAL"' in launcher
        info = plistlib.loads(archive.read(top + contents + "Info.plist"))
        assert info["CFBundleExecutable"] == "Install Shift Happens" and info["CFBundlePackageType"] == "APPL"
        assert info["CFBundleIconFile"] == "ShiftHappens.icns" and info["CFBundleShortVersionString"] == version
        assert "LSMinimumSystemVersion" not in info           # install.sh names the version needed instead
        assert archive.read(top + resources + "ShiftHappens.icns")[:4] == b"icns"
        assert archive.read(top + resources + "update-token") == token.encode() + b"\n"
        sys.path.insert(0, str(REPO / "packaging" / "release"))
        try:
            from make_update import requires
        finally:
            sys.path.pop(0)
        assert json.loads(archive.read(top + resources + "kit.json")) == {"version": version, **requires()}
        guide = archive.read(top + "START-HERE.html").decode()
        assert f"ShiftHappens-{version}-macos-kit" in guide and "Install Shift Happens" in guide
        assert "Open Anyway" in guide and "Get-FileHash" not in guide
        # the page leads with the Terminal line; the app, one folder down, is the other way
        assert guide.index("releases/latest/download/install-macos.sh | bash") < guide.index("Open Anyway")
        # the page leads with the Terminal line; the app, one folder down, is the other way
        assert guide.index("releases/latest/download/install-macos.sh | bash") < guide.index("Open Anyway")
        assert archive.read(top + resources + "licenses/LICENSE.txt") == (REPO / "LICENSE").read_bytes()
        with zipfile.ZipFile(io.BytesIO(archive.read(top + resources + f"reactionnmr_bridge-{version}-py3-none-any.whl"))) as wheel:
            assert "reactionnmr/__main__.py" in wheel.namelist()
            assert f"reactionnmr_bridge-{version}.dist-info/licenses/LICENSE" in wheel.namelist()
            assert not [name for name in wheel.namelist() if token.encode() in wheel.read(name)]    # never in the wheel
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
            if head:                    # a checkout without .git cannot say its commit
                assert json.loads(wheel.read("reactionnmr/build_info.json"))["commit"] == head
        # rainbow for Intel Macs: its Python files, licences and metadata, no compiled accelerator, a pure wheel's tag
        with zipfile.ZipFile(io.BytesIO(archive.read(top + resources + "rainbow_api-1.5.5-py3-none-any.whl"))) as wheel:
            names = wheel.namelist()
            assert "rainbow/agilent/chemstation.py" in names and "rainbow/agilent/openlab.py" in names
            assert not [name for name in names if name.endswith((".pyd", ".so", ".dylib", ".c", ".pyx", ".pyc"))]
            assert "rainbow_api-1.5.5.dist-info/licenses/COPYING.LESSER" in names
            assert "Tag: py3-none-any" in wheel.read("rainbow_api-1.5.5.dist-info/WHEEL").decode()
            assert wheel.read("rainbow_api-1.5.5.dist-info/RECORD").decode().count("sha256=") == len(names) - 1
        lock = archive.read(top + resources + "environment-macos-x86_64.txt").decode()
        assert "@EXPLICIT" in lock and "/osx-64/pytorch-" in lock and "/osx-64/rdkit-2026.03.6-" in lock
        assert all("#sha256:" in line for line in lock.splitlines() if line.startswith("https://"))


@needs_bash
@pytest.mark.parametrize("stubs, sentence", [
    ({"FAKE_UID": "0"}, "without sudo"),
    ({"FAKE_SYSTEM": "Linux"}, "needs a Mac, and this computer runs Linux"),
    ({"FAKE_MACOS": "13.6.1"}, "needs macOS 14 (Sonoma) or later, and this Mac has macOS 13.6.1"),
    ({"FAKE_MACHINE": "x86_64", "FAKE_MACOS": "13.2.1"},
     "needs macOS 13.3 (Ventura) or later on an Intel Mac, and this Mac has macOS 13.2.1"),
    ({"FAKE_MACHINE": "x86_64", "FAKE_MACOS": "12.7.6"}, "Intel Macs made before 2017"),
])
def test_refuses_with_one_plain_sentence(folder, stubs, sentence):
    progress = folder / "progress.jsonl"
    result = run(folder, "--progress", str(progress), **stubs)
    assert result.returncode == 2, result.stderr
    assert result.stderr.startswith("Shift Happens was not installed: ") and sentence in result.stderr
    assert result.stderr.count("\n") == 1 and not (folder / "home" / "Library").exists()
    error = events(progress)[-1]                       # the window shows it, capitalized, with nothing to copy
    assert error["event"] == "error" and sentence in error["message"] and error["message"][0].isupper()
    assert error["log"] == ""


@needs_bash
def test_refuses_a_home_in_dropbox_and_a_full_disk(folder):
    (folder / "stubs" / "df").write_text("#!/bin/bash\necho header; echo 'disk 100 90 1048576 90% /'\n", newline="\n")
    assert "6 GB of free disk space, and this Mac has 1 GB free" in run(folder).stderr
    (folder / "stubs" / "df").unlink()
    moved = folder / "home" / "Dropbox (Lab)" / "me"
    moved.mkdir(parents=True)
    wrapper = 'export HOME="$PWD/home/Dropbox (Lab)/me" PATH="$PWD/stubs:$PATH"; exec bash kit/install.sh'
    result = subprocess.run([BASH, "-c", wrapper], cwd=folder, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "inside Dropbox or OneDrive" in result.stderr


@needs_bash
@pytest.mark.parametrize("mac", [{}, {"FAKE_MACHINE": "x86_64", "FAKE_MACOS": "13.3"}], ids=["apple-silicon", "intel"])
def test_a_mac_that_passes_the_checks_still_refuses_a_uv_download_with_the_wrong_checksum(folder, mac):
    result = run(folder, **mac)
    assert result.returncode == 1
    assert "the downloaded uv differs from the expected file" in result.stderr and "not found" not in result.stderr
    assert "install.log" in result.stderr


@needs_bash
def test_install_repair_and_uninstall(folder):
    test_mode = in_test_mode(folder)
    program, app = folder / PROGRAM, folder / APP
    first = run(folder, **test_mode)
    assert first.returncode == 0, first.stderr + first.stdout
    assert "Shift Happens 9.9.9 is installed" in first.stdout
    runs = (program / "setup-runs").read_text().splitlines()       # all three start before any ends: at once
    assert sorted(runs[:3]) == ["start setup_csp5", "start setup_nmrnet", "start setup_shiftdb"]
    assert sorted(runs[3:]) == ["end setup_csp5", "end setup_nmrnet", "end setup_shiftdb"]
    assert {path.name for path in (program / "prediction").iterdir()} == {"csp5.json", "nmrnet.json", "shiftdb.json"}
    calls = (program / "cache.calls").read_text()
    assert "--require-hashes --only-binary :all: --compile-bytecode -r" in calls and "--no-deps" in calls
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "Shift Happens" and info["CFBundleIdentifier"] == "edu.mit.elkinlab.shifthappens"
    assert info["CFBundleIconFile"] == "ShiftHappens.icns" and info["LSMinimumSystemVersion"] == "14.0"
    assert info["CFBundleShortVersionString"] == "9.9.9"
    assert (app / "Contents" / "MacOS" / info["CFBundleExecutable"]).is_file()
    assert (app / "Contents" / "Resources" / "ShiftHappens.icns").read_bytes() == b"stand-in ShiftHappens.icns\n"
    assert (program / "licenses" / "GPL-3.0.txt").is_file()        # where About looks: the folder above sys.prefix
    assert (program / "update-token").read_text() == "stand-in token\n"     # where the app reads it (release.py)
    assert json.loads((program / "installed.json").read_text()) == KIT_JSON   # the record the app compares
    launcher = (app / "Contents" / "MacOS" / "Shift Happens").read_text()
    assert 'ROOT="$HOME/Library/Application Support/Shift Happens/program"' in launcher
    assert 'SHIFT_HAPPENS_PREDICTION="$ROOT/prediction"' in launcher and '"$ROOT/env/bin/python" -m reactionnmr' in launcher
    assert "Installing Python" in (program / "install.log").read_text()
    uninstaller = folder / UNINSTALLER
    info = plistlib.loads((uninstaller / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "Uninstall Shift Happens"
    resources = uninstaller / "Contents" / "Resources"
    assert (resources / "install.sh").read_bytes() == (folder / "kit" / "install.sh").read_bytes()
    assert (resources / "window.js").is_file() and (resources / "ShiftHappens.icns").is_file()
    # its executable is the installer's (launcher.sh goes by its own name); uninstall.sh is its Terminal route
    assert (uninstaller / "Contents" / "MacOS" / "Uninstall Shift Happens").read_bytes() == LAUNCHER.read_bytes()
    kept = folder / "kept"
    shutil.copytree(resources, kept)                    # as the uninstaller had them, for after it has removed itself

    again = run(folder, **test_mode)                    # a repair, or a newer kit over it: models kept when unchanged
    assert again.returncode == 0 and "unchanged and were kept" in again.stdout
    assert (program / "setup-runs").read_text().count("end ") == 3
    with (folder / "kit" / "setup_nmrnet.py").open("a") as script:
        script.write("# a newer pin\n")
    newer = run(folder, **test_mode)
    assert newer.returncode == 0 and (program / "setup-runs").read_text().count("end ") == 6

    library = program.parent / "library" / "entry.json"
    library.parent.mkdir()
    library.write_text("{}")
    progress = folder / "progress.jsonl"
    removed = run(folder, "--uninstall", "--progress", str(progress), **test_mode)
    assert removed.returncode == 0 and "Keychain" in removed.stdout
    assert not program.exists() and not app.exists() and not uninstaller.exists() and library.is_file()
    assert events(progress)[-1]["message"].startswith("Shift Happens was removed. Kept: your experiments")
    again = subprocess.run([BASH, "-c", 'export HOME="$PWD/home" PATH="$PWD/stubs:$PATH"; exec bash kept/uninstall.sh'],
                           cwd=folder, capture_output=True, text=True, env={**os.environ, **test_mode}, timeout=120)
    assert again.returncode == 0 and "nothing was removed" in again.stdout, again.stderr


@needs_bash
def test_a_model_that_fails_is_tried_three_times_then_named_and_the_others_are_kept(folder):
    test_mode = in_test_mode(folder)
    program = folder / PROGRAM
    failed = run(folder, FAKE_SETUP_FAILS="setup_nmrnet", **test_mode)
    assert failed.returncode == 1
    assert ("the NMRNet prediction models could not be fetched (CSP5, nmrshiftdb2 did finish, and are kept)"
            in failed.stderr)
    assert {path.name for path in (program / "prediction").iterdir()} == {"csp5.json", "shiftdb.json"}
    log = (program / "install.log").read_text()
    assert "--- setup_nmrnet.py (try 3)\nsetup_nmrnet: no connection" in log and "CSP5 is ready." in log
    assert (program / "setup-runs").read_text().count("start setup_nmrnet") == 3
    assert (program / "setup-runs").read_text().count("start setup_csp5") == 1
    assert not list(program.glob("setup_*.log")) and not (program / "predictors.sha256").exists()
    assert not (program / "installed.json").exists()               # only a complete install has the record

    again = run(folder, **test_mode)
    assert again.returncode == 0 and (program / "prediction" / "nmrnet.json").is_file()


@needs_bash
def test_a_python_that_macos_kills_is_signed_again_then_installed_again(folder):
    """The first real-Mac install: macOS killed the new Python (exit 137), so uv could not find it either. The stand-in
    Python kills itself on its first FAKE_PYTHON_DIES starts; uv's stand-in runs it to find it, as uv does."""
    test_mode = in_test_mode(folder)
    program = folder / PROGRAM
    signed = run(folder, FAKE_PYTHON_DIES="2", **test_mode)      # killed when uv looks for it and when started
    assert signed.returncode == 0, signed.stderr + signed.stdout
    log = (program / "install.log").read_text()
    assert "did not start: it stopped with exit status 137" in log and "Installing it again" not in log
    calls = (folder / "codesign.calls").read_text().splitlines()       # paths in bash's own form
    assert len(calls) == 2 and all(call.startswith("--force --sign - ") for call in calls)
    assert calls[0].endswith("program/python/cpython-3.13.1-test/bin/python3.13.new")
    assert calls[1].endswith("program/python/cpython-3.13.1-test/lib/libpython3.13.dylib.new")
    assert not list((program / "python").rglob("*.new"))

    (program / "python-starts").unlink()
    reinstalled = run(folder, FAKE_PYTHON_DIES="4", **test_mode)  # signing is not enough; a fresh install is
    assert reinstalled.returncode == 0 and "Installing it again" in (program / "install.log").read_text()

    (program / "python-starts").unlink()                           # not found at all: nothing to sign
    for python in (program / "python").rglob("python3.13"):
        python.unlink()
    (program / "install.log").unlink()
    missing = run(folder, **test_mode)
    log = (program / "install.log").read_text()
    assert missing.returncode == 0 and "it was not found. Installing it again" in log and "Signing" not in log

    (program / "python-starts").unlink()
    killed = run(folder, FAKE_PYTHON_DIES="99", **test_mode)
    assert killed.returncode == 1
    assert "macOS stopped the new Python each time it started. Restart the Mac" in killed.stderr
    assert killed.stdout.count("Signing it again") == 2 and killed.stdout.count("Installing it again") == 1


@needs_bash
def test_intel_route_installs_from_the_conda_lock_then_the_rest_without_resolving(folder):
    """On an Intel Mac: micromamba (checked against its SHA-256, fetched beside uv) makes the environment from the
    explicit lock, uv adds the other packages with --no-deps and the kit's rainbow wheel; no Python is fetched by uv;
    the app asks for 13.3."""
    test_mode = in_test_mode(folder, SHIFT_HAPPENS_ARCH="x86_64")
    wrong = run(folder, **test_mode, SHIFT_HAPPENS_MICROMAMBA_SHA256="0" * 64)
    assert wrong.returncode == 1 and "the downloaded micromamba differs from the expected file" in wrong.stderr
    test_mode["SHIFT_HAPPENS_MICROMAMBA_SHA256"] = hashlib.sha256((folder / "micromamba").read_bytes()).hexdigest()
    program, app = folder / PROGRAM, folder / APP
    progress = folder / "progress.jsonl"
    first = run(folder, "--progress", str(progress), **test_mode)
    assert first.returncode == 0, first.stderr + first.stdout
    assert (program / "micromamba" / "micromamba").is_file()
    assert [event["total"] for event in events(progress) if event["event"] == "step"][:3] == [37e6, 300e6, 450e6]
    created = (program / "mamba.calls").read_text()
    assert "create --yes --no-rc --prefix" in created and "/kit/environment-macos-x86_64.txt" in created
    calls = (program / "cache.calls").read_text()
    assert "python install" not in calls
    assert "--require-hashes --no-deps --only-binary :all: --compile-bytecode -r" in calls
    assert "requirements-macos-x86_64.txt" in calls and "rainbow_api-1.5.5-py3-none-any.whl" in calls
    assert sorted((program / "setup-runs").read_text().splitlines()[3:]) == [
        "end setup_csp5", "end setup_nmrnet", "end setup_shiftdb"]
    assert plistlib.loads((app / "Contents" / "Info.plist").read_bytes())["LSMinimumSystemVersion"] == "13.3"
    again = run(folder, **test_mode)
    assert again.returncode == 0 and "unchanged and were kept" in again.stdout
    (folder / "kit" / "rainbow_api-1.5.5-py3-none-any.whl").unlink()
    assert "is missing some of its files" in run(folder, **test_mode).stderr


@needs_bash
def test_help(folder):
    result = run(folder, "--help")
    assert result.returncode == 0 and "--uninstall" in result.stdout
    assert run(folder, "--bogus").returncode == 2


@needs_bash
def test_the_progress_file_has_each_step_then_done_or_the_failure(folder):
    """What the window (and the app, for an update) reads: five numbered steps with their download sizes in bytes,
    the bytes received during each, then done; a failure ends with its sentence, the log and the Try again wording."""
    progress = folder / "progress.jsonl"
    result = run(folder, "--progress", str(progress), **in_test_mode(folder))
    assert result.returncode == 0, result.stderr
    lines = events(progress)
    steps = [line for line in lines if line["event"] == "step"]
    assert [(step["index"], step["count"], step["total"]) for step in steps] == [
        (1, 5, 20e6), (2, 5, 30e6), (3, 5, 700e6), (4, 5, 760e6), (5, 5, 0)]
    assert steps[3]["title"] == "Fetching the prediction models"
    assert all(isinstance(line["done"], int) and line["done"] >= 0 for line in lines if line["event"] == "progress")
    assert lines[0] == {"event": "start"} and lines[-1] == {"event": "done"}     # start: what launcher.sh waits for
    assert {line["event"] for line in lines[1:]} <= {"step", "progress", "note", "done"}

    progress.unlink()
    (folder / PROGRAM / "predictors.sha256").unlink()             # the models are fetched again
    failed = run(folder, "--progress", str(progress), FAKE_SETUP_FAILS="setup_csp5", **in_test_mode(folder))
    assert failed.returncode == 1
    error = events(progress)[-1]
    assert error["event"] == "error" and error["log"].endswith("program/install.log")
    assert error["message"].startswith("The CSP5 prediction models could not be fetched")
    assert error["message"].endswith("then click Try again.")


@needs_bash
def test_downloads_resume_and_retry(folder):
    """curl drops the connection twice, leaving part of uv's archive; each later try resumes (-C -) from what is there
    and the file is checked whole. Waits of 2 and 4 s between tries."""
    (folder / "stubs" / "curl").write_text(r"""#!/bin/bash
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; [ "$1" = -C ] && resume=$2; shift; done
have=$( [ -f "$out" ] && wc -c <"$out" || echo 0 )
echo "try ${resume:-none} $((have))" >>"$HOME/../curl.calls"
tries=$(wc -l <"$HOME/../curl.calls")
size=$(wc -c <"$FAKE_UV")
if [ "$tries" -le 2 ]; then head -c $((size * tries / 3)) "$FAKE_UV" | tail -c +$((have + 1)) >>"$out"; exit 18; fi
tail -c +$((have + 1)) "$FAKE_UV" >>"$out"
""", encoding="utf-8", newline="\n")
    result = run(folder, **in_test_mode(folder))
    assert result.returncode == 0, result.stderr
    calls = (folder / "curl.calls").read_text().splitlines()
    size = (folder / "uv.tar.gz").stat().st_size
    assert calls == ["try - 0", f"try - {size // 3}", f"try - {size * 2 // 3}"]
    assert not list((folder / PROGRAM).glob("uv.tar.gz*"))


@needs_bash
def test_a_second_installer_is_refused_and_a_stale_lock_taken_over(folder):
    lock = folder / PROGRAM.parent / "install.lock"
    lock.mkdir(parents=True)
    if sys.platform != "win32":            # Git Bash's kill -0 knows its own processes only
        sleeper = subprocess.Popen(["sleep", "30"])
        try:
            (lock / "pid").write_text(str(sleeper.pid))
            held = run(folder, **in_test_mode(folder))
            assert held.returncode == 4 and "already being installed or removed in another window" in held.stderr
        finally:
            sleeper.kill()
    (lock / "pid").write_text("999999")    # a lock left by a run that died is taken over
    result = run(folder, **in_test_mode(folder))
    assert result.returncode == 0, result.stderr
    assert not lock.exists()


def start(folder: Path, *arguments: str, **environment: str) -> subprocess.Popen:
    wrapper = ('export HOME="$PWD/home" PATH="$PWD/stubs:$PATH" FAKE_UV="$PWD/uv.tar.gz"; '
               'exec bash kit/install.sh "$@"')
    return subprocess.Popen([BASH, "-c", wrapper, "install.sh", *arguments], cwd=folder, text=True,
                            env={**os.environ, **environment}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def until(test, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)


@needs_bash
@needs_pgrep
def test_cancel_stops_everything_and_removes_a_first_installation(folder):
    """The window's Cancel (FILE.cancel) during the models: the setup scripts stop, the program folder and apps are
    gone, exit 3 and "cancelled". With an installation already there, a TERM keeps it."""
    progress = folder / "progress.jsonl"
    environment = {**in_test_mode(folder), "FAKE_SETUP_SLEEP": "30"}

    def models_started():
        return progress.is_file() and any(event.get("index") == 4 for event in events(progress))

    process = start(folder, "--progress", str(progress), **environment)
    until(models_started)
    (folder / "progress.jsonl.cancel").write_text("")
    out, err = process.communicate(timeout=30)
    assert process.returncode == 3 and "stopped" in err and events(progress)[-1] == {"event": "cancelled"}
    assert not (folder / PROGRAM.parent).exists() and not (folder / APP).exists()
    assert subprocess.run(["pgrep", "-f", str(folder / "home")], capture_output=True, text=True).stdout == ""

    assert run(folder, **in_test_mode(folder)).returncode == 0
    (folder / PROGRAM / "predictors.sha256").unlink()       # the models are fetched again, and stopped
    progress.unlink()
    process = start(folder, "--progress", str(progress), **environment)
    until(models_started)
    process.terminate()
    process.communicate(timeout=30)
    assert process.returncode == 3 and (folder / PROGRAM / "env" / "bin" / "python").is_file() and (folder / APP).is_dir()


@needs_bash
@needs_links
def test_an_update_is_staged_beside_the_running_app_then_switched_to(folder):
    """The app's kit update: --stage builds the new version in program.next (a link to a folder of its own) from clones
    of the running one's tools and models, leaving program untouched; --switch, once the app's process has ended, points
    program at it, remakes the apps and deletes the old version. A second update switches from link to link."""
    test_mode = in_test_mode(folder)
    assert run(folder, **test_mode).returncode == 0
    data, program = folder / PROGRAM.parent, folder / PROGRAM
    before = (program / "install.log").read_text()
    with (folder / "kit" / "setup_nmrnet.py").open("a") as script:
        script.write("# a newer pin\n")
    (folder / "kit" / "kit.json").write_text(json.dumps({**KIT_JSON, "version": "9.9.10"}))

    progress = folder / "progress.jsonl"
    staged = run(folder, "--stage", "--progress", str(progress), **test_mode)
    assert staged.returncode == 0, staged.stderr
    following = data / "program.next"
    assert following.is_symlink() and following.resolve().name.startswith("program-")
    assert (program / "install.log").read_text() == before and not program.is_symlink()   # the running one untouched
    assert json.loads((following / "installed.json").read_text())["version"] == "9.9.10"
    assert json.loads((program / "installed.json").read_text())["version"] == "9.9.9"
    assert "The installing tools are already here." in (following / "install.log").read_text()   # cloned, not fetched
    assert [step["count"] for step in events(progress) if step["event"] == "step"] == [4, 4, 4]   # tools were there
    assert events(progress)[-1] == {"event": "done"}

    switched = run(folder, "--switch", "--wait-pid", "999999", "--progress", str(progress), **test_mode)
    assert switched.returncode == 0, switched.stderr
    assert program.is_symlink()
    assert not following.exists() and not (data / "program.old").exists()
    assert json.loads((program / "installed.json").read_text())["version"] == "9.9.10"
    assert sorted(path.name for path in data.iterdir() if path.name.startswith("program")) == [
        "program", program.resolve().name]
    assert (folder / APP / "Contents" / "MacOS" / "Shift Happens").is_file() and (folder / UNINSTALLER).is_dir()

    first = program.resolve()
    assert run(folder, "--stage", **test_mode).returncode == 0
    assert run(folder, "--switch", "--wait-pid", "999999", **test_mode).returncode == 0
    assert program.resolve() != first and not first.exists()

    removed = run(folder, "--uninstall", **test_mode)
    assert removed.returncode == 0 and not data.exists()       # nothing else was in it


@needs_bash
@needs_links
def test_a_switch_that_fails_puts_the_old_version_back(folder):
    test_mode = in_test_mode(folder)
    assert run(folder, **test_mode).returncode == 0
    program = folder / PROGRAM
    assert run(folder, "--switch", **test_mode).returncode == 1          # nothing staged: nothing changes
    assert run(folder, "--stage", **test_mode).returncode == 0
    failed = run(folder, "--switch", "--wait-pid", "999999", FAKE_IMPORT_FAILS="1", **test_mode)
    assert failed.returncode == 5 and "The version that was installed is back in place" in failed.stderr
    assert not program.is_symlink() and (program / "env" / "bin" / "python").is_file()
    assert (program / "installed.json").is_file()


@needs_bash
@needs_links
def test_a_switch_waits_for_the_app_to_close(folder):
    test_mode = in_test_mode(folder)
    assert run(folder, **test_mode).returncode == 0
    assert run(folder, "--stage", **test_mode).returncode == 0
    # a process that is not this test's child, as the app is not the switch's: a child left unreaped would linger
    pid = subprocess.run([BASH, "-c", "sleep 3 >/dev/null 2>&1 & echo $!"], capture_output=True, text=True).stdout.strip()
    began = time.monotonic()
    switched = run(folder, "--switch", "--wait-pid", pid, **test_mode)
    assert switched.returncode == 0 and time.monotonic() - began >= 2.5


def running(pid: str) -> bool:
    """Whether a process is still at work: one that was stopped and only waits to be collected (a zombie, which its
    new parent on a cluster node may leave for a while) has ended. Git Bash's ps has no -o, and no zombies to tell."""
    check = f'kill -0 {pid} 2>/dev/null && [ "$(ps -o stat= -p {pid} 2>/dev/null | cut -c1)" != Z ]'
    return subprocess.run([BASH, "-c", check], capture_output=True).returncode == 0


def launch(folder: Path, window: str, name: str = "Install Shift Happens") -> tuple[int, list[str], bool]:
    """launcher.sh as the executable of an app's bundle in folder, giving the window 2 s instead of 10, with stand-ins
    first on PATH: osascript notes its arguments and its process, then does `window` (STATUS is the status file, its
    last argument); open notes what Terminal was asked to run; mktemp makes folder/status (GNU's wants a template).
    Returns the launcher's exit code, what open was asked, and whether the window's process is still at work. What
    the launcher itself says must all be in status.window: bash 4.4 and macOS's 3.2 report a child the script killed."""
    contents = folder / f"{name}.app" / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "LIMIT=10\n" in text and "/usr/bin/osascript " in text
    (contents / "MacOS" / name).write_text(text.replace("LIMIT=10\n", "LIMIT=2\n")
                                           .replace("/usr/bin/osascript ", "osascript "), encoding="utf-8", newline="\n")
    stubs = folder / "stubs"
    stubs.mkdir()
    for stub, body in {
            "osascript": 'STATUS=${!#}; echo "$*" >"$NOTES/window.arguments"; echo $$ >"$NOTES/window.pid"\n' + window,
            "open": 'echo "$*" >>"$NOTES/open.calls"',
            "mktemp": ': >"$NOTES/status"; echo "$NOTES/status"'}.items():
        (stubs / stub).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8", newline="\n")
        (stubs / stub).chmod(0o755)
    result = subprocess.run([BASH, "-c", 'export NOTES="$PWD" PATH="$PWD/stubs:$PATH"; exec bash "$0"',
                             f"{name}.app/Contents/MacOS/{name}"], cwd=folder, capture_output=True, text=True, timeout=60)
    assert not result.stderr, result.stderr
    calls = (folder / "open.calls").read_text().splitlines() if (folder / "open.calls").exists() else []
    return result.returncode, calls, running((folder / "window.pid").read_text().strip())


@needs_bash
def test_the_launcher_leaves_a_window_that_reports_alone(tmp_path):
    """install.sh wrote its first line under the window: the launcher waits for the window, past its limit, and
    asks nothing of Terminal."""
    assert launch(tmp_path, 'echo \'{"event": "start"}\' >"$STATUS"; sleep 3') == (0, [], False)
    asked = (tmp_path / "window.arguments").read_text().strip()
    assert asked.startswith("-l JavaScript /") and ".app/Contents/Resources/window.js install /" in asked
    assert asked.endswith(".app/Contents/Resources/install.sh " + asked.split()[-1]) and asked.endswith("/status")
    assert "launcher:" not in (tmp_path / "status.window").read_text()


@needs_bash
def test_the_launcher_runs_the_script_in_terminal_when_the_window_reports_nothing(tmp_path):
    """The Mac fault of December 2026: the window's process stays up and install.sh never writes a line. At its limit
    the launcher stops the window and has Terminal run install.sh, with nobody force-quitting anything."""
    code, calls, alive = launch(tmp_path, "exec sleep 60")
    assert code == 0 and not alive
    assert len(calls) == 1 and calls[0].startswith("-a Terminal /")
    assert calls[0].endswith("/Install Shift Happens.app/Contents/Resources/install.sh")
    assert "reported nothing in 2 s (the window was still up)" in (tmp_path / "status.window").read_text()


@needs_bash
@pytest.mark.parametrize("window, terminal", [("exit 1", 1), ("exit 0", 0), (': >"$STATUS.cancel"; exec sleep 60', 0)])
def test_the_launcher_goes_by_how_a_silent_window_ended(tmp_path, window, terminal):
    """A window that could not run (osascript ends in an error) means Terminal at once. One that ended without an
    error has dealt with it itself (its own hand-over, or Cancel), and Cancel in a window that stays up stops it."""
    code, calls, alive = launch(tmp_path, window)
    assert code == 0 and not alive and len(calls) == terminal
    assert ("(the window ended with exit code 1)" in (tmp_path / "status.window").read_text()) == (window == "exit 1")


@needs_bash
def test_the_launcher_removes_when_it_is_the_uninstallers(tmp_path):
    code, calls, _ = launch(tmp_path, "exit 1", name="Uninstall Shift Happens")
    assert ".app/Contents/Resources/window.js uninstall /" in (tmp_path / "window.arguments").read_text()
    assert code == 0 and len(calls) == 1
    assert calls[0].endswith("/Uninstall Shift Happens.app/Contents/Resources/uninstall.sh")


@needs_bash
@needs_pgrep
def test_the_launcher_stops_what_a_silent_window_started(tmp_path):
    """An install.sh that the window started and that is stuck must not run beside the one in Terminal."""
    code, calls, alive = launch(tmp_path, 'sleep 60 & echo $! >"$NOTES/child.pid"; wait')
    assert code == 0 and len(calls) == 1 and not alive
    assert not running((tmp_path / "child.pid").read_text().strip())


@pytest.mark.skipif(shutil.which("node") is None, reason="no node here")
def test_the_window_script_parses():
    window = REPO / "packaging" / "macos" / "window.js"
    assert subprocess.run(["node", "--check", str(window)], capture_output=True).returncode == 0
