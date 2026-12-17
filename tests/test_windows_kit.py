"""The Windows kit, its installer window and install.ps1: the kit's contents, the window drawn offscreen, the script's
refusals and, in the script's test mode with stand-ins for uv and Python, a whole install, repair, cancel, the app's
staged update and switch, and uninstall, down to the shortcuts and the Settings > Apps entry (under a test name).

The stand-ins are real .exe files: pip's script launcher with a few lines of Python appended (what pip writes for
console scripts), because install.ps1 runs uv.exe and python.exe by name."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

import pytest

from reactionnmr.app import APP_USER_MODEL_ID

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "packaging" / "windows" / "kit"
EXE = "Install Shift Happens.exe"
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the Windows kit needs Windows PowerShell and csc")

FAKE_UV = r'''
import os, shutil, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["UV_CACHE_DIR"] + ".calls", "a") as calls:
    calls.write(" ".join(args) + "\n")
python = Path(os.environ["UV_PYTHON_INSTALL_DIR"]) / "cpython-3.13.1-test" / "python.exe"
print("warning: a deprecated setting, as uv 0.13 says on stderr", file=sys.stderr)
if args[:1] == ["--version"]:
    print("uv 0.13.7 (fake)")
elif args[:2] == ["python", "install"]:
    python.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(os.environ["FAKE_PYTHON_EXE"], python)
    link = python.parent.with_name("cpython-3.13-test")     # uv's minor-version link: a junction, made each time
    if link.exists() and not link.is_junction():
        sys.exit(f"error: Failed to create Python minor version link directory: failed to remove directory `{link}`")
    if link.is_junction():
        os.rmdir(link)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(python.parent)], capture_output=True, check=True)
elif args[:2] == ["python", "find"]:
    print(python) if python.is_file() else sys.exit(2)
elif args[:1] == ["venv"]:
    env = Path(args[-1]) / "Scripts"
    shutil.rmtree(env.parent, ignore_errors=True)
    env.mkdir(parents=True)
    (env.parent / "pyvenv.cfg").write_text(f"home = {python.parent}\n")
    for name in ("python.exe", "pythonw.exe"):
        shutil.copyfile(os.environ["FAKE_PYTHON_EXE"], env / name)
elif args[:2] == ["pip", "install"]:
    Path(os.environ["UV_CACHE_DIR"], "archive-v0").mkdir(parents=True, exist_ok=True)
    if "--compile-bytecode" in args and os.environ.get("FAKE_UV_COMPILE_FAILS"):
        sys.exit("error: Failed to bytecode-compile installed packages")
'''
# Python's stand-in: starts (or not, FAKE_PYTHON_FAILS), and as a setup script writes the manifest the real one would,
# after FAKE_SETUP_SLEEP seconds.
FAKE_PYTHON = r'''
import os, sys, time
from pathlib import Path
args = [arg for arg in sys.argv[1:] if arg != "-I"]
if args[:1] == ["-c"]:
    if "entry_points" in args[1]:       # which packages have programs in env/Scripts
        print("numpy")
        print("reactionnmr-bridge")
    sys.exit(1 if os.environ.get("FAKE_PYTHON_FAILS") else 0)
name = Path(args[0]).stem.removeprefix("setup_")
root = Path(args[args.index("--root") + 1])
with open(root.parent / "setup-runs", "a") as runs:
    runs.write(name + "\n")
(root.parent / f"{name}.pid").write_text(str(os.getpid()))
print(f"{name}: 12 MB downloaded", flush=True)
time.sleep(float(os.environ.get("FAKE_SETUP_SLEEP", "0")))
if name == os.environ.get("FAKE_SETUP_FAILS"):
    sys.exit("no connection")
(root / name).mkdir(parents=True, exist_ok=True)
(root / name / "model.bin").write_text("weights")
(root / f"{name}.json").write_text('{"asset_sha256": {"%s/model.bin": "0"}}' % name)
'''


def launcher(code: str) -> bytes:
    """An .exe that runs ``code`` with this Python: pip's launcher, a #! line and a zip with __main__.py."""
    from pip._vendor.distlib.scripts import ScriptMaker
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("__main__.py", code)
    return ScriptMaker(None, None)._get_launcher("t") + f'#!"{sys.executable}"\r\n'.encode() + packed.getvalue()


def record(version: str = "9.9.9", nmrnet: str = "n1") -> str:
    return json.dumps({"version": version, "python": "3.13.1", "packages": {"windows-x64": "p1"},
                       "models": {"csp5": "c1", "nmrnet": nmrnet, "shiftdb": "s1"}})


@pytest.fixture
def folder(tmp_path):
    """A kit (the window's stand-in beside kit/) with stand-in contents, user folders, a uv zip with the uv stand-in,
    and Python's stand-in. The Settings > Apps entry goes under a test name, removed afterwards."""
    kit = tmp_path / "download" / "kit"
    kit.mkdir(parents=True)
    (kit.parent / EXE).write_bytes(b"stand-in window\n")
    shutil.copyfile(KIT / "install.ps1", kit / "install.ps1")
    for name in ("requirements-windows-x64.txt", "reactionnmr_bridge-9.9.9-py3-none-any.whl", "setup_csp5.py",
                 "setup_nmrnet.py", "setup_shiftdb.py", "ShiftdbBridge.java", "ShiftHappens.ico"):
        (kit / name).write_bytes(f"stand-in {name}\n".encode())
    (kit / "kit.json").write_text(record())
    (kit / "licenses").mkdir()
    (kit / "licenses" / "GPL-3.0.txt").write_text("stand-in licence\n", encoding="utf-8")
    (kit / "update-token").write_text("stand-in token\n")
    for name in ("Local", "Roaming", "Desktop"):
        (tmp_path / name).mkdir()
    with zipfile.ZipFile(tmp_path / "uv.zip", "w") as archive:
        archive.writestr("uv.exe", launcher(FAKE_UV))
    (tmp_path / "python.exe").write_bytes(launcher(FAKE_PYTHON))
    (tmp_path / "key").write_text(f"ShiftHappensTest-{uuid.uuid4().hex[:8]}")
    yield tmp_path
    subprocess.run(["reg", "delete", rf"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\{(tmp_path / 'key').read_text()}", "/f"],
                   capture_output=True)


def environment(folder: Path, test: bool = True, **extra: str) -> dict:
    env = {**os.environ, "LOCALAPPDATA": str(folder / "Local"), "APPDATA": str(folder / "Roaming"),
           "FAKE_PYTHON_EXE": str(folder / "python.exe")}
    if test:
        env.update(SHIFT_HAPPENS_INSTALL_TEST="1", SHIFT_HAPPENS_UV_URL=(folder / "uv.zip").as_uri(),
                   SHIFT_HAPPENS_UV_SHA256=hashlib.sha256((folder / "uv.zip").read_bytes()).hexdigest(),
                   SHIFT_HAPPENS_DESKTOP=str(folder / "Desktop"), SHIFT_HAPPENS_RETRY_SECONDS="0",
                   SHIFT_HAPPENS_UNINSTALL_KEY=(folder / "key").read_text())
    return {**env, **extra}


def command(folder: Path, *arguments: str) -> list[str]:
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(folder / "download" / "kit" / "install.ps1"), *arguments]


def run(folder: Path, *arguments: str, test: bool = True, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(command(folder, *arguments), capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env=environment(folder, test, **extra), timeout=180)


def events(progress: Path) -> list[dict]:
    return [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines() if line.strip()]


def registered(folder: Path) -> dict:
    script = (f"Get-ItemProperty -LiteralPath 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\"
              f"{(folder / 'key').read_text()}' -ErrorAction SilentlyContinue | Select-Object DisplayName, DisplayVersion, "
              "UninstallString, InstallLocation, NoModify | ConvertTo-Json")
    found = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout
    return json.loads(found) if found.strip() else {}


def shortcut(link: Path) -> dict:
    script = (f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{link}'); "
              f"$i = (New-Object -ComObject Shell.Application).Namespace('{link.parent}').ParseName('{link.name}'); "
              "@{target=$s.TargetPath; arguments=$s.Arguments; icon=$s.IconLocation; folder=$s.WorkingDirectory; "
              "identity=[string]$i.ExtendedProperty('System.AppUserModel.ID')} | ConvertTo-Json")
    return json.loads(subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True,
                                     text=True, check=True).stdout)


def leftover_worker(folder: Path) -> subprocess.Popen:
    """A prediction worker the app left running from the program folder (it crashed or was ended)."""
    python = folder / "Local" / "Shift Happens" / "program" / "env" / "Scripts" / "python.exe"
    (folder / "worker").mkdir(exist_ok=True)
    return subprocess.Popen([str(python), str(folder / "worker.py"), "--root", str(folder / "worker" / "models")],
                            env=dict(environment(folder), FAKE_SETUP_SLEEP="600"), stdout=subprocess.DEVNULL)


def load_make_kit():
    # Loaded under its own name: the Mac builder is a module called make_kit too.
    spec = importlib.util.spec_from_file_location("windows_make_kit", REPO / "packaging" / "windows" / "make_kit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@windows_only
def test_kit_holds_the_installer_and_its_files(tmp_path):
    token = "github_pat_" + "A1b2C3d4" * 10                         # made up, written in parts: no file holds one
    (tmp_path / "token.txt").write_text(token)
    kit = load_make_kit().make_kit(tmp_path / "out", tmp_path / "token.txt")   # its scan passes with the token
    version = kit.name.removeprefix("ShiftHappens-").removesuffix("-windows-kit.zip")
    guide = REPO / "src" / "reactionnmr" / "user_guide"
    with zipfile.ZipFile(kit) as archive:
        names = set(archive.namelist())
        assert names == {EXE, "START-HERE.html", *(f"kit/{name}" for name in (
            "install.ps1", "kit.json", "requirements-windows-x64.txt", f"reactionnmr_bridge-{version}-py3-none-any.whl",
            "setup_csp5.py", "setup_nmrnet.py", "setup_shiftdb.py", "ShiftdbBridge.java", "ShiftHappens.ico",
            "update-token", "bridge/java8/ShiftdbBridge.class", "bridge/java8/ShiftdbBridge$Match.class",
            "licenses/LICENSE.txt",
            *(f"licenses/{path.name}" for path in (REPO / "packaging" / "licenses").glob("*")))),
            *(f"user-guide/{path.relative_to(guide).as_posix()}" for path in guide.rglob("*") if path.is_file())}
        script = archive.read("kit/install.ps1")
        assert script.count(b"\n") == script.count(b"\r\n") and script.isascii()      # PowerShell 5.1
        window = archive.read(EXE)
        assert window[:2] == b"MZ" and b'level="asInvoker"' in window      # never asks for administrator rights
        assert ".".join((version.split(".") + ["0"] * 4)[:4]).encode("utf-16-le") in window   # its version, as Windows shows it
        recorded = json.loads(archive.read("kit/kit.json"))
        assert recorded["version"] == version and recorded["python"] == "3.13.1"
        assert set(recorded["packages"]) >= {"windows-x64"} and set(recorded["models"]) == {"csp5", "nmrnet", "shiftdb"}
        assert archive.read("kit/ShiftHappens.ico")[:4] == b"\x00\x00\x01\x00"
        assert archive.read("kit/update-token") == token.encode() + b"\n"
        page = archive.read("START-HERE.html").decode()
        assert EXE in page and "Run anyway" in page
        assert "{{" not in page and "Apple silicon" not in page
        for target in re.findall(r'(?:href|src)="(user-guide/[^"#]+)', page):
            assert target in names, target
        assert archive.read("kit/licenses/LICENSE.txt") == (REPO / "LICENSE").read_bytes()   # the app's own license
        with zipfile.ZipFile(io.BytesIO(archive.read(f"kit/reactionnmr_bridge-{version}-py3-none-any.whl"))) as wheel:
            assert "reactionnmr/__main__.py" in wheel.namelist()
            licensed = wheel.read(f"reactionnmr_bridge-{version}.dist-info/licenses/LICENSE")
            assert licensed.replace(b"\r\n", b"\n") == (REPO / "LICENSE").read_bytes().replace(b"\r\n", b"\n")
            assert not [name for name in wheel.namelist() if token.encode() in wheel.read(name)]    # never in the wheel
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
            if head:
                assert json.loads(wheel.read("reactionnmr/build_info.json"))["commit"] == head
    assert kit.stat().st_size < 65e6       # ~55 MB with both pre-analyzed 1D+2D Mitsunobu and photoredox examples


@windows_only
def test_the_window_draws_each_scene(tmp_path):
    """The pictures on the install page come from the window itself, drawn offscreen (no window opens)."""
    subprocess.run([sys.executable, str(REPO / "packaging" / "make_icons.py"), str(tmp_path)], check=True,
                   env=dict(os.environ, PYTHONPATH=str(REPO / "src")))
    window = load_make_kit().compile_installer(tmp_path / "ShiftHappens.ico", tmp_path / EXE, "9.8.7")
    assert "9.8.7.0".encode("utf-16-le") in window.read_bytes()      # the version in the file's properties
    (tmp_path / "kit").mkdir()
    (tmp_path / "kit" / "kit.json").write_text(record())
    for scene in ("installing", "done", "error", "removed"):
        picture = tmp_path / f"{scene}.png"
        subprocess.run([str(window), "/picture", str(picture), scene], timeout=60, check=True)
        assert picture.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and picture.stat().st_size > 10_000


def test_requirements_are_hashed_and_at_the_tested_versions():
    text = (REPO / "packaging" / "windows" / "requirements-windows-x64.txt").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([A-Za-z][\w.\-]*)==(\S+) \\\n    --hash=sha256:[0-9a-f]{64}$", text, re.M))
    assert len(pins) == len(re.findall(r"^[A-Za-z]", text, re.M)) > 40
    tested = dict(re.findall(r"^([A-Za-z][\w.\-]*)==([^\s+]+)", (REPO / "requirements-windows-tested.txt").read_text(encoding="utf-8"), re.M))
    assert {name: version for name, version in pins.items() if tested.get(name) != version} == {}
    assert "pywin32-ctypes" in pins and "truststore" in pins and "pytest" not in pins and "ruff" not in pins


@windows_only
def test_refuses_with_one_plain_sentence(folder):
    progress = folder / "progress.jsonl"
    full = run(folder, "-Progress", str(progress), SHIFT_HAPPENS_NEEDED_GB="100000")
    assert full.returncode == 2 and "needs about 100000 GB of free disk space" in full.stderr
    assert events(progress)[-1]["event"] == "error" and "100000 GB" in events(progress)[-1]["message"]
    synced = run(folder, LOCALAPPDATA=str(folder / "OneDrive - MIT" / "Local"))
    assert synced.returncode == 2 and "inside Dropbox or OneDrive" in synced.stderr
    (folder / "download" / "kit" / "reactionnmr_bridge-9.9.9-py3-none-any.whl").unlink()
    torn = run(folder)
    assert torn.returncode == 2 and "missing some of its files" in torn.stderr
    for result in (full, synced, torn):
        assert result.stderr.startswith("Shift Happens was not installed: ") and result.stderr.count("\n") == 1
    assert not (folder / "Local" / "Shift Happens" / "program").exists()


@windows_only
def test_refuses_a_uv_download_with_the_wrong_checksum(folder):
    result = run(folder, "-NoLaunch", SHIFT_HAPPENS_UV_SHA256="0" * 64)
    assert result.returncode == 1
    assert "uv, the tool that installs Python, could not be downloaded" in result.stderr and "install.log" in result.stderr


@windows_only
def test_install_repair_and_uninstall(folder):
    program = folder / "Local" / "Shift Happens" / "program"
    start_menu = folder / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Shift Happens.lnk"
    desktop = folder / "Desktop" / "Shift Happens.lnk"
    progress = folder / "progress.jsonl"

    first = run(folder, "-NoLaunch", "-Progress", str(progress), PYTHONPATH=r"C:\elsewhere", CONDA_PREFIX=r"C:\conda")
    assert first.returncode == 0, first.stderr + first.stdout
    assert "Shift Happens 9.9.9 is installed" in first.stdout and "choose Pin to taskbar" in first.stdout
    seen = events(progress)
    plan = seen[0]
    assert plan["event"] == "plan" and [step["title"] for step in plan["steps"]] == [
        "Getting Python", "Installing packages", "Getting shift prediction models", "Finishing"]
    assert [item["index"] for item in seen if item["event"] == "step"] == [1, 2, 3, 4]
    assert seen[-1] == {"event": "done"}
    assert sorted((program / "setup-runs").read_text().split()) == ["csp5", "nmrnet", "shiftdb"]
    calls = (folder / "Local" / "SHc.calls").read_text()      # uv's stand-in writes beside UV_CACHE_DIR
    assert "python install --no-bin --no-registry 3.13.1" in calls
    assert "--compile-bytecode --require-hashes --only-binary :all: -r" in calls and "--no-deps" in calls
    for link in (start_menu, desktop):                         # a first install puts one on the desktop too
        made = shortcut(link)
        assert made["target"] == str(program / "env" / "Scripts" / "pythonw.exe")
        assert made["arguments"] == f'-I "{program / "launch.pyw"}"' and made["folder"] == str(program)
        assert made["icon"] == f"{program / 'ShiftHappens.ico'},0"
        # the identity the app gives Windows as it starts: a pinned taskbar icon and the open window are then one button
        assert made["identity"] == APP_USER_MODEL_ID == "ElkinLab.ShiftHappens"
    entry = registered(folder)
    assert entry["DisplayName"] == "Shift Happens" and entry["DisplayVersion"] == "9.9.9" and entry["NoModify"] == 1
    assert entry["UninstallString"] == f'"{program / "setup" / EXE}" /uninstall' and entry["InstallLocation"] == str(program)
    assert (program / "setup" / EXE).is_file() and (program / "setup" / "kit" / "install.ps1").is_file()
    assert json.loads((program / "installed.json").read_text()) == json.loads(record())
    launch = (program / "launch.pyw").read_text()
    assert 'os.path.join(root, "prediction")' in launch and 'runpy.run_module("reactionnmr"' in launch
    assert (program / "licenses" / "GPL-3.0.txt").is_file() and (program / "ShiftHappens.ico").is_file()
    assert (program / "update-token").read_text() == "stand-in token\n"     # where the app reads it (release.py)
    log = (program / "install.log").read_text(encoding="utf-8")
    assert "Getting Python" in log and "CSP5 is ready" in log and "--- setup_nmrnet" in log
    assert not list(program.glob("setup_*.out"))

    desktop.unlink()                                           # the person took it off the desktop
    again = run(folder, "-NoLaunch")
    assert again.returncode == 0 and "unchanged and were kept" in again.stdout and "uv 0.13.7 is already here" in again.stdout
    assert len((program / "setup-runs").read_text().split()) == 3 and not desktop.exists()
    (program / "prediction" / "csp5" / "model.bin").unlink()   # a model file lost: a repair fetches that model alone
    assert run(folder, "-NoLaunch").returncode == 0 and (program / "setup-runs").read_text().split()[3:] == ["csp5"]
    (folder / "download" / "kit" / "kit.json").write_text(record(nmrnet="n2"))     # a kit with another NMRNet pin
    (folder / "download" / "kit" / "update-token").unlink()
    newer = run(folder, "-NoLaunch")
    assert newer.returncode == 0 and (program / "setup-runs").read_text().split()[4:] == ["nmrnet"]
    assert not (program / "update-token").exists()   # a kit without a token (the public one) takes the earlier private one away

    library = program.parent / "library.json"
    library.write_text("{}")
    (program.parent / "updates" / "9.9.9").mkdir(parents=True)       # the app's downloads of an update
    worker = leftover_worker(folder)
    began = time.monotonic()
    removed = run(folder, "-Uninstall", "-Progress", str(progress))
    assert worker.wait(5) is not None and time.monotonic() - began < 60     # stopped, not waited for 10 min
    assert not (program.parent / "updates").exists()
    assert removed.returncode == 0 and "Credential Manager" in removed.stdout and events(progress)[-1] == {"event": "done"}
    assert not program.exists() and not start_menu.exists() and library.is_file()
    assert not (folder / "Local" / "SHc").exists() and registered(folder) == {}
    assert "nothing was removed" in run(folder, "-Uninstall").stdout


@windows_only
def test_a_model_that_fails_is_tried_again_named_and_a_second_run_carries_on(folder):
    program = folder / "Local" / "Shift Happens" / "program"
    failed = run(folder, "-NoLaunch", "-NoDesktopShortcut", FAKE_SETUP_FAILS="nmrnet")
    assert failed.returncode == 1
    assert ("the NMRNet prediction models could not be downloaded (CSP5, nmrshiftdb2 did finish, and are kept)"
            in failed.stderr)
    assert (program / "setup-runs").read_text().split().count("nmrnet") == 3      # tried three times
    assert "no connection" in (program / "install.log").read_text(encoding="utf-8")
    assert not (program / "installed.json").exists() and registered(folder) == {}
    second = run(folder, "-NoLaunch", "-NoDesktopShortcut")
    assert second.returncode == 0, second.stderr
    assert {path.name for path in (program / "prediction").glob("*.json")} == {"csp5.json", "nmrnet.json", "shiftdb.json"}
    assert not (folder / "Desktop" / "Shift Happens.lnk").exists()


@windows_only
def test_packages_that_cannot_be_compiled_are_installed_without(folder):
    """On one install, uv installed every package, then failed to compile them (Windows error 1224)."""
    program = folder / "Local" / "Shift Happens" / "program"
    result = run(folder, "-NoLaunch", FAKE_UV_COMPILE_FAILS="1")
    assert result.returncode == 0, result.stderr + result.stdout
    installs = [call for call in (folder / "Local" / "SHc.calls").read_text().splitlines() if call.startswith("pip install")]
    assert ["--compile-bytecode" in call for call in installs] == [True, False, True, False]
    assert "--require-hashes --only-binary :all: -r" in installs[1] and "--no-deps" in installs[3]
    log = (program / "install.log").read_text(encoding="utf-8")
    assert "Failed to bytecode-compile" in log and "FAILED" not in log


@windows_only
def test_a_python_that_does_not_start_stops_the_install(folder):
    result = run(folder, "-NoLaunch", FAKE_PYTHON_FAILS="1")
    assert result.returncode == 1 and "the new Python did not start" in result.stderr


@windows_only
def test_a_second_run_at_the_same_time_stops_at_once(folder):
    lock = folder / "Local" / "Shift Happens" / "install.lock"
    lock.parent.mkdir(parents=True)
    with lock.open("w"):
        result = run(folder, "-NoLaunch")
    assert result.returncode == 4 and "already being installed" in result.stderr


@windows_only
def test_cancel_stops_every_download_and_a_first_install_leaves_nothing(folder):
    progress = folder / "progress.jsonl"
    program = folder / "Local" / "Shift Happens" / "program"
    running = subprocess.Popen(command(folder, "-NoLaunch", "-Progress", str(progress)), stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=environment(folder, FAKE_SETUP_SLEEP="60"))
    deadline = time.time() + 60
    while not (program / "nmrnet.pid").exists() and time.time() < deadline:
        time.sleep(0.2)
    pid = int((program / "nmrnet.pid").read_text())
    Path(str(progress) + ".cancel").write_text("")
    assert running.wait(timeout=30) == 3
    assert events(progress)[-1] == {"event": "cancelled"}
    alive = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    assert str(pid) not in alive                                    # the download it had started was stopped
    assert not program.exists() and not (folder / "Local" / "SHc").exists() and registered(folder) == {}
    assert not list((folder / "Roaming").rglob("*.lnk")) and not list((folder / "Desktop").iterdir())


@windows_only
def test_staged_update_then_switch_and_a_failed_switch_puts_the_old_one_back(folder):
    data = folder / "Local" / "Shift Happens"
    assert run(folder, "-NoLaunch").returncode == 0
    (folder / "download" / "kit" / "kit.json").write_text(record("9.9.10", nmrnet="n2"))
    staged = run(folder, "-Stage", "-Progress", str(folder / "stage.jsonl"))
    assert staged.returncode == 0, staged.stderr + staged.stdout
    assert json.loads((data / "program.next" / "installed.json").read_text())["version"] == "9.9.10"
    assert json.loads((data / "program" / "installed.json").read_text())["version"] == "9.9.9"
    assert (data / "program.next" / "setup-runs").read_text().split() == ["nmrnet"]   # only what changed

    failed = run(folder, "-Switch", "-WaitPid", "999999", "-Relaunch", "-Progress", str(folder / "switch.jsonl"),
                 FAKE_PYTHON_FAILS="1")
    assert failed.returncode == 5 and "put back" in failed.stderr
    assert "launched" in [event["event"] for event in events(folder / "switch.jsonl")]    # the old version reopens
    assert json.loads((data / "program" / "installed.json").read_text())["version"] == "9.9.9"
    assert (data / "program.next" / "installed.json").is_file()

    worker = leftover_worker(folder)
    began = time.monotonic()
    switched = run(folder, "-Switch", "-WaitPid", "999999")
    assert switched.returncode == 0, switched.stderr + switched.stdout
    assert worker.wait(5) is not None and time.monotonic() - began < 60 and "leftover" in switched.stdout
    assert json.loads((data / "program" / "installed.json").read_text())["version"] == "9.9.10"
    assert not (data / "program.next").exists() and not (data / "program.old").exists()
    assert "program.next" not in (data / "program" / "env" / "pyvenv.cfg").read_text()
    link = data / "program" / "python" / "cpython-3.13-test"       # uv's junction, made again for the new place
    assert link.is_junction() and Path(os.readlink(link)).parent.parent.name == "program"
    calls = (folder / "Local" / "SHc.calls").read_text().splitlines()
    assert any(call.startswith("venv --allow-existing") for call in calls)
    # the packages' programs in env\Scripts made again for the new place: from uv's cache, and the app's from its wheel
    assert any(call.startswith("--offline pip install") and call.endswith("--reinstall-package numpy") for call in calls)
    assert any("--reinstall-package reactionnmr-bridge" in call and call.endswith(".whl") for call in calls)
    assert registered(folder)["DisplayVersion"] == "9.9.10"


@windows_only
def test_help(folder):
    result = run(folder, "-Help")
    assert result.returncode == 0 and "-Uninstall" in result.stdout
    assert run(folder, "-Stage", "-Uninstall").returncode == 2
