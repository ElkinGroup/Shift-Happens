"""In-app updates, those that need new packages or models included: the app installs them itself and shows progress.

``latest.json``'s ``requires`` against the installation's ``installed.json``
chooses between two routes, both run on a thread by ``UpdateWindow`` with a
bar, MB/s, time left and Cancel:

- the wheel alone (only the app changed): downloaded, checked against its SHA-256 and installed over the running app
  with the kit's uv and no index; the old package is copied aside first and put back when the install fails;
- the kit (packages, Python or models changed): its zip downloaded into ``<data>/updates/<version>``, unpacked, and
  its install script run with no window to build the new program beside the running one (stage). The switch to it
  runs after the window closes, by the same script, which waits for this process to end, puts the old program back
  on any failure and reopens the app; the next start reports how it went.

Downloads resume by byte range, retry with growing waits, wait out a short GitHub rate limit, and stop on Cancel.
Every failure ends in one plain sentence with "Copy details"; the steps are logged to ``<data>/updates/update.log``.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
import errno
import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import zipfile

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
                               QVBoxLayout)

from ... import APP_NAME
from .. import theme
from . import release

WHEEL_LIMIT = 200 * 2 ** 20     # bytes: far above the app's wheel
KIT_LIMIT = 500 * 2 ** 20       # far above a kit (about 54 MB)
WAITS = (1, 2, 5, 10, 20, 30)   # seconds between tries of a download that failed; then it gives up
LONGEST_WAIT = 120              # seconds: a GitHub rate limit that lifts within this is waited out
CANCEL_GRACE = 15.              # seconds the install script has to stop after Cancel before its processes are ended
NEEDS_KIT = ("No solution found", "No matching distribution", "ResolutionImpossible")   # uv's and pip's words
KIT_NAMES = {"windows": "install.ps1", "macos": "install.sh"}
EXIT_WORDS = {2: "The installer could not start.", 4: "Another installation of Shift Happens is running. Let it "
              "finish, then click Update again."}
CHECKOUT = "This copy of the app was not installed from a kit; update it the way it was installed."
OFFLINE = ("GitHub could not be reached to download the update. Check the internet connection and click Update "
           "again; the download continues where it stopped.")
REFUSED = ("This copy's access to updates was refused or has expired; whoever gave you the app can send a new access "
           "file or kit.")
NOT_THERE = "GitHub did not give out the update's file. Click Update again later."


class Cancelled(Exception):
    """The person clicked Cancel."""


class Problem(Exception):
    """What stopped an update: one plain sentence for the person, and the details for Copy details."""

    def __init__(self, sentence: str, details: str = ""):
        super().__init__(sentence)
        self.sentence, self.details = sentence, details


# where things are

def from_kit() -> bool:
    """Whether this copy was installed from a kit (a source checkout is updated with git)."""
    return not (Path(release.__file__).resolve().parents[4] / "pyproject.toml").is_file()


def program() -> Path:
    """The program folder: the environment's parent (both kits)."""
    return Path(sys.prefix).parent


def updates() -> Path:
    """Downloads, unpacked kits, the progress files and the state of an update: beside the program folder."""
    return program().parent / "updates"


def platform_key() -> str:
    """This installation's key in ``requires.packages``: the environment's own architecture on a Mac."""
    if sys.platform == "win32":
        return "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64" if platform.machine() == "arm64" else "macos-x86_64"
    return ""


def kit_key() -> str:
    """This installation's key in ``kits``: one Mac kit serves both chips."""
    return "windows" if sys.platform == "win32" else "macos" if sys.platform == "darwin" else ""


def _log(line: str) -> None:
    try:
        updates().mkdir(parents=True, exist_ok=True)
        with (updates() / "update.log").open("a", encoding="utf-8") as log:
            log.write(f"{datetime.now().isoformat(timespec='seconds')} {line}\n")
    except OSError:
        pass


def _tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def _details(error: BaseException | None = None, *logs: Path) -> str:
    """What Copy details copies: the error, then the end of the app's update log and of the install script's."""
    parts = [f"{APP_NAME} {release.version()}, {platform.platform()}, Python {platform.python_version()}"]
    if error is not None:
        parts.append("".join(traceback.format_exception(error)).strip())
    for path in (updates() / "update.log", *logs):
        if (text := _tail(path)):
            parts.append(f"--- {path}\n{text}")
    return "\n\n".join(parts)


# what the release needs

def installed() -> dict | None:
    """``installed.json``, which the install script writes last after an install that succeeded; None without."""
    try:
        found = json.loads((program() / "installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def needs_kit(found: dict, have: dict | None = None) -> bool:
    """Whether the release needs more than its wheel: a different Python, package pins for this platform or model
    files than ``installed.json`` records, or no record at all (kits before it). A release without ``requires``
    is the wheel alone."""
    need = found.get("requires")
    if not isinstance(need, dict):
        return False
    have = installed() if have is None else have
    if not have:
        return True

    def part(record, name):
        return record.get(name) if isinstance(record.get(name), dict) else {}
    return (need.get("python") != have.get("python")
            or part(need, "packages").get(platform_key()) != part(have, "packages").get(platform_key())
            or any(part(have, "models").get(name) != digest for name, digest in part(need, "models").items()))


def state() -> dict:
    """The kit update waiting for the switch: {"version", "script", "switching", "started"}; {} for none."""
    try:
        found = json.loads((updates() / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _set_state(values: dict | None) -> None:
    path = updates() / "state.json"
    if values:
        updates().mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values), encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def ready() -> str:
    """The version a finished stage waits to switch to at the next restart, or ""."""
    waiting = state() if from_kit() else {}
    return str(waiting.get("version", "")) if waiting and not waiting.get("switching") and release.newer(
        str(waiting.get("version", ""))) and Path(str(waiting.get("script", ""))).is_file() else ""


# downloads

def _sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            checksum.update(block)
    return checksum.hexdigest()


def _patiently(action, seconds: float = 10.):
    """``action()``, tried again for a while when the file is held: antivirus scanners open a new file for a moment."""
    end = time.monotonic() + seconds
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > end:
                raise
            time.sleep(.25)


def _limit_wait(error: urllib.error.HTTPError) -> float | None:
    """Seconds until GitHub's rate limit lifts, when the refusal is that limit; None for any other refusal."""
    headers = error.headers or {}
    if error.code not in (403, 429):
        return None
    after = str(headers.get("Retry-After") or "").strip()
    if after.isdigit():
        return float(after)
    if headers.get("X-RateLimit-Remaining") == "0":
        try:
            return max(0., float(headers.get("X-RateLimit-Reset") or "") - time.time())
        except ValueError:
            return 60.
    return None


def _room(folder: Path, needed: int) -> None:
    """Stop before a download that the disk cannot hold, saying how much is needed."""
    place = folder
    while not place.exists() and place != place.parent:
        place = place.parent
    free = shutil.disk_usage(place).free
    if free < needed:
        raise Problem(f"The update needs about {needed / 1e9:.1f} GB free on this disk and {free / 1e9:.1f} GB are "
                      "free. Free some space and click Update again.")


def download(asset: str, target: Path, sha256: str, size: int, on_bytes, cancel: threading.Event,
             limit: int = KIT_LIMIT) -> Path:
    """Fetch the release asset ``asset`` (an API address) to ``target``: into ``target.part``, resumed by byte range
    from wherever an earlier try stopped, tried again with growing waits while bytes keep arriving, and kept only
    when it has ``size`` bytes and the SHA-256 ``sha256``. ``on_bytes(done)`` gets the progress."""
    if target.is_file() and target.stat().st_size == size and _sha256(target) == sha256:
        on_bytes(size)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if part.is_file() and part.stat().st_size > size:
        part.unlink()           # left by an earlier update: not a beginning of this file
    failures, refetched = 0, False
    while True:
        if cancel.is_set():
            raise Cancelled
        have = part.stat().st_size if part.is_file() else 0
        if have >= size:
            if have == size and _sha256(part) == sha256:
                break
            part.unlink()       # all of it arrived and it is not the published file: once more from the start
            if refetched:
                raise Problem("The downloaded file differs from the one published, so it was not used. Click Update "
                              "again later.")
            refetched, have = True, 0
        began = have
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            token = release.update_token()
            use_api = bool(token) and asset.lower().startswith(release.GITHUB_API.lower())
            opener = (lambda: release._github(asset, token, "application/octet-stream", 30, headers)) if use_api else (
                lambda: release._public_open(asset, 30, headers))
            with opener() as reply:
                if have and reply.status != 206:
                    have = 0    # the server sent the whole file again
                with _patiently(lambda: part.open("ab" if have else "wb")) as kept:
                    on_bytes(have)
                    while block := reply.read(1 << 16):
                        if cancel.is_set():
                            raise Cancelled
                        kept.write(block)
                        have += len(block)
                        if have > limit:
                            raise Problem("The download was far larger than the update, so it was not used.")
                        on_bytes(have)
            continue
        except urllib.error.HTTPError as error:
            if error.code == 416:           # the part is no longer a beginning of the file
                part.unlink(missing_ok=True)
            wait = _limit_wait(error)
            if wait is not None:
                _log(f"GitHub's rate limit: {wait:.0f} s to wait")
                if wait > LONGEST_WAIT:
                    raise Problem(f"GitHub's limit on update downloads for this copy is reached for now. Click Update "
                                  f"again in about {max(1, round(wait / 60))} minutes; the download continues where it "
                                  "stopped.", _details(error)) from None
                if cancel.wait(wait + 1):
                    raise Cancelled from None
                continue
            if error.code in release.REFUSED:   # with no token nobody's access was refused: the file is not there
                raise Problem(REFUSED if use_api else NOT_THERE, _details(error)) from None
            reason = error
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise Problem("The disk filled up during the download. Free some space and click Update again; the "
                              "download continues where it stopped.", _details(error)) from None
            reason = error
        except http.client.HTTPException as error:   # a connection dropped in the middle of a reply
            reason = error
        have = part.stat().st_size if part.is_file() else 0
        failures = 0 if have > began else failures + 1
        _log(f"download of {target.name} interrupted at {have} of {size} bytes: {reason!r}")
        if failures > len(WAITS):
            raise Problem(OFFLINE, _details(reason))
        if failures and cancel.wait(WAITS[failures - 1]):
            raise Cancelled
    _patiently(lambda: os.replace(part, target))
    return target


def _bytes(emit, size: int):
    """A download's byte counts as progress events, at most ten a second and always the last."""
    last = [0.]

    def report(done):
        if done >= size or time.monotonic() - last[0] >= .1:
            last[0] = time.monotonic()
            emit({"event": "progress", "done": done})
    return report


# the wheel route

def _install_command(wheel: Path) -> list[str] | None:
    """What installs ``wheel`` over the running app with no index (``--no-index``): its requirements must be met by the
    packages already installed, which stay as they are, so a wheel that needs a newer or a new package fails before
    anything changes. The kit's own uv (both kits put it in the program folder above the environment; the
    environment has no pip), else the environment's pip; None in an environment with neither."""
    python = Path(sys.prefix) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(python if python.is_file() else sys.executable)
    uv = program() / "uv" / ("uv.exe" if os.name == "nt" else "uv")
    if uv.is_file():
        return [str(uv), "pip", "install", "--python", python, "--no-index", "--no-cache", "--reinstall-package",
                release.DISTRIBUTION, str(wheel)]
    if importlib.util.find_spec("pip") is not None:
        return [python, "-m", "pip", "install", "--no-index", "--no-cache-dir", "--disable-pip-version-check",
                str(wheel)]
    return None


def _package() -> tuple[Path, list[str]]:
    """Where the app's package is installed and its top-level files and folders (the package and its dist-info)."""
    found = importlib.metadata.distribution(release.DISTRIBUTION)
    tops = sorted({Path(str(name)).parts[0] for name in found.files or () if not str(name).startswith("..")})
    return Path(found.locate_file("")), tops


def _clean_env() -> dict:
    """A Python or conda set up elsewhere on this computer must reach no install, nor uv's own settings."""
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV") and not key.startswith("CONDA_")}
    return dict(env, UV_NO_CONFIG="1")


def _install_wheel(wheel: Path, version: str) -> None:
    """Install ``wheel`` over the running app; on any failure put the old package back as it was."""
    command = _install_command(wheel)
    if command is None:
        raise Problem("This copy of the app has no installer for updates. Install the new kit instead.")
    root, tops = _package()
    if not tops:        # nothing to put back on a failure: leave it to the kit, which replaces the whole program
        raise Problem("This copy's files could not be listed, so nothing was changed. Install the new kit instead.")
    kept = Path(tempfile.mkdtemp(prefix="shift-happens-previous-"))
    try:
        for top in tops:
            source = root / top
            if source.is_dir():
                shutil.copytree(source, kept / top)
            elif source.is_file():
                shutil.copy2(source, kept / top)
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=900, env=_clean_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            said, failed = done.stdout + done.stderr, done.returncode
        except (OSError, subprocess.SubprocessError) as error:
            said, failed = repr(error), True
        _log(f"wheel install of {version}: exit {'error' if failed is True else failed}\n{said.strip()}")
        if not failed:
            return
        for top in [*tops, *(path.name for path in root.glob(f"{release.DISTRIBUTION.replace('-', '_')}-*.dist-info"))]:
            target = root / top
            _patiently(lambda: shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True))
        for top in tops:
            if (kept / top).is_dir():
                shutil.copytree(kept / top, root / top)
            elif (kept / top).is_file():
                shutil.copy2(kept / top, root / top)
        if any(words in said for words in NEEDS_KIT):
            raise Problem(f"{APP_NAME} {version} needs packages this copy does not have, so nothing was changed. Click "
                          "Update again later, or install it from a new kit.", _details())
        raise Problem(f"{APP_NAME} {version} could not be installed, so the version you have was kept.", _details())
    finally:
        shutil.rmtree(kept, ignore_errors=True)


def _allowed_asset(asset: str) -> bool:
    low = asset.lower()
    pub_repo = getattr(release, "PUBLIC_UPDATE_REPOSITORY", "")
    return (low.startswith(f"{release._releases()}/assets/".lower())
            or low.startswith(f"{release._web_releases()}/download/v".lower())
            or (bool(pub_repo)
                and low.startswith(f"{release._web_releases(repository=pub_repo)}/download/v".lower())))


def _wheel_route(found: dict, emit, cancel: threading.Event) -> None:
    name, digest, asset = str(found.get("wheel", "")), str(found.get("sha256", "")).lower(), str(found.get("asset", ""))
    size = found.get("size")
    if not (re.fullmatch(r"reactionnmr_bridge-[0-9][A-Za-z0-9.+]*-py3-none-any\.whl", name)
            and re.fullmatch(r"[0-9a-f]{64}", digest) and isinstance(size, int) and 0 < size <= WHEEL_LIMIT
            and _allowed_asset(asset)):
        raise Problem("The release does not name the app's file and its checksum, so nothing was installed.")
    folder = updates() / found["version"]
    _room(folder, 3 * size + 100 * 2 ** 20)
    emit({"event": "step", "index": 1, "count": 2, "title": f"Downloading {APP_NAME} {found['version']}", "total": size})
    wheel = download(asset, folder / name, digest, size, _bytes(emit, size), cancel,
                     WHEEL_LIMIT)
    if cancel.is_set():
        raise Cancelled
    emit({"event": "step", "index": 2, "count": 2, "title": "Installing it", "total": 0})
    _install_wheel(wheel, found["version"])
    shutil.rmtree(folder, ignore_errors=True)


# the kit route

def installer_command(script: Path, *, stage: bool = False, switch: bool = False, wait_pid: int | None = None,
                      relaunch: bool = False, progress: Path | None = None) -> list[str]:
    """The install script's command with no window: PowerShell's switches on Windows
    (``-Stage``, ``-WaitPid``), the Mac script's options elsewhere (``--stage``, ``--wait-pid``)."""
    windows = script.suffix.lower() == ".ps1"

    def flag(name):
        return "-" + "".join(word.title() for word in name.split("-")) if windows else "--" + name
    arguments = [flag(name) for name, on in (("stage", stage), ("switch", switch)) if on]
    if wait_pid is not None:
        arguments += [flag("wait-pid"), str(wait_pid)]
    if relaunch:
        arguments.append(flag("relaunch"))
    if progress is not None:
        arguments += [flag("progress"), str(progress)]
    if windows:
        shell = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                "-File", str(script), *arguments]
    return ["/bin/bash", str(script), *arguments]


def read_progress(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    """The progress events written to ``path`` after byte ``offset``, complete lines only, and the offset after them.
    A line that is not a JSON object (or a byte-order mark before one) is skipped."""
    try:
        with path.open("rb") as file:
            file.seek(offset)
            data = file.read()
    except OSError:
        return [], offset
    complete = data[:data.rfind(b"\n") + 1]
    events = []
    for line in complete.decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line.lstrip("\ufeff"))
        except ValueError:
            continue
        if isinstance(event, dict) and isinstance(event.get("event"), str):
            events.append(event)
    return events, offset + len(complete)


def _end_tree(process: subprocess.Popen) -> None:
    """End the install script and everything it started (uv, curl, Python)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            pass
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()


def run_installer(command: list[str], progress: Path, on_event, cancel: threading.Event) -> tuple[int, dict]:
    """Run the install script with no window, pass on each progress event, ask it to stop on Cancel (and end it
    ``CANCEL_GRACE`` s later); its exit code and its last ``done``/``error``/``cancelled`` event."""
    progress.unlink(missing_ok=True)
    stop = progress.with_name(progress.name + ".cancel")
    stop.unlink(missing_ok=True)
    with progress.with_suffix(".out").open("wb") as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   cwd=str(progress.parent), env=_clean_env(), start_new_session=os.name != "nt",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        offset, last, asked = 0, {}, None
        while True:
            code = process.poll()
            events, offset = read_progress(progress, offset)
            for event in events:
                if event["event"] in ("done", "error", "cancelled"):
                    last = event
                on_event(event)
            if code is not None:
                return code, last
            if cancel.is_set() and asked is None:
                stop.touch()
                asked = time.monotonic()
            if asked is not None and time.monotonic() - asked > CANCEL_GRACE:
                _end_tree(process)
                return 3, {"event": "cancelled"}
            time.sleep(.2)


def _unpack(archive: Path, folder: Path) -> Path:
    """Unpack the kit into ``folder`` afresh; the install script within it."""
    shutil.rmtree(folder, ignore_errors=True)
    with zipfile.ZipFile(archive) as kit:
        for member in kit.namelist():
            if member.startswith(("/", "\\")) or ".." in Path(member).parts:
                raise Problem("The downloaded kit holds a file outside its folder, so it was not used.")
        kit.extractall(folder)
    name = KIT_NAMES[kit_key()]
    # anywhere in the kit, the shallowest first: the Mac kit keeps it in "Install Shift Happens.app/Contents/Resources"
    found = sorted(folder.rglob(name), key=lambda path: (len(path.parts), str(path)))
    if not found:
        raise Problem("The downloaded kit has no installer, so nothing was installed. Click Update again later.")
    return found[0]


def _kit_route(found: dict, emit, cancel: threading.Event) -> None:
    kit = (found.get("kits") or {}).get(kit_key()) if isinstance(found.get("kits"), dict) else None
    asset = str(found.get("kit_asset", ""))
    if not (isinstance(kit, dict) and re.fullmatch(r"ShiftHappens-(windows|macos)-kit\.zip", str(kit.get("name", "")))
            and re.fullmatch(r"[0-9a-f]{64}", str(kit.get("sha256", ""))) and isinstance(kit.get("size"), int)
            and 0 < kit["size"] <= KIT_LIMIT and _allowed_asset(asset)):
        raise Problem("The release has no kit for this computer, so nothing was installed.")
    folder = updates() / found["version"]
    _room(folder, 3 * kit["size"])
    count = [None]          # the steps: this download, then the install script's

    def step(event):
        if event.get("event") == "step":
            count[0] = 1 + int(event.get("count") or 0) or None
            event = dict(event, index=1 + int(event.get("index") or 0), count=count[0])
        emit(event)
    emit({"event": "step", "index": 1, "count": None, "title": "Downloading the installer", "total": kit["size"]})
    archive = download(asset, folder / kit["name"], kit["sha256"], kit["size"],
                       _bytes(emit, kit["size"]), cancel)
    script = _unpack(archive, folder / "kit")
    if cancel.is_set():
        raise Cancelled
    _log(f"stage of {found['version']} with {script}")
    progress = folder / "stage.jsonl"
    try:
        code, last = run_installer(installer_command(script, stage=True, progress=progress), progress, step, cancel)
    except OSError as error:
        raise Problem("The installer could not be started, so nothing was changed.", _details(error)) from None
    logs = (program().parent / "program.next" / "install.log", progress.with_suffix(".out"))
    _log(f"stage of {found['version']}: exit {code}")
    if code == 3 or (cancel.is_set() and code):
        raise Cancelled
    if code:
        sentence = str(last.get("message") or "") if last.get("event") == "error" else ""
        raise Problem(sentence or EXIT_WORDS.get(code) or "The installer stopped before it finished, so nothing was "
                      "changed. Click Update again; it continues where it stopped.", _details(None, *logs))
    _set_state({"version": found["version"], "script": str(script), "switching": False})


def perform(found: dict, emit, cancel: threading.Event) -> str:
    """Install the release ``found`` (``release.fetch_latest``'s); "wheel" or "kit", the route taken. Raises
    Problem, or Cancelled. Only one update runs at a time on this computer (a lock beside the downloads)."""
    if not from_kit():
        raise Problem(CHECKOUT)
    if not release.newer(str(found.get("version", ""))):
        raise Problem(f"{APP_NAME} {release.version()} is already the latest version.")
    updates().mkdir(parents=True, exist_ok=True)
    lock = (updates() / "update.lock").open("a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Problem("Another window of Shift Happens is installing this update. Let it finish.") from None
        route = "kit" if needs_kit(found) else "wheel"
        _log(f"update to {found['version']} by the {route}")
        (_kit_route if route == "kit" else _wheel_route)(found, emit, cancel)
        _log(f"update to {found['version']} ready")
        return route
    finally:
        lock.close()        # closing releases the lock


# the switch, after the window closes

_switch_started = False


def start_switch(relaunch: bool) -> bool:
    """Start the install script's switch to the staged program, detached: it waits for this process to end. False
    when no stage is waiting or the script could not be started."""
    global _switch_started
    waiting = state()
    if _switch_started or not ready():
        return False
    folder = updates() / waiting["version"]
    progress = folder / "switch.jsonl"
    progress.unlink(missing_ok=True)
    command = installer_command(Path(waiting["script"]), switch=True, wait_pid=os.getpid(), relaunch=relaunch,
                                progress=progress)
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   cwd=str(updates()), env=_clean_env())       # never the program folder, which it renames
    try:
        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            try:        # outlive a job object the app was started in
                subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options)
            except OSError:
                subprocess.Popen(command, creationflags=flags, **options)
        else:
            subprocess.Popen(command, start_new_session=True, **options)
    except OSError as error:
        _log(f"switch to {waiting['version']} could not start: {error!r}")
        return False
    _switch_started = True
    _set_state(dict(waiting, switching=True, started=time.time()))
    _log(f"switch to {waiting['version']} started ({'reopening' if relaunch else 'on quit'})")
    return True


def finish_when_closed() -> None:
    """Later: the switch runs once the app quits, without reopening it."""
    app = QApplication.instance()
    if app is not None and not getattr(app, "_switch_on_quit", False):
        app._switch_on_quit = True
        app.aboutToQuit.connect(lambda: start_switch(relaunch=False))


def restart(window) -> bool:
    """Close ``window`` (it may ask about unsaved work and stay open: then False) and start the new version: through
    the switch after a kit update, else as the app's launcher does."""
    if not window.close():
        return False
    if not start_switch(relaunch=True):
        release.relaunch()
    QApplication.quit()
    return True


def after_restart() -> Problem | None:
    """At start: tidy up after a switch that worked, or the Problem of one that did not; None while it still runs."""
    if not from_kit():
        return None
    waiting = state()
    if not waiting.get("switching"):
        return None
    version = str(waiting.get("version", ""))
    folder = updates() / version
    events, _ = read_progress(folder / "switch.jsonl")
    last = next((event for event in reversed(events) if event["event"] in ("done", "error", "cancelled")), None)
    if not release.newer(version):          # this is the new version: the switch worked
        _set_state(None)
        shutil.rmtree(folder, ignore_errors=True)
        _log(f"switched to {version}")
        return None
    if last is None and time.time() - float(waiting.get("started") or 0) < 900:
        return None                         # still switching (it waits up to 10 min for every window to close)
    _set_state(None)
    said = str(last.get("message") or "") if last and last["event"] == "error" else ""
    _log(f"switch to {version} failed: {said or 'no word from the installer'}")
    return Problem(f"The update to {version} could not be finished, so {APP_NAME} {release.version()} is still "
                   f"installed and works as before. {said or 'Click Update to try again.'}",
                   _details(None, folder / "switch.jsonl", program() / "install.log"))


# the window

def explain(parent, title: str, problem: Problem) -> QMessageBox:
    """One plain sentence, with "Copy details" for whoever helps."""
    box = QMessageBox(QMessageBox.Icon.Warning, title, problem.sentence, parent=parent)
    copy = box.addButton("Copy details", QMessageBox.ButtonRole.ActionRole)
    copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(problem.details or problem.sentence))
    box.addButton(QMessageBox.StandardButton.Close)
    box.details = problem.details
    box.open()
    return box


class _Events(QObject):
    event = Signal(dict)


def _megabytes(count: float) -> str:
    return f"{count / 1e6:.0f} MB" if count >= 10e6 else f"{count / 1e6:.1f} MB"


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"about {max(5, round(seconds / 5) * 5):.0f} s"
    if seconds < 3600:
        return f"about {round(seconds / 60):.0f} min"
    return f"about {seconds / 3600:.1f} h"


class UpdateWindow(QDialog):
    """The update, start to finish: each step with a bar, MB/s and time left, and Cancel; then Restart now or Later,
    or the plain sentence of what stopped it with Copy details. ``installed`` is emitted with the new version once it
    waits for a restart."""
    installed = Signal(str)

    def __init__(self, found: dict, parent=None):
        super().__init__(parent)
        self.found, self.route, self.problem = found, "", None
        self.setWindowTitle(f"Updating {APP_NAME}")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.GUTTER, theme.GUTTER, theme.GUTTER, theme.PAD)
        layout.setSpacing(theme.GAP)
        self.heading = theme.set_role(QLabel(f"Updating to {APP_NAME} {found.get('version', '')}"), "sectionTitle")
        self.step = QLabel("Starting…")
        self.step.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 0)
        self.detail = theme.set_role(QLabel(" "), "muted")
        for widget in (self.heading, self.step, self.bar, self.detail):
            layout.addWidget(widget)
        buttons = QHBoxLayout()
        self.copy = theme.set_role(QPushButton("Copy details"), "secondary")
        self.copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.problem.details or self.problem.sentence))
        self.later = theme.set_role(QPushButton("Later"), "secondary")
        self.later.clicked.connect(self._later)
        self.action = theme.set_role(QPushButton("Cancel"), "secondary")
        self.action.clicked.connect(self._act)
        buttons.addWidget(self.copy)
        buttons.addStretch(1)
        buttons.addWidget(self.later)
        buttons.addWidget(self.action)
        layout.addLayout(buttons)
        self.copy.hide()
        self.later.hide()
        self.cancel, self.phase = threading.Event(), "running"
        self.total, self.samples = 0, deque()
        self.events = _Events(self)
        self.events.event.connect(self._event)
        self.thread = threading.Thread(target=self._work, name="update", daemon=True)
        self.thread.start()

    def _work(self):
        emit = self.events.event.emit
        try:
            emit({"event": "ready", "route": perform(self.found, emit, self.cancel)})
        except Cancelled:
            emit({"event": "cancelled"})
        except Problem as problem:
            emit({"event": "problem", "sentence": problem.sentence, "details": problem.details})
        except Exception as error:      # anything unforeseen still ends in a sentence, not a stuck window
            _log(f"update stopped: {error!r}")
            emit({"event": "problem", "sentence": "The update stopped unexpectedly, so the version you have was kept. "
                  "Click Update to try again.", "details": _details(error)})

    def _event(self, event: dict):
        kind = event.get("event")
        if kind == "step":
            index, count = event.get("index"), event.get("count")
            self.step.setText((f"Step {index} of {count}: " if index and count else "") + str(event.get("title", "")))
            self.total = int(event.get("total") or 0)
            self.samples.clear()
            self.bar.setRange(0, 1000 if self.total else 0)
            self.bar.setValue(0)
            self.detail.setText(" ")
        elif kind == "progress":
            self._progress(event)
        elif kind == "error" and event.get("message"):
            self.detail.setText(str(event["message"]))
        elif kind == "ready":
            self.route, self.phase = event["route"], "ready"
            self.heading.setText(f"{APP_NAME} {self.found['version']} is ready")
            self.step.setText("Restart the app to use it. Your experiments and settings stay as they are.")
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
            self.detail.setText(" ")
            self.action.setText("Restart now")
            theme.set_role(self.action, "primary")
            self.later.show()
            self.adjustSize()           # room for the wrapped sentence
            self.installed.emit(self.found["version"])
        elif kind == "cancelled":
            self.phase = "done"
            self.reject()
        elif kind == "problem":
            self.phase, self.problem = "done", Problem(event["sentence"], event.get("details", ""))
            self.heading.setText("The update was not installed")
            self.step.setText(event["sentence"])
            self.bar.hide()
            self.detail.hide()
            self.copy.show()
            self.action.setText("Close")
            self.adjustSize()

    def _progress(self, event: dict):
        if "fraction" in event:
            self.bar.setRange(0, 1000)
            self.bar.setValue(round(1000 * min(1., max(0., float(event["fraction"])))))
            return
        done, now = float(event.get("done") or 0), time.monotonic()
        if not self.total:
            self.detail.setText(_megabytes(done))
            return
        self.bar.setValue(round(1000 * min(1., done / self.total)))
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > 5:
            self.samples.popleft()
        words = [f"{_megabytes(done)} of {_megabytes(self.total)}"]
        first, elapsed = self.samples[0][1], now - self.samples[0][0]
        if elapsed >= 1 and done > first:
            rate = (done - first) / elapsed
            words += [f"{rate / 1e6:.1f} MB/s", f"{_duration((self.total - done) / rate)} left"]
        self.detail.setText(" · ".join(words))

    def _act(self):
        if self.phase == "running":
            self.cancel.set()
            self.action.setEnabled(False)
            self.step.setText("Canceling…")
        elif self.phase == "ready":
            self.accept()
            restart(self.parent().window() if self.parent() is not None else self)
        else:
            self.reject()

    def _later(self):
        if self.route == "kit":
            finish_when_closed()
        self.accept()

    def reject(self):
        if self.phase == "running":     # Escape or the close box while it runs: Cancel
            self._act()
            return
        if self.phase == "ready" and self.route == "kit":
            finish_when_closed()
        super().reject()
