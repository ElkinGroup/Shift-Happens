"""What a released app needs inside it: About, a check for a newer version, and a crash handler.

- ``AboutDialog``: the logo, the version (``pyproject.toml``'s, which the kits are named with), the build's
  commit, the prediction models found, and the guide, acknowledgements and licenses.
- Updates (people who have the app installed update it with a button on the start screen): the latest release of
  the repository ``UPDATE_REPOSITORY``, read without a token from GitHub's public release download addresses. A
  read-only token is optional (a kit made with ``make_kit.py --update-token-file`` carries one; its install script
  puts it beside the program's environment; ``SHIFT_HAPPENS_UPDATE_TOKEN`` overrides it): with one, GitHub's API is
  read instead. The release's ``latest.json`` asset names the app's wheel and the kit, their SHA-256, the notes and
  what the release needs installed (``packaging/release/make_update.py`` publishes them). It is
  read at most once a day at start and from About, with no identifier or usage data. The start screen offers it;
  ``update.py`` installs it.
- ``first_run`` and ``greet``: the first window after a fresh install says what to do first, once; a later start
  reports an update that could not be finished.
- ``install_crash_handler``: an unexpected error is written to ``errors.log`` and shown in a plain message with "Copy
  details", instead of passing unseen; a fatal one leaves its stack in ``crash.log``.
"""
from __future__ import annotations

from datetime import date, datetime
import faulthandler
import functools
import http.client
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import traceback
import urllib.error
import urllib.request

from PySide6.QtCore import (QObject, QSettings, QStandardPaths, Qt, QUrl, Signal)
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout)

from ... import APP_NAME, UPDATE_REPOSITORY
from .. import theme

DISTRIBUTION = "reactionnmr-bridge"
UPDATE_SETTING, UPDATE_DAY, UPDATE_FOUND = "check_updates", "update_checked_on", "update_found"
LOOKUP_SETTING = "look_up_known_compounds"
GITHUB_API = "https://api.github.com"
GITHUB_WEB = "https://github.com"
TOKEN_FILE = "update-token"     # beside the program's environment, where private kits' install scripts put it
REFUSED = (401, 403, 404)       # GitHub's answers to a token that expired, was revoked or never reached the repository
WELCOMED = "welcomed"


# version and build

def version() -> str:
    """The app's version: ``pyproject.toml``'s, which the kits are named with. A source checkout reads the file itself
    (an installed copy of the package's metadata can be older: the cluster's was); an installed kit reads its
    package's metadata."""
    project = Path(__file__).resolve().parents[4] / "pyproject.toml"
    if project.is_file():
        import tomllib
        try:
            return tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
        except (OSError, ValueError, KeyError):
            pass
    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def version_line() -> str:
    """For a quiet corner of the start screen."""
    return f"Version {version()}"


def _build_info() -> dict:
    """``build_info.json`` in the package, which the kit's builder writes (``make_delivery.app_wheel``); {} without."""
    try:
        found = json.loads((Path(__file__).resolve().parents[2] / "build_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


@functools.cache
def build_commit() -> str:
    """The commit the program was made from: ``build_info.json``'s in an installed kit, else the source checkout's
    own, else "unknown". Asked once (``git`` held About's first opening 140 ms), on a thread as the window is made."""
    if _build_info().get("commit"):
        return str(_build_info()["commit"])[:12]
    try:
        done = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return f"{done.stdout.strip()} (source checkout)" if done.returncode == 0 and done.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def models() -> list[tuple[str, str]]:
    """(name, what is installed) for each shift predictor; read-only, nothing is run."""
    try:
        from ...adapters.combined import combined_runtime_status
        found = combined_runtime_status().get("models", {})
    except Exception as error:      # About must open whatever the prediction files are like
        return [("Prediction", f"could not be inspected ({type(error).__name__})")]
    rows = []
    for name, state in found.items():
        if not state.get("available"):
            rows.append((name, "not installed"))
            continue
        detail = state.get("model") or (f"database revision {state['database_revision']}" if state.get("database_revision")
                                        else "installed")
        rows.append((name, detail))
    return rows


def _beside_program(name: str) -> Path | None:
    """A file the install kits put with the program (the licenses): in the program folder above its environment, or
    packaging/ in a source checkout."""
    places = [Path(sys.prefix).parent, Path(__file__).resolve().parents[4] / "packaging"]
    return next((place / name for place in places if (place / name).exists()), None)


def open_user_guide(parent=None) -> bool:
    """Open the user guide (``guide``: package data, in the default browser); when it cannot be opened,
    say where the file is."""
    from .guide import guide_path, open_guide
    if open_guide():
        return True
    QMessageBox.information(parent, "User guide", f"The user guide could not be opened. It is the file {guide_path()}.")
    return False


def _data_folder() -> Path:
    own = os.environ.get("SHIFT_HAPPENS_SETTINGS")
    folder = Path(own) if own else Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def errors_log() -> Path:
    return _data_folder() / "errors.log"


def _settings():
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


# updates

def update_token() -> str:
    """The read-only token for ``UPDATE_REPOSITORY``'s releases: ``SHIFT_HAPPENS_UPDATE_TOKEN``, else the file the
    kit's install script put beside the program's environment; "" (no check at all) in a source checkout, in a kit
    built without one, and for anything that is not a token's characters (it goes into a request header)."""
    token = os.environ.get("SHIFT_HAPPENS_UPDATE_TOKEN", "").strip()
    if not token:
        try:
            token = (Path(sys.prefix).parent / TOKEN_FILE).read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            return ""
    return token if re.fullmatch(r"[A-Za-z0-9_]{1,255}", token) else ""


def _releases(api: str = "") -> str:
    """The API address of ``UPDATE_REPOSITORY``'s releases."""
    return f"{(api or GITHUB_API).rstrip('/')}/repos/{UPDATE_REPOSITORY}/releases"


def _web_releases(web: str = "", repository: str = "") -> str:
    """The public web download base of ``UPDATE_REPOSITORY``'s releases (no API token or rate limit)."""
    return f"{(web or GITHUB_WEB).rstrip('/')}/{repository or UPDATE_REPOSITORY}/releases"


def _retire_token_file() -> None:
    """Remove a leftover private update-token file once a public release succeeds."""
    if os.environ.get("SHIFT_HAPPENS_UPDATE_TOKEN", "").strip():
        return
    try:
        (Path(sys.prefix).parent / TOKEN_FILE).unlink(missing_ok=True)
    except OSError:
        pass


def _fetch_public_latest(timeout: float = 5., web: str = "", repository: str = "") -> dict:
    """Read ``.../releases/latest/download/latest.json`` directly from GitHub's public release CDN."""
    from .update import kit_key
    base_web = _web_releases(web, repository)
    with _public_open(f"{base_web}/latest/download/latest.json", timeout) as reply:
        found = json.loads(reply.read(65536).decode("utf-8"))
    if not isinstance(found, dict) or not isinstance(found.get("version"), str):
        raise ValueError("The release file has no version.")
    ver = found["version"]
    if not re.fullmatch(r"[0-9][A-Za-z0-9.+_-]*", ver):
        raise ValueError("The release file has an invalid version.")
    wheel_name = str(found.get("wheel", ""))
    if not wheel_name or "/" in wheel_name or "\\" in wheel_name:
        raise ValueError("The release has no wheel.")
    kit = (found.get("kits") or {}).get(kit_key()) if isinstance(found.get("kits"), dict) else None
    kit_name = str(kit.get("name", "")) if isinstance(kit, dict) else ""
    if "/" in kit_name or "\\" in kit_name:
        kit_name = ""
    dl_base = f"{base_web}/download/v{ver}"
    return dict(found, asset=f"{dl_base}/{wheel_name}", kit_asset=f"{dl_base}/{kit_name}" if kit_name else "")


def _public_open(url: str, timeout: float, headers: dict | None = None):
    """Open a public GitHub release download URL without an Authorization header or API quota."""
    request = urllib.request.Request(url, headers={"User-Agent": APP_NAME, **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def _github(url: str, token: str, accept: str, timeout: float, headers: dict | None = None):
    """An open GitHub API reply. The token goes in an unredirected header: an asset's download answers with a redirect
    to a signed address on another host, which must not receive it (urllib copies ordinary headers, such as a byte
    ``Range`` in ``headers``, to a redirect)."""
    request = urllib.request.Request(url, headers={"User-Agent": APP_NAME, "Accept": accept,
                                                   "X-GitHub-Api-Version": "2022-11-28", **(headers or {})})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=timeout)


def _log(line: str) -> None:
    try:
        with errors_log().open("a", encoding="utf-8") as log:
            log.write(f"{datetime.now().isoformat(timespec='seconds')} {line}\n")
    except OSError:
        pass


BEFORE_FINAL = {"dev": 0, "a": 1, "alpha": 1, "b": 2, "beta": 2, "c": 3, "rc": 3, "pre": 3, "preview": 3}


def _order(text: str) -> tuple:
    """A version as a place in the order of releases, () for a text without a number: its numbers ("1.0" is
    "1.0.0"), then whether it comes before the final version of those numbers (a development version, alpha, beta
    or release candidate: "1.0.1rc1" is earlier than "1.0.1") or is that version or later ("1.0.1.post1"), then the
    numbers after that."""
    found = re.match(r"\D*?(\d+(?:\.\d+)*)[-_.]?([A-Za-z]*)(.*)", str(text))
    if not found:
        return ()
    numbers = [int(part) for part in found.group(1).split(".")]
    while len(numbers) > 1 and not numbers[-1]:
        numbers.pop()
    return (tuple(numbers), BEFORE_FINAL.get(found.group(2).lower(), max(BEFORE_FINAL.values()) + 1),
            tuple(int(part) for part in re.findall(r"\d+", found.group(3))))


def newer(latest: str, current: str | None = None) -> bool:
    """Whether ``latest`` is a later version than this one (numbers compared in order: 0.10 is later than 0.9; a
    release candidate is earlier than its final version)."""
    current = current or version()
    return bool(_order(latest)) and _order(latest) > _order(current)


def checks_on() -> bool:
    """Whether the start-up check runs: enabled in settings, and either a kit install (public) or a token is set."""
    from . import update
    return bool(_settings().value(UPDATE_SETTING, True, type=bool)) and (bool(update_token()) or update.from_kit())


def set_checks(on: bool) -> None:
    _settings().setValue(UPDATE_SETTING, bool(on))


def lookups_on() -> bool:
    """Whether listed structures' InChIKeys are sent to PubChem after an analysis (``known_compounds``): only once
    the chemist said yes, to the question (``ask_about_lookups``) or in About."""
    return _settings().value(LOOKUP_SETTING, False, type=bool)


def lookups_asked() -> bool:
    return _settings().contains(LOOKUP_SETTING)


def set_lookups(on: bool) -> None:
    _settings().setValue(LOOKUP_SETTING, bool(on))


LOOKUP_QUESTION = ("Shift Happens can mark the listed compounds that are already known, in a paper or a patent, by "
                   "asking PubChem after each analysis.\n\nOnly each structure's InChIKey is sent: a 27-letter hash. "
                   "A compound nobody registered cannot be recovered from it; a registered one is identified by it. "
                   "The answers are kept on this computer.\n\nYou can change this later in Options > About.")
_question = None   # the question while it is open, so a second refresh does not put it again


def ask_about_lookups(parent, then) -> None:
    """Put the PubChem question, once per computer; after the answer is kept, ``then()`` runs. Closing the box
    counts as no. Not modal: the window takes clicks, drags and the wheel while it is open (``QDialog.open`` would
    make it window-modal and block them)."""
    global _question
    if _question is not None:
        return
    box = QMessageBox(QMessageBox.Icon.Question, "Look up known compounds?", "Look up known compounds in PubChem?",
                      parent=parent)
    box.setInformativeText(LOOKUP_QUESTION)
    yes = box.addButton("Ask PubChem", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Don't ask", QMessageBox.ButtonRole.RejectRole)

    def answered(_code):
        global _question
        _question = None
        set_lookups(box.clickedButton() is yes)
        then()
    box.finished.connect(answered)
    _question = box
    box.setWindowModality(Qt.WindowModality.NonModal)
    box.show()


def fetch_latest(token: str = "", api: str = "", timeout: float = 5., web: str = "") -> dict:
    """The latest release's ``latest.json`` as a dict, with ``asset`` and ``kit_asset`` added.

    With a token (private releases), reads GitHub's API and asset endpoints. Without a token (public releases),
    reads ``.../releases/latest/download/latest.json`` directly from GitHub's release CDN with zero API rate limit.
    If a leftover ``update-token`` file from an older private install is refused or expired on a public repository,
    automatically falls back to the tokenless public release CDN and retires the stale token file.
    """
    explicit_token = bool(token) or bool(os.environ.get("SHIFT_HAPPENS_UPDATE_TOKEN", "").strip())
    token = token or update_token()
    from .update import kit_key
    if not token:
        return _fetch_public_latest(timeout, web)
    releases = _releases(api)
    try:
        with _github(f"{releases}/latest", token, "application/vnd.github+json", timeout) as reply:
            published = json.loads(reply.read(1 << 20).decode("utf-8"))
    except urllib.error.HTTPError as error:
        if not explicit_token and error.code in REFUSED:
            try:
                public = _fetch_public_latest(timeout, web)
            except (OSError, ValueError):
                raise error
            _retire_token_file()
            return public
        raise
    if not isinstance(published, dict):
        raise ValueError("The release could not be read.")
    assets = {str(asset.get("name")): str(asset.get("url") or "") for asset in published.get("assets") or ()
              if isinstance(asset, dict)}

    def asset(name: str) -> str:
        """An asset's API address; the token goes to no other place."""
        address = assets.get(name, "")
        if not address.lower().startswith(f"{releases}/assets/".lower()):
            raise ValueError(f"The release has no {name or 'wheel'}.")
        return address
    with _github(asset("latest.json"), token, "application/octet-stream", timeout) as reply:
        found = json.loads(reply.read(65536).decode("utf-8"))
    if not isinstance(found, dict) or not isinstance(found.get("version"), str):
        raise ValueError("The release file has no version.")
    if published.get("tag_name") != f"v{found['version']}":
        raise ValueError("The release's tag and its latest.json name different versions.")
    kit = (found.get("kits") or {}).get(kit_key()) if isinstance(found.get("kits"), dict) else None
    kit_asset = assets.get(str(kit.get("name", ""))) if isinstance(kit, dict) else ""
    return dict(found, asset=asset(str(found.get("wheel", ""))), kit_asset=kit_asset or "")


def available() -> dict | None:
    """The newer version the last check found, kept across starts (a second start on the same day makes no check but
    still offers it), or None once this version is as new."""
    try:
        found = json.loads(_settings().value(UPDATE_FOUND, "") or "null")
    except (TypeError, ValueError):
        return None
    return found if isinstance(found, dict) and newer(str(found.get("version", ""))) else None


class _Relay(QObject):
    """Carries a result from a worker thread to the window's thread (queued, since it lives on the window's)."""
    found = Signal(object)
    error = Signal(str, str)        # (summary, details), for the crash message


_relay = None


def _detach(signal, slot) -> None:
    """Disconnect a dialog from the long-lived relay when it closes, so no answer from a thread is delivered to a
    dialog on its way out (a full test run aborted while a closed, parentless dialog was being collected)."""
    try:
        signal.disconnect(slot)
    except (RuntimeError, TypeError):
        pass


def relay() -> _Relay:
    global _relay
    if _relay is None:
        _relay = _Relay()
    return _relay


def check_in_background(force: bool = False) -> threading.Thread | None:
    """Read the latest release on a thread, at most once a day unless ``force``; ``relay().found`` then gets its
    ``latest.json`` when it names a newer version (also kept for ``available``), or ``{"error": …}`` /
    ``{"current": …}`` for a forced check (About's Check now). Works without a token for public releases."""
    token = update_token()
    if not (force or checks_on()):
        return None
    today = date.today().isoformat()
    if not force and _settings().value(UPDATE_DAY, "") == today:
        return None
    _settings().setValue(UPDATE_DAY, today)
    deliver = relay().found.emit

    def work():
        try:
            latest = fetch_latest(token)
        except (OSError, ValueError, http.client.HTTPException) as error:   # the last: a reply that is not HTTP's
            refused = bool(token) and isinstance(error, urllib.error.HTTPError) and error.code in REFUSED
            not_published = (not token) and isinstance(error, urllib.error.HTTPError) and error.code == 404
            if refused:
                _log("update check: token refused or expired")
            if force:
                offline = isinstance(error, TimeoutError) or (isinstance(error, urllib.error.URLError)
                                                              and not isinstance(error, urllib.error.HTTPError))
                deliver({"error": "This copy's access to updates was refused or has expired; whoever gave you the app "
                         "can send a new access file or kit." if refused
                         else "No public release is published at this address yet." if not_published
                         else "GitHub could not be reached. Check the internet connection and try again." if offline
                         else f"The check could not be made ({type(error).__name__})."})
            return
        _settings().setValue(UPDATE_FOUND, json.dumps(latest) if newer(latest["version"]) else "")
        if newer(latest["version"]):
            deliver(latest)
        elif force:
            deliver({"current": latest["version"]})
    thread = threading.Thread(target=work, name="update check", daemon=True)
    thread.start()
    return thread


def update_sentence(found: dict) -> str:
    if "error" in found:
        return found["error"]
    if "current" in found:
        return f"{APP_NAME} {version()} is the latest version."
    return f"{APP_NAME} {found['version']} is available."


def relaunch() -> None:
    """Start the app again as its launcher does: the Windows kit's launch.pyw beside the environment, else ``python -m
    reactionnmr`` (the Mac launcher's command; its settings are this process's environment, which the new one
    inherits)."""
    launcher = Path(sys.prefix).parent / "launch.pyw"
    command = [sys.executable, "-I", str(launcher)] if launcher.is_file() else [sys.executable, "-m", "reactionnmr", *sys.argv[1:]]
    subprocess.Popen(command, cwd=str(Path(sys.prefix).parent),   # the app's own window only, no console beside it
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


# first start

def first_run() -> bool:
    """Whether this is the first start of a fresh install: the install script's ``installed.json`` is there and the
    app has kept no setting yet. Asked before the window is made (which keeps some); answered True once only."""
    settings = _settings()
    if settings.value(WELCOMED, False, type=bool) or not (Path(sys.prefix).parent / "installed.json").is_file():
        return False
    fresh = not settings.allKeys()
    settings.setValue(WELCOMED, True)
    return fresh


WELCOME = ("<p><b>To start</b>, drop your spectra (and the reaction scheme, if you have it) on the start screen, or "
           "open the example to see what an analysis gives.</p>"
           "<p><b>An LLM</b> reads the spectra with you in one of two ways, chosen on the button at the top of the "
           "workbench: <b>API key</b> (a key from your LLM provider, for example Anthropic or OpenAI, stored once "
           "under <i>Key and what is sent…</i>) or <b>Copy and paste</b> (no key: the app gives you the question to "
           "paste into an LLM chat and reads the "
           "answer you paste back).</p>"
           "<p>The user guide (About &gt; User guide) shows each step with pictures.</p>")


def greet(window, first: bool):
    """After the window opens: what stopped an update the last start began, or, on a fresh install's first start, a
    short welcome. The message shown, or None."""
    from . import update
    problem = update.after_restart()
    if problem is not None:
        return update.explain(window, "Update", problem)
    if not first:
        return None
    box = QMessageBox(QMessageBox.Icon.Information, f"Welcome to {APP_NAME}", f"Welcome to {APP_NAME}.", parent=window)
    box.setInformativeText(WELCOME)
    box.setTextFormat(Qt.TextFormat.RichText)
    tour = box.addButton("Take 1-minute tour", QMessageBox.ButtonRole.AcceptRole)
    example = box.addButton("Open the example", QMessageBox.ButtonRole.ActionRole)
    guide = box.addButton("User guide", QMessageBox.ButtonRole.HelpRole)
    box.addButton(QMessageBox.StandardButton.Close)
    start = getattr(window, "start", None)
    tour.clicked.connect(lambda: window.start_tour() if hasattr(window, "start_tour") else None)
    example.clicked.connect(lambda: start.open_example() if hasattr(start, "open_example") else None)
    guide.clicked.connect(lambda: open_user_guide(window))
    box.open()
    return box


# About

class AboutDialog(QDialog):
    """About Shift Happens."""

    def __init__(self, parent=None, session=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle(f"About {APP_NAME}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.GUTTER, theme.GUTTER, theme.GUTTER, theme.PAD)
        layout.setSpacing(theme.GAP_LARGE)
        layout.addWidget(theme.Lockup(48), 0, Qt.AlignmentFlag.AlignLeft)
        facts = [("Version", version()), ("Build", build_commit())] + [(name, detail) for name, detail in models()]
        table = QLabel("<table cellspacing=0 cellpadding=2>" + "".join(
            f"<tr><td style='color:{theme.COLORS['text_2']}; padding-right:16px'>{name}</td><td>{detail}</td></tr>"
            for name, detail in facts) + "</table>")
        table.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(table)
        links = QHBoxLayout()
        links.setSpacing(theme.GAP)
        guide = theme.set_role(QPushButton("User guide"), "link")
        guide.clicked.connect(lambda: open_user_guide(self))
        links.addWidget(guide)
        licences = _beside_program("licenses")
        if licences is not None:
            button = theme.set_role(QPushButton("Licenses"), "link")
            button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(licences))))
            links.addWidget(button)
        thanks = theme.set_role(QPushButton("Acknowledgements"), "link")
        thanks.clicked.connect(self._acknowledgements)
        links.addWidget(thanks)
        links.addStretch(1)
        layout.addLayout(links)
        updates = QHBoxLayout()
        self.automatic = QCheckBox("Check for a newer version when the app starts (once a day)")
        self.automatic.setChecked(checks_on())
        self.automatic.toggled.connect(set_checks)
        self.check = QPushButton("Check now")
        self.check.clicked.connect(self._check)
        self.update_line = theme.set_role(QLabel(), "muted")
        self.update_line.setWordWrap(True)
        from . import update
        if not update_token() and not update.from_kit():
            self.update_line.setText("Source checkout: automatic startup checks are off; click Check now to check Releases.")
        updates.addWidget(self.automatic, 1)
        updates.addWidget(self.check)
        layout.addLayout(updates)
        layout.addWidget(self.update_line)
        self.lookups = QCheckBox("After an analysis, ask PubChem which listed compounds are known")
        self.lookups.setToolTip("Sends each listed structure's InChIKey to PubChem and nothing else: a 27-letter hash, from which a "
                                "compound nobody registered cannot be recovered. The answers are kept on this computer.")
        self.lookups.setChecked(lookups_on())
        self.lookups.toggled.connect(set_lookups)
        layout.addWidget(self.lookups)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        relay().found.connect(self._found)
        self.finished.connect(lambda _code: _detach(relay().found, self._found))

    def _acknowledgements(self):
        from .acknowledgements import show_acknowledgements
        show_acknowledgements(self)

    def _check(self):
        self.update_line.setText("Checking…")
        check_in_background(force=True)

    def _found(self, found):
        self.update_line.setText(update_sentence(found) + (" The Update button on the start screen installs it."
                                                           if "version" in found else ""))


def show_about(parent=None, session=None) -> AboutDialog:
    dialog = AboutDialog(parent, session)
    dialog.open()
    return dialog


# crash handler

class _CrashHandler:
    """Writes every unexpected error to errors.log and shows one plain message at a time."""

    def __init__(self):
        self.box = None
        self.fatal_file = None
        relay().error.connect(self.show)

    def record(self, kind, error, trace, where="the window") -> str:
        details = "".join(traceback.format_exception(kind, error, trace))
        try:
            with errors_log().open("a", encoding="utf-8") as log:
                log.write(f"--- {datetime.now().isoformat(timespec='seconds')} in {where}, {APP_NAME} {version()}\n{details}\n")
        except OSError as failure:      # the message still shows; the details go to the console (launch.log) instead
            print(f"errors.log could not be written ({failure}):\n{details}", file=sys.stderr, flush=True)
        return details

    def window_error(self, kind, error, trace):
        if issubclass(kind, KeyboardInterrupt):
            return sys.__excepthook__(kind, error, trace)
        details = self.record(kind, error, trace)
        self.show(f"{kind.__name__}: {error}", details)

    def thread_error(self, arguments):
        if arguments.exc_type is SystemExit:
            return
        details = self.record(arguments.exc_type, arguments.exc_value, arguments.exc_traceback,
                              f"the thread {getattr(arguments.thread, 'name', '')}")
        relay().error.emit(f"{arguments.exc_type.__name__}: {arguments.exc_value}", details)

    def show(self, summary, details):
        if self.box is not None and self.box.isVisible():
            return      # one message at a time: the rest are in the log
        app = QGuiApplication.instance()
        parent = app.activeWindow() if app is not None else None
        box = QMessageBox(QMessageBox.Icon.Warning, APP_NAME, "Something went wrong that the app did not expect.",
                          parent=parent)
        box.setInformativeText(f"The app is still running. If what you see looks wrong, reopen the experiment. The "
                               f"details are kept in errors.log; attach it to a report on the project's GitHub Issues page."
                               f"\n\n{summary[:300]}")
        copy = box.addButton("Copy details", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(details))
        box.details = details
        box.setWindowModality(Qt.WindowModality.ApplicationModal)
        box.open()
        self.box = box


_handler = None


def install_crash_handler(fatal_log: bool = True) -> _CrashHandler:
    """Route unexpected errors of the window and of threads to the log and a message; with ``fatal_log``, a crash of
    the program itself (an access violation) leaves the stacks of every thread in crash.log."""
    global _handler
    if _handler is None:
        _handler = _CrashHandler()
        sys.excepthook = _handler.window_error
        threading.excepthook = _handler.thread_error
        # Only when nothing has enabled faulthandler yet (the installed app): under pytest or python -X faulthandler
        # the stacks of a crash stay where those print them, not in a log file of a temporary folder.
        if fatal_log and not faulthandler.is_enabled():
            try:
                _handler.fatal_file = (_data_folder() / "crash.log").open("a", encoding="utf-8")
                faulthandler.enable(_handler.fatal_file, all_threads=True)
            except OSError:
                pass
    return _handler
