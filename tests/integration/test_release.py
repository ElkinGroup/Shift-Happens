"""About, the update check, the in-app update (update.py), the first-start welcome and the crash handler."""
import json
import urllib.error
from pathlib import Path
import sys
import threading

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr.ui import theme
from reactionnmr.ui.workbench import release, update


@pytest.fixture
def app(tmp_path, monkeypatch):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    monkeypatch.setenv("SHIFT_HAPPENS_SETTINGS", str(tmp_path / "data"))
    application = QApplication.instance() or QApplication([])
    theme.apply_theme(application)
    return application


@pytest.fixture(autouse=True)
def nothing_left_behind(app):
    """Delete every window and dialog a test made, and join every thread it started, before the next test: left to
    Python's cycle collector, a parentless dialog was freed at a random later moment while a thread signalled, and a
    full run aborted."""
    import shiboken6
    windows, threads = set(QApplication.topLevelWidgets()), set(threading.enumerate())
    yield
    for thread in set(threading.enumerate()) - threads:
        thread.join(5)
    for widget in set(QApplication.topLevelWidgets()) - windows:
        if shiboken6.isValid(widget):
            widget.close()
            shiboken6.delete(widget)
    app.processEvents()


def wait_for(app, condition, seconds=5.):
    import time
    end = time.perf_counter() + seconds
    while not condition() and time.perf_counter() < end:
        app.processEvents()
        time.sleep(.01)
    return condition()


def test_the_version_is_pyproject_s_and_the_about_box_names_it_with_the_models(app, monkeypatch):
    import tomllib
    project = tomllib.loads((Path(release.__file__).parents[4] / "pyproject.toml").read_text(encoding="utf-8"))
    assert release.version() == project["project"]["version"]      # in a source checkout, whatever is installed


def test_the_user_guide_opens_or_the_message_names_its_file(app, monkeypatch):
    from reactionnmr.ui.workbench import guide
    assert guide.guide_path().is_file()                              # the guide ships as package data
    opened, told = [], []
    monkeypatch.setattr(release.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()) or True)
    monkeypatch.setattr(release.QMessageBox, "information", lambda parent, title, text: told.append(text))
    monkeypatch.setattr(guide.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()) or True)
    assert release.open_user_guide() and opened and opened[0].endswith("index.html") and told == []
    monkeypatch.setattr(guide.QDesktopServices, "openUrl", lambda url: False)       # no browser took it
    assert not release.open_user_guide() and str(guide.guide_path()) in told[0]


def test_about_finds_the_licenses_where_the_kits_put_them(monkeypatch, tmp_path):
    program = tmp_path / "program"
    (program / "env").mkdir(parents=True)
    (program / "licenses").mkdir()
    with monkeypatch.context() as script:                # either kit: above the program's environment
        script.setattr(release.sys, "prefix", str(program / "env"))
        assert release._beside_program("licenses") == program / "licenses"
    assert release.version_line() == f"Version {release.version()}"
    monkeypatch.setattr(release, "models", lambda: [("CSP5", "CSP5q-1H / CSP5q-13C"), ("NMRNet", "not installed")])
    monkeypatch.setattr(release, "build_commit", lambda: "abc123def456")
    about = release.AboutDialog()
    words = " ".join(label.text() for label in about.findChildren(QLabel))
    for expected in (release.version(), "abc123def456", "CSP5q-1H", "NMRNet", "not installed"):
        assert expected in words
    assert about.check.isEnabled()   # public releases can be checked without a token
    about.close()


TOKEN = "made_up_token_for_the_stand_in"
WHEEL = "reactionnmr_bridge-9.0.0-py3-none-any.whl"


KIT = "ShiftHappens-windows-kit.zip"
REQUIRES = {"python": "3.13.1", "packages": {"windows-x64": "a" * 64}, "models": {"csp5": "b" * 64}}


def kit_zip(script=b"# the new installer"):
    """A kit as make_kit.py writes one: a folder holding the install script."""
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as kit:
        kit.writestr("ShiftHappens-9.0.0-windows-kit/install.ps1", script)
        kit.writestr("ShiftHappens-9.0.0-windows-kit/kit.json", json.dumps(dict(REQUIRES, version="9.0.0")))
    return buffer.getvalue()


@pytest.fixture
def github(monkeypatch):
    """A stand-in for GitHub's API on 127.0.0.1, holding one release of repository "owner/updates": the release asks
    for the token; each asset's address asks for it with Accept application/octet-stream and redirects to a signed
    address on another host name (localhost), as GitHub's does, which answers a byte range with 206. Every request is
    kept with its headers; ``refuse`` makes the API answer that status, ``limit`` (seconds) answers the next asset
    request with GitHub's rate-limit refusal, ``drop`` cuts the next signed download after that many bytes, and
    ``whole`` ignores byte ranges."""
    import hashlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"wheel": b"the new app", "kit": kit_zip(), "notes": "Faster.", "requests": [], "refuse": None,
             "tag": "v9.0.0", "limit": None, "drop": None, "whole": False}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *arguments):
            pass

        def answer(self, status, body=b"", headers=()):
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state["requests"].append((self.path, {name.lower(): value for name, value in self.headers.items()}))
            api = f"http://127.0.0.1:{server.server_port}/repos/owner/updates/releases"
            if self.path.startswith("/signed/"):
                body = {"1": json.dumps(state["latest"]).encode(), "2": state["wheel"], "3": state["kit"]}[self.path.rsplit("/", 1)[1]]
                asked = self.headers.get("Range", "")
                if asked.startswith("bytes=") and not state["whole"]:
                    first = int(asked[6:].rstrip("-"))
                    if first >= len(body):
                        return self.answer(416)
                    status, body = 206, body[first:]
                else:
                    status = 200
                if state["drop"] is not None:           # the connection drops part of the way
                    cut, state["drop"] = state["drop"], None
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body[:cut])
                    self.close_connection = True
                    return
                return self.answer(status, body)
            if self.headers.get("Authorization") != f"Bearer {TOKEN}" or state["refuse"]:
                return self.answer(state["refuse"] or 401, b'{"message": "Bad credentials"}')
            if self.path == "/repos/owner/updates/releases/latest":
                release = {"tag_name": state["tag"], "assets": [{"name": "latest.json", "url": f"{api}/assets/1"},
                                                                {"name": WHEEL, "url": f"{api}/assets/2"},
                                                                {"name": KIT, "url": f"{api}/assets/3"}]}
                return self.answer(200, json.dumps(release).encode())
            if self.path.startswith("/repos/owner/updates/releases/assets/") and self.headers.get("Accept") == "application/octet-stream":
                if state["limit"] is not None:
                    wait, state["limit"] = state["limit"], None
                    return self.answer(403, b'{"message": "API rate limit exceeded"}', [
                        ("X-RateLimit-Remaining", "0"), ("X-RateLimit-Reset", str(int(__import__("time").time() + wait)))])
                number = self.path.rsplit("/", 1)[1]
                return self.answer(302, headers=[("Location", f"http://localhost:{server.server_port}/signed/{number}")])
            self.answer(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state["latest"] = {"version": "9.0.0", "wheel": WHEEL, "size": len(state["wheel"]), "notes": state["notes"],
                       "sha256": hashlib.sha256(state["wheel"]).hexdigest(), "requires": REQUIRES,
                       "kits": {"windows": {"name": KIT, "sha256": hashlib.sha256(state["kit"]).hexdigest(),
                                            "size": len(state["kit"])}}}
    thread = threading.Thread(target=server.serve_forever, name="stand-in GitHub", daemon=True)
    thread.start()
    monkeypatch.setattr(release, "GITHUB_API", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(release, "UPDATE_REPOSITORY", "owner/updates")
    monkeypatch.setenv("SHIFT_HAPPENS_UPDATE_TOKEN", TOKEN)
    monkeypatch.setattr(update, "kit_key", lambda: "windows")
    monkeypatch.setattr(update, "platform_key", lambda: "windows-x64")
    yield state
    server.shutdown()
    server.server_close()
    thread.join(5)


def test_versions_compare_by_number_and_no_check_is_made_without_a_token(app, monkeypatch, tmp_path):
    assert release.newer("0.10.0", "0.9.3") and release.newer("1.0", "0.3.0")
    assert not release.newer("0.3.0", "0.3.0") and not release.newer("0.2.9", "0.3.0") and not release.newer("", "0.3.0")
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda *a, **k: pytest.fail("nothing may be fetched"))
    monkeypatch.delenv("SHIFT_HAPPENS_UPDATE_TOKEN", raising=False)
    monkeypatch.setattr(release.sys, "prefix", str(tmp_path / "program" / "env"))
    assert release.update_token() == ""                     # a source checkout, or a public kit built without a token
    assert not release.checks_on() and not release.check_in_background()   # source checkout: no automatic startup check
    (tmp_path / "program").mkdir()
    (tmp_path / "program" / "update-token").write_text(TOKEN + "\n")       # where private kits' install scripts put it
    assert release.update_token() == TOKEN and release.checks_on()
    (tmp_path / "program" / "update-token").write_text(TOKEN + "\r\nX-Other: header")
    assert release.update_token() == ""                     # never anything but a token's characters in the header


def test_public_tokenless_release_reads_direct_download_url_without_api_or_token(app, monkeypatch):
    """Public releases fetch .../releases/latest/download/latest.json directly with no token and zero API rate limit."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []
    latest = {"version": "9.0.0", "wheel": WHEEL, "size": 11, "sha256": "a" * 64, "notes": "Public.",
              "kits": {"windows": {"name": KIT, "sha256": "b" * 64, "size": 22}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.path, dict(self.headers)))
            if self.path == "/owner/public/releases/latest/download/latest.json":
                body = json.dumps(latest).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.delenv("SHIFT_HAPPENS_UPDATE_TOKEN", raising=False)
        monkeypatch.setattr(release, "update_token", lambda: "")
        monkeypatch.setattr(release, "GITHUB_WEB", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(release, "UPDATE_REPOSITORY", "owner/public")
        monkeypatch.setattr(update, "kit_key", lambda: "windows")
        found = release.fetch_latest()
        assert found["version"] == "9.0.0"
        assert found["asset"] == f"http://127.0.0.1:{server.server_port}/owner/public/releases/download/v9.0.0/{WHEEL}"
        assert found["kit_asset"] == f"http://127.0.0.1:{server.server_port}/owner/public/releases/download/v9.0.0/{KIT}"
        assert update._allowed_asset(found["asset"]) and update._allowed_asset(found["kit_asset"])
        assert len(seen) == 1 and "Authorization" not in seen[0][1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_an_expired_token_file_falls_back_to_public_release_and_removes_stale_token(installation, monkeypatch):
    """A wheel-only upgrade can leave an expired private update-token file on disk; on a public repository,
    401/403/404 falls back to the tokenless public CDN and deletes the stale token file."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    latest = {"version": "9.1.0", "wheel": WHEEL, "size": 11, "sha256": "a" * 64, "notes": "Public fallback.",
              "kits": {"windows": {"name": KIT, "sha256": "b" * 64, "size": 22}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/repos/owner/public/releases/latest":
                self.send_response(401)
                self.end_headers()
            elif self.path == "/owner/public/releases/latest/download/latest.json":
                body = json.dumps(latest).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        stale = installation / release.TOKEN_FILE
        stale.write_text("github_pat_" + "E" * 40 + "\n", encoding="utf-8")
        monkeypatch.delenv("SHIFT_HAPPENS_UPDATE_TOKEN", raising=False)
        monkeypatch.setattr(release, "GITHUB_API", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(release, "GITHUB_WEB", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(release, "UPDATE_REPOSITORY", "owner/public")
        monkeypatch.setattr(update, "kit_key", lambda: "windows")
        found = release.fetch_latest()
        assert found["version"] == "9.1.0"
        assert found["asset"] == f"http://127.0.0.1:{server.server_port}/owner/public/releases/download/v9.1.0/{WHEEL}"
        assert not stale.exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_a_newer_release_is_found_once_a_day_and_the_token_goes_to_github_alone(app, github):
    found = []
    release.relay().found.connect(found.append)
    try:
        assert release.checks_on() and release.check_in_background()
        assert wait_for(app, lambda: found)
        assert found[0]["version"] == "9.0.0" and "9.0.0 is available" in release.update_sentence(found[0])
        assert found[0]["asset"] == f"{release.GITHUB_API}/repos/owner/updates/releases/assets/2"
        assert found[0]["kit_asset"] == f"{release.GITHUB_API}/repos/owner/updates/releases/assets/3"
        assert not release.check_in_background()                    # once a day
        assert release.available()["version"] == "9.0.0"           # and still offered by a later start that day
        release.set_checks(False)
        assert not release.checks_on()
    finally:
        release.relay().found.disconnect(found.append)
    (latest, asked), (asset, api_asked), (signed, signed_asked) = github["requests"]
    assert latest == "/repos/owner/updates/releases/latest" and asset.endswith("/assets/1") and signed == "/signed/1"
    assert asked["authorization"] == f"Bearer {TOKEN}" and asked["accept"] == "application/vnd.github+json"
    assert asked["x-github-api-version"] == "2022-11-28" and asked["user-agent"] == "Shift Happens"
    assert set(asked) <= {"accept-encoding", "host", "user-agent", "accept", "x-github-api-version", "authorization",
                          "connection"}                             # nothing of the computer or its experiments
    assert api_asked["authorization"] == f"Bearer {TOKEN}" and api_asked["accept"] == "application/octet-stream"
    assert signed_asked["host"].startswith("localhost:") and "authorization" not in signed_asked   # not sent on


def test_a_refused_token_leaves_one_log_line_and_no_word_on_screen(app, github, tmp_path):
    found = []
    release.relay().found.connect(found.append)
    try:
        github["refuse"] = 401
        thread = release.check_in_background()
        thread.join(5)
        app.processEvents()
        assert found == []                                          # the start-up check: silent
        for status in release.REFUSED:                              # About's Check now: one plain sentence
            github["refuse"] = status
            release.check_in_background(force=True).join(5)
            assert wait_for(app, lambda: len(found) == 1)
            assert "refused or has expired" in found.pop()["error"]
    finally:
        release.relay().found.disconnect(found.append)
    log = (tmp_path / "data" / "errors.log").read_text(encoding="utf-8")
    assert log.count("update check: token refused or expired") == 4 and TOKEN not in log
    assert release.available() is None


def test_a_release_whose_tag_and_latest_json_disagree_is_not_offered(app, github):
    github["tag"] = "v8.0.0"
    with pytest.raises(ValueError, match="different versions"):
        release.fetch_latest()


@pytest.fixture
def installation(tmp_path, monkeypatch):
    """A kit's installation in a throwaway folder: the program folder with its environment and ``installed.json``
    (this release's needs, so a wheel update unless a test changes it), and the updates folder beside it."""
    program = tmp_path / "Shift Happens" / "program"
    (program / "env").mkdir(parents=True)
    (program / "installed.json").write_text(json.dumps(dict(REQUIRES, version="8.0.0")), encoding="utf-8")
    monkeypatch.setattr(update.sys, "prefix", str(program / "env"))
    monkeypatch.setattr(update, "from_kit", lambda: True)
    monkeypatch.setattr(update, "_switch_started", False)
    return program


FAKE_INSTALLER = '''
import json, os, pathlib, sys, time
arguments = sys.argv[1:]
progress = pathlib.Path(arguments[arguments.index("--progress") + 1])
mode = os.environ.get("FAKE_INSTALLER", "ok")
(progress.parent / "arguments.json").write_text(json.dumps(arguments))
def say(event):
    with progress.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\\n")
say({"event": "step", "index": 1, "count": 2, "title": "Downloading the packages", "total": 4000000})
for done in range(1, 5):
    say({"event": "progress", "done": done * 1000000})
    time.sleep(.05)
if mode == "lock":
    sys.exit(4)
if mode == "fail":
    say({"event": "error", "message": "The packages could not be downloaded. Check the internet connection."})
    sys.exit(1)
if mode in ("cancel", "deaf"):
    while mode == "deaf" or not pathlib.Path(str(progress) + ".cancel").exists():
        time.sleep(.05)
    say({"event": "cancelled"})
    sys.exit(3)
say({"event": "step", "index": 2, "count": 2, "title": "Installing the prediction models", "total": 0})
say({"event": "progress", "fraction": 0.5})
say({"event": "done"})
'''


@pytest.fixture
def fake_installer(tmp_path, monkeypatch):
    """The install script's stand-in, run by Python with the real script's Mac-style options."""
    script = tmp_path / "fake_installer.py"
    script.write_text(FAKE_INSTALLER, encoding="utf-8")
    real = update.installer_command
    monkeypatch.setattr(update, "installer_command",
                        lambda path, **options: [sys.executable, str(script), *real(path.with_suffix(".sh"), **options)[2:]])
    return script


def test_the_install_script_runs_hidden_with_the_options_docs_installation_md_names(monkeypatch, tmp_path):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    windows = update.installer_command(Path("kit/install.ps1"), stage=True, progress=Path("p.jsonl"))
    assert windows[0].endswith("powershell.exe") and windows[1:8] == [
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File"]
    assert windows[8:] == [str(Path("kit/install.ps1")), "-Stage", "-Progress", "p.jsonl"]
    assert update.installer_command(Path("kit/install.ps1"), switch=True, wait_pid=12, relaunch=True,
                                    progress=Path("s.jsonl"))[9:] == ["-Switch", "-WaitPid", "12", "-Relaunch", "-Progress", "s.jsonl"]
    assert update.installer_command(Path("kit/install.sh"), switch=True, wait_pid=12, progress=Path("s.jsonl")) == [
        "/bin/bash", str(Path("kit/install.sh")), "--switch", "--wait-pid", "12", "--progress", "s.jsonl"]


def test_progress_lines_are_read_whole_and_anything_else_is_skipped(tmp_path):
    progress = tmp_path / "p.jsonl"
    progress.write_bytes(b'\xef\xbb\xbf{"event": "step", "index": 1, "count": 3, "title": "A", "total": 9}\n'
                         b'not json\n[1, 2]\n{"no": "event"}\n{"event": "progress", "done": 4}\n{"event": "prog')
    events, offset = update.read_progress(progress)
    assert [event["event"] for event in events] == ["step", "progress"] and events[1]["done"] == 4
    with progress.open("ab") as file:
        file.write(b'ress", "fraction": 0.5}\n')
    more, end = update.read_progress(progress, offset)
    assert more == [{"event": "progress", "fraction": 0.5}] and end == progress.stat().st_size
    assert update.read_progress(tmp_path / "none.jsonl", 7) == ([], 7)


def test_the_kit_is_needed_when_python_packages_or_models_differ_or_nothing_is_recorded(monkeypatch):
    monkeypatch.setattr(update, "platform_key", lambda: "windows-x64")
    found = {"requires": REQUIRES}
    have = json.loads(json.dumps(REQUIRES))
    assert not update.needs_kit(found, have) and not update.needs_kit({}, have)        # a release without requires
    for change in (lambda record: record.update(python="3.13.2"),
                   lambda record: record["packages"].update({"windows-x64": "c" * 64}),
                   lambda record: record["models"].update(csp5="c" * 64)):
        other = json.loads(json.dumps(REQUIRES))
        change(other)
        assert update.needs_kit(found, other)
    other = json.loads(json.dumps(REQUIRES))
    other["packages"]["macos-arm64"] = "c" * 64                                         # another platform's pins
    assert not update.needs_kit(found, other) and update.needs_kit(found, {})


def test_a_download_resumes_by_byte_range_waits_out_a_short_rate_limit_and_keeps_only_the_published_file(app, github, tmp_path):
    published = release.fetch_latest()
    kit = github["latest"]["kits"]["windows"]
    seen, cancel = [], threading.Event()
    github["drop"] = 100                                         # the connection drops after 100 bytes ...
    github["limit"] = 1                                          # ... and the first request meets the rate limit
    target = update.download(published["kit_asset"], tmp_path / "d" / KIT, kit["sha256"], kit["size"], seen.append, cancel)
    assert target.read_bytes() == github["kit"] and not target.with_name(KIT + ".part").exists()
    ranges = [headers.get("range") for path, headers in github["requests"] if path == "/signed/3"]
    assert ranges == [None, "bytes=100-"] and seen[-1] == kit["size"]           # resumed where it stopped
    assert not [headers for path, headers in github["requests"] if path.startswith("/signed/") and "authorization" in headers]
    # a part file from an earlier start resumes too, and a server that ignores the range starts again
    target.unlink()
    target.with_name(KIT + ".part").write_bytes(github["kit"][:50])
    github["whole"] = True
    assert update.download(published["kit_asset"], target, kit["sha256"], kit["size"], seen.append, cancel).read_bytes() == github["kit"]
    # a file that differs from the published one is fetched once more, then refused
    target.unlink()
    with pytest.raises(update.Problem, match="differs from the one published"):
        update.download(published["kit_asset"], target, "0" * 64, kit["size"], seen.append, cancel)
    assert not target.exists() and not target.with_name(KIT + ".part").exists()


def test_a_long_rate_limit_a_refused_token_no_network_and_cancel_each_end_in_one_sentence(app, github, tmp_path, monkeypatch):
    published = release.fetch_latest()
    kit = github["latest"]["kits"]["windows"]

    def fetch(cancel=threading.Event()):
        return update.download(published["kit_asset"], tmp_path / KIT, kit["sha256"], kit["size"], lambda done: None, cancel)
    github["limit"] = 1800
    with pytest.raises(update.Problem, match="limit on update downloads .* about 30 minutes"):
        fetch()
    monkeypatch.setattr(update.release, "_github", lambda *a, **k: (_ for _ in ()).throw(
        urllib.error.HTTPError("x", 401, "Bad credentials", {}, None)))
    with pytest.raises(update.Problem, match="refused or has expired"):
        fetch()
    monkeypatch.setattr(update, "WAITS", (0, 0))
    monkeypatch.setattr(update.release, "_github", lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("offline")))
    with pytest.raises(update.Problem, match="could not be reached") as caught:
        fetch()
    assert "offline" in caught.value.details
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(update.Cancelled):
        fetch(cancel)


def test_a_file_held_by_antivirus_is_tried_again_and_a_full_disk_is_said_before_downloading(monkeypatch, tmp_path):
    held = iter([PermissionError("held"), PermissionError("held")])

    def replace():
        for error in held:
            raise error
        return "moved"
    assert update._patiently(replace) == "moved"
    monkeypatch.setattr(update.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 2 * 10 ** 8})())
    with pytest.raises(update.Problem, match=r"needs about 0\.3 GB free on this disk and 0\.2 GB are free"):
        update._room(tmp_path / "updates" / "9.0.0", 3 * 10 ** 8)


def test_a_wheel_update_installs_over_the_app_and_puts_the_old_one_back_when_the_install_fails(app, github, installation, monkeypatch, tmp_path):
    """Only the app changed (installed.json matches requires): the wheel, checked against its SHA-256, installed with
    the kit's uv; a failing install leaves the package as it was."""
    site = tmp_path / "site-packages"
    (site / "reactionnmr").mkdir(parents=True)
    (site / "reactionnmr" / "__init__.py").write_text("old")
    (site / "reactionnmr_bridge-8.0.0.dist-info").mkdir()
    monkeypatch.setattr(update, "_package", lambda: (site, ["reactionnmr", "reactionnmr_bridge-8.0.0.dist-info"]))
    copy_in = ("import pathlib, shutil, sys; site = pathlib.Path(sys.argv[2]); shutil.rmtree(site / 'reactionnmr');"
               " (site / 'reactionnmr').mkdir(); (site / 'reactionnmr' / '__init__.py').write_bytes(pathlib.Path(sys.argv[1]).read_bytes());"
               " (site / 'reactionnmr_bridge-9.0.0.dist-info').mkdir()")
    monkeypatch.setattr(update, "_install_command", lambda wheel: [sys.executable, "-c", copy_in + "; sys.exit(int(sys.argv[3]))",
                                                                  str(wheel), str(site), FAIL[0]])
    FAIL = ["1"]
    published, events = release.fetch_latest(), []
    with pytest.raises(update.Problem, match="could not be installed, so the version you have was kept"):
        update.perform(published, events.append, threading.Event())
    assert (site / "reactionnmr" / "__init__.py").read_text() == "old"
    assert sorted(path.name for path in site.iterdir()) == ["reactionnmr", "reactionnmr_bridge-8.0.0.dist-info"]
    FAIL[0] = "0"
    assert update.perform(published, events.append, threading.Event()) == "wheel"
    assert (site / "reactionnmr" / "__init__.py").read_bytes() == b"the new app"
    assert [event["title"] for event in events if event["event"] == "step"][-2:] == [
        "Downloading Shift Happens 9.0.0", "Installing it"]
    assert not (update.updates() / "9.0.0").exists()             # the download is tidied away
    for wrong, words in ((dict(published, sha256="0" * 64), "differs from the one published"),
                         (dict(published, wheel="../other.whl"), "does not name the app's file"),
                         (dict(published, asset="https://example.org/repos/owner/updates/releases/assets/2"),
                          "does not name the app's file")):    # the token stays home
        with pytest.raises(update.Problem, match=words):
            update.perform(wrong, events.append, threading.Event())
    monkeypatch.setattr(update, "_install_command", lambda wheel: [
        sys.executable, "-c", "import sys; print('error: No solution found when resolving dependencies', file=sys.stderr); sys.exit(1)"])
    with pytest.raises(update.Problem, match="needs packages this copy does not have"):
        update.perform(published, events.append, threading.Event())
    monkeypatch.setattr(update, "from_kit", lambda: False)
    with pytest.raises(update.Problem, match="not installed from a kit"):
        update.perform(published, events.append, threading.Event())


def test_the_kit_s_uv_installs_the_wheel_into_the_app_s_own_environment_with_no_index(monkeypatch, tmp_path):
    program = tmp_path / "program"
    uv = program / "uv" / ("uv.exe" if sys.platform == "win32" else "uv")
    uv.parent.mkdir(parents=True)
    uv.write_text("")
    monkeypatch.setattr(update.sys, "prefix", str(program / "env"))
    command = update._install_command(tmp_path / "w.whl")
    assert command[:3] == [str(uv), "pip", "install"] and "--no-index" in command and "--no-deps" not in command
    assert command[command.index("--reinstall-package") + 1] == release.DISTRIBUTION and command[-1] == str(tmp_path / "w.whl")


def test_a_kit_update_stages_beside_the_app_with_its_progress_then_switches_after_the_window_closes(app, github, installation, fake_installer, monkeypatch):
    """New pins: the kit is downloaded and unpacked, its script stages the new program with its progress passed on
    (one step more, the download, before the script's), and the switch starts detached, waiting for this process."""
    (installation / "installed.json").unlink()                   # a kit from before installed.json: the kit route
    published, events = release.fetch_latest(), []
    assert update.perform(published, events.append, threading.Event()) == "kit"
    steps = [(event["index"], event["count"], event["title"]) for event in events if event["event"] == "step"]
    assert steps == [(1, None, "Downloading the installer"), (2, 3, "Downloading the packages"),
                     (3, 3, "Installing the prediction models")]
    assert {"event": "progress", "done": 4000000} in events and {"event": "progress", "fraction": 0.5} in events
    folder = update.updates() / "9.0.0"
    assert json.loads((folder / "arguments.json").read_text()) == ["--stage", "--progress", str(folder / "stage.jsonl")]
    assert update.ready() == "9.0.0" and update.state()["script"].endswith("install.ps1")
    started = []
    monkeypatch.setattr(update.subprocess, "Popen", lambda command, **options: started.append((command, options)))
    assert update.start_switch(relaunch=True) and not update.start_switch(relaunch=True)     # once
    (command, options), = started
    assert command[-6:] == ["--switch", "--wait-pid", str(update.os.getpid()), "--relaunch", "--progress",
                            str(folder / "switch.jsonl")]
    assert options["cwd"] == str(update.updates())               # never inside the program folder it renames
    assert update.state()["switching"] and update.ready() == ""
    # the next start: still switching, then failed (the old version put back), then done
    assert update.after_restart() is None and update.state()["switching"]
    (folder / "switch.jsonl").write_text(json.dumps({"event": "error", "message": "A file was held open."}) + "\n")
    problem = update.after_restart()
    assert problem.sentence.startswith("The update to 9.0.0 could not be finished, so Shift Happens")
    assert "A file was held open." in problem.sentence and update.state() == {}
    update._set_state({"version": "9.0.0", "script": "x", "switching": True, "started": 0})
    monkeypatch.setattr(release, "version", lambda: "9.0.0")
    assert update.after_restart() is None and update.state() == {} and not folder.exists()   # tidied


@pytest.mark.parametrize("mode, words", [("fail", "The packages could not be downloaded"),
                                         ("lock", "Another installation of Shift Happens is running")])
def test_an_install_script_that_fails_changes_nothing_and_says_why(app, github, installation, fake_installer, monkeypatch, mode, words):
    (installation / "installed.json").unlink()
    monkeypatch.setenv("FAKE_INSTALLER", mode)
    with pytest.raises(update.Problem, match=words) as caught:
        update.perform(release.fetch_latest(), lambda event: None, threading.Event())
    assert update.state() == {} and "update to 9.0.0 by the kit" in caught.value.details


@pytest.mark.parametrize("mode", ["cancel", "deaf"])
def test_cancel_asks_the_install_script_to_stop_and_ends_it_if_it_does_not(app, github, installation, fake_installer, monkeypatch, mode):
    (installation / "installed.json").unlink()
    monkeypatch.setenv("FAKE_INSTALLER", mode)
    monkeypatch.setattr(update, "CANCEL_GRACE", 1.)
    cancel = threading.Event()

    def emit(event):
        if event.get("event") == "progress" and event.get("done") == 4000000:
            cancel.set()
    with pytest.raises(update.Cancelled):
        update.perform(release.fetch_latest(), emit, cancel)
    assert update.state() == {}


def test_a_second_update_waits_for_the_first(app, github, installation, monkeypatch):
    if update.os.name == "nt":
        import msvcrt
        held = (update.updates() / "update.lock")
        held.parent.mkdir(parents=True, exist_ok=True)
        file = held.open("a+b")
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        update.updates().mkdir(parents=True, exist_ok=True)
        file = (update.updates() / "update.lock").open("a+b")
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(update.Problem, match="Another window of Shift Happens is installing"):
            update.perform(release.fetch_latest(), lambda event: None, threading.Event())
    finally:
        file.close()


def test_the_start_screen_s_update_window_shows_speed_and_time_left_then_restarts(app, github, installation, fake_installer, monkeypatch):
    """An update is installed from a button on the start screen, shown when one is available, through a download
    window that keeps moving: the button, the question with what it downloads, the window with its steps, MB/s and
    time left, then Restart now."""
    from reactionnmr.ui.workbench import start_screen

    (installation / "installed.json").unlink()
    screen = start_screen.StartScreen()
    assert screen.update_button.isHidden()                       # nothing found yet
    assert release.check_in_background(force=True)
    assert wait_for(app, lambda: not screen.update_button.isHidden())
    assert screen.update_button.text() == "Update now" and screen.update_button.toolTip() == "Faster."
    assert screen.update_title.text() == "Shift Happens 9.0.0 is ready" and screen.update_notes.text() == "Faster."
    assert not screen.update_banner.isHidden()                   # the banner over the page
    asked, restarted, shown = [], [], []
    monkeypatch.setattr(start_screen.QMessageBox, "question",
                        lambda parent, title, text: asked.append(text) or start_screen.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(update, "restart", lambda window: restarted.append(window) or True)
    screen.update_button.click()
    window = screen.update_window
    window.events.event.connect(lambda event: shown.append(window.detail.text()))
    assert "new installer" in asked[0] and "Faster." in asked[0] and "stay as they are" in asked[0]
    assert wait_for(app, lambda: window.phase == "ready", 20)
    assert any(" of 4.0 MB" in text for text in shown)
    assert window.action.text() == "Restart now" and not window.later.isHidden()
    window.action.click()
    assert restarted and screen.update_button.text() == "Restart now"
    assert screen.update_title.text() == "Shift Happens 9.0.0 is installed"
    window.deleteLater()
    screen.deleteLater()


def test_the_update_window_says_what_stopped_it_with_copy_details(app, github, installation, monkeypatch):
    def fail(found, emit, cancel):
        emit({"event": "step", "index": 1, "count": 2, "title": "Downloading", "total": 10 ** 7})
        emit({"event": "progress", "done": 10 ** 6})
        raise update.Problem("The disk filled up during the download.", "the details")
    monkeypatch.setattr(update, "perform", fail)
    window = update.UpdateWindow(release.fetch_latest())
    assert wait_for(app, lambda: window.phase == "done")
    assert window.step.text() == "The disk filled up during the download." and window.action.text() == "Close"
    window.copy.click()
    assert QApplication.clipboard().text() == "the details"
    window.close()


def test_the_first_start_of_a_fresh_install_welcomes_once(app, installation, monkeypatch):
    assert release.first_run() and not release.first_run()      # installed.json is there, no setting kept yet
    box = release.greet(None, True)
    assert "Open the example" in [button.text() for button in box.buttons()] and "Copy and paste" in box.informativeText()
    box.close()
    assert release.greet(None, False) is None
    (installation / "installed.json").unlink()
    release._settings().remove(release.WELCOMED)
    assert not release.first_run()                               # a source checkout or a kit from before
    update._set_state({"version": "9.0.0", "script": "x", "switching": True, "started": 0})
    box = release.greet(None, True)                              # an update that did not finish comes first
    assert box.text().startswith("The update to 9.0.0 could not be finished") and box.details
    box.close()


def test_a_check_with_no_connection_says_so(app, monkeypatch, tmp_path):
    monkeypatch.setenv("SHIFT_HAPPENS_UPDATE_TOKEN", TOKEN)
    monkeypatch.setattr(release, "GITHUB_API", "http://127.0.0.1:9")      # nothing listens there: refused at once
    found = []
    release.relay().found.connect(found.append)
    try:
        release.check_in_background(force=True).join(10)
        assert wait_for(app, lambda: found)
        assert found[0]["error"].startswith("GitHub could not be reached")
    finally:
        release.relay().found.disconnect(found.append)


def test_an_unexpected_error_is_logged_and_shown_once_with_its_details(app, monkeypatch):
    monkeypatch.setattr(release, "_handler", None)      # the shared fixture puts Python's own hooks back afterwards
    handler = release.install_crash_handler(fatal_log=False)
    try:
        raise ValueError("a made-up fault")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert "a made-up fault" in release.errors_log().read_text(encoding="utf-8")
    assert handler.box.isVisible() and "made-up fault" in handler.box.details
    first = handler.box
    sys.excepthook(RuntimeError, RuntimeError("second"), None)        # logged, no second message over the first
    assert handler.box is first and "second" in release.errors_log().read_text(encoding="utf-8")
    first.close()
    worker = threading.Thread(target=lambda: 1 / 0, name="a worker")
    worker.start()
    worker.join()
    assert wait_for(app, lambda: handler.box is not first and handler.box.isVisible())   # a thread's error reaches the window
    assert "ZeroDivisionError" in handler.box.details and "a worker" in release.errors_log().read_text(encoding="utf-8")
    handler.box.close()


def test_an_error_that_cannot_be_logged_goes_to_the_console(app, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(release, "_handler", None)
    monkeypatch.setattr(release, "errors_log", lambda: tmp_path)        # a folder: opening it to append fails
    handler = release.install_crash_handler(fatal_log=False)
    try:
        raise ValueError("a fault with no log")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert "errors.log could not be written" in capsys.readouterr().err and "a fault with no log" in handler.box.details
    handler.box.close()


def test_the_kit_s_installer_is_found_inside_the_mac_installer_app(monkeypatch, tmp_path):
    import zipfile
    archive = tmp_path / "kit.zip"
    inner = "ShiftHappens-0.3.8-macos-kit/Install Shift Happens.app/Contents/Resources/install.sh"
    with zipfile.ZipFile(archive, "w") as kit:
        kit.writestr(inner, "#!/bin/bash\n")
        kit.writestr("ShiftHappens-0.3.8-macos-kit/START-HERE.html", "")
    monkeypatch.setattr(update, "kit_key", lambda: "macos")
    assert update._unpack(archive, tmp_path / "out") == tmp_path / "out" / inner
