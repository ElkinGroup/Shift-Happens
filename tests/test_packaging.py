"""What the kits share: START-HERE from its template, and the privacy scan every kit passes."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "packaging" / "windows" / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "packaging" / "windows"))
    try:
        spec.loader.exec_module(loaded)
    finally:
        sys.path.pop(0)
    return loaded


delivery = module("make_delivery")


def test_start_here_holds_one_platform_s_block_and_refuses_an_unsafe_version(tmp_path):
    (tmp_path / "packaging").mkdir()
    (tmp_path / "packaging" / "START-HERE.html").write_text(
        "Version {{VERSION}}\n<!--windows-kit-->run {{INSTALLER}}<!--/windows-kit-->\n"
        "<!--macos-->Mac<!--/macos-->\n<!--windows-->old route<!--/windows-->\n")
    page = delivery.getting_started(tmp_path, "0.1.0", "windows-kit")
    assert "run Install Shift Happens.exe" in page and "Version 0.1.0" in page
    assert "Mac" not in page and "old route" not in page and "<!--" not in page
    with pytest.raises(ValueError, match="Unsafe"):
        delivery.getting_started(tmp_path, "0.1.0/../../outside", "windows-kit")


def test_the_packaged_check_finds_a_key_this_computers_folder_and_a_forbidden_word(tmp_path):
    """What must not ship is found anywhere in a file, also across the blocks a large file is read in."""
    spec = importlib.util.spec_from_file_location("verify_packaged", REPO / "scripts" / "verify_packaged.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    bundle = tmp_path / "bundle"
    (bundle / "_internal").mkdir(parents=True)
    (bundle / "_internal" / "module.bin").write_bytes(b"\0" * 5000 + b"It starts with sk-ant- and is shown once." + b"\0" * 5000)
    assert check.private([bundle], ["tube-7"]) == {"files_read": 1, "words": 1, "found": []}
    planted = {"an API key": ("sk-ant-" + "a1B2" * 10).encode(),
               "this user's folder": str(Path.home()).replace("\\", "/").upper().encode() + b"/wt-build",
               'the word "tube-7"': b"spectrum of Tube-7 after workup"}
    for what, content in planted.items():
        (bundle / "_internal" / "planted.bin").write_bytes(b"x" * (8 * 1024 * 1024 - 10) + content)   # across two blocks
        with pytest.raises(AssertionError) as caught:
            check.private([bundle], ["tube-7"])
        assert caught.value.args[0] == [("_internal/planted.bin", what)]
    (bundle / "_internal" / "planted.bin").unlink()
    (bundle / "TUBE-7 notes.txt").write_text("nothing")
    with pytest.raises(AssertionError, match="in its name"):
        check.private([bundle], ["tube-7"])


def test_a_kit_holding_a_private_path_inside_its_wheel_is_not_kept(tmp_path):
    """A link inside quick-start.pdf inside the app's wheel inside the kit zip can hold the build computer's user
    folder, where compression hides it from a scan of the zip alone."""
    import io
    import zipfile

    def kit(name, pdf):
        wheel = io.BytesIO()
        with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("reactionnmr/user_guide/quick-start.pdf", pdf)
        path = tmp_path / name
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("kit/app-0.1-py3-none-any.whl", wheel.getvalue())
        return path

    clean = kit("clean.zip", b"/URI (index.html)")
    delivery.refuse_private(clean)
    assert clean.is_file()
    for name, link in (("home.zip", Path.home().as_uri().encode() + b"/x/index.html"),
                       ("worktree.zip", b"/URI (file:///D:/wt" + b"-sh-start/src/index.html)")):
        leaking = kit(name, b"/URI (" + link + b")")
        with pytest.raises(SystemExit, match=r"was not kept: .*\.whl!reactionnmr/user_guide/quick-start\.pdf"):
            delivery.refuse_private(leaking)
        assert not leaking.exists()


def load_make_update(monkeypatch, published):
    """make_update.py with stand-ins for the pip build and for gh, which lists ``published`` and records each call."""
    import json
    import subprocess
    import zipfile

    spec = importlib.util.spec_from_file_location("make_update", REPO / "packaging" / "release" / "make_update.py")
    make_update = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_update)

    def app_wheel(repo, folder):
        wheel = folder / "reactionnmr_bridge-1.2.3-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("reactionnmr/build_info.json", json.dumps({"commit": "x"}))
        return wheel
    calls = []

    def run(command, **options):
        calls.append(command)
        listed = json.dumps([{"tagName": f"v{version}"} for version in published])
        return subprocess.CompletedProcess(command, 0, listed if command[:3] == ["gh", "release", "list"] else "", "")

    class Builder:          # each platform's make_kit.py: a kit named with the version, as the real ones are
        def __init__(self, platform):
            self.platform = platform

        def make_kit(self, output, token_file=None):
            kit = output / f"ShiftHappens-1.2.3-{self.platform}-kit.zip"
            with zipfile.ZipFile(kit, "w") as archive:
                archive.writestr("x/install", f"{self.platform} kit, token {'in' if token_file else 'out'}")
            return kit
    monkeypatch.setattr(make_update, "app_wheel", app_wheel)
    monkeypatch.setattr(make_update, "_builder", Builder)
    monkeypatch.setattr(make_update.subprocess, "run", run)
    return make_update, calls


def test_the_readme_names_each_kit_and_links_each_install_script_make_update_publishes(monkeypatch):
    """README.md is the install page: it names the kits as the latest release holds them, and its download links are
    the install scripts in the latest release of the repository the app reads."""
    import re
    make_update, _ = load_make_update(monkeypatch, [])
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert sorted(re.findall(r"`(ShiftHappens-[\w.-]+)`", text)) == sorted(make_update.KITS.values())
    base = f"https://github.com/{make_update.UPDATE_REPOSITORY}/releases/latest/download/"
    assert sorted(re.findall(r"https://github\.com/\S+/releases/latest/download/[\w.-]+", text)) == sorted(base + name for name in make_update.BOOTSTRAPS)


def test_a_dry_run_builds_both_kits_the_wheel_latest_json_and_their_checksums_and_names_the_gh_command(tmp_path, monkeypatch):
    """make_update.py: one release of the repository, the one place people download from and the one the
    app's Update button reads: both kits under names that stay the same, so the README links to
    releases/latest/download/<name>, the wheel, latest.json and SHA256SUMS.txt."""
    import json
    make_update, calls = load_make_update(monkeypatch, ["1.2.2", "1.2.0"])
    record, command = make_update.publish("Faster.", output=tmp_path / "update", dry_run=True, version="1.2.3")
    out = tmp_path / "update"
    wheel, manifest = out / "reactionnmr_bridge-1.2.3-py3-none-any.whl", out / "latest.json"
    windows, mac, sums = out / "ShiftHappens-windows-kit.zip", out / "ShiftHappens-macos-kit.zip", out / "SHA256SUMS.txt"
    win_sh, mac_sh = out / "install-windows.ps1", out / "install-macos.sh"
    assert json.loads(manifest.read_text()) == record == {
        "version": "1.2.3", "wheel": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "size": wheel.stat().st_size, "notes": "Faster.", "requires": make_update.requires(),
        "kits": {platform: {"name": kit.name, "sha256": hashlib.sha256(kit.read_bytes()).hexdigest(),
                            "size": kit.stat().st_size} for platform, kit in (("windows", windows), ("macos", mac))}}
    assert command == ["gh", "release", "create", "v1.2.3", str(windows), str(mac), str(wheel), str(manifest),
                       str(win_sh), str(mac_sh), str(sums),
                       "--repo", "ElkinGroup/Shift-Happens", "--title", "Shift Happens 1.2.3", "--notes",
                       "Faster.", "--latest"]
    assert sums.read_text().splitlines() == [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
                                             for path in (windows, mac, wheel, manifest, win_sh, mac_sh)]
    assert calls == [["gh", "release", "list", "--repo", "ElkinGroup/Shift-Happens", "--limit", "1000",
                      "--json", "tagName"]]                         # read only: nothing published
    # Public releases work without --update-token-file
    make_update.publish("Faster.", output=tmp_path / "update", version="1.2.3")
    assert calls[-1] == command
    assert "token out" in __import__("zipfile").ZipFile(windows).read("x/install").decode()
    token = tmp_path / "token"
    make_update.publish("Faster.", output=tmp_path / "update", version="1.2.3", token_file=token)
    assert calls[-1] == command                                     # with the token, the same command is run
    assert "token in" in __import__("zipfile").ZipFile(windows).read("x/install").decode()


def test_requires_names_the_installers_python_and_hashes_each_platform_s_pins_and_each_model_s_files(tmp_path, monkeypatch):
    """latest.json's ``requires``: what tells the app a wheel update from a kit update. Line ends
    do not change it; a pin, a model's setup script or the Python does, and installers naming two Pythons stop it."""
    make_update, _ = load_make_update(monkeypatch, [])
    names = {name for names in (*make_update.PACKAGES.values(), *make_update.MODELS.values()) for name in names}
    for name in [*names, *make_update.PYTHON_LINES]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((REPO / name).read_bytes())
    first = make_update.requires(tmp_path)
    assert first == make_update.requires() and first["python"] == "3.13.1"
    lists = tmp_path / make_update.PACKAGES["windows-x64"][0]
    lists.write_bytes(lists.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert make_update.requires(tmp_path) == first
    lists.write_bytes(lists.read_bytes() + b"extra==1.0\n")
    (tmp_path / "scripts/ShiftdbBridge.java").write_bytes(b"// changed")
    changed = make_update.requires(tmp_path)
    assert [key for key in first["packages"] if changed["packages"][key] != first["packages"][key]] == ["windows-x64"]
    assert [key for key in first["models"] if changed["models"][key] != first["models"][key]] == ["shiftdb"]
    script = tmp_path / "packaging/macos/install.sh"
    script.write_text(script.read_text(encoding="utf-8").replace("PYTHON_VERSION=3.13.1", "PYTHON_VERSION=3.13.2"), encoding="utf-8")
    with pytest.raises(SystemExit, match="different Pythons"):
        make_update.requires(tmp_path)


def kit_packages() -> dict[str, set[str]]:
    """Each kit route's installed distributions, by canonical name: the hashed pip lists, and on Intel Macs the
    conda-forge lock (under its PyPI names) with the pip rest and the kit's rainbow-api wheel."""
    import re

    def canonical(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    def pinned(path):
        return {canonical(line.split("==")[0]) for line in (REPO / path).read_text(encoding="utf-8").splitlines()
                if "==" in line and not line.startswith("#")}
    conda = {canonical(url.rsplit("/", 1)[1].rsplit("-", 2)[0])
             for url in (REPO / "packaging/macos/environment-macos-x86_64.txt").read_text(encoding="utf-8").split()
             if url.startswith("https://")}
    conda |= {pypi for name, pypi in {"pytorch": "torch", "matplotlib-base": "matplotlib"}.items() if name in conda}
    return {"windows": pinned("packaging/windows/requirements-windows-x64.txt"),
            "apple silicon": pinned("packaging/macos/requirements-macos-arm64.txt"),
            "intel mac": conda | pinned("packaging/macos/requirements-macos-x86_64.txt") | {"rainbow-api"}}


def test_every_package_the_analysis_workspace_imports_is_in_each_kit():
    """The Full analysis's workspace (overview.png) and helper (plot_windows) import matplotlib, which no kit carried:
    an installed Analysis failed on 2026-12-03. Every package they import, at any level, and every package the model's
    own code is told it can import, must be in each kit."""
    import ast

    names = {"numpy", "scipy", "matplotlib", "rdkit", "nmrglue"}       # what the model's code is told imports
    for source in ("workspace.py", "analysis_helper.py"):
        for node in ast.walk(ast.parse((REPO / "src/reactionnmr" / source).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names.add(node.module.split(".")[0])
    distribution = {"PIL": "pillow", "PySide6": "pyside6", "rainbow": "rainbow-api", "sklearn": "scikit-learn"}
    wanted = {distribution.get(name, name).lower() for name in names - set(sys.stdlib_module_names) - {"reactionnmr"}}
    assert "matplotlib" in wanted
    for route, packages in kit_packages().items():
        assert wanted <= packages, f"{route} kit lacks {sorted(wanted - packages)}"


def test_an_update_not_later_than_every_release_is_refused(tmp_path, monkeypatch):
    make_update, calls = load_make_update(monkeypatch, ["1.2.10", "1.2.3"])
    for version in ("1.2.3", "1.2.9"):
        with pytest.raises(SystemExit, match="1.2.10 is published already"):
            make_update.publish("Again.", output=tmp_path / "update", dry_run=True, version=version)
    assert not (tmp_path / "update").exists() and all(call[:3] == ["gh", "release", "list"] for call in calls)


def test_the_update_token_travels_only_as_the_kit_s_own_file(tmp_path):
    """make_kit.py --update-token-file: the token goes into the kit beside the wheel, which the scan allows there and
    nowhere else (inside the wheel, a loose file, deeper in the kit); the builder takes only a fine-grained token and
    never shows the file's contents."""
    token = "github_pat_" + "A1b2C3d4" * 10                         # made up, written in parts: no file holds one
    given = tmp_path / "token.txt"
    given.write_text(token + "\n")
    assert delivery.update_token(given) == token.encode() + b"\n" and delivery.update_token(None) is None
    for wrong in ("ghp_" + "A1b2C3d4" * 5, "not a token", token + " " + token):
        given.write_text(wrong)
        with pytest.raises(SystemExit, match="does not hold one fine-grained GitHub token") as caught:
            delivery.update_token(given)
        assert wrong not in str(caught.value)
    kit = {"kit/update-token": token.encode(), "kit/app.whl": {"pkg/__init__.py": b""}}
    assert scan_one(tmp_path, archive_bytes(kit))["found"] == []
    for members, where in (({"kit/app.whl": {"pkg/build_info.json": token.encode()}}, "kit.zip!kit/app.whl!pkg/build_info.json"),
                           ({"kit/deeper/update-token": token.encode()}, "kit.zip!kit/deeper/update-token"),
                           ({"kit/notes.txt": token.encode()}, "kit.zip!kit/notes.txt")):
        with pytest.raises(AssertionError) as caught:
            scan_one(tmp_path, archive_bytes(members))
        assert caught.value.args[0] == [(where, "a GitHub token")]
    loose = tmp_path / "tree"
    loose.mkdir()
    (loose / "update-token").write_text(token)
    with pytest.raises(AssertionError, match="a GitHub token"):
        check_module().private([loose])


def archive_bytes(members, comment=b""):
    """A zip archive in memory: {name: bytes or a dict of members (a zip inside)}."""
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, archive_bytes(data) if isinstance(data, dict) else data)
        archive.comment = comment
    return buffer.getvalue()


def test_only_a_member_s_compressed_data_is_left_unread(tmp_path):
    """Compressed bytes are close to random, and a short name pattern matches them by chance (a kit failed on a sample
    code found in no member, 2026-11-23). A word that occurs only inside one member's compressed data is not a find;
    the member's uncompressed contents are read instead."""
    import io
    import random
    import zipfile
    for seed in range(200):
        rng = random.Random(seed)       # varied text, which deflate compresses (it stores random bytes as they are)
        vocabulary = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randrange(3, 9))) for _ in range(300)]
        content = " ".join(rng.choice(vocabulary) for _ in range(3000)).encode()
        data = archive_bytes({"kit/notes.bin": content})
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.infolist()[0]
        start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        stored = data[start:start + info.compress_size]
        outside = data[:start] + data[start + info.compress_size:]
        words = [stored[i:i + 4].decode() for i in range(len(stored) - 4) if stored[i:i + 4].isalnum()
                 and stored[i:i + 4].islower() and stored[i:i + 4] not in content.lower() and stored[i:i + 4] not in outside.lower()]
        if words:
            break
    assert words, "no seed gave a word inside the compressed data alone"
    assert check_module().private([write(tmp_path, data)], [words[0]])["found"] == []


def check_module():
    spec = importlib.util.spec_from_file_location("verify_packaged", REPO / "scripts" / "verify_packaged.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def write(tmp_path, data, name="kit.zip"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def with_gap(gap):
    """Two members with readable bytes between them, as an archive tool may leave."""
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("kit/a.txt", b"first")
        archive.fp.write(gap)
        archive.start_dir = archive.fp.tell()
        archive.writestr("kit/b.txt", b"second")
    return buffer.getvalue()


def with_extra(extra):
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("kit/a.txt")
        info.extra = b"\xca\xfe" + len(extra).to_bytes(2, "little") + extra
        archive.writestr(info, b"first")
    return buffer.getvalue()


@pytest.mark.parametrize("data", [
    lambda: b"prefix that says tube-7 " + archive_bytes({"kit/README": b"nothing"}),
    lambda: with_gap(b"a gap that says tube-7"),
    lambda: archive_bytes({"kit/README": b"nothing"}) + b"trailing bytes that say tube-7",
    lambda: with_extra(b"an extra field that says tube-7"),
], ids=["prefix", "gap", "trailing", "extra field"])
def test_a_forbidden_word_outside_the_members_data_is_found(tmp_path, data):
    with pytest.raises(AssertionError, match="tube-7"):
        check_module().private([write(tmp_path, data())], ["tube-7"])


def test_a_forbidden_word_outside_a_nested_archive_s_members_data_is_found(tmp_path):
    nested = b"prefix tube-7 " + archive_bytes({"pkg/data.json": b"{}"})
    with pytest.raises(AssertionError) as caught:
        check_module().private([write(tmp_path, archive_bytes({"kit/app.whl": nested}))], ["tube-7"])
    assert ("kit.zip!kit/app.whl", 'the word "tube-7"') in caught.value.args[0]


def scan_one(tmp_path, data, name="kit.zip"):
    return check_module().private([write(tmp_path, data, name)], ["tube-7"])


@pytest.mark.parametrize("members, comment, where", [
    ({"kit/notes.txt": b"spectrum of Tube-7 after workup"}, b"", "kit.zip!kit/notes.txt"),
    ({"kit/tube-7 notes.txt": b"nothing"}, b"", "kit.zip!kit/tube-7 notes.txt"),
    ({"kit/app.whl": {"pkg/example.zip": {"run/log.txt": b"TUBE-7"}}}, b"", "kit.zip!kit/app.whl!pkg/example.zip!run/log.txt"),
    ({"kit/README": b"nothing"}, b"made from tube-7", "kit.zip"),
], ids=["content", "member name", "nested member", "archive comment"])
def test_a_forbidden_word_in_a_member_s_name_contents_nested_member_or_comment_is_found(tmp_path, members, comment, where):
    with pytest.raises(AssertionError) as caught:
        scan_one(tmp_path, archive_bytes(members, comment))
    assert where in {place for place, _ in caught.value.args[0]}, caught.value.args[0]


def test_a_private_name_in_a_wheel_s_member_is_found(tmp_path):
    import re
    names = REPO / "packaging" / "private-names.txt"
    if not names.is_file():
        pytest.skip("the list of private names stays in the private repository")
    listed = names.read_text(encoding="utf-8")
    pattern = next(line for line in listed.splitlines() if re.fullmatch(r"[a-z]+\[-_\]\d+", line.strip()))
    private = pattern.replace("[-_]", "_").upper()                  # written out from its pattern, as in test_release
    with pytest.raises(AssertionError, match=r"pkg/table\.json.*labmate"):
        scan_one(tmp_path, archive_bytes({"kit/app.whl": {"pkg/table.json": f'{{"tube": "{private}"}}'.encode()}}))


def test_a_member_that_cannot_be_read_is_a_find(tmp_path):
    """Nothing can hide by being unreadable: a member whose bytes no longer match its checksum fails the kit."""
    import zipfile
    import io
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("kit/data.bin", b"stored bytes that will be changed")
    data = buffer.getvalue().replace(b"stored bytes that will be changed", b"STORED bytes that will be changed")
    with pytest.raises(AssertionError, match="a member that could not be read"):
        scan_one(tmp_path, data)

