"""Build dist/ShiftHappens-<version>-macos-kit.zip: what a chemist downloads to install Shift Happens on a Mac.

The zip holds one folder, ShiftHappens-<version>-macos-kit/, so that the Finder's Archive Utility, Safari's automatic
unzipping and ``unzip`` all give ~/Downloads/ShiftHappens-<version>-macos-kit/. In it: START-HERE.html, the user
guide it links to (user-guide/) and, one folder down, installer/Install Shift Happens.app. The chemist opens
START-HERE.html and pastes its one line into Terminal (install-macos.sh, which fetches this kit with curl and runs
install.sh): nothing curl fetches is quarantined, so macOS asks nothing. The app is the other route, after the
first-open detour every unsigned app takes (START-HERE.html shows it).

The app is a plain bundle written here, with no compiled code, so a Windows computer can build it: an Info.plist, an
executable shell script (launcher.sh) that starts window.js under /usr/bin/osascript (the progress window, which runs
install.sh hidden) and has Terminal run install.sh when the window does not get it going, and everything else in
Contents/Resources: install.sh, window.js, launcher.sh once more (install.sh makes the uninstaller's executable from
it), the hashed package lists for Apple silicon
and for Intel Macs (with the Intel route's conda-forge lock), the app's wheel, a pure-Python wheel of rainbow-api for
Intel Macs (it publishes none for them), the three predictor setup scripts with the nmrshiftdb2 bridge, the icon and
the licence texts. All of it sits inside the bundle because macOS runs a quarantined app from a random read-only copy
of the bundle alone (App Translocation), where files beside the app are out of reach. The executable bits (the
script, install.sh) are the zip members' Unix modes, which the Archive Utility and unzip apply.

Beside install.sh, kit.json records what the kit installs.
With ``--update-token-file``, the app also carries ``update-token``, the read-only token for a private repository of
updates, which install.sh puts beside the program's environment.

Usage: python packaging/macos/make_kit.py [--output FOLDER] [--update-token-file FILE]   (needs PySide6 for the icon, pip and setuptools; offline)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from importlib import metadata
import importlib.util
import json
import os
import plistlib
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packaging" / "windows"))
from make_delivery import (TOKEN_MEMBER, app_wheel, bridge_files, getting_started, guide_files,  # noqa: E402
                           license_files, refuse_private, update_token)

APP = "installer/Install Shift Happens.app/Contents"
EXECUTABLE = "Install Shift Happens"
# The app's executable, and the uninstaller's: the progress window, or Terminal when the window does not get install.sh
# going.
LAUNCHER = REPO / "packaging" / "macos" / "launcher.sh"
SCRIPTS = ("setup_csp5.py", "setup_nmrnet.py", "setup_shiftdb.py", "ShiftdbBridge.java")
LISTS = ("requirements-macos-arm64.txt", "requirements-macos-x86_64.txt", "environment-macos-x86_64.txt")
STAMP = (2026, 1, 1, 0, 0, 0)


def pure_wheel(name: str, folder: Path) -> Path:
    """A py3-none-any wheel of an installed distribution's Python files, licence files and metadata, without its
    compiled accelerators: rainbow-api reads Agilent files in pure Python when they are absent, and publishes no Intel
    Mac wheel. Fixed timestamps, so the same installed files give the same wheel. The installed version must be the
    tested pin."""
    distribution = metadata.distribution(name)
    pinned = next(line.split("==")[1] for line in (REPO / "requirements-windows-tested.txt").read_text().splitlines()
                  if line.lower().startswith(name.lower() + "=="))
    if distribution.version != pinned:
        raise SystemExit(f"{name} {distribution.version} is installed here, not the tested {pinned}.")
    stem = f"{distribution.metadata['Name'].replace('-', '_')}-{distribution.version}"
    info = f"{stem}.dist-info"
    members = {str(path): path.locate().read_bytes() for path in distribution.files
               if (str(path).endswith(".py") and "__pycache__" not in str(path)) or str(path).startswith(f"{info}/licenses/")}
    members[f"{info}/METADATA"] = distribution.read_text("METADATA").encode("utf-8")
    members[f"{info}/WHEEL"] = (b"Wheel-Version: 1.0\nGenerator: Shift Happens make_kit.py\nRoot-Is-Purelib: true\n"
                                b"Tag: py3-none-any\n")
    record = [f"{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}"
              for path, data in sorted(members.items())]
    members[f"{info}/RECORD"] = ("\n".join(record + [f"{info}/RECORD,,"]) + "\n").encode("utf-8")
    wheel = folder / f"{stem}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in members.items():
            archive.writestr(zipfile.ZipInfo(path, date_time=STAMP), data, compress_type=zipfile.ZIP_DEFLATED)
    return wheel


def release_needs() -> dict:
    """make_update.requires(): what this kit installs, which install.sh records as installed.json for the app to
    compare with a release's needs. Loaded by its path, as make_update loads this file."""
    spec = importlib.util.spec_from_file_location("make_update", REPO / "packaging" / "release" / "make_update.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.requires(REPO)


def info_plist(version: str) -> bytes:
    """The installer app's Info.plist. No LSMinimumSystemVersion: on a macOS too old for Shift Happens, install.sh
    says so in its own sentence, where the Finder's refusal would name no version."""
    return plistlib.dumps({
        "CFBundleExecutable": EXECUTABLE, "CFBundleIdentifier": "edu.mit.elkinlab.shifthappens.installer",
        "CFBundleName": EXECUTABLE, "CFBundleDisplayName": EXECUTABLE, "CFBundleIconFile": "ShiftHappens.icns",
        "CFBundlePackageType": "APPL", "CFBundleShortVersionString": version, "CFBundleVersion": version,
        "CFBundleInfoDictionaryVersion": "6.0", "NSHighResolutionCapable": True})


def make_kit(output: Path, token_file: Path | None = None) -> Path:
    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    name = f"ShiftHappens-{version}-macos-kit"
    token = update_token(token_file)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        wheel = app_wheel(REPO, folder)
        subprocess.run([sys.executable, str(REPO / "packaging" / "make_icons.py"), str(folder)], check=True,
                       env=dict(os.environ, PYTHONPATH=str(REPO / "src")))
        rainbow = pure_wheel("rainbow-api", folder)
        resources = {"install.sh": REPO / "packaging/macos/install.sh", "window.js": REPO / "packaging/macos/window.js",
                     "launcher.sh": LAUNCHER,
                     **{name: REPO / "packaging" / "macos" / name for name in LISTS},
                     wheel.name: wheel, rainbow.name: rainbow, "ShiftHappens.icns": folder / "ShiftHappens.icns",
                     **{script: REPO / "scripts" / script for script in SCRIPTS},
                     **bridge_files(REPO, "java17"),  # the bridge compiled, so no JDK is fetched to compile it
                     **license_files(REPO)}
        written = {"START-HERE.html": getting_started(REPO, version, "macos").encode("utf-8"),
                   f"{APP}/Info.plist": info_plist(version), f"{APP}/MacOS/{EXECUTABLE}": LAUNCHER.read_bytes(),
                   f"{APP}/Resources/kit.json": json.dumps({"version": version, **release_needs()}, indent=1).encode(),
                   **({f"{APP}/Resources/{TOKEN_MEMBER}": token} if token else {})}
        members = {**{f"{APP}/Resources/{member}": source for member, source in resources.items()},
                   **guide_files(REPO),           # the user guide START-HERE.html links to
                   **dict.fromkeys(written)}
        executable = {f"{APP}/MacOS/{EXECUTABLE}", f"{APP}/Resources/install.sh"}
        # Every folder gets an entry of its own with its mode, rather than whatever the unzipper picks.
        folders = sorted({"/".join(member.split("/")[:depth]) for member in members
                          for depth in range(1, member.count("/") + 1)})
        output.mkdir(parents=True, exist_ok=True)
        kit = output / f"{name}.zip"
        with zipfile.ZipFile(kit, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member in [name, *(f"{name}/{folder}" for folder in folders)]:
                info = zipfile.ZipInfo(member + "/", date_time=STAMP)
                info.create_system = 3
                info.external_attr = (0o40755 << 16) | 0x10    # a Unix folder, and MS-DOS's folder flag
                archive.writestr(info, b"")
            for member, source in members.items():
                info = zipfile.ZipInfo(f"{name}/{member}", date_time=STAMP)
                info.create_system = 3     # Unix, so that unzip and Archive Utility apply the mode below
                info.external_attr = (0o100755 if member in executable else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                data = written[member] if source is None else source.read_bytes()
                if member in executable or member.endswith((".js", ".sh")):
                    data = data.replace(b"\r\n", b"\n")      # a Windows checkout's line ends would stop bash
                archive.writestr(info, data)
    refuse_private(kit)
    print(f"{kit} ({kit.stat().st_size / 1e6:.0f} MB)")
    return kit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=REPO / "dist")
    parser.add_argument("--update-token-file", type=Path, help="a file holding a read-only token for a private "
                        "repository of updates; a public one is read without a token")
    arguments = parser.parse_args()
    make_kit(arguments.output, arguments.update_token_file)
