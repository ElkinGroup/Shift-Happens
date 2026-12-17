"""Build dist/ShiftHappens-<version>-windows-kit.zip: the small download (about 54 MB) that installs Shift Happens on
64-bit Windows by fetching Python, the pinned packages and the prediction models during the install.

The zip's top level is what the chemist sees on opening it: "Install Shift Happens.exe" (the installer window, built
here from kit/Setup.cs), START-HERE.html with the user guide beside it in user-guide/, and kit/, which holds
install.ps1, kit.json (the version and what it installs: make_update.requires), the hashed
requirements, the app's wheel, the three predictor setup scripts with the nmrshiftdb2 bridge, the icon and the licence
texts. Explorer's Extract All puts these in a folder named after the zip; opened inside the zip, the installer finds
the zip and unpacks it itself.

With ``--update-token-file``, kit/ also carries ``update-token``, the read-only token for a private repository of
updates, which install.ps1 puts beside the program's environment for the app's Update button;
it is outside the wheel, and a kit without it reads the public releases.

Usage: python packaging/windows/make_kit.py [--output FOLDER] [--update-token-file FILE]
(Windows only: the installer window is compiled by the .NET Framework's C# compiler, which every Windows 10 and 11
has; needs PySide6 for the icon, pip and setuptools; offline)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packaging" / "windows"))
from make_delivery import (TOKEN_MEMBER, app_wheel, bridge_files, getting_started, guide_files,  # noqa: E402
                           license_files, refuse_private, update_token)

SCRIPTS = ("setup_csp5.py", "setup_nmrnet.py", "setup_shiftdb.py", "ShiftdbBridge.java")
EXE = "Install Shift Happens.exe"
SOURCE = REPO / "packaging" / "windows" / "kit"
FRAMEWORK = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319"
REFERENCES = ("WPF/PresentationFramework.dll", "WPF/PresentationCore.dll", "WPF/WindowsBase.dll", "System.Xaml.dll",
              "System.Web.Extensions.dll", "System.IO.Compression.dll", "System.IO.Compression.FileSystem.dll",
              "System.Drawing.dll")


def compile_installer(icon: Path, target: Path, version: str) -> Path:
    """Install Shift Happens.exe from kit/Setup.cs, with the app's icon, the manifest that keeps it from asking for
    administrator rights, and the app's version, which Windows shows in the file's properties."""
    compiler = FRAMEWORK / "csc.exe"
    if not compiler.is_file():
        raise SystemExit(f"The Windows kit is built on Windows: {compiler} (the .NET Framework 4 C# compiler) is missing.")
    numbers = ".".join((re.match(r"\d+(?:\.\d+)*", version).group().split(".") + ["0"] * 4)[:4])   # Windows' four
    stamp = target.with_name("Version.cs")
    stamp.write_text(f'[assembly: System.Reflection.AssemblyVersion("{numbers}")]\n'
                     f'[assembly: System.Reflection.AssemblyFileVersion("{numbers}")]\n'
                     f'[assembly: System.Reflection.AssemblyInformationalVersion("{version}")]\n', encoding="utf-8")
    result = subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:anycpu", "/optimize",
                             f"/out:{target}", f"/win32manifest:{SOURCE / 'setup.manifest'}", f"/win32icon:{icon}",
                             *(f"/r:{FRAMEWORK / name}" for name in REFERENCES), str(SOURCE / "Setup.cs"), str(stamp)],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit("The installer window did not compile:\n" + result.stdout + result.stderr)
    return target


def kit_record(version: str) -> bytes:
    """kit.json: the version and what this kit installs, the record the app compares with latest.json's."""
    spec = importlib.util.spec_from_file_location("make_update", REPO / "packaging" / "release" / "make_update.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (json.dumps({"version": version, **module.requires(REPO)}, indent=1) + "\n").encode("utf-8")


def make_kit(output: Path, token_file: Path | None = None) -> Path:
    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    token = update_token(token_file)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        wheel = app_wheel(REPO, folder)
        subprocess.run([sys.executable, str(REPO / "packaging" / "make_icons.py"), str(folder)], check=True,
                       env=dict(os.environ, PYTHONPATH=str(REPO / "src")))
        kit = {"install.ps1": SOURCE / "install.ps1",
               "requirements-windows-x64.txt": REPO / "packaging/windows/requirements-windows-x64.txt",
               wheel.name: wheel, "ShiftHappens.ico": folder / "ShiftHappens.ico",
               **{script: REPO / "scripts" / script for script in SCRIPTS},
               **bridge_files(REPO, "java8"),   # the bridge compiled, so no JDK is fetched to compile it
               **license_files(REPO)}
        members = {EXE: compile_installer(folder / "ShiftHappens.ico", folder / EXE, version), **guide_files(REPO),
                   **{f"kit/{name}": path for name, path in kit.items()}}
        written = {"START-HERE.html": getting_started(REPO, version, "windows-kit").encode("utf-8"),
                   "kit/kit.json": kit_record(version), **({f"kit/{TOKEN_MEMBER}": token} if token else {})}
        output.mkdir(parents=True, exist_ok=True)
        archive_path = output / f"ShiftHappens-{version}-windows-kit.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, path in [*members.items(), *dict.fromkeys(written).items()]:
                info = zipfile.ZipInfo(member, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                data = written[member] if path is None else path.read_bytes()
                if member.endswith(".ps1"):      # PowerShell 5.1 reads CRLF scripts as written
                    data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                archive.writestr(info, data)
    refuse_private(archive_path)
    print(f"{archive_path} ({archive_path.stat().st_size / 1e6:.1f} MB)")
    return archive_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=REPO / "dist")
    parser.add_argument("--update-token-file", type=Path, help="a file holding a read-only token for a private "
                        "repository of updates; a public one is read without a token")
    arguments = parser.parse_args()
    make_kit(arguments.output, arguments.update_token_file)
