"""Write packaging/windows/requirements-windows-x64.txt: the app's runtime packages for 64-bit Windows, each at the
version of the tested Windows build (requirements-windows-tested.txt) with the SHA-256 of its Windows wheel.

The install kit's install.ps1 installs exactly these files (--require-hashes). pip resolves for Windows without
installing (``--platform win_amd64 --only-binary=:all: --dry-run --report``) and gives each wheel's address and hash;
the result is walked again with Windows' markers, so that test and build tools in the tested set (pytest, ruff)
are left out. torch comes from PyPI: its Windows wheel is the CPU build the tested set names ``+cpu`` from PyTorch's
own index, so the kit downloads from PyPI only.

Usage: python packaging/windows/lock_requirements.py   (from the repository; needs pip and packaging, and the network)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parents[2]
PYTHON = "3.13"
WINDOWS = dict(default_environment(), sys_platform="win32", platform_system="Windows", platform_machine="AMD64",
               os_name="nt", python_version=PYTHON, python_full_version=PYTHON + ".1", implementation_name="cpython",
               platform_python_implementation="CPython")
OUTPUT = REPO / "packaging" / "windows" / "requirements-windows-x64.txt"


def main() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    wanted = [Requirement(text) for text in project["dependencies"] + project["optional-dependencies"]["predict"]]
    pins = [line.split("+")[0] for line in (REPO / "requirements-windows-tested.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.startswith(("#", "-"))]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "wanted.txt").write_text("\n".join(map(str, wanted)) + "\n", encoding="utf-8")
        (folder / "pins.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
                        "--disable-pip-version-check", "--isolated", "--report", str(folder / "report.json"),
                        "--target", str(folder / "t"), "--platform", "win_amd64", "--python-version", PYTHON,
                        "--implementation", "cp", "--only-binary=:all:", "-r", str(folder / "wanted.txt"),
                        "-c", str(folder / "pins.txt")], check=True)
        resolved = {canonicalize_name(item["metadata"]["name"]): item
                    for item in json.loads((folder / "report.json").read_text(encoding="utf-8"))["install"]}
    needed, pending = {}, list(wanted)
    while pending:
        requirement = pending.pop()
        if requirement.marker and not requirement.marker.evaluate(dict(WINDOWS, extra="")):
            continue
        name = canonicalize_name(requirement.name)
        if name in needed:
            continue
        if name not in resolved:
            raise SystemExit(f"Windows needs {requirement} but pip did not resolve it; add its pin and run again.")
        needed[name] = resolved[name]
        pending.extend(Requirement(text) for text in resolved[name]["metadata"].get("requires_dist", []))
    tested = {canonicalize_name(line.split("==")[0]): line.split("==")[1] for line in pins}
    differs = [f"{name} {needed[name]['metadata']['version']} (tested {tested.get(name)})" for name in sorted(needed)
               if tested.get(name) != needed[name]["metadata"]["version"]]
    if differs:
        raise SystemExit(f"Not at the tested version: {', '.join(differs)}. Pin them in requirements-windows-tested.txt.")
    lines = ["# The app's runtime packages on 64-bit Windows, Python 3.13: each at the version of the tested Windows build,",
             "# with the SHA-256 of its Windows wheel, so that pip installs exactly these files (--require-hashes).",
             "# Made by packaging/windows/lock_requirements.py; do not edit by hand. The app itself comes from the kit's wheel."]
    for name in sorted(needed):
        item = needed[name]
        if not item["download_info"]["url"].endswith(".whl"):
            raise SystemExit(f"{name} has no Windows wheel at {item['metadata']['version']}.")
        lines.append(f'{item["metadata"]["name"]}=={item["metadata"]["version"]} \\\n'
                     f'    --hash=sha256:{item["download_info"]["archive_info"]["hashes"]["sha256"]}')
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(needed)} packages written to {OUTPUT.relative_to(REPO)}; "
          f"in the tested set but not needed to run: {sorted(set(tested) - set(needed))}")


if __name__ == "__main__":
    main()
