"""Write the hashed package lists the Mac kit installs from, each package at the version tested on Windows
(requirements-windows-tested.txt) where the platform has it.

Apple silicon (no option): requirements-macos-arm64.txt, the app's runtime packages for macOS 14+ with Python 3.13.
pip resolves for the Mac without installing (``--platform macosx_14_0_arm64 --only-binary=:all: --dry-run --report``)
and gives each wheel's address and hash. pip evaluates environment markers for the computer it runs on, not for the
target, so the result is walked again here with the Mac's markers: what only Windows needs (pywin32-ctypes for keyring,
colorama for tqdm) is dropped, and a package the Mac needs that was not resolved stops the script.

Intel (``--intel MICROMAMBA``): PyTorch's last macOS x86_64 wheels are 2.2.2, built for NumPy 1.x, which the app and
the pinned SciPy no longer accept; conda-forge still builds pytorch, rdkit and the other compiled packages for osx-64.
micromamba (the binary given) solves INTEL_CONDA for osx-64 without installing, and the solution is written as
environment-macos-x86_64.txt, an explicit lock (each package's address with its SHA-256, which micromamba checks).
All compiled packages come from there, so that one OpenMP runtime is loaded (pytorch's and scikit-learn's PyPI wheels
each carry their own on macOS, which aborts a process that loads both). requirements-macos-x86_64.txt holds the rest:
the runtime packages conda does not provide, hashed for macOS 13 x86_64 (pure Python, and PySide6's universal2
wheels). Every requirement of the app and of those packages must be met by one list or the other at a version it
accepts, or the script stops. rainbow-api has no Intel Mac wheel; the kit carries it as pure Python (make_kit.py).

Usage: python packaging/macos/lock_requirements.py [--intel MICROMAMBA]   (from the repository; needs pip, packaging
and the network)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO = Path(__file__).resolve().parents[2]
PYTHON = "3.13"


def markers(system: str, machine: str) -> dict:
    return dict(default_environment(), sys_platform=system.lower(), platform_system=system, platform_machine=machine,
                os_name="posix", python_version=PYTHON, python_full_version=PYTHON + ".1", implementation_name="cpython",
                platform_python_implementation="CPython")


MAC = markers("Darwin", "arm64")
INTEL = markers("Darwin", "x86_64")
# What the Intel route takes from conda-forge: Python and every compiled package the app or the predictors load, at
# the Windows-tested version; pytorch 2.14.1 is conda-forge's newest osx-64 build (2.15.0 on Windows).
INTEL_CONDA = ["python=3.13", "numpy=2.5.3", "scipy=1.18.1", "scikit-learn=1.9.1", "pandas=2.3.3", "contourpy=1.4.0",
               "rdkit=2026.03.6", "pytorch=2.14.1=cpu_generic*", "imagecodecs=2026.11.11", "lxml=6.1.3",
               "pillow=12.3.0", "pydantic-core=2.46.5", "jiter=0.19.0", "markupsafe=3.0.3"]
# rdkit 2026.03.6 needs libpq, which conda-forge builds for macOS 13.3 or later; PySide6 6.11 needs 13.
INTEL_MACOS = "13.3"
CONDA_NAMES = {"pytorch": "torch", "matplotlib-base": "matplotlib"}   # conda-forge names that differ from PyPI's
KIT_WHEELS = {"rainbow-api"}                    # in the kit as a wheel of its own


def wanted() -> list[Requirement]:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return [Requirement(text) for text in project["dependencies"] + project["optional-dependencies"]["predict"]]


def tested_pins() -> list[str]:
    pins = [line for line in (REPO / "requirements-windows-tested.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.startswith(("#", "-"))]
    return [line.split("+")[0] if line.startswith("torch==") else line for line in pins]   # PyPI's torch, not the CPU build


def pip_report(requirements: list[str], platforms: list[str], constraints: list[str], no_deps: bool = False) -> dict:
    """pip's resolution for the target, without installing: {canonical name: report item}."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "wanted.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
        (folder / "pins.txt").write_text("\n".join(constraints) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
                        "--disable-pip-version-check", "--report", str(folder / "report.json"), "--target", str(folder / "t"),
                        *(option for platform in platforms for option in ("--platform", platform)),
                        "--python-version", PYTHON, "--implementation", "cp", "--only-binary=:all:",
                        *(["--no-deps"] if no_deps else []), "-r", str(folder / "wanted.txt"), "-c", str(folder / "pins.txt")],
                       check=True)
        return {canonicalize_name(item["metadata"]["name"]): item
                for item in json.loads((folder / "report.json").read_text(encoding="utf-8"))["install"]}


def hashed(items: list[dict], header: list[str]) -> str:
    lines = list(header)
    for item in sorted(items, key=lambda item: canonicalize_name(item["metadata"]["name"])):
        if not item["download_info"]["url"].endswith(".whl"):
            raise SystemExit(f"{item['metadata']['name']} has no wheel at {item['metadata']['version']}.")
        lines.append(f'{item["metadata"]["name"]}=={item["metadata"]["version"]} \\\n'
                     f'    --hash=sha256:{item["download_info"]["archive_info"]["hashes"]["sha256"]}')
    return "\n".join(lines) + "\n"


def arm64() -> None:
    output = REPO / "packaging" / "macos" / "requirements-macos-arm64.txt"
    resolved = pip_report(list(map(str, wanted())), ["macosx_14_0_arm64"], tested_pins())
    needed, pending = {}, wanted()
    while pending:
        requirement = pending.pop()
        if requirement.marker and not requirement.marker.evaluate(dict(MAC, extra="")):
            continue
        name = canonicalize_name(requirement.name)
        if name in needed:
            continue
        if name not in resolved:
            raise SystemExit(f"The Mac needs {requirement} but pip did not resolve it; add its pin and run again.")
        needed[name] = resolved[name]
        pending.extend(Requirement(text) for text in resolved[name]["metadata"].get("requires_dist", []))
    output.write_text(hashed(list(needed.values()), [
        "# The app's runtime packages on macOS 14 or later with Apple silicon, Python 3.13: each at the version tested on",
        "# Windows, with the SHA-256 of its macOS wheel, so that pip installs exactly these files (--require-hashes).",
        "# Made by packaging/macos/lock_requirements.py; do not edit by hand. The app itself comes from the kit's wheel."]),
        encoding="utf-8", newline="\n")
    print(f"{len(needed)} packages written to {output.relative_to(REPO)}; left out as not needed on the Mac: "
          f"{sorted(set(resolved) - set(needed))}")


def runtime_names() -> set[str]:
    """The Mac's runtime packages: those of the Apple-silicon list."""
    listed = (REPO / "packaging" / "macos" / "requirements-macos-arm64.txt").read_text(encoding="utf-8")
    return {canonicalize_name(line.split("==")[0]) for line in listed.splitlines() if "==" in line}


def conda_solve(micromamba: str, platform: str, specs: list[str], macos: str = INTEL_MACOS) -> list[dict]:
    """micromamba's dry-run solution for platform: one record per package (name, version, url, sha256)."""
    with tempfile.TemporaryDirectory() as root:
        done = subprocess.run([micromamba, "create", "-n", "lock", "--dry-run", "--json", "--platform", platform,
                               "-c", "conda-forge", "--override-channels", *specs], capture_output=True, text=True,
                              env=dict(os.environ, MAMBA_ROOT_PREFIX=root, CONDA_OVERRIDE_OSX=macos))
    answer = json.loads(done.stdout or "{}")
    if not answer.get("success"):
        raise SystemExit(f"conda-forge has no solution for {platform}: {answer.get('solver_problems') or done.stderr[-2000:]}")
    return sorted(answer["actions"]["FETCH"], key=lambda package: package["name"])


def intel_lists(micromamba: str, conda_platform: str, pip_platforms: list[str], target: dict) -> tuple[str, str]:
    """The explicit conda lock and the hashed pip list for one Intel-route platform (osx-64 for the kit; linux-64 to
    test the route on the cluster). Stops when a requirement is met by neither at a version it accepts."""
    packages = conda_solve(micromamba, conda_platform, INTEL_CONDA)
    conda = {canonicalize_name(CONDA_NAMES.get(package["name"], package["name"])): package["version"] for package in packages}
    pins = {canonicalize_name(line.split("==")[0]): line for line in tested_pins()}
    from_pip = sorted(pins[name] for name in runtime_names() - set(conda) - KIT_WHEELS)
    resolved = pip_report(from_pip, pip_platforms, [], no_deps=True)
    met, pending = set(), wanted()
    while pending:
        requirement = pending.pop()
        if requirement.marker and not requirement.marker.evaluate(dict(target, extra="")):
            continue
        name = canonicalize_name(requirement.name)
        if name in KIT_WHEELS or name in met:
            continue
        version = conda.get(name) or (resolved[name]["metadata"]["version"] if name in resolved else None)
        if version is None or not requirement.specifier.contains(Version(version), prereleases=True):
            raise SystemExit(f"{requirement} is met by neither conda-forge ({conda.get(name)}) nor the pip list.")
        met.add(name)
        if name in resolved:
            pending.extend(Requirement(text) for text in resolved[name]["metadata"].get("requires_dist", []))
    print(f"{conda_platform}: left out as nothing there needs them: {sorted(set(resolved) - met)}")
    resolved = {name: item for name, item in resolved.items() if name in met}
    lock ="\n".join([f"# The conda-forge part of the Intel-Mac environment ({conda_platform}): Python and every compiled "
                      "package, solved by", f"# micromamba for macOS {INTEL_MACOS} from {' '.join(INTEL_CONDA)}.",
                      "# Each line is a package's address and its SHA-256, which micromamba checks. Made by "
                      "packaging/macos/lock_requirements.py --intel; do not edit by hand.", "@EXPLICIT",
                      *(f"{package['url']}#sha256:{package['sha256']}" for package in packages)]) + "\n"
    listed = hashed(list(resolved.values()), [
        f"# The rest of the Intel-Mac environment, installed with --no-deps over the conda-forge part (environment-"
        f"{'macos-x86_64' if conda_platform == 'osx-64' else conda_platform}.txt):",
        "# the runtime packages conda does not provide, at the version tested on Windows, with the SHA-256 of their wheel.",
        "# Made by packaging/macos/lock_requirements.py --intel; do not edit by hand. rainbow-api and the app come from the kit."])
    return lock, listed


def intel(micromamba: str) -> None:
    lock, listed = intel_lists(micromamba, "osx-64", ["macosx_13_0_x86_64"], INTEL)
    folder = REPO / "packaging" / "macos"
    (folder / "environment-macos-x86_64.txt").write_text(lock, encoding="utf-8", newline="\n")
    (folder / "requirements-macos-x86_64.txt").write_text(listed, encoding="utf-8", newline="\n")
    print(f"{lock.count('#sha256:')} conda-forge packages and {listed.count('--hash')} wheels written for Intel Macs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--intel", metavar="MICROMAMBA", help="write the Intel lists, solving with this micromamba")
    options = parser.parse_args()
    intel(options.intel) if options.intel else arm64()
