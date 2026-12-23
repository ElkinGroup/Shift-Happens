"""Publish a release of Shift Happens to the repository ``UPDATE_REPOSITORY`` (``src/reactionnmr/__init__.py``),
the one place people download it from and the one installed apps read for their Update button
(``reactionnmr.ui.workbench.release``):

    python packaging/release/make_update.py [--update-token-file FILE] --notes "One sentence on what changed." [--dry-run]

The release: tag ``vX.Y.Z`` (``pyproject.toml``'s version, which must be later than every release already there: no
installed app takes another build of the same version) with these assets:

- ``ShiftHappens-windows-kit.zip`` and ``ShiftHappens-macos-kit.zip``: the install kits (one Mac kit serves Apple
  silicon and Intel), each carrying the read-only token of ``--update-token-file`` if given, under names that stay the same
  from release to release, so the README links to ``releases/latest/download/<name>``;
- the app's wheel and ``latest.json`` (``{"version", "wheel", "sha256", "size", "notes", "requires", "kits"}``),
  what the Update button installs: the wheel alone when ``requires`` matches the
  installation's ``installed.json``, else the kit;
- ``SHA256SUMS.txt``, the SHA-256 of each.

Every file passes the same privacy scan as a kit (``make_delivery.refuse_private``) before anything is published.
Publishing runs the GitHub CLI, ``gh``, signed in as an account that can write to the repository; the read-only token
goes only into the kits. ``--dry-run`` builds and scans every file, without a token if none is given, and prints the
``gh`` command without running it.

NMRNet's trimmed models are a release of their own, made once (tag ``setup_nmrnet.MODELS_TAG``),
which the kits' install scripts read, with the token when a kit carries one.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packaging" / "windows"))
sys.path.insert(0, str(REPO / "src"))
from make_delivery import app_wheel, digest, refuse_private  # noqa: E402
from reactionnmr import UPDATE_REPOSITORY  # noqa: E402

KITS = {"windows": "ShiftHappens-windows-kit.zip", "macos": "ShiftHappens-macos-kit.zip"}
BOOTSTRAPS = {
    "install-windows.ps1": "packaging/windows/install-windows.ps1",
    "install-macos.sh": "packaging/macos/install-macos.sh",
}
# What each part of ``requires`` is the SHA-256 of: the files, one after another, with Windows line ends read as
# Unix ones.
PACKAGES = {"windows-x64": ("packaging/windows/requirements-windows-x64.txt",),
            "macos-arm64": ("packaging/macos/requirements-macos-arm64.txt",),
            "macos-x86_64": ("packaging/macos/environment-macos-x86_64.txt", "packaging/macos/requirements-macos-x86_64.txt")}
MODELS = {"csp5": ("scripts/setup_csp5.py",), "nmrnet": ("scripts/setup_nmrnet.py",),
          "shiftdb": ("scripts/setup_shiftdb.py", "scripts/ShiftdbBridge.java")}
PYTHON_LINES = {"packaging/windows/kit/install.ps1": r"^\$PythonVersion = '([\d.]+)'", "packaging/macos/install.sh": r"^PYTHON_VERSION=([\d.]+)"}


def _files_digest(repo: Path, names) -> str:
    checksum = hashlib.sha256()
    for name in names:
        checksum.update((repo / name).read_bytes().replace(b"\r\n", b"\n"))   # the same from any checkout
    return checksum.hexdigest()


def requires(repo: Path = REPO) -> dict:
    """What a release needs installed beside its wheel: the installers' Python, and the SHA-256
    of each platform's pinned lists and of each model's pinning files. Both kit builders write it into ``kit.json``."""
    matches = [re.search(pattern, (repo / name).read_text(encoding="utf-8"), re.M) for name, pattern in PYTHON_LINES.items()]
    pythons = {match.group(1) if match else None for match in matches}
    if len(pythons) != 1 or None in pythons:
        raise SystemExit(f"The installers name different Pythons or none ({sorted(map(str, pythons))}); make them agree.")
    return {"python": pythons.pop(), "packages": {key: _files_digest(repo, names) for key, names in PACKAGES.items()},
            "models": {key: _files_digest(repo, names) for key, names in MODELS.items()}}


def _numbers(version: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def _builder(platform: str):
    """packaging/<platform>/make_kit.py, loaded by its path: both are named make_kit."""
    spec = importlib.util.spec_from_file_location(f"make_kit_{platform}", REPO / "packaging" / platform / "make_kit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def published_versions(repository: str) -> list[str]:
    """The versions of every release in ``repository`` (drafts too); raises OSError when ``gh`` cannot read them."""
    try:
        done = subprocess.run(["gh", "release", "list", "--repo", repository, "--limit", "1000", "--json", "tagName"],
                              capture_output=True, text=True)
    except OSError as error:
        raise OSError(f"gh could not be run ({error})") from None
    if done.returncode:
        raise OSError(done.stderr.strip() or "gh could not list the releases")
    return [str(release["tagName"]).removeprefix("v") for release in json.loads(done.stdout or "[]")
            if str(release["tagName"]).startswith("v")]


def publish(notes: str = "", repository: str = "", output: Path | None = None, dry_run: bool = False,
            version: str | None = None, token_file: Path | None = None) -> tuple[dict, list[str]]:
    """Build and scan the kits, the wheel, ``latest.json`` and ``SHA256SUMS.txt`` in ``output``, then publish them as
    release ``v<version>`` (``dry_run``: only build). The ``latest.json`` record and the ``gh`` command, run or not."""
    repository = repository or UPDATE_REPOSITORY
    version = version or tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    try:
        published = published_versions(repository)
    except OSError as error:
        if not dry_run:
            raise SystemExit(f"The releases of {repository} could not be read, so nothing was published: {error}")
        print(f"(dry run) The releases of {repository} could not be read ({error}); a real run stops here.")
        published = []
    latest = max(published, key=_numbers, default="")
    if latest and _numbers(version) <= _numbers(latest):
        raise SystemExit(f"{latest} is published already; raise the version in pyproject.toml above it first.")
    output = output or REPO / "dist" / f"release-{version}"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    files = []
    for platform, name in KITS.items():
        with tempfile.TemporaryDirectory() as scratch:
            built = _builder(platform).make_kit(Path(scratch), token_file)
            shutil.copyfile(built, output / name)
        files.append(output / name)
    with tempfile.TemporaryDirectory() as scratch:
        built = app_wheel(REPO, Path(scratch))
        wheel = output / built.name
        shutil.copyfile(built, wheel)
    refuse_private(wheel)
    manifest = output / "latest.json"
    record = {"version": version, "wheel": wheel.name, "sha256": digest(wheel), "size": wheel.stat().st_size,
              "notes": notes, "requires": requires(),
              "kits": {platform: {"name": name, "sha256": digest(output / name), "size": (output / name).stat().st_size}
                       for platform, name in KITS.items()}}
    manifest.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    refuse_private(manifest)          # the notes are typed by hand
    files += [wheel, manifest]
    for name, rel in BOOTSTRAPS.items():
        source = REPO / rel
        if source.is_file():
            target = output / name
            text = source.read_text(encoding="utf-8").replace("{{REPOSITORY}}", repository)
            if name.endswith(".ps1"):
                text = text.replace("\r\n", "\n").replace("\n", "\r\n")
            else:
                text = text.replace("\r\n", "\n")
            target.write_bytes(text.encode("utf-8"))
            refuse_private(target)
            files.append(target)
    sums = output / "SHA256SUMS.txt"
    sums.write_text("".join(f"{digest(path)}  {path.name}\n" for path in files), encoding="utf-8", newline="\n")
    files.append(sums)
    command = ["gh", "release", "create", f"v{version}", *map(str, files), "--repo", repository,
               "--title", f"Shift Happens {version}", "--notes", notes, "--latest"]
    if not dry_run:
        subprocess.run(command, check=True)
    return record, command


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--notes", default="", help="one sentence on what changed, shown before the update is installed")
    parser.add_argument("--update-token-file", type=Path, help="a file holding a read-only token the kits carry, for a "
                        "private repository of releases; a public one is read without a token")
    parser.add_argument("--output", type=Path, help="where the files are built (dist/release-<version>)")
    parser.add_argument("--repository", default=UPDATE_REPOSITORY, help="OWNER/NAME of the repository of releases")
    parser.add_argument("--dry-run", action="store_true", help="build and scan every file, publish nothing")
    arguments = parser.parse_args()
    record, command = publish(arguments.notes, arguments.repository, arguments.output, arguments.dry_run,
                              token_file=arguments.update_token_file)
    print(f"{record['wheel']}: {record['version']}, {record['size'] / 1e6:.1f} MB, SHA-256 {record['sha256']}")
    print(("Not published (dry run): " if arguments.dry_run else "Published: ") + subprocess.list2cmdline(command))


if __name__ == "__main__":
    main()
