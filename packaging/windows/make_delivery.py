"""START-HERE.html for each download (from packaging/START-HERE.html), the user guide beside it, the app's wheel, and
the check a kit passes before it is kept. Used by both install kits (packaging/windows/make_kit.py,
packaging/macos/make_kit.py), the update builder (packaging/release/make_update.py) and the download page
(packaging/site)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


# What {{INSTALLER}} names on each platform's page: the file the chemist starts.
PLATFORMS = {"windows-kit": "Install Shift Happens.exe", "macos": "install.sh"}
GUIDE = "src/reactionnmr/user_guide"
START_HERE = "packaging/START-HERE.html"
BLOCK = re.compile(r"<!--([a-z-]+)-->(.*?)<!--/\1-->", re.S)


def getting_started(repo: Path, version: str, platform: str) -> str:
    """START-HERE.html for one platform: the install page with only that platform's marked block (every
    other <!--name-->...<!--/name--> block is left out). It links to the guide as user-guide/, which goes beside it
    (``guide_files``)."""
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}(?:[a-zA-Z0-9.+-]*)", version):
        raise ValueError("Unsafe distribution version")
    installer = PLATFORMS[platform].format(version=version)
    template = BLOCK.sub(lambda block: block.group(2) if block.group(1) == platform else "",
                         (repo / START_HERE).read_text(encoding="utf-8"))
    return template.replace("{{VERSION}}", html.escape(version)).replace("{{INSTALLER}}", html.escape(installer))


TOKEN_MEMBER = "update-token"     # the kit's file the install scripts copy beside the environment (release.TOKEN_FILE)


def update_token(path: Path | None) -> bytes | None:
    """The read-only token for the update repository, from the file given (``make_kit.py --update-token-file``),
    as the kit's ``update-token``; None without a file. It goes into the kit beside the wheel, never into the wheel or
    a tracked file, and is never printed: a file that does not hold one token stops the build without showing it. Only
    a fine-grained token (``github_pat_``) is taken: a classic one reaches every repository of its owner."""
    if path is None:
        return None
    token = Path(path).read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"github_pat_[A-Za-z0-9_]{20,250}", token):
        raise SystemExit(f"{Path(path).name} does not hold one fine-grained GitHub token (github_pat_...), so no kit "
                         "was made.")
    return token.encode("ascii") + b"\n"


def app_wheel(repo: Path, folder: Path) -> Path:
    """The app's wheel, built into ``folder`` (needs pip and setuptools; offline) from a copy of the source:
    setuptools builds in the source tree, and a build/ left there from earlier would add files that no longer exist.
    Its ``build_info.json`` is written fresh: the commit and time About shows (``release.build_commit``; a copy
    without .git says "unknown")."""
    source = folder / "source"
    shutil.copytree(repo / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for top in ("pyproject.toml", "README.md", "LICENSE"):      # LICENSE: pyproject's license-files, the wheel's copy
        shutil.copyfile(repo / top, source / top)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    info = {"commit": commit or "unknown", "built": datetime.now(timezone.utc).isoformat()}
    (source / "src" / "reactionnmr" / "build_info.json").write_text(json.dumps(info), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "wheel", str(source), "--no-deps", "--no-build-isolation",
                    "--disable-pip-version-check", "--quiet", "--wheel-dir", str(folder)], check=True)
    wheel, = folder.glob("reactionnmr_bridge-*-py3-none-any.whl")
    return wheel


def refuse_private(kit: Path) -> None:
    """Delete a kit and stop when any file in it, inside its wheels too, holds what a kit must not carry: an API
    key, a GitHub token anywhere but the kit's own ``update-token``, this computer's user folder, a worktree or the
    Dropbox folder, a labmate's sample (scripts/verify_packaged.py --scan). A link inside the quick start PDF can
    hold the user folder: a browser writes a link of a page opened from disk as an absolute address."""
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("verify_packaged", repo / "scripts" / "verify_packaged.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    try:
        check.private([kit])
    except AssertionError as found:
        kit.unlink()
        raise SystemExit(f"{kit.name} was not kept: it holds {found}") from None


def bridge_files(repo: Path, group: str) -> dict[str, Path]:
    """The nmrshiftdb2 bridge's compiled classes of one set (scripts/bridge/<group>/: java8 for Windows, java17 for the
    Mac, setup_shiftdb.JAVA), by their path beside setup_shiftdb.py."""
    return {f"bridge/{group}/{path.name}": path for path in sorted((repo / "scripts" / "bridge" / group).glob("*.class"))}


def license_files(repo: Path) -> dict[str, Path]:
    """The license texts by their path in a kit (licenses/...), which the install scripts put where About looks
    (ui/workbench/release.py): the app's own MIT license with the paragraph that says what it covers, as LICENSE.txt,
    and the inventory and third-party texts of packaging/licenses."""
    return {"licenses/LICENSE.txt": repo / "LICENSE",
            **{f"licenses/{path.name}": path for path in sorted((repo / "packaging" / "licenses").glob("*"))
               if path.is_file()}}


def guide_files(repo: Path) -> dict[str, Path]:
    """The user guide's files by their path beside START-HERE.html (user-guide/...)."""
    guide = repo / GUIDE
    return {f"user-guide/{path.relative_to(guide).as_posix()}": path for path in sorted(guide.rglob("*")) if path.is_file()}
