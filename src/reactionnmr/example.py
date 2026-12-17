"""The preloaded example analyses that ship with the app, with predictions, ranking, and Full analysis reports saved.

- ``mitsunobu``: unpurified Mitsunobu coupling of N-tosyl cyclobutanecarboxamide with 4-phenylbutan-2-ol in THF
  (600 MHz 1H, 13C, COSY, multiplicity-edited HSQC, 1H-13C HMBC, 1H-15N HMBC in CDCl3, plus three 400 MHz
  reagent reference tubes and a pre-saved Full analysis report).
- ``photoredox``: unpurified photoredox discovery screen vial (styrene + N,N-dimethylaniline in non-deuterated DMA;
  400 MHz 1H, 13C, COSY, multiplicity-edited HSQC in CDCl3 with mesitylene internal standard, UPLC-DAD-MS, and a
  pre-saved Full analysis report).
"""
from __future__ import annotations

import hashlib
import os
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QStandardPaths

from .store import Store

EXAMPLES = {
    "mitsunobu": ("mitsunobu.rnmr.zip", "Mitsunobu example"),
    "photoredox": ("photoredox.rnmr.zip", "Photoredox example"),
}

# Test-only fixtures kept under tests/fixtures/examples/ in a source checkout (never packaged in the wheel or kits).
_TEST_FIXTURES = {
    "tarragon": ("tarragon.rnmr.zip", "Tarragon example"),
}


def _resolve_archive(name: str) -> tuple[str, str, Path | None]:
    if name in EXAMPLES:
        archive, title = EXAMPLES[name]
        return archive, title, None
    if name in _TEST_FIXTURES:
        archive, title = _TEST_FIXTURES[name]
        fixture = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "examples" / archive
        if fixture.is_file():
            return archive, title, fixture
    raise KeyError(name)


def example_path(folder: Path | None = None, name: str = "mitsunobu") -> Path:
    """Example ``name`` as an analysis folder, unpacked on first use into ``folder`` (default: the per-user data folder,
    or ``SHIFT_HAPPENS_SETTINGS`` when a check of the program set it, as ``app.main`` keeps that check's settings there).

    The folder name carries the archive's hash, so a new version of the app unpacks its own copy and an example
    the user has changed is left alone.
    """
    archive, title, local_fixture = _resolve_archive(name)
    data = local_fixture.read_bytes() if local_fixture is not None else (resources.files("reactionnmr") / "data" / archive).read_bytes()
    own = os.environ.get("SHIFT_HAPPENS_SETTINGS")
    folder = folder or (Path(own) if own else Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))) / "examples"
    path = folder / f"{title} {hashlib.sha256(data).hexdigest()[:8]}.rnmr"
    return path if (path / "analysis.sqlite").is_file() else unpack_example(path, name)


def unpack_example(destination: Path, name: str = "mitsunobu") -> Path:
    """Unpack example ``name`` into ``destination``, a folder that does not exist yet."""
    archive, _title, local_fixture = _resolve_archive(name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if local_fixture is not None:
        return Store.restore_archive(local_fixture, destination)
    with resources.as_file(resources.files("reactionnmr") / "data" / archive) as file:
        return Store.restore_archive(file, destination)
