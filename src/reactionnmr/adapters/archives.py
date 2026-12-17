"""Archives added in place of what they hold: a zipped sample folder, a tarball of runs, one gzipped spectrum.

``unpack`` writes an archive's content to a temporary folder and returns the folder, or the one file, that stands for
it, so the importers sort and read it exactly as they would the folder itself. It writes nothing outside that folder,
makes no links, stops at ``LIMIT_BYTES`` and unpacks an archive found inside another (a cloud drive's zip of zips) down
to ``NESTED`` levels. ``origin`` turns a path inside such a folder into the archive followed by the path inside it:
what a record keeps as the place it was read from, never the temporary folder. ``discard`` removes the folder once it
was read. Zip, tar and single compressed files are read with the standard library; 7z and rar with the operating
system's own ``tar`` (libarchive: Windows 10 and later, macOS), and where that is missing the chemist gets one sentence.
"""
from __future__ import annotations

import atexit
import bz2
import gzip
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from ..models import BridgeError

LIMIT_BYTES = 4 * 1024 ** 3     # of all that one archive unpacks to; a 2D-rich sample folder is a few hundred MB
NESTED = 3                      # archives inside the archive are unpacked this many levels down
TARS = (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar")
ONE_FILE = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}     # one compressed file: spectrum.jdx.gz
SYSTEM = (".7z", ".rar")        # read by the operating system's tar
SUFFIXES = (".zip", *TARS, *SYSTEM, *ONE_FILE)     # in this order ".tar.gz" is met before ".gz"
TAR_SECONDS = 600               # the longest the system's tar is waited for
PASSWORD = "{name} is protected by a password. Unpack it with its password and add the folder."
FAILED = "{name} could not be unpacked ({error}). Unpack it and add the folder."
UNSAFE = "{name} contains an unsafe path ({member}) and was not unpacked."
_unpacked: dict[Path, Path] = {}   # temporary folder -> the archive unpacked into it
_lock = threading.Lock()           # archives are unpacked on the window's thread and on the readers'


def ending(path) -> str:
    """The archive ending of a file's name (".zip", ".tar.gz"), or "" for any other file."""
    name = Path(path).name.lower()
    return next((suffix for suffix in SUFFIXES if name.endswith(suffix) and len(name) > len(suffix)), "")


def is_archive(path) -> bool:
    return bool(ending(path)) and Path(path).is_file()


def _spend(left: list, size: int, name: str) -> None:
    left[0] -= max(0, size)
    if left[0] < 0:
        raise BridgeError(f"{name} unpacks to more than {LIMIT_BYTES // 1024 ** 3} GB and was not unpacked. "
                          "Unpack it and add its folders one at a time.")


def _system_tar() -> str | None:
    """The operating system's own tar where it is libarchive's, which reads 7z and rar; None where there is none."""
    if sys.platform == "win32":
        found = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")
        return str(found) if found.is_file() else None
    return shutil.which("bsdtar") or ("/usr/bin/tar" if sys.platform == "darwin" else None)


def _extract_with_tar(archive: Path, folder: Path, left: list, name: str) -> None:
    program = _system_tar()
    if program is None:
        raise BridgeError(f"{name} is a {ending(archive)[1:]} archive, which this computer cannot unpack. "
                          "Unpack it and add the folder.")

    def run(*arguments):   # never waits for a password to be typed, never opens a console window
        return subprocess.run([program, *arguments], stdin=subprocess.DEVNULL, capture_output=True, timeout=TAR_SECONDS,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    done = run("-tvf", str(archive))   # its listing gives each member's size in the fifth column, as ``ls -l`` does
    if not done.returncode:
        rows = (line.split(None, 5) for line in done.stdout.decode("utf-8", "replace").splitlines())
        _spend(left, sum(int(row[4]) for row in rows if len(row) > 4 and row[4].isdigit()), name)
        done = run("-xf", str(archive), "-C", str(folder))   # libarchive refuses ".." and a path through a link
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip().splitlines()
        if any(word in line.lower() for line in said for word in ("encrypt", "passphrase", "password")):
            raise BridgeError(PASSWORD.format(name=name))
        raise BridgeError(FAILED.format(name=name, error=said[-1] if said else f"tar ended with code {done.returncode}"))
    for root, folders, files in os.walk(folder):   # a link an archive brought is removed, so none is ever followed
        for link in (Path(root, item) for item in [*folders, *files] if Path(root, item).is_symlink()):
            try:
                link.unlink()
            except OSError:   # a link to a folder, on Windows
                link.rmdir()


def _extract(archive: Path, folder: Path, left: list, name: str) -> None:
    """Write what ``archive`` holds into the folder ``folder``; ``left`` is what remains of the size limit and ``name``
    the archive the chemist added, for the one sentence a ``BridgeError`` says when it cannot be done."""
    kind = ending(archive)
    try:
        if kind == ".zip":
            with zipfile.ZipFile(archive) as packed:
                members = packed.infolist()
                if any(member.flag_bits & 1 for member in members):
                    raise BridgeError(PASSWORD.format(name=name))
                _spend(left, sum(member.file_size for member in members), name)
                inside = folder.resolve()
                for member in members:
                    if not (inside / member.filename).resolve().is_relative_to(inside):
                        raise BridgeError(UNSAFE.format(name=name, member=member.filename))
                packed.extractall(folder)   # a link in a zip is written as a small text file, never as a link
        elif kind in TARS:
            def keep(member, where):
                if member.issym() or member.islnk():   # no link is made, so none is ever followed
                    return None
                _spend(left, member.size, name)
                return tarfile.data_filter(member, where)   # refuses a path outside the folder and device files

            with tarfile.open(archive) as packed:
                packed.extractall(folder, filter=keep)
        elif kind in ONE_FILE:
            with ONE_FILE[kind](archive, "rb") as packed, open(folder / archive.name[:-len(kind)], "wb") as plain:
                while chunk := packed.read(1 << 20):
                    _spend(left, len(chunk), name)
                    plain.write(chunk)
        else:
            _extract_with_tar(archive, folder, left, name)
    except BridgeError:
        raise
    except tarfile.FilterError as error:
        raise BridgeError(UNSAFE.format(name=name, member=error.tarinfo.name)) from error
    except (zipfile.BadZipFile, tarfile.TarError, lzma.LZMAError, zlib.error, EOFError, OSError, NotImplementedError,
            RuntimeError, subprocess.TimeoutExpired) as error:
        said = (str(error).splitlines() or [type(error).__name__])[0].rstrip(":")   # tarfile lists every method it tried
        raise BridgeError(FAILED.format(name=name, error=said)) from error


def _unpack_inner(folder: Path, left: list, name: str, levels: int) -> None:
    """Unpack the archives lying in ``folder``, each beside itself under its name without the ending, and remove their
    packed copies. One that cannot be unpacked stays as the file it is, except past the size limit, which stops all."""
    for root, _folders, files in os.walk(folder):
        for inner in (Path(root, item) for item in sorted(files) if ending(item)):
            target = inner.with_name(inner.name[:-len(ending(inner))])
            if target.exists():   # already unpacked beside it
                continue
            alone = ending(inner) in ONE_FILE
            try:
                if not alone:
                    target.mkdir()
                _extract(inner, inner.parent if alone else target, left, name)
            except BridgeError:
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
                if left[0] < 0:
                    raise
                continue
            inner.unlink()
            if not alone and levels > 1:
                _unpack_inner(target, left, name, levels - 1)


def unpack(path: Path) -> Path:
    """Unpack an archive into a new temporary folder and return what stands for it there: the one folder or file it
    holds, else a folder of its name without the ending. ``discard`` removes it. An archive that cannot be unpacked
    (damaged, protected by a password, larger than the limit, of a kind this computer has no reader for, or with a
    member that would land outside the folder) raises ``BridgeError`` with one sentence and leaves nothing behind."""
    path = Path(path)
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix="shift-happens-")))
    root = base / path.name[:-len(ending(path))]
    left = [LIMIT_BYTES]
    try:
        root.mkdir()
        _extract(path, root, left, path.name)
        _unpack_inner(root, left, path.name, NESTED)
        for finder in [item for item in root.rglob("__MACOSX") if item.is_dir()]:   # the Finder's own folder in its zips: no data in it
            shutil.rmtree(finder, ignore_errors=True)
    except BaseException:
        shutil.rmtree(base, ignore_errors=True)
        raise
    with _lock:
        _unpacked[base] = path
    held = [item for item in root.iterdir() if not item.name.startswith(".")]
    return held[0] if len(held) == 1 else root


def _bases(paths) -> set[Path]:
    real = [Path(os.path.realpath(path)) for path in paths]
    return {base for base in _unpacked if any(path.is_relative_to(base) for path in real)}


def origin(path) -> Path:
    """Where the chemist's own copy of ``path`` is: for a path inside an unpacked archive the archive followed by the
    path inside it (``crude.zip/crude/1``), for any other path the path itself."""
    with _lock:
        known = list(_unpacked.items())
    real = Path(os.path.realpath(path)) if known else None
    for base, archive in known:
        if real.is_relative_to(base):
            return archive.joinpath(*real.relative_to(base).parts[1:])
    return Path(path)


def discard(*paths, keep=()) -> None:
    """Remove the temporary folders these paths lie in, less any a path of ``keep`` lies in: what was unpacked has
    been read, or is not wanted any more. A path in no such folder is passed over."""
    with _lock:
        gone = _bases(paths) - _bases(keep)
        for base in gone:
            del _unpacked[base]
    for base in gone:
        shutil.rmtree(base, ignore_errors=True)


@contextmanager
def unpacked(path: Path):
    """``unpack`` for one reading: the folder (or file) that stands for the archive, removed on the way out."""
    folder = unpack(path)
    try:
        yield folder
    finally:
        discard(folder)


@atexit.register
def _discard_all() -> None:
    """What was unpacked and never read (staged on the start screen, then left) goes when the app does."""
    discard(*list(_unpacked))
