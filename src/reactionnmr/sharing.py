"""An experiment as one file for someone else: export it, import one.

An exported experiment is a zip with its own suffix (``SUFFIX``) holding ``manifest.json`` (the file's format, the app
build that made it, which comparisons were current), the experiment's database and its artifacts: the spectra, LC-MS
runs, scheme, structures, predictions, results, amounts, consultations and saved questions, so that another computer
shows the analysis as it stands without analyzing again and without the prediction models. What the chemist took out
stays behind (``_drop_removed``): a cleared analysis, kept in the experiment for its undo, and the files of a removed
spectrum.

The exporting computer's folders, its user's name and keys are taken out (``_Scrub``). An absolute path in a record
(the folder a bundle was read from, each spectrum's and LC-MS run's file, a local predictor's setting) keeps only its
part from the deepest folder every one of the experiment's paths holds (only its name when they share none). In any
other text a path of a drive, of a network share or below the home folder is cut the same way, as is a POSIX path of
three or more names; the home folder becomes ``~``, as does the user's name in a path or as a word of a sentence;
anything shaped like a key of a service the app asks (``_KEY``) is blanked. Text artifacts (``_TEXT_ARTIFACTS``) get
the same treatment and a new hash, and the database is rebuilt, so the old text is not left in its free pages. The
credential store is never read.

Taking the paths out changes the key of each comparison's inputs, so a saved comparison would read as "changed since
the analysis". The manifest names the comparisons that were current, and the import keeps each one under the key its
inputs have on the importing computer (``screening_workflow.IMPORTED_SCREEN``); a change made after the import, or
Automatically analyze, makes a new comparison as usual.

Format 2 holds the experiment as the store keeps it: packed files as they are on the disk (``packing``, so nothing is
compressed twice and the file is about the experiment's own size) and a database of schema 2. This build imports
formats 1 and 2; a build that reads only format 1 says so of a format-2 file.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import compaction, packing
from .store import PACKED, PACKED_FILE, Store, StoreError

SUFFIX = ".shexp"
FORMAT = 2
MANIFEST = "manifest.json"
IMPORTED = "imported-experiment"   # one record, id "import": the manifest of the file the experiment came from
CLEARED = "cleared-analysis"       # ui.workbench.session.CLEARED: what the last "Clear the analysis" took out, for its undo
_TEXT_ARTIFACTS = (".json", ".txt", ".cdxml")
# the keys of the services in ``ai_services.PRESETS``: sk-... (Anthropic, OpenAI, OpenRouter, Parley), xai-..., and
# Gemini's AIza with 35 characters
_KEY = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}|(?<![A-Za-z0-9_-])(?:(?:sk|xai)-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-]))")
_HASH = re.compile(rb"[a-f0-9]{64}")
_SEPARATORS = r"[\\/]+"
_PATH_SHAPED = re.compile(r"[A-Za-z]:[\\/]|\\\\|(?:^|\s)/\w")
# A path inside a longer text. Of a drive, a network share or the home folder ("~" by then): each folder up to its
# separator (its name may hold spaces), and a last name that ends at a space or at punctuation. A POSIX one: three or
# more names with no space, after a space or a quote ("/" also stands between solvents and in a SMILES).
_PATH_INSIDE = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|~[\\/])(?:[^\\/\r\n:*?\"<>|]{1,80}[\\/])*[^\\/\s:*?\"<>|,;()\[\]{}']*"
                          r"|(?:(?<=[\s\"'])|^)/[^/\s\"'<>]+(?:/[^/\s\"'<>,;:)\]]+){2,}")
_COMMON_NAMES = {"user", "admin", "administrator", "lab", "nmr", "chem", "student", "guest", "owner", "root"}   # name nobody


class ShareError(ValueError):
    """A file that cannot be imported; the message is the sentence the chemist reads."""


class Cancelled(Exception):
    """The chemist stopped the export or the import."""


def _parts(value) -> list[str] | None:
    """The folders and name of an absolute path (a drive's, a network share's or a POSIX one), else None."""
    if not isinstance(value, str) or "\n" in value or len(value) > 1024:
        return None
    if re.match(r"[A-Za-z]:[\\/]", value) or value.startswith("\\\\") or re.fullmatch(r"(?:/[^/]+){2,}/?", value):
        return [part for part in re.split(_SEPARATORS, value) if part]
    return None


def _strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


class _Scrub:
    """Takes this computer's paths, home folder, user name and any key out of the strings it is given."""

    def __init__(self, strings):
        paths = [parts for parts in map(_parts, strings) if parts]
        # the deepest folder name every path holds (past a drive or a root's first folder): the bundle's folder, say,
        # even where one computer reaches it by two routes (a link: /home/x and /cluster/home/x)
        shared = set.intersection(*({part.casefold() for part in parts[1:]} for parts in paths)) if paths else set()
        self.anchor = next((part.casefold() for part in reversed(paths[0][1:]) if part.casefold() in shared), None) if paths else None
        home = Path.home()
        try:
            names = {home.name, getpass.getuser()}
        except (KeyError, OSError):   # no user name to be found
            names = {home.name}
        names = sorted(name for name in names if len(name) > 1)
        self.home = re.compile(_SEPARATORS.join(map(re.escape, re.split(_SEPARATORS, str(home)))), re.IGNORECASE)
        self.user = re.compile(r"(^|[\\/])(?:" + "|".join(map(re.escape, names)) + r")(?=[\\/]|$)", re.IGNORECASE) if names else None
        # the name as a word of a sentence, written as the system gives it; an element's symbol is shorter
        words = [name for name in names if len(name) > 2 and name.casefold() not in _COMMON_NAMES]
        self.word = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)") if words else None

    def path(self, parts: list[str]) -> str:
        """From the folder every one of the experiment's paths holds down, with "/" between; only the name when they
        share none or this path does not hold it."""
        folded = [part.casefold() for part in parts]
        return "/".join(parts[folded.index(self.anchor, 1):] if self.anchor in folded[1:] else parts[-1:])

    def text(self, value: str) -> str:
        parts = _parts(value)
        if parts:
            value = self.path(parts)
        value = self.home.sub("~", value)
        if not parts:
            value = _PATH_INSIDE.sub(lambda found: self.path([part for part in re.split(_SEPARATORS, found.group()) if part]), value)
        if self.user and (parts or _PATH_SHAPED.search(value)):   # a name in a path; a SMILES with "/" bonds is no path
            value = self.user.sub(lambda found: found.group(1) + "~", value)
        if self.word and re.search(r"\s", value):   # a sentence: one word alone may be a SMILES or a record's own term
            value = self.word.sub("~", value)
        return _KEY.sub("", value)

    def value(self, value):
        if isinstance(value, dict):
            return {self.text(key): self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return self.text(value) if isinstance(value, str) else value


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)   # as ``Store.put`` writes a record


def _rehash(contents: bytes, renamed: dict[str, str]) -> bytes:
    return _HASH.sub(lambda found: renamed.get(found.group().decode(), found.group().decode()).encode(), contents)


def _clean_artifact(contents: bytes, relative: str, scrub: _Scrub) -> bytes:
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        return contents
    if relative.endswith(".json"):
        try:
            value = json.loads(text)
        except ValueError:
            return contents
        cleaned = scrub.value(value)
        return contents if cleaned == value else _json(cleaned).encode("utf-8")
    cleaned = scrub.text(text)
    return contents if cleaned == text else cleaned.encode("utf-8")


def _drop_removed(connection: sqlite3.Connection, store: Store) -> None:
    """Take out of the snapshot what the chemist took out of the experiment: the analysis kept for "Undo clear", and
    every file that no record names any longer, directly or through a text file a record names (the store keeps the
    arrays of a removed spectrum, for the viewer's undo)."""
    connection.execute("DELETE FROM documents WHERE kind=?", (CLEARED,))
    files = dict(connection.execute("SELECT hash, relative_path FROM artifacts"))
    named, texts = set(), [packing.unpack_text(body).encode("utf-8") for (body,) in connection.execute("SELECT body FROM documents")]
    while texts:
        found = {digest.decode() for text in texts for digest in _HASH.findall(text)} & files.keys() - named
        named |= found
        texts = [store.read_artifact(digest) for digest in found if files[digest].endswith(_TEXT_ARTIFACTS)]
    connection.executemany("DELETE FROM artifacts WHERE hash=?", [(digest,) for digest in files.keys() - named])


def _scrub(connection: sqlite3.Connection, store: Store) -> dict[str, bytes]:
    """Take this computer out of the snapshot's records and text artifacts. Returns the rewritten artifacts' contents
    by their new hash (the snapshot's artifact rows already name them)."""
    documents = [(kind, record_id, json.loads(packing.unpack_text(body)))
                 for kind, record_id, body in connection.execute("SELECT kind, id, body FROM documents")]
    scrub = _Scrub(text for _kind, _id, body in documents for text in _strings(body))
    rows = connection.execute("SELECT hash, relative_path FROM artifacts").fetchall()
    texts = {digest: (relative, store.read_artifact(digest)) for digest, relative in rows if relative.endswith(_TEXT_ARTIFACTS)}
    cleaned = {digest: _clean_artifact(contents, relative, scrub) for digest, (relative, contents) in texts.items()}
    while True:   # an artifact that names a rewritten one by its hash is rewritten too
        renamed = {digest: hashlib.sha256(contents).hexdigest() for digest, contents in cleaned.items() if contents != texts[digest][1]}
        again = {digest: _rehash(contents, renamed) for digest, contents in cleaned.items()}
        if again == cleaned:
            break
        cleaned = again
    for old, new in renamed.items():
        relative = f"artifacts/{new[:2]}/{new}{Path(texts[old][0]).suffix}"
        if connection.execute("SELECT 1 FROM artifacts WHERE hash=?", (new,)).fetchone():
            connection.execute("DELETE FROM artifacts WHERE hash=?", (old,))
        else:
            connection.execute("UPDATE artifacts SET hash=?, relative_path=?, size=?, packing='' WHERE hash=?",
                               (new, relative, len(cleaned[old]), old))   # written as it is; the importing computer packs it
    for kind, record_id, body in documents:
        text = _json(body)
        changed = _rehash(_json(scrub.value(body)).encode("utf-8"), renamed).decode("utf-8")
        if changed != text:
            connection.execute("UPDATE documents SET body=? WHERE kind=? AND id=?", (packing.pack_text(changed), kind, record_id))
    for revision, reason in connection.execute("SELECT revision, reason FROM revisions").fetchall():
        connection.execute("UPDATE revisions SET reason=? WHERE revision=?", (scrub.text(reason), revision))
    if renamed:   # the rewritten files are unpacked: the importing computer has them left to look at (``compaction``)
        connection.execute("DELETE FROM project_metadata WHERE key=?", (PACKED,))
    return {renamed[old]: cleaned[old] for old in renamed}


def _current_screens(store: Store, report) -> dict[str, str]:
    """``{timepoint id: comparison id}`` for each timepoint whose saved comparison is current (not changed since)."""
    from .headless import LAST_SCREEN
    from .screening_workflow import saved_screen
    analyses = store.list("analysis")
    own = analyses[-1].get("sample_id") if analyses else None
    timepoints = [sample for sample in dict.fromkeys([own] + [record["id"] for record in store.list(LAST_SCREEN)]) if sample]
    current = {}
    for number, sample in enumerate(timepoints):
        report(f"Checking which results are current ({number + 1} of {len(timepoints)})", number / max(1, len(timepoints)))
        screen = saved_screen(store, sample)
        if screen and not screen["stale"]:
            current[sample] = screen["id"]
    return current


def experiment_size(folder: Path) -> int:
    """The bytes an experiment's folder holds; its exported file is about this size or smaller."""
    return sum(file.stat().st_size for file in Path(folder).rglob("*") if file.is_file())


def _reporter(progress, cancelled):
    def report(sentence: str, fraction: float):
        if cancelled is not None and cancelled.is_set():
            raise Cancelled()
        if progress:
            progress(sentence, fraction)
    return report


def export_experiment(store: Store, destination: str | Path, *, build: str = "", version: str = "",
                      progress=None, cancelled=None) -> Path:
    """Write the experiment in ``store`` to ``destination`` (one file; written in full or not at all).

    ``build`` and ``version`` say which app made it (the manifest keeps them); ``progress(sentence, fraction)`` is
    called as it goes (fraction negative when unknown); ``cancelled`` (a ``threading.Event``) set stops it with
    ``Cancelled`` and leaves no file.
    """
    report = _reporter(progress, cancelled)
    destination = Path(destination)
    current = _current_screens(store, lambda sentence, fraction: report(sentence, .1 * fraction))
    manifest = {"format": FORMAT, "app": "Shift Happens", "build": build, "version": version,
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "current_screens": current}
    with tempfile.TemporaryDirectory(prefix="shift-happens-export-") as folder:
        report("Taking this computer's folder names out", .1)
        database = Path(folder) / "analysis.sqlite"
        store.snapshot(database)
        connection = sqlite3.connect(database)
        try:
            _drop_removed(connection, store)
            rewritten = _scrub(connection, store)
            connection.commit()
            connection.execute("VACUUM")   # rebuilt, so the text taken out is not left in free pages
            rows = connection.execute("SELECT hash, relative_path, size, packing FROM artifacts ORDER BY hash").fetchall()
        finally:
            connection.close()
        def takes(relative, size, kept):
            """The bytes the artifact takes in the file: those of its packed file, which goes in as it is."""
            try:
                return (store.path / (relative + packing.SUFFIX)).stat().st_size if kept == PACKED_FILE else size
            except OSError:
                return size

        written = database.stat().st_size
        total = written + sum(takes(relative, size, kept) for _digest, relative, size, kept in rows)
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle, part = tempfile.mkstemp(dir=destination.parent, prefix=".exporting-", suffix=SUFFIX)
        os.close(handle)
        part = Path(part)
        try:
            with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(MANIFEST, json.dumps(manifest, indent=1))
                archive.write(database, "analysis.sqlite")
                for digest, relative, size, kept in rows:
                    report(f"Writing {destination.name}: {written / 1e6:.0f} of {total / 1e6:.0f} MB", .1 + .9 * written / total)
                    if digest in rewritten:
                        archive.writestr(relative, rewritten[digest])
                    else:   # a packed file goes in as it is on the disk
                        name, contents = store.archive_member(digest, kept == PACKED_FILE)
                        archive.writestr(name, contents, compress_type=(
                            zipfile.ZIP_STORED if kept == PACKED_FILE else zipfile.ZIP_DEFLATED))
                    written += takes(relative, size, kept)
            report(f"Written {destination.name}", 1.)
            os.replace(part, destination)
        finally:
            part.unlink(missing_ok=True)
    return destination


def read_manifest(archive: str | Path) -> dict:
    """The manifest of an exported experiment; ``ShareError`` with the sentence to show when the file cannot be
    imported (not an exported experiment, damaged, or from a newer format)."""
    name = Path(archive).name
    try:
        with zipfile.ZipFile(archive) as zipped:
            member = zipped.getinfo(MANIFEST)
            if member.file_size > 1_000_000:
                raise ValueError("its manifest is too large")
            manifest = json.loads(zipped.read(member))
    except KeyError:
        raise ShareError(f"{name} is not an experiment exported from Shift Happens.") from None
    except (zipfile.BadZipFile, OSError, ValueError, RuntimeError) as error:
        raise ShareError(f"{name} is damaged and cannot be opened ({error}).") from None
    if not isinstance(manifest, dict) or type(manifest.get("format")) is not int or manifest["format"] < 1:
        raise ShareError(f"{name} is damaged and cannot be opened (its manifest is unreadable).")
    if manifest["format"] > FORMAT:
        raise ShareError(f"{name} was exported by a newer Shift Happens (file format {manifest['format']}); this one reads "
                         f"format {FORMAT}. Update Shift Happens to open it.")
    return manifest


def import_experiment(archive: str | Path, destination: str | Path, *, progress=None, cancelled=None) -> dict:
    """Unpack the exported experiment ``archive`` into the new folder ``destination`` and return its manifest.

    The file is untrusted: ``Store.restore_archive`` refuses a member outside the folder, a link, a duplicate, an
    encrypted or oversized member, a damaged database or artifact, and leaves nothing behind when it does. Raises
    ``ShareError`` with the sentence to show, or ``Cancelled``."""
    archive, destination = Path(archive), Path(destination)
    manifest = read_manifest(archive)
    report = _reporter(progress, cancelled)
    try:
        Store.restore_archive(archive, destination, progress=lambda done, total: report(
            f"Unpacking {archive.name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB", .9 * done / max(1, total)))
    except (StoreError, OSError, sqlite3.Error, zipfile.BadZipFile, ValueError) as error:
        raise ShareError(f"{archive.name} is damaged or unsafe and was not imported ({error}).") from None
    from .screening_workflow import IMPORTED_SCREEN, screen_key
    with Store(destination) as store:
        analyses = store.list("analysis")
    if not analyses:   # a database with no experiment in it
        shutil.rmtree(destination, ignore_errors=True)
        raise ShareError(f"{archive.name} holds no experiment and was not imported.")
    with Store(destination) as store:
        store.put("analysis", dict(analyses[-1], title=destination.stem))   # listed under the name it was imported as
        current = manifest.get("current_screens")
        for sample, screen in (current.items() if isinstance(current, dict) else ()):
            if progress:
                progress("Checking the results", -1.)
            if isinstance(sample, str) and isinstance(screen, str) and store.list("spectral-screen", id=screen):
                try:
                    key = screen_key(store, sample_id=sample)
                except Exception:   # the import stands; that timepoint's results then read as changed since the analysis
                    continue
                store.put(IMPORTED_SCREEN, {"id": key, "screen_id": screen})
        store.put(IMPORTED, {"id": "import", "file": archive.name, "told": False,
                             **{field: str(manifest.get(field) or "") for field in ("build", "version", "exported_at")}})
    if progress:
        progress("Packing the experiment", -1.)
    try:   # a format-1 file's experiment is unpacked, and so are the text files an export rewrote
        compaction.compact(destination, cancelled=cancelled.is_set if cancelled is not None else None)
    except (StoreError, OSError, sqlite3.Error):   # the import stands; the next start of the app packs it
        pass
    return manifest


def import_note(store: Store, this_build) -> str:
    """The one line to show when an imported experiment is first opened: which build analyzed it, when that was
    another build than ``this_build()`` (called only then); "" otherwise, and on every later opening."""
    record = (store.list(IMPORTED) or [None])[-1]
    if record is None or record.get("told"):
        return ""
    store.put(IMPORTED, dict(record, told=True))
    build, mine = record.get("build"), this_build()
    if not build or build == mine:
        return ""
    return (f"{record['file']} was analyzed with build {build} of Shift Happens; this is build {mine}. "
            "Quick analysis redoes the analysis with this build.")
