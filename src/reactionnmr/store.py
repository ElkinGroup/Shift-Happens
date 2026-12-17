"""Transactional project metadata and immutable, content-addressed artifacts.

JSON documents live exclusively in SQLite. Artifacts are installed before their
database rows are committed; interrupted writes can therefore leave an orphan,
but cannot publish a row pointing at a partly written file. Numerical arrays
always use NumPy's non-pickle format.

A large artifact's file and a long record's text are kept packed, without loss
(``packing``): an artifact is still named by the SHA-256 of its unpacked bytes
and checked against it on every read, so no record changes when its file is
packed.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import marshal
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import tempfile
import threading
from typing import Any, Callable, Iterator
import uuid
import zipfile

import numpy as np

from . import packing


SCHEMA_VERSION = 2
PACKED = "packed"       # the ``project_metadata`` key set once nothing written before packing existed is left (``mark_packed``)
PACKED_FILE = "shz"     # an artifact row's ``packing``: its file is ``packing.pack``'s, named with ``packing.SUFFIX`` added
KEPT_FILE = "none"      # ... its file is kept as it is; "" is a row written before packing existed, not looked at yet
_KIND = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,79}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_SUFFIX = re.compile(r"(?:\.[A-Za-z0-9_-]{1,16})?\Z")
_ARTIFACT_FIELDS = frozenset({
    "array_hash", "values_hash", "data_hash", "support_hash", "artifact_hash",
    "raw_response_hash", "raw_result_hash", "document_hash",
    "source_document_hash", "intensity_hash", "mask_hash", "export_hash", "x_hash", "y_hash",
    "axis_hash", "baseline_hash", "carbon_axis_hash", "imaginary_hash",
})
# Kinds whose records are megabytes each and read many times between changes (a saved comparison holds every input
# it read): parsed once per change of the kind and held in marshal form (``Store._large``), a fresh copy per read.
LARGE_KINDS = frozenset({"spectral-screen"})
# (database file, kind) -> {(rowid, updated_at, id): (fields, marshalled record)}: what ``Store._large`` last decoded of the
# committed records, for every connection of this process to that database. A window reads through one connection
# and its worker threads through another; decoded once for each, a real experiment's comparisons (megabytes of JSON)
# held the window 1.3 to 2.5 s the first time a panel read them, though the worker had decoded them at opening.
_DECODED: dict[tuple[Path, str], dict] = {}
SMALL_BYTES = 4_000_000     # an artifact up to this size is kept in memory once read (``Store.read_artifact``) ...
SMALL_TOTAL = 128_000_000   # ... until this many bytes are kept, when all are let go
_SMALL: dict = {}           # (file, hash, size, modified) -> bytes
_SMALL_LOCK = threading.Lock()
_small_size = 0
_NOT_SCALAR = object()   # a top-level field ``_large`` cannot compare without reading the record


class StoreError(RuntimeError):
    """A project cannot be read or written safely."""


class ArtifactIntegrityError(StoreError):
    """An immutable artifact is missing, modified, or has an unsafe path."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _io_path(path: Path) -> Path:
    """Use Windows extended paths for long Dropbox/project filenames."""
    value = str(path.absolute())
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _validate_kind(kind: str) -> None:
    if not isinstance(kind, str) or not _KIND.fullmatch(kind):
        raise ValueError("Record kind must be a simple, nonempty identifier")


def _may_match(fields: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Whether a record whose top-level scalar fields are ``fields`` (``Store._large``) can match ``filters``: False
    only when a filtered field is missing or holds another scalar, as ``list``'s own test would find."""
    return all(key in fields and (fields[key] is _NOT_SCALAR or fields[key] == wanted) for key, wanted in filters.items())


def _validate_id(record_id: str) -> None:
    if not isinstance(record_id, str) or not record_id or len(record_id) > 512:
        raise ValueError("Record id must be a nonempty string of at most 512 characters")


class Store:
    """A project directory with one serialized SQLite writer.

    All methods may be called from background threads. ``transaction`` holds
    the writer lock through the complete operation and supports nested
    savepoints. Revisions are explicit: merely changing a job/display field
    does not advance scientific state.
    """

    def __init__(self, path: str | Path):
        project_path = Path(path).expanduser().resolve()
        # Public artifact paths must also be usable by callers on Windows.
        # Reserve room for artifacts/xx/<64-character hash><extension>.
        self.path = _io_path(project_path) if os.name == "nt" and len(str(project_path)) + 95 >= 260 else project_path
        self.root = self.path
        self.path.mkdir(parents=True, exist_ok=True)
        self.database_path = self.path / "analysis.sqlite"
        self.artifact_directory = self.path / "artifacts"
        self.artifact_directory.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._closed = False
        self._held = {}   # kind -> (stamp, {(rowid, updated_at, id): (fields, marshalled record)}, keys in order): ``_large``
        self._memos = {}  # name -> (stamp, value): ``memo``
        self._connection = sqlite3.connect(
            self.database_path, check_same_thread=False, isolation_level=None, timeout=30
        )
        self._connection.row_factory = sqlite3.Row
        try:
            with self._lock:
                self._connection.execute("PRAGMA foreign_keys=ON")
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA synchronous=FULL")
                version = self._connection.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise StoreError(f"Project schema {version} is newer than supported schema {SCHEMA_VERSION}")
                if version < 1:
                    self._connection.executescript("""
                        BEGIN IMMEDIATE;
                        CREATE TABLE IF NOT EXISTS documents (
                            kind TEXT NOT NULL,
                            id TEXT NOT NULL,
                            body TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            PRIMARY KEY(kind, id)
                        );
                        CREATE TABLE IF NOT EXISTS project_metadata (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        );
                        INSERT OR IGNORE INTO project_metadata VALUES ('revision', '0');
                        CREATE TABLE IF NOT EXISTS revisions (
                            revision INTEGER PRIMARY KEY,
                            reason TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS artifacts (
                            hash TEXT PRIMARY KEY,
                            relative_path TEXT NOT NULL UNIQUE,
                            size INTEGER NOT NULL,
                            created_at TEXT NOT NULL
                        );
                        PRAGMA user_version=1;
                        COMMIT;
                    """)
                if version < 2:
                    self._to_packed_schema(new=version < 1)
        except BaseException:
            self._connection.close()
            self._closed = True
            raise

    def _to_packed_schema(self, new: bool) -> None:
        """Schema 2: an artifact's row says how its file is kept (``packing``: ``PACKED_FILE``, ``KEPT_FILE`` or ""),
        and a long record's body may be a BLOB (``packing.pack_text``). A build of the app from before packing refuses
        a schema-2 experiment (``StoreError``) rather than report its packed files as damaged. A store made ``new``
        has nothing from before to pack."""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            if self._connection.execute("PRAGMA user_version").fetchone()[0] < 2:   # another process may have done it meanwhile
                # ... or done it and had its schema number set back by a third that was making the same new store
                if "packing" not in [row[1] for row in self._connection.execute("PRAGMA table_info(artifacts)")]:
                    self._connection.execute("ALTER TABLE artifacts ADD COLUMN packing TEXT NOT NULL DEFAULT ''")
                if new:
                    self._connection.execute("INSERT OR IGNORE INTO project_metadata VALUES (?, '1')", (PACKED,))
                self._connection.execute("PRAGMA user_version=2")
            self._connection.execute("COMMIT")
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise

    def _ensure_open(self) -> None:
        if self._closed:
            raise StoreError("Project store is closed")

    @contextmanager
    def transaction(self) -> Iterator[Store]:
        """Commit all contained edits, or roll them back together."""
        with self._lock:
            self._ensure_open()
            depth = getattr(self._local, "depth", 0)
            if depth == 1 and getattr(self._local, "reading", False):
                # Upgrading a stale BEGIN DEFERRED snapshot in WAL mode immediately fails with
                # SQLITE_BUSY_SNAPSHOT; end the read snapshot first so BEGIN IMMEDIATE honors timeout.
                self._connection.execute("COMMIT")
                self._local.depth = 0
                self._local.reading = False
                try:
                    self._connection.execute("BEGIN IMMEDIATE")
                    self._local.depth = 1
                    try:
                        yield self
                        self._connection.execute("COMMIT")
                    except BaseException:
                        self._held.clear()
                        self._connection.execute("ROLLBACK")
                        raise
                finally:
                    self._connection.execute("BEGIN DEFERRED")
                    self._local.depth = 1
                    self._local.reading = True
                return
            name = f"nested_{depth}"
            self._connection.execute("BEGIN IMMEDIATE" if depth == 0 else f"SAVEPOINT {name}")
            self._local.depth = depth + 1
            try:
                yield self
                self._connection.execute("COMMIT" if depth == 0 else f"RELEASE SAVEPOINT {name}")
            except BaseException:
                self._held.clear()   # it may hold records written in what is undone
                if depth == 0:
                    self._connection.execute("ROLLBACK")
                else:
                    self._connection.execute(f"ROLLBACK TO SAVEPOINT {name}")
                    self._connection.execute(f"RELEASE SAVEPOINT {name}")
                raise
            finally:
                self._local.depth = depth

    @contextmanager
    def reading(self) -> Iterator[Store]:
        """Read in one snapshot without taking the write lock: ``transaction`` begins IMMEDIATE, so a read under it
        waits for another process's write transaction (the analysis child's, up to 18.7 s). In WAL mode a deferred
        transaction reads the database as it stood at its first read and waits for no writer. For reads only: a write
        inside it must take the write lock then, and fails if another connection wrote since the snapshot."""
        with self._lock:
            self._ensure_open()
            depth = getattr(self._local, "depth", 0)
            if depth:   # inside a transaction already: its snapshot holds
                yield self
                return
            self._connection.execute("BEGIN DEFERRED")
            self._local.depth = 1
            self._local.reading = True
            try:
                yield self
            finally:
                self._local.depth = 0
                self._local.reading = False
                self._connection.execute("COMMIT")

    def put(self, kind: str, record: dict[str, Any]) -> dict[str, Any]:
        _validate_kind(kind)
        if not isinstance(record, dict):
            raise TypeError("Records must be dictionaries")
        value = dict(record)
        value.setdefault("id", str(uuid.uuid4()))
        _validate_id(value["id"])
        payload = _json(value)
        with self.transaction():
            self._connection.execute(
                "INSERT INTO documents(kind,id,body,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body,updated_at=excluded.updated_at",
                (kind, value["id"], packing.pack_text(payload), _now()),
            )
        return json.loads(payload)

    def get(self, kind: str, record_id: str) -> dict[str, Any]:
        _validate_kind(kind)
        _validate_id(record_id)
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT body FROM documents WHERE kind=? AND id=?", (kind, record_id)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown {kind} record: {record_id}")
        return json.loads(packing.unpack_text(row["body"]))

    def list(self, kind: str, /, **filters: Any) -> list[dict[str, Any]]:
        """Return insertion-ordered documents matching exact top-level fields."""
        _validate_kind(kind)
        if kind in LARGE_KINDS:
            with self._lock:
                self._ensure_open()
                held = self._large(kind)
            values = [marshal.loads(blob) for fields, blob in held if _may_match(fields, filters)]
        else:
            with self._lock:
                self._ensure_open()
                rows = self._connection.execute(
                    "SELECT body FROM documents WHERE kind=? ORDER BY rowid", (kind,)
                ).fetchall()
            values = [json.loads(packing.unpack_text(row["body"])) for row in rows]
        return [value for value in values if all(key in value and value[key] == wanted for key, wanted in filters.items())]

    def newest(self, kind: str, /, **filters: Any) -> Iterator[dict[str, Any]]:
        """``list``'s documents newest first, each read only when reached: the newest of a large kind costs one record."""
        _validate_kind(kind)
        if kind not in LARGE_KINDS:
            yield from reversed(self.list(kind, **filters))
            return
        with self._lock:
            self._ensure_open()
            held = self._large(kind)
        for fields, blob in reversed(held):
            if _may_match(fields, filters):
                value = marshal.loads(blob)
                if all(key in value and value[key] == wanted for key, wanted in filters.items()):
                    yield value

    def last(self, kind: str, /, **filters: Any) -> dict[str, Any] | None:
        """The document ``list(kind, **filters)`` returns last, or None."""
        return next(self.newest(kind, **filters), None)

    def has(self, kind: str) -> bool:
        """Whether any record of ``kind`` exists, read without decoding one."""
        _validate_kind(kind)
        with self._lock:
            self._ensure_open()
            return self._connection.execute("SELECT 1 FROM documents WHERE kind=? LIMIT 1", (kind,)).fetchone() is not None

    def texts(self, without: tuple[str, ...] = ()) -> Iterator[tuple[str, str, str]]:
        """``(kind, id, JSON text)`` of every record whose kind is not in ``without``, read one at a time: for a search
        of the whole experiment that must not hold all of it in memory."""
        with self._lock:
            self._ensure_open()
            keys = [tuple(row) for row in self._connection.execute("SELECT kind, id FROM documents ORDER BY rowid")]
        for kind, record_id in keys:
            if kind in without:
                continue
            with self._lock:
                self._ensure_open()
                row = self._connection.execute("SELECT body FROM documents WHERE kind=? AND id=?", (kind, record_id)).fetchone()
            if row is not None:
                yield kind, record_id, packing.unpack_text(row["body"])

    def stamp(self) -> tuple[int, int]:
        """What changes whenever any connection changes the database (SQLite's ``data_version`` for the others,
        ``total_changes`` for this one): a value read with the database at one stamp holds while the stamp is the same."""
        with self._lock:
            self._ensure_open()
            return self._connection.execute("PRAGMA data_version").fetchone()[0], self._connection.total_changes

    def memo(self, name: str, make: Callable[[], Any]) -> Any:
        """``make()``, worked out once while no connection changes the database (``stamp``): for a value read from
        the store that the window asks for many times between changes. Treat the value as read-only."""
        stamp = self.stamp()
        held = self._memos.get(name)
        if held is not None and held[0] == stamp:
            return held[1]
        value = make()
        self._memos[name] = (stamp, value)
        return value

    def _large(self, kind: str) -> list[tuple[dict[str, Any], bytes]]:
        """``[(top-level scalar fields, marshalled record)]`` of a large kind in insertion order (call under the lock).
        Nothing is read while no connection changed the database (SQLite's ``data_version`` for other connections,
        ``total_changes`` for this one); then only the records whose row or ``updated_at`` changed are parsed again.
        A record is held under its row, time and id: ``shrink`` gives rows new numbers, and a row number alone could
        then name another record written in the same instant."""
        stamp = (self._connection.execute("PRAGMA data_version").fetchone()[0], self._connection.total_changes)
        held = self._held.get(kind)
        if held is not None and held[0] == stamp:
            return [held[1][key] for key in held[2]]
        before = held[1] if held is not None else {}
        shared = _DECODED.get((self.database_path, kind), {})
        keys = [tuple(row) for row in self._connection.execute(
            "SELECT rowid, updated_at, id FROM documents WHERE kind=? ORDER BY rowid", (kind,))]
        entries = {}
        for key in keys:
            known = before.get(key) or shared.get(key)
            if known is not None:
                entries[key] = known
                continue
            row = self._connection.execute(
                "SELECT body FROM documents WHERE kind=? AND id=? AND updated_at=?", (kind, key[2], key[1])).fetchone()
            if row is None:   # deleted or written again since: the next read sees the change
                continue
            value = json.loads(packing.unpack_text(row["body"]))
            fields = {name: field if field is None or isinstance(field, (str, int, float)) else _NOT_SCALAR
                      for name, field in value.items()}
            entries[key] = (fields, marshal.dumps(value))
        order = [key for key in keys if key in entries]
        self._held[kind] = (stamp, entries, order)
        if not getattr(self._local, "depth", 0) or getattr(self._local, "reading", False):
            _DECODED[self.database_path, kind] = entries   # committed rows only: none of a write that may be undone
        return [entries[key] for key in order]

    def delete(self, kind: str, record_id: str) -> None:
        _validate_kind(kind)
        _validate_id(record_id)
        with self.transaction():
            self._connection.execute("DELETE FROM documents WHERE kind=? AND id=?", (kind, record_id))

    @property
    def revision(self) -> int:
        with self._lock:
            self._ensure_open()
            return int(self._connection.execute(
                "SELECT value FROM project_metadata WHERE key='revision'"
            ).fetchone()[0])

    def state(self) -> str:
        """What the experiment holds now, in a line: its revision, how many records it has and when the newest was
        written, how many artifacts. Any write changes it; what is made from the experiment and kept beside it
        (``workspace.build_ahead``) holds while it stands."""
        with self._lock:
            self._ensure_open()
            count, newest = self._connection.execute("SELECT count(*), max(updated_at) FROM documents").fetchone()
            artifacts = self._connection.execute("SELECT count(*) FROM artifacts").fetchone()[0]
        return f"{self.revision} {count} {newest} {artifacts}"

    def bump_revision(self, reason: str) -> int:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A scientific revision needs a reason")
        with self.transaction():
            revision = self.revision + 1
            self._connection.execute(
                "UPDATE project_metadata SET value=? WHERE key='revision'", (str(revision),)
            )
            self._connection.execute(
                "INSERT INTO revisions(revision,reason,created_at) VALUES(?,?,?)", (revision, reason, _now())
            )
        return revision

    def _artifact_row(self, digest: str) -> sqlite3.Row:
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            raise ValueError("Artifact hash must be a lowercase SHA-256 digest")
        with self._lock:
            self._ensure_open()
            row = self._connection.execute("SELECT * FROM artifacts WHERE hash=?", (digest,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown artifact: {digest}")
        return row

    def _path_from_row(self, row: sqlite3.Row) -> Path:
        """The artifact's file on the disk: ``relative_path``, with ``packing.SUFFIX`` added when it is kept packed."""
        relative = row["relative_path"] + (packing.SUFFIX if row["packing"] == PACKED_FILE else "")
        path = (self.path / relative).resolve()
        if not path.is_relative_to(self.artifact_directory.resolve()):
            raise ArtifactIntegrityError("Artifact path escapes the project's artifact directory")
        return path

    @staticmethod
    def _install(path: Path, contents: bytes) -> None:
        """Write ``contents`` as the file ``path``, whole or not at all: through a file of its own in the same folder,
        on the disk before it takes the name."""
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=_io_path(path.parent), prefix=".writing-", delete=False) as output:
                temporary = output.name
                output.write(contents)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, _io_path(path))
            temporary = None
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)

    @staticmethod
    def _checked(row: sqlite3.Row, stored: bytes):
        """What the file ``stored`` holds, checked against the row's size and hash: its bytes when it is kept as it
        is, ``(head, rest)`` of a packed one (``packing.open_packed``)."""
        digest = row["hash"]
        if row["packing"] != PACKED_FILE:
            if len(stored) != row["size"] or hashlib.sha256(stored).hexdigest() != digest:
                raise ArtifactIntegrityError(f"Artifact content does not match its hash: {digest}")
            return stored
        try:
            if packing.unpacked_size(stored) != row["size"]:   # before any memory is taken for it
                raise packing.PackingError("its size is not the recorded one")
            head, rest = packing.open_packed(stored)
        except packing.PackingError as error:
            raise ArtifactIntegrityError(f"Artifact content does not match its hash: {digest} ({error})") from error
        check = hashlib.sha256(head)
        check.update(rest)
        if len(head) + len(rest) != row["size"] or check.hexdigest() != digest:
            raise ArtifactIntegrityError(f"Artifact content does not match its hash: {digest}")
        return head, rest

    def artifact_path(self, digest: str) -> Path:
        return self._path_from_row(self._artifact_row(digest))

    def write_artifact(self, contents: bytes, suffix: str = ".bin") -> str:
        """Keep ``contents`` as a file named by its hash, and return the hash.

        The file is written before the store's lock is taken, and only its row inside it: with the write under the
        lock, every read from another thread waited for the disk (``AnalysisController._checked_experiment``). Two
        writers of the same contents write the same bytes to the same name, each through a file of its own. The file
        is kept packed when that is worth it (``packing.pack``); the hash is that of ``contents`` either way."""
        if not isinstance(contents, bytes):
            raise TypeError("Artifact contents must be bytes")
        if not isinstance(suffix, str) or not _SUFFIX.fullmatch(suffix):
            raise ValueError("Artifact suffix must be a simple extension")
        digest = hashlib.sha256(contents).hexdigest()
        with self._lock:
            self._ensure_open()
            existing = self._connection.execute("SELECT * FROM artifacts WHERE hash=?", (digest,)).fetchone()
        if existing is not None:
            self.read_artifact(digest)
            return digest
        directory = self.artifact_directory / digest[:2]
        directory.mkdir(exist_ok=True)
        if not directory.resolve().is_relative_to(self.artifact_directory.resolve()):
            raise ArtifactIntegrityError("Artifact directory escapes the project")
        path = directory / f"{digest}{suffix}"
        packed = packing.pack(contents, suffix)
        file = path if packed is None else path.with_name(path.name + packing.SUFFIX)
        if _io_path(file).exists():
            try:
                found = _io_path(file).read_bytes()
                same = hashlib.sha256(found if packed is None else packing.unpack(found)).hexdigest() == digest
            except packing.PackingError:
                same = False
            if not same:
                raise ArtifactIntegrityError(f"Existing immutable artifact is damaged: {digest}")
        else:
            self._install(file, contents if packed is None else packed)
        with self.transaction():   # another thread may have added the row meanwhile: the first one stands
            self._connection.execute(
                "INSERT INTO artifacts(hash,relative_path,size,created_at,packing) VALUES(?,?,?,?,?) ON CONFLICT(hash) DO NOTHING",
                (digest, path.relative_to(self.path).as_posix(), len(contents), _now(), KEPT_FILE if packed is None else PACKED_FILE),
            )
        return digest

    def _read(self, digest: str):
        """``(row, key, found)`` of an artifact checked against its hash. ``found`` is its bytes (a file kept as it
        is, or a small artifact held in ``_SMALL`` under ``key``), or ``(head, rest)`` of a packed file. When the file
        is gone the row is read once more: ``pack_existing``, in this process or another, gives a file its packed name
        before it removes the unpacked one."""
        for last in (False, True):
            row = self._artifact_row(digest)
            path = self._path_from_row(row)
            try:
                found = os.stat(_io_path(path))
                key = (str(path), digest, found.st_size, found.st_mtime_ns)
                with _SMALL_LOCK:
                    contents = _SMALL.get(key)
                if contents is not None:
                    return row, key, contents
                stored = _io_path(path).read_bytes()
                break
            except FileNotFoundError as error:
                if last:
                    raise ArtifactIntegrityError(f"Missing artifact: {digest}") from error
        return row, key, self._checked(row, stored)

    def read_artifact(self, digest: str) -> bytes:
        """The artifact's bytes, checked against its hash. A small one is kept once checked (``_SMALL``), by its file's
        size and modification time, so a file changed or removed since is read and checked again: an analysis read the
        same axes and peak lists 300 to 750 times a process (0.3 to 1.1 s of reading files and hashing them again)."""
        _row, key, found = self._read(digest)
        contents = found if isinstance(found, bytes) else found[0] + found[1]
        if len(contents) <= SMALL_BYTES:
            global _small_size
            with _SMALL_LOCK:
                if key not in _SMALL:
                    if _small_size + len(contents) > SMALL_TOTAL:
                        _SMALL.clear()
                        _small_size = 0
                    _SMALL[key] = contents
                    _small_size += len(contents)
        return contents

    def write_array(self, array: np.ndarray) -> str:
        value = np.asarray(array)
        if value.dtype.hasobject:
            raise ValueError("Object arrays are not safe project artifacts")
        output = io.BytesIO()
        np.save(output, value, allow_pickle=False)
        return self.write_artifact(output.getvalue(), ".npy")

    def read_array(self, digest: str) -> np.ndarray:
        """The array ``write_array`` kept. A large packed one is unpacked straight into the array's own memory: read
        through ``read_artifact``, a 537 MB map was held twice over while numpy copied it."""
        if self._artifact_row(digest)["size"] > SMALL_BYTES:
            _row, _key, found = self._read(digest)
            if not isinstance(found, bytes):
                value = packing.array(*found)
                if value is not None:
                    return value
                found = found[0] + found[1]
        else:
            found = self.read_artifact(digest)
        value = np.load(io.BytesIO(found), allow_pickle=False)
        if not isinstance(value, np.ndarray):
            raise ArtifactIntegrityError("Artifact is not a single NumPy array")
        return value

    def archive_member(self, digest: str, packed: bool) -> tuple[str, bytes]:
        """``(name, bytes)`` of the artifact as an archive keeps it beside a copy of the database whose row says
        ``packed`` (a snapshot taken a moment ago: the file may have been packed since, never the reverse), checked
        against its hash. A packed file goes in as it is on the disk, so an archive is not compressed a second time."""
        row = self._artifact_row(digest)
        logical = (self.path / row["relative_path"]).resolve()
        if not logical.is_relative_to(self.artifact_directory.resolve()):
            raise ArtifactIntegrityError("Artifact path escapes the project's artifact directory")
        name = logical.relative_to(self.path.resolve()).as_posix()
        if not packed:
            return name, self.read_artifact(digest)
        try:
            stored = _io_path(self._path_from_row(row)).read_bytes()
        except FileNotFoundError as error:
            raise ArtifactIntegrityError(f"Missing artifact: {digest}") from error
        self._checked(row, stored)
        return name + packing.SUFFIX, stored

    def packed(self) -> bool:
        """Whether nothing written before packing existed is left to pack (``mark_packed``)."""
        with self._lock:
            self._ensure_open()
            return self._connection.execute("SELECT 1 FROM project_metadata WHERE key=?", (PACKED,)).fetchone() is not None

    def mark_packed(self) -> None:
        with self.transaction():
            self._connection.execute("INSERT OR IGNORE INTO project_metadata VALUES (?, '1')", (PACKED,))

    def pack_existing(self, cancelled: Callable[[], bool] | None = None) -> dict[str, int]:
        """Pack what a build from before packing wrote: every artifact row not looked at yet, and every long record
        still kept as text. Returns how many of each were packed (``artifacts``, ``records``) and how many unpacked
        files it could not remove yet (``left``).

        Safe beside readers and writers of the same experiment, in this process or another. A packed file is on the
        disk under its new name, and read back against the artifact's hash, before its row names it; the unpacked
        file goes only after that, and a reader that finds it gone reads the row again (``_read``). A file that
        another program holds open is left for the next run to remove. A file that does not match its hash is never
        rewritten. Stopped at any point (``cancelled()`` true, the process ended), what was done stands."""
        stopped = cancelled or (lambda: False)
        done = {"artifacts": 0, "records": 0, "left": 0}
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute("SELECT * FROM artifacts ORDER BY size").fetchall()
        for row in rows:
            if stopped():
                return done
            logical = self.path / row["relative_path"]
            if row["packing"] == PACKED_FILE:   # an unpacked file left when a run was stopped, or held open then
                if _io_path(logical).is_file() and _io_path(self._path_from_row(row)).is_file():
                    done["left"] += not self._remove(logical)
                continue
            if row["packing"]:
                continue
            try:
                contents = self._checked(row, _io_path(self._path_from_row(row)).read_bytes())
            except (OSError, ArtifactIntegrityError):   # missing or damaged: left for ``inspect_artifacts`` to report
                continue
            kept = packing.pack(contents, Path(row["relative_path"]).suffix)
            del contents   # a 537 MB map is not held while its packed file is read back
            packed = kept is not None
            if packed:
                file = logical.with_name(logical.name + packing.SUFFIX)
                self._install(file, kept)
                kept = None
                self._checked({"hash": row["hash"], "size": row["size"], "packing": PACKED_FILE}, _io_path(file).read_bytes())
            with self.transaction():
                self._connection.execute("UPDATE artifacts SET packing=? WHERE hash=? AND packing=''",
                                         (PACKED_FILE if packed else KEPT_FILE, row["hash"]))
            if packed:
                done["left"] += not self._remove(logical)
                done["artifacts"] += 1
        with self._lock:
            long = self._connection.execute(
                "SELECT kind, id, updated_at FROM documents WHERE typeof(body)='text' AND length(body)>=?",
                (packing.TEXT_LEAST,)).fetchall()
        for kind, record_id, written in long:
            if stopped():
                return done
            with self.transaction():   # under the write lock from the read to the write: no other writer's text is lost
                row = self._connection.execute(
                    "SELECT body FROM documents WHERE kind=? AND id=? AND updated_at=? AND typeof(body)='text'",
                    (kind, record_id, written)).fetchone()
                if row is not None:
                    self._connection.execute("UPDATE documents SET body=? WHERE kind=? AND id=? AND updated_at=?",
                                             (packing.pack_text(row["body"]), kind, record_id, written))
                    done["records"] += 1
        return done

    @staticmethod
    def _remove(path: Path) -> bool:
        try:
            _io_path(path).unlink(missing_ok=True)
        except OSError:   # held open by a reader (Windows) or a sync client: ``pack_existing`` removes it next time
            return False
        return True

    def shrink(self) -> bool:
        """Give the database file the size of what it holds now (SQLite's VACUUM, then an emptied write-ahead log),
        after records were packed or deleted. False, and nothing changed, when another connection is using the
        database or the disk has no room for the copy VACUUM makes: tried again another time."""
        with self._lock:
            self._ensure_open()
            if getattr(self._local, "depth", 0):
                raise StoreError("The database cannot be shrunk inside a transaction")
            self._connection.execute("PRAGMA busy_timeout=2000")
            try:
                self._connection.execute("VACUUM")
                self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                return False
            finally:
                self._connection.execute("PRAGMA busy_timeout=30000")
                self._held.clear()
            return True

    def inspect_artifacts(self, verify_hashes: bool = False) -> dict[str, list[str]]:
        """Describe repair needs without modifying or silently discarding data."""
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute("SELECT * FROM artifacts ORDER BY hash").fetchall()
        report: dict[str, list[str]] = {"missing": [], "corrupt": [], "orphaned": []}
        referenced: set[Path] = set()
        for row in rows:
            try:
                path = self._path_from_row(row)
                referenced.add(path)
                if not _io_path(path).is_file():
                    report["missing"].append(row["hash"])
                elif row["packing"] == PACKED_FILE and not self._packed_size_is(path, row["size"]):
                    report["corrupt"].append(row["hash"])
                elif row["packing"] != PACKED_FILE and _io_path(path).stat().st_size != row["size"]:
                    report["corrupt"].append(row["hash"])
                elif verify_hashes:
                    self.read_artifact(row["hash"])
            except ArtifactIntegrityError:
                report["corrupt"].append(row["hash"])
        for path in self.artifact_directory.rglob("*"):
            if path.is_file() and path.resolve() not in referenced:
                report["orphaned"].append(path.relative_to(self.path).as_posix())
        return report

    @staticmethod
    def _packed_size_is(path: Path, size: int) -> bool:
        """Whether the packed file ``path`` is whole and says it unpacks to ``size`` bytes, without unpacking it."""
        try:
            with _io_path(path).open("rb") as file:
                return packing.measured(file) == size
        except (OSError, packing.PackingError):
            return False

    def inspect_recovery(self, verify_hashes: bool = False) -> dict[str, Any]:
        terminal = {"completed", "failed", "cancelled"}
        artifact_report = self.inspect_artifacts(verify_hashes)
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute("SELECT kind,id,body FROM documents").fetchall()
            known_hashes = {
                row[0] for row in self._connection.execute("SELECT hash FROM artifacts").fetchall()
            }
        reference_errors: list[dict[str, str]] = []

        def inspect(value: Any, location: str, kind: str, record_id: str) -> None:
            if isinstance(value, dict):
                for key, field in value.items():
                    field_location = f"{location}.{key}" if location else key
                    if key in _ARTIFACT_FIELDS and isinstance(field, str) and _HASH.fullmatch(field):
                        if field not in known_hashes:
                            reference_errors.append({"kind": kind, "id": record_id, "field": field_location, "hash": field})
                    inspect(field, field_location, kind, record_id)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    inspect(item, f"{location}[{index}]", kind, record_id)

        for row in rows:
            inspect(json.loads(packing.unpack_text(row["body"])), "", row["kind"], row["id"])
        artifact_report["unregistered"] = sorted({error["hash"] for error in reference_errors})
        return {
            "artifacts": artifact_report,
            "record_artifact_errors": reference_errors,
            "unfinished_jobs": [job for job in self.list("job") if job.get("state") not in terminal],
        }

    def snapshot(self, database: str | Path) -> None:
        """Copy the database as it stands into a new SQLite file ``database``, in rollback-journal mode, so that
        the copy is one self-contained file."""
        snapshot = sqlite3.connect(database)
        try:
            with self._lock:
                self._ensure_open()
                if getattr(self._local, "depth", 0):
                    raise StoreError("A snapshot must be made outside an open write transaction")
                self._connection.backup(snapshot)
            snapshot.execute("PRAGMA journal_mode=DELETE")
        finally:
            snapshot.close()

    def backup(self, destination: str | Path) -> Path:
        """Create an atomic portable archive using a coherent SQLite snapshot."""
        destination = Path(destination).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="reactionnmr-backup-") as temporary_directory:
            database = Path(temporary_directory) / "analysis.sqlite"
            self.snapshot(database)
            snapshot = sqlite3.connect(database)
            try:
                rows = snapshot.execute("SELECT hash,packing FROM artifacts ORDER BY hash").fetchall()
            finally:
                snapshot.close()
            temporary_archive: str | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".backup-", delete=False) as output:
                    temporary_archive = output.name
                with zipfile.ZipFile(temporary_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.write(database, "analysis.sqlite")
                    for digest, kept in rows:
                        # Integrity is checked before an archive is allowed to replace a previous backup.
                        name, contents = self.archive_member(digest, kept == PACKED_FILE)
                        archive.writestr(name, contents, compress_type=(
                            zipfile.ZIP_STORED if kept == PACKED_FILE else zipfile.ZIP_DEFLATED))
                with open(temporary_archive, "r+b") as output:
                    os.fsync(output.fileno())
                os.replace(temporary_archive, destination)
                temporary_archive = None
            finally:
                if temporary_archive is not None:
                    Path(temporary_archive).unlink(missing_ok=True)
        return destination

    @classmethod
    def restore_archive(
        cls, archive: str | Path, destination: str | Path,
        *, max_members: int = 10_000, max_bytes: int = 2 * 1024**3, progress=None,
    ) -> Path:
        """Restore a portable project into a new directory after validation.

        A previous project is never overwritten. Extraction is bounded and
        rejects traversal, duplicate paths, symlinks, encrypted members, and
        unexpected files. Database and artifact integrity are checked before
        the new directory becomes visible. A top-level ``manifest.json`` (an
        exported experiment's, ``sharing``) is allowed and not unpacked.
        ``progress(done, total)`` is called with the bytes unpacked; an
        exception it raises stops the restore and leaves nothing behind.
        """
        archive = Path(archive).expanduser().resolve()
        destination = Path(destination).expanduser().absolute()
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Restore destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination = destination.parent.resolve() / destination.name
        if max_members < 1 or max_bytes < 1:
            raise ValueError("Archive limits must be positive")
        with tempfile.TemporaryDirectory(dir=_io_path(destination.parent), prefix=".restore-") as temporary:
            staged = Path(temporary) / "project"
            staged.mkdir()
            with zipfile.ZipFile(archive) as zipped:
                members = zipped.infolist()
                total = sum(item.file_size for item in members)
                if len(members) > max_members or total > max_bytes:
                    raise StoreError("Portable project exceeds archive size limits")
                names: set[str] = set()
                unpacked = 0
                for member in members:
                    name = member.filename
                    path = PurePosixPath(name)
                    if (
                        "\\" in name or ":" in name or path.is_absolute()
                        or any(part in {".", ".."} for part in name.rstrip("/").split("/"))
                        or any(part.rstrip(" .") != part or any(character in part for character in '<>"|?*') for part in path.parts)
                        or not path.parts or (path.parts[0] != "artifacts" and name not in ("analysis.sqlite", "manifest.json"))
                        or stat.S_ISLNK(member.external_attr >> 16) or member.flag_bits & 1
                    ):
                        raise StoreError(f"Unsafe or unexpected archive member: {name}")
                    normalized = path.as_posix().casefold()
                    if normalized in names:
                        raise StoreError("Portable project contains duplicate paths")
                    names.add(normalized)
                    if name == "manifest.json":
                        continue
                    target = staged.joinpath(*path.parts)
                    if not target.resolve().is_relative_to(staged.resolve()):
                        raise StoreError("Archive member escapes the restore directory")
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(member) as source, _io_path(target).open("xb") as output:
                        copied = 0
                        while chunk := source.read(1024 * 1024):
                            copied += len(chunk)
                            if copied > member.file_size or copied > max_bytes:
                                raise StoreError("Archive member exceeds its declared size")
                            output.write(chunk)
                            unpacked += len(chunk)
                            if progress:
                                progress(unpacked, total)
                        output.flush()
                        os.fsync(output.fileno())
                if "analysis.sqlite" not in names:
                    raise StoreError("Portable project is missing its SQLite database")
            database = sqlite3.connect(staged / "analysis.sqlite")
            try:
                if database.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise StoreError("Portable project's database is damaged")
            finally:
                database.close()
            with cls(staged) as restored:
                report = restored.inspect_recovery(verify_hashes=True)
                if any(report["artifacts"][key] for key in ("missing", "corrupt", "unregistered")):
                    raise ArtifactIntegrityError("Portable project has missing or damaged artifact references")
            os.replace(staged, _io_path(destination))
        return destination

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                if getattr(self._local, "depth", 0):
                    raise StoreError("Cannot close a store inside an active transaction")
                self._connection.close()
                self._closed = True
                self._held.clear()
                for kind in LARGE_KINDS:
                    _DECODED.pop((self.database_path, kind), None)

    def __enter__(self) -> Store:
        self._ensure_open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
