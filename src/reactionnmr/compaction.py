"""Give back the disk space an experiment does not need. No Qt, and none of the chemistry modules: the process that
runs this beside the window (``ui.workbench.runner.save_space``) loads the store and little else.

Stored experiments took a lot of storage: 45 experiments took 7.7 GB. Three things go:

- Files written unpacked by a build from before packing are packed, without loss (``Store.pack_existing``).
- The long text of records is packed the same way, and the database file is given the size of what it holds
  (``Store.shrink``).
- A saved comparison that a newer one replaced is deleted (``drop_replaced``).
  Every analysis saved a comparison of 3 to 15 MB per timepoint and none was ever removed; in six
  experiments 65 % of the comparisons' text was replaced ones.

    python -m reactionnmr.compaction <experiment folder> ...
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

from . import packing
from .store import PACKED, PACKED_FILE, SCHEMA_VERSION, Store

SCREEN = "spectral-screen"
POINTER = "timepoint-screen"                          # headless.LAST_SCREEN: a timepoint's last comparison
POINTERS = (POINTER, "imported-screen")               # ... and screening_workflow.IMPORTED_SCREEN
CACHES = ("next-experiments", "candidate-proposals")  # next_experiment.KIND, candidate_pool.KIND: made from one comparison


def _timepoint(screen: dict, own):
    """The timepoint (its sample's id) whose spectra the comparison read, or None when its record does not say one."""
    experiments = (screen.get("consumed_inputs") or {}).get("experiments") or []
    samples = {experiment.get("sample_id", own) for experiment in experiments if isinstance(experiment, dict)}
    return samples.pop() if len(samples) == 1 else None


def replaced(store, sample_id=None) -> list[str]:
    """The ids of the saved comparisons that a newer one replaced, of the timepoint ``sample_id`` or of all.

    A comparison stays when it is in use: a timepoint's last comparison, the one that was current in an imported
    experiment, and any that a record of another kind names. Of a timepoint analyzed before the app kept which
    comparison was its last, the newest stays: the one ``screening_workflow.saved_screen`` shows. One that does not
    say which timepoint it read stays. A comparison is found again by the key of its inputs, so one that goes costs
    only this: inputs changed back to what they were at an earlier analysis are compared again at the next one."""
    analyses = store.list("analysis")
    own = analyses[-1].get("sample_id") if analyses else None
    found = [(screen["id"], _timepoint(screen, own)) for screen in store.newest(SCREEN)]   # newest first
    ids = {identifier for identifier, _ in found}
    named, last = set(), {}
    for kind in POINTERS:
        for record in store.list(kind):
            named.add(record.get("screen_id"))
            if kind == POINTER:
                last[record["id"]] = record.get("screen_id")
    pointed = {sample for sample, identifier in last.items() if identifier in ids}
    seen, gone = set(), []
    for identifier, timepoint in found:
        if identifier in named or timepoint is None or (sample_id is not None and timepoint != sample_id):
            continue
        if timepoint not in pointed and timepoint not in seen:
            seen.add(timepoint)
            continue
        gone.append(identifier)
    left = set(gone)
    if left:   # the rest of the experiment is read only when there is something to drop
        for _kind, _id, text in store.texts(without=(SCREEN, *CACHES, *POINTERS)):
            left -= {identifier for identifier in left if identifier in text}
            if not left:
                break
    return [identifier for identifier in gone if identifier in left]


def drop_replaced(store, sample_id=None) -> int:
    """Delete the comparisons ``replaced`` names, with the advice and the proposals made from them (kept by the key
    of the same inputs, so never read again either); returns how many comparisons went."""
    with store.transaction():
        gone = set(replaced(store, sample_id))
        for identifier in gone:
            store.delete(SCREEN, identifier)
        for kind in CACHES if gone else ():
            for record in store.list(kind):
                if record.get("screen_id") in gone:
                    store.delete(kind, record["id"])
    return len(gone)


def size(folder) -> int:
    return sum(file.stat().st_size for file in Path(folder).rglob("*") if file.is_file())


def compact(folder, cancelled=None) -> dict:
    """Do all three for the experiment in ``folder``, once: an experiment that was done before is left alone.
    Returns ``{"artifacts", "records", "left", "dropped", "finished", "before", "after"}`` (counts, whether everything
    was done, the folder's bytes). ``cancelled()`` true stops it between two files; what was done stands, and the next
    call goes on. Safe while the experiment is open or being analyzed (``Store.pack_existing``). The experiment
    counts as done only when no unpacked file was left behind (one that another program held open) and the database
    could be shrunk (nobody else was using it at that moment); else the next call tries again. ``FileNotFoundError``
    for a folder that holds no experiment (deleted since it was listed): opening it as a store would make one."""
    if not (Path(folder) / "analysis.sqlite").is_file():
        raise FileNotFoundError(f"No experiment in {folder}")
    before = size(folder)
    with Store(folder) as store:
        if store.packed():
            return {"artifacts": 0, "records": 0, "left": 0, "dropped": 0, "finished": True, "before": before, "after": before}
        dropped = drop_replaced(store)
        done = store.pack_existing(cancelled)
        finished = not (cancelled is not None and cancelled()) and not done["left"] and store.shrink()
        if finished:
            store.mark_packed()
    return dict(done, dropped=dropped, finished=finished, before=before, after=size(folder))


def pending(folders) -> list[Path]:
    """Those of ``folders`` that hold an experiment ``compact`` has not finished, read through a connection that
    cannot write (as the list of experiments reads them)."""
    found = []
    for folder in folders:
        database = Path(folder) / "analysis.sqlite"
        if not database.is_file():
            continue
        try:
            name = str(database).replace("\\", "/")
            # a network share's name (//server/share/...) straight after "file:" would be read as the address's host
            connection = sqlite3.connect("file:" + ("//" if name.startswith("//") else "") + quote(name) + "?mode=ro",
                                         uri=True, timeout=2)
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                done = version >= SCHEMA_VERSION and connection.execute(
                    "SELECT 1 FROM project_metadata WHERE key=?", (PACKED,)).fetchone() is not None
            finally:
                connection.close()
        except sqlite3.Error:   # unreadable now: left alone
            continue
        if not done and version <= SCHEMA_VERSION:
            found.append(Path(folder))
    return found


def unpack(folder) -> None:
    """Turn the experiment in ``folder`` back into what a build from before packing wrote and reads (schema 1): every
    file and every record's text as it is. For the scripts that build the shipped examples, which edit the database
    with SQL of their own, and for the tests of ``compact``. The experiment must not be open anywhere. Nothing for
    an experiment that is of schema 1 already."""
    folder = Path(folder)
    connection = sqlite3.connect(folder / "analysis.sqlite", isolation_level=None)
    try:
        if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
            return
        connection.execute("BEGIN IMMEDIATE")
        for (relative,) in connection.execute("SELECT relative_path FROM artifacts WHERE packing=?", (PACKED_FILE,)).fetchall():
            file = folder / (relative + packing.SUFFIX)
            (folder / relative).write_bytes(packing.unpack(file.read_bytes()))
            file.unlink()
        for kind, identifier, body in connection.execute(
                "SELECT kind, id, body FROM documents WHERE typeof(body)='blob'").fetchall():
            connection.execute("UPDATE documents SET body=? WHERE kind=? AND id=?", (packing.unpack_text(body), kind, identifier))
        connection.execute("ALTER TABLE artifacts DROP COLUMN packing")
        connection.execute("DELETE FROM project_metadata WHERE key=?", (PACKED,))
        connection.execute("PRAGMA user_version=1")
        connection.execute("COMMIT")
    finally:
        connection.close()


def _started_by_alive():
    """A test of whether the window's process that started this one still runs (as ``ui.workbench.runner._parent``:
    a handle to it on Windows, where its number comes in ``SHIFT_HAPPENS_STARTED_BY``; this process's parent elsewhere).
    Always true for a process nobody's window started."""
    started_by = os.environ.get("SHIFT_HAPPENS_STARTED_BY")
    if not started_by:
        return lambda: True
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, int(started_by))   # SYNCHRONIZE
        return (lambda: kernel.WaitForSingleObject(handle, 0) != 0) if handle else (lambda: True)
    first = os.getppid()
    return lambda: os.getppid() == first


def open_elsewhere(database) -> bool:
    """Whether another program has the file ``database`` open, where the system can tell: on Windows a file that is
    open anywhere cannot be opened for this program alone. False on other systems."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                   wintypes.DWORD, wintypes.HANDLE]
    handle = kernel.CreateFileW(str(database), 0x80000000, 0, None, 3, 0, None)   # to read, shared with nobody, existing
    if handle in (None, wintypes.HANDLE(-1).value):
        return ctypes.get_last_error() == 32                                       # ERROR_SHARING_VIOLATION
    kernel.CloseHandle(handle)
    return False


def main(argv) -> int:
    """``compact`` each folder of ``argv``, stopping once the window's process that started this one has ended.

    An experiment that is open elsewhere is left for the next start. A window or an analysis of this build reads an
    experiment while it is packed (``Store.pack_existing``), but one of a build from before packing, still running
    beside an updated one, could not read what this leaves."""
    alive = _started_by_alive()
    for folder in argv:
        if not alive():
            break
        if open_elsewhere(Path(folder) / "analysis.sqlite"):
            print(f"{folder}: open elsewhere, left for the next start", flush=True)
            continue
        try:
            report = compact(folder, cancelled=lambda: not alive())
            print(f"{folder}: {report}", flush=True)
        except Exception as error:   # one experiment that cannot be packed does not stop the others
            print(f"{folder}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
