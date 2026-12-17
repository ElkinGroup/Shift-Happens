"""An experiment written before packing existed is packed once, reads the same, and loses only replaced comparisons."""
import json
import os
import sqlite3

import numpy as np
import pytest

from reactionnmr import compaction, packing
from reactionnmr.example import unpack_example
from reactionnmr.screening_workflow import saved_screen
from reactionnmr.store import Store


def as_kept(folder):
    """What the experiment's database and files hold, read without the store: ``(files, records)`` by hash and by
    ``(kind, id)``, a file unpacked when its row says it is packed."""
    connection = sqlite3.connect(folder / "analysis.sqlite")
    columns = [row[1] for row in connection.execute("PRAGMA table_info(artifacts)")]
    files = {}
    for digest, relative, *kept in connection.execute(
            f"SELECT hash, relative_path{', packing' if 'packing' in columns else ''} FROM artifacts"):
        packed = kept == ["shz"]
        stored = (folder / (relative + ".shz" if packed else relative)).read_bytes()
        files[digest] = packing.unpack(stored) if packed else stored
    records = {(kind, identifier): packing.unpack_text(body)
               for kind, identifier, body in connection.execute("SELECT kind, id, body FROM documents")}
    connection.close()
    return files, records


@pytest.fixture
def old(tmp_path):
    """The shipped tarragon example (1H, HSQC and HMBC of two timepoints) as a build from before packing wrote it."""
    folder = unpack_example(tmp_path / "Tarragon.rnmr", "tarragon")
    compaction.unpack(folder)   # unpacking the archive opened it, which made it schema 2 with nothing packed
    connection = sqlite3.connect(folder / "analysis.sqlite")
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    connection.close()
    return folder


def test_an_experiment_from_before_packing_is_packed_once_and_reads_the_same(old, tmp_path):
    files, records = as_kept(old)
    assert compaction.pending([old, tmp_path / "absent.rnmr", tmp_path]) == [old]
    report = compaction.compact(old)
    assert report["finished"] and report["artifacts"] > 5 and report["records"] > 5 and report["left"] == 0
    assert report["after"] < .6 * report["before"] and report["after"] == compaction.size(old)
    assert compaction.pending([old]) == []
    again = compaction.compact(old)
    assert again["before"] == again["after"] and {key: again[key] for key in ("artifacts", "records", "left", "dropped", "finished")} == {
        "artifacts": 0, "records": 0, "left": 0, "dropped": 0, "finished": True}
    now_files, now_records = as_kept(old)
    assert now_files == files                                              # every file, byte for byte
    assert now_records == {key: records[key] for key in now_records}        # every record left, character for character
    gone = set(records) - set(now_records)
    assert {kind for kind, _id in gone} <= {compaction.SCREEN, *compaction.CACHES} and len(gone) == report["dropped"]
    with Store(old) as store:
        assert store.packed()
        assert store.inspect_recovery(verify_hashes=True)["artifacts"] == {"missing": [], "corrupt": [], "orphaned": [], "unregistered": []}
        for spectrum in store.list("experiment"):
            array = store.read_array(spectrum["data_hash"])
            want = np.load(__import__("io").BytesIO(files[spectrum["data_hash"]]))
            assert array.dtype == want.dtype and array.shape == want.shape and array.tobytes() == want.tobytes()
        for pointer in store.list(compaction.POINTER):                      # each timepoint still shows its results
            assert saved_screen(store, pointer["id"])["id"] == pointer["screen_id"]
        digest = store.write_array(np.round(np.random.default_rng(1).normal(0, 900, (64, 1024))))
        assert store.artifact_path(digest).name.endswith(".npy.shz")        # what is written from now on is packed at once
    assert not list(old.rglob(".writing-*"))


def screen(store, number, sample=..., **fields):
    experiments = [{"id": "e"} if sample is ... else {"id": "e", "sample_id": sample}]
    return store.put(compaction.SCREEN, {"id": f"screen-{number:064x}", "input_hash": f"{number:064x}",
                                         "consumed_inputs": {"experiments": experiments}, **fields})["id"]


def test_a_replaced_comparison_goes_and_one_in_use_stays(tmp_path):
    with Store(tmp_path) as store:
        store.put("analysis", {"id": "a", "sample_id": "s1"})
        s1_old, s1_cited, s1_own, s1_last = (screen(store, 1, "s1"), screen(store, 2, "s1"), screen(store, 3), screen(store, 4, "s1"))
        store.put(compaction.POINTER, {"id": "s1", "screen_id": s1_last})
        store.put("consultation", {"id": "asked", "about": {"screen_id": s1_cited}})          # another record names it
        s2_old, s2_newest = screen(store, 5, "s2"), screen(store, 6, "s2")                    # analyzed before pointers were kept
        s3_imported, s3_old, s3_last = screen(store, 7, "s3"), screen(store, 8, "s3"), screen(store, 9, "s3")
        store.put("imported-screen", {"id": "key of s3's inputs", "screen_id": s3_imported})
        store.put(compaction.POINTER, {"id": "s3", "screen_id": s3_last})
        s4_old, s4_newest = screen(store, 10, "s4"), screen(store, 11, "s4")
        store.put(compaction.POINTER, {"id": "s4", "screen_id": "screen-" + "f" * 64})       # names a comparison that is gone
        unknown = store.put(compaction.SCREEN, {"id": f"screen-{12:064x}", "input_hash": "x"})["id"]
        two = store.put(compaction.SCREEN, {"id": f"screen-{13:064x}", "input_hash": "y", "consumed_inputs": {
            "experiments": [{"id": "e", "sample_id": "s1"}, {"id": "f", "sample_id": "s2"}]}})["id"]
        for number, (kind, made_from) in enumerate([("next-experiments", s1_old), ("next-experiments", s1_last),
                                                     ("candidate-proposals", s1_own), ("candidate-proposals", s2_newest)]):
            store.put(kind, {"id": f"cache-{number}", "screen_id": made_from})

        assert compaction.replaced(store, "s2") == [s2_old]
        assert compaction.drop_replaced(store, "s2") == 1 and compaction.drop_replaced(store, "s2") == 0
        assert set(compaction.replaced(store)) == {s1_old, s1_own, s3_old, s4_old}
        with pytest.raises(RuntimeError):                                                     # with its caller's transaction or not at all
            with store.transaction():
                compaction.drop_replaced(store)
                raise RuntimeError("the analysis failed")
        assert len(store.list(compaction.SCREEN)) == 12
        assert compaction.drop_replaced(store) == 4 and compaction.drop_replaced(store) == 0
        assert {record["id"] for record in store.list(compaction.SCREEN)} == {
            s1_cited, s1_last, s2_newest, s3_imported, s3_last, s4_newest, unknown, two}
        assert [record["id"] for kind in compaction.CACHES for record in store.list(kind)] == ["cache-1", "cache-3"]
        assert store.get("consultation", "asked") and len(store.list(compaction.POINTER)) == 3


def test_packing_goes_on_where_it_was_stopped_and_a_reader_never_notices(old):
    files, _records = as_kept(old)
    with Store(old) as reader:
        spectra = [spectrum["data_hash"] for spectrum in reader.list("experiment")]
        before = [reader.read_array(digest).tobytes() for digest in spectra]
        report = compaction.compact(old, cancelled=lambda: len(list(old.rglob("*.shz"))) >= 2)   # stopped after two files
        assert not report["finished"] and report["artifacts"] == 2 and compaction.pending([old]) == [old]
        assert [reader.read_array(digest).tobytes() for digest in spectra] == before
        report = compaction.compact(old)                                                      # with the experiment open elsewhere
        assert report["finished"] and report["artifacts"] and compaction.pending([old]) == []
        assert [reader.read_array(digest).tobytes() for digest in spectra] == before
        assert reader.list("experiment") and reader.inspect_artifacts(verify_hashes=True)["corrupt"] == []
    assert as_kept(old)[0] == files


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete a file another program has open")
def test_a_file_held_open_is_removed_at_the_next_run_and_the_experiment_is_not_called_done_before(old):
    with Store(old) as store:
        digest = max(store.list("experiment"), key=lambda spectrum: np.prod(spectrum.get("shape") or [0]))["data_hash"]
        held = store.artifact_path(digest)
    with held.open("rb"):
        report = compaction.compact(old)
        assert report["left"] == 1 and not report["finished"] and held.exists() and compaction.pending([old]) == [old]
        with Store(old) as store:
            assert store.artifact_path(digest).name == held.name + ".shz" and store.read_array(digest).size
    report = compaction.compact(old)
    assert report["finished"] and report["left"] == 0 and not held.exists()


def test_a_damaged_file_is_left_as_it_is_for_the_report(old):
    with Store(old) as store:
        digest = store.list("experiment")[0]["data_hash"]
        damaged = store.artifact_path(digest)
    contents = bytearray(damaged.read_bytes())
    contents[-1] ^= 1
    damaged.write_bytes(contents)
    assert compaction.compact(old)["finished"]
    assert damaged.read_bytes() == contents
    with Store(old) as store:
        assert store.inspect_artifacts(verify_hashes=True)["corrupt"] == [digest]


def test_unpack_gives_back_what_a_build_from_before_packing_reads(tmp_path):
    array = np.round(np.random.default_rng(3).normal(0, 4000, (128, 1024)))
    with Store(tmp_path / "new.rnmr") as store:
        digest = store.write_array(array)
        store.put("note", {"id": "long", "text": "é" * 9000})
        assert store.packed() and compaction.pending([store.path]) == []
        folder = store.path
    compaction.unpack(folder)
    compaction.unpack(folder)                                                                 # nothing the second time
    connection = sqlite3.connect(folder / "analysis.sqlite")
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    assert "packing" not in [row[1] for row in connection.execute("PRAGMA table_info(artifacts)")]
    (relative,) = connection.execute("SELECT relative_path FROM artifacts").fetchone()
    assert json.loads(connection.execute("SELECT body FROM documents WHERE kind='note'").fetchone()[0])["text"] == "é" * 9000
    connection.close()
    assert np.load(folder / relative).tobytes() == array.tobytes() and not list(folder.rglob("*.shz"))
    assert compaction.pending([folder]) == [folder]
    assert compaction.compact(folder)["finished"]
    with Store(folder) as store:
        assert store.read_array(digest).tobytes() == array.tobytes() and store.get("note", "long")["text"] == "é" * 9000


def test_the_command_packs_each_folder_and_makes_no_experiment_where_there_is_none(old, tmp_path, capsys):
    assert compaction.main([str(tmp_path / "deleted.rnmr"), str(old)]) == 0
    assert not (tmp_path / "deleted.rnmr").exists() and compaction.pending([old]) == []
    said = capsys.readouterr()
    assert "'finished': True" in said.out and "FileNotFoundError" in said.err


@pytest.mark.skipif(os.name != "nt", reason="only Windows can tell that another program has a file open")
def test_the_command_leaves_an_experiment_that_is_open_elsewhere_for_the_next_start(old, capsys):
    """A window of a build from before packing, still open beside an updated one, could not read a packed experiment."""
    with Store(old):
        assert compaction.open_elsewhere(old / "analysis.sqlite")
        assert compaction.main([str(old)]) == 0 and compaction.pending([old]) == [old]
        assert "open elsewhere" in capsys.readouterr().out and not list(old.rglob("*.shz"))
    assert not compaction.open_elsewhere(old / "analysis.sqlite") and not compaction.open_elsewhere(old / "absent")
    assert compaction.main([str(old)]) == 0 and compaction.pending([old]) == []
