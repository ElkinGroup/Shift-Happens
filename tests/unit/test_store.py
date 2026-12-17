import hashlib
import io
import json
import sqlite3
import zipfile

import numpy as np
import pytest

from reactionnmr.store import ArtifactIntegrityError, Store, StoreError


def test_list_filters_give_what_decoding_every_record_gives(tmp_path):
    """The filters SQLite applies first (strings; ``id`` through its column) never change the result or its order."""
    records = [
        {"id": "a", "key": "k1", "status": "completed", "n": 1},
        {"id": "b", "key": "k2", "status": "completed", "n": "1", "flag": True},
        {"id": "c", "key": "k1", "status": "failed", "n": 1.0, "flag": 1},
        {"id": "d", "key": None, "nested": {"key": "k1"}, "flag": False},
        {"id": "e", "key": "K1", "status": "completed", "text": "é \" ' $ \\"},
        {"id": "f", "key": ["k1"], "status": "", "text": "true"},
        {"id": "g", "key": "1", "n": None},
    ]
    filters = [{}, {"id": "c"}, {"id": "missing"}, {"id": 3}, {"key": "k1"}, {"key": "k1", "status": "completed"}, {"key": "K1"},
               {"key": None}, {"key": ["k1"]}, {"key": "1"}, {"key": 1}, {"n": 1}, {"n": "1"}, {"n": None}, {"flag": True},
               {"flag": 1}, {"flag": False}, {"status": ""}, {"text": "é \" ' $ \\"}, {"text": "true"}, {"text": True},
               {"absent": "x"}, {"absent": None}, {"nested": {"key": "k1"}}, {"id": "a", "key": "k2"}, {"status": "comp\x00leted"},
               {"a b": "x"}, {"a'b": "x"}]
    with Store(tmp_path) as store:
        for record in reversed(records):   # insertion order, not id order, is the order returned
            store.put("thing", record)
        store.put("other", {"id": "a", "key": "k1"})
        store.put("thing", dict(records[2], status="completed"))   # an update keeps the record's place
        everything = store.list("thing")
        assert [record["id"] for record in everything] == list("gfedcba")
        for wanted in filters:
            plain = [record for record in everything if all(key in record and record[key] == value for key, value in wanted.items())]
            assert store.list("thing", **wanted) == plain, wanted
            assert store.last("thing", **wanted) == (plain[-1] if plain else None), wanted
        assert [record["id"] for record in store.list("thing", key="k1")] == ["c", "a"]
        assert store.list("thing", flag=True) == store.list("thing", flag=1) != []
        assert store.has("thing") and store.has("other") and not store.has("absent")


def test_a_memo_is_worked_out_again_only_after_the_store_changed(tmp_path):
    with Store(tmp_path / "one") as store:
        made = []

        def make():
            made.append(1)
            return len(store.list("thing"))
        assert store.memo("count", make) == 0 and store.memo("count", make) == 0 and len(made) == 1
        store.put("thing", {"id": "a"})                              # a write through this connection
        assert store.memo("count", make) == 1 and len(made) == 2
        with Store(tmp_path / "one") as other:                       # and through another (another process alike)
            other.put("thing", {"id": "b"})
        assert store.memo("count", make) == 2 and len(made) == 3

        def changing():   # a write while the value is worked out: kept under the stamp read before, so made again
            store.put("thing", {"id": f"c{len(made)}"})
            return make()
        store.memo("racing", changing)
        store.memo("racing", make)
        assert len(made) == 5


def test_nested_rollback_preserves_outer_transaction(tmp_path):
    with Store(tmp_path) as store:
        with store.transaction():
            store.put("candidate", {"id": "retained"})
            with pytest.raises(ValueError):
                with store.transaction():
                    store.put("candidate", {"id": "rolled-back"})
                    raise ValueError("Bad inner edit")
        assert [row["id"] for row in store.list("candidate")] == ["retained"]


def test_artifacts_are_content_addressed_and_corruption_is_explicit(tmp_path):
    with Store(tmp_path) as store:
        contents = b"immutable original experimental data"
        digest = store.write_artifact(contents, ".dat")
        assert digest == hashlib.sha256(contents).hexdigest()
        assert store.write_artifact(contents, ".txt") == digest
        assert store.artifact_path(digest).suffix == ".dat"
        assert store.read_artifact(digest) == contents
        store.artifact_path(digest).write_bytes(b"modified")
        with pytest.raises(ArtifactIntegrityError):
            store.read_artifact(digest)
        with pytest.raises(ArtifactIntegrityError):
            store.write_artifact(contents, ".dat")
        assert store.inspect_artifacts(verify_hashes=True)["corrupt"] == [digest]


def test_artifact_rollback_leaves_recoverable_orphan_not_a_broken_reference(tmp_path):
    with Store(tmp_path) as store:
        with pytest.raises(RuntimeError):
            with store.transaction():
                digest = store.write_artifact(b"job payload", ".json")
                raise RuntimeError("Interrupted result transaction")
        with pytest.raises(KeyError):
            store.artifact_path(digest)
        report = store.inspect_artifacts()
        assert report["missing"] == []
        assert len(report["orphaned"]) == 1
        assert store.write_artifact(b"job payload", ".json") == digest
        assert store.inspect_artifacts()["orphaned"] == []


def test_arrays_preserve_shape_dtype_sign_and_never_load_pickle(tmp_path):
    array = np.array([[2.5, -0.2], [0.0, -8.0]], dtype=np.float32)
    with Store(tmp_path) as store:
        digest = store.write_array(array)
        restored = store.read_array(digest)
        assert restored.dtype == array.dtype
        np.testing.assert_array_equal(restored, array)
        with pytest.raises(ValueError):
            store.write_array(np.array([{"unsafe": True}], dtype=object))
        malicious = io.BytesIO()
        np.save(malicious, np.array([{"unsafe": True}], dtype=object))
        digest = store.write_artifact(malicious.getvalue(), ".npy")
        with pytest.raises(ValueError, match="Object arrays"):
            store.read_array(digest)


def test_missing_artifact_prevents_replacing_good_backup(tmp_path):
    with Store(tmp_path / "live") as store:
        digest = store.write_artifact(b"original", ".dat")
        destination = tmp_path / "saved.rnmr"
        store.backup(destination)
        first = destination.read_bytes()
        store.artifact_path(digest).unlink()
        with pytest.raises(ArtifactIntegrityError):
            store.backup(destination)
        assert destination.read_bytes() == first
        assert store.inspect_recovery()["artifacts"]["missing"] == [digest]


def test_backup_inside_write_transaction_fails_without_hanging(tmp_path):
    with Store(tmp_path) as store:
        with store.transaction(), pytest.raises(StoreError, match="outside"):
            store.backup(tmp_path / "invalid.rnmr")


def test_validation_closed_store_and_newer_schema(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        store.put("candidate; DROP TABLE documents", {})
    with pytest.raises(ValueError):
        store.put("candidate", {"score": float("nan")})
    with pytest.raises(ValueError):
        store.write_artifact(b"data", "/../../escape")
    store.close()
    store.close()
    with pytest.raises(StoreError, match="closed"):
        store.list("candidate")
    connection = sqlite3.connect(tmp_path / "analysis.sqlite")
    connection.execute("PRAGMA user_version=999")
    connection.close()
    with pytest.raises(StoreError, match="newer"):
        Store(tmp_path)


def test_modified_database_cannot_resolve_external_artifact(tmp_path):
    with Store(tmp_path / "project") as store:
        digest = store.write_artifact(b"data")
        connection = sqlite3.connect(store.database_path)
        connection.execute("UPDATE artifacts SET relative_path='../outside' WHERE hash=?", (digest,))
        connection.commit()
        connection.close()
        with pytest.raises(ArtifactIntegrityError, match="escapes"):
            store.artifact_path(digest)


@pytest.mark.parametrize("member", [
    "../outside", "artifacts/../../outside", "C:/outside", "artifacts\\..\\outside", "artifacts/a. /outside",
])
def test_restore_rejects_unsafe_archive_members_without_publishing_project(tmp_path, member):
    archive = tmp_path / "malicious.rnmr"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(member, b"should never escape")
    destination = tmp_path / "restored"
    with pytest.raises(StoreError, match="Unsafe"):
        Store.restore_archive(archive, destination)
    assert not destination.exists()
    assert not (tmp_path / "outside").exists()


def test_restore_rejects_duplicates_and_bounded_sizes(tmp_path):
    archive = tmp_path / "duplicate.rnmr"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("artifacts/a/file", b"payload")
        zipped.writestr("artifacts/A/FILE", b"payload")
    with pytest.raises(StoreError, match="duplicate"):
        Store.restore_archive(archive, tmp_path / "restored")
    with pytest.raises(StoreError, match="size limits"):
        Store.restore_archive(archive, tmp_path / "large", max_bytes=1)


def test_restore_rejects_corrupt_artifact_before_publish(tmp_path):
    with Store(tmp_path / "live") as store:
        digest = store.write_artifact(b"immutable data", ".dat")
        original = store.backup(tmp_path / "good.rnmr")
        member = store.artifact_path(digest).relative_to(store.path).as_posix()
    damaged = tmp_path / "damaged.rnmr"
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(damaged, "w") as output:
        for name in source.namelist():
            output.writestr(name, b"changed" if name == member else source.read(name))
    with pytest.raises(ArtifactIntegrityError):
        Store.restore_archive(damaged, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_large_records_read_again_after_any_change_and_each_read_is_a_fresh_copy(tmp_path):
    with Store(tmp_path) as store, Store(tmp_path) as other:
        first = store.put("spectral-screen", {"input_hash": "a", "results": [{"score": 1}]})
        second = store.put("spectral-screen", {"input_hash": "b", "results": []})
        assert [record["id"] for record in store.list("spectral-screen")] == [first["id"], second["id"]]
        assert [record["id"] for record in store.newest("spectral-screen")] == [second["id"], first["id"]]
        assert store.list("spectral-screen", input_hash="a") == [first] and next(store.newest("spectral-screen", input_hash="c"), None) is None
        assert store.list("spectral-screen", results=[]) == [second] and store.list("spectral-screen", absent=None) == []
        store.list("spectral-screen")[0]["results"].append("changed")   # a reader's change stays its own
        assert store.list("spectral-screen", input_hash="a")[0]["results"] == [{"score": 1}]
        other.put("spectral-screen", dict(first, input_hash="c"))   # another connection (another process)
        assert store.list("spectral-screen", input_hash="a") == [] and store.list("spectral-screen", input_hash="c")[0]["id"] == first["id"]
        other.delete("spectral-screen", second["id"])
        assert [record["id"] for record in store.newest("spectral-screen")] == [first["id"]]
        with pytest.raises(RuntimeError):
            with store.transaction():
                store.put("spectral-screen", {"id": "undone", "input_hash": "d"})
                assert store.list("spectral-screen", input_hash="d")
                raise RuntimeError("rolled back")
        assert store.list("spectral-screen", input_hash="d") == []


def test_reading_waits_for_no_writer_and_sees_one_snapshot(tmp_path):
    """A read under ``reading`` returns while another connection holds a write transaction (``transaction`` would
    wait for it), reads the database as it stood before that write, and nests in itself and in ``transaction``."""
    import time

    store = Store(tmp_path / "project")
    store.put("candidate", {"id": "a"})
    other = sqlite3.connect(store.database_path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute("INSERT INTO documents(kind,id,body,updated_at) VALUES('candidate','b','{\"id\": \"b\"}','x')")
    start = time.monotonic()
    with store.reading():
        with store.reading():
            assert [c["id"] for c in store.list("candidate")] == ["a"]
    assert time.monotonic() - start < 2
    other.execute("COMMIT")
    other.close()
    with store.transaction():
        with store.reading():
            assert [c["id"] for c in store.list("candidate")] == ["a", "b"]
        store.put("candidate", {"id": "c"})
    assert [c["id"] for c in store.list("candidate")] == ["a", "b", "c"]
    store.close()


def test_write_inside_reading_after_concurrent_commit_succeeds(tmp_path):
    """Writing inside a top-level ``reading()`` after another connection committed must not raise SQLITE_BUSY_SNAPSHOT."""
    with Store(tmp_path / "project") as store, Store(tmp_path / "project") as other:
        store.put("candidate", {"id": "a"})
        with store.reading():
            assert [c["id"] for c in store.list("candidate")] == ["a"]
            other.put("candidate", {"id": "b"})
            store.put("candidate", {"id": "c"})
        assert [c["id"] for c in store.list("candidate")] == ["a", "b", "c"]


def test_an_artifact_is_written_before_the_lock_is_taken_and_two_writers_agree(tmp_path, monkeypatch):
    import os
    import threading

    from reactionnmr import store as store_module

    with Store(tmp_path / "project.rnmr") as store:
        real, seen = os.fsync, []

        def write(descriptor):   # while the file is written, another thread reads and another writes the same contents
            if not seen:
                seen.append("writing")
                for work in (lambda: seen.append(store.list("experiment")), lambda: seen.append(store.write_artifact(b"spectrum"))):
                    other = threading.Thread(target=work)
                    other.start()
                    other.join(5)
                    assert not other.is_alive()
            real(descriptor)

        monkeypatch.setattr(store_module.os, "fsync", write)
        digest = store.write_artifact(b"spectrum")
        assert seen == ["writing", [], digest] and store.read_artifact(digest) == b"spectrum"
        assert store.inspect_artifacts(verify_hashes=True) == {"missing": [], "corrupt": [], "orphaned": []}


def test_a_large_record_is_decoded_once_for_every_connection_of_a_database(tmp_path, monkeypatch):
    """The window reads through one connection and its worker threads through another: decoded for each, a real
    experiment's comparisons held the window 1.9 s the first time a panel read them (0.8 s decoded once)."""
    from reactionnmr import store as store_module

    decoded, real = [], store_module.json.loads

    def loads(text, *arguments, **named):
        value = real(text, *arguments, **named)
        if isinstance(value, dict) and "input_hash" in value:
            decoded.append(value["input_hash"])
        return value

    monkeypatch.setattr(store_module.json, "loads", loads)
    with Store(tmp_path) as store, Store(tmp_path) as other:
        first = store.put("spectral-screen", {"input_hash": "a", "results": [{"score": 1}]})
        assert store.last("spectral-screen", input_hash="a") == first
        once = list(decoded)      # writing a record decodes it too
        assert other.last("spectral-screen", input_hash="a") == first and decoded == once      # not decoded again
        other.last("spectral-screen")["results"].append("changed")                             # each read is a copy
        assert store.last("spectral-screen")["results"] == [{"score": 1}]
        with pytest.raises(RuntimeError):
            with store.transaction():   # what a write that is undone decoded stays this connection's
                store.put("spectral-screen", {"id": "undone", "input_hash": "b"})
                assert store.last("spectral-screen", input_hash="b") and decoded.count("b") > 0
                assert ("undone" not in [fields["id"] for kept in store_module._DECODED.values() for fields, _ in kept.values()])
                raise RuntimeError("rolled back")
        assert other.last("spectral-screen", input_hash="b") is None and store.last("spectral-screen", input_hash="b") is None
        second = other.put("spectral-screen", {"input_hash": "c"})
        assert other.last("spectral-screen") == second
        once = list(decoded)
        assert store.last("spectral-screen") == second and decoded == once
    assert not store_module._DECODED   # nothing is kept of a database no connection has open


CLEAN = {"missing": [], "corrupt": [], "orphaned": [], "unregistered": []}


def test_a_large_array_is_kept_packed_under_the_hash_of_its_own_bytes(tmp_path):
    array = np.round(np.random.default_rng(5).normal(0, 4000, (512, 2048)))   # 8 MB: larger than what a read keeps
    plain = io.BytesIO()
    np.save(plain, array)
    with Store(tmp_path) as store:
        digest = store.write_array(array)
        assert digest == hashlib.sha256(plain.getvalue()).hexdigest()
        file = store.artifact_path(digest)
        assert file.name == digest + ".npy.shz" and file.stat().st_size < len(plain.getvalue()) / 2
        back = store.read_array(digest)
        assert back.dtype == array.dtype and back.shape == array.shape and back.flags.writeable
        assert back.tobytes() == array.tobytes() and store.read_artifact(digest) == plain.getvalue()
        assert store.write_array(array) == digest and [found.name for found in store.artifact_directory.rglob("*.*")] == [file.name]
        small = store.write_array(array[:4, :4])
        assert store.artifact_path(small).suffix == ".npy" and store.read_array(small).tobytes() == array[:4, :4].tobytes()
        assert store.inspect_recovery(verify_hashes=True)["artifacts"] == CLEAN
        stored = bytearray(file.read_bytes())
        stored[-5] ^= 1                                                        # one bit of the last block
        file.write_bytes(stored)
        for read in (store.read_array, store.read_artifact, lambda _digest: store.write_array(array)):
            with pytest.raises(ArtifactIntegrityError):
                read(digest)
        assert store.inspect_artifacts()["corrupt"] == [] and store.inspect_artifacts(verify_hashes=True)["corrupt"] == [digest]
        file.write_bytes(stored[:-40])                                         # cut short: found without unpacking
        assert store.inspect_artifacts()["corrupt"] == [digest]


def test_a_long_record_is_kept_packed_and_read_like_any_other(tmp_path):
    long = {"id": "long", "status": "completed", "rows": [{"name": "é", "ppm": number / 7} for number in range(2000)]}
    with Store(tmp_path) as store, Store(tmp_path) as other:
        store.put("thing", {"id": "short", "status": "completed"})
        assert store.put("thing", long) == long
        assert [tuple(row) for row in store._connection.execute("SELECT id, typeof(body) FROM documents ORDER BY rowid")] == [
            ("short", "text"), ("long", "blob")]
        assert store.get("thing", "long") == long and other.list("thing", status="completed")[-1] == long
        assert store.last("thing", id="long") == long and store.list("thing", id="long", status="failed") == []
        assert [(kind, identifier, json.loads(text)) for kind, identifier, text in store.texts()][-1] == ("thing", "long", long)
        assert list(store.texts(without=("thing",))) == []
        screen = store.put("spectral-screen", dict(long, input_hash="k"))       # a kind held decoded for every connection
        assert other.list("spectral-screen", input_hash="k") == [screen] and store.last("spectral-screen") == screen
        store.inspect_recovery()
        store.put("thing", {"id": "long", "status": "failed"})
        assert store._connection.execute("SELECT typeof(body) FROM documents WHERE id='long' AND kind='thing'").fetchone()[0] == "text"


def test_an_experiment_of_before_packing_opens_as_it_is_and_is_packed_beside_another_reader(tmp_path):
    from reactionnmr import compaction
    contents = b"kept as it was written. " * 4000
    with Store(tmp_path) as store:
        digest = store.write_artifact(contents, ".txt")
        store.put("thing", {"id": "long", "text": "é" * 9000})
        assert store.packed() and store.artifact_path(digest).name.endswith(".txt.shz")
    compaction.unpack(tmp_path)                                                # as a build from before packing wrote it
    connection = sqlite3.connect(tmp_path / "analysis.sqlite")                 # two processes making one new store: the
    connection.execute("ALTER TABLE artifacts ADD COLUMN packing TEXT NOT NULL DEFAULT ''")   # second set the number back
    connection.close()
    with Store(tmp_path) as store, Store(tmp_path) as other:                   # both find schema 1; it is changed once
        assert store._connection.execute("PRAGMA user_version").fetchone()[0] == 2 and not store.packed()
        assert other.artifact_path(digest).suffix == ".txt" and other.read_artifact(digest) == contents
        assert store.pack_existing() == {"artifacts": 1, "records": 1, "left": 0}
        assert other.read_artifact(digest) == contents and other.artifact_path(digest).name.endswith(".txt.shz")
        assert other.get("thing", "long")["text"] == "é" * 9000
        assert not (tmp_path / "artifacts" / digest[:2] / (digest + ".txt")).exists()
        assert store.pack_existing() == {"artifacts": 0, "records": 0, "left": 0}
        assert store.pack_existing(cancelled=lambda: True) == {"artifacts": 0, "records": 0, "left": 0}
        assert store.shrink() and not other.packed()
        store.mark_packed()
        assert other.packed() and other.inspect_recovery(verify_hashes=True)["artifacts"] == CLEAN


def test_shrinking_the_database_leaves_every_connection_s_large_records_right(tmp_path):
    with Store(tmp_path) as store, Store(tmp_path) as other:
        ids = [store.put("spectral-screen", {"input_hash": str(number), "results": ["x" * 3000] * 3})["id"] for number in range(6)]
        assert [record["id"] for record in other.list("spectral-screen")] == ids
        for gone in ids[:4]:
            store.delete("spectral-screen", gone)
        with store.transaction():
            with pytest.raises(StoreError):
                store.shrink()
        assert store.shrink()                                                   # rows get new numbers
        assert not (tmp_path / "analysis.sqlite-wal").stat().st_size
        for reader in (other, store):
            assert [record["input_hash"] for record in reader.list("spectral-screen")] == ["4", "5"]
            assert reader.last("spectral-screen")["id"] == ids[5]
        store.put("spectral-screen", {"id": ids[0], "input_hash": "again"})
        assert [record["input_hash"] for record in other.list("spectral-screen")] == ["4", "5", "again"]


def test_a_backup_holds_packed_files_as_they_are_kept_and_restores_the_same_experiment(tmp_path):
    array = np.round(np.random.default_rng(9).normal(0, 4000, (128, 1024)))
    with Store(tmp_path / "live") as store:
        digest, text = store.write_array(array), store.write_artifact(b"short", ".txt")
        store.put("thing", {"id": "long", "text": "é" * 9000})
        archive = store.backup(tmp_path / "saved.rnmr")
        file = store.artifact_path(digest)
    with zipfile.ZipFile(archive) as saved:
        member = saved.getinfo(file.relative_to(tmp_path / "live").as_posix())
        assert member.compress_type == zipfile.ZIP_STORED and saved.read(member) == file.read_bytes()
    with Store(Store.restore_archive(archive, tmp_path / "restored")) as store:
        assert store.packed() and store.read_array(digest).tobytes() == array.tobytes() and store.read_artifact(text) == b"short"
        assert store.get("thing", "long")["text"] == "é" * 9000
        assert store.inspect_recovery(verify_hashes=True)["artifacts"] == CLEAN
