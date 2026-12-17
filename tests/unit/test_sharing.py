"""An experiment exported as one file and imported elsewhere: the same analysis, nothing of the computer that made it."""
import getpass
import json
import re
import sqlite3
import threading
import zipfile
from pathlib import Path

import pytest

import numpy as np

from reactionnmr import compaction, example, packing, sharing
from reactionnmr.headless import LAST_SCREEN
from reactionnmr.screening_workflow import capture_screen_inputs, saved_screen
from reactionnmr.store import Store

REAL_HOME = str(Path.home())


def as_shown(store):
    """What the window shows of the analysis: each timepoint's comparison (whether current, and every result row
    with its word) and the amounts."""
    timepoints = [store.list("analysis")[-1]["sample_id"]] + [record["id"] for record in store.list(LAST_SCREEN)]
    shown = {sample: saved_screen(store, sample) for sample in dict.fromkeys(timepoints)}
    return ({sample: (screen["id"], screen["stale"], screen["results"]) for sample, screen in shown.items()},
            store.list("tube-amounts"))


@pytest.fixture
def made(tmp_path, monkeypatch):
    """The shipped tarragon example as if analyzed on a computer whose user is "zqxuser": its spectra read from a
    folder in that user's Downloads, a consultation whose saved reply names the folder and holds a key, and each
    timepoint's comparison current with those paths."""
    home = tmp_path / "Users" / "zqxuser"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(getpass, "getuser", lambda: "zqxuser")
    store = Store(example.unpack_example(tmp_path / "made" / "Tarragon.rnmr", "tarragon"))
    run = home / "Downloads" / "Tarragon run"
    for spectrum in store.list("experiment"):
        store.put("experiment", dict(spectrum, source_path=str(run / spectrum["name"] / "1" / "pdata" / "1")))
    store.put("analysis", dict(store.list("analysis")[-1], bundle=str(run)))
    reply = store.write_artifact(json.dumps({"log": f"read {run}\\fid", "header": "sk-ant-api03-abcdefghijklmn"}).encode(), ".json")
    store.put("consultation", {"id": "asked", "question": "Which compound is the main product?", "answer": "The second.",
                               "raw_response_hash": reply, "note": f"saved in {home}"})
    store.bump_revision(f"Read {run}")
    for sample in [store.list("analysis")[-1]["sample_id"]] + [record["id"] for record in store.list(LAST_SCREEN)]:
        screen = store.list("spectral-screen", id=store.list(LAST_SCREEN, id=sample)[-1]["screen_id"])[-1]
        store.put("spectral-screen", dict(screen, input_hash=capture_screen_inputs(store, sample_id=sample)["key"]))
    yield store
    store.close()


def test_an_exported_experiment_opens_elsewhere_with_the_same_results_and_amounts_and_nothing_of_its_computer(made, tmp_path):
    before = as_shown(made)
    assert all(not stale for _id, stale, _rows in before[0].values()) and before[1]   # current, with amounts
    said = []
    exported = sharing.export_experiment(made, tmp_path / "out" / "Tarragon.shexp", build="abc123", version="0.9",
                                         progress=lambda sentence, fraction: said.append(fraction))
    assert said and max(said) == pytest.approx(1.) and not list(exported.parent.glob(".exporting-*"))
    with zipfile.ZipFile(exported) as archive:
        manifest = json.loads(archive.read(sharing.MANIFEST))
        everything = b"".join(archive.read(name) for name in archive.namelist()).lower()
    assert (manifest["format"], manifest["build"], manifest["version"]) == (sharing.FORMAT, "abc123", "0.9")
    homes = {variant.lower() for home in (REAL_HOME, str(made.path.parent.parent / "Users" / "zqxuser"))
             for variant in (home, home.replace("\\", "/"), home.replace("\\", "\\\\"))}
    for secret in sorted(homes) + ["zqxuser", "sk-ant-"]:
        assert secret.encode() not in everything, secret

    imported = sharing.import_experiment(exported, tmp_path / "elsewhere" / "Tarragon.rnmr")   # a clean experiments folder
    assert imported["build"] == "abc123"
    with Store(tmp_path / "elsewhere" / "Tarragon.rnmr") as store:
        assert as_shown(store) == before                                # shown as it was exported, not analyzed again
        assert {spectrum["source_path"] for spectrum in store.list("experiment")} == {
            f"Tarragon run/{spectrum['name']}/1/pdata/1" for spectrum in made.list("experiment")}
        assert store.list("analysis")[-1]["bundle"] == "Tarragon run"
        asked = store.get("consultation", "asked")
        assert (asked["note"], asked["answer"]) == ("saved in ~", "The second.")
        assert json.loads(store.read_artifact(asked["raw_response_hash"])) == {"log": "read Tarragon run/fid", "header": ""}
        assert sharing.import_note(store, lambda: "def456") == (
            "Tarragon.shexp was analyzed with build abc123 of Shift Happens; this is build def456. Quick analysis "
            "redoes the analysis with this build.")
        assert sharing.import_note(store, lambda: "def456") == ""      # said once
        assert store.inspect_recovery(verify_hashes=True)["artifacts"] == {"missing": [], "corrupt": [], "orphaned": [], "unregistered": []}
        spectrum = store.list("experiment")[0]                          # a change after the import: the results are stale again
        store.put("experiment", dict(spectrum, solvent="DMSO-d6"))
        assert saved_screen(store)["stale"]


def test_a_stopped_export_leaves_no_file(made, tmp_path):
    stop = threading.Event()
    stop.set()
    with pytest.raises(sharing.Cancelled):
        sharing.export_experiment(made, tmp_path / "out" / "Tarragon.shexp", cancelled=stop)
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def exported_with(path, manifest, members):
    with zipfile.ZipFile(path, "w") as archive:
        if manifest is not None:
            archive.writestr(sharing.MANIFEST, json.dumps(manifest))
        for name, contents in members.items():
            archive.writestr(name, contents)
    return path


@pytest.mark.parametrize("manifest,members,sentence", [
    ({"format": sharing.FORMAT + 1}, {}, rf"was exported by a newer Shift Happens \(file format {sharing.FORMAT + 1}\); this one "
                                          rf"reads format {sharing.FORMAT}\. Update Shift Happens to open it\."),
    (None, {"analysis.sqlite": b""}, r"is not an experiment exported from Shift Happens\."),
    ({"format": sharing.FORMAT}, {"../outside.txt": b"x", "analysis.sqlite": b""}, r"is damaged or unsafe and was not imported \(Unsafe"),
    ({"format": sharing.FORMAT}, {"analysis.sqlite": b"not a database"}, r"is damaged or unsafe and was not imported"),
    ({"format": "one"}, {}, r"is damaged and cannot be opened"),
    ({"format": True}, {"analysis.sqlite": b""}, r"is damaged and cannot be opened"),
    ({"format": 0}, {"analysis.sqlite": b""}, r"is damaged and cannot be opened"),
    ({"format": -3}, {"analysis.sqlite": b""}, r"is damaged and cannot be opened"),
    ({"format": sharing.FORMAT}, {"analysis.sqlite": b""}, r"holds no experiment and was not imported\."),   # an empty database
])
def test_a_file_that_cannot_be_imported_is_refused_with_one_sentence_and_leaves_nothing(tmp_path, manifest, members, sentence):
    archive = exported_with(tmp_path / "Sent.shexp", manifest, members)
    with pytest.raises(sharing.ShareError, match="^Sent.shexp " + sentence):
        sharing.import_experiment(archive, tmp_path / "experiments" / "Sent.rnmr")
    assert not (tmp_path / "experiments" / "Sent.rnmr").exists() and not (tmp_path / "outside.txt").exists()
    (tmp_path / "Damaged.shexp").write_bytes(b"PK\x03\x04 cut short")
    with pytest.raises(sharing.ShareError, match=r"^Damaged.shexp is damaged and cannot be opened"):
        sharing.read_manifest(tmp_path / "Damaged.shexp")


def test_paths_keep_their_part_from_the_folder_they_all_hold_and_smiles_are_left_alone(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("C:/Users/zqxuser")))
    monkeypatch.setattr(getpass, "getuser", lambda: "zqxuser")
    scrub = sharing._Scrub(["/home/zqxuser/runs/XY-1", "/cluster/home/7/zqxuser/runs/XY-1/XY-1-C13/3/pdata/1"])
    assert scrub.text("/cluster/home/7/zqxuser/runs/XY-1/XY-1-C13/3/pdata/1") == "XY-1/XY-1-C13/3/pdata/1"
    assert scrub.text("D:/elsewhere/run.rslt") == "run.rslt"                 # not under that folder: its name
    assert scrub.text("C/C=C/c1ccccc1") == "C/C=C/c1ccccc1" and scrub.text("1H/13C") == "1H/13C"
    assert scrub.text(r"could not read C:\Users\ZQXUSER\Desktop\a.jdx") == "could not read a.jdx"
    assert scrub.text(r"see Z:\share\zqxuser\a") == "see a"
    assert sharing._Scrub([]).text("C:/Users/zqxuser/Downloads/A/1") == "1"


def members(archive):
    with zipfile.ZipFile(archive) as file:
        return {info.filename: info.compress_type for info in file.infolist()}


def test_a_packed_experiment_is_exported_as_it_is_kept_and_a_file_of_before_packing_is_packed_when_imported(made, tmp_path):
    before = as_shown(made)
    assert compaction.compact(made.path)["finished"]
    said = []
    exported = sharing.export_experiment(made, tmp_path / "out" / "Tarragon.shexp", build="abc123", version="0.9",
                                         progress=lambda sentence, fraction: said.append(sentence))
    megabytes = max(int(re.search(r"of (\d+) MB", sentence).group(1)) for sentence in said if " MB" in sentence)
    assert abs(megabytes - exported.stat().st_size / 1e6) <= 1.5                 # the progress counts the file's own bytes
    packed = {name: kind for name, kind in members(exported).items() if name.endswith(".shz")}
    assert len(packed) > 5 and set(packed.values()) == {zipfile.ZIP_STORED}       # nothing is compressed a second time
    assert exported.stat().st_size < 1.1 * compaction.size(made.path)

    old, work = tmp_path / "Old.shexp", tmp_path / "work"                           # the same file as format 1 held it
    with zipfile.ZipFile(exported) as archive:
        archive.extractall(work)
    manifest = dict(json.loads((work / sharing.MANIFEST).read_text(encoding="utf-8")), format=1)
    (work / sharing.MANIFEST).unlink()
    compaction.unpack(work)
    with zipfile.ZipFile(old, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(sharing.MANIFEST, json.dumps(manifest))
        for file in sorted(work.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(work).as_posix())
    assert not [name for name in members(old) if name.endswith(".shz")]

    said = []
    for number, archive in enumerate((exported, old)):
        folder = tmp_path / "elsewhere" / f"Tarragon {number}.rnmr"
        sharing.import_experiment(archive, folder, progress=lambda sentence, fraction: said.append(sentence))
        with Store(folder) as store:
            assert as_shown(store) == before
            assert store.packed() and len(list(folder.rglob("*.shz"))) >= len(packed) and compaction.pending([folder]) == []
            assert store.inspect_recovery(verify_hashes=True)["artifacts"] == {"missing": [], "corrupt": [], "orphaned": [], "unregistered": []}
    assert "Packing the experiment" in said


def test_what_the_chemist_removed_or_cleared_stays_out_of_the_exported_file(tmp_path):
    """A spectrum added by mistake and removed, and an analysis that was cleared: the experiment keeps the spectrum's
    arrays and the cleared records for the two undos, and neither is anyone else's to read."""
    from reactionnmr.ui.workbench import session
    with Store(tmp_path / "made") as store:
        store.put("analysis", {"id": "a1", "title": "demo", "sample_id": "s1"})
        kept, removed = store.write_array(np.arange(1000.)), store.write_array(np.arange(2000.))
        named = store.write_artifact(json.dumps({"values_hash": store.write_array(np.arange(3000.))}).encode(), ".json")
        store.put("experiment", {"id": "e1", "data_hash": kept, "name": "the crude", "raw_response_hash": named})
        store.put("experiment", {"id": "e2", "data_hash": removed, "name": "the wrong sample"})
        store.delete("experiment", "e2")                                              # as ``Session.remove_spectrum``
        store.put(session.CLEARED, {"id": "last", "records": [["detailed-analysis", {   # as ``Session.clear_analysis``
            "id": "d1", "request_id": "req_EXAMPLE0000000000", "report": {"summary": "the cleared text"}}]]})
        exported = sharing.export_experiment(store, tmp_path / "out" / "Demo.shexp")
        assert store.list(session.CLEARED) and store.read_array(removed).size == 2000   # the experiment itself keeps both
    with zipfile.ZipFile(exported) as archive:
        members = archive.namelist()
        (tmp_path / "exported.sqlite").write_bytes(archive.read("analysis.sqlite"))
    connection = sqlite3.connect(tmp_path / "exported.sqlite")
    try:
        records = " ".join(packing.unpack_text(body) for (body,) in connection.execute("SELECT body FROM documents"))
        files = {digest for (digest,) in connection.execute("SELECT hash FROM artifacts")}
    finally:
        connection.close()
    assert "the cleared text" not in records and "req_EXAMPLE" not in records
    assert removed not in files and not [member for member in members if removed in member]
    assert files == {kept, named, json.loads(store_text(exported, named))["values_hash"]}   # all a record names, and no more
    sharing.import_experiment(exported, tmp_path / "elsewhere" / "Demo.rnmr")
    with Store(tmp_path / "elsewhere" / "Demo.rnmr") as store:
        assert [record["id"] for record in store.list("experiment")] == ["e1"] and not store.list(session.CLEARED)
        assert store.read_array(kept).size == 1000


def store_text(exported, digest) -> bytes:
    """The text artifact ``digest`` of an exported experiment."""
    with zipfile.ZipFile(exported) as archive:
        member = next(name for name in archive.namelist() if digest in name)
        raw = archive.read(member)
    return bytes(packing.unpack(raw)) if member.endswith(packing.SUFFIX) else raw


def test_a_path_a_name_or_a_key_inside_a_sentence_is_taken_out_and_chemistry_is_left_alone(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("C:/Users/zqxuser")))
    monkeypatch.setattr(getpass, "getuser", lambda: "zqxuser")
    scrub = sharing._Scrub([r"C:\Users\zqxuser\Lab Share\Jane Q Chemist\XY-1\10\fid", r"C:\Users\zqxuser\Lab Share\Jane Q Chemist\XY-1\11\fid"])
    for text, kept in {
            r"Could not read C:\Users\zqxuser\Lab Share\Jane Q Chemist\XY-1\10\fid: permission denied": "Could not read fid: permission denied",
            r"read from \\nmr-server\data\jane q chemist\XY-1\10\fid, then stopped": "read from fid, then stopped",
            r"read from \\nmr-server\data\jqchemist\XY-1 on Monday": "read from XY-1 on Monday",
            "read from /lab/pool/jqchemist/nmr/XY-1 on Monday": "read from XY-1 on Monday",
            "exported by zqxuser on Monday": "exported by ~ on Monday",
            "key=sk-proj-AAAAAAAAAAAAAAAAAAAAAAAA": "key=", "sk-or-v1-0123456789abcdef0123456789abcdef": "",
            "Bearer AIzaSyA-0123456789abcdefghijklmnopqrstu.": "Bearer .", "xai-0123456789abcdefghijklmn": ""}.items():
        assert scrub.text(text) == kept
    for chemistry in ("C(/C=C/C=C/C)O", "the product C(/C=C/C=C/C)O formed", r"C/C=C\C", "eluted with hexanes /EtOAc/MeOH",
                      "MeOH/H2O/TFA 90:10:0.1", "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H", "zqxuser",   # one word: a record's own term
                      "see https://doi.org/10.1021/example.1c00001 and http://example.org/a/b/c", "a risk-assessment-of-the-whole-procedure"):
        assert scrub.text(chemistry) == chemistry


def test_a_scheme_s_drawing_is_exported_without_this_computer_s_folders(tmp_path, monkeypatch):
    home = tmp_path / "Users" / "zqxuser"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(getpass, "getuser", lambda: "zqxuser")
    drawing = f'<CDXML Name="{home / "Desktop" / "scheme one.cdxml"}"><page/></CDXML>'
    with Store(tmp_path / "made") as store:
        store.put("analysis", {"id": "a1", "title": "demo", "sample_id": "s1"})
        store.put("reaction", {"id": "r1", "source_document_hash": store.write_artifact(drawing.encode(), ".cdxml")})
        exported = sharing.export_experiment(store, tmp_path / "out" / "Demo.shexp")
    with zipfile.ZipFile(exported) as archive:
        assert b"zqxuser" not in b"".join(archive.read(name) for name in archive.namelist())
    sharing.import_experiment(exported, tmp_path / "elsewhere" / "Demo.rnmr")
    with Store(tmp_path / "elsewhere" / "Demo.rnmr") as store:
        assert store.read_artifact(store.get("reaction", "r1")["source_document_hash"]) == b'<CDXML Name="scheme one.cdxml"><page/></CDXML>'
