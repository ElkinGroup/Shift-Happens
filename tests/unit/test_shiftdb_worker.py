"""Reference worker mapping/range checks; no Java or scientific model fixture."""
from copy import deepcopy

import pytest
from rdkit import Chem

from reactionnmr.adapters.structures import normalize_structure

from reactionnmr.workers import shiftdb as worker


def request(smiles="CCO"):
    source = normalize_structure(smiles)
    return {"mol_block": source.molblock, "atom_ids": list(source.atom_ids), "identity_key": source.identity_key}


def test_source_order_and_generated_proton_parents_survive_2d_preparation():
    source = request("C[Si](C)(C)OCC")
    expanded, ids, numbers, bonds = worker.prepare_structure(source)
    original = Chem.MolFromMolBlock(source["mol_block"], removeHs=False)
    assert numbers[:original.GetNumAtoms()] == [v.GetAtomicNum() for v in original.GetAtoms()]
    assert ids[:original.GetNumAtoms()] == source["atom_ids"]
    for atom in expanded.GetAtoms():
        if atom.GetIdx() >= original.GetNumAtoms():
            assert ids[atom.GetIdx()].startswith(ids[atom.GetNeighbors()[0].GetIdx()] + ":generated-H-")
    assert len(bonds) == expanded.GetNumBonds()


def test_changed_identity_and_duplicate_source_ids_are_rejected():
    changed = request()
    changed["identity_key"] = "wrong"
    with pytest.raises(worker.WorkerError, match="identity"):
        worker.prepare_structure(changed)
    changed = request()
    changed["atom_ids"][1] = changed["atom_ids"][0]
    with pytest.raises(worker.WorkerError, match="Source atom IDs"):
        worker.prepare_structure(changed)


def java_receipt():
    return {"atomic_numbers": [6, 1], "bonds": [[0, 1]], "references": [{"provider_index": 1, "matched": True,
        "min_ppm": -1., "mean_ppm": 1., "max_ppm": 3., "sphere_depth": 2, "sample_count": 7,
        "stereo_used": False, "hose_code": "fixture-not-scientific-reference"}]}


@pytest.mark.parametrize("change", [
    lambda v: v.update(atomic_numbers=[1, 6]),
    lambda v: v.update(bonds=[]),
    lambda v: v.update(references=[]),
    lambda v: v["references"][0].update(provider_index=0),
    lambda v: v["references"][0].update(mean_ppm=float("nan")),
    lambda v: v["references"][0].update(min_ppm=9.),
    lambda v: v["references"][0].update(sample_count=0),
    lambda v: v["references"][0].update(sphere_depth=7),
])
def test_java_mapping_and_empirical_statistics_are_validated(change):
    value = deepcopy(java_receipt())
    change(value)
    with pytest.raises(worker.WorkerError):
        worker.validate_java_output(value, 1, [6, 1], [[0, 1]])


def test_missing_reference_is_valid_but_retains_no_fake_mean():
    value = java_receipt()
    value["references"][0] = {"provider_index": 1, "matched": False}
    rows = worker.validate_java_output(value, 1, [6, 1], [[0, 1]])
    assert "mean_ppm" not in rows[0]


class FakeBridge:
    """Stands in for the running Java process: records request lines and answers as told."""

    def __init__(self, answer=None, fail=False, dead=False):
        self.lines, self.answer, self.fail, self.dies, self.gone, self.killed = [], answer, fail, dead, False, False
        self.stdin = self

    def write(self, line):
        self.lines.append(line)
        self.gone = self.dies      # a bridge that dies does so while it works on a request
        output = line.rstrip("\n").split("\t")[4]
        if self.fail:
            open(output + ".failed", "w").write("java.lang.IllegalStateException")
        elif self.answer is not None:
            open(output, "w").write(self.answer)

    def flush(self):
        pass

    def poll(self):
        return 1 if self.gone else None

    def kill(self):
        self.killed = True


def ask(monkeypatch, tmp_path, child, stop=lambda: None):
    monkeypatch.setattr(worker, "_JAVA", {1: child})
    return worker.run_java("java", tmp_path, {"dependencies": []}, tmp_path / "expanded.mol", 1,
                           "Chloroform-D1 (CDCl3)", True, stop, tmp_path)


def test_a_lookup_is_one_request_line_with_plain_paths_and_the_bridge_stays_alive(monkeypatch, tmp_path):
    child = FakeBridge(answer='{"references": []}')
    assert ask(monkeypatch, tmp_path, child) == {"references": []}
    fields = child.lines[0].rstrip("\n").split("\t")
    assert fields[1:4] == ["1", "Chloroform-D1 (CDCl3)", "true"] and fields[4].endswith("java-1.json")
    assert worker._JAVA[1] is child and not child.killed
    assert worker.java_path(r"\\?\C:\data\job\java-1.json") == r"C:\data\job\java-1.json"
    assert worker.java_path(r"\\?\UNC\server\share\job") == r"\\server\share\job"


def test_a_refused_compound_keeps_the_bridge_and_a_dead_or_stopped_one_is_dropped(monkeypatch, tmp_path):
    refused = FakeBridge(fail=True)
    with pytest.raises(worker.WorkerError, match="failed for this compound"):
        ask(monkeypatch, tmp_path, refused)
    assert worker._JAVA[1] is refused and not refused.killed
    (tmp_path / "second").mkdir()
    (tmp_path / "third").mkdir()
    dead = FakeBridge(dead=True)
    with pytest.raises(worker.WorkerError, match="stopped before it answered"):
        ask(monkeypatch, tmp_path / "second", dead)
    assert 1 not in worker._JAVA

    def stop():
        raise worker.WorkerError("Reference lookup cancelled.", "cancelled")

    silent = FakeBridge()
    with pytest.raises(worker.WorkerError, match="cancelled"):
        ask(monkeypatch, tmp_path / "third", silent, stop)
    assert silent.killed and 1 not in worker._JAVA


def test_each_bridge_is_started_with_the_heap_its_table_needs(monkeypatch, tmp_path):
    started = []

    class Started:
        def __init__(self, command, **options):
            started.append(command)

        def poll(self):
            return None
    monkeypatch.setattr(worker, "_JAVA", {})
    monkeypatch.setattr(worker.subprocess, "Popen", Started)
    for number in (1, 6):
        worker.bridge("java", tmp_path, {"dependencies": []}, number)
    proton, carbon = started
    assert "-Xmx256m" in proton and "-Xmx768m" in carbon      # the 13C table does not load under a 256 MB cap
    assert any("predictorh.jar" in part for part in proton) and any("predictorc.jar" in part for part in carbon)
    assert all("-XX:+UseSerialGC" in command and command[-1] == "ShiftdbBridge" for command in started)
