"""The OpenLab reader on a made-up result set written in the instrument's file layout (``made_up_result_set``)."""
import shutil
from pathlib import Path

import pytest

import made_up_result_set
from made_up_samples import pack
from reactionnmr.adapters import openlab
from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.providers import load_settings
from reactionnmr.store import Store

COMPOUNDS = [
    {"rt": 2.0, "uv": 120., "uv_210": 300., "ions": {"+": {250.1: 4e5, 272.1: 1e5}, "-": {248.1: 2e5}}},
    {"rt": 3.5, "uv": 0., "uv_210": 0., "ions": {"+": {331.3: 3e5}}},       # no chromophore: seen by its ion only
]


@pytest.fixture(scope="module")
def result_set(tmp_path_factory):
    return made_up_result_set.write(tmp_path_factory.mktemp("openlab"), "crude-7", COMPOUNDS,
                                    vendor_peaks=[("DAD1E", 2.0, 150., 100., 120.)])


def test_the_vendor_delay_and_peak_table_are_read_and_never_needed(result_set, tmp_path):
    run = openlab.read_run(result_set)
    assert run["delay_min"] == pytest.approx(.016)
    assert run["vendor"]["software"] == "Made-up data analysis 1.0"
    assert run["vendor"]["peaks"] == {"DAD1E": [{
        "retention_time_min": 2.0, "area": 150., "area_percent": 100., "height": 120., "start_min": pytest.approx(1.95),
        "end_min": pytest.approx(2.05), "baseline_code": "BB", "type": "NormalPeak", "baseline_at_peak": 0.}]}
    bare = shutil.copytree(result_set, tmp_path / "bare.rslt")
    for extra in [*bare.glob("*.rx"), *bare.glob("*.acaml")]:
        extra.unlink()
    run = openlab.read_run(bare)
    assert run["delay_min"] is None and run["vendor"] == {"peaks": {}, "software": ""} and len(run["detectors"]) == 5


def test_the_folder_its_dx_file_or_a_folder_around_it_can_be_given(result_set, tmp_path):
    dx = next(result_set.glob("*.dx"))
    assert openlab.is_result_set(result_set) and openlab.is_result_set(dx) and not openlab.is_result_set(tmp_path)
    assert openlab.read_run(dx)["source"] == "crude-7.rslt"
    outer = tmp_path / "unpacked.rslt"      # an unpacked archive nests the result set in a folder of the same kind
    shutil.copytree(result_set, outer / "crude-7.rslt")
    assert openlab.is_result_set(outer) and len(openlab.read_run(outer)["detectors"]) == 5


def test_refusals_say_what_is_wrong_in_one_sentence(result_set, tmp_path):
    with pytest.raises(BridgeError, match="holds no injection"):
        openlab.read_run(tmp_path / "missing.rslt")
    several = made_up_result_set.write(tmp_path, "sequence", COMPOUNDS, injections=2)
    with pytest.raises(BridgeError, match=r"holds 2 injections \(sequence in .*\.dx, sequence in .*\.dx\)\. Add the .dx file of the one you want"):
        openlab.read_run(several)
    assert len(openlab.read_run(sorted(several.glob("*.dx"))[1])["detectors"]) == 5
    cut = shutil.copytree(result_set, tmp_path / "cut.rslt")
    index = next(cut.glob("*.MSScan.bin"))
    index.write_bytes(index.read_bytes()[:-7])
    with pytest.raises(BridgeError, match="does not hold whole scan records"):
        openlab.read_run(cut)
    lost = shutil.copytree(result_set, tmp_path / "lost.rslt")
    next(lost.glob("*.MSPeak.bin")).unlink()
    with pytest.raises(BridgeError, match="MSPeak.bin is missing"):
        openlab.read_run(lost)


def test_a_sequence_lists_each_injection_by_its_sample_name_vial_and_time(tmp_path):
    several = made_up_result_set.write(tmp_path, "night queue", COMPOUNDS, polarities=("+",),
                                       samples=[("blank", "Blank", "P1-A1"), ("XY-2-17", "Sample", "P1-A2"), ("XY-2-18 crude", "Sample", "P1-A3")])
    listed = openlab.sequence(several)
    assert [(row["name"], row["type"], row["vial"], row["acquired"]) for row in listed] == [
        ("blank", "Blank", "P1-A1", "2026-01-01T12:00:00Z"), ("XY-2-17", "Sample", "P1-A2", "2026-01-01T12:01:00Z"),
        ("XY-2-18 crude", "Sample", "P1-A3", "2026-01-01T12:02:00Z")]
    assert [row["path"] for row in listed] == sorted(several.glob("*.dx"))
    one = openlab.read_run(listed[1]["path"])   # one injection of the sequence is read by its own file, and says whose it is
    assert one["source"] == "XY-2-17 (night queue.rslt)" and one["metadata"]["sample"] == "XY-2-17"
    assert [row["name"] for row in openlab.sequence(listed[2]["path"])] == ["XY-2-18 crude"]
    next(several.glob("*.acaml")).unlink()    # without the listing each injection still names its sample itself
    assert [(row["name"], row["type"], row["vial"]) for row in openlab.sequence(several)] == [
        ("blank", "Sample", ""), ("XY-2-17", "Sample", ""), ("XY-2-18 crude", "Sample", "")]


def test_a_packed_result_set_is_read_like_its_folder_and_of_a_sequence_only_a_sure_run_is_taken_unasked(result_set, tmp_path, monkeypatch):
    import tempfile
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    queue = made_up_result_set.write(tmp_path, "night queue", COMPOUNDS, polarities=("+",), samples=[("XY-2-17", "Sample", "A1"), ("XY-2-18", "Sample", "A2")])
    with Store(tmp_path / "Wittig.rnmr") as store:
        controller = AnalysisController(store)
        plain = controller.import_path(result_set)["lcms"]
        assert plain["peaks"] and Path(load_settings(store)["lcms_path"]) == result_set
        for ending in (".zip", ".tar.xz"):
            archive = pack(tmp_path / f"upload{ending}", result_set)
            assert controller.import_path(archive)["lcms"] == plain
            assert Path(load_settings(store)["lcms_path"]) == archive / "crude-7.rslt"   # the archive that was added, not its copy
        # With nobody to ask (a batch, a script) a sequence is neither refused whole nor cut to its first run unsaid.
        for held in (queue, pack(tmp_path / "night queue.tgz", queue)):
            with pytest.raises(BridgeError, match=r"night queue.rslt holds 2 runs \(XY-2-17 in .*\.dx, XY-2-18 in .*\.dx\)\. "
                                                  "Add the one you want by its own file or folder\\."):
                controller.import_path(held)
        store.put("analysis", dict(controller.analysis, title="xy 2 18"))
        for held in (queue, tmp_path / "night queue.tgz"):
            added = controller.import_path(held)
            assert added["lcms"]["source"] == "XY-2-18 (night queue.rslt)"
            assert added["notes"][0] == "night queue.rslt holds 2 runs; XY-2-18 was added: it is named like this timepoint or experiment."
            assert Path(load_settings(store)["lcms_path"]) == (held if held.is_dir() else held / "night queue.rslt") / sorted(queue.glob("*.dx"))[1].name
    assert not list(unpacked.iterdir())


def test_a_run_without_mass_spectra_or_in_one_mode_still_reads(tmp_path):
    uv_only = made_up_result_set.write(tmp_path, "uv-only", COMPOUNDS, polarities=())
    assert [d["kind"] for d in openlab.read_run(uv_only)["detectors"]] == ["UV", "UV", "UV"]
    one_mode = made_up_result_set.write(tmp_path, "positive", COMPOUNDS, polarities=("+",))
    ms = [d for d in openlab.read_run(one_mode)["detectors"] if d["kind"] == "MS"]
    assert [(d["name"], d["polarity"]) for d in ms] == [("MS +", "+")]
