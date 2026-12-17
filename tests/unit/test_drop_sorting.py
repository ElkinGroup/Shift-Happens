"""What dropped files and folders are taken for before anything is read into an experiment."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import zipfile

import made_up_result_set
from made_up_samples import WITTIG, bruker_sample, pack

from reactionnmr.adapters import archives
from reactionnmr.adapters.instrument_files import is_lcms_path, read_spectra
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store
from reactionnmr.ui.workbench.start_screen import SAMPLE_LIMIT, samples_of, sort_paths, suggested_name

JCAMP = ("##TITLE=made-up\n##JCAMP-DX=5.01\n##DATA TYPE=NMR SPECTRUM\n##.OBSERVE NUCLEUS=^1H\n##.OBSERVE FREQUENCY=400.13\n"
         "##XUNITS=PPM\n##YUNITS=ARBITRARY\n##FIRSTX=10\n##LASTX=0\n##XFACTOR=1\n##YFACTOR=1\n##NPOINTS=5\n"
         "##XYDATA=(X++(Y..Y))\n10 1 2 9 2 1\n##END=\n")


def kinds(items):
    return [(item["kind"], item["label"]) for item in items]


def test_a_jcamp_spectrum_named_dx_is_a_spectrum_and_an_openlab_injection_named_dx_is_an_lcms_run(tmp_path):
    spectrum = tmp_path / "aspirin_1h.dx"   # TopSpin writes JCAMP-DX under this suffix
    spectrum.write_text(JCAMP, encoding="utf-8")
    result_set = made_up_result_set.write(tmp_path / "runs", "crude-7")
    injection = next(result_set.glob("*.dx"))
    assert not is_lcms_path(spectrum) and is_lcms_path(injection) and is_lcms_path(result_set)
    assert read_spectra(spectrum)[0][0]["kind"] == "1H"
    with zipfile.ZipFile(tmp_path / "spectra.zip", "w") as archive:
        archive.write(spectrum, "sample/aspirin_1h.dx")
    with zipfile.ZipFile(tmp_path / "run.zip", "w") as archive:
        archive.write(injection, f"crude-7.rslt/{injection.name}")
    packed = sort_paths([tmp_path / "spectra.zip", tmp_path / "run.zip"])   # an archive is sorted as what it holds
    assert kinds(packed) == [("nmr", "sample"), ("lcms", "crude-7.rslt")]
    archives.discard(*(item["path"] for item in packed))
    assert kinds(sort_paths([spectrum, injection])) == [("nmr", "aspirin_1h.dx"), ("lcms", injection.name)]


def test_a_sample_folder_one_experiment_of_it_and_a_folder_of_samples_are_told_apart(tmp_path):
    first = bruker_sample(tmp_path / "data" / "XY-1 30 min", ("1H", "13C"))
    second = bruker_sample(tmp_path / "data" / "XY-1 2 h")
    whole = sort_paths([first])
    assert kinds(whole) == [("nmr", "XY-1 30 min")] and whole[0]["detail"] == "2 spectra" and whole[0]["path"] == first
    one = sort_paths([first / "2"])
    assert kinds(one) == [("nmr", "XY-1 30 min/2")] and one[0]["detail"] == "1 spectrum"
    assert sort_paths([first / "1" / "pdata" / "1"])[0]["label"] == "XY-1 30 min/1"
    assert samples_of(one + sort_paths([first / "1"])) == [str(first)]            # two experiments of one sample
    both = sort_paths([tmp_path / "data"])
    assert kinds(both) == [("nmr", "XY-1 2 h"), ("nmr", "XY-1 30 min")] and [item["path"] for item in both] == [second, first]
    assert len(samples_of(both)) == 2 and len(samples_of(sort_paths([first, second, first]))) == 2   # the same path twice is one item
    assert suggested_name(whole) == "XY-1 30 min" and suggested_name(one) == "XY-1 30 min"


def test_a_folder_kept_for_one_reaction_gives_its_scheme_its_sample_and_its_lcms_run(tmp_path):
    folder = tmp_path / "wittig 12 nov"
    bruker_sample(folder / "nmr" / "crude")
    bruker_sample(folder / "nmr" / "crude" / "old")   # a sample kept inside another is read with it
    made_up_result_set.write(folder / "lcms", "crude-7")
    (folder / "scheme.smi").write_text(WITTIG, encoding="utf-8")   # not taken from inside a folder: could be anything
    (folder / "scheme.cdxml").write_text("<CDXML><page></page></CDXML>", encoding="utf-8")
    (folder / "scheme.cdx").write_bytes(b"binary twin of the cdxml")
    (folder / "photo.png").write_bytes(b"\x89PNG")
    items = sort_paths([folder])
    assert [(item["kind"], item["path"].name) for item in items] == [("nmr", "crude"), ("lcms", "crude-7.rslt"), ("unreadable", "scheme.cdxml")]
    assert items[0]["detail"] == "2 spectra" and "holds no chemical structure" in items[2]["detail"]
    dropped = sort_paths([folder / "scheme.smi"])
    assert kinds(dropped) == [("scheme", "scheme.smi")] and dropped[0]["detail"] == "2 starting materials, 1 product"
    assert dropped[0]["reaction"]["products"] == ["COC(=O)/C=C/c1ccccc1"] and suggested_name(dropped) == "scheme"
    assert suggested_name(dropped + items) == "crude"   # the sample names the experiment before the scheme file does


def test_what_cannot_be_read_gets_one_sentence_that_says_what_to_add(tmp_path):
    for name in ("photo.png", "points.csv", "notes.txt", "data.rar"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    (tmp_path / "structures.smi").write_text("not a structure\n", encoding="utf-8")
    sentences = {item["label"]: item["detail"] for item in sort_paths(sorted(tmp_path.iterdir()) + [tmp_path / "gone.jdx"])}
    assert all(item["kind"] == "unreadable" for item in sort_paths(sorted(tmp_path.iterdir())))
    assert sentences["photo.png"].startswith("photo.png is a picture or a document") and ".cdxml" in sentences["photo.png"]
    assert "without the nucleus, frequency and reference" in sentences["points.csv"] and "JCAMP-DX" in sentences["points.csv"]
    assert sentences["notes.txt"].startswith("notes.txt is not a file this app reads. Add a Bruker sample folder")
    assert "Unpack it and add the folder" in sentences["data.rar"]
    assert sentences["empty"].startswith("No spectrum was found in empty.")
    assert "holds no structure this app can read" in sentences["structures.smi"]
    assert sentences["gone.jdx"] == "gone.jdx was not found."


def test_an_archive_is_sorted_as_the_folder_it_holds_and_its_copy_goes_once_it_was_read(tmp_path, monkeypatch):
    import tempfile
    from rdkit.Chem import rdChemReactions
    folder = tmp_path / "wittig 12 nov"
    bruker_sample(folder / "nmr" / "crude")
    made_up_result_set.write(folder / "lcms", "night queue", polarities=(), samples=[("blank", "Blank", "A1"), ("XY-2-17", "Sample", "A2")])
    (folder / "scheme.rxn").write_text(rdChemReactions.ReactionToRxnBlock(rdChemReactions.ReactionFromSmarts(WITTIG, useSmiles=True)),
                                       encoding="utf-8")
    (folder / "scheme.cdxml").write_text("<CDXML><page></page></CDXML>", encoding="utf-8")
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    loose = sort_paths([folder])
    assert [(item["kind"], item["label"]) for item in loose] == [
        ("nmr", "crude"), ("lcms", "night queue.rslt"), ("unreadable", "scheme.cdxml"), ("scheme", "scheme.rxn")]
    assert loose[1]["detail"] == "2 injections: blank, XY-2-17"   # a sequence's result set says whose runs it holds
    for ending in (".zip", ".tar.gz", ".7z"):
        archive = pack(tmp_path / f"upload{ending}", folder)
        items = sort_paths([archive])
        assert [(item["kind"], item["label"], item["detail"]) for item in items] == [(item["kind"], item["label"], item["detail"]) for item in loose]
        assert [archives.origin(item["path"]) for item in items] == [   # each part is the archive's, never its unpacked copy's
            archive / "wittig 12 nov" / part for part in ("nmr/crude", "lcms/night queue.rslt", "scheme.cdxml", "scheme.rxn")]
        assert items[2]["path"] == archive / "wittig 12 nov" / "scheme.cdxml" and items[0]["path"].is_relative_to(unpacked)
        assert suggested_name(items) == "crude" and len(list(unpacked.iterdir())) == 1
        archives.discard(*(item["path"] for item in items))   # as the timepoint bar does once it has read them
        assert not list(unpacked.iterdir())


def test_an_archive_that_cannot_be_unpacked_or_holds_nothing_to_add_gets_one_sentence_and_leaves_no_copy(tmp_path, monkeypatch):
    import tempfile
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    (tmp_path / "broken.7z").write_bytes(b"not an archive")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "readme.txt").write_text("for people", encoding="utf-8")
    AnalysisController(Store(tmp_path / "Wittig.rnmr")).store.close()
    packed = [tmp_path / "broken.7z", pack(tmp_path / "notes.tgz", tmp_path / "notes"), pack(tmp_path / "saved.zip", tmp_path / "Wittig.rnmr")]
    refused = sort_paths(packed)
    assert kinds(refused) == [("unreadable", "broken.7z"), ("unreadable", "notes"), ("unreadable", "Wittig.rnmr")]
    assert refused[0]["detail"].startswith("broken.7z ") and refused[0]["detail"].endswith("Unpack it and add the folder.")
    assert refused[1]["detail"].startswith("No spectrum was found in notes.") and refused[1]["path"] == tmp_path / "notes.tgz" / "notes"
    assert refused[2]["detail"] == "saved.zip holds Wittig.rnmr, an experiment of this app. Unpack it and add that."
    assert not list(unpacked.iterdir())


def test_a_folder_of_many_samples_is_refused_and_an_experiments_own_folder_is_recognised(tmp_path):
    for number in range(SAMPLE_LIMIT + 1):
        bruker_sample(tmp_path / "all my data" / f"sample {number}")
    refused = sort_paths([tmp_path / "all my data"])
    assert kinds(refused) == [("unreadable", "all my data")]
    assert refused[0]["detail"] == f"all my data holds {SAMPLE_LIMIT + 1} samples. Add the sample folders of one experiment."
    AnalysisController(Store(tmp_path / "Wittig.rnmr")).store.close()
    assert kinds(sort_paths([tmp_path / "Wittig.rnmr"])) == [("experiment", "Wittig.rnmr")]
