"""Shifts reported for a known compound reach both Claude modes: nmrshiftdb2's measured spectra and what the chemist pasted."""
import json

import numpy as np
import pytest

from reactionnmr import analysis_helper, consult, reported, workspace
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store

CINNAMATE = "COC(=O)/C=C/c1ccccc1"


def test_a_compound_s_measured_spectra_are_found_by_its_structure_with_their_solvent_and_record():
    spectra = reported.measured(CINNAMATE)
    carbon = next(row for row in spectra if row["nucleus"] == "13C" and row["solvent"] == "chloroform")
    assert carbon["structure"] == "the same structure" and carbon["record"].startswith("nmrshiftdb2 ")
    assert "167.4 (C)" in carbon["shifts"] and "51.7 (CH3)" in carbon["shifts"] and "(CH, 2 C)" in carbon["shifts"]
    assert spectra[0]["nucleus"] == "1H" and "(3 H)" in spectra[0]["shifts"]   # 1H first, a named solvent before none
    assert sum(row["nucleus"] == "13C" for row in spectra) <= reported.MOST_SPECTRA


def test_another_isomer_or_charge_state_is_never_given_and_a_drawing_without_stereo_marks_says_so():
    assert reported.measured("COC(=O)/C=C\\c1ccccc1") == []            # the Z isomer has no record: the E isomer's is not its
    assert {row["structure"] for row in reported.measured("COC(=O)C=Cc1ccccc1")} == {"stereochemistry not compared"}
    assert reported.measured("c1ccncc1") and reported.measured("c1cc[nH+]cc1") == []   # pyridinium is not pyridine
    assert reported.measured("") == [] and reported.measured("not a structure") == []


def test_calculated_spectra_are_not_in_the_table():
    """nmrshiftdb2 holds predicted and quantum-chemical spectra beside the measured ones; triphenylphosphine oxide has
    only such spectra there, and the table was made without them."""
    assert reported.measured("O=P(c1ccccc1)(c1ccccc1)c1ccccc1") == []


def test_pasted_data_are_kept_as_written_on_this_computer_and_the_record_s_own_come_first():
    candidate = {"id": "a", "smiles": CINNAMATE}
    assert reported.pasted(candidate) is None
    kept = reported.keep(CINNAMATE, " ¹H NMR (400 MHz, CDCl3)\n δ 7.70 (d, J = 16.0 Hz, 1H) ", "doi:10.0000/example")
    assert kept == {"text": "¹H NMR (400 MHz, CDCl3) δ 7.70 (d, J = 16.0 Hz, 1H)", "source": "doi:10.0000/example"}
    assert reported.pasted(candidate) == kept                                    # another experiment that lists the compound
    assert reported.pasted({"id": "b", "smiles": "COC(=O)C=Cc1ccccc1"}) is None   # found by the exact structure only
    own = {"text": "this experiment's", "source": ""}
    assert reported.pasted(dict(candidate, reported=own)) == own
    assert reported.keep(CINNAMATE, "  ") is None and reported.pasted(candidate) is None
    assert len(reported.keep(CINNAMATE, "x" * 9000)["text"]) == reported.MOST_TEXT


@pytest.fixture(scope="module")
def crude(tmp_path_factory):
    """A made-up experiment: a ¹H spectrum in CDCl3, methyl (E)-cinnamate (measured spectra in nmrshiftdb2) and
    triphenylphosphine oxide (none there) listed."""
    with Store(tmp_path_factory.mktemp("reported") / "crude.rnmr") as store:
        controller, axis = AnalysisController(store), np.linspace(10, 0, 2001)
        controller.add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": np.exp(-((axis - 3.8) / .01) ** 2),
                                   "axes": [{"isotope": "1H", "values": axis, "frequency_mhz": 400., "reference_convention": "TMS"}]})
        controller.add_structure(CINNAMATE, "Methyl (E)-cinnamate")
        controller.add_structure("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "Triphenylphosphine oxide")
        yield store


def test_a_question_says_what_is_reported_for_the_listed_compounds_in_the_tube_s_solvent(crude):
    data = consult.packet(crude)
    by_name = {entry["name"]: entry for entry in data["reported"]}
    assert "Methyl (E)-cinnamate" in by_name and "Triphenylphosphine oxide" not in by_name
    told = consult._told(data)
    start = told.index(consult.REPORTED)
    block = told[start + 1:told.index("", start)]
    label = by_name["Methyl (E)-cinnamate"]["label"]
    assert any(line.startswith(f"{label} 13C, measured (chloroform; nmrshiftdb2 ") and "167.4 (C)" in line for line in block)
    assert sum(line.startswith(f"{label} ") for line in block) == 2   # one spectrum of each nucleus, not every record
    assert consult.REPORTED not in consult._told(dict(data, reported=[]))


def test_the_chemist_s_pasted_data_are_said_as_written_with_their_source(crude):
    data = consult.packet(crude)
    entry = dict(data["reported"][0], from_the_chemist={"text": "δ 10.02 (s, 1H)", "source": "the supplier's sheet"})
    assert f"{entry['label']}, from the chemist (the supplier's sheet): δ 10.02 (s, 1H)" in consult._told(dict(data, reported=[entry]))


def test_the_workspace_holds_them_in_a_file_and_its_library_looks_up_any_structure(crude, tmp_path, monkeypatch):
    found = workspace.build(crude, tmp_path / "ws")
    held = json.loads((found["folder"] / "reported.json").read_text(encoding="utf-8"))
    assert held["note"] == reported.NOTE and {"label", "name", "smiles", "measured"} <= set(held["compounds"][0])
    assert "reported.json" in workspace.brief(found) and "app.reported(" in workspace.brief(found)
    monkeypatch.setattr(analysis_helper, "FOLDER", found["folder"])
    analysis_helper._json.cache_clear()
    listed = analysis_helper.reported()
    assert [entry["label"] for entry in listed] == [entry["label"] for entry in held["compounds"]]
    assert analysis_helper.reported(listed[0]["label"]) == [listed[0]]
    assert analysis_helper.reported("c1ccncc1")[0]["record"].startswith("nmrshiftdb2 ")   # a structure that is not listed
    assert analysis_helper.reported("COC(=O)/C=C\\c1ccccc1") == []
    analysis_helper._json.cache_clear()
