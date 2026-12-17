"""What PubChem holds for a structure, asked by InChIKey and kept on this computer; a stand-in answers for PubChem."""
from datetime import date, timedelta
import json

import pytest

from reactionnmr import known_compounds

KEY = "HUMNYLRZRPPJDN-UHFFFAOYSA-N"   # benzaldehyde


def service(counts=None, sources=None, spectra=None, asked=None):
    """A stand-in for PubChem: the three replies in the order ``look_up`` asks for them."""
    def fetch(path, timeout=0.):
        if asked is not None:
            asked.append(path)
        return counts if "/property/" in path else sources if "/xrefs/" in path else spectra
    return fetch


REGISTERED = {"PropertyTable": {"Properties": [{"CID": 240, "PatentCount": 114171, "LiteratureCount": 27494}]}}
SOURCES = {"InformationList": {"Information": [   # as PubChem answers: one row, a category per substance record
    {"CID": 240, "SourceCategory": ["Chemical Vendors", "Curation Efforts", "Chemical Vendors", "Journal Publishers"]}]}}
SPECTRA = {"Record": {"Section": [{"TOCHeading": "Spectral Information", "Section": [{"TOCHeading": "1D NMR Spectra", "Section": [
    {"TOCHeading": "13C NMR Spectra", "Information": [{"Name": "Thumbnail"}]},
    {"TOCHeading": "1H NMR Spectra", "Information": [{"Name": "Thumbnail"}]},
    {"TOCHeading": "17O NMR Spectra", "Information": [{"Name": "Thumbnail"}]}]}]}]}}


def test_a_registered_compound_is_asked_three_things_and_only_its_key_and_number_are_sent(monkeypatch):
    asked = []
    monkeypatch.setattr(known_compounds, "fetch", service(REGISTERED, SOURCES, SPECTRA, asked))
    answer = known_compounds.look_up(KEY, pause=0.)
    assert answer == {"cid": 240, "papers": 27494, "patents": 114171, "vendors": 2, "nmr": ["1H", "13C"], "asked_on": date.today().isoformat()}
    assert asked == [f"pug/compound/inchikey/{KEY}/property/PatentCount,LiteratureCount/JSON",
                     "pug/compound/cid/240/xrefs/SourceCategory/JSON", "pug_view/data/compound/240/JSON?heading=1D+NMR+Spectra"]


def test_a_structure_pubchem_does_not_hold_is_asked_once_and_answered_as_not_held(monkeypatch):
    asked = []
    monkeypatch.setattr(known_compounds, "fetch", service({}, asked=asked))
    answer = known_compounds.look_up(KEY, pause=0.)
    assert answer["cid"] is None and answer["papers"] == answer["patents"] == answer["vendors"] == 0 and len(asked) == 1
    assert known_compounds.summary(answer).startswith("Not in PubChem")


def test_an_unreachable_service_gives_no_answer_at_any_of_the_three_requests(monkeypatch):
    for replies in ((None, SOURCES, SPECTRA), (REGISTERED, None, SPECTRA), (REGISTERED, SOURCES, None)):
        monkeypatch.setattr(known_compounds, "fetch", service(*replies))
        assert known_compounds.look_up(KEY, pause=0.) is None


def test_an_answer_is_kept_by_key_and_asked_again_only_when_old():
    assert known_compounds.cached(KEY) is None
    answer = {"cid": 240, "papers": 3, "patents": 0, "vendors": 0, "nmr": [], "asked_on": date.today().isoformat()}
    known_compounds.keep(KEY, answer)
    assert known_compounds.cached(KEY) == answer and known_compounds.cached("A" * 14 + "-UHFFFAOYSA-N") is None
    old = dict(answer, asked_on=(date.today() - timedelta(days=known_compounds.ASK_AGAIN_DAYS + 1)).isoformat())
    known_compounds.keep(KEY, old)
    assert known_compounds.cached(KEY) is None
    (known_compounds.folder() / f"{KEY}.json").write_text("not json", encoding="utf-8")
    assert known_compounds.cached(KEY) is None


@pytest.mark.parametrize("answer, said", [
    ({"cid": 1, "papers": 1065, "patents": 17085, "vendors": 114, "nmr": ["1H", "13C"]},
     "In PubChem: 1,065 papers, 17,085 patents · listed by vendors (114 listings) · ¹H and ¹³C spectra on file"),
    ({"cid": 1, "papers": 1, "patents": 0, "vendors": 1, "nmr": ["13C"]}, "In PubChem: 1 paper · listed by vendors (1 listing) · ¹³C spectrum on file"),
    ({"cid": 1, "papers": 0, "patents": 0, "vendors": 0, "nmr": []}, "In PubChem: no paper or patent linked"),
    (None, "")])
def test_the_answer_is_said_in_one_line(answer, said):
    assert known_compounds.summary(answer) == said


@pytest.mark.parametrize("answer, known", [
    ({"cid": 1, "papers": 3, "patents": 0, "vendors": 0, "nmr": []}, True),
    ({"cid": 1, "papers": 0, "patents": 2, "vendors": 0, "nmr": []}, True),      # a patent alone counts
    ({"cid": 1, "papers": 0, "patents": 0, "vendors": 40, "nmr": ["1H"]}, False),  # a catalog entry with no reference does not
    ({"cid": None, "papers": 0, "patents": 0, "vendors": 0, "nmr": []}, False)])
def test_a_compound_is_known_when_a_paper_or_a_patent_is_linked_to_it(answer, known):
    assert known_compounds.is_known(answer) is known


def test_the_kept_answer_holds_nothing_but_the_counts(tmp_path):
    known_compounds.keep(KEY, {"cid": None, "papers": 0, "patents": 0, "vendors": 0, "nmr": [], "asked_on": date.today().isoformat()})
    kept = json.loads((known_compounds.folder() / f"{KEY}.json").read_text(encoding="utf-8"))
    assert set(kept) == {"cid", "papers", "patents", "vendors", "nmr", "asked_on"}
