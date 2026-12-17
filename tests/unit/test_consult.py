"""The consultation: what is sent, how a reply is read, and what the window is told when a call goes wrong. No network."""
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reactionnmr import consult
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

REPLIES = Path(__file__).parents[1] / "fixtures" / "consult"
LISTED = ["O=Cc1ccccc1", "COC(=O)/C=C/c1ccccc1"]


def reply(name):
    return (REPLIES / name).read_text(encoding="utf-8")


@pytest.fixture
def example(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


@pytest.fixture
def reaction(tmp_path):
    """The shipped Mitsunobu example: a reaction with its scheme and conditions."""
    with Store(unpack_example(tmp_path / "mitsunobu.rnmr")) as store:
        yield store


@pytest.fixture
def unweighed(monkeypatch):
    """Every proposal is listed: the check against the spectra (tested at the end) needs predictions tests do not make."""
    monkeypatch.setattr(consult, "weigh", lambda store, structures, predict=None: {"kept": list(structures), "dropped": [],
                                                                                    "checked": False, "why": ""})


@pytest.fixture
def no_knowns(monkeypatch):
    """The example's distinctive open signals can be knowns' side lines by ``knowns.explained``; without
    the knowns it is asked again, as the tests of the one look need a signal to ask about."""
    monkeypatch.setattr("reactionnmr.knowns.explained", lambda store, sample, screen=None: [])


class Stream:
    """What ``client.messages.stream`` gives: text in pieces, then the final message, an error, or silence until closed."""

    def __init__(self, pieces, stop_reason="end_turn", error=None, silent=False, category=None):
        self.pieces, self.error, self.closed = pieces, error, threading.Event()
        self.silent, self.request_id = silent, "req_test"
        self.final = SimpleNamespace(stop_reason=stop_reason, model=consult.MODEL,
                                     usage=SimpleNamespace(input_tokens=1200, output_tokens=3400),
                                     stop_details=SimpleNamespace(category=category) if stop_reason == "refusal" else None)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    @property
    def text_stream(self):
        yield from self.pieces
        if self.silent:
            self.closed.wait(30)
            raise ConnectionError("closed")
        if self.error:
            raise self.error

    def get_final_message(self):
        return self.final

    def close(self):
        self.closed.set()


class Client:
    def __init__(self, stream):
        self.requests, self._stream = [], stream
        self.messages = SimpleNamespace(stream=self.stream)

    def stream(self, **request):
        self.requests.append(request)
        return self._stream


def pieces(text, size=40):
    return [text[start:start + size] for start in range(0, len(text), size)]


def first_look(controller, key, client):
    """The first question sent with a key: the call, the listing and the record work the same for every question."""
    data = consult.packet(controller.store)
    return consult.Consultation(consult.question(data), key, [item["smiles"] for item in data["listed"]], client=client,
                                labels={item["label"]: item["id"] for item in data["listed"]}, runs=data["lcms"])


# ---- what is sent ----------------------------------------------------------------------------------------------


def test_typed_masses_are_sent_and_a_run_replaces_them_with_its_peaks(example):
    example.put("settings", {"id": "project-policy", "observed_mz": [273.1, 295.1], "ms_polarity": "+"})
    text = consult.question(consult.packet(example))
    assert "MASSES THE CHEMIST TYPED (positive mode, read to 0.3 Da)\nm/z 273.1, m/z 295.1" in text
    example.put("settings", {"id": "project-policy", "observed_mz": [273.1], "lcms_trace": "UV 254 nm", "lcms_peaks": [
        {"retention_time_min": 1.02, "area_fraction": .75, "uv": {}, "zone": None,
         "ions": [{"mz": 273.1, "relative_intensity": 100., "polarity": "+"}]}]})
    text = consult.question(consult.packet(example))
    assert "MASSES THE CHEMIST TYPED" not in text
    assert "LC-MS RUN, timepoint T1 (Crude): retention time" in text
    assert "1.02 min · 75% of the UV 254 nm peak area · m/z 273.1+ → fits C1 ([M+H]+); C2 ([M+H]+)" in text
    example.put("tube", {"sample_id": "after", "name": "After the column", "role": "after workup"})
    example.put("lcms-run", {"sample_id": "after", "lcms_source": "PURE-01.D", "lcms_trace": "UV 254 nm", "ms_polarity": "-",
                             "lcms_peaks": [{"retention_time_min": 2.4, "area_fraction": 1., "uv": {}, "zone": None,
                                             "ions": [{"mz": 147., "relative_intensity": 100., "polarity": "-"}]}]})
    text = consult.question(consult.packet(example))
    assert "LC-MS RUN, timepoint T2 (After workup): retention time" in text and "2.40 min · 100% of the UV 254 nm peak area · m/z 147-" in text
    assert "PURE-01" not in text and "After the column" not in text


def test_the_chemists_notes_go_with_the_scheme(example):
    """The notes in the Reaction scheme panel are sent to the LLM with the scheme."""
    assert "notes on the reaction" not in consult.question(consult.packet(example))
    example.put("settings", {"id": "project-policy", "notes": "  Turned brown after 1 h; gas evolved. "})
    assert "The chemist's notes on the reaction: Turned brown after 1 h; gas evolved.\n" in consult.question(consult.packet(example))


def test_an_lc_peak_with_no_ion_and_no_uv_peak_is_not_given(example):
    # on real runs 30 to 47 % of a question was lines that read "no UV peak · no ion above background"
    example.put("settings", {"id": "project-policy", "lcms_trace": "UV 254 nm", "lcms_peaks": [
        {"retention_time_min": .42, "area_fraction": None, "uv": None, "zone": None, "ions": []},
        {"retention_time_min": .60, "area_fraction": None, "uv": None, "zone": "wash", "ions": []},
        {"retention_time_min": 3.83, "area_fraction": .84, "uv": {}, "zone": None, "ions": []},
        {"retention_time_min": 1.02, "area_fraction": None, "uv": None, "zone": None,
         "ions": [{"mz": 163.1, "relative_intensity": 100., "polarity": "+"}]}]})
    text = consult.question(consult.packet(example))
    assert "0.42 min" not in text and "0.60 min" not in text
    assert "3.83 min · 84% of the UV 254 nm peak area · no ion above background" in text   # a UV peak that does not ionize stays
    assert "1.02 min · no UV peak · m/z 163.1+" in text


def test_conditions_kept_by_a_batch_are_said_first_and_their_elements_are_allowed(reaction):
    reaction.put("reaction", dict(reaction.list("reaction")[-1], conditions=""))
    reaction.put("analysis", {"id": "batch", "conditions": "Ir(ppy)2(dtbbpy)PF6 (1 mol%), blue LED, NaOAc, 25 C"})
    data = consult.packet(reaction)
    text = consult.question(data)
    assert "Conditions: Ir(ppy)2(dtbbpy)PF6 (1 mol%), blue LED, NaOAc, 25 C" in text
    assert "only these elements: C, H, F, Ir, N, Na, O, P, S." in text.split("REACTION")[0]
    assert ("The reaction ran under these conditions, as the chemist wrote them: Ir(ppy)2(dtbbpy)PF6 (1 mol%), blue LED, NaOAc, "
            "25 C. A species named there") in text.split("REACTION")[0]
    assert "The reaction ran under these conditions" in consult.digest(reaction)
    assert consult.new_elements(reaction, "CC[Ir]") == []   # a catalyst the conditions name is no new element


def test_an_lc_component_is_said_with_its_mass_the_ions_that_agree_and_its_isotopes():
    component = {"retention_time_min": 4.75, "uv": {"share": .3, "lambda_max_nm": 262.}, "neutral_mass": 768.3, "ionizes": True,
                 "mass_from": [{"mz": 769.3, "ion": "[M+H]+", "snr": 1151.}], "isotopes": {"pattern": "Ir", "note": "767.3 at 0.73"},
                 "fragments": [{"mz": 479.1, "loss": 290.2, "loss_formula": None}], "saturated": False}
    assert consult._component_line(component, ["C", "H", "N", "O", "Ir"], .3) == (
        "4.75 min · 30% of the UV area (maximum 262 nm) · neutral mass 768.3 from 1 ion that agree: [M+H]+ 769.3 (S/N 1151) · "
        "isotope pattern: Ir (767.3 at 0.73) · fragments 479.1 (loss of 290.2)")
    assert consult._component_line({"retention_time_min": 3.83, "uv": {"share": .84, "lambda_max_nm": None}, "ionizes": False}, [], .3) == (
        "3.83 min · 84% of the UV area · does not ionize (no ion at S/N 25 under the UV peak)")
    assert consult._listed_mass({"neutral_mass": 104.06}, [{"label": "C1", "smiles": "C=Cc1ccccc1"}]) == "C1"


def test_the_elements_conditions_name_are_read_by_name_or_formula_and_not_from_words():
    assert consult.conditions_elements("iridium photocatalyst, K2CO3, PPh3 in DMF under N2") == {"Ir", "K", "C", "O", "P", "N"}
    assert consult.conditions_elements("blue LED, 298 K, I think, 16 h, lead time") == set()


def test_carbon_two_dimensional_and_fluorine_spectra_each_give_their_table(tmp_path):
    with Store(tmp_path / "all.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure("CC(C)Cl", "Isopropyl chloride")
        c = np.linspace(220, 0, 22001)
        controller.add_experiment({"kind": "13C", "name": "carbon", "solvent": "CDCl3",
                                   "axes": [{"isotope": "13C", "values": c, "reference_convention": "TMS"}],
                                   "data": sum(height * np.exp(-((c - ppm) / .05) ** 2) for ppm, height in ((27.3, 1.), (53.9, .5)))})
        h, carbon = np.linspace(6, 0, 601), np.linspace(100, 0, 501)
        hx, cy = np.meshgrid(h, carbon)
        controller.add_experiment({"kind": "HSQC", "name": "map", "solvent": "CDCl3",
                                   "axes": [{"isotope": "1H", "values": h, "reference_convention": "TMS"},
                                            {"isotope": "13C", "values": carbon, "reference_convention": "TMS"}],
                                   "data": sum(sign * np.exp(-((hx - a) / .02) ** 2 - ((cy - b) / .4) ** 2)
                                               for a, b, sign in ((1.52, 27.2, 1.), (4.12, 54., 1.), (3.40, 45., -1.)))})
        hy, hz = np.meshgrid(h, h)
        controller.add_experiment({"kind": "COSY", "name": "cosy", "solvent": "CDCl3",
                                   "axes": [{"isotope": "1H", "values": h, "reference_convention": "TMS"}] * 2,
                                   "data": sum(height * np.exp(-((hy - a) / .03) ** 2 - ((hz - b) / .03) ** 2)
                                               for a, b, height in ((1.52, 1.52, 1.), (4.12, 4.12, 1.), (4.12, 1.52, .3), (1.52, 4.12, .3)))})
        f = np.linspace(-50, -130, 32001)
        rng = np.random.default_rng(0)
        controller.add_experiment({"kind": "19F", "name": "fluorine", "solvent": "CDCl3", "sample_id": "t0",
                                   "axes": [{"isotope": "19F", "values": f, "frequency_mhz": 470.6, "reference_convention": "CFCl3"}],
                                   "data": sum(height / (1 + ((f - ppm) / .004) ** 2) for ppm, height in ((-62.8, 3000.), (-105., 1000.)))
                                   + rng.normal(0, 1., len(f))}, allow_related=True)
        store.put("tube", {"sample_id": "t0", "name": "Aniline alone", "role": "starting material"})
        data = consult.packet(store)
        text = consult.question(data)
    assert "a Clean reference is a pure compound's spectrum" in consult.spectra_said(data)   # the sections' method, once
    assert "SPECTRUM S1: 13C, CDCl3, timepoint T1 (Crude); peaks: shift in ppm" in text and "53.9 (50.0)" in text
    assert "SPECTRUM S2: HSQC" in text and "cross-peaks: 1H / 13C in ppm (+ or -: the sign of the peak in an edited map)" in text
    assert "4.12 / 54.0 (+)" in text and "3.40 / 45.0 (-)" in text
    assert "SPECTRUM S3: COSY" in text and "4.12 / 1.52" in text
    assert "SPECTRUM S4: 19F, 471 MHz, CDCl3, timepoint T2 (Clean reference); signals" in text
    assert "-62.80 (s, 74.7)" in text and "-105.00 (s, 25.3)" in text and "Aniline" not in text


def test_a_spectrum_whose_app_peaks_were_cleared_gives_claude_the_chemists_picks_alone(tmp_path):
    from reactionnmr.screening_workflow import PEAKS_CLEARED
    with Store(tmp_path / "picked.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure("CC(C)Cl", "Isopropyl chloride")
        c = np.linspace(220, 0, 22001)
        carbon = controller.add_experiment({"kind": "13C", "name": "carbon", "solvent": "CDCl3",
                                            "axes": [{"isotope": "13C", "values": c, "reference_convention": "TMS"}],
                                            "data": sum(height * np.exp(-((c - ppm) / .05) ** 2) for ppm, height in ((27.3, 1.), (53.9, .5)))})
        h, axis = np.linspace(6, 0, 601), np.linspace(100, 0, 501)
        hx, cy = np.meshgrid(h, axis)
        hsqc = controller.add_experiment({"kind": "HSQC", "name": "map", "solvent": "CDCl3",
                                          "axes": [{"isotope": "1H", "values": h, "reference_convention": "TMS"},
                                                   {"isotope": "13C", "values": axis, "reference_convention": "TMS"}],
                                          "data": sum(np.exp(-((hx - a) / .02) ** 2 - ((cy - b) / .4) ** 2) for a, b in ((1.52, 27.2), (4.12, 54.)))})
        store.put("picked-peak", {"id": "c1", "experiment_id": carbon["id"], "peak": {"ppm": 53.9, "ppm2": None}})
        store.put("picked-peak", {"id": "h1", "experiment_id": hsqc["id"], "peak": {"ppm": 4.12, "ppm2": 54.0}})
        for experiment in (carbon, hsqc):
            store.put(PEAKS_CLEARED, {"id": experiment["id"], "experiment_id": experiment["id"]})
        text = consult.question(consult.packet(store))
    assert text.count("ONLY THE 1 PEAK THE CHEMIST PICKED") == 2
    assert "53.9 (100.0)" in text and "27.3" not in text      # the 13C line the chemist did not pick is gone
    assert "4.12 / 54.0" in text and "1.52 / 27.2" not in text


# ---- the reply -------------------------------------------------------------------------------------------------


def test_a_focused_reply_cut_inside_its_experiments_keeps_its_findings_and_signals():
    # a real second look was cut at its time limit inside "experiments"; its findings and all its signals had arrived
    whole = json.dumps({"scheme_differs": "", "findings": "Mainly the solvent and the double adduct.", "signals": [
        {"signal": "Q1", "group": "G1", "likely": "the double adduct's [M+H]+", "listed": ["C2"], "confirm_by": "spike", "structures": []},
        {"signal": "Q2", "group": "G2", "likely": "a benzamide \"ring\"", "listed": [], "confirm_by": "HMBC",
         "structures": [{"smiles": "NC(=O)c1ccccc1", "name": "Benzamide", "explains": "Q2"}]}],
        "experiments": [{"experiment": "HMBC", "setting": "7.80 / 168", "settles": ["C2"], "shows": {"C2": "a C=O cross-peak"}},
                        {"experiment": "LC-MS", "setting": "extract m/z 122.06", "settles": ["C2"], "shows": {"C2": "a peak"}}]})
    cut = whole[:whole.index("extract m/z") + 5]
    found = consult.read_signals(cut, ["Q1", "Q2"], labels=["C2"])
    assert found["findings"] == "Mainly the solvent and the double adduct."
    assert [item["likely"] for item in found["signals"]] == ["the double adduct's [M+H]+", 'a benzamide "ring"']
    assert [item["experiment"] for item in found["experiments"]] == ["HMBC"] and found["signals"][1]["smiles"] == ["NC(=O)c1ccccc1"]
    assert consult.pasted_signals(cut, [{}, {}], labels={"C2": "id"})["signals"][1]["confirm_by"] == "HMBC"
    assert consult._closed(whole) == "" and consult._closed("no JSON at all") == ""


def test_a_characterized_contaminant_is_listed_saying_where_it_comes_from_and_an_uncharacterized_one_is_a_note(example):
    # a characterized contaminant with a measurable amount is listed as a compound, and its explanation says which
    # source of contamination it comes from
    text = json.dumps({"scheme_differs": "", "structures": [
        {"smiles": "CCCCCCCCC=CCCCCCCCC(N)=O", "name": "Oleamide", "explains": "m/z 282.3 at 5.5 min", "forms_by": "comes from plasticware (slip agent)"},
        {"smiles": "C[Si](C)(C)O[Si](C)(C)C", "name": "Silicone grease", "explains": "1H 0.07 s", "forms_by": "comes from vacuum grease"},
        {"smiles": "C[N+](C)(C)C.CC(=O)[O-]", "name": "tetramethylammonium acetate", "explains": "m/z 74", "forms_by": "the base"},
        {"smiles": "NC(=O)c1ccccc1", "name": "Benzamide", "explains": "m/z 122.1", "forms_by": "hydrolysis"}]})
    for found in (consult.read(text), consult.pasted(text)):
        assert [(item["name"], item["impurity"]) for item in found["structures"]] == [("Silicone grease", True), ("Benzamide", False)]
        assert [(note["kind"], note["name"]) for note in found["notes"]] == [("background", "Oleamide"), ("reagent", "tetramethylammonium acetate")]
    assert consult.summary(consult.read(text)) == ("2 structures suggested. Named as background, not listed: Oleamide. "
                                                   "Written as a salt or complex, not listed: tetramethylammonium acetate.")
    # the card of an impurity says where it comes from
    session = Session(example)
    consult.suggest(session, dict(consult.pasted(text), look=1), "question", weighed={"kept": consult.read(text)["structures"],
                                                                                    "dropped": [], "checked": False, "why": ""})
    assert sorted(session.notes.values()) == [("suggested by the consultation", "comes from vacuum grease"),
                                              ("suggested by the consultation", "m/z 122.1")]
    assert '"comes from ..." (for example "comes from plasticware (slip agent)"' in consult.question(consult.packet(example))


def test_no_more_than_the_asked_number_are_kept_and_an_empty_or_unreadable_reply_says_which():
    many = '{"structures": [' + ", ".join('{"smiles": "%s", "name": "n", "explains": "e"}' % ("C" * n) for n in range(1, 31)) + "]}"
    found = consult.read(many)
    assert len(found["structures"]) == consult.MOST and {item["why"] for item in found["rejected"]} == {"more than 25 structures"}
    assert consult.pasted('{"structures": []}')["message"] == "The reply suggested no further structures."
    assert consult.pasted("I cannot help with that.")["message"] == "No structure could be read from the reply."
    assert consult.read('{"structures": [{"smiles": "C/C=C\\n1cccc1", "name": "pyrrole"}]}')["structures"][0]["smiles"] == "C/C=C\\n1cccc1"


# A made-up run of a Wittig reaction: methyl cinnamate (C2, [M+H]+ 163.08) at 1.02 min, cinnamic acid ([M+H]+ 149.06,
# [M+Na]+ 171.04) at 1.55 min, and the injection at 0.30 min.
RUN_PEAKS = [{"retention_time_min": .3, "area_fraction": None, "uv": {}, "zone": "injection", "ions": [{"mz": 149.1, "relative_intensity": 1., "polarity": "+"}]},
             {"retention_time_min": 1.0213, "area_fraction": .6, "uv": {}, "zone": None, "ions": [{"mz": 163.1, "relative_intensity": 1., "polarity": "+"}]},
             {"retention_time_min": 1.5487, "area_fraction": .4, "uv": {}, "zone": None,
              "ions": [{"mz": 149.1, "relative_intensity": 1., "polarity": "+"}, {"mz": 171.0, "relative_intensity": .3, "polarity": "+"}]}]
ACID = "O=C(O)/C=C/c1ccccc1"


def test_a_claimed_lc_peak_is_kept_only_when_the_run_bears_it_out(example):
    example.put("settings", {"id": "project-policy", "lcms_trace": "UV 254 nm", "lcms_peaks": RUN_PEAKS})
    runs = consult.packet(example)["lcms"]

    def claim(**given):
        found, why = consult._lc_claim(given, ACID, runs)
        return found or why

    assert claim(timepoint="T1", retention_time=1.55, mz=149.1, adduct="[M+H]+", why="the acid's own ion") == {
        "sample_id": runs[0]["sample_id"], "timepoint": "T1", "retention_time_min": 1.5487, "mz": 149.1, "adduct": "[M+H]+",
        "polarity": "+", "why": "the acid's own ion"}
    assert claim(retention_time="1.55 min", mz="171.0", adduct="M+Na")["adduct"] == "[M+Na]+"   # as a chat reply may write them
    assert claim(timepoint="T1", retention_time=2.0, mz=149.1, adduct="[M+H]+") == "no peak at 2.00 min in T1"
    assert claim(timepoint="T5", retention_time=1.55, mz=149.1, adduct="[M+H]+") == "no LC-MS run at timepoint T5"
    assert claim(retention_time=1.55, mz=150.1, adduct="[M+H]+") == "the peak at 1.55 min has no ion at m/z 150.1"
    assert claim(retention_time=1.55, mz=149.1, adduct="[M+Na]+") == "[M+Na]+ of this structure is m/z 171.0, not 149.1"
    assert claim(retention_time=1.55, mz=149.1, adduct="[M+Li]+") == "[M+Li]+ is not an ion this structure gives"
    assert claim(retention_time=1.55, mz=149.1, adduct="[M-H]-") == "[M-H]- of this structure is m/z 147.0, not 149.1"   # a positive ion
    assert claim(retention_time=.3, mz=149.1, adduct="[M+H]+") == "the peak at 0.30 min is in the injection zone, where no mass is matched"
    assert claim(retention_time=1.55) == "no retention time or m/z given"


def test_a_pasted_reply_s_lc_peaks_are_kept_with_the_structure_and_the_failed_ones_say_why(example):
    example.put("settings", {"id": "project-policy", "lcms_trace": "UV 254 nm", "lcms_peaks": RUN_PEAKS})
    data = consult.packet(example)
    text = json.dumps({"scheme_differs": "", "structures": [
        {"smiles": ACID, "name": "Cinnamic acid", "explains": "m/z 149.1", "forms_by": "ester hydrolysis", "confirm_by": "13C 172",
         "lc_peaks": [{"timepoint": "T1", "retention_time": 1.55, "mz": 149.1, "adduct": "[M+H]+", "why": "its own ion"},
                      {"timepoint": "T1", "retention_time": 1.55, "mz": 171.0, "adduct": "[M+Na]+", "why": "its sodium adduct"},
                      {"timepoint": "T1", "retention_time": 3.1, "mz": 149.1, "adduct": "[M+H]+", "why": "a second form"}]}]})
    outcome = consult.pasted(text, [item["smiles"] for item in data["listed"]], {}, 1, data["lcms"])
    acid, = outcome["structures"]
    assert [(claim["retention_time_min"], claim["mz"], claim["adduct"]) for claim in acid["lc_peaks"]] == [(1.5487, 149.1, "[M+H]+"), (1.5487, 171.0, "[M+Na]+")]
    assert outcome["lc_dropped"] == [{"structure": "Cinnamic acid", "why": "no peak at 3.10 min in T1",
                                      "claim": "timepoint T1, retention_time 3.1, mz 149.1, adduct [M+H]+"}]
    assert outcome["message"] == ("1 structure suggested. 2 LC-MS peaks assigned to them. 1 LC-MS peak was not assigned, as the run "
                                  "does not bear it out (no peak at 3.10 min in T1).")
    added = consult.suggest(Session(example), outcome, "question")
    record, = example.list("consultation")
    assert record["lc_dropped"] == outcome["lc_dropped"]   # kept with the reply: a reopened experiment shows them without a call
    said = consult.said(example)[added[0]]
    assert said["lc_peaks"] == acid["lc_peaks"] and said["lc_text"] == "1.55 min (T1), m/z 149.1 as [M+H]+; 1.55 min (T1), m/z 171.0 as [M+Na]+"
    assert consult.pasted(text, [], {}, 1)["lc_dropped"][0]["why"] == "no LC-MS run with peaks was sent"


# ---- the call --------------------------------------------------------------------------------------------------

def test_one_streamed_request_goes_to_fable_and_its_answer_comes_back_with_seconds_and_tokens(example):
    client = Client(Stream(pieces(reply("reply_api.txt"))))
    handle = first_look(AnalysisController(example), key="not-a-key", client=client)
    outcome = handle.result()
    request, = client.requests
    assert request["model"] == "claude-fable-5-2" and request["output_config"] == {"effort": consult.EFFORT}
    assert request["messages"] == [{"role": "user", "content": handle.question}] and "SPECTRUM S1" in handle.question
    assert not {"temperature", "thinking", "system"} & set(request) and "not-a-key" not in str(request)
    assert outcome["status"] == "answered" and len(outcome["structures"]) == 4
    assert outcome["message"].startswith("The LLM answered in 0 s. 4 structures suggested.")
    assert (outcome["input_tokens"], outcome["output_tokens"], outcome["request_id"]) == (1200, 3400, "req_test")
    assert 0 <= outcome["first_seconds"] <= outcome["seconds"] < 5 and handle.result() is outcome


def test_a_reply_cut_off_at_the_length_limit_keeps_what_was_complete():
    outcome = consult.ask("question", "key", client=Client(Stream(pieces(reply("reply_cut_off.txt")), stop_reason="max_tokens")))
    assert outcome["status"] == "cut off" and len(outcome["structures"]) == 2
    assert outcome["message"] == "The reply was cut off at its length limit. 2 structures suggested."


def test_the_time_limit_stops_a_slow_consultation_and_closes_the_request():
    stream = Stream(pieces(reply("reply_cut_off.txt")), silent=True)
    outcome = consult.ask("question", "key", time_limit=.3, client=Client(stream))
    assert outcome["status"] == "timed out" and stream.closed.is_set() and .3 <= outcome["seconds"] < 3
    assert outcome["message"] == "The consultation was stopped at its time limit of 0 s. 2 structures suggested."


def test_cancel_returns_at_once_and_uses_nothing():
    stream = Stream(pieces(reply("reply_api.txt")), silent=True)
    handle = consult.Consultation("question", "key", client=Client(stream))
    handle.cancel()
    outcome = handle.result()
    assert outcome["status"] == "cancelled" and outcome["structures"] == [] and stream.closed.is_set()
    flag = threading.Event()
    other = consult.Consultation("question", "key", client=Client(Stream([], silent=True)))
    threading.Timer(.2, flag.set).start()
    assert other.result(flag.is_set)["message"] == "The consultation was cancelled."


def events(text, stop_reason="end_turn", stop_details=None):
    """A Messages API event stream as the server sends it: a thinking block with no text, then the reply in pieces."""
    def event(kind, **body):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **body})}\n\n"

    sent = [event("message_start", message={"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-fable-5-2",
                                            "content": [], "stop_reason": None, "stop_sequence": None,
                                            "usage": {"input_tokens": 1180, "output_tokens": 1}}),
            event("content_block_start", index=0, content_block={"type": "thinking", "thinking": "", "signature": ""}),
            event("content_block_delta", index=0, delta={"type": "signature_delta", "signature": "c2ln"}),
            event("content_block_stop", index=0),
            event("content_block_start", index=1, content_block={"type": "text", "text": ""})]
    sent += [event("content_block_delta", index=1, delta={"type": "text_delta", "text": piece}) for piece in pieces(text, 60)]
    sent += [event("content_block_stop", index=1),
             event("message_delta", delta={"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
                   usage={"output_tokens": 2900}),
             event("message_stop")]
    return "".join(sent).encode()


def sdk_client(handler):
    """The real SDK client on a transport that answers from this file instead of the network."""
    import anthropic
    import httpx2
    return anthropic.Anthropic(api_key="sk-ant-api03-test", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))


def test_the_sdk_sends_the_request_as_documented_and_its_event_stream_is_read():
    import httpx2
    seen = []

    def answer(request):
        seen.append(request)
        return httpx2.Response(200, headers={"content-type": "text/event-stream", "request-id": "req_stream"},
                               content=events(reply("reply_api.txt")))

    outcome = consult.ask("the question", "unused", client=sdk_client(answer))
    request, = seen
    body = json.loads(request.content)
    assert request.url == "https://api.anthropic.com/v1/messages" and request.headers["authorization"] == "Bearer sk-ant-api03-test"
    assert body == {"model": "claude-fable-5-2", "max_tokens": consult.MAX_TOKENS, "stream": True,
                    "output_config": {"effort": consult.EFFORT}, "messages": [{"role": "user", "content": "the question"}]}
    assert outcome["status"] == "answered" and [item["name"] for item in outcome["structures"]][:2] == ["(E)-Cinnamic acid", "Benzoic acid"]
    assert (outcome["input_tokens"], outcome["output_tokens"], outcome["model"]) == (1180, 2900, "claude-fable-5-2")
    assert outcome["request_id"] == "req_stream"

    declined = consult.ask("q", "unused", client=sdk_client(lambda request: httpx2.Response(
        200, headers={"content-type": "text/event-stream"},
        content=events("", "refusal", {"type": "refusal", "category": "reasoning_extraction", "explanation": None}))))
    assert declined["status"] == "declined" and "(its safeguards named: reasoning_extraction)" in declined["message"]


def test_the_sdk_s_own_errors_become_the_plain_sentences():
    import httpx2

    def error(status, kind, message):
        return lambda request: httpx2.Response(status, json={"type": "error", "error": {"type": kind, "message": message}})

    after = " The analysis continues without it."
    assert consult.ask("q", "unused", client=sdk_client(error(401, "authentication_error", "invalid x-api-key")))["message"] == \
        "Anthropic did not accept the API key (it may be mistyped, disabled or expired)." + after
    assert consult.ask("q", "unused", client=sdk_client(error(400, "invalid_request_error", (
        "This API key is not scoped to a workspace, so this request must include the anthropic-workspace-id header with the ID "
        "of the workspace to use. Add the header, or use an API key that is scoped to a workspace."))))["message"] == \
        "This API key is not tied to a workspace; create a key with a workspace selected." + after
    assert consult.ask("q", "unused", client=sdk_client(error(400, "invalid_request_error", (
        "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."
    ))))["message"] == "The Anthropic account of this key has no API credits left." + after


def test_each_failure_is_one_plain_sentence_and_the_analysis_goes_on():
    import anthropic
    import httpx2

    def failed(status, message, kind):
        response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
        return consult.ask("q", "key", client=Client(Stream([], error=kind(message, response=response, body=None))))["message"]

    after = " The analysis continues without it."
    assert failed(401, "invalid x-api-key", anthropic.AuthenticationError) == \
        "Anthropic did not accept the API key (it may be mistyped, disabled or expired)." + after
    assert failed(400, "Your credit balance is too low to access the Anthropic API.", anthropic.BadRequestError) == \
        "The Anthropic account of this key has no API credits left." + after
    assert failed(400, "This API key is not scoped to a workspace, so this request must include the anthropic-workspace-id header",
                  anthropic.BadRequestError) == "This API key is not tied to a workspace; create a key with a workspace selected." + after
    assert failed(404, "model: claude-fable-5-2", anthropic.NotFoundError) == "The LLM is not available to this API key." + after
    assert failed(429, "rate limit", anthropic.RateLimitError) == "Anthropic's rate limit for this key was reached." + after
    assert failed(529, "Overloaded", anthropic.InternalServerError) == "Anthropic's service is busy or unavailable (HTTP 529)." + after
    offline = consult.ask("q", "key", client=Client(Stream([], error=anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")))))
    assert offline["status"] == "failed" and offline["message"] == "Anthropic could not be reached; check the internet connection." + after
    # A missing package is named, whichever it is: an installed kit without matplotlib once said "anthropic".
    missing = consult.ask("q", "key", client=Client(Stream([], error=ModuleNotFoundError("No module", name="matplotlib.pyplot"))))
    assert missing["message"] == "This installation lacks the matplotlib package (reinstall or update the app)." + after
    assert consult._failure(ImportError("cannot load it")) == \
        "This installation lacks a package (cannot load it); reinstall or update the app."


# ---- into the list ---------------------------------------------------------------------------------------------

class Session:
    """The part of the workbench session the consultation uses."""

    def __init__(self, store):
        self.controller, self.notes = AnalysisController(store), {}

    def add_structure(self, text, name="", origin="drawn", note=""):
        candidate = self.controller.add_structure(text, name, source=origin)
        self.notes[candidate["id"]] = (origin, note)
        return candidate["id"]

    def add_structures(self, items):
        ids = []
        for item in items:
            try:
                ids.append(self.add_structure(item["text"], item.get("name", ""), item.get("origin", "drawn"), item.get("note", "")))
            except ValueError:
                ids.append(None)
        return ids


def test_a_structure_with_a_wildcard_is_left_out_with_its_reason_and_the_others_are_listed(example, unweighed):
    """A lab tester's pasted reply held one structure with a query atom; adding it raised and every proposal was lost."""
    found = consult.pasted(reply("reply_wildcard.txt"), LISTED)
    assert [item["name"] for item in found["structures"]] == ["Benzoic acid", "Methyl acetate"]
    assert found["rejected"] == [{"text": "*c1ccc(C=O)cc1", "why": "the structure has a wildcard or R group"}]
    assert found["message"] == "2 structures suggested. 1 more was not used (the structure has a wildcard or R group)."
    assert "no *, R group, attachment point or abbreviation" in consult.question(consult.packet(example))
    session = Session(example)
    outcome = dict(found, structures=found["structures"] + [{"smiles": "*C(=O)O", "name": "Acid", "explains": "", "forms_by": "",
                                                             "confirm_by": "", "lc_peaks": []}])   # as if it had come past the reading
    added = consult.suggest(session, outcome, "question")
    assert [example.get("candidate", identifier)["smiles"] for identifier in added] == ["O=C(O)c1ccccc1", "COC(C)=O"]
    assert outcome["rejected"][-1] == {"text": "*C(=O)O", "why": "the app could not take it as a complete structure"}
    assert outcome["message"].endswith("1 more was left out, as the app could not take it as a complete structure.")
    record, = example.list("consultation")
    assert record["candidate_ids"] == added and record["message"] == outcome["message"] and len(record["by_candidate"]) == 2


# ---- the second look -------------------------------------------------------------------------------------------

def test_the_follow_up_asks_once_about_what_is_open_and_not_at_all_when_nothing_is(example, tmp_path, unweighed, no_knowns, monkeypatch):
    # distinctive signals are left open: the one look asks the digest, each signal with its number
    client = Client(Stream(pieces(reply("reply_api.txt"))))
    # the singlets and broad multiplets that only one listed compound is predicted at are given to it, not asked
    asked = len(consult.digest_parts(example)[2])
    handle = consult.follow_up(AnalysisController(example), key="key", client=client)
    outcome = handle.result()
    assert handle.look == outcome["look"] == 2 and "THE SIGNALS TO EXPLAIN\nQ1: 1H multiplet" in handle.question
    assert handle.question == consult.digest(example)   # the same text the copy-and-paste route shows
    assert outcome["message"].startswith(f"The LLM looked at {asked} signals in 1 call in 0 s. 4 structures suggested.")
    session = Session(example)
    added = consult.suggest(session, outcome, handle.question)
    assert example.list("consultation")[0]["look"] == 2 and consult.said(example)[added[0]]["look"] == 2 and len(client.requests) == 1

    # a signal the chemist assigns is no longer open: the doublet at 6.24 ppm, by its picked peak
    spectrum, data = example.list("experiment")[0]["id"], consult.packet(example)
    open_at = lambda: [round(signal["signal"]["ppm"], 2) for signal in consult.digest_parts(example)[2]]   # noqa: E731
    assert 6.24 in open_at()
    peak = next(peak for peak in data["spectra"][0]["peaks"] if abs(peak["ppm"] - 6.24) < .005)
    example.put("assignment", {"experiment_id": spectrum, "peak": {"ppm": peak["ppm"], "ppm2": None},
                               "candidate_id": data["listed"][0]["id"], "atom_ids": [0], "by": "chemist"})
    assert 6.24 not in open_at()
    # with nothing distinctive open and nothing undecided, nothing is sent (stood in for: the example keeps open
    # multiplets that hold no picked peak to assign, and its grease stays undecided)
    monkeypatch.setattr(consult, "distinctive", lambda data: [])
    monkeypatch.setattr(consult, "undecided", lambda data: [])
    quiet = Client(Stream([]))
    assert consult.follow_up(AnalysisController(example), key="key", client=quiet) is None and quiet.requests == []
    monkeypatch.undo()

    with Store(tmp_path / "bare.rnmr") as bare:   # a scheme and a compound, no spectrum: nothing is open
        controller = AnalysisController(bare)
        controller.add_structure("CCO", "Ethanol")
        nothing = Client(Stream([]))
        assert consult.follow_up(controller, key="key", client=nothing) is None and nothing.requests == []


def test_the_second_look_is_asked_when_compounds_are_undecided_although_nothing_is_open(example):
    spectrum = example.list("experiment")[0]["id"]
    data = consult.packet(example)
    for peak in data["spectra"][0]["peaks"]:   # the chemist assigns every peak that was still open
        if not peak["assigned"]:
            example.put("assignment", {"experiment_id": spectrum, "peak": {"ppm": peak["ppm"], "ppm2": None},
                                       "candidate_id": data["listed"][0]["id"], "atom_ids": [0], "by": "chemist"})
    data = consult.packet(example)
    assert consult.undecided(data)
    client = Client(Stream(pieces(reply("reply_second_look.txt"))))
    assert consult.follow_up(AnalysisController(example), key="key", client=client).result()["status"] == "answered"


# ---- experiments, a differing scheme, elements the scheme lacks ------------------------------------------------

def test_proposed_experiments_and_a_differing_starting_material_are_read_and_kept_by_compound(example, unweighed):
    session = Session(example)
    made = json.loads(reply("reply_second_look.txt"))   # the made-up reply; its methanol is listed here, so ethanol stands for it
    made["structures"][2].update(smiles="CCO", name="Ethanol")
    client = Client(Stream(pieces(json.dumps(made))))
    handle = consult.follow_up(session.controller, key="key", client=client)
    outcome = handle.result()
    assert outcome["scheme_differs"] == "the data fit a different starting material: the aldehyde carries a bromine on its ring"
    assert outcome["message"].endswith("3 structures suggested. 3 experiments proposed. It adds: the data fit a different "
                                       "starting material: the aldehyde carries a bromine on its ring.")
    only = consult.pasted('{"scheme_differs": "the reagent looks like the ethyl ester", "structures": [], "experiments": []}')
    assert only["message"] == "The reply suggested no further structures. It adds: the reagent looks like the ethyl ester."
    assert outcome["experiments"][2] == {"experiment": "HMBC", "setting": "a correlation 3.79 / 167.4", "settles": ["C2"],
                                         "shows": {"C2": "methyl H to the ester carbonyl"}}   # C9 is not a listed compound
    assert outcome["experiments"][:2] == [   # the entry that names no experiment is left out
        {"experiment": "selective 1D NOESY", "setting": "irradiate 6.44 ppm", "settles": ["C2", "C3"],
         "shows": {"C2": "enhancement of the ortho aromatic H only", "C3": "enhancement of the other vinyl H at 5.94"}},
        {"experiment": "31P", "setting": "proton-decoupled, look near 29 and 21 ppm", "settles": ["C4", "C5"],
         "shows": {"C4": "a signal near 21 ppm", "C5": "a signal near 29 ppm"}}]
    example.put("reaction", {"reactants": ["COc1ccc(C(=O)CCc2ccc(O)cc2)c(O)c1"], "reagents": [], "products": []})
    added = consult.suggest(session, outcome, handle.question)
    by_label = {item["label"]: item["id"] for item in consult.packet(example)["listed"]}
    heard = consult.advice(example)
    assert heard["scheme_differs"] == outcome["scheme_differs"] and heard["model"] == "claude-fable-5-2" and heard["why_none"] == ""
    assert heard["findings"] == outcome["findings"] and heard["findings"].startswith("The mixture is mainly methyl (E)-cinnamate")
    assert heard["findings"].count(". ") == 2 and "findings" in example.list("consultation")[0]
    assert heard["experiments"][0] == {"experiment": "selective 1D NOESY", "setting": "irradiate 6.44 ppm",
                                       "settles": [by_label["C2"], by_label["C3"]],
                                       "shows": {by_label["C2"]: "enhancement of the ortho aromatic H only",
                                                 by_label["C3"]: "enhancement of the other vinyl H at 5.94"}}
    said = consult.said(example)   # the scheme holds C, H and O: bromine is new, and the card must say so
    names = [example.get("candidate", key)["name"] for key in added]
    assert names == ["Ethanol", "4-Bromobenzaldehyde", "Silicone grease"]   # what the flask lacks comes after the rest
    assert [said[key]["new_elements"] for key in added] == [[], ["Br"], ["Si"]]
    # the same for any structure, whoever listed it; nothing is flagged when no scheme was drawn
    assert consult.new_elements(example, "ClCCl") == ["Cl"] and consult.new_elements(example, "OC(=O)c1ccccc1") == []
    example.put("reaction", {"reactants": [], "reagents": [], "products": []})
    assert consult.new_elements(example, "ClCCl") == []

    first = first_look(session.controller, key="key", client=Client(Stream(pieces(reply("reply_api.txt")))))
    consult.suggest(session, first.result(), first.question)   # the next analysis begins: the earlier advice is not carried over
    assert consult.advice(example) == {"scheme_differs": "", "findings": "", "experiments": [], "model": None, "at": None, "why_none": (
        "The consultation's second look, which proposes the experiments, has not been made for this analysis.")}


def test_why_there_are_no_experiments_is_said_from_the_records(example):
    session = Session(example)
    declined = consult.follow_up(session.controller, key="key", client=Client(Stream([], stop_reason="refusal"))).result()
    consult.suggest(session, declined)
    assert consult.advice(example)["why_none"] == ("No experiments: The LLM declined this consultation. The question is not "
                                                   "sent again in other words; the analysis continues without it.")
    none = consult.follow_up(session.controller, key="key", client=Client(Stream(
        ['{"scheme_differs": "", "structures": [], "experiments": []}']))).result()
    consult.suggest(session, none)
    assert consult.advice(example)["why_none"] == "The consultation proposed no experiment."


# ---- how one structure forms -----------------------------------------------------------------------------------


def test_a_proposed_structure_that_is_not_listed_yet_can_be_asked_about_by_its_smiles(example):
    controller = AnalysisController(example)
    text = consult.explain_question(example, "suggestion-7", "OC(=O)c1ccccc1")
    assert text.endswith("THE COMPOUND TO ACCOUNT FOR: O=C(O)c1ccccc1 (proposed; not among the listed compounds)")
    assert "One compound, named at the end, was proposed as present." in text
    handle = consult.explain(controller, "suggestion-7", key="key", client=Client(Stream(pieces(reply("reply_formation.txt")))),
                             smiles="OC(=O)c1ccccc1")
    consult.keep_formation(controller, handle.result(), handle.question)
    kept = consult.formations(example)["suggestion-7"]
    assert kept["smiles"] == "O=C(O)c1ccccc1" and len(kept["steps"]) == 3   # found again by structure once it is kept under a new id
    with pytest.raises(ValueError, match="Only a listed structure"):
        consult.explain_question(example, "suggestion-8")


def test_a_declined_or_empty_account_says_so_and_is_kept_as_such(example):
    oxide = consult.packet(example)["listed"][4]["id"]
    controller = AnalysisController(example)
    declined = consult.explain(controller, oxide, key="key", client=Client(Stream([], stop_reason="refusal", category="reasoning_extraction"))).result()
    assert declined["status"] == "declined" and declined["formation"]["steps"] == []
    assert declined["message"] == ("The LLM declined this consultation (its safeguards named: reasoning_extraction). "
                                   "The question is not sent again in other words.")
    consult.keep_formation(controller, declined)
    assert consult.formations(example)[oxide]["status"] == "declined"
    nothing = consult.explain(controller, oxide, key="key", client=Client(Stream(['{"formation": {"from": [], "steps": [], "supports": [], "refutes": []}}']))).result()
    assert nothing["message"] == "The LLM answered in 0 s. It gave no way for this structure to form."
    pasted = consult.pasted_formation("Sure. " + reply("reply_formation.txt"), oxide)
    assert pasted["formation"]["from"] == ["C4", "C1", "water"] and pasted["message"] == "" and pasted["model"] is None
    assert consult.pasted_formation("I do not know.", oxide)["message"] == "No way for this structure to form could be read from the reply."


def test_a_window_can_ask_without_waiting_whether_the_answer_is_there():
    stream = Stream(pieces(reply("reply_api.txt")), silent=True)
    handle = consult.Consultation("question", "key", client=Client(stream), time_limit=.3)
    assert not handle.ready()
    deadline = __import__("time").monotonic() + 5
    while not handle.ready() and __import__("time").monotonic() < deadline:
        __import__("time").sleep(.02)
    assert handle.ready() and handle.result()["status"] == "timed out"


# ---- what it costs ---------------------------------------------------------------------------------------------


def test_an_explanation_and_a_call_without_counts_are_kept_apart(example):
    controller = AnalysisController(example)
    oxide = consult.packet(example)["listed"][4]["id"]
    handle = consult.explain(controller, oxide, key="key", client=Client(Stream(pieces(reply("reply_formation.txt")))))
    consult.keep_formation(controller, handle.result(), handle.question)
    stopped = consult.Consultation("question", "key", client=Client(Stream([], silent=True)), time_limit=.2)
    stopped._request_id = "req_stopped"   # it was sent, but no usage came back
    session = Session(example)
    consult.suggest(session, stopped.result(), "question")
    spent = consult.spent()
    assert spent["calls"] == 2 and spent["unknown"] == 1 and spent["by_kind"]["explanation"]["calls"] == 1
    assert spent["words"] == "This month: 2 calls, $0.15 (1 without a known cost)"


def test_the_monthly_total_reads_this_computer_s_ledger_by_month(tmp_path):
    lines = [{"month": "2025-10", "kind": "first look", "dollars": .05}, {"month": "2025-11", "kind": "second look", "dollars": .11},
             {"month": "2025-11", "kind": "first look", "dollars": .04}, "not json"]
    consult.ledger().write_text("\n".join(__import__("json").dumps(line) if isinstance(line, dict) else line for line in lines),
                                encoding="utf-8")
    november = consult.spent("2025-11")   # a month long past: not "this month"
    assert november["calls"] == 2 and november["dollars"] == pytest.approx(.15) and november["words"] == "2025-11: 2 calls, $0.15"
    assert november["by_kind"]["second look"] == {"calls": 1, "dollars": pytest.approx(.11)}
    assert consult.money(.04) == "4 cents" and consult.money(1.123) == "$1.12" and consult.money(.009) == "1 cent"
    assert consult.money_range(.042, .081) == "about 4–8 cents" and consult.money_range(.95, 1.4) == "about $0.95–1.40"


def test_an_estimate_is_made_from_the_question_s_length_and_the_replies_recorded_so_far(example):
    text = consult.question(consult.packet(example))
    first = consult.estimate(text)
    low_in, high_in = round(len(text) / 1.95), round(len(text) / 1.75)
    assert first["input_tokens"] == (low_in, high_in) and first["output_tokens"] == (686, 2600)   # as measured, the top scaled to 25 structures
    assert first["low"] == pytest.approx(consult.price(low_in, 686)) and first["words"].startswith("about ")
    assert "counted from the question's length" in first["basis"] and "(checked 2026-11-23)" in first["basis"]
    assert "a guess" in consult.estimate(text, "explanation")["basis"]
    for tokens_out in (900, 1300, 2000):   # replies recorded on this computer replace the measured defaults
        consult._record_cost({"request_id": "r", "input_tokens": 1500, "output_tokens": tokens_out}, "x" * 2800)
    later = consult.estimate(text)
    assert later["output_tokens"] == (900, 2000) and "3 earlier first looks on this computer" in later["basis"]
    assert later["input_tokens"] == (round(len(text) / (2800 / 1500 * 1.03)), round(len(text) / (2800 / 1500 * .97)))


def test_the_2d_maps_are_picked_once_in_a_process_of_their_own_with_the_same_peaks(tmp_path, monkeypatch):
    """Picking a chemist's HSQC, HMBC and COSY took 29 s in the window's process, up to three times an analysis, and
    the window stalled meanwhile; now a process of its own picks each map once. A process with no window (the
    analysis's own, which scanned the maps already) picks them itself, with the same peaks."""
    import subprocess
    runs, real = [], subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda command, **options: runs.append(command) or real(command, **options))
    monkeypatch.setattr(consult, "_MAPS", {})
    monkeypatch.setattr(consult, "_window_process", lambda: True)
    folder = unpack_example(tmp_path / "tarragon.rnmr", "tarragon")
    with Store(folder) as store:
        first, again = consult.packet(store), consult.packet(store)
    assert len(runs) == 1 and runs[0][1:4] == ["-m", "reactionnmr.consult", "maps"]       # once, for every map
    maps = [spectrum for spectrum in first["spectra"] if len(spectrum["isotopes"]) == 2]
    assert len(maps) >= 2 and all(spectrum["peaks"] for spectrum in maps) and again["spectra"] == first["spectra"]
    monkeypatch.setattr(consult, "_MAPS", {})
    monkeypatch.setattr(consult, "_window_process", lambda: False)   # the analysis's own process: no second process
    with Store(folder) as store:
        assert consult.packet(store)["spectra"] == first["spectra"]
    assert len(runs) == 1
    monkeypatch.setattr(consult, "_MAPS", {})
    monkeypatch.setattr(consult, "_pick_maps", lambda store, settings: None)                # picked here, as before
    with Store(folder) as store:
        assert consult.packet(store)["spectra"] == first["spectra"]


# ---- asking about signals the chemist chose --------------------------------------------------------------------

def _chosen(store):
    spectrum = consult.packet(store)["spectra"][0]["experiment_id"]
    return spectrum, [{"experiment_id": spectrum, "signal": {"ppm": 7.77, "ppm2": None}},
                      {"experiment_id": spectrum, "signal": {"ppm": 6.82, "ppm2": None, "range": [6.86, 6.78]}}]


def test_a_question_about_signals_gives_each_its_peaks_assignment_integral_and_neighbours_after_the_whole_packet(example):
    spectrum, chosen = _chosen(example)
    example.put("nmr-integration", {"id": spectrum, "experiment_id": spectrum, "value": {   # as the viewer keeps them
        "regions": [{"low": 3.72, "high": 3.77}, {"low": 7.74, "high": 7.80}], "reference": 0, "value": 3.}})
    chosen.append({"experiment_id": spectrum, "signal": {"ppm": 1.29, "ppm2": None}})
    text, data = consult.signals_question(example, chosen, "  is this   a vinyl? ")
    before, after = text.split("\nTHE SIGNALS ASKED ABOUT\n")
    about = "spectrum S1 (1H, 400 MHz, methanol, timepoint T1 (Crude)), at "
    assert after.splitlines() == [
        f"Q1: {about}7.770 ppm: picked there: 7.781 (1.6); 7.759 (1.6); assigned to no listed compound; the chemist's integral there: "
        "0.39 H; S2 HSQC: carbons 132.6 (S/N 80); S3 HMBC: carbons 164.7 (S/N 42), 166.2 (S/N 25), 204.3 (S/N 21)",
        f"Q2: {about}6.820 ppm: the chemist selected 6.780 to 6.860 ppm; picked there: 6.828 (11.3); 6.807 (9.2); assigned to C2; "
        "unassigned nearby: 6.946 (0.1); 6.967 (0.1); 7.046 (2.7); S2 HSQC: carbons 114.0 (S/N 437), 129.6 (S/N 38); S3 HMBC: carbons "
        "133.0 (S/N 187), 113.4 (S/N 72), 157.9 (S/N 57); at 128.6 it cannot tell, as a strong signal's t1-noise ridge runs there",
        f"Q3: {about}1.290 ppm: picked there: 1.285 (8.1); assigned to no listed compound; unassigned nearby: 1.196 (0.2); 1.178 (0.3); "
        "1.160 (0.2); 1.145 (0.2); 1.114 (0.2); 1.470 (0.2); S2 HSQC: carbons 30.0 (S/N 270), 32.3 (S/N 11); S3 HMBC: carbons 29.4 (S/N 26)",
        "", "THE CHEMIST ASKS", "is this a vinyl?"]
    assert "REACTION" in before and "6.828 (11.3) -> C2" in before   # the whole packet comes first
    assert '"answer": "..."' in before and "at most 2, none you would rate a poor or rough fit" in before and consult.ANSWERS_ONLY in before
    plain, _ = consult.signals_question(example, chosen[:1])
    assert '"answer"' not in plain and "THE CHEMIST ASKS" not in plain


def test_a_chosen_cross_peak_or_lc_peak_is_found_where_the_question_gives_it():
    hsqc = {"ppm": 4.11, "ppm2": 60.5}
    assert consult._reaches(hsqc, {"ppm": 4.12, "ppm2": 60.3}, ["1H", "13C"])
    assert not consult._reaches(hsqc, {"ppm": 4.12, "ppm2": 62.0}, ["1H", "13C"])
    assert consult._reaches({"ppm": 7.2, "ppm2": 4.1}, {"ppm": 4.1, "ppm2": 7.2}, ["1H", "1H"])   # a COSY cross-peak either way round
    store = SimpleNamespace(list=lambda kind, **filters: [{"id": "lc", "sample_id": "s1", "kind": "LC-MS"}])
    data = {"spectra": [], "lcms": [{"timepoint": "T1 (reaction)", "sample_id": "s1",
                                     "peaks": [{"retention_time_min": 1.02}, {"retention_time_min": 2.40}],
                                     "lines": ["1.02 min · 41% of the UV peak area · m/z 163.1 → fits C2 ([M+H]+)", "2.40 min · m/z 301.1"]}]}
    chosen = [{"experiment_id": "lc", "signal": {"minutes": 2.38, "mz": 301.1}}, {"experiment_id": "lc", "signal": {"minutes": 3.5}}]
    assert consult.signal_lines(store, data, chosen) == [
        "Q1: LC-MS run, timepoint T1 (reaction), the peak the chemist chose at 2.38 min, ion m/z 301.1: 2.40 min · m/z 301.1",
        "Q2: LC-MS run, timepoint T1 (reaction), at 3.50 min: no listed peak there"]
    assert consult.signal_name(store, "lc", chosen[0]["signal"]) == "LC-MS 2.38 min, m/z 301.1"


def test_a_question_about_signals_is_sent_once_and_kept_with_the_experiment_and_its_cost(example):
    controller = AnalysisController(example)
    _, chosen = _chosen(example)
    client = Client(Stream(pieces(reply("reply_signals.txt"))))
    handle = consult.ask_signals(controller, chosen, "is this a vinyl?", key="sk-ant-secret", client=client)
    outcome = handle.result()
    request, = client.requests
    assert request["model"] == consult.MODEL and request["messages"][0]["content"] == handle.question
    assert outcome["status"] == "answered" and outcome["message"].startswith("The LLM answered in ")
    assert [item["signal"] for item in outcome["signals"]] == ["Q1", "Q2"] and outcome["answer"].startswith("Q2 is not")
    record_id = consult.keep_signals(controller, outcome, handle.question, chosen, "is this a vinyl?")
    record, = example.list(consult.SIGNALS_KIND)
    assert record["id"] == record_id and record["kind"] == "signal question" and record["asked"] == "is this a vinyl?"
    assert [item["label"] for item in record["chosen"]] == ["Q1", "Q2"] and record["chosen"][1]["signal"]["range"] == [6.86, 6.78]
    assert record["cost"] == pytest.approx(0.1456) and "sk-ant-secret" not in str(record)
    assert consult.calls()[-1]["kind"] == "signal question" and consult.spent_here(example)["by_kind"]["signal question"] == 1
    assert not example.list("consultation") and consult.proposals_line(example, "key").startswith("No language model proposed")
    assert "a guess, as no signal question was measured yet" in consult.estimate(handle.question, "signal question")["basis"]


def test_a_question_with_no_signal_chosen_keeps_its_answer(example):
    """A free question came back with its answer dropped: with no signal chosen its reply was
    read as a consultation's, which has no answer."""
    controller = AnalysisController(example)
    text = '{"scheme_differs": "", "answer": "The 12.0 Hz coupling of the alkene doublets says (Z).", "signals": []}'
    client = Client(Stream(pieces(text)))
    built = consult.signals_question(example, [], "Why (Z)?", "the summary")
    outcome = consult.ask_signals(controller, [], "Why (Z)?", key="sk-ant-secret", client=client, built=built).result()
    assert outcome["status"] == "answered" and outcome["signals"] == []
    assert outcome["answer"] == "The 12.0 Hz coupling of the alkene doublets says (Z)."
    assert "structure" not in outcome["message"] and outcome["message"].endswith(" s.")   # answered in words: no failure line


def test_kept_questions_about_signals_are_listed_newest_first_marked_on_their_peaks_and_stale_after_a_change(example):
    """A question asked about a picked peak is saved with its answer, where it is easily opened again;
    a made-up reply by the paste route, kept as the dialog keeps it."""
    controller = AnalysisController(example)
    _, chosen = _chosen(example)
    data = consult.packet(example)
    outcome = consult.pasted_signals(reply("reply_signals.txt"), chosen, [item["smiles"] for item in data["listed"]],
                                     {item["label"]: item["id"] for item in data["listed"]}, data["lcms"])
    older = consult.keep_signals(controller, outcome, "the question", chosen, "is this a vinyl?", data["listed"], "paste")
    newer = consult.keep_signals(controller, outcome, "the question", chosen[:1], "", data["listed"], "paste")
    record = example.list(consult.SIGNALS_KIND, id=older)[-1]
    assert record["route"] == "paste" and record["basis"] and [item["label"] for item in record["listed"]] == [item["label"] for item in data["listed"]]
    asked = consult.questions_asked(example)
    names = [consult.signal_name(example, item["experiment_id"], item["signal"]) for item in chosen]
    assert [item["id"] for item in asked] == [newer, older] and not any(item["stale"] for item in asked)   # before the LC one
    assert asked[1]["line"] == ", ".join(names) + ": is this a vinyl?" and asked[0]["line"] == names[0]
    marks = consult.asked_marks(example, chosen[0]["experiment_id"])
    assert {mark["record_id"] for mark in marks} == {older, newer} and marks[0]["peak"] == chosen[0]["signal"]
    lines = consult.asked_lines(example, {})
    assert lines[0].startswith(names[0] + " (asked ") and "by copy and paste" in lines[0]
    assert any(line.startswith("  Answer: Q2 is not") for line in lines)
    peak = {"experiment_id": "an LC-MS run", "signal": {"minutes": 2.01, "mz": 163.1, "start": 1.9, "end": 2.1}}   # an LC peak asked about
    lc = consult.keep_signals(controller, outcome, "the question", [peak], "", data["listed"], "paste")
    assert consult.asked_peaks(example, "an LC-MS run") == [{"minutes": 2.01, "record_id": lc, "text": consult.questions_asked(example)[0]["line"],
                                                              "stale": False}]
    assert consult.asked_marks(example, "an LC-MS run") == [] and consult.asked_peaks(example, chosen[0]["experiment_id"]) == []
    controller.add_structure("CCO", "ethanol")   # the list of structures changed: the answers are from before, kept
    assert all(item["stale"] for item in consult.questions_asked(example)) and len(example.list(consult.SIGNALS_KIND)) == 3
    assert "have changed since" in consult.asked_lines(example, {})[0]


# ---- what no listed compound explains, and which proposals explain it ---------------------------------------------
# The question leads with what nothing explains, and only proposals with distinctive evidence are listed (those
# that explain a resolved multiplet, a 13C or 19F signal or a mass), ranked by the app's checks.

def test_the_question_leads_with_the_multiplets_no_listed_compound_explains(example):
    data = consult.packet(example)
    text = consult.question(data)
    lead = text.split("WHAT NO LISTED COMPOUND EXPLAINS (")[1].split("\nREACTION")[0]
    assert text.index("WHAT NO LISTED COMPOUND EXPLAINS (") < text.index("\nREACTION") and "explain these first" in lead
    assert "Start from WHAT NO LISTED COMPOUND EXPLAINS, given first below" in text and "name that item in its explains" in text
    assert "1H multiplets of S1 (1H, 400 MHz, methanol, timepoint T1 (Crude)): shift in ppm (pattern, J in Hz;" in lead
    # an aromatic multiplet and a methoxy singlet that nothing listed gives: offered, but not distinctive
    assert "\n7.151 (m; 2.18 H)" in lead and "\n3.824 (s; 1.00 H): HSQC carbon 55.2" in lead
    assert "\n7.7" not in lead and "\n3.3" not in lead   # a listed compound's doublet is assigned; residual methanol is no compound's
    # only resolved multiplets are distinctive evidence (every one read, from 5 times the noise); a singlet or broad
    # multiplet is near nearly every proposal
    distinctive = [item["words"] for item in consult.open_items(data)]
    assert "1H 6.24" in distinctive and "1H 7.15" not in distinctive and "1H 3.82" not in distinctive and "1H 1.28" not in distinctive


def test_formulas_of_a_mass_are_closed_shell_formulas_of_the_scheme_s_elements():
    found = consult.formulas(299.0844, ["C", "H", "Cl", "N", "O"], .3, {"Cl": 2, "Br": 0})
    assert found[0][0] == "C15H19Cl2NO" and len(found) == 42   # closest first
    assert all(abs(mass - 299.0844) <= .3 and "Cl2" in formula for formula, mass in found)
    assert [formula for formula, _ in consult.formulas(30.0470, ["C", "H"], .01)] == ["C2H6"]
    assert consult.formulas(30.0470, ["C", "H"], .01, ion=True) == []   # electrospray needs an N or O to put a charge on
    assert consult.formulas(29.0391, ["C", "H"], .01) == []   # C2H5 is a radical, not a molecule
    assert consult.formulas(18.0106, ["C", "H", "O"], .01) == []   # water has no carbon
    assert "C2H2Cl4" not in {formula for formula, _ in consult.formulas(165.88, ["C", "H", "Cl"], .1)}   # 2 Cl per C: past the golden rules
    # at unit resolution hundreds fit and no order of them is reliable: only the count is said
    assert consult._formula_words(299.0844, ["C", "H", "Cl", "F", "N", "O", "S"], .3, "two Cl") == (
        "284 formulas of C, H, Cl, F, N, O, S within 0.3 with two Cl fit at this resolution, too many to name")
    assert consult._formula_words(299.0844, ["C", "H", "Cl", "N", "O"], .01, "two Cl") == (
        "formulas of C, H, Cl, N, O within 0.01 with two Cl: C15H19Cl2NO (299.084), C10H19Cl2N3O3 (299.080), C9H19Cl2N5O2 (299.092)")
    assert consult._formula_words(180.0634, ["C", "H", "Cl", "O"], .01, None, [.07, .0], ion=False) == (
        "formulas of C, H, Cl, O within 0.01: C6H12O6 (180.063), C13H8O (180.058)")   # no M+2: no chlorine


def _run(mz, heights):
    """A made-up LC-MS run with one peak whose ion has these M, M+2 and M+4 heights."""
    spectrum = [[mz + 2 * step, height] for step, height in enumerate(heights)]
    return [{"retention_time_min": 1.83, "area_fraction": .4, "uv": 1., "zone": None,
             "ions": [{"mz": mz, "polarity": "+", "height": heights[0], "signal": "ms+"}], "spectra": {"ms+": spectrum}}]


def test_an_ion_no_listed_compound_fits_is_given_with_its_isotope_pattern_and_formulas():
    listed = [{"id": "a", "label": "C1", "smiles": "OC(=O)c1cc(Cl)cc(Cl)c1"}]
    ion, = consult._unexplained_ions(_run(300.09, [100., 65., 11.]), listed, .3, "+")
    assert ion["halogens"] == "two Cl" and ion["pattern"] == pytest.approx([.65, .11])
    line = consult._ion_line(ion, ["C", "H", "Cl", "N", "O"], .3)
    assert line == ("1.83 min, m/z 300.1+, trace S/N not recorded, M+2 0.65, M+4 0.11 (two Cl); as [M+H]+ a molecule of 299.08: "
                    "42 formulas of C, H, Cl, N, O within 0.3 with two Cl fit at this resolution, too many to name")
    # a mass counts with a clear trace peak; the ions eluting with it are clues even when weak
    peaks = _run(300.09, [100., 65., 11.])
    peaks[0]["all_ions"] = [[300.09, 100., "ms+", "+"], [302.1, 65., "ms+", "+"], [258.0, 8., "ms+", "+"], [322.1, 30., "ms+", "+"],
                            [298.1, 50., "ms-", "-"]]
    peaks[0]["ions"][0]["snr"] = 48.
    ion, = consult._unexplained_ions(peaks, listed, .3, "+")
    assert consult._ion_line(ion, ["C", "H", "Cl", "N", "O"], .3).replace("fit at this resolution, too many to name", "").endswith(
        "; ions eluting with it (offset, height against it): 302.1 (M+2, 65 %), 322.1 (+22.0, 30 %), 258.0 (-42.1, 8 %)")
    assert "m/z 300.1+, trace S/N 48," in consult._ion_line(ion, ["C", "H", "Cl", "N", "O"], .3)   # the negative ion is not its
    assert consult._unexplained_ions(_run(190.97, [100., 65., 11.]), listed, .3, "+") == []   # the acid's own [M+H]+
    # one compound eluting over a broad peak, picked as three peaks: one line with its time span, the tallest ion's reading
    broad = _run(300.09, [100., 65., 11.]) + [dict(peak, retention_time_min=time, ions=[dict(peak["ions"][0], height=50.)])
                                               for time in (1.95, 2.1) for peak in _run(300.1, [50., 30., 5.])]
    ion, = consult._unexplained_ions(broad, listed, .3, "+")
    assert ion["span"] == [1.83, 2.1] and consult._ion_line(ion, ["C", "H", "Cl", "N", "O"], .3).startswith("1.83–2.10 min, m/z 300.1+, trace S/N not recorded, M+2 0.65")


def _shifts(table):
    """A stand-in for CSP5's predict_many: each structure's 1H shifts as given; one it lacks is not predicted."""
    def predict(smiles, solvent):
        return {"predicted": {text: {"molecule": {}, "source": {"bundle": {"resonances": {"1H": [{"shift_ppm": ppm} for ppm in table[text]],
                                                                                         "13C": []}}}}
                              for text in smiles if text in table}, "failed": {}}
    return predict


def test_only_proposals_that_explain_something_distinctive_are_listed(example, no_knowns):
    session = Session(example)
    text = json.dumps({"structures": [{"smiles": "ClC(Cl)(Cl)Cl", "name": "Carbon tetrachloride", "explains": "nothing"},
                                      {"smiles": "CC(C)=O", "name": "Acetone", "explains": "1H 2.17"},
                                      {"smiles": "OC(=O)c1ccccc1", "name": "Benzoic acid", "explains": "1H 8.08 m"},
                                      {"smiles": "CCCCCC", "name": "Hexane", "explains": "1H 0.86, 1.27"},
                                      {"smiles": "C[Si](C)(C)O[Si](C)(C)C", "name": "Siloxane", "explains": "1H 0.07"}]})
    predict = _shifts({"ClC(Cl)(Cl)Cl": [], "CC(C)=O": [2.05], "O=C(O)c1ccccc1": [8.09, 7.62, 7.15], "CCCCCC": [.88, 1.28, 2.09]})
    weighed = consult.weigh(example, consult.read(text)["structures"], predict)
    assert weighed["checked"] and [item["name"] for item in weighed["kept"]] == ["Acetone", "Hexane"]   # both reach the 2.05 d
    # benzoic acid lies only on the broad 7.15 multiplet; the siloxane could not be predicted and explains no mass
    assert [item["name"] for item in weighed["dropped"]] == ["Carbon tetrachloride", "Benzoic acid", "Siloxane"]
    # only the resolved 2.048 d counts: the 1.28 singlet that hexane also reaches is not distinctive
    assert weighed["kept"][0]["evidence"] == {"explains": ["1H 2.05"], "masses": 0, "signals": 1, "size": 0.09, "predicted": True}
    assert weighed["why"] == ""   # the siloxane had no prediction, but its stated 1H 0.07 was tested: it matched nothing open
    outcome = consult.pasted(text)
    added = consult.suggest(session, outcome, "question", predict=predict)
    assert [example.get("candidate", key)["name"] for key in added] == ["Acetone", "Hexane"]
    assert ("3 proposals explain nothing distinctive the listed compounds leave open (a resolved multiplet, a 13C, 19F or "
            "31P signal, or a mass), by the app's checks of shifts and masses, and are not listed.") in outcome["message"]
    record, = example.list("consultation")
    assert [item["name"] for item in record["dropped"]] == ["Carbon tetrachloride", "Benzoic acid", "Siloxane"] and record["checked"]


def test_a_mass_proposal_must_fit_the_ion_and_its_isotope_pattern(example):
    items = [{"kind": "mass", "mz": 300.09, "polarity": "+", "pattern": [.65, .11], "tolerance": .3, "typed": False, "words": "m/z 300.1"}]
    assert consult._explains("CC(C)N(C=CC(=O)c1cc(Cl)cc(Cl)c1)C(C)C", items, None) == items
    assert consult._explains("CC(C)N(C=CC(=O)c1cc(Cl)cc(Cl)c1)C(C)C", [dict(items[0], pattern=[.04, 0.])], None) == []   # no Cl2 pattern
    assert consult._explains("CCCCCCCCCCCCCCCCCCCCCC", items, None) == []


# ---- the focused look ------------------------------------------------------------------------------------------
# The prompt is specific to peaks and masses, and tries to explain each distinctive peak.

def _many(example):
    """The example's packet with made-up unexplained signals: a coupled pair, a large-J doublet, a broad singlet, eight
    19F signals, a 13C peak, and two ions, one with the pattern of two chlorines."""
    data = consult.packet(example)
    pair = [{"ppm": 7.98, "range": [7.97, 7.99], "category": "d", "couplings": [12.5], "size": .3, "text": "7.980 (d, J = 12.5; 0.30 H)", "sharing": [5.75]},
            {"ppm": 5.75, "range": [5.74, 5.76], "category": "d", "couplings": [12.5], "size": .3, "text": "5.750 (d, J = 12.5; 0.30 H)", "sharing": [7.98]},
            {"ppm": 2.10, "range": [2.09, 2.11], "category": "d", "couplings": [14.4], "size": .2, "text": "2.100 (d, J = 14.4; 0.20 H)", "sharing": []},
            {"ppm": 0.50, "range": [0.45, 0.55], "category": "m", "couplings": [], "size": 5., "text": "0.500 (m; 5.00 H)", "sharing": []}]
    fluorine = [{"ppm": -60. - number, "text": f"{-60. - number:.2f} (s, 1.0)", "size": 1., "assigned": []} for number in range(8)]
    data["unexplained"] = {"compared": True, "spectra": [
        {"label": "S1", "kind": "1H", "unit": "hydrogens", "items": pair, "of": 4, "experiment_id": "x", "about": "1H, 500 MHz"},
        {"label": "S2", "kind": "19F", "unit": "signals", "items": fluorine, "of": 8, "experiment_id": "y", "about": "19F"},
        {"label": "S3", "kind": "13C", "unit": "peaks", "items": [{"ppm": 189.2, "text": "189.2 (4.0)", "size": 4.}], "of": 1,
         "experiment_id": "z", "about": "13C"}]}
    ions = [{"retention_time_min": 4.3, "mz": 300.1, "polarity": "+", "height": 50., "halogens": "two Cl", "pattern": [.65, .11]},
            {"retention_time_min": 2.0, "mz": 250.2, "polarity": "+", "height": 90., "halogens": None, "pattern": [.02, 0.]}]
    data["lcms"] = [{"timepoint": "T1 (reaction)", "lines": [], "sample_id": "s", "peaks": [], "tolerance_da": .3, "polarity": "+",
                     "unexplained": ions}]
    return data


def test_every_distinctive_signal_is_asked_about_most_distinctive_first_in_one_question(example, monkeypatch):
    data = _many(example)
    signals = consult.distinctive(data)
    kinds = [entry["kind"] for entry in signals]
    assert kinds == ["ion-halogen", "1H-set", "1H-set"] + ["19F"] * 8 + ["ion", "1H-other", "13C"]   # the broad multiplet after them
    assert signals[1]["text"] == ("1H multiplets of S1 (hydrogens): 7.980 (d, J = 12.5; 0.30 H); 5.750 (d, J = 12.5; 0.30 H)")  # one coupled set
    batches = consult.focused_batches(example, data)
    # one question with every spectrum together, so that all the key peaks are considered together
    assert [labels for _, labels in batches] == [[f"Q{n}" for n in range(1, 15)]]
    first = second = batches[0][0]
    assert "Assign a structure to at most one LC-MS component" in first and "Do not take a large component for the intended product" in first
    monkeypatch.setattr(consult, "MOST_FOCUSED", 12)   # too many: the least distinctive is left out, and counted
    (capped, labels), = consult.focused_batches(example, data)
    assert len(labels) == 12 and "THE SIGNALS TO EXPLAIN (2 less distinctive ones are left out)" in capped and "Q13:" not in capped
    asked_capped = capped.split("THE SIGNALS TO EXPLAIN")[1].split("\n\n")[0]
    assert "0.500 (m; 5.00 H)" not in asked_capped and "189.2 (4.0)" in asked_capped   # the broad multiplet goes first; a lone 13C peak keeps its place
    assert "\n0.500 (m; 5.00 H)" in capped   # still in the list that leads
    assert first.index("THE SIGNALS TO EXPLAIN\nQ1: LC-MS ion of timepoint T1 (reaction): 4.30 min, m/z 300.1+, trace S/N not recorded, M+2 0.65") < first.index("REACTION")
    assert "Explain each of them." in first and "Work in two steps. First group the signals that come from one compound" in first
    assert "the chemist needs a short list, not every possibility" in first and '"group": "G1"' in first
    assert "A component's mass counts only from an ion with a clear trace peak" in first
    assert re.search(r'"findings": "\.\.\.", ("listed_judged": \[.*?\], )?"signals": \[\{"signal": "Q1"', first) \
        and '"experiments": [{"experiment"' in first
    assert "\nQ11: 19F signal of S2" in second and "\nQ12: LC-MS ion" in second and "\nQ14: 13C signal of S3: 189.2 (4.0)" in second
    assert "\nQ13: 1H multiplet of S1: 0.500 (m; 5.00 H), in the list above" in second and "\n0.500 (m; 5.00 H)" in second
    assert "enaminone" not in first   # an example that names an answer is not given
    data["unexplained"]["compared"] = False   # before the comparison nothing is known to be unexplained
    assert consult.distinctive(data) == []


def test_hsqc_and_hmbc_carbons_are_told_apart_and_the_scheme_s_elements_are_lifted_when_the_tube_may_not_match(reaction, monkeypatch):
    item = {"ppm": 7.98, "range": [7.97, 7.99], "category": "m", "couplings": [], "size": 2.}
    consult._describe(item, [item], [], [{"ppm": 7.98, "ppm2": 131.3}], True, hmbc=[{"ppm": 7.98, "ppm2": 124.0}, {"ppm": 7.98, "ppm2": 172.2}])
    assert item["text"] == "7.980 (m; 2.00 H): HSQC carbon 131.3; HMBC carbon 124.0, 172.2" and item["carbons"] == [131.3]
    from reactionnmr import tubes
    assert "contain only these elements" in consult.digest(reaction)
    monkeypatch.setattr(tubes, "scheme_check", lambda store, data=None: {"sentence": "The tube does not match the scheme: nothing of X is found."})
    text = consult.digest(reaction)
    assert "contain only these elements" not in text and "The tube does not match the scheme: nothing of X is found. So the elements" in text
    assert "A solvent, known impurity or contaminant you name for a signal and that is not listed is given as a structure" in text


def test_the_one_look_shares_its_places_so_that_1h_singlets_are_asked_before_lone_13c_peaks_and_many_components():
    """28 of 30 places went to aromatic 13C peaks whose protons were never asked (a 4-bromobenzoyl read as a
    benzoyl), and 20 of 23 to LC-MS components on the screen's vials (NMe and ArCH3 singlets never asked)."""
    def entry(kind, ppm, size, text=""):
        signal = {"minutes": ppm, "mz": 100. + ppm} if kind == "ion" else {"ppm": ppm, "ppm2": None}
        return {"kind": kind, "size": size, "experiment_id": "x", "signal": signal, "text": text or f"{kind} {ppm}"}
    singlets = [dict(entry("1H-other", 2.84, 3.), carbons=[30.7]), dict(entry("1H-other", 7.98, 2.), carbons=[131.2, 131.3])]
    carbons = [entry("13C", 125. + number / 4, 10. - number / 10) for number in range(28)] + [entry("13C", 131.3, 1.), entry("13C", 30.8, 1.)]
    ions = [entry("ion", 1. + number / 10, 100. - number) for number in range(25)]
    picked = consult._pick(sorted(singlets + carbons + ions, key=consult._signal_order))
    kinds = [item["kind"] for item in picked]
    assert len(picked) == consult.MOST_FOCUSED and kinds.count("1H-other") == 2   # every 1H asked
    assert kinds.count("ion") == 22 and kinds.count("13C") == 6   # components to half, then the places 13C could not fill
    asked = {item["signal"]["ppm"] for item in picked if item["kind"] == "13C"}
    assert not asked & {131.3, 30.8}   # a carbon an asked multiplet's HSQC carries is not asked again
    assert kinds == sorted(kinds, key=lambda kind: consult._signal_order({"kind": kind}))


def test_a_mass_whose_only_listed_compound_reads_not_found_reopens_unless_the_consultation_proposed_it(example, monkeypatch):
    """On one vial two adducts the consultation listed for their masses read Not found by NMR, so their masses
    reopened and the focused look asked about them again; the model named the same listed compounds."""
    part = {"retention_time_min": 4.71, "neutral_mass": 372.2, "ionizes": True, "background": False,
            "mass_from": [{"mz": 373.2, "ion": "[M+H]+", "snr": 1250.}]}
    monkeypatch.setattr(consult, "_components", lambda store, data: [{"timepoint": "T1 (reaction)", "tolerance_da": .3,
                                                                       "sample_id": None, "components": [part]}])
    monkeypatch.setattr(consult, "_listed_mass", lambda component, listed: "C1")
    real = consult.packet
    monkeypatch.setattr(consult, "packet", lambda store, known=None, credits=False: dict(real(store, known, credits), listed=[
        dict(item, word="Not found") if item["label"] == "C1" else item for item in real(store, known, credits)["listed"]]))
    first = next(candidate for candidate in example.list("candidate") if candidate.get("included", True))
    asked = consult.digest_parts(example)[2]   # the app's own compound, Not found: another compound of that mass may give it
    assert any(entry["kind"] == "ion" and "the mass of C1, which the comparison calls Not found" in entry["text"] for entry in asked)
    example.put("candidate", dict(first, origin=consult.ORIGIN))   # the consultation proposed it, for this mass
    text, _, asked = consult.digest_parts(example)
    assert not any(entry["kind"] == "ion" for entry in asked) and "A listed compound's mass: 4.71 min C1" in text


def test_what_a_reply_gives_to_a_listed_compound_is_kept_as_the_model_s_assignment_and_not_asked_again(example, unweighed):
    """The focused looks asked again what the one look had just given to a listed compound (the feet of
    dimethylacetamide's lines, ethyl acetate) and were told the same."""
    text, data, signals = consult.digest_parts(example)
    where = consult.places(signals)
    # the first signal of one multiplet (a set of multiplets that share a coupling is credited one record each)
    one = next(label for label, place in where.items() if place["kind"] == "1H")
    two, three = [label for label in where if label != one][:2]
    first = signals[list(where).index(one)]
    assert where[one]["range"] == first["range"] and where[one]["experiment_id"] == first["experiment_id"]
    labels = {item["label"]: item["id"] for item in data["listed"]}
    outcome = {"labels": labels, "places": where, "signals": [
        {"signal": one, "likely": "artifact: the foot of a listed compound's line", "listed": ["C5"], "smiles": []},   # kept
        {"signal": two, "likely": "cannot tell: under C5", "listed": ["C5"], "smiles": []},                            # not
        {"signal": three, "likely": "a new ester", "listed": ["C5"], "smiles": ["COC(=O)c1ccccc1"]}]}                     # not
    plain = consult.packet(example)["unexplained"]
    kept = consult.credit(example, outcome, "look-1")
    record, = kept   # in the shape of the chemist's assignment, so that the verdict rule can read both
    experiment = example.get("experiment", first["experiment_id"])
    assert (record["signal"], record["candidate_id"], record["by"], record["atom_ids"]) == (one, labels["C5"], "model", [])
    assert record["experiment_id"] == experiment["id"] and record["source_data_hash"] == experiment["data_hash"]
    assert record["acquired"]["range"][0] <= record["acquired"]["positions_ppm"][0] <= record["acquired"]["range"][1]
    assert record["consultation_id"] == "look-1" and record["model"] == "a pasted reply" and record["created_at"]
    # what the detailed analysis and a question about signals build on is the app's own: the credits are the one look's
    assert consult.packet(example)["unexplained"] == plain
    again, = consult.credit(example, outcome, "look-2")   # credited again: the same record, replaced
    assert again["id"] == record["id"] and again["consultation_id"] == "look-2" and len(example.list(consult.CREDIT_KIND)) == 1
    assert len(consult._credited(example)) == 1
    again, _, asked = consult.digest_parts(example)
    assert first["text"] not in [entry["text"] for entry in asked]   # not asked again
    assert "ASSIGNED BY AN EARLIER REPLY (the model's assignments, not the app's" in again
    assert "→ C5: artifact: the foot of a listed compound's line" in again   # said, so that a wrong one can be corrected
    # a later reply that speaks of the signal without that compound takes the credit back
    consult.credit(example, dict(outcome, signals=[{"signal": one, "likely": "cannot tell: under C5", "listed": ["C5"], "smiles": []}]))
    assert example.list(consult.CREDIT_KIND) == []
    consult.credit(example, outcome)
    stale = example.get("experiment", first["experiment_id"])
    example.put("experiment", dict(stale, data_hash="reprocessed"))   # reprocessed data: the credit is stale, not read
    assert consult._credited(example) == []
    example.put("experiment", stale)
    assert len(consult._credited(example)) == 1
    example.put("candidate", dict(example.get("candidate", labels["C5"]), included=False))
    assert consult._credited(example) == []   # a compound taken off the list holds no credit
    # a listed structure records what it was proposed for, and the record where each asked signal was
    mass = {"Q2": {"kind": "ion", "experiment_id": "", "signal": {"minutes": 3.1, "mz": 147.1}}}
    ester = consult._canonical("COC(=O)c1ccccc1")
    added = consult.suggest(Session(example), {"labels": labels, "places": mass, "text": "", "status": "answered", "rejected": [],
                                               "structures": [{"smiles": ester, "name": "Methyl benzoate", "explains": "m/z 147.1"}],
                                               "signals": [{"signal": "Q2", "likely": "an ester", "listed": [], "smiles": [ester]}]})
    record = example.list("consultation")[-1]
    assert record["places"] == mass and record["by_candidate"][added[0]]["made_for"] == ["ion"]


def test_a_coupled_set_is_credited_multiplet_by_multiplet_and_not_when_split_between_compounds(example, unweighed):
    """A nitration tube: the reply gave one set to the nitramine (3.822) and 1-pentanol (3.635); the set's span
    (2.31 to 3.86) given to both would have counted every line inside it as each one's."""
    _, data, signals = consult.digest_parts(example)
    labels = {item["label"]: item["id"] for item in data["listed"]}
    one = next(entry for entry in signals if entry["kind"] in ("1H", "1H-other"))
    members = [{"ppm": one["signal"]["ppm"], "range": list(one["range"])},
               {"ppm": one["signal"]["ppm"] - 1., "range": [one["range"][0] - 1., one["range"][1] - 1.]}]
    place = {"kind": "1H-set", "experiment_id": one["experiment_id"], "signal": one["signal"],
             "range": [members[1]["range"][0], members[0]["range"][1]], "members": members}
    outcome = {"labels": labels, "places": {"Q1": place}, "signals": [{"signal": "Q1", "likely": "the C5 chain", "listed": ["C5"], "smiles": []}]}
    kept = consult.credit(example, outcome)
    assert len(kept) == 2 and all(record["acquired"]["range"][1] - record["acquired"]["range"][0] < 1. for record in kept)
    assert sorted(len(record["acquired"]["positions_ppm"]) for record in kept) == [1, 1]
    split = dict(outcome, signals=[{"signal": "Q1", "likely": "3.8 t is C5; 2.8 t is C2", "listed": ["C5", "C2"], "smiles": []}])
    assert consult.credit(example, split) == [] and example.list(consult.CREDIT_KIND) == []   # whose line is whose: not said


def test_an_lc_ms_component_a_reply_gives_to_a_listed_compound_is_kept_by_minutes_and_mz_on_the_run(example):
    data = consult.packet(example)
    labels = {item["label"]: item["id"] for item in data["listed"]}
    run = example.put("experiment", {"kind": "LC-MS", "sample_id": "s-lc", "role": "target", "name": "run"})
    place = {"kind": "ion", "experiment_id": "", "sample_id": "s-lc", "signal": {"minutes": 3.10, "mz": 147.1}}
    record, = consult.credit(example, {"labels": labels, "places": {"Q1": place}, "model": "claude-fable-5-2", "signals": [
        {"signal": "Q1", "likely": "[M+H]+ of C2", "listed": ["C2"], "smiles": []}]}, "look-1")
    assert record["experiment_id"] == run["id"] and record["peak"] == {"minutes": 3.10, "mz": 147.1} and "acquired" not in record
    assert record["model"] == "claude-fable-5-2" and record["candidate_id"] == labels["C2"]
    credited, = consult._credited(example)
    assert credited["place"]["signal"] == {"minutes": 3.10, "mz": 147.1}


def test_the_focused_look_records_what_each_signal_was_explained_as(example, unweighed, no_knowns):
    session = Session(example)
    answer = json.dumps({"scheme_differs": "", "findings": "Mainly the cinnamate.", "signals": [
        {"signal": "Q1", "likely": "artifact: a spinning sideband of the 2.03 singlet", "listed": ["C4"], "confirm_by": "spin at another rate",
         "structures": [{"smiles": "CC(C)=O", "name": "Acetone", "explains": "1H 2.17"}]}], "experiments": []})
    asked = len(consult.digest_parts(example)[2])
    handle = consult.follow_up(session.controller, key="key", client=Client(Stream(pieces(answer))))
    outcome = handle.result()
    assert outcome["message"].startswith(f"The LLM looked at {asked} signals in 1 call in 0 s. 1 structure suggested.")
    added = consult.suggest(session, outcome, handle.question)
    explained = consult.explained_signals(example)[0]   # the reply answered Q1 of those asked
    four = next(item["id"] for item in consult.packet(example)["listed"] if item["label"] == "C4")
    assert explained["signal"] == "Q1" and explained["text"].startswith("1H multiplet") and "2.048 (d, J = 11.8" in explained["text"]
    assert explained["likely"] == "artifact: a spinning sideband of the 2.03 singlet" and explained["listed"] == [four]
    assert explained["smiles"] == ["CC(C)=O"] and explained["kept"] == added
    line = consult.explained_lines(example, {four: "Methanol", added[0]: "Acetone"})[0]
    assert line.endswith("→ artifact: a spinning sideband of the 2.03 singlet; listed: Methanol; proposed and listed: Acetone")
    assert consult.advice(example)["findings"] == "Mainly the cinnamate."   # the bottom band still hears the second look


def test_replies_pasted_for_two_focused_questions_are_read_together(example):
    batches = [("first question", ["Q1", "Q2"]), ("second question", ["Q3"])]
    said = {"Q1": "1H 7.98 d", "Q2": "19F -61.0", "Q3": "LC-MS m/z 300.1"}
    one = {"signals": [{"signal": "Q1", "likely": "trans CH=CH", "listed": [], "structures": [{"smiles": "C/C=C/C(C)=O", "name": "Pentenone", "explains": ""}]},
                       {"signal": "Q2", "likely": "cannot tell", "listed": [], "structures": []}]}
    two = {"signals": [{"signal": "Q3", "likely": "the same pentenone's [M+H]+ is not it", "listed": [],
                        "structures": [{"smiles": "C/C=C/C(C)=O", "name": "Pentenone again", "explains": ""}]}]}
    outcome = consult.pasted_focused(json.dumps(one) + "\n\nand\n\n" + json.dumps(two), batches, said)
    assert [(item["signal"], item["likely"], item["text"]) for item in outcome["signals"]] == [
        ("Q1", "trans CH=CH", "1H 7.98 d"), ("Q2", "cannot tell", "19F -61.0"), ("Q3", "the same pentenone's [M+H]+ is not it", "LC-MS m/z 300.1")]
    assert [item["name"] for item in outcome["structures"]] == ["Pentenone"]   # one compound for two signals, listed once
    assert outcome["message"].startswith("The replies explain 3 signals. 1 structure suggested.")
    alone = consult.pasted_focused(json.dumps(one), batches, said)   # the second question's reply was not pasted
    assert [(item["signal"], item["likely"]) for item in alone["signals"]][-1] == ("Q3", "")


def test_with_no_nmr_spectrum_the_lead_says_the_ions_are_judged_by_mass_alone(example):
    data = _many(example)
    data["spectra"], data["unexplained"] = [], {"compared": True, "spectra": []}
    lead = "\n".join(consult._lead(data))
    assert lead.startswith("WHAT NO LISTED COMPOUND EXPLAINS (explain these first; no NMR spectrum was measured, so these are the LC-MS ions")
    assert [entry["kind"] for entry in consult.distinctive(data)] == ["ion-halogen", "ion"]   # the focused look asks about the ions


def test_without_any_shift_prediction_the_proposals_are_listed_unchecked_not_dropped(example, monkeypatch, no_knowns):
    """A worktree without models dropped the right proposal in a manual check: no predictor is the app's fault, not evidence."""
    structures = [{"smiles": "CC(C)=O", "name": "Acetone", "explains": ""}, {"smiles": "CCCCCC", "name": "Hexane", "explains": ""}]
    monkeypatch.setattr(consult, "_predictor", lambda: None)
    weighed = consult.weigh(example, structures)
    assert [item["name"] for item in weighed["kept"]] == ["Acetone", "Hexane"] and weighed["dropped"] == [] and not weighed["checked"]
    assert weighed["why"] == "No shift prediction is available here, so the proposals were listed without the check against the spectra."

    def broken(smiles, solvent):
        raise RuntimeError("the worker stopped")
    assert [item["name"] for item in consult.weigh(example, structures, broken)["kept"]] == ["Acetone", "Hexane"]


def test_a_listed_compound_written_out_as_a_signals_best_explanation_lists_no_alternative(example, unweighed):
    """Real replies wrote listed compounds as SMILES; their alternatives were then taken for the best and listed."""
    data = consult.packet(example)
    listed = [item["smiles"] for item in data["listed"]]
    batches, said = [("question", ["Q1"])], {"Q1": "1H 3.82 s"}
    reply = {"signals": [{"signal": "Q1", "group": "G1", "likely": "the methanol CH3", "listed": [],
                          "structures": [{"smiles": "CO", "name": "Methanol"}, {"smiles": "CC(C)=O", "name": "Acetone"}]}]}
    outcome = consult.pasted_focused(json.dumps(reply), batches, said, listed, {item["label"]: item["id"] for item in data["listed"]})
    assert outcome["structures"] == [] and [item["name"] for item in outcome["alternatives"]] == ["Acetone"]
    consult.suggest(Session(example), outcome, "question")
    explained, = consult.explained_signals(example)
    methanol = next(item["id"] for item in data["listed"] if item["smiles"] == "CO")
    assert explained["listed"] == [methanol] and explained["kept"] == []   # credited to the listed compound


def test_a_structures_mass_is_claimed_at_one_clear_peak_and_a_fragment_is_not_held_to_the_snr_rule():
    """The rules: a mass counts only when its ion can be extracted as a major peak, a structure that is clearly
    one peak is not given a second, and a new peak is not the product for being new."""
    enaminone = "CC(C)N(/C=C/C(=O)c1cc(Cl)cc(Cl)c1)C(C)C"   # [M+H]+ 300.09; loses C3H6 to 258.04

    def peak(minutes, mz, height, snr):
        return {"retention_time_min": minutes, "area_fraction": .1, "uv": 1., "zone": None,
                "ions": [{"mz": mz, "polarity": "+", "height": height, "signal": "ms+", "snr": snr}], "spectra": {}}
    raw = [peak(4.31, 300.09, 100., 120.), peak(2.10, 300.09, 30., 40.), peak(5.00, 300.09, 5., 10.), peak(4.70, 258.04, 20., 15.)]
    run = {"timepoint": "T1 (reaction)", "sample_id": "s", "tolerance_da": .3, "polarity": "+", "raw": raw, "lines": [],
           "peaks": [{"retention_time_min": item["retention_time_min"], "zone": None, "ions": [{"mz": ion["mz"], "polarity": "+"}
                                                                                           for ion in item["ions"]]} for item in raw]}
    claims = [{"timepoint": "T1", "retention_time": minutes, "mz": mz, "adduct": adduct, "why": ""}
              for minutes, mz, adduct in ((4.31, 300.09, "[M+H]+"), (2.10, 300.09, "[M+H]+"), (5.00, 300.09, "[M+H]+"),
                                          (4.70, 258.04, "[M+H-C3H6]+"))]
    found = consult.read(json.dumps({"structures": [{"smiles": enaminone, "name": "Enaminone", "lc_peaks": claims}]}), runs=[run])
    kept = found["structures"][0]["lc_peaks"]
    assert [(claim["retention_time_min"], claim["adduct"]) for claim in kept][0] == (4.31, "[M+H]+")
    whys = {item["claim"].split(",")[1].strip(): item["why"] for item in found["lc_dropped"]}
    assert whys["retention_time 2.1"] == "its mass is clearer at another peak, which takes it: one peak per structure"
    assert whys["retention_time 5.0"] == "its mass has no clear trace peak at 5.00 min (parent-ion S/N under 25)"
    assert all(claim["adduct"] != "[M+H]+" or claim["retention_time_min"] == 4.31 for claim in kept)
    # a loss the app's ion table does not hold is refused as before, never by the parent-ion S/N rule
    assert whys["retention_time 4.7"].endswith("is not an ion this structure gives")


# ---- what the measured spectra already show

def _cosy(with_ridge=True):
    """A made-up symmetrised COSY: a cross-peak 7.70 / 8.00 at 50 times the noise, and a solvent singlet's t1-noise
    ridge through 2.96, uneven, hundreds of times the noise."""
    import numpy as np
    rng = np.random.default_rng(0)
    axis = np.linspace(0., 10., 801)
    z = np.abs(rng.normal(0., 1., (801, 801)))
    for a, b in ((7.70, 8.00), (8.00, 7.70)):
        z[np.argmin(abs(axis - b)), np.argmin(abs(axis - a))] += 50.
    if with_ridge:
        ridge = np.abs(rng.normal(0., 400., 801))
        i = np.argmin(abs(axis - 2.96))
        z[i, :] += ridge
        z[:, i] += ridge
    z = (z + z.T) / 2   # symmetrised, as the spectrometer's software leaves it
    return [axis, axis], z, 1.4826 * float(np.median(np.abs(z - np.median(z))))


def test_a_signal_s_cosy_partner_is_read_from_the_map_and_a_t1_ridge_is_not_taken_for_one():
    axes, z, noise = _cosy()
    found = consult.map_partners(axes, z, noise, 7.70, "1H", cosy=True)
    clear = [(round(position, 2), ridged) for position, _, ridged in found if not ridged]
    assert clear == [(8.0, False)] and all(abs(position - 2.96) < .05 for position, _, ridged in found if ridged)
    assert [round(position, 2) for position, _, _ in consult.map_partners(*_cosy(False), 7.70, "1H", cosy=True)] == [8.0]
    assert consult.map_partners(axes, z, noise, 5.00, "1H", cosy=True) == [] or all(
        ridged for _, _, ridged in consult.map_partners(axes, z, noise, 5.00, "1H", cosy=True))   # a quiet shift: no partner


def test_the_shifts_a_chemist_types_are_read():
    assert consult.typed_shifts("k at ppm8 on the H1 nmr. use the other info") == [8.0]
    assert consult.typed_shifts("what is at 7.70 ppm, and ppm 128.4 in the carbon?") == [7.7, 128.4]
    assert consult.typed_shifts("what is this?") == []


def test_every_question_says_the_evidence_comes_from_the_spectra_already_measured_first(example):
    spectrum = example.list("experiment")[0]["id"]
    text, _ = consult.signals_question(example, [{"experiment_id": spectrum, "signal": {"ppm": 9.6, "ppm2": None}}],
                                        "what is near 7.77 ppm?")
    assert consult.MEASURED_FIRST in text and "SPECTRA ALREADY MEASURED\nS1: 1H, 400 MHz, methanol" in text
    assert "never one already listed as measured" in text and "or else the one measurement not yet made" in text
    q1 = text.split("THE SIGNALS ASKED ABOUT\n")[1].split("\n")[0]
    assert "not among the picked peaks" in q1 and "the spectrum there: a maximum at 9.6" in q1   # what the spectrum shows anyway
    assert "\nnear 7.77 ppm in S1 (1H): 7.7" in text   # the shift the chemist typed brings its signals
    for question in (consult.question(consult.packet(example)), consult.digest(example)):
        assert consult.MEASURED_FIRST in question and "SPECTRA ALREADY MEASURED" in question
    assert "has not run yet (none listed under SPECTRA ALREADY MEASURED" in consult.digest(example)


def test_a_signal_keeps_its_best_explanation_and_one_more_and_the_rest_are_set_aside():
    """Two replies on a real signal gave 4 and 5 structures, some called "a poor fit" by the reply itself."""
    text = json.dumps({"signals": [{"signal": "Q1", "likely": "4-cyanobenzoyl ring; the carbonyl's partner open", "listed": [],
                                    "structures": [{"smiles": "N#Cc1ccc(C=O)cc1", "name": "4-Cyanobenzaldehyde"},
                                                   {"smiles": "NC(=O)c1ccc(C#N)cc1", "name": "4-Cyanobenzamide"},
                                                   {"smiles": "N#Cc1cccc(C#N)c1", "name": "Isophthalonitrile"},
                                                   {"smiles": "N#Cc1ccc(-c2ccc(C#N)cc2)cc1", "name": "Dicyanobiphenyl"}]}]})
    found = consult.read_signals(text, ["Q1"])
    assert [item["name"] for item in found["structures"]] == ["4-Cyanobenzaldehyde", "4-Cyanobenzamide"]
    assert [item["name"] for item in found["alternatives"]] == ["Isophthalonitrile", "Dicyanobiphenyl"]
    assert len(found["signals"][0]["smiles"]) == consult.MOST_PER_SIGNAL == 2
    assert consult.summary(found) == "2 structures suggested. 2 more were set aside: no signal had them among its best explanations."
    asked = consult.SIGNALS_ASK
    assert "Give each signal one best explanation, and a second structure only where the measured data cannot decide" in asked
    assert "never a structure you would yourself call a poor or rough fit" in asked and "say so in likely (the fragment, and what stays open)" in asked


def test_a_contaminant_s_lc_peak_gives_an_amount_only_with_a_uv_share():
    # an ion alone gives no amount: oleamide on an ion-only peak is a background note, not an impurity card
    runs = [{"sample_id": "s", "raw": [{"retention_time_min": 5.53, "area_fraction": None}, {"retention_time_min": 4.10, "area_fraction": .07}]}]
    assert not consult._uv_share({"sample_id": "s", "retention_time_min": 5.53}, runs)
    assert consult._uv_share({"sample_id": "s", "retention_time_min": 4.10}, runs)
    assert not consult._uv_share({"sample_id": "other", "retention_time_min": 4.10}, runs)


def test_a_contaminant_whose_mass_the_batch_shares_is_a_background_note_whatever_else_it_has(example):
    # oleamide with a UV share would be an impurity; in a compared batch whose reactions share its mass it is background
    from reactionnmr import batch
    oleamide = "CCCCCCCCC=CCCCCCCCC(N)=O"   # 281.27, [M+H]+ 282.28
    assert consult._batch_shared(example) == {"ions": [], "masses": []}   # never compared in a batch
    example.put(batch.SHARED, {"id": batch.SHARED, "shared": [{"label": "m/z 282", "ions": [282.31, 282.2], "masses": [281.3]}]})
    shared = consult._batch_shared(example)
    assert shared == {"ions": [282.2, 282.31], "masses": [281.3]}
    from rdkit import Chem
    assert consult._shared_by_batch(Chem.MolFromSmiles(oleamide), [{"shared": shared, "tolerance_da": .3}])
    assert not consult._shared_by_batch(Chem.MolFromSmiles("NC(=O)c1ccccc1"), [{"shared": shared, "tolerance_da": .3}])
    text = json.dumps({"structures": [{"smiles": oleamide, "name": "Oleamide", "explains": "1H 5.35 m", "forms_by": "comes from plasticware"}]})
    found = consult.read(text, runs=[{"sample_id": "s", "peaks": [], "shared": shared, "tolerance_da": .3}])
    assert found["structures"] == [] and [note["name"] for note in found["notes"]] == ["Oleamide"]

def test_a_reagent_ion_its_counter_ion_and_the_same_species_uncharged_are_not_offered_to_settle():
    # on a real crude all three replies spent their experiments on acetate against acetic acid
    listed = [{"label": "C1", "smiles": "CC(=O)[O-]", "role": "reagent", "word": "Possibly"},
              {"label": "C2", "smiles": "[Na+]", "role": "reagent", "word": "Possibly"},
              {"label": "C3", "smiles": "CC(=O)O", "role": "", "word": "Possibly"},
              {"label": "C4", "smiles": "CC(=O)N(C)CCC(c1ccccc1)c1ccc(C#N)cc1", "role": "", "word": "Possibly"}]
    assert consult.undecided({"listed": listed}) == ["C4"]


def test_a_proposal_with_no_nmr_signal_of_its_own_that_lowers_a_found_compound_is_kept_as_its_alternative(example, monkeypatch):
    # on real crudes a listed relative (an ethylenediamine beside the hit's bis(3-phenylpropyl)aniline; a triflyl enamine
    # beside an enaminone) had a mass of its own and no NMR signal of its own, and turned the product from Found to
    # Cannot tell apart; the product keeps its word, the relative is shown as an alternative that shares its signals
    controller = AnalysisController(example)
    product = next(item["id"] for item in consult.packet(example)["listed"] if item["label"] == "C2")
    relative = controller.add_structure("CC(C)N(/C=C/S(=O)(=O)C(F)(F)F)C(C)C", "triflyl enamine", source=consult.ORIGIN)["id"]
    owned = controller.add_structure("O=C(O)c1ccccc1", "benzoic acid", source=consult.ORIGIN)["id"]
    example.put("consultation", {"id": "c", "look": 2, "before": {product: "Found"}, "candidate_ids": [relative, owned],
                                 "by_candidate": {relative: {"lc_peaks": [{"retention_time_min": 3.14, "mz": 260.1, "adduct": "[M+H]+"}]}}})
    rows = {product: {"distinct": {"status": "indistinguishable", "shares_with": [relative, owned],
                                   "seen": [{"kind": "1H", "position": [6.44]}, {"kind": "HSQC", "position": [6.44, 117.9]}]}},
            relative: {"distinct": {"status": "indistinguishable", "shares_with": [product]}},
            owned: {"distinct": {"status": "found", "shares_with": []}}}   # benzoic acid is found by signals of its own
    monkeypatch.setattr(consult, "_rows", lambda store: rows)
    monkeypatch.setattr(consult, "_words", lambda store: {product: "Cannot tell apart", relative: "Tentative", owned: "Found"})
    moved = consult.guard(example)
    assert [(entry["id"], entry["of"], entry["name"]) for entry in moved] == [(relative, product, "triflyl enamine")]
    assert example.get("candidate", relative)["included"] is False and example.get("candidate", relative)["alternative_of"] == product
    assert example.get("candidate", owned).get("included", True)   # a proposal with an NMR signal of its own stays
    assert consult.alternatives(example) == {product: [{
        "id": relative, "name": "triflyl enamine", "smiles": "CC(C)N(/C=C/S(=O)(=O)C(F)(F)F)C(C)C", "from": "consultation",
        "shares": ["1H 6.44", "HSQC 6.44/117.90"], "own": {"lcms": "m/z 260.1 [M+H]+ at 3.14 min", "mass": 259.0854}}]}
    assert consult.guard(example) == []   # each consultation is guarded once
    # a compound that keeps its word moves nothing
    example.put("consultation", {"id": "d", "look": 2, "before": {product: "Tentative"}, "candidate_ids": [owned]})
    monkeypatch.setattr(consult, "_words", lambda store: {product: "Tentative", owned: "Found"})
    assert consult.guard(example) == []


def test_a_proposal_with_no_signal_of_its_own_beside_a_proposal_with_one_is_kept_as_its_alternative(example, monkeypatch):
    # 92RP1: a triflyl enamine (its mass only) and the enaminone (a signal of its own) were both proposed; the enaminone
    # read Tentative beside it and Found without it
    controller = AnalysisController(example)
    enaminone = controller.add_structure("CC(C)N(/C=C/C(=O)c1ccccc1)C(C)C", "enaminone", source=consult.ORIGIN)["id"]
    relative = controller.add_structure("CC(C)N(/C=C/S(=O)(=O)C(F)(F)F)C(C)C", "triflyl enamine", source=consult.ORIGIN)["id"]
    example.put("consultation", {"id": "c", "look": 2, "before": {}, "candidate_ids": [enaminone, relative]})
    rows = {enaminone: {"distinct": {"status": "unclear", "shares_with": [], "seen": [{"kind": "1H", "position": [8.02]}]}},
            relative: {"distinct": {"status": "indistinguishable", "shares_with": [enaminone], "seen": [{"kind": "1H", "position": [8.02]}]}}}
    monkeypatch.setattr(consult, "_rows", lambda store: rows)
    monkeypatch.setattr(consult, "_words", lambda store: {enaminone: "Tentative", relative: "Cannot tell apart"})
    assert [(entry["id"], entry["of"], entry["shares"]) for entry in consult.guard(example)] == [(relative, enaminone, ["1H 8.02"])]
    assert example.get("candidate", relative)["included"] is False and consult.guard(example) == []


def test_a_proposal_the_reply_judged_present_is_not_taken_out_as_an_alternative(example, monkeypatch):
    # a real crude: the reply traced an N-propyl amide through COSY and HMBC and called it Found; the rule saw no signal
    # of its own and took it out as the alternative of another proposal
    controller = AnalysisController(example)
    other = controller.add_structure("CCCN(C(=O)OC(C)C)S(C)(=O)=O", "made-up carbamate", source=consult.ORIGIN)["id"]
    amide = controller.add_structure("CCCN(C(C)=O)S(C)(=O)=O", "made-up N-propyl amide", source=consult.ORIGIN)["id"]
    rows = {other: {"distinct": {"status": "unclear", "shares_with": [], "seen": [{"kind": "1H", "position": [3.67]}]}},
            amide: {"distinct": {"status": "indistinguishable", "shares_with": [other], "seen": [{"kind": "1H", "position": [3.67]}]}}}
    monkeypatch.setattr(consult, "_rows", lambda store: rows)
    monkeypatch.setattr(consult, "_words", lambda store: {other: "Tentative", amide: "Cannot tell apart"})
    for word, taken in (("Found", False), ("Likely", False), ("Possibly", True)):
        example.put("candidate", dict(example.get("candidate", amide), included=True))
        example.put("consultation", {"id": f"c-{word}", "look": 1, "before": {}, "candidate_ids": [other, amide], "created_at": f"2026-01-0{len(word)}",
                                     "judged": [{"label": "made-up N-propyl amide", "candidate_id": amide, "word": word, "why": "traced"}]})
        assert bool(consult.guard(example)) is taken and example.get("candidate", amide).get("included", True) is not taken


# ---- the intake check --------------------------


def test_the_shifts_a_reply_assigns_are_read_as_pairs_and_single_shifts():
    assert consult.stated_shifts("1H 6.40 d J = 2.6 (C 104.6), 3.47 q (C 58.3, HMBC to 201.7), 0.73 t (C 15.8); 13C 96.4 and 153.6") == {
        "pairs": [(6.4, 104.6), (3.47, 58.3), (0.73, 15.8)], "1H": [], "13C": [96.4, 153.6, 201.7]}
    assert consult.stated_shifts("1H 9.856 (HSQC carbon 31.5 = folded 191.5), 7.491/7.55 dd (136.7), 6.866 s on carbon 46.4") == {
        "pairs": [(9.856, 191.5), (7.55, 136.7), (6.866, 46.4)], "1H": [], "13C": []}
    assert consult.stated_shifts("HSQC 6.37/104.6; S8 HMBC 2.27 / 171.3; 1H 11.72 s") == {"pairs": [(6.37, 104.6)], "1H": [2.27, 11.72], "13C": [171.3]}
    assert consult.stated_shifts("m/z 265.2 at 9.04 min, 5 % of the UV area") == {"pairs": [], "1H": [], "13C": []}
    text = json.dumps({"structures": [{"smiles": "C=CB1OC(C)(C)C(C)(C)O1", "name": "vinylboronic acid pinacol ester",
                                       "explains": "the vinyl set", "shifts": "6.37 / 104.6, 5.57 / 96.4"}]})
    assert consult.read(text)["structures"][0]["stated"] == {"pairs": [(6.37, 104.6), (5.57, 96.4)], "1H": [], "13C": []}


def test_the_question_s_own_example_of_shifts_is_read_as_it_asks_for_them():
    example = re.search(r'- shifts: .*?\(for example "([^"]+)"\)', consult.PHRASES, re.S).group(1)
    assert consult.stated_shifts(example) == {"pairs": [(6.37, 104.6), (3.47, 58.3), (0.73, 15.8)], "1H": [11.72], "13C": [201.7]}


def test_without_a_prediction_the_shifts_the_reply_states_are_tested(example, no_knowns):
    structures = [{"smiles": "CB(O)O", "name": "methylboronic acid", "explains": "1H 2.05", "stated": {"pairs": [], "1H": [2.05], "13C": []}},
                  {"smiles": "CB1OB(C)OB(C)O1", "name": "trimethylboroxine", "explains": "", "stated": {"pairs": [], "1H": [0.4], "13C": []}},
                  {"smiles": "CC(C)(C)B(O)O", "name": "tert-butylboronic acid", "explains": ""}]
    weighed = consult.weigh(example, structures, _shifts({}))   # the predictor predicts none of them
    assert [item["name"] for item in weighed["kept"]] == ["methylboronic acid"]
    assert weighed["kept"][0]["evidence"]["stated"] and weighed["kept"][0]["evidence"]["explains"] == ["1H 2.05"]
    assert [item["name"] for item in weighed["dropped"]] == ["trimethylboroxine", "tert-butylboronic acid"]
    assert weighed["why"] == ("Of those, 1 could not be predicted and the reply stated no shifts for it, so only a mass or a 19F "
                              "or 31P signal could have kept it.")


def test_the_one_look_says_what_the_app_did_to_the_spectra_and_learned_of_the_screen(example, monkeypatch):
    # from the stack's producers: offset, medium, hidden regions, screen, balance, run owner
    text = consult.digest(example)
    head = text.split("WHAT THE APP DID TO THE SPECTRA AND LEARNED OF THE SCREEN BEFORE COMPARING\n")[1].split("\n\n")[0]
    assert head.startswith("S2 HSQC: shifts moved by ") and "ppm (13C) to put residual methanol on its measured shifts" in head
    from reactionnmr import batch
    fakes = {"medium": [{"name": "water", "role": "reaction solvent", "smiles": "O"}],
             "conditioned": {"hidden": [(4.70, 4.95, 12)]},
             "balance": [{"name": "Crude", "basis": "the loading in the conditions",
                          "groups": [{"sentence": "Aryl groups: 0.62 of the loading; the rest is not in solution or not found."}]}]}
    real = consult._produced   # faked where consult reads them: the spectra themselves are conditioned as before
    monkeypatch.setattr(consult, "_produced", lambda module, name, *arguments: fakes[name] if name in fakes else real(module, name, *arguments))
    example.put(batch.SHARED, {"id": batch.SHARED, "reactions": ["W-1", "W-2", "W-3"], "reaction": "W-2", "call": "hit",
                               "why": "a product absent from both controls", "consumed": ["benzaldehyde mostly gone by UV area"]})
    text = consult.digest(example)
    assert "The medium, whose lines and 13C satellites were taken away before the peaks were picked: water (reaction solvent)" in text
    assert "S1 1H: hidden by the medium, where a compound shows only above the floor given: 4.70 to 4.95 ppm (floor S/N 12)" in text
    assert ("This reaction (W-2) is one of a screen of 3: W-1, W-2, W-3. Compared with the others the app calls it hit: "
            "a product absent from both controls.") in text and "Consumed: benzaldehyde mostly gone by UV area." in text
    assert ("Balance per group in Crude (against the loading in the conditions): Aryl groups: 0.62 of the loading; the rest is "
            "not in solution or not found.") in text
    fakes["medium"] = None   # a producer giving nothing (or failing: _produced gives None) leaves its section out
    assert "The medium, whose lines" not in consult.digest(example)


def test_a_pooled_candidate_says_where_it_came_from_and_an_open_mass_its_compositions(example, monkeypatch):
    controller = AnalysisController(example)
    pooled = controller.add_structure("O=C(O)c1ccccc1", "benzoic acid", source="pooled from W-1")["id"]
    example.put("candidate", dict(example.get("candidate", pooled), origin="pooled", source="pooled from W-1"))
    assert "O=C(O)c1ccccc1 [pooled from W-1]" in consult.digest(example)
    from reactionnmr import candidate_pool
    monkeypatch.setattr(candidate_pool, "compositions", lambda mass, flask, tolerance: [
        {"text": "2 styrene + O", "formula": "C16H16O", "parts": []}])
    monkeypatch.setattr(candidate_pool, "explain", lambda composition, flask: [
        {"smiles": "CC(CC(=O)c1ccccc1)c1ccccc1", "steps": ["A radical adds to styrene.", "Trapped by oxygen."]}])
    lines = consult._composition_lines(example, consult.packet(example), [{"label": "Q3", "neutral_mass": 224.2, "tolerance": .3}])
    assert lines == ["Q3: M 224.2 = 2 styrene + O (C16H16O)\n  by mechanism: CC(CC(=O)c1ccccc1)c1ccccc1: A radical adds to "
                     "styrene.; Trapped by oxygen."]


def test_what_the_model_asked_for_and_was_given_is_shown_one_line_each(example):
    example.put("consultation", {"id": "c", "requests": [
        {"name": "zoom_1h", "input": {"spectrum": "S1", "low_ppm": 2.1, "high_ppm": 2.25}, "error": False, "answer": "S1 1H, 2.100 to 2.250 ppm: 3 picked peaks"},
        {"name": "map_partners", "input": {"spectrum": "S9", "ppm": 2.17}, "error": True, "answer": "map_partners failed: No spectrum S9"}]})
    assert consult.request_lines(example) == [
        "Asked: zoom_1h (high_ppm 2.25, low_ppm 2.1, spectrum S1) -> S1 1H, 2.100 to 2.250 ppm: 3 picked peaks",   # as the store keeps the input: keys sorted
        "Asked: map_partners (ppm 2.17, spectrum S9) -> could not be answered: map_partners failed: No spectrum S9"]


def test_stated_shifts_enter_the_comparison_only_without_a_prediction_or_where_it_fits_nothing(example):
    # the prediction keeps priority; a consultation's stated shifts replace it only where it
    # fits nothing open and they do, with a note of how far off it was
    from reactionnmr.screening_workflow import expected_sources
    controller = AnalysisController(example)
    acid = controller.add_structure("OC(=O)c1ccccc1", "benzoic acid", source=consult.ORIGIN)["id"]
    given = {"pairs": [(8.08, 130.2)], "1H": [11.5], "13C": [172.5]}
    record = consult.keep_stated(example, acid, given, prefer=False)
    assert record["origin"] == "consultation" and record["note"] == "shifts as assigned by the consultation"
    carbon = {row["shift_ppm"]: row for row in record["resonances"]["13C"]}
    assert len(carbon[130.2]["atom_ids"]) == 2 and len(carbon[172.5]["atom_ids"]) == 1   # an ortho CH class; the carboxyl
    assert any(":generated-H-" in identifier for row in record["resonances"]["1H"] for identifier in row["atom_ids"])
    experiment = next(item for item in example.list("experiment") if item.get("isotopes") == ["1H"])
    candidates = [example.get("candidate", acid)]
    prediction = {"id": "p", "candidate_id": acid, "status": "completed",
                  "bundle": {"accepted_solvent": experiment.get("solvent"), "resonances": {"1H": [{"shift_ppm": 7.9, "atom_ids": []}]}}}
    references = example.list("literature-reference")
    assert expected_sources(candidates, [], references, experiment)[acid]["origin"] == "consultation"   # no prediction
    assert expected_sources(candidates, [prediction], references, experiment)[acid]["id"] == "p"      # the prediction first
    preferred = consult.keep_stated(example, acid, given, prefer=True, note="predicted 7.90 / 128.0, assigned 8.08 / 130.2")
    chosen = expected_sources(candidates, [prediction], example.list("literature-reference"), experiment)[acid]
    assert chosen["id"] == preferred["id"] and chosen["note"] == "predicted 7.90 / 128.0, assigned 8.08 / 130.2"


def test_an_lc_ms_run_of_another_sample_is_named_and_its_ions_are_clues_only(example, monkeypatch):
    example.put("settings", {"id": "project-policy", "lcms_trace": "UV 254 nm", "lcms_peaks": RUN_PEAKS})
    from reactionnmr import headless
    owner = {"own": False, "why": "the run's sample name differs", "identity": {"sample": "XY-9-wash", "injected_at": "2026-11-17 14:02"}}
    monkeypatch.setattr(headless, "run_owner", lambda store, sample_id: owner, raising=False)
    assert ("The LC-MS run of T1 (Crude) is of the sample XY-9-wash, injected 2026-11-17 14:02, not of this NMR sample: use its "
            "ions as clues only, not as evidence that a compound is in this tube (the run's sample name differs).") in consult.digest(example)
    monkeypatch.setattr(headless, "run_owner", lambda store, sample_id: dict(owner, own=True), raising=False)
    assert "not of this NMR sample" not in consult.digest(example)


def test_where_the_comparison_judges_by_a_1h_fit_only_no_proposal_is_taken_out(example, monkeypatch):
    # a sample with 1H and 19F only: no distinct-evidence rows, words from the share of a whole-spectrum fit; the guard took
    # out the enaminone in two of three replies as an alternative of DIPEA's conjugate acid or the benzoic acid
    controller = AnalysisController(example)
    acid = controller.add_structure("CCN(C(C)C)C(C)C", "DIPEA", source="drawn")["id"]
    enaminone = controller.add_structure("CC(C)N(/C=C/C(=O)c1ccccc1)C(C)C", "enaminone", source=consult.ORIGIN)["id"]
    example.put("consultation", {"id": "c", "look": 2, "before": {acid: "Tentative"}, "candidate_ids": [enaminone]})
    rows = {acid: {"mixture_fit": {"trades_with": [enaminone]}}, enaminone: {"mixture_fit": {"trades_with": [acid]}}}
    monkeypatch.setattr(consult, "_rows", lambda store: rows)
    monkeypatch.setattr(consult, "_words", lambda store: {acid: "Cannot tell apart", enaminone: "Tentative"})
    assert consult.guard(example) == [] and example.get("candidate", enaminone).get("included", True)


def test_the_reply_s_word_for_each_listed_compound_is_read_strictly():
    """listed_judged: a line is kept only whole; nothing is guessed."""
    text = json.dumps({"findings": "x", "signals": [], "listed_judged": [
        {"label": "C2", "word": "Likely", "amount": 0.45, "why": "OCH2 triplet 3.635 with the 1.57 multiplet"},
        {"label": "C2", "word": "Found", "amount": 1, "why": "a second line for the same compound"},   # each label once
        {"label": "C9", "word": "Found", "amount": 1, "why": "not a listed compound"},
        {"label": "C3", "word": "Tentative", "amount": 1, "why": "not one of the four words"},
        {"label": "C4", "word": "Found", "amount": "about 1", "why": "an amount in words"},
        {"label": "C5", "word": "Found", "amount": -1, "why": "a negative amount"},
        {"label": "C6", "word": "Found", "amount": True, "why": "a true for an amount"},
        {"label": "C7", "word": "Not found", "amount": None, "why": ""},                              # no why
        {"label": "C8", "word": "Not found", "amount": None, "why": "no three-spin ring pattern",
         "not_its_own": [7.603, "8.29", True, None]}]})   # only numbers are kept; the line stays
    judged = consult.read_judged(text, ["C2", "C3", "C4", "C5", "C6", "C7", "C8"])
    assert judged == [{"label": "C2", "word": "Likely", "amount": .45, "why": "OCH2 triplet 3.635 with the 1.57 multiplet", "not_its_own": []},
                      {"label": "C8", "word": "Not found", "amount": None, "why": "no three-spin ring pattern", "not_its_own": [7.603]}]
    assert consult.read(text, labels=["C2"])["judged"][0]["word"] == "Likely" and consult.read("{}")["judged"] == []


def test_the_one_look_shows_the_evidence_of_the_undecided_listed_compounds_and_asks_for_their_words(example):
    """A nitration tube and a 1H-only amide coupling: the evidence for the listed compounds was the part the model was not shown."""
    data = consult.packet(example)
    undecided = dict(data, listed=[dict(item, word="Tentative") if number == 0 else dict(item, word="Found")
                                   for number, item in enumerate(data["listed"])])
    text = consult.digest_parts(example, undecided)[0]
    head = data["listed"][0]
    assert consult.JUDGED_HEADING in text and '"listed_judged": [' in text and "- listed_judged: one entry" in text
    block = text.split(consult.JUDGED_HEADING)[1]
    assert block.split("\n")[2].startswith(f"{head['label']}: {head['smiles']}")   # only the undecided one is judged
    assert not any(line.startswith(item["label"] + ": ") for item in data["listed"][1:] for line in block.split("\n\n")[0].split("\n"))
    settled = dict(data, listed=[dict(item, word="Found") for item in data["listed"]])
    assert "listed_judged" not in consult.digest_parts(example, settled)[0]   # nothing undecided: the form as before


def test_the_reply_s_words_reach_the_record_beside_the_rule_s_by_both_routes_and_lead_where_the_rule_judged(example, unweighed):
    session = Session(example)
    text, data, signals = consult.digest_parts(example)
    labels = {item["label"]: item["id"] for item in data["listed"]}
    rule = consult._words(example)
    first, second = [item for item in data["listed"] if item["id"] in rule]   # the two the rule judged, both Found
    answer = json.dumps({"findings": "f", "signals": [], "listed_judged": [
        {"label": first["label"], "word": "Likely", "amount": 0.45, "why": "its 3.64 triplet"},
        {"label": second["label"], "word": "Not found", "amount": None, "why": "no 7.3 doublet"}]})
    batches = [(text, [f"Q{n}" for n in range(1, len(signals) + 1)])]
    said = {f"Q{n}": entry["text"] for n, entry in enumerate(signals, 1)}
    pasted = consult.pasted_focused(answer, batches, said, [item["smiles"] for item in data["listed"]], labels, data["lcms"],
                                    consult.places(signals))
    keyed = consult.Focused(example, data, "key", client=Client(Stream(pieces(answer))), parts=(text, signals)).result()
    assert pasted["judged"] == keyed["judged"] and [item["word"] for item in keyed["judged"]] == ["Likely", "Not found"]
    consult.suggest(session, dict(pasted, text=answer), text)
    record = example.list("consultation")[-1]
    assert record["judged"][0] == {"label": first["label"], "word": "Likely", "amount": .45, "why": "its 3.64 triplet",
                                   "not_its_own": [], "candidate_id": first["id"], "rule": rule[first["id"]]}
    now = consult.reading(example, first["id"])   # the reply judged it: its word leads
    assert (now["reply"], now["amount"], now["lead"], now["word"]) == ("Likely", .45, "reply", "Likely")
    assert consult.reading(example, "no such compound")["reply"] is None
    lines = consult.reading_lines(example, {first["id"]: "1-pentanol"})
    assert lines[0] == consult.READING_TITLE + ":" and lines[1] == "1-pentanol: Likely, 0.45 per mole of product (its 3.64 triplet)"
    assert lines[2].startswith(f"{second['label']}: Not found (no 7.3 doublet)")


def test_a_multiplet_taken_out_by_a_rule_for_knowns_is_shown_apart_with_the_rule_that_took_it(example):
    """A 1H-only amide coupling: an enaminone's 5.748 d was taken as a 13C satellite of dichloromethane placed at 5.57 and was then in
    neither the open list nor any compound's evidence."""
    text = consult.digest_parts(example)[0]
    assert consult.ORPHAN_HEADING in text
    section = text.split(consult.ORPHAN_HEADING)[1].split("\n\n")[0]
    assert re.search(r"\n\S+ 1H [\d.]+ \([^)]*\): taken as ", section)


def test_a_credit_a_later_reply_says_is_another_compound_s_is_marked_contested_and_no_longer_explains(example, unweighed):
    """A 1H-only amide coupling's variant reply: "the 7.603 signal given to the enaminone is not its own"."""
    _, data, signals = consult.digest_parts(example)
    labels = {item["label"]: item["id"] for item in data["listed"]}
    where = consult.places(signals)
    one = next(label for label, place in where.items() if place["kind"] == "1H")   # a signal of one multiplet
    record, = consult.credit(example, {"labels": labels, "places": where, "signals": [
        {"signal": one, "likely": "the foot of a C5 line", "listed": ["C5"], "smiles": []}]}, "look-1")
    assert len(consult._credited(example)) == 1
    inside = where[one]["signal"]["ppm"]
    elsewhere = {"labels": labels, "judged": [{"label": "C5", "word": "Likely", "amount": None, "why": "w", "not_its_own": [inside + 3.]}]}
    assert consult.contest(example, elsewhere, "look-2") == []   # a shift the credit does not cover changes nothing
    marked, = consult.contest(example, dict(elsewhere, judged=[dict(elsewhere["judged"][0], not_its_own=[inside])]), "look-2")
    assert marked["id"] == record["id"] and marked["contested_by"] == "look-2" and marked["contested_at"]
    assert example.list(consult.CREDIT_KIND)[0]["contested_by"] == "look-2"   # kept, as contested
    assert consult._credited(example) == []                                  # and no longer explains the signal


def test_the_one_look_s_question_is_the_same_text_in_every_process(tmp_path):
    """Two processes with different hash seeds build the same question: a cached prompt is
    paid for once, and two runs can be compared line by line."""
    import os
    import subprocess
    import sys

    import reactionnmr
    code = ("import sys; from pathlib import Path; from reactionnmr import consult; from reactionnmr.example import unpack_example; "
            "from reactionnmr.store import Store\n"
            "with Store(unpack_example(Path(sys.argv[1]) / 'tarragon.rnmr', 'tarragon')) as store:\n"
            "    sys.stdout.buffer.write(consult.digest(store).encode('utf-8'))")
    source = str(Path(reactionnmr.__file__).resolve().parents[1])
    texts = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=source + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   QT_QPA_PLATFORM="offscreen")
        folder = tmp_path / seed
        folder.mkdir()
        texts.append(subprocess.run([sys.executable, "-c", code, str(folder)], env=env, capture_output=True, check=True, timeout=600).stdout)
    assert texts[0] and texts[0] == texts[1]


def test_the_reply_s_word_leads_wherever_it_judged_with_the_rule_s_kept(example):
    """Claude decides the undecided, as in the Analysis: wherever the reply judged a
    compound its word leads, with the rule's word kept, also where the rule said Found or Not found; with no
    consultation nothing changes."""
    ids = {item.get("name"): item["id"] for item in example.list("candidate")}
    first, second = ids["DMC-1 (4'-O-methyldavidigenin)"], ids["DMC-2 (4-O-methyldavidigenin)"]   # the example's rule calls both Found
    tentative = {"word": "Tentative", "state": "tentative", "reason": "a signal of its own is near a peak.", "ratio": .5}
    assert consult.lead_result(example, first, tentative) is tentative   # no consultation: no change
    example.put("consultation", {"id": "look", "created_at": "2026-11-24T12:00:00", "judged": [
        {"candidate_id": first, "label": "C1", "word": "Likely", "amount": .3, "why": "its 10.0 s", "rule": "Tentative",
         "not_its_own": [7.6]},
        {"candidate_id": second, "label": "C2", "word": "Possibly", "amount": None, "why": "only shared lines", "rule": "Cannot tell apart",
         "not_its_own": []}]})
    led = consult.lead_result(example, first, tentative)
    assert (led["word"], led["state"], led["source"]) == ("Likely", consult.judged_state("Likely"), consult.SOURCE_REPLY)
    assert (led["rule_word"], led["judged_amount"], led["ratio"], led["contested"]) == ("Tentative", .3, .5, [7.6])   # amounts apart
    assert led["reason"].startswith("The LLM's reading: its 10.0 s. From the spectra alone: Tentative")
    assert consult.lead_result(example, second, dict(tentative, word="Cannot tell apart", state="apart"))["word"] == "Possibly"
    found = {"word": "Found", "state": "found", "reason": "its own signals are seen.", "ratio": 1.}
    contested = consult.lead_result(example, first, found)   # the rule said Found; the reply's Likely leads
    assert (contested["word"], contested["source"], contested["rule_word"]) == ("Likely", consult.SOURCE_REPLY, "Found")
    gone = consult.lead_result(example, first, dict(found, word="Not found", state="not_found"))
    assert (gone["word"], gone["source"], gone["rule_word"]) == ("Likely", consult.SOURCE_REPLY, "Not found")
    assert consult.source_note(led) == "The LLM's reading, 0.3 per mole of product (its 10.0 s). From the spectra alone: Tentative."
    assert consult.source_note(contested) == "The LLM's reading, 0.3 per mole of product (its 10.0 s). From the spectra alone: Found."
    unjudged = next(identifier for identifier in ids.values() if identifier not in (first, second))
    assert consult.lead_result(example, unjudged, found) is found   # a compound no reply judged: the rule's, unchanged
    # no amount stands beside the reply's Not found: the app's own is kept apart
    example.put("consultation", {"id": "later", "created_at": "2026-11-25T12:00:00", "judged": [
        {"candidate_id": second, "label": "C2", "word": "Not found", "amount": None, "why": "no signal of its own", "rule": "Found", "not_its_own": []}]})
    absent = consult.lead_result(example, second, dict(found, ratio=.99))
    assert (absent["word"], absent["ratio"], absent["rule_ratio"]) == ("Not found", None, .99)
    now = consult.reading(example, first)
    assert (now["lead"], now["word"], now["rule"], now["source"]) == ("reply", "Likely", "Found", consult.SOURCE_REPLY)


def test_a_satellite_foot_or_wing_explains_a_multiplet_only_as_one():
    """26 of 32 multiplets the knowns took as a 13C satellite, foot or wing of a line were far larger than one can be (an
    enaminone's 5.748 d at 265 % of the line it was called a satellite of) and 9 had a J of their own."""
    def row(ppm, area, category="s", couplings=(), wide=.01):
        return {"ppm": ppm, "range_ppm": [ppm - wide, ppm + wide], "integral": area, "category": category, "couplings_hz": list(couplings)}
    parent, satellite, mirror = row(5.57, 1000.), row(5.74, 5.), row(5.40, 5.2)
    rows = [parent, satellite, mirror]
    assert consult._side_holds(satellite, rows, 5.74, "satellite", 5.57)   # 0.5 % of its line, its mirror seen
    assert not consult._side_holds(satellite, [parent, satellite], 5.74, "satellite", 5.57)   # its mirror place empty
    doublet = row(5.748, 2650., "d", [12.4])
    assert not consult._side_holds(doublet, [parent, doublet, mirror], 5.74, "satellite", 5.57)   # 265 % of the line
    foot, dd = row(7.20, 10.), row(7.188, 97., "dd", [20., 1.9])
    chloroform = row(7.26, 1000., wide=.02)
    assert consult._side_holds(foot, [chloroform, foot], 7.22, "foot", 7.26)   # 1 %, no J of its own
    assert not consult._side_holds(dd, [chloroform, dd], 7.22, "foot", 7.26)   # a resolved dd is no foot
    assert consult._side_holds(chloroform, [chloroform], 7.25, "foot", 7.26)   # the parent's own multiplet


def test_a_row_shows_the_reply_s_amount_in_the_table_s_unit_and_keeps_the_app_s_own_beside_it():
    """A saved Wittig run: the app read benzaldehyde on a weak line as 0.0303 per mole of the Z alkene; the
    reply read the aldehyde singlet as 5.8 on the same basis, and the table showed 0.0303 whatever the reply said."""
    from reactionnmr import composition
    reply = json.dumps({"listed_judged": [
        {"label": "C1", "word": "Found", "amount": 5.8, "per": "C2", "from": "10.03 s (1 H)", "why": "its aldehyde singlet"},
        {"label": "C2", "word": "Found", "amount": 1, "per": "C2", "from": "5.95 d (1 H)", "why": "its alkene doublets"},
        {"label": "C3", "word": "Likely", "amount": 2.9, "per": "C9", "from": 12, "why": "its methyl singlet"},      # per: no listed label
        {"label": "C4", "word": "Possibly", "amount": None, "why": "nothing to integrate"}]})
    lines = consult.read_judged(reply, ["C1", "C2", "C3", "C4"])
    assert [(line.get("per"), line.get("from", "")) for line in lines] == [("C2", "10.03 s (1 H)"), ("C2", "5.95 d (1 H)"), (None, ""), (None, "")]
    ids = {"C1": "aldehyde", "C2": "alkene", "C3": "ester", "C4": "acid"}

    class Kept:
        def list(self, kind):
            return [{"created_at": "1", "judged": [dict(line, candidate_id=ids[line["label"]], per_id=ids.get(line.get("per"))) for line in lines]}]

    store, product = Kept(), {"id": "alkene", "by": "intended product"}
    measured = {"word": "Found", "state": "found", "reason": "", "ratio": .0303, "low": .03, "high": 5.53, "ratio_text": "by NMR (1 signal)",
                "ratio_reference": dict(product)}
    shown = consult.lead_result(store, "aldehyde", measured, product, ["alkene"], {"alkene": "the Z alkene"})
    assert shown["ratio"] == 5.8 and shown["rule_ratio"] == .0303 and shown["ratio_by"] == "reply" and shown["low"] == shown["high"] == 5.8
    assert shown["ratio_text"] == ("The LLM's reading: 5.8 per mole of the Z alkene, read from 10.03 s (1 H). "
                                   "The app's own measurement: 0.03 (by NMR (1 signal)).")
    amount, how = composition._amount(shown, {"signals": [{"used": True}], "spread": None, "flags": ["fit and integral disagree"]})
    assert amount == {"amount": 5.8, "low": None, "high": None, "by": "Claude"} and how == shown["ratio_text"]
    # the compound that is 1 keeps its 1; a line with no amount keeps the app's; with no unit named the product's is taken
    assert consult.lead_result(store, "alkene", dict(measured, ratio=1.), product, ["alkene"])["ratio"] == 1.
    assert "ratio_by" not in consult.lead_result(store, "acid", dict(measured, ratio=.2), product, ["alkene"])
    assert consult.lead_result(store, "ester", dict(measured), product, ["alkene"])["ratio"] == 2.9
    # another unit on screen (the aldehyde set to 1 by the chemist): through the reply's own amount of that compound
    chosen = {"id": "aldehyde", "by": "chosen"}
    assert consult.reply_ratio(store, consult.judged_line(store, "alkene"), chosen, ["alkene"]) == pytest.approx(1 / 5.8)
    assert consult.reply_ratio(store, consult.judged_line(store, "alkene"), {"id": "acid", "by": "chosen"}, ["alkene"]) is None   # the reply gave it none
    assert consult.reply_ratio(store, consult.judged_line(store, "acid"), product, ["alkene"]) is None


def test_a_set_judged_together_shows_its_amount_once_on_the_first_members_row():
    """A real crude: the reply judged an imidate's two stereo rows together ("C20/C21", 2.24 per mole of the
    amide C4) and the table showed the app's own 0.41 on one row and nothing on the other. The set is one family: its
    amount, in the table's unit, on the first member's row; the other shows none and says where it is."""
    reply = json.dumps({"listed_judged": [
        {"label": "C4", "word": "Found", "amount": 1, "per": "C4", "from": "3.449 quint (1 H)", "why": "its NCH"},
        {"label": "C9", "word": "Found", "amount": 2.0, "per": "C4", "from": "1.320 s (18 H)", "why": "the standard"},
        {"label": "C20/C21", "word": "Found", "amount": 2.24, "per": "C4", "from": "4.160 quint (1 H)", "why": "OCH 4.95 / 74.6"}]})
    lines = consult.read_judged(reply, ["C4", "C9", "C20", "C21"])
    members = [line for line in lines if line.get("set")]
    assert [(line["label"], line["amount"], line["set_amount"], line.get("per")) for line in members] == [("C20", None, 2.24, "C4"), ("C21", None, 2.24, "C4")]
    ids = {"C4": "amide", "C9": "standard", "C20": "imidate-e", "C21": "imidate-z"}

    class Kept:
        def list(self, kind):
            return [{"created_at": "1", "judged": [dict(line, candidate_id=ids[line["label"]], per_id=ids.get(line.get("per"))) for line in lines]}]

    store, unit = Kept(), {"id": "standard", "by": "internal standard"}
    measured = {"word": "Found", "state": "found", "reason": "", "ratio": .41, "ratio_text": "by NMR (1 signal)"}
    first = consult.lead_result(store, "imidate-e", dict(measured, ratio=None), unit, ["amide"], {"standard": "the standard"})
    other = consult.lead_result(store, "imidate-z", measured, unit, ["amide"], {"imidate-e": "the E imidate"})
    assert first["ratio"] == pytest.approx(1.12) and "C20 / C21 together" in first["ratio_text"]
    assert other["ratio"] is None and other["rule_ratio"] == .41 and "the E imidate" in other["ratio_text"]


def test_a_reply_that_gives_only_the_most_there_can_be_shows_that_bound_not_the_app_s_amount():
    """A reply may give a bound: the reply called a carbamate Possibly, amount null, "under 0.07 by
    methyl count", and the row showed the app's 0.83. A bound in the line's own unit is shown instead, as "below"."""
    from reactionnmr import composition
    reply = json.dumps({"listed_judged": [
        {"label": "C4", "word": "Found", "amount": 1, "per": "C4", "why": "its NCH"},
        {"label": "C9", "word": "Found", "amount": 2.0, "per": "C4", "why": "the standard"},
        {"label": "C30", "word": "Possibly", "amount": None, "at_most": .14, "per": "C4", "why": "under 0.07 by methyl count"},
        {"label": "C31", "word": "Likely", "amount": .2, "at_most": .5, "per": "C4", "why": "an amount given: no bound kept"}]})
    lines = {line["label"]: line for line in consult.read_judged(reply, ["C4", "C9", "C30", "C31"])}
    assert lines["C30"]["at_most"] == .14 and "at_most" not in lines["C31"]
    ids = {"C4": "amide", "C9": "standard", "C30": "carbamate", "C31": "other"}

    class Kept:
        def list(self, kind):
            return [{"created_at": "1", "judged": [dict(line, candidate_id=ids[line["label"]], per_id=ids.get(line.get("per"))) for line in lines.values()]}]

    shown = consult.lead_result(Kept(), "carbamate", {"word": "Possibly", "state": "possibly", "reason": "", "ratio": .83},
                                {"id": "standard", "by": "internal standard"}, ["amide"], {"standard": "the standard"})
    assert shown["ratio"] is None and shown["at_most"] == pytest.approx(.07) and shown["rule_ratio"] == .83
    assert "below 0.07 per mole of the standard" in shown["ratio_text"]
    assert composition._amount(shown, {})[0] == {"amount": None, "low": None, "high": pytest.approx(.07), "by": "Claude"}


def test_the_proposals_check_gives_up_on_a_prediction_that_does_not_come_back(example, monkeypatch, no_knowns):
    """One run waited ten minutes here. The limit is against a prediction that hangs: the proposals are
    then listed without the check, and it is said."""
    import threading
    stuck = threading.Event()
    monkeypatch.setattr(consult, "WEIGH_S", .2)
    weighed = consult.weigh(example, [{"smiles": "CC(=O)c1ccccc1", "name": "acetophenone"}], lambda smiles, solvent: stuck.wait(5))
    stuck.set()
    if weighed["why"]:   # something was open, so the check was tried
        assert not weighed["checked"] and [item["name"] for item in weighed["kept"]] == ["acetophenone"]
        assert weighed["why"].startswith("The shift prediction was not back within")


def test_a_roesy_is_listed_with_each_cross_peak_s_sign_against_the_diagonal_and_a_tocsy_without_signs():
    """1H / 1H maps other than COSY reach the spectra list: a ROESY's cross-peak opposite the diagonal is through space,
    one of the diagonal's sign is exchange (two forms of one compound); a magnitude map gets no signs."""
    axis = np.linspace(10.0, 0.0, 1001)

    def spot(h, v, height):
        return height * np.exp(-((axis[None, :] - h) / .05) ** 2 - ((axis[:, None] - v) / .05) ** 2)

    diagonal = sum(spot(ppm, ppm, 10.0) for ppm in (7.3, 4.6, 6.86, 7.57, 1.0))
    roe = spot(7.3, 4.6, -1.0) + spot(4.6, 7.3, -1.0)          # through space: opposite the diagonal
    exchange = spot(6.86, 7.57, 1.0) + spot(7.57, 6.86, 1.0)  # two forms: the diagonal's sign
    arrays = {"x": axis, "y": axis}

    class Store:
        def read_array(self, key):
            return arrays[key]

    def picked(kind, data, name):
        arrays[name] = data
        experiment = {"id": name, "kind": kind, "isotopes": ["1H", "1H"], "data_hash": name,
                      "axes": [{"values_hash": "x"}, {"values_hash": "y"}]}
        return consult._pick_map(Store(), experiment, {})

    columns, peaks = picked("ROESY", diagonal + roe + exchange, "roesy")
    assert "opposite is through space" in columns
    texts = {peak["text"] for peak in peaks}
    assert {"7.30 / 4.60 (opposite)", "7.57 / 6.86 (same)"} <= texts
    columns, peaks = picked("TOCSY", diagonal + roe + exchange, "tocsy")
    assert columns == "cross-peaks: 1H / 1H in ppm" and "7.30 / 4.60" in {peak["text"] for peak in peaks}
    columns, peaks = picked("ROESY", np.abs(diagonal + roe + exchange), "magnitude")
    assert columns == "cross-peaks: 1H / 1H in ppm" and not any("(" in peak["text"] for peak in peaks)


def test_a_listed_compound_s_isotope_label_is_said_with_what_it_means(example):
    from reactionnmr.adapters.structures import LABELED
    assert LABELED not in consult.question(consult.packet(example))   # said only where a compound carries a label
    first = next(candidate for candidate in example.list("candidate") if candidate.get("included", True))
    example.put("candidate", dict(first, smiles="CC(=O)[15NH2]"))
    text = consult.question(consult.packet(example))
    line = next(line for line in text.splitlines() if "CC(=O)[15NH2]" in line)
    assert line.startswith("C") and "15N at N4" in line and LABELED in text


def test_a_reply_s_amounts_keep_their_own_unit_where_the_table_s_would_drop_them():
    """Ten virtual crudes: a Quick analysis gave amounts per mole of the product, the table's unit compound
    was a starting material the reply gave no amount for (or the table had none), and every amount of the reply was
    dropped from the rows."""
    lines = [{"candidate_id": "product", "word": "Found", "amount": 1, "per_id": "product"},
             {"candidate_id": "isomer", "word": "Likely", "amount": 2.9, "per_id": "product"},
             {"candidate_id": "thiol", "word": "Likely", "amount": 0.9},          # no unit named: the intended product's
             {"candidate_id": "halide", "word": "Possibly", "amount": None}]

    class Kept:
        def list(self, kind):
            return [{"created_at": "1", "judged": lines}]

    store, unit = Kept(), {"id": "product", "by": "reply"}
    own = {"id": "halide", "by": "largest scheme compound"}
    assert consult.reply_unit(store, own, ["product"]) == unit            # the reply gave the table's unit compound no amount
    assert consult.reply_unit(store, None, ["product"]) == unit           # the table had no unit compound
    chosen = {"id": "halide", "by": "chosen"}
    assert consult.reply_unit(store, chosen, ["product"]) is chosen       # the chemist's choice stands
    mine = {"id": "isomer", "by": "largest found compound"}
    assert consult.reply_unit(store, mine, ["product"]) is mine           # the reply's amounts convert into it: unchanged
    measured = {"word": "Found", "state": "found", "reason": "", "ratio": None, "low": None, "high": None, "ratio_text": ""}
    names = {"product": "the product"}
    assert consult.lead_result(store, "isomer", dict(measured), unit, ["product"], names)["ratio"] == 2.9
    assert consult.lead_result(store, "thiol", dict(measured), unit, ["product"], names)["ratio"] == 0.9
    led = consult.lead_result(store, "product", dict(measured), unit, ["product"], names)
    assert led["ratio"] == 1.0 and led["ratio_by"] == "reply" and led["ratio_reference"] == unit
    # the app's own amounts go into the same unit through its own measurement of that compound, or show none
    app = dict(measured, ratio=1.0, low=0.8, high=1.2, ratio_text="From its signal at 7.20 ppm.")
    moved = consult.in_reply_unit(app, 0.5, unit, "the product")
    assert (moved["ratio"], moved["low"], moved["high"]) == (2.0, 1.6, 2.4) and moved["ratio_reference"] == unit
    assert moved["ratio_text"] == "From its signal at 7.20 ppm. Shown per mole of the product, by the app's own measurement of it."
    blank = consult.in_reply_unit(app, None, unit, "the product")
    assert blank["ratio"] is None and blank["rule_ratio"] == 1.0 and "but not the product" in blank["ratio_text"]
    lines[:] = [dict(line, amount=None) for line in lines]
    assert consult.reply_unit(store, own, ["product"]) is own             # no amount in the reply: nothing to keep


def test_the_quick_question_states_each_lc_ms_peak_s_time_and_ions(example):
    """The section read keys the peaks do not have and printed "RT ? min, m/z ? ()" for every peak."""
    from types import SimpleNamespace
    example.put("settings", {"id": "project-policy", "lcms_trace": "UV 254 nm", "lcms_peaks": RUN_PEAKS})
    data = consult.packet(example)
    text = consult.quick_question(SimpleNamespace(store=example), data, {"peaks_text": ""})
    section = text[text.index("LC-MS DATA"):].split("\n\n")[0]
    peak = data["lcms"][0]["peaks"][0]
    assert "?" not in section and "()" not in section
    assert f"RT {peak['retention_time_min']:.2f} min, m/z {peak['ions'][0]['mz']:.1f}" in section
