import re
import pytest

from reactionnmr import claims, consult, evidence_table, flask_balance, sheet, signal_table
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

HEADS = ("THE SHEET (", "1. QUALITY AND NOISE", "2. BALANCE", "3. EVERY SIGNAL ABOVE THE NOISE", "3b. C-H TABLE FROM THE 2D MAPS", "4. LISTED COMPOUNDS, FAMILIES AND TESTS",
         "5. SIGNALS NO LISTED COMPOUND CLAIMS", "6. LC-MS COMPONENTS", "7. MEASURED ALREADY")


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


def test_the_sheet_has_its_parts_in_the_order_the_work_goes_and_measures_its_last_part_once(tarragon):
    sample = tarragon.list("analysis")[-1]["sample_id"]
    packet = consult.packet(tarragon)
    said = sheet.text(tarragon, sample, packet)
    places = [said.index(head) for head in HEADS]
    assert places == sorted(places) and said.startswith(HEADS[0])
    assert sheet.labels(tarragon) == {item["id"]: item["label"] for item in packet["listed"]}   # the labels every question to a model uses
    found = sheet.data(tarragon, sample, packet)
    assert set(found) == {"labels", "quality", "balance", "table", "claims", "groups", "amounts", "families", "components", "measured", "evidence", "lcms",
                          "suggestions", "references", "annotations", "names", "ties", "batch", "connectivity"}
    assert found["references"] == [] and found["annotations"] == {"assigned": [], "integrated": []} and sheet.THEIRS not in said
    # every signal of the typed table is one line, with who has it
    items = [item for spectrum in found["table"]["spectra"] for item in spectrum["items"]]
    lines = said[said.index(HEADS[3]):said.index(HEADS[4])].splitlines()
    assert len(set(re.findall(r"\b(M\d+) -?\d", "\n".join(lines)))) == min(len(items), sheet.MOST_SIGNALS), sorted({item["id"] for item in items} - set(re.findall(r"\b(M\d+) ", "\n".join(lines))))   # a known's signals by owner, at the end
    assert all(": " in line and (" H: " in line or " %: " in line) for line in lines if line.startswith("  M"))
    # the last part is measured once per analysis and found again
    kept = tarragon.list(sheet.KIND, id=sample)[-1]
    assert kept["revision"] == tarragon.revision and kept["lines"] == found["measured"] and len(kept["lines"]) >= len(sheet.BOUND_WINDOWS)
    assert all(line.startswith(f"{high:g} to {low:g} ppm ({what}): ") for line, (high, low, what) in zip(kept["lines"], sheet.BOUND_WINDOWS))
    assert sheet.text(tarragon, sample, packet) == said and len(tarragon.list(sheet.KIND)) == 1


def test_the_sheet_says_each_owners_record_inputs_that_do_not_close_first_and_tests_left_to_do_first(tarragon, monkeypatch):
    sample = tarragon.list("analysis")[-1]["sample_id"]
    packet = consult.packet(tarragon)
    first, second, third = (item["id"] for item in packet["listed"][:3])
    one, two, three = (item["label"] for item in packet["listed"][:3])
    balance = {"absolute": False, "unit": {"name": "the ketone", "by": "chosen", "mmol": None},
               "hydrogen": [{"region": [6., 9.5], "label": "aromatic", "measured": 15.4, "claimed": 8.9, "status": "over", "sentence": "Aromatic: 6.5 H nobody claims."},
                            {"region": [.4, 1.9], "label": "alkyl", "measured": 20., "claimed": 19.5, "status": "closes"}],
               "inputs": [{"name": "the ketone", "role": "substrate", "charged": {"text": "1 equiv"}, "found": .97, "shortfall": .03, "error": .05,
                           "basis": "per unit", "status": "closes", "sentence": "0.97 of 1 equiv found."},
                          {"name": "the thiol", "role": "reagent", "charged": {"text": "10 mol%"}, "found": .06, "shortfall": .04, "error": .01,
                           "basis": "equiv of the ketone", "status": "short"},
                          {"name": "the solvent", "role": "solvent", "charged": None, "found": None, "shortfall": None, "status": "not found",
                           "sentence": "Not found in the spectrum."}]}
    table = {"spectra": [{"experiment_id": "e", "solvent": "chloroform", "frequency_mhz": 600., "items": [
        {"id": "M3", "ppm": 8.232, "range_ppm": [8.21, 8.25], "multiplicity": "d", "couplings_hz": [8.4], "area": 9., "hydrogens": 2.26, "relative": .9, "owner": None},
        {"id": "M2", "ppm": 7.26, "range_ppm": [7.25, 7.27], "multiplicity": "s", "couplings_hz": [], "area": 30., "hydrogens": 8.9, "relative": 3.,
         "owner": {"name": "residual chloroform", "kind": "residual solvent"}},
        {"id": "M1", "ppm": 1.093, "range_ppm": [1.08, 1.1], "multiplicity": "s", "couplings_hz": [], "area": 5., "hydrogens": None, "relative": .4, "owner": None}]}]}
    groups = {"groups": [{"id": "G1", "items": ["M3"], "ppm": [8.232], "multiplicity": ["d"], "hydrogens": [2], "ratio": "2", "size": 1.1, "relative": 1.,
                          "lookup": [{"name": "nitrobenzene", "smiles": "x", "source": "shift index", "score": .081, "agrees": {"shifts": "3 of 3"}}]}]}
    decided = {"members": [first, second], "place": "1.09", "item": "M1", "outcome": first, "text": "its CH3 is a singlet at 1.09; the isomer's is a doublet"}
    undecided = {"members": [second, third], "place": "2.54", "item": "M9", "outcome": None, "text": "the CH beside the carbonyl is an unresolved multiplet"}
    claimed = {"compounds": [
        {"candidate_id": first, "items": [{"item": "M1", "how": "type and shift", "own": True}], "own_type": ["M1"], "areas": {"agree": True}, "tests": [decided], "basis": "own type"},
        {"candidate_id": second, "items": [], "own_type": [], "areas": {"agree": False}, "tests": [decided, undecided], "basis": "shared"},
        {"candidate_id": third, "items": [], "own_type": [], "areas": {}, "tests": [undecided], "basis": "none"}],
        "families": [{"tests": [], "couplings": {
            "proton": "CH near 2.55", "outcome": "not assigned", "text": "the two pairings differ by less than the method's error",
            "predicted": {second: {"label": "cis", "j_hz": [10.9, 6.4, 6.2, 4.1], "large": 1}, third: {"label": "trans", "j_hz": [11.2, 8.5, 5.4, 3.6], "large": 2}},
            "measured": {"A": {"item": "M22", "j_hz": [10.8, 6.5, 6.1, 4.2], "large": 1}, "B": {"item": "M21", "j_hz": [11.0, 8.4, 5.5, 3.7], "large": 2}},
            "pairing": {"A": second, "B": third}, "rms": {"best": .15, "swapped": 1.4}, "margin": 1.25, "error": 1.5}}, {"tests": []}]}
    monkeypatch.setattr(flask_balance, "read", lambda store, timepoint: balance)
    monkeypatch.setattr(signal_table, "table", lambda store, key: table)
    monkeypatch.setattr(signal_table, "groups", lambda store, key: groups)
    monkeypatch.setattr(claims, "claims", lambda store, key: claimed)
    monkeypatch.setattr(evidence_table, "table", lambda store, key: {})   # no evidence block: a compound is the app's word and its basis
    said = sheet.text(tarragon, sample, packet).splitlines()
    at = said.index("2. BALANCE")
    assert said[at + 1].startswith("Unit: one H of the ketone = 1 (chosen); its amount is not known, so every amount is a ratio to it")
    assert said[at + 3] == "  Aromatic: 6.5 H nobody claims."                                           # the owner's sentence where it gave one
    assert said[at + 4] == "  1.9 to 0.4 ppm (alkyl): measured 20 H, claimed 19.5 H: closes"
    assert [line.strip().split(" (")[0] for line in said[at + 6:at + 9]] == ["the thiol", "the solvent", "the ketone"]   # what does not close first
    assert said[at + 6] == "  the thiol (reagent): short. charged 10 mol%; found 0.06; short by 0.04 ± 0.01 (equiv of the ketone)"
    at = said.index("3. EVERY SIGNAL ABOVE THE NOISE")
    assert said[at + 2:at + 5] == ["  M3 8.232 d (8.4); 2.26 H: open (G1)", f"  M1 1.093 s; 40 %: claimed by {one} (type and shift)",
                                   "  residual solvent: residual chloroform: M2 7.260 (8.9 H)"]
    part = said[said.index(next(line for line in said if line.startswith("4. "))):]
    assert f"  To do: this test did not decide ({', '.join(sorted([two, three]))}): the CH beside the carbonyl is an unresolved multiplet" in part
    assert f"  Settled, not to be asked again ({', '.join(sorted([one, two]))}): its CH3 is a singlet at 1.09; the isomer's is a doublet → {one}" in part
    assert part.index(next(line for line in part if line.startswith("  To do"))) < part.index(next(line for line in part if line.startswith("  Settled")))
    assert any(line.startswith(f"  {one} ") and line.endswith("has signals of its own type, areas per hydrogen agree") for line in part)
    # a family's coupling sets stand side by side, predicted per member and measured per signal set, for the model to judge the pairing
    at = part.index("  Couplings of CH near 2.55, not assigned: the two pairings differ by less than the method's error")
    assert part[at + 1] == (f"    predicted for each member: {two} (cis) J 10.9, 6.4, 6.2, 4.1 Hz, 1 large; {three} (trans) J 11.2, 8.5, 5.4, 3.6 Hz, 2 large")
    assert part[at + 2] == "    measured for each signal set: M22 J 10.8, 6.5, 6.1, 4.2 Hz, 1 large; M21 J 11.0, 8.4, 5.5, 3.7 Hz, 2 large"
    assert part[at + 3] == (f"    the best pairing (M22 as {two}, M21 as {three}) leaves 0.15 Hz, the swapped one 1.4 Hz: a margin of 1.2 Hz against the "
                            "method's error of 1.5 Hz. Judge the pairing yourself.")
    assert "  G1: 8.232 (d); hydrogens 2; 1.1 per hydrogen in the unit; lookup: nitrobenzene (shift index, score 0.081, shifts 3 of 3)" in part


def test_the_sheet_prints_each_compounds_evidence_the_lcms_table_and_the_suggestions_and_keeps_them_by_label(tarragon, monkeypatch):
    import sys
    import types

    from reactionnmr.analysis import AnalysisController
    from reactionnmr.headless import SUGGESTION
    from reactionnmr.models import new_id

    sample = tarragon.list("analysis")[-1]["sample_id"]
    packet = consult.packet(tarragon)
    first = packet["listed"][0]
    last = packet["listed"][-1]
    second = packet["listed"][1]
    blocks = {first["id"]: {"undecided": False, "word": "Found", "amount": {"value": .42, "against": "the standard"}, "bound": None,
                            "said": ["Found: its own doublet at 6.92.", "seen: 1H 6.92 d (own type); HSQC 6.92 / 114.1"]},
              second["id"]: {"undecided": False, "word": "Not found", "amount": None, "bound": "at most 2 % of the standard", "said": ["Not found: nothing of it."]},
              last["id"]: {"undecided": True, "said": ["Possibly: not seen in a spectrum too insensitive to show it.",
                                                       "not seen: 13C 158.9 (limit 19 % of the unit)", "bound: at most 0.3 % of the unit"]}}
    seen = lambda name, share: {"minutes": 3.5, "uv_share": share, "listed": [{"name": name, "seen": True}], "line": f"{name} at {share}"}   # noqa: E731
    lcms = {"components": [{"minutes": 1., "uv_share": None, "listed": [], "line": "a component with neither a listed ion nor a UV peak"},
                           {"minutes": 2., "uv_share": .3, "listed": [], "line": "2.00 min, 30 % of the UV, M 180.1"},
                           seen("the ether", .2), {"minutes": 4., "uv_share": .4, "listed": [{"name": "an acid", "seen": False}], "line": "an acid, a clue only"}],
            "unmatched": [{"minutes": 4.2, "uv_share": .01, "line": "m/z 301.1 at 4.20 min: C18H20O4"}, {"minutes": 5., "uv_share": .1, "line": "m/z 255.2 at 5.00 min"}]}
    monkeypatch.setitem(sys.modules, "reactionnmr.evidence_table", types.SimpleNamespace(table=lambda store, key: blocks, lines=lambda block: block["said"]))
    monkeypatch.setitem(sys.modules, "reactionnmr.lcms_table", types.SimpleNamespace(table=lambda store, key: lcms))
    for name, smiles in (("An ether", "COc1ccccc1"), ("An alcohol", "OCc1ccccc1"), ("Gone", "CCO")):
        tarragon.put(SUGGESTION, {"id": new_id(), "smiles": smiles, "name": name, "note": f"{name}: why the app suggests it.", "source": "checklist",
                                  "state": "dismissed" if name == "Gone" else "waiting"})
    assert [(item["label"], item["name"]) for item in sheet.suggestions(tarragon)] == [("K1", "An ether"), ("K2", "An alcohol")]   # the waiting ones
    said = sheet.text(tarragon, sample, packet).splitlines()
    # a compound the app decided is one line, its word and its amount or bound; an undecided one is its label, name and structure, then
    # the lines its owner writes, as they are, and stands first
    names = {candidate["id"]: candidate.get("name") or "" for candidate in tarragon.list("candidate")}
    at = said.index(f"  {first['label']} {names[first['id']]}: Found; amount 0.42 per the standard")
    assert said[at + 1] == f"  {second['label']} {names[second['id']]}: Not found; at most 2 % of the standard"
    assert not any(line.startswith("    Found: its own doublet") or line.startswith("    Not found: nothing") for line in said)
    other = next(index for index, line in enumerate(said) if line.startswith(f"  {last['label']} "))
    assert said[other].endswith(f"({last['smiles']})")
    assert other < at and said[other + 1:other + 4] == ["    Possibly: not seen in a spectrum too insensitive to show it.",
                                                        "    not seen: 13C 158.9 (limit 19 % of the unit)", "    bound: at most 0.3 % of the unit"]
    at = said.index("SUGGESTED BY THE APP, NOT LISTED (not compared with the spectra until kept; keep one by naming its label)")
    assert said[at + 1:at + 3] == ["  K1 An ether, COc1ccccc1: An ether: why the app suggests it.", "  K2 An alcohol, OCc1ccccc1: An alcohol: why the app suggests it."]
    # the LC-MS part: seen by the app's rule first, then by UV share; no line for a component with neither; the unmatched ions largest first
    at = next(index for index, line in enumerate(said) if line.startswith("6. LC-MS, BY COMPONENT ("))
    assert "do not use the isotope pattern of Cl or Br" in said[at]
    assert said[at + 1:at + 7] == ["  the ether at 0.2", "  an acid, a clue only", "  2.00 min, 30 % of the UV, M 180.1",
                                   "  Major ions no listed compound matches (a real peak in the ion's own trace):", "    m/z 255.2 at 5.00 min",
                                   "    m/z 301.1 at 4.20 min: C18H20O4"]
    assert said[at + 7] == ("  Not shown here: 1 component (those without a listed compound's ion or a UV peak, and the smallest) and 0 unmatched ions; "
                            "list_components, extract_ion_trace and mass_spectrum give them.")
    # inside its budget of characters a long table is cut, and the last line says how much
    long = {"components": [seen(f"compound {number}", .5 - number / 100) for number in range(40)], "unmatched": [{"uv_share": 0, "line": "an ion " * 20}] * 30}
    cut = sheet._lcms_lines({key: [dict(entry, line=entry["line"] + " " + "x" * 80) for entry in value] for key, value in long.items()})
    assert sum(len(line) for line in cut[:-1]) <= sheet.LCMS_CHARS + 120 and cut[-1].startswith("  Not shown here: ") and "unmatched ions" in cut[-1]
    assert any(line.startswith("    an ion") for line in cut)   # the unmatched ions keep their share of the room
    # keeping by label: every label is read against the list as it stood; an unknown one is left out
    before = len(sheet.labels(tarragon))
    kept = sheet.keep_suggestions(AnalysisController(tarragon), ["k2", "K7", "K1"])
    assert set(kept) == {"K1", "K2"} and len(sheet.labels(tarragon)) == before + 2 and sheet.suggestions(tarragon) == []
    listed = {candidate["id"]: candidate for candidate in tarragon.list("candidate")}
    assert listed[kept["K1"]]["name"] == "An ether" and listed[kept["K1"]]["origin"] == "suggested by the app" and listed[kept["K1"]]["kept"] is True


def test_the_chemists_reference_spectrum_and_lc_annotations_are_shown_as_theirs_beside_the_apps_own(tarragon, monkeypatch):
    import sys
    import types

    import numpy as np

    from reactionnmr import lcms, tubes
    from reactionnmr.ui.workbench import session

    sample = tarragon.list("analysis")[-1]["sample_id"]
    packet = consult.packet(tarragon)
    first, second = packet["listed"][0], packet["listed"][1]
    item = lambda key, ppm, kind, area, owner=None: {"id": key, "ppm": ppm, "range_ppm": [ppm - .01, ppm + .01], "multiplicity": kind,   # noqa: E731
                                                     "couplings_hz": [8.7] if kind == "d" else [], "area": area, "hydrogens": None, "relative": 1., "owner": owner}
    tables = {sample: {"spectra": [{"experiment_id": "e", "solvent": "chloroform", "frequency_mhz": 400., "items": [
        item("M1", 6.851, "d", 4.), item("M2", 3.80, "s", 6.), item("M3", 2.31, "s", 1.)]}]},
              "clean": {"spectra": [{"experiment_id": "c", "solvent": "chloroform", "items": [
                  item("M1", 7.26, "s", 50., {"name": "residual chloroform", "kind": "residual solvent"}), item("M2", 6.86, "d", 2.), item("M3", 3.79, "s", 3.),
                  item("M4", 5.05, "m", 1.)]}]}}
    monkeypatch.setattr(signal_table, "table", lambda store, key: tables.get(key))
    real = tubes.tubes
    monkeypatch.setattr(tubes, "tubes", lambda store: real(store) + [{"sample_id": "clean", "name": "clean estragole", "role": "starting material", "start": False,
                                                                     "compound_id": first["id"], "experiments": [], "ranked": False, "created_at": None}])
    tarragon.put(tubes.REFERENCE, {"id": "kept", "sample_id": "clean", "candidate_id": first["id"], "entry": {"identity_key": "no listed structure", "solvent": "chloroform"}})
    # the chemist's marks on the timepoint's LC-MS run: a compound given to a peak, and one peak of the 254 nm trace integrated by hand
    assert sheet.SETTINGS_RUN == session.LCMS_ID
    tarragon.put("lcms-run", {"id": "run", "sample_id": sample, "lcms_source": "run.D", "created_at": "2026-01-01T00:00:00+00:00"})
    tarragon.put("assignment", {"id": "a1", "experiment_id": "run", "candidate_id": first["id"], "atom_ids": [], "by": "chemist", "peak": {"minutes": 3.52, "mz": 149.1}})
    tarragon.put("assignment", {"id": "a2", "experiment_id": "run", "candidate_id": second["id"], "atom_ids": [], "by": "chemist", "peak": {"minutes": 7., "mz": None}})
    time = np.linspace(0., 8., 4801)
    trace = 100. * np.exp(-((time - 3.5) / .03) ** 2) + 300. * np.exp(-((time - 5.) / .03) ** 2)
    state = {"anchors": [{"t": 3.3, "y": 0., "by": "chemist"}, {"t": 3.7, "y": 0., "by": "chemist"}, {"t": 4.8, "y": 0., "by": "app"}, {"t": 5.2, "y": 0., "by": "app"}],
             "spans": [True, False, True], "drops": [], "skims": [], "edited": True}
    tarragon.put("lc-integration", {"id": "run|DAD1A", "experiment_id": "run", "channel": "DAD1A", "value": state})
    monkeypatch.setattr(lcms, "saved_run", lambda saved, traces=None: {"run": {}, "array": None, "detectors": [
        {"name": "DAD1A", "kind": "UV", "labels": [254.], "time_min": time, "data": trace[:, None]}]})
    table = {"components": [{"minutes": 5., "uv_share": .75, "listed": [{"name": "the ether", "seen": True}], "line": "5.00 min, the ether seen"},
                            {"minutes": 3.5, "uv_share": .25, "listed": [], "line": "3.50 min, M 148.1, no listed compound"}], "unmatched": []}
    monkeypatch.setitem(sys.modules, "reactionnmr.lcms_table", types.SimpleNamespace(table=lambda store, key: table))
    found = sheet.data(tarragon, sample, packet)
    assert found["annotations"]["assigned"] == [{"minutes": 3.52, "mz": 149.1, "candidate_id": first["id"]}, {"minutes": 7., "mz": None, "candidate_id": second["id"]}]
    (peak,) = found["annotations"]["integrated"]   # the peak the chemist's points bound; the other of that trace is the app's own
    assert peak["channel"] == "254 nm" and peak["by"] == "chemist" and abs(peak["apex"] - 3.5) < .01 and peak["share"] == pytest.approx(.25, abs=.005)
    (reference,) = found["references"]
    assert reference["candidate_id"] == first["id"] and reference["chosen"] and reference["used"] and reference["count"] == 3 and reference["same_solvent"]
    assert [(signal["ppm"], signal["here"]) for signal in reference["signals"]] == [(6.86, ["M1"]), (5.05, []), (3.79, ["M2"])]   # the solvent's line left out
    said = sheet.text(tarragon, sample, packet).splitlines()
    assert said.count(sheet.THEIRS) == 1 and said.index(sheet.THEIRS) < said.index("1. QUALITY AND NOISE (what each spectrum can be trusted for)")
    at = next(index for index, line in enumerate(said) if line.startswith("REFERENCE SPECTRA, MEASURED BY THE CHEMIST ON CLEAN SAMPLES AND REFERENCE TUBES ("))
    assert said.index("3. EVERY SIGNAL ABOVE THE NOISE") < at < next(index for index, line in enumerate(said) if line.startswith("4. LISTED COMPOUNDS"))
    # one line per tube: each large signal with its pattern and area (they name the compound) and this sample's ids, - for none
    assert said[at + 1].startswith(f"  starting material \"clean estragole\", sample of {first['label']} ") and "(the chemist's choice), 3 signals: " in said[at + 1]
    assert said[at + 1].endswith(f": 6.860 d 0.67 M1; 5.050 m 0.33 -; 3.790 s 1 M2; its measured C-H shifts replace predicted ones for {first['label']}")
    assert not said[at + 2].startswith("    ")
    # the LC-MS part: the annotated component first, the chemist's marks at the end of the app's own line; a mark with no component is a line
    at = next(index for index, line in enumerate(said) if line.startswith("6. LC-MS, BY COMPONENT ("))
    assert said[at + 1] == f"  7.00 min · no component of the app's table here · assigned by the chemist: {second['label']}"
    assert said[at + 2].startswith(f"  3.50 min, M 148.1, no listed compound · assigned by the chemist: {first['label']} (at m/z 149.1) · integrated by the chemist: 254 nm, 25 % of the peak areas (")
    assert said[at + 3] == "  5.00 min, the ether seen"
    # the budget never drops a line the chemist marked, however long the table
    long = dict(table, components=[dict(table["components"][0], minutes=10. + number / 10, line="x" * 300) for number in range(30)] + [table["components"][1]])
    cut = sheet._lcms_lines(long, found["annotations"], found["labels"])
    assert cut[1].startswith("  3.50 min, M 148.1, no listed compound · assigned by the chemist: ") and cut[-1].startswith("  Not shown here: ")
    # a reference measured in another solvent is shown, and its shifts are not set beside this sample's
    tables["clean"]["spectra"][0]["solvent"] = "dmso"
    (other,) = sheet.references(tarragon, sample, packet, tables[sample])
    assert not other["same_solvent"] and all(signal["here"] == [] for signal in other["signals"])
    # the sheet of the clean sample itself has no reference part
    monkeypatch.setattr(tubes, "tubes", lambda store: [{"sample_id": sample, "name": "clean", "role": "starting material", "experiments": []}])
    assert sheet.references(tarragon, sample, packet, tables[sample]) == []


def test_the_reaction_timepoints_own_run_is_new_when_its_traces_were_read_after_the_last_analysis(tarragon):
    from reactionnmr.models import timestamp
    from reactionnmr.providers import load_settings

    before = tarragon.write_artifact(b"the traces of a run read before the analysis", ".npz")
    tarragon.put("settings", dict(load_settings(tarragon), lcms_source="early.D", lcms_path="C:/data/early.D", lcms_traces=before))
    tarragon.put("detailed-analysis", {"id": "earlier", "created_at": timestamp(), "report": {}})
    assert sheet.new_information(tarragon) == {"since": "earlier", "added": []}   # that run was there when the analysis was made
    after = tarragon.write_artifact(b"the traces of a run read after it", ".npz")
    tarragon.put("settings", dict(load_settings(tarragon), lcms_source="late.D", lcms_path="C:/data/late.D", lcms_traces=after))
    (added,) = sheet.new_information(tarragon)["added"]
    assert added["kind"] == "LC-MS" and added["name"] == "late.D" and added["experiment_id"] is None
    # the same run read again writes no new file of traces, so it is not new; a run without traces has no date and is not counted
    tarragon.put("settings", dict(load_settings(tarragon), lcms_source="early.D", lcms_path="C:/data/early.D", lcms_traces=tarragon.write_artifact(
        b"the traces of a run read before the analysis", ".npz")))
    assert sheet.new_information(tarragon)["added"] == []
    tarragon.put("settings", {key: value for key, value in load_settings(tarragon).items() if key != "lcms_traces"})
    assert sheet.new_information(tarragon)["added"] == []


def test_a_one_call_consultation_is_an_earlier_analysis_and_a_callers_own_record_of_what_is_new_does_not_stop_the_sheet(tarragon, monkeypatch):
    sample = tarragon.list("analysis")[-1]["sample_id"]
    packet = consult.packet(tarragon)
    tarragon.put("consultation", {"id": "review", "created_at": "2000-01-01T00:00:00+00:00", "by_candidate": {}})   # as the window's test keeps one
    info = sheet.new_information(tarragon)
    assert info["since"] == "review" and info["added"]   # every spectrum was stored after it
    said = sheet.text(tarragon, sample, packet)
    assert "EARLIER CONCLUSIONS (the LLM's analysis of 2000-01-01;" in said and "NEW SINCE THEN: " in said
    # what is new as another caller states it: no record of that id, entries with a kind alone
    monkeypatch.setattr(sheet, "new_information", lambda store: {"since": "the analysis of 09:12", "added": [{"kind": "HSQC"}]})
    assert "NEW SINCE THEN: HSQC\n" in sheet.text(tarragon, sample, packet)


def test_the_c_h_table_folds_rows_of_decided_compounds_and_writes_runs_of_partners_as_ranges():
    """On a real crude part 3b was 10,000 characters for 63 rows: rows only compounds the app decided claim are one entry on
    their compound's line; open rows stay whole, with every COSY partner once, runs of rows as ranges."""
    def row(identifier, h, claimed, cosy=()):
        return {"id": identifier, "h": h, "c": 30., "kind": "CH2", "signal": "M1", "size": "5 %", "cosy": list(cosy), "hmbc": [170.], "claimed": claimed}
    found = {"labels": {"a": "C1", "b": "C2"}, "names": {"a": "the ester", "b": "the acid"},
             "evidence": {"a": {"undecided": False}, "b": {"undecided": True}}}
    links = {"rows": [row("H1", 4.1, ["C1"]), row("H2", 3.6, ["C1", "C2"]), row("H3", 2.0, [], [f"H{n}" for n in range(9)] + ["M7 1.40 (no carbon)", "M7 1.38 (no carbon)"]),
                      row("H4", 1.2, ["C1"]), row("H5", 0.9, [], ["H1", "M7 1.40 (no carbon)"]), row("H6", 0.8, ["C2"])],
             "contradictions": [{"row": "H4", "label": "C1", "why": "it has no CH2 there"}]}
    said = sheet._ch_lines(found, links)
    assert said[0] == "  H2 3.60 / 30.0 CH2 on M1 (5 %); HMBC 170; claimed by C1; C2"   # an undecided claimant: whole
    assert said[1] == "  H3 2.00 / 30.0 CH2 on M1 (5 %); COSY H0-H8, M7; HMBC 170; unclaimed"   # every partner, a run of rows as a range
    assert said[2].endswith("claimed by C1 (CONTRADICTED, part 1b)")   # a contradicted claim is never folded
    assert said[3] == "  H5 0.90 / 30.0 CH2 on M1 (5 %); COSY H1, M7; HMBC 170; unclaimed"
    assert said[4].startswith("  H6 0.80") and said[5] == "  C1 the ester (decided by the app): H1 4.10 / 30.0" and len(said) == 6
    assert sheet._id_runs(["H7", "H3", "H4", "M2", "H5", "H9", "H10"]) == "H3-H5, H7, H9, H10, M2"
    # row fields: a residue-table offer on an open row, an ambiguous sign beside its lobe
    links["rows"].append(dict(row("H7", 0.7, []), residue="acetonitrile by its carbons: a proposal to test", twin="H6"))
    assert sheet._ch_lines(found, links)[-2].endswith("; HMBC 170; sign ambiguous (lobe of H6); unclaimed; residue table: acetonitrile by its carbons: a proposal to test")
    assert sheet._ch_lines(found, {}) == ["No HSQC for this sample: no C-H table."]


def test_the_balance_says_a_repeated_caveat_once_and_inputs_with_no_structure_together():
    caveat = "(Against the substrate's total, which lacks 3 look-alike compounds: this reads high.)"
    record = {"unit": {"name": "the amide"}, "inputs": [
        {"name": "the alcohol", "role": "substrate", "status": "closes", "sentence": f"the alcohol: 0.39 equiv found of 1 equiv charged: closes. {caveat}"},
        {"name": "PPh3", "role": "reagent", "status": "closes", "sentence": f"0.96 equiv found of 1.3 charged. {caveat}"},
        {"name": "DIPEA ", "role": "reagent", "status": "no structure", "sentence": f"no structure is known for it. {caveat}"},
        {"name": "the catalyst", "role": "catalyst", "status": "no structure"}]}
    lines = sheet._balance_lines(record)
    assert "  the alcohol (substrate): closes. 0.39 equiv found of 1 equiv charged: closes. [1]" in lines   # the name not said twice
    assert "  PPh3 (reagent): closes. 0.96 equiv found of 1.3 charged. [1]" in lines
    assert lines[-2:] == ["  No structure known, so not followed: DIPEA; the catalyst", f"  [1] {caveat.strip('()')}"]
