"""Many reactions in one go: the scheme file, a bundle into an experiment, and a batch run with its states."""
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest

from reactionnmr import batch
from reactionnmr.store import Store
from tests.made_up_samples import bruker_sample, pack

SCHEME = """# a made-up Wittig olefination
name: Run-1-23 Wittig
conditions: DCM, room temperature, 2 h
starting material: benzaldehyde
reagent: COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1
solvent: DCM
product: COC(=O)/C=C/c1ccccc1
compound: 791-28-6
timepoint: 30 min (reaction): crude
timepoint: after workup (after workup): washed
"""


def test_the_scheme_file_reads_names_smiles_cas_numbers_and_timepoints():
    read = batch.read_scheme(SCHEME)
    assert (read["name"], read["conditions"]) == ("Run-1-23 Wittig", "DCM, room temperature, 2 h")
    roles = {compound["role"]: compound for compound in read["compounds"]}
    assert roles["starting material"]["smiles"] == "O=Cc1ccccc1" and roles["solvent"]["smiles"] == "ClCCl"
    assert roles["compound"]["smiles"] == "O=P(c1ccccc1)(c1ccccc1)c1ccccc1"   # triphenylphosphine oxide by its CAS number
    (named,) = batch.read_scheme("compound: CC1=CCC(=C(C)C)CC1 terpinolene")["compounds"]   # SMILES with a name
    assert (named["smiles"], named["name"]) == ("CC1=CCC(=C(C)C)CC1", "terpinolene")
    assert read["timepoints"] == [{"name": "30 min", "role": "reaction", "files": ["crude"]},
                                  {"name": "after workup", "role": "after workup", "files": ["washed"]}]
    assert read["notes"] == []
    read = batch.read_scheme("O=Cc1ccccc1>>OCc1ccccc1\nreagent: DBU\nreagent: benzaldehide\nyield: 40%\nreagent: 50-00-1\n"
                             "timepoint: 1 h (overnight): a")
    assert read["reaction"] == "O=Cc1ccccc1>>OCc1ccccc1" and read["compounds"][0]["name"] == "DBU"
    assert len(read["notes"]) == 4 and "\"benzaldehide\" is not a name the app knows" in read["notes"][0]
    assert "check digit" in read["notes"][2] and "a timepoint's role" in read["notes"][3]


def test_a_bundle_becomes_an_experiment_with_its_timepoints(tmp_path):
    bundle = tmp_path / "Run-1-23"
    bruker_sample(bundle / "crude", ("1H", "13C"))
    bruker_sample(bundle / "washed")
    (bundle / "photo.heic").write_bytes(b"not a spectrum")
    (bundle / "README.txt").write_text("for people", encoding="utf-8")
    (bundle / "scheme.txt").write_text(SCHEME, encoding="utf-8")
    read = batch.read_bundle(bundle, tmp_path / "out.rnmr")
    assert read["ready"] and read["name"] == "Run-1-23 Wittig"
    assert [note.split(":")[0] for note in read["notes"]] == ["photo.heic"]   # one sentence for what could not be read
    with Store(tmp_path / "out.rnmr") as store:
        own = store.list("analysis")[-1]["sample_id"]
        by_sample = {}
        for record in store.list("experiment"):
            by_sample.setdefault(record.get("sample_id", own), []).append(record["kind"])
        assert sorted(by_sample[own]) == ["13C", "1H"] and len(by_sample) == 2
        names = {record["sample_id"]: (record["name"], record.get("role")) for record in store.list("tube")}
        assert names[own] == ("30 min", "reaction") and ("after workup", "after workup") in names.values()
        reaction = store.list("reaction")[-1]
        assert "O=Cc1ccccc1" in reaction["reactants"] and "ClCCl" in reaction["solvents"]
        listed = {item["smiles"]: item.get("name") for item in store.list("candidate") if item.get("included", True)}
        markers = [item.get("marker") for item in store.list("candidate") if item.get("included", True)]
        assert sorted(markers) == list(range(len(markers)))   # numbered as the window numbers them
        assert listed["O=Cc1ccccc1"].lower() == "benzaldehyde" and "O=P(c1ccccc1)(c1ccccc1)c1ccccc1" in listed

    empty = tmp_path / "empty"
    bruker_sample(empty / "crude")
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as archive:   # a zip of the bundle's folder
        for path in empty.rglob("*"):
            archive.write(path, path.relative_to(tmp_path))
    read = batch.read_bundle(tmp_path / "empty.zip", tmp_path / "empty.rnmr")
    assert not read["ready"] and "no scheme.txt" in read["notes"][-1]

    packed = pack(tmp_path / "Run-1-23.tar.gz", bundle)   # any archive of the bundle's folder is read like the folder
    assert batch.peek(packed) == batch.peek(bundle)
    read = batch.read_bundle(packed, tmp_path / "packed.rnmr")
    assert read["ready"] and read["name"] == "Run-1-23 Wittig" and [note.split(":")[0] for note in read["notes"]] == ["photo.heic"]
    with Store(tmp_path / "packed.rnmr") as store:
        spectra = store.list("experiment")
        assert sorted(record["kind"] for record in spectra) == ["13C", "1H", "1H"] and len({record.get("sample_id") for record in spectra}) == 2
        assert all(Path(record["source_path"]).is_relative_to(packed / "Run-1-23") for record in spectra)   # never the unpacked copy


def test_a_batch_runs_its_reactions_reports_and_goes_on_after_a_restart(tmp_path, monkeypatch):
    from reactionnmr.ui.workbench import runner
    for name in ("A", "B", "C"):
        bundle = tmp_path / "bundles" / name
        bruker_sample(bundle / "crude")
        (bundle / "scheme.txt").write_text(f"name: reaction {name}\nreaction: O=Cc1ccccc1>>OCc1ccccc1\n", encoding="utf-8")
    running, most = [], [0]
    gate = threading.Event()

    def chain(store, controller, progress=None, cancelled=None, say=print, **_):
        running.append(1)
        most[0] = max(most[0], len(running))
        progress("Predicting shifts", .5)
        gate.wait(10)
        running.pop()
        if cancelled.is_set():
            from reactionnmr.headless import Cancelled
            raise Cancelled()
        say("1 residue listed.")
        return None

    monkeypatch.setattr(runner, "analyse", chain)
    heard = []
    work = batch.Batch(tmp_path / "batch", report=lambda *values: heard.append(values))
    rows = work.add(sorted((tmp_path / "bundles").iterdir()))
    assert [row["state"] for row in rows] == ["waiting"] * 3 and [row["name"] for row in rows] == ["reaction A", "reaction B", "reaction C"]
    work.start(at_once=2)
    deadline = time.monotonic() + 20
    while len(running) < 2:
        assert time.monotonic() < deadline
        time.sleep(.01)
    assert [row["state"] for row in work.reactions()].count("running") == 2   # two at once, the third waits
    assert any(values[1] == "progress" for values in heard)
    gate.set()
    assert work.wait(30)
    rows = work.reactions()
    assert [row["state"] for row in rows] == ["done"] * 3 and most[0] == 2 and heard[-1] == (None, "finished")
    assert rows[0]["summary"]["listed"] >= 2 and rows[0]["summary"]["cost_usd"] == 0 and rows[0]["notes"][-1] == "1 residue listed." and rows[0]["minutes"] is not None
    saved = json.loads((tmp_path / "batch" / "batch.json").read_text(encoding="utf-8"))["reactions"]
    assert [row["state"] for row in saved] == ["done"] * 3

    saved[1]["state"] = "running"   # the app closed while it ran
    (tmp_path / "batch" / "batch.json").write_text(json.dumps({"reactions": saved}), encoding="utf-8")
    again = batch.Batch(tmp_path / "batch")
    assert [row["state"] for row in again.reactions()] == ["done", "waiting", "done"]

    gate.clear()
    again.start(at_once=1)
    deadline = time.monotonic() + 20
    while not running:
        assert time.monotonic() < deadline
        time.sleep(.01)
    again.cancel()
    gate.set()
    assert again.wait(30)
    assert [row["state"] for row in again.reactions()] == ["done", "stopped", "done"]
    again.retry(again.reactions()[1]["id"])
    assert again.reactions()[1]["state"] == "waiting"


def test_a_bundle_is_peeked_at_and_its_scheme_corrected(tmp_path, monkeypatch):
    bundle = tmp_path / "Run-1-24"
    bruker_sample(bundle / "crude")
    (bundle / "README.md").write_text("for people", encoding="utf-8")
    seen = batch.peek(bundle)
    assert seen["files"] == ["crude"] and seen["scheme"] is None and seen["problems"][0].startswith("No scheme.txt")
    work = batch.Batch(tmp_path / "batch")
    (row,) = work.add([bundle])
    assert row["state"] == "not ready"
    row = work.set_scheme(row["id"], "name: Run-1-24\nreaction: O=Cc1ccccc1>>OCc1ccccc1\n")
    assert row["state"] == "waiting" and row["name"] == "Run-1-24" and row["scheme_text"].startswith("name:")
    with zipfile.ZipFile(tmp_path / "zipped.zip", "w") as archive:
        archive.write(bundle / "crude" / "1" / "acqus", "Run-1-24/crude/1/acqus")
        archive.writestr("Run-1-24/scheme.txt", "reaction: O=Cc1ccccc1>>OCc1ccccc1\n")
    seen = batch.peek(tmp_path / "zipped.zip")
    assert seen["files"] == ["crude"] and seen["scheme"]["reaction"] == "O=Cc1ccccc1>>OCc1ccccc1" and seen["problems"] == []
    assert work.estimate(at_once=1)["minutes"] == batch.MINUTES_PER_REACTION
    batch.remember_analysis(120.)   # the window's last whole Analyse of a real experiment took two minutes
    assert work.estimate(at_once=1)["minutes"] == 2.0 and work.estimate(at_once=1, with_key=True)["minutes"] == 2.5
    batch.remember_analysis(10.)   # quicker than the measured examples: the measured value stands
    assert work.estimate(at_once=1)["minutes"] == batch.MINUTES_PER_REACTION


def test_how_many_at_once_follows_memory_and_cores(monkeypatch):
    monkeypatch.setattr(batch, "memory_gb", lambda: 8.)
    monkeypatch.setattr(batch.os, "cpu_count", lambda: 32)
    assert batch.default_at_once() == 2   # 6 GB of 8 for analyses, 2.5 GB each
    monkeypatch.setattr(batch, "memory_gb", lambda: 0.)
    assert batch.default_at_once() == 1


def test_nothing_waiting_costs_nothing(tmp_path):
    assert batch.Batch(tmp_path / "batch").estimate() == {"low": 0., "high": 0., "words": "nothing", "reactions": 0, "minutes": 0}


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    """No call may reach the model from these tests."""
    from reactionnmr import consult
    # the two calls after the comparison are the only questions an analysis asks
    for module, name in ((consult, "follow_up"), (consult, "two_pass")):
        monkeypatch.setattr(module, name, lambda *arguments, **options: pytest.fail("a consultation was started"))


CONDITIONS = ("0.1 mmol of each substrate, NaOAc 2 equiv, photocatalyst 1 mol %, DMA 0.4 mL, blue lamp; "
              "mesitylene internal standard; NMR in CDCl3")


@pytest.mark.parametrize("lines, conditions, told, choices", [
    (["internal standard: COc1cc(OC)cc(OC)c1 TMB"], "", "TMB", []),
    (["compound: Cc1cc(C)cc(C)c1"], "mesitylene internal standard", "Cc1cc(C)cc(C)c1", []),   # by its structure's name
    ([], "1,3,5-trimethoxybenzene as internal standard", "1,3,5-Trimethoxybenzene", []),       # named, not listed
    (["compound: Cc1cc(C)cc(C)c1 mesitylene", "compound: COc1cc(OC)cc(OC)c1 TMB"], "mesitylene and TMB standards",
     None, ["mesitylene", "TMB"]),
    (["compound: CCCCCC hexane"], "internal standard added", None, ["hexane"]),                 # unclear: ask
    (["compound: Cc1cc(C)cc(C)c1 mesitylene"], "NMR in CDCl3", "mesitylene", []),               # a known standard, no role
    (["compound: CCCCCC hexane"], "NMR in CDCl3", None, []),                                    # no standard named
    (["compound: Cc1cc(C)cc(C)c1 mesitylene", "compound: COc1cc(OC)cc(OC)c1 TMB"], "", None, []),   # two: none chosen
])
def test_the_internal_standard_is_told_from_a_role_or_the_conditions_or_left_to_ask(lines, conditions, told, choices):
    scheme = batch.read_scheme("\n".join(["starting material: C=Cc1ccccc1 styrene", *lines]
                                         + ([f"conditions: {conditions}"] if conditions else [])))
    found, ask = batch.standard_of(scheme)
    assert (found and (found["name"] or found["smiles"])) == told
    assert [item["name"] or item["smiles"] for item in ask] == choices


def test_a_scheme_txt_name_replaces_the_apps_placeholder_but_never_a_typed_name(tmp_path):
    """The checklist names every compound it lists ("Product 1 (C10H10O2)", a table's name), so the bundle's own names
    must replace those; a name the chemist typed later is no checklist's and stays."""
    bundle = tmp_path / "Named"
    bruker_sample(bundle / "crude")
    (bundle / "scheme.txt").write_text("starting material: O=Cc1ccccc1 my aldehyde\n"
                                       "reagent: COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1\n"
                                       "product: COC(=O)/C=C/c1ccccc1 methyl trans-cinnamate\n", encoding="utf-8")
    batch.read_bundle(bundle, tmp_path / "out.rnmr")
    with Store(tmp_path / "out.rnmr") as store:
        named = {item["smiles"]: item.get("name") for item in store.list("candidate")}
        assert named["COC(=O)/C=C/c1ccccc1"] == "methyl trans-cinnamate" and named["O=Cc1ccccc1"] == "my aldehyde"
        product = next(item for item in store.list("candidate") if item["smiles"] == "COC(=O)/C=C/c1ccccc1")
        store.put("candidate", dict(product, name="E-cinnamate, my sample"))   # the chemist renames it
        assert not batch.name_listed(store, {"COC(=O)/C=C/c1ccccc1": "methyl trans-cinnamate"})
        assert next(item for item in store.list("candidate") if item["id"] == product["id"])["name"] == "E-cinnamate, my sample"


def test_a_catalyst_written_in_the_conditions_is_listed_by_the_candidate_lists_lookup(tmp_path):
    """Seven vials of a photoredox screen: [Ir(ppy)2(dtbbpy)]PF6 stood only in the conditions and was never looked for. The names are
    resolved by reaction_candidates.catalyst (the candidate-list package's table)."""
    from reactionnmr import reaction_candidates
    from reactionnmr.analysis import AnalysisController
    cation = reaction_candidates.catalyst("[Ir(ppy)2(dtbbpy)]PF6")
    assert cation and "+" in cation                                                     # the complex cation, no PF6
    assert batch.catalysts_in("0.1 mmol of each substrate, [Ir(ppy)2(dtbbpy)]PF6 1 mol %, DMA 0.4 mL") == [("[Ir(ppy)2(dtbbpy)]PF6", cation)]
    assert batch.catalysts_in("DCM, rt") == [] and batch.catalysts_in("Fooium(abc)3 5 mol %") == []   # nothing guessed
    bundle = tmp_path / "Photoredox"
    bruker_sample(bundle / "crude")
    (bundle / "scheme.txt").write_text("conditions: [Ir(ppy)2(dtbbpy)]PF6 1 mol %, DMA, 427 nm\n"
                                       "starting material: C=Cc1ccccc1 styrene\n", encoding="utf-8")
    batch.read_bundle(bundle, tmp_path / "out.rnmr")
    with Store(tmp_path / "out.rnmr") as store:
        controller = AnalysisController(store)
        assert batch.list_catalysts(controller) == ["[Ir(ppy)2(dtbbpy)]PF6"]
        assert batch.list_catalysts(controller) == []                                  # listed once
        listed = [item for item in store.list("candidate") if item.get("origin") == "conditions"]
    assert len(listed) == 1 and listed[0]["included"] and listed[0]["source"] == "conditions"


def test_two_fractions_in_one_timepoint_are_judged_apart_and_a_1h_and_13c_folder_stay_together(tmp_path):
    """Two column fractions, p1 and p2, came in one timepoint and were judged as one sample."""
    from reactionnmr import tubes
    bundle = tmp_path / "Fractions"
    bruker_sample(bundle / "p1")
    bruker_sample(bundle / "p2", peaks=(7.6, 3.0, 1.0))
    bruker_sample(bundle / "crude")
    bruker_sample(bundle / "crude-C13", ("13C",))
    (bundle / "scheme.txt").write_text("starting material: O=Cc1ccccc1 benzaldehyde\n"
                                       "timepoint: column (after workup): p1, p2\n"
                                       "timepoint: crude (reaction): crude, crude-C13\n", encoding="utf-8")
    read = batch.read_bundle(bundle, tmp_path / "out.rnmr")
    with Store(tmp_path / "out.rnmr") as store:
        by_name = {tube["name"]: tube for tube in tubes.tubes(store)}
        assert {"column: p1", "column: p2"} <= set(by_name) and by_name["column: p2"]["role"] == "after workup"
        kinds = {tube["name"]: sorted(experiment["kind"] for experiment in store.list("experiment")
                                      if experiment.get("sample_id") == tube["sample_id"]) for tube in by_name.values()}
    assert kinds["column: p1"] == ["1H"] and kinds["column: p2"] == ["1H"]
    assert kinds["crude"] == ["13C", "1H"]                       # one tube measured in two folders stays one sample
    assert any("p2 gives the same kind of spectrum as another sample folder" in note for note in read["notes"])


def test_every_timepoint_is_reported_with_how_long_after_the_reaction_timepoint_it_was_measured(tmp_path):
    """A tube kept 71 h after its 30 min spectrum was compared but never shown."""
    start = 1_763_800_000
    bundle = tmp_path / "Kept tube"
    bruker_sample(bundle / "m30", date=start)
    bruker_sample(bundle / "m30-sit", peaks=(7.5, 3.8, 1.2), date=start + 71 * 3600)
    (bundle / "scheme.txt").write_text("starting material: O=Cc1ccccc1 benzaldehyde\n"
                                       "timepoint: 30 min (reaction): m30\n"
                                       "timepoint: 71 h in the NMR tube (reaction): m30-sit\n", encoding="utf-8")
    batch.read_bundle(bundle, tmp_path / "out.rnmr")
    with Store(tmp_path / "out.rnmr") as store:
        acquired = {experiment["name"]: experiment["acquisition"]["acquired_at"] for experiment in store.list("experiment")}
        timepoints = {entry["name"]: entry for entry in batch.summarize(store)["timepoints"]}
    assert acquired["m30/1 1H"].startswith("2025-11-22T")
    assert timepoints["71 h in the NMR tube"]["hours_after"] == 71. and timepoints["30 min"]["hours_after"] == 0.
    assert timepoints["71 h in the NMR tube"]["role"] == "reaction" and not timepoints["71 h in the NMR tube"]["compared"]


def test_a_reference_timepoint_is_read_by_the_claude_modes_and_is_no_timepoint_of_the_reaction(tmp_path):
    """An aliquot of a sibling run: imported and read, never compared, measured or counted as a timepoint."""
    from reactionnmr import consult, consult_tools, sheet, tubes
    assert batch.read_scheme("timepoint: run B (reference): b")["timepoints"] == [{"name": "run B", "role": "reference", "files": ["b"]}]
    bundle = tmp_path / "With a sibling"
    bruker_sample(bundle / "m30")
    bruker_sample(bundle / "other-run", peaks=(7.5, 3.9, 1.2))
    (bundle / "scheme.txt").write_text("starting material: O=Cc1ccccc1 benzaldehyde\n"
                                       "timepoint: sibling run (reference): other-run\n"
                                       "timepoint: 30 min (reaction): m30\n", encoding="utf-8")
    assert batch.read_bundle(bundle, tmp_path / "out.rnmr")["ready"]
    with Store(tmp_path / "out.rnmr") as store:
        own = store.list("analysis")[-1]["sample_id"]
        assert [tube["name"] for tube in tubes.tubes(store)] == ["30 min"]
        (reference,) = tubes.reference_tubes(store)
        assert reference["name"] == "sibling run" and len(reference["experiments"]) == 1
        assert [entry["name"] for entry in batch.summarize(store)["timepoints"]] == ["30 min"]
        data = consult.packet(store)
        assert [(item["label"], item["timepoint"]) for item in data["spectra"]] == [
            ("S1", "T1 (Crude)"), ("S2", "T2 (reference: sibling run, not compared)")]   # its spectra last
        assert [item["label"] for item in data["unexplained"]["spectra"]] == ["S1"]   # nothing of it is open
        stack = consult_tools.stack_1h(store, data, 3.5, 4.2)
        assert "\nS2 (T2 (reference: sibling run, not compared), 400" in stack
        (entry,) = sheet.references(store, own, data)
        assert (entry["role"], entry["name"], entry["used"]) == ("reference", "sibling run", False)


# ---- comparing the reactions of a batch (made-up screen: X, Y, Z alone and in pairs; G repeats A) ------------------------

X, Y, Z = "C=Cc1ccccc1", "CN(C)c1ccccc1", "OB(O)c1ccccc1"      # starting materials: X does not ionize, Y does
MESITYLENE, PRODUCT, PROPOSED = "Cc1cc(C)cc(C)c1", "CN(CCc1ccccc1)c1ccccc1", "CC(=O)Oc1ccccc1"
NAMES = {X: "X", Y: "Y", Z: "Z", MESITYLENE: "mesitylene", PRODUCT: "the product", PROPOSED: "a proposed ester"}
CATALYST = "[Ir(ppy)2(dtbbpy)]PF6 1 mol %, blue lamp; mesitylene internal standard"


def part(rt, mass=None, share=0., band=None, ions=1, pattern=None, area=None):
    """A made-up LC-MS component in lcms.components' shape, with the UV area its peak would have."""
    return {"retention_time_min": rt, "uv": {"share": share, "lambda_max_nm": band} if share else None, "neutral_mass": mass,
            "mass_from": [{"mz": mass + 1.007, "ion": "[M+H]+", "snr": 100 - number} for number in range(ions)] if mass else [],
            "isotopes": {"pattern": pattern, "note": ""} if pattern else None, "fragments": [], "ionizes": mass is not None,
            "background": False, "saturated": False, "contaminant": None, "area": area if area is not None else share * 10000}


SCREEN = {   # reaction -> starting materials, components, compounds NMR calls found (beyond its starting materials and standard)
    "A: X + Y": ([X, Y], [part(.40, 150.0, ions=2),                      # at the injection zone's edge: never new
                          part(2.0, 121.09, .1, 250), part(3.95, None, .8, 246, area=4000),   # X's peak, 0.12 min late
                          part(3.14, 191.0, ions=2), part(3.58, 292.2, .01, 239, ions=3), part(4.46, 295.1, .05, 265),
                          part(4.73, 768.3, .2, 257, pattern="Ir")], []),
    "B: X + Z": ([X, Z], [part(3.14, 191.0, ions=2), part(5.0, 329.2, .34, 260), part(4.46, 349.5, .05, 265),
                          part(4.73, 768.3, .2, 257, pattern="Ir")], [PRODUCT]),      # X's UV peak is gone
    "C: X": ([X], [part(3.83, None, .9, 246, area=5000), part(3.14, 191.0, ions=2), part(4.9, 500.4),
                   part(4.46, None, .05, 265), part(4.73, 768.3, .2, 257, pattern="Ir")], []),
    "D: Y": ([Y], [part(2.0, 121.09, .2, 250), part(4.46, 310.0, .05, 265)], []),
    "E: Z": ([Z], [part(4.46, None, .05, 265), part(4.73, 768.3, .2, 257, pattern="Ir")], []),
    "F: Y + Z": ([Y, Z], [part(2.0, 121.09, .1, 250), part(4.46, None, .05, 265)], [PROPOSED]),
    "G: X + Y": ([X, Y], [part(2.0, 121.09, .1, 250), part(3.83, None, .8, 246, area=4200), part(3.14, 191.0, ions=2),
                          part(3.58, 292.2, .01, 239, ions=3), part(4.46, None, .05, 265), part(4.73, 768.3, .2, 257, pattern="Ir")], []),
}


def made_up_run(name):
    """A run of SCREEN as lcms.saved_run gives it: a UV peak per component with UV, and diode-array spectra in which
    each is a band at its maximum, so that a peak can be found again by its UV spectrum."""
    import numpy as np
    time, bands = np.round(np.arange(0., 6.5, .005), 4), np.arange(200., 402., 2.)
    data, peaks = np.zeros((len(time), len(bands))), []
    for item in SCREEN[name][1]:
        if not item["uv"]:
            continue
        rt, band = item["retention_time_min"], item["uv"]["lambda_max_nm"]
        data += item["area"] / 1000 * np.exp(-.5 * ((time - rt) / .015) ** 2)[:, None] * np.exp(-.5 * ((bands - band) / 25) ** 2)[None, :]
        peaks.append({"retention_time_min": rt, "zone": None, "uv": {"on": "DAD1A", "channels": {"DAD1A": {
            "area": item["area"], "start_min": rt - .05, "end_min": rt + .05, "retention_time_min": rt}}}})
    return {"source": name, "peaks": peaks, "run": {"zones": {"injection_until_min": .36}},
            "array": {"time_min": time, "labels": bands, "data": data}, "detectors": []}


def screen_reaction(folder, name, conditions="", ratios=None):
    """A made-up analyzed reaction of SCREEN: its scheme, compounds, chosen standard and the words of its result (as
    the batch row's summary); its run is ``made_up_run``."""
    starting, _, found = SCREEN[name]
    path = folder / f"{name[0]}.rnmr"      # the letter: a colon is no part of a Windows file name
    ratios = ratios or {}
    with Store(path) as store:
        from reactionnmr.analysis import AnalysisController
        store.put("analysis", dict(AnalysisController(store).analysis, title=name))
        store.put("reaction", {"reactants": list(starting), "reagents": ["CC(N(C)C)=O"], "solvents": ["CC(N(C)C)=O"],
                               "products": [], "conditions": conditions or CATALYST})
        store.put("settings", {"id": "project-policy", "internal_standard": {"name": "mesitylene", "smiles": MESITYLENE}})
        summary = {"found": [], "tentative": []}
        for smiles in [*starting, MESITYLENE, *found]:
            record = store.put("candidate", {"smiles": smiles, "name": NAMES[smiles], "included": True})
            summary["found"].append({"id": record["id"], "name": record["name"], "ratio": ratios.get(smiles)})
    return {"name": name, "experiment": str(path), "summary": summary}


def made_up_screen(tmp_path, monkeypatch):
    """The seven reactions of SCREEN, with batch._saved_run and batch._components giving each its made-up run.
    Amounts per mesitylene: X 1.0 in A and G, 0.4 in B, 2.0 in C (two portions)."""
    monkeypatch.setattr(batch, "_saved_run", lambda store: made_up_run(store.list("analysis")[-1]["title"]))
    monkeypatch.setattr(batch, "_components", lambda run, others, solvents, **flask: SCREEN[run["source"]][1])
    return [screen_reaction(tmp_path, "A: X + Y", ratios={X: .25, MESITYLENE: .25}),
            screen_reaction(tmp_path, "B: X + Z", conditions=f"0.1 mmol of each substrate; {CATALYST.split(';')[0]}; "
                            "mesitylene (0.05 mmol) internal standard", ratios={PRODUCT: .5, MESITYLENE: .25, X: .1}),
            screen_reaction(tmp_path, "C: X", ratios={X: .5, MESITYLENE: .25}), screen_reaction(tmp_path, "D: Y"),
            screen_reaction(tmp_path, "E: Z"), screen_reaction(tmp_path, "F: Y + Z", ratios={Y: .2, MESITYLENE: .1}),
            screen_reaction(tmp_path, "G: X + Y", ratios={X: .25, MESITYLENE: .25})]


def test_a_starting_material_found_again_by_its_uv_spectrum_is_not_consumed(tmp_path, monkeypatch):
    """A duplicate vial: the substrate's peak was not matched by time, and that alone was read as consumption."""
    result = batch.compare(made_up_screen(tmp_path, monkeypatch))
    a = next(line for line in result["summary"] if line["reaction"] == "A: X + Y")
    assert a["consumed"] == [] and a["call"] == "trace"          # X's peak stands at 3.95 min in A, 0.12 min after C's and G's
    rows = made_up_screen(tmp_path / "no-spectra", monkeypatch)
    monkeypatch.setattr(batch, "_saved_run", lambda store: dict(made_up_run(store.list("analysis")[-1]["title"]), array=None))
    blind = {line["reaction"]: line for line in batch.compare(rows)["summary"]}
    assert blind["B: X + Z"]["consumed"] == [] and "no starting material is used up" in blind["B: X + Z"]["why"]   # by NMR: 0.4 of 1.0
    for entry in rows[1]["summary"]["found"]:     # and without B's NMR amount of X, nothing of X's own is measured there
        entry["ratio"] = None if entry["name"] == "X" else entry["ratio"]
    blind = {line["reaction"]: line for line in batch.compare(rows)["summary"]}
    assert blind["B: X + Z"]["consumed"] == [] and blind["B: X + Z"]["call"] == "trace"
    assert "Whether X is used up cannot be told here" in blind["B: X + Z"]["why"]


def test_a_hit_needs_a_weighty_product_that_no_control_vial_holds(tmp_path, monkeypatch):
    SCREEN["E: Z"][1].append(part(5.0, 329.2, .34, 260))       # the product of B also in Z's control vial
    try:
        line = next(line for line in batch.compare(made_up_screen(tmp_path, monkeypatch))["summary"] if line["reaction"] == "B: X + Z")
    finally:
        SCREEN["E: Z"][1].pop()
    assert line["call"] == "trace" and "also in the control vials C: X and E: Z" in line["why"]


def test_the_design_names_controls_duplicates_two_portions_and_conversion_against_the_control(tmp_path, monkeypatch):
    layout = {entry["reaction"]: entry for entry in batch.compare(made_up_screen(tmp_path, monkeypatch))["design"]}
    assert layout["C: X"]["role"] == "control" and layout["A: X + Y"]["role"] == "combination"
    assert layout["A: X + Y"]["controls"] == ["C: X", "D: Y"] and layout["A: X + Y"]["duplicates"] == ["G: X + Y"]
    assert layout["C: X"]["portions"] == {"X": 2}                 # 2.0 per mesitylene against 1.0 in A and G
    assert abs(layout["B: X + Z"]["conversion"]["X"]["converted"] - .6) < 1e-9   # 0.4 against C's 2.0 taken per portion
    assert layout["B: X + Z"]["conversion"]["X"]["basis"] == "NMR amount per standard against C: X (taken per portion: it holds two)"
    assert layout["A: X + Y"]["conversion"]["X"]["converted"] == 0.
    assert batch.design(made_up_screen(tmp_path / "design", monkeypatch))[0]["controls"] == ["C: X", "D: Y"]   # without the runs


def test_an_amount_four_times_the_others_is_a_misread_not_four_portions():
    """A misread standard multiplies every amount of its vial: the control looks as if it held four portions."""
    facts = [{"name": name, "starting": held, "names": {X: "X", Y: "Y"}}
             for name, held in (("A", [X, Y]), ("B", [X, Y]), ("C", [X]), ("D", [Y]))]
    layout = {entry["reaction"]: entry for entry in batch._design(facts, {X: {0: 1.0, 1: 1.0, 2: 4.2}})}
    assert layout["C"]["portions"] == {} and layout["C"]["out_of_line"] == {"X": 4.2}   # against 1.0 in A and B
    assert "X" not in layout["A"]["conversion"]                    # its only control's amount is not used


def test_a_starting_material_mostly_gone_by_uv_area_is_consumed_whatever_its_share(tmp_path, monkeypatch):
    SCREEN["C: X"][1][0]["area"] = 900          # under a quarter of G's 4200 and A's 4000: mostly used up, though still 90 % of C's UV
    try:
        result = batch.compare(made_up_screen(tmp_path, monkeypatch))
    finally:
        SCREEN["C: X"][1][0]["area"] = 5000
    line = next(line for line in result["summary"] if line["reaction"] == "C: X")
    assert line["consumed"] == ["X is mostly used up (its UV peak is 21 % of that in the other reactions with X)"]
    assert line["call"] == "hit" and line["why"].startswith("X is mostly used up")   # and m/z 192, on which two ions agree


def test_a_structure_found_in_one_reaction_is_looked_for_in_every_reaction_that_holds_its_precursors(tmp_path, monkeypatch):
    """In a screen, dimers proposed for some vials were never listed for others that hold the same alkene."""
    rows = made_up_screen(tmp_path, monkeypatch)
    offered = batch.pooled(rows)
    product = [(offer["name"], offer["from"], offer["precursors"]) for offer in offered["A: X + Y"]]
    assert product == [("the product", "B: X + Z", ["X"])]            # it holds X (B's other substrate Z it does not)
    assert [offer["name"] for offer in offered["C: X"]] == ["the product"] and offered["G: X + Y"][0]["name"] == "the product"
    assert offered["D: Y"] == [] and offered["E: Z"] == [] and offered["B: X + Z"] == []
    assert all(offer["name"] != "a proposed ester" for offers in offered.values() for offer in offers)   # holds no substrate
    assert batch.pool(rows) == {"A: X + Y": ["the product"], "C: X": ["the product"], "G: X + Y": ["the product"]}
    with Store(Path(rows[0]["experiment"])) as store:
        listed = next(item for item in store.list("candidate") if item["name"] == "the product")
    assert listed["origin"] == batch.POOLED and listed["source"] == "pooled from B: X + Z" and listed["included"]
    assert batch.pool(rows) == {}                                     # listed once


def test_the_batch_compares_again_the_reactions_that_gained_structures_from_the_others(tmp_path, monkeypatch):
    from reactionnmr.ui.workbench import runner
    rows = made_up_screen(tmp_path / "screen", monkeypatch)
    analyzed = []
    monkeypatch.setattr(runner, "analyse", lambda store, controller, **words: analyzed.append(store.list("analysis")[-1]["title"]))
    monkeypatch.setattr(batch, "summarize", lambda store: {"found": [], "tentative": []})
    running = batch.Batch(tmp_path / "batch")
    running._rows = [dict(row, id=row["name"], state="done", notes=[], progress="", fraction=1.) for row in rows]
    running._pool_round()
    assert sorted(analyzed) == ["A: X + Y", "C: X", "G: X + Y"]
    a = next(row for row in running.reactions() if row["id"] == "A: X + Y")
    assert a["state"] == "done" and a["notes"] == ["1 structure from the other reactions of the batch listed and compared."]


def test_the_story_tells_a_mismatch_first_then_the_outcome_what_is_left_what_is_open_and_the_doubts_last(tmp_path):
    """A made-up crude, told from its saved results alone, in the order the chemist reads it (cautions
    led 26 of 27 stories, up to six of them, before what happened)."""
    from reactionnmr import headless, tubes
    from reactionnmr.analysis import AnalysisController
    with Store(tmp_path / "story.rnmr") as store:
        controller = AnalysisController(store)
        own = controller.analysis["sample_id"]
        ids = {name: controller.add_structure(smiles, name)["id"] for smiles, name in (
            ("C=Cc1ccccc1", "styrene"), ("Cc1cc(C)cc(C)c1", "mesitylene"), ("CC(=O)c1ccccc1", "acetophenone"),
            ("c1ccncc1", "pyridine"), ("c1cc[nH+]cc1", "pyridinium"), ("CCO", "ethanol"))}
        pyridinium = store.get("candidate", ids["pyridinium"])
        store.put("candidate", dict(pyridinium, form_of="c1ccncc1"))
        reaction = {"reactants": ["C=Cc1ccccc1"], "reagents": ["c1ccncc1"], "products": ["CC(=O)c1ccccc1"], "solvents": []}
        store.put(tubes.SCHEME_CHECK, {"id": own, "sentence": "The tube does not match the scheme: made up."})
        store.put(batch.BALANCE, {"id": own, "lines": ["Aryl groups: 0.50 per standard in solution against 1.00 (50 %)."]})
        store.put(headless.FRAGMENT, {"id": f"{own}:F1", "sample_id": own, "text": "n-propyl on a carbon without hydrogens. More words.",
                                      "signals": [{"experiment_id": "e", "ppm": .95, "ppm2": None}]})
        candidates = {item["id"]: item for item in store.list("candidate")}
        names = {key: item["name"] for key, item in candidates.items()}
        words = {ids["styrene"]: "found", ids["mesitylene"]: "found", ids["acetophenone"]: "found", ids["pyridinium"]: "found",
                 ids["pyridine"]: "not_found", ids["ethanol"]: "apart"}
        measured = [{"reference": {"id": ids["mesitylene"], "by": "internal standard"},
                     "stated": {"standard_mmol": .1, "basis": "as the conditions give it", "loading_mmol": .1},
                     "measured": {"standard": ids["mesitylene"], "rows": [
                         {"id": ids["styrene"], "amount": .2, "percent": 20.},
                         {"id": ids["acetophenone"], "amount": .6, "percent": 60., "flags": ["above 100 % of the limiting substrate (60 %)"]},
                         {"id": ids["mesitylene"], "amount": 1.}]}}]
        lines = batch.story(store, {"mixture_fit": {"explained_area": .7}}, candidates, names, words, measured, reaction, "Run an HSQC.")
        told = [line["text"] for line in lines]
    assert [line["kind"] for line in lines] == ["caution", "headline", "headline", "left", "left", "product",
                                                "balance", "open", "open", "open", "doubt"]
    assert told[0] == "The tube does not match the scheme: made up."                 # the mismatch first: it changes the rest
    assert told[1] == "styrene: about 20 % of its loading is left."
    assert told[2] == "The main product is acetophenone (found); its amount is in doubt."   # the doubt said, no number
    assert told[3] == "Starting material styrene: found, about 0.2 per mesitylene (20 % of the loading, if the standard is 0.1 mmol)."
    assert told[4] == "pyridine is present as pyridinium."
    assert told[5] == "These spectra cannot tell apart ethanol: each fits, none has a signal of its own."
    assert told[6:10] == ["Aryl groups: 0.50 per standard in solution against 1.00 (50 %).",
                          "About 30 % of the fitted 1H signal is explained by no listed compound.",
                          "Open signals form: n-propyl on a carbon without hydrogens.", "Most likely to settle what is open: Run an HSQC."]
    assert told[10] == "Amounts in doubt, not stated above: acetophenone (above 100 % of the limiting substrate (60 %))."
    assert lines[10]["compounds"] == [ids["acetophenone"]]


def test_the_story_names_a_found_main_product_before_a_tentative_one_in_plain_words(tmp_path):
    """Faults seen in the stories of real reactions: a Tentative compound with an impossible amount as the headline,
    the words "is cannot be told apart", the name "Candidate 7" and "this vial is a nothing"."""
    from reactionnmr import result_text
    from reactionnmr.analysis import AnalysisController
    with Store(tmp_path / "plain.rnmr") as store:
        controller = AnalysisController(store)
        ids = {name: controller.add_structure(smiles, name)["id"] for smiles, name in (
            ("C=Cc1ccccc1", "styrene"), ("Cc1cc(C)cc(C)c1", "mesitylene"), ("c1ccc(C2CCC2c2ccccc2)cc1", "dimer"),
            ("CC(=O)c1ccccc1", "acetophenone"))}
        made = controller.add_structure("N#CC(CCN(C)C(C)=O)c1ccccc1", "")       # listed without a name: "Candidate 5"
        store.put("candidate", dict(made, origin="by mechanism", steps=["a radical adds to the alkene."]))
        store.put(batch.SHARED, {"id": batch.SHARED, "call": "nothing", "why": "No component is tied to its starting materials; "
                                 "NMR calls Candidate 5 tentative."})   # saved at analysis time, with the app's own name
        candidates = {item["id"]: item for item in store.list("candidate")}
        names = {key: result_text.label(item) for key, item in candidates.items()}
        words = {ids["styrene"]: "found", ids["mesitylene"]: "found", ids["dimer"]: "found", made["id"]: "tentative",
                 ids["acetophenone"]: "apart"}
        measured = [{"reference": {"id": ids["mesitylene"], "by": "internal standard"},
                     "stated": {"standard_mmol": .1, "basis": "as the conditions give it", "loading_mmol": .1},
                     "measured": {"standard": ids["mesitylene"], "rows": [
                         {"id": made["id"], "amount": 40., "percent": 4060.,
                          "flags": ["above 100 % of the limiting substrate (4060 %)",
                                    "fit and integral disagree (the 1H fit gives 0.18, the signals 40.10)"]},
                         {"id": ids["dimer"], "amount": .3, "percent": 30.}, {"id": ids["mesitylene"], "amount": 1.},
                         {"id": ids["styrene"], "amount": 1.2, "percent": 122., "flags": ["above 100 % of the limiting substrate (122 %)"]}]}}]
        reaction = {"reactants": ["C=Cc1ccccc1"], "reagents": [], "products": ["CC(=O)c1ccccc1"], "solvents": []}
        lines = batch.story(store, {}, candidates, names, words, measured, reaction, "An HSQC would show Candidate 5.")
        told = [line["text"] for line in lines]
    assert "Most likely to settle what is open: An HSQC would show C13H16N2O (by mechanism)." in told
    assert made["name"] == "Candidate 5" and names[made["id"]] == "C13H16N2O (by mechanism)"           # S4
    assert told[0] == "styrene is still present; how much of it is left is in doubt."                  # not "122 % is left"
    assert told[1] == "The main product is dimer (found), about 0.3 per mesitylene (30 % of the loading, if the standard is 0.1 mmol)."   # S2
    assert "The intended product acetophenone fits, but every signal it has is shared with a look-alike." in told   # S3
    screen = next(line for line in lines if line["kind"] == "screen")
    assert screen["text"] == ("The screen shows no cross product in this vial: No component is tied to its starting materials; "
                              "NMR calls C13H16N2O (by mechanism) tentative.")                               # S5, and S4 in saved words
    assert told.index(screen["text"]) > 0                                                              # after the headline
    assert "C13H16N2O (by mechanism) (possibly there); first step: a radical adds to the alkene." in told   # no amount: it is flagged
    assert not any("4060" in text or "122 %" in text for text in told[:-1]) and lines[-1]["kind"] == "doubt"
    assert "4060" in told[-1] and "styrene (above 100 % of the limiting substrate (122 %))" in told[-1]
    measured[0]["stated"]["portions"] = 2   # a two-portion vial (tubes.with_portions): said before what is left
    with Store(tmp_path / "plain.rnmr") as store:
        doubled = batch.story(store, {}, candidates, names, words, measured, reaction, "")
    assert doubled[0] == {"text": "This vial holds two portions of its starting material; each percentage is of the two together.",
                          "kind": "headline", "compounds": [], "signals": []}


def test_the_story_says_where_a_compound_comes_from_in_the_words_the_app_already_has(tmp_path):
    from reactionnmr.analysis import AnalysisController
    with Store(tmp_path / "origins.rnmr") as store:
        controller = AnalysisController(store)
        acid = controller.add_structure("CC(=O)O", "acetic acid")
        store.put("candidate", dict(acid, generation_provenance=[{"role": "Co-product of a step", "reason":
                  "What leaves in this step: the N-nitrosoamide breaks down (made up). Listed whatever its size."}]))
        adduct = controller.add_structure("CC(=O)N(C)CC(c1ccccc1)C", "adduct", source="by mechanism for M 205.1 (dimethylacetamide + styrene)")
        store.put("candidate", dict(adduct, steps=["a radical adds to the alkene"]))
        solvent = controller.add_structure("CC(=O)N(C)C", "dimethylacetamide")
        candidates = {item["id"]: item for item in store.list("candidate")}
        names = {key: item["name"] for key, item in candidates.items()}
        words = {acid["id"]: "found", adduct["id"]: "tentative", solvent["id"]: "found"}
        told = [line["text"] for line in batch.story(store, {}, candidates, names, words, [],
                                                      {"reactants": [], "solvents": ["CC(=O)N(C)C"]}, "")]
    assert "acetic acid (found); released in the step the N-nitrosoamide breaks down." in told
    assert "adduct (possibly there); by mechanism: a radical adds to the alkene; comes from the solvent." in told


def test_a_bundle_processed_again_is_kept_beside_the_first_named_with_the_date_or_replaces_it(tmp_path):
    from datetime import date
    bundle = tmp_path / "Again"
    bruker_sample(bundle / "crude")
    (bundle / "scheme.txt").write_text("starting material: C=Cc1ccccc1 styrene\n", encoding="utf-8")
    kept = batch.Batch(tmp_path / "batch")
    first = kept.add([bundle])[0]
    assert kept.already_added([bundle]) == [first["name"]] and kept.already_added([tmp_path / "Other"]) == []
    second = kept.add([bundle])[0]                                       # the default: keep both
    assert second["name"] == f"{first['name']} ({date.today():%d %b %Y})" and len(kept.reactions()) == 2
    third = kept.add([bundle], again="replace")[0]
    assert [row["id"] for row in kept.reactions()] == [third["id"]] and not Path(first["experiment"]).exists()


def test_a_call_is_kept_only_where_the_design_combines_starting_materials_and_two_portions_are_kept(tmp_path):
    """A made-up screen (X + Y, the controls X and Y, the X control holding two portions) and a made-up batch of one
    reaction's three fractions: only the screen's reactions get a call."""
    def kept(batch_of, amounts=None):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        facts = [{"name": name, "starting": held, "names": {X: "X", Y: "Y"}, "experiment": str(folder / f"{index}.rnmr")}
                 for index, (name, held) in enumerate(batch_of)]
        summary = [{"call": "nothing", "why": "no component is tied to its starting materials", "consumed": []}] * len(facts)
        batch.keep_shared(facts, [], summary, batch._design(facts, amounts))
        records = {}
        for fact in facts:
            with Store(Path(fact["experiment"])) as store:
                records[fact["name"]] = store.get(batch.SHARED, batch.SHARED)
        return records

    screen = kept((("A: X + Y", [X, Y]), ("C: X", [X]), ("D: Y", [Y])), {X: {0: 1., 1: 2.}})
    assert all(record["screen"] and record["call"] == "nothing" for record in screen.values())
    assert screen["C: X"]["portions"] == {X: 2} and screen["A: X + Y"]["portions"] == {}
    fractions = kept((("wash", [X]), ("first fraction", [X]), ("second fraction", [X])))
    assert all(not record["screen"] and record["call"] == "" and record["why"] == "" for record in fractions.values())


def test_the_chemist_states_portions_in_scheme_txt_and_a_level_between_one_and_two_portions_is_said():
    read = batch.read_scheme("starting material: C=Cc1ccccc1\nportions: 2\n")
    assert read["portions"] == 2 and read["notes"] == []
    assert batch.read_scheme("portions: two\n")["portions"] is None and "whole number" in batch.read_scheme("portions: two\n")["notes"][0]
    facts = [{"name": name, "starting": held, "names": {X: "X", Y: "Y"}}
             for name, held in (("A", [X, Y]), ("B", [X, Y]), ("C", [X]), ("D", [Y]))]
    layout = {entry["reaction"]: entry for entry in batch._design(facts, {X: {0: 1.0, 1: 1.0, 2: 1.6}})}
    assert layout["C"]["portions"] == {} and layout["C"]["levels"] == {X: {"name": "X", "ratio": 1.6}}


def test_the_main_product_is_the_largest_found_one_even_when_its_amount_is_in_doubt(tmp_path):
    """Seen on a real screen: the real main product (found, its amount in doubt) gave way to a by-product at a
    thirtieth of it. The largest Found compound stays the main product with its doubt said; a smaller one is not
    promoted, and a Tentative one is never the main product while a product is Found."""
    from reactionnmr.analysis import AnalysisController
    with Store(tmp_path / "main.rnmr") as store:
        controller = AnalysisController(store)
        ids = {name: controller.add_structure(smiles, name)["id"] for smiles, name in (
            ("N#Cc1ccc(C#N)cc1", "dicyanobenzene"), ("Cc1cc(C)cc(C)c1", "mesitylene"), ("N#Cc1ccc(CC2=CC=CC=C2)cc1", "product"),
            ("N#Cc1ccc(CN(Cc2ccc(C#N)cc2)c2ccccc2)cc1", "by-product"), ("CC(=O)c1ccccc1", "a tentative one"))}
        candidates = {item["id"]: item for item in store.list("candidate")}
        names = {key: item["name"] for key, item in candidates.items()}
        words = {ids["dicyanobenzene"]: "found", ids["mesitylene"]: "found", ids["product"]: "found", ids["by-product"]: "found",
                 ids["a tentative one"]: "tentative"}
        measured = [{"reference": {"id": ids["mesitylene"], "by": "internal standard"}, "stated": None,
                     "measured": {"standard": ids["mesitylene"], "rows": [
                         {"id": ids["product"], "amount": .79, "flags": ["fit and integral disagree (the 1H fit gives 0.44, the signals 0.79)"]},
                         {"id": ids["by-product"], "amount": .27}, {"id": ids["a tentative one"], "amount": 2.},
                         {"id": ids["mesitylene"], "amount": 1.}]}}]
        reaction = {"reactants": ["N#Cc1ccc(C#N)cc1"], "reagents": [], "products": [], "solvents": []}
        told = [line["text"] for line in batch.story(store, {}, candidates, names, words, measured, reaction, "")]
        assert told[0] == "The main product is product (found); its amount is in doubt."
        assert not any(text.startswith("The main product is by-product") for text in told)
        assert "by-product (found), about 0.27 per mesitylene." in told
        words[ids["product"]] = words[ids["by-product"]] = "tentative"            # nothing Found: a Tentative one may be
        told = [line["text"] for line in batch.story(store, {}, candidates, names, words, measured, reaction, "")]
        assert told[0] == "The main product may be a tentative one (Possibly), about 2 per mesitylene."


def test_a_vial_that_may_hold_more_than_one_portion_says_so_in_place_of_the_share_left(tmp_path):
    """A substrate at 1.4 to under 1.7 times its level in the other vials carries a portions note and no
    flag; the story says the starting material is left and gives the note, not "about 121 % of its loading is left".
    A vial the design loads twice keeps its own sentence and its percentages."""
    from reactionnmr.analysis import AnalysisController
    with Store(tmp_path / "portions.rnmr") as store:
        controller = AnalysisController(store)
        ids = {name: controller.add_structure(smiles, name)["id"] for smiles, name in (
            ("C=Cc1ccccc1", "styrene"), ("Cc1cc(C)cc(C)c1", "mesitylene"))}
        candidates = {item["id"]: item for item in store.list("candidate")}
        names = {key: item["name"] for key, item in candidates.items()}
        words = {ids["styrene"]: "found", ids["mesitylene"]: "found"}
        note = "styrene is 1.5 times its level in the other styrene vials; the vial may hold more than one portion."
        stated = {"standard_mmol": .1, "basis": "as the conditions give it", "loading_mmol": .1, "portions_note": note}
        measured = [{"reference": {"id": ids["mesitylene"], "by": "internal standard"}, "stated": stated,
                     "measured": {"standard": ids["mesitylene"], "rows": [
                         {"id": ids["styrene"], "amount": 1.21, "percent": 121.}, {"id": ids["mesitylene"], "amount": 1.}]}}]
        reaction = {"reactants": ["C=Cc1ccccc1"], "reagents": [], "products": [], "solvents": []}
        told = [line["text"] for line in batch.story(store, {}, candidates, names, words, measured, reaction, "")]
        assert told[0] == ("styrene is left. Styrene is 1.5 times its level in the other styrene vials; the vial may hold "
                           "more than one portion.")
        assert not any("121 %" in text for text in told)
        stated.pop("portions_note")
        stated["portions"] = 2                                                       # loaded twice by design
        measured[0]["measured"]["rows"][0]["percent"] = 60.5
        told = [line["text"] for line in batch.story(store, {}, candidates, names, words, measured, reaction, "")]
        assert told[:2] == ["This vial holds two portions of its starting material; each percentage is of the two together.",
                            "styrene: about 60 % of its loading is left."]


def test_the_batch_takes_the_consultation_s_word_for_what_the_rule_left_undecided(tmp_path):
    """Claude decides the undecided: a judged compound is listed under its judged word, marked as
    Claude's reading, and the story says which words are the consultation's; Not found takes it off the lists."""
    from reactionnmr import consult
    from reactionnmr.example import unpack_example
    with Store(unpack_example(tmp_path / "mitsunobu.rnmr")) as store:
        for kind in ("detailed-analysis", "consultation"):   # the example as the app alone compared it
            for record in store.list(kind):
                store.delete(kind, record["id"])
        before = batch.summarize(store)
        ids = {item.get("name"): item["id"] for item in store.list("candidate")}
        store.put("consultation", {"id": "look", "created_at": "2026-11-24T12:00:00", "judged": [
            {"candidate_id": ids["diisopropyl azodicarboxylate"], "label": "C9", "word": "Likely", "amount": .3, "why": "w", "rule": "Possibly"},
            {"candidate_id": ids["Conjugate acid of the base"], "label": "C19", "word": "Not found", "amount": None, "why": "w", "rule": "Possibly"}]})
        after = batch.summarize(store)
    listed = {item["name"]: item for item in after["tentative"] + after["found"]}
    assert listed["diisopropyl azodicarboxylate"]["source"] == consult.SOURCE_REPLY and listed["diisopropyl azodicarboxylate"]["word"] == "Likely"
    assert "Conjugate acid of the base" in {item["name"] for item in before["tentative"]} and "Conjugate acid of the base" not in listed
    reading = [line for line in after["story"] if line["kind"] == "reading"]
    assert len(reading) == 1 and "diisopropyl azodicarboxylate: Likely (from the spectra alone: Possibly)" in reading[0]["text"]
    assert not [line for line in before["story"] if line["kind"] == "reading"]   # no consultation, no sentence


def test_after_a_full_analysis_the_story_is_told_from_its_reading():
    def entry(word, text="", **more):
        return dict({"word": word, "amount_text": text, "amount": None, "at_most": None, "set_name": "", "set_text": "", "set_word": "",
                     "medium": False}, **more)

    candidates = {"drawn": {"smiles": "CCCCBr", "name": "1-bromobutane", "origin": "drawn"}, "alcohol": {"smiles": "CCCCO", "name": "1-butanol"},
                  "ether": {"smiles": "CCCCOCCCC", "name": "dibutyl ether"}, "trace": {"smiles": "CCCC=O", "name": "butanal"},
                  "cis": {"smiles": "C/C=C\\C", "name": "cis-2-butene"}, "trans": {"smiles": "C/C=C/C", "name": "trans-2-butene"},
                  "water": {"smiles": "O", "name": "water"}, "other": {"smiles": "CCO", "name": "ethanol"}}
    names = {key: item["name"] for key, item in candidates.items()}
    told = {"reference": "alcohol", "unlisted": [{"name": "Unknown: a singlet", "unknown": True}, {"name": "THF"}],
            "by": {"drawn": entry("Not found", at_most=.03), "alcohol": entry("Found", "1", amount=(1., 1.)),
                   "ether": entry("Found", "0.48, 0.40 to 0.55", amount=(.4, .55)), "trace": entry("Likely", "0.002", amount=(.002, .002)),
                   "cis": entry("Possibly", set_name="2-butenes", set_text="0.1"), "trans": entry("Possibly", set_name="2-butenes", set_text="0.1"),
                   "water": entry("Found", medium=True)}}
    said = batch.analysis_story(told, candidates, names, {}, {"other": "apart", "alcohol": "apart"}, "LC-MS of the same solution.")
    assert [line["text"] for line in said] == [
        "The main compound is 1-butanol (found). The amounts here are per mole of it.",
        "1-bromobutane is not found (at most 0.03).",
        "dibutyl ether (found): 0.48 (0.40 to 0.55).",
        "butanal (likely): 0.002.",
        "The full analysis could not tell apart cis-2-butene, trans-2-butene (possibly): together 0.1.",
        "Not judged by the full analysis, so the app's own rule speaks: ethanol (sharing every signal).",
        "The full analysis left 1 group of signals without a structure; its report describes it.",
        "The full analysis's first suggestion for what is open: LC-MS of the same solution."]
    assert [line["kind"] for line in said] == ["headline", "headline", "product", "product", "product", "product", "open", "open"]
    assert said[4]["compounds"] == ["cis", "trans"]   # each name in a sentence is a link to its compound
