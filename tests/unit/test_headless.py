import os
from pathlib import Path

import numpy as np
import pytest

from reactionnmr import headless
from reactionnmr.analysis import AnalysisController
from reactionnmr.app import main
from reactionnmr.store import Store
from made_up_samples import lcms_only_store


def test_the_app_removes_what_killed_processes_left_in_the_temporary_folder(tmp_path):
    from reactionnmr.app import sweep_temporary
    day = 24 * 3600
    for name in ("sh-analysis-old", "shift-happens-many-old", "shift-happens-ahead", "shift-happens-scans", "someone-else",
                 "sh-analysis-new", "shift-happens-run-old-folder-new-file"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "made.json").write_text("{}")
        if not name.endswith("new"):
            for path in (tmp_path / name / "made.json", tmp_path / name):
                os.utime(path, (os.path.getmtime(path) - 3 * day,) * 2)
    os.utime(tmp_path / "shift-happens-run-old-folder-new-file", (os.path.getmtime(tmp_path) - 3 * day,) * 2)  # folder old, file new
    (tmp_path / "shift-happens-run-old-folder-new-file" / "made.json").touch()
    sweep_temporary(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "sh-analysis-new", "shift-happens-ahead", "shift-happens-run-old-folder-new-file", "shift-happens-scans", "someone-else"]


def test_add_and_export_without_a_window_and_a_refusal_is_one_sentence(tmp_path, capsys):
    scheme = tmp_path / "compounds.smi"
    scheme.write_text("CCO ethanol\n", encoding="utf-8")
    project = tmp_path / "run.rnmr"
    assert main([str(project), "--add", str(scheme), "--export", str(tmp_path / "report")]) == 0
    written = {path.suffix for path in (tmp_path / "report").iterdir()}
    assert written == {".pdf", ".csv", ".json", ".sdf", ".npz"}   # the report as PDF and the data files; no HTML page
    assert next((tmp_path / "report").glob("*.pdf")).read_bytes()[:5] == b"%PDF-"
    with Store(project) as store:
        assert [compound["smiles"] for compound in store.list("candidate")] == ["CCO"]
    picture = tmp_path / "scheme.png"
    picture.write_bytes(b"not a scheme")
    assert main([str(project), "--add", str(picture)]) == 1
    assert capsys.readouterr().err.strip().count("\n") == 0   # one sentence, no traceback


def test_analyse_without_a_window_says_what_is_missing_and_why_prediction_cannot_run(tmp_path, monkeypatch):
    with Store(tmp_path / "empty.rnmr") as store:
        controller = AnalysisController(store)
        assert headless.analyse(store, controller).startswith("Nothing to analyze")
        controller.add_structure("CCO", "Ethanol")
        axis = np.linspace(10, 0, 2001)
        controller.add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": np.exp(-((axis - 1.2) / .01) ** 2),
                                   "axes": [{"isotope": "1H", "values": axis, "reference_convention": "TMS"}]})
        from reactionnmr.adapters import combined
        monkeypatch.setattr(combined, "combined_runtime_status", lambda settings=None: {"available": False, "reason": "The prediction files were not found."})
        assert headless.analyse(store, controller) == "Shift prediction is not set up on this computer. The prediction files were not found."


UNREADABLE = "The prediction program returned an unreadable answer."


@pytest.fixture
def example_store(tmp_path, monkeypatch):
    """The tarragon example, with prediction "set up" and a stand-in for the prediction step: a compound with a saved
    prediction reuses it, any other gets a failed job carrying the worker's sentence for an empty answer."""
    from reactionnmr import providers
    from reactionnmr.adapters import combined
    from reactionnmr.example import unpack_example
    from reactionnmr.models import new_id

    class Workflow:
        def __init__(self, controller, coordinator):
            self.store = controller.store

        def combined_predict(self, candidate_id, solvent=None):
            saved = self.store.list("prediction", candidate_id=candidate_id, status="completed")
            return self.store.put("job", {"id": new_id(), "kind": "stand-in", "state": "completed" if saved else "failed",
                                          "error": None if saved else {"code": "WorkerError", "message": UNREADABLE}})

    monkeypatch.setattr(providers, "ProviderWorkflow", Workflow)
    monkeypatch.setattr(headless, "advise_solvents", lambda *args, **options: pytest.fail("Analyze predicts no other NMR solvent"))
    monkeypatch.setattr(combined, "combined_runtime_status", lambda settings=None: {"available": True, "reason": ""})
    with Store(unpack_example(tmp_path / "example.rnmr", "tarragon")) as store:
        yield store


def test_analyze_after_adding_a_spectrum_compares_with_every_spectrum_now_there(example_store):
    """A spectrum added after an analysis changed nothing at the next Analyze. The second analysis must
    read the new spectrum, reuse the saved predictions (no structure changed) and judge again."""
    from reactionnmr.result_text import result
    from reactionnmr.screening_workflow import capture_screen_inputs, saved_screen
    for record in example_store.list("experiment"):   # the ¹H spectrum alone at first
        if len(record["isotopes"]) == 2:
            example_store.delete("experiment", record["id"])
    controller = AnalysisController(example_store)

    def verdicts():
        screen = saved_screen(example_store)
        return screen, {row["candidate_id"]: result(row)[0] for row in screen["results"]}

    assert headless.analyse(example_store, controller, say=lambda line: None) is None
    before_screen, before = verdicts()
    predictions = len(example_store.list("prediction"))
    product = next(compound for compound in example_store.list("candidate") if compound["name"].startswith("DMC-2"))
    bundle = example_store.list("prediction", candidate_id=product["id"], status="completed")[-1]["bundle"]
    axis = np.linspace(220, -5, 32768)
    carbons = sum(np.exp(-((axis - signal["shift_ppm"]) / .05) ** 2) for signal in bundle["resonances"]["13C"])
    controller.add_experiment({"kind": "13C", "name": "Fraction 13C", "solvent": "CD3OD", "data": carbons,
                               "axes": [{"isotope": "13C", "values": axis, "frequency_mhz": 125.0, "reference_convention": "TMS"}]})
    assert headless.analyse(example_store, controller, say=lambda line: None) is None
    after_screen, after = verdicts()
    assert after_screen["id"] != before_screen["id"] and len(example_store.list("prediction")) == predictions
    captured = capture_screen_inputs(example_store)   # what the comparison read: every spectrum of the timepoint
    assert after_screen["input_hash"] == captured["key"] and {item["kind"] for item in captured["experiments"]} == {"1H", "13C"}
    # the comparison each analysis replaced is not kept: megabytes each, on every analysis
    assert [screen["id"] for screen in example_store.list("spectral-screen")] == [after_screen["id"]]
    # The 1H spectrum alone leaves the compound and its regioisomer both tentative; with its 13C lines, all seen,
    # it is found.
    assert (before[product["id"]], after[product["id"]]) == ("tentative", "found")
    assert (before_screen["claims"] or {}).get("method") == "claims-by-type-v2" and after_screen["claims"] is None   # 1H alone only

    # A spectrum the comparison cannot use is named with the reason, never dropped in silence.
    controller.add_experiment({"kind": "13C", "name": "Unreferenced 13C", "solvent": "CD3OD", "data": carbons[::-1].copy(),
                               "axes": [{"isotope": "13C", "values": axis, "frequency_mhz": 125.0}]})
    said = []
    assert headless.analyse(example_store, controller, say=said.append) is None
    assert any(line.startswith("Unreferenced 13C was not compared: Reference needs review.") for line in said)


def test_claude_may_start_before_the_search_for_structures_and_a_rerun_after_a_reply_lists_and_proposes_nothing(example_store, monkeypatch):
    """On a real crude (2026-11-27) Claude waited 192 s for the search for structures that explain what is left, and
    after its reply added four structures the whole chain ran again, that search included. The chain now says when the
    comparison, amounts, balance and quality are saved, with the last analysis's suggestions gone (Claude's sheet must
    not list them: they are replaced at the end); the rerun after a reply predicts, compares and measures only."""
    from reactionnmr import candidate_pool, quality
    from reactionnmr.models import new_id
    from reactionnmr.screening_workflow import saved_screen
    controller, steps = AnalysisController(example_store), []
    for module, name in ((quality, "keep"), (candidate_pool, "compute"), (headless, "suggest_structures"), (headless, "second_pass")):
        monkeypatch.setattr(module, name, lambda *arguments, _step=getattr(module, name), _name=name, **options:
                            steps.append(_name) or _step(*arguments, **options))

    def suggestion(smiles):
        return example_store.put(headless.SUGGESTION, {"id": new_id(), "smiles": smiles, "name": smiles, "note": "", "source": "candidate pool",
                                                       "state": "waiting", "molblock": "", "svg": ""})["id"]

    old = suggestion("CC(C)O")
    waiting = lambda: [record["id"] for record in example_store.list(headless.SUGGESTION, state="waiting")]   # noqa: E731
    assert headless.analyse(example_store, controller, say=lambda line: None, ready=lambda: steps.append(("ready", waiting()))) is None
    assert steps.index(("ready", [])) == steps.index("keep") + 1 and steps[-1] == "suggest_structures" and old not in waiting()

    listed, compared = len(example_store.list("candidate")), saved_screen(example_store)["id"]
    kept, gone = suggestion("CCCCO"), suggestion("CCO")
    before, steps[:] = waiting(), []
    added = controller.add_structure("CCO", "Ethanol")["id"]   # a reply lists one the app suggested
    assert headless.analyse(example_store, controller, say=lambda line: None, again=True) is None
    assert steps == ["keep"] and len(example_store.list("candidate")) == listed + 1   # nothing proposed, nothing else listed
    assert waiting() == [item for item in before if item != gone] and kept in waiting()   # the suggestions stay, less the one listed
    assert saved_screen(example_store)["id"] != compared and added in {row["candidate_id"] for row in saved_screen(example_store)["results"]}
    assert len(example_store.list("spectral-screen")) == 1   # the comparison it replaced is not kept


def test_with_claude_the_search_for_structures_comes_after_the_result(example_store, monkeypatch):
    """Result first, then pool: the search for structures that explain what is left is not in the
    chain of an Analyze with Claude (``pool`` False) but runs after the result (``pool_job``)."""
    from reactionnmr import candidate_pool, conditioning
    controller, steps = AnalysisController(example_store), []
    for module, name in ((candidate_pool, "compute"), (headless, "suggest_structures")):
        monkeypatch.setattr(module, name, lambda *arguments, _step=getattr(module, name), _name=name, **options:
                            steps.append(_name) or _step(*arguments, **options))
    for kind in ("spectral-screen", conditioning.CONDITIONED):   # a fresh experiment: nothing compared or fitted yet
        for record in example_store.list(kind):
            example_store.delete(kind, record["id"])
    monkeypatch.setattr(conditioning, "_KEPT", {})   # nor held by this process from an earlier test

    assert headless.analyse(example_store, controller, say=lambda line: None, pool=False) is None
    assert "compute" not in steps and "suggest_structures" not in steps and example_store.list("spectral-screen")
    headless.pool_job(example_store, controller, say=lambda line: None)
    assert steps[-1] == "suggest_structures"


def test_the_sample_type_sets_which_side_products_are_listed_and_what_is_reported(example_store, tmp_path):
    """A crude mixture lists the checklist's side products; a pure compound keeps the reaction's own side products as
    suggestions (not the reagent's by-product) and names the main compound; an isolation mixture has no side product."""
    from made_up_samples import WITTIG
    from reactionnmr.example import unpack_example
    from reactionnmr.providers import load_settings

    def analyzed(kind):
        with Store(unpack_example(tmp_path / f"{kind}.rnmr", "tarragon")) as store:
            controller = AnalysisController(store)
            controller.import_scheme(text=WITTIG)   # a made-up reaction for the example's spectra, its by-product listed
            controller.add_structure("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "Triphenylphosphine oxide")
            store.put("settings", dict(load_settings(store), sample_type=kind))
            said = []
            assert headless.analyse(store, controller, say=said.append) is None
            listed = {record["name"] for record in store.list("candidate") if record.get("included", True)}
            waiting = {record["name"] for record in store.list(headless.SUGGESTION) if record["state"] == "waiting"}
        return listed, waiting, said

    side = {"Aldehyde oxidation product", "Ester hydrolysis product (C9H8O2)"}
    crude, _, said = analyzed("crude")
    assert side <= crude and "Triphenylphosphine oxide" in crude and not any(line.startswith("Sample (crude):") for line in said)
    pure, pure_waiting, said = analyzed("pure")
    assert not side & pure and side <= pure_waiting and {"Product 1 (C10H10O2)", "Triphenylphosphine oxide"} <= pure
    assert any(line.startswith("Sample (purified): ") for line in said)   # the main compound and its share
    isolation, isolation_waiting, said = analyzed("isolation")
    assert not side & (isolation | isolation_waiting)
    assert "Product 1 (C10H10O2)" in isolation


def test_the_main_compound_s_share_leaves_out_solvents_and_counts_only_what_is_measured(example_store):
    ids = {record["name"]: record["id"] for record in example_store.list("candidate")}
    product, methanol = ids["DMC-2 (4-O-methyldavidigenin)"], ids["Methanol (residual of the NMR solvent)"]
    other = ids["DMC-1 (4'-O-methyldavidigenin)"]
    rows = [{"id": product, "amount": 1.0}, {"id": other, "amount": .25}, {"id": methanol, "amount": 3.0}, {"id": "x", "amount": None}]
    amounts = {"names": {product: "DMC-2"},
               "tubes": [{"sample_id": "own", "measured": {"rows": rows}, "reference": {"id": product, "by": "intended product"}}]}
    assert headless.purity(example_store, amounts, "own") == (
        "DMC-2 is the main compound: 80 mol % of the 2 listed compounds the ¹H spectrum measures "
        "(solvents and residues left out; signals no listed compound explains are not counted).")
    amounts["tubes"][0]["reference"]["by"] = "chosen"   # an internal standard set to 1 is not the main compound
    assert headless.purity(example_store, amounts, "own") is None


STRAY = r'''
import json, os, subprocess, sys
from reactionnmr.ui.workbench.runner import reports
out = reports()
print("printed by Python")
os.write(1, b"written to the standard output by compiled code\n\n")
subprocess.run([sys.executable, "-c", "print('printed by a program it started')"])
out.write(json.dumps({"say": "29 of 30 compounds predicted."}) + "\n")
out.write(json.dumps({"done": None}) + "\n")
out.flush()
'''


def test_only_reports_reach_the_window_from_the_analysis_process(tmp_path):
    """The analysis process's standard output is the report stream: whatever else writes there goes to the log."""
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-c", STRAY], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env=dict(os.environ, PYTHONPATH=str(Path(headless.__file__).parents[1])))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['{"say": "29 of 30 compounds predicted."}', '{"done": null}']
    assert all(text in done.stderr for text in ("printed by Python", "by compiled code", "printed by a program it started"))


def test_a_line_that_is_not_a_report_ends_nothing(tmp_path, monkeypatch):
    """An empty or foreign line among the reports (what once ended an analysis with "JSONDecodeError: Expecting value")."""
    import sys
    from reactionnmr.ui.workbench import runner
    lines = ['{"say": "9 of 9 compounds predicted."}', "", "OMP: Info #276", '{"ready": true}', '{"done": null}']
    script = "import sys\n" + "".join(f"sys.stdout.write({line!r} + '\\n')\n" for line in lines)
    jobs, said = [], []
    monkeypatch.setattr(runner, "command", lambda path, stop, job: jobs.append(job) or [sys.executable, "-c", script])
    with Store(tmp_path / "run.rnmr") as store:
        assert runner.analyse(store, None, say=said.append, ready=lambda: said.append("ready for Claude"), claude=True) is None
        assert runner.analyse(store, None, again=True) is None   # reports nobody waits for are passed over
        runner.propose(store)
    assert said == ["9 of 9 compounds predicted.", "ready for Claude"] and jobs == [["claude"], ["again"], ["pool"]]


def test_the_data_first_stage_and_the_end_of_scale_moves_reach_their_callers(tmp_path, monkeypatch):
    """The Analysis starts on the chain's data-first stage: the process's "prepared" and
    "settled" reports reach the callbacks given, in the "early" job, and no caller hears them otherwise."""
    import sys
    from reactionnmr.ui.workbench import runner
    lines = ['{"prepared": {"unsettled": ["e1"]}}', '{"say": "2 of 2 compounds predicted."}', '{"settled": {"moved": []}}',
             '{"ready": true}', '{"done": null}']
    script = "import sys\n" + "".join(f"sys.stdout.write({line!r} + '\\n')\n" for line in lines)
    jobs, heard = [], []
    monkeypatch.setattr(runner, "command", lambda path, stop, job: jobs.append(job) or [sys.executable, "-c", script])
    with Store(tmp_path / "run.rnmr") as store:
        assert runner.analyse(store, None, say=heard.append, prepared=lambda info: heard.append(("prepared", info)),
                              settled=lambda info: heard.append(("settled", info))) is None
        assert runner.analyse(store, None, say=heard.append, claude=True) is None   # passed over without callbacks
    assert jobs == [["early"], ["claude"]]
    assert heard[:3] == [("prepared", {"unsettled": ["e1"]}), "2 of 2 compounds predicted.", ("settled", {"moved": []})]


def test_the_data_first_stage_comes_before_any_comparison_and_changes_no_result(example_store, tmp_path, monkeypatch):
    """The stage moves each scale on its known compounds, fits the medium and saves the signal table before a compound
    is compared; the comparison after it gives the same rows, words and amounts as the chain without it."""
    from reactionnmr import screening_workflow, signal_table
    from reactionnmr.example import unpack_example
    from reactionnmr.screening_workflow import saved_screen

    def rows(store):   # by structure: each store lists its compounds under ids of its own
        from reactionnmr import result_text
        smiles = {item["id"]: item.get("smiles") for item in store.list("candidate")}
        screen = saved_screen(store)
        words = sorted((smiles[row["candidate_id"]], result_text.result(row, None, screen.get("fragments"))[0]) for row in screen["results"])
        amounts = sorted((smiles.get(row["id"]), row.get("amount")) for tube in (store.last("tube-amounts") or {}).get("tubes", [])
                         for row in (tube.get("measured") or {}).get("rows", []))
        return words, amounts

    assert headless.analyse(example_store, AnalysisController(example_store), say=lambda line: None, pool=False) is None
    plain = rows(example_store)
    steps = []
    for module, name in ((screening_workflow, "compute_screen"), (signal_table, "build_table")):
        monkeypatch.setattr(module, name, lambda *arguments, _step=getattr(module, name), _name=name, **options:
                            steps.append(_name) or _step(*arguments, **options))
    def tables(store):   # the signal tables as saved, without when
        return {record["id"]: {key: value for key, value in record.items() if key not in ("created_at", "updated_at")}
                for record in store.list("signal-table")}

    kept = {}
    with Store(unpack_example(tmp_path / "early.rnmr", "tarragon")) as store:
        assert headless.analyse(store, AnalysisController(store), say=lambda line: None, pool=False,
                                prepared=lambda info: steps.append(("prepared", info)) or kept.update(tables(store)),
                                settled=lambda info: steps.append(("settled", info))) is None
        early = rows(store)
        assert kept and kept == tables(store)   # the workspace built at "prepared" reads the table the chain ends with
    told = next(step for step in steps if isinstance(step, tuple) and step[0] == "prepared")
    assert steps.index("build_table") < steps.index(told) < steps.index("compute_screen")
    assert isinstance(told[1]["unsettled"], list) and any(isinstance(step, tuple) and step[0] == "settled" for step in steps)
    assert early == plain and plain[0] and plain[1]


def test_an_experiment_with_only_an_lc_ms_run_is_analyzed_by_mass_and_never_called_found(tmp_path, monkeypatch):
    """An analysis can run on the LC-MS data alone."""
    monkeypatch.setattr(headless, "advise_solvents", lambda *args, **options: pytest.fail("no NMR, no solvent advice"))
    store, controller = lcms_only_store(tmp_path)
    said = []
    try:
        assert headless.analyse(store, controller, say=said.append) is None   # no prediction is set up in the tests: none is needed
        names = {item["id"]: item["name"] for item in store.list("candidate")}
        record = store.get(headless.LCMS_EVIDENCE, controller.analysis["sample_id"])
        words = {names[key]: value["word"] for key, value in record["results"].items()}
        assert words == {"Methyl (E)-cinnamate": "Same mass as Methyl (Z)-cinnamate", "Methyl (Z)-cinnamate": "Same mass as Methyl (E)-cinnamate",
                         "Triphenylphosphine oxide": "Mass seen", "Benzaldehyde": "Mass not seen"}
        assert {value["state"] for value in record["results"].values()} <= {"tentative", "apart", "not_checked"}   # never found
        oxide = next(value for key, value in record["results"].items() if names[key] == "Triphenylphosphine oxide")
        assert oxide["uv"]["share"] == pytest.approx(.3) and "not a mole ratio" in oxide["evidence"][-1]["text"]
        assert "at 3.40 min: [M+H]+ m/z 279.1" in oxide["evidence"][0]["text"] and oxide["reason"].endswith("Analyzed from LC-MS only.")
        assert said[-1].startswith("Analyzed from LC-MS only: no NMR spectrum") and "Mass seen for 3 of 4 listed compounds, 2 sharing" in said[-1]
        assert [row["run"] for row in record["advice"]] == ["¹H NMR, then HSQC or HMBC", "¹H NMR"]
        assert "Methyl (E)-cinnamate, Methyl (Z)-cinnamate have the same mass" in record["advice"][0]["sentence"]
        # With an NMR spectrum added, Analyze takes the full route again (here it stops where prediction is not set up).
        axis = np.linspace(10, 0, 2001)
        controller.add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": np.exp(-((axis - 7.2) / .01) ** 2),
                                   "axes": [{"isotope": "1H", "values": axis, "reference_convention": "TMS"}]})
        assert headless.analyse(store, controller, say=said.append).startswith("Shift prediction is not set up")
    finally:
        store.close()


def test_every_timepoint_with_an_lc_ms_run_and_no_nmr_is_analyzed_from_its_run(tmp_path, example_store):
    """Every timepoint. Alone (no NMR anywhere) and beside a timepoint compared by NMR."""
    from made_up_samples import lc_peak
    from reactionnmr import tubes
    from reactionnmr.models import new_id
    store, controller = lcms_only_store(tmp_path)
    try:
        later = tubes.new_timepoint(controller, "After workup", "after workup")
        store.put("lcms-run", {"id": new_id(), "sample_id": later, "lcms_source": "later run", "lcms_trace": "254 nm",
                               "lcms_peaks": [lc_peak(3.40, 1., 279.09)]})   # only the oxide is left
        said = []
        assert headless.analyse(store, controller, say=said.append) is None
        names = {item["id"]: item["name"] for item in store.list("candidate")}
        words = {names[key]: value["word"] for key, value in store.get(headless.LCMS_EVIDENCE, later)["results"].items()}
        assert words["Triphenylphosphine oxide"] == "Mass seen" and words["Benzaldehyde"] == "Mass not seen"
        assert words["Methyl (E)-cinnamate"] == "Mass not seen"   # its mass is not in the later run
        assert any(line.startswith("After workup: Analyzed from LC-MS only") for line in said)
        assert store.list(headless.LCMS_EVIDENCE, id=controller.analysis["sample_id"])
    finally:
        store.close()
    # Beside a timepoint compared by NMR (the tarragon example, its predictions saved): the run's timepoint by mass.
    controller = AnalysisController(example_store)
    later = tubes.new_timepoint(controller, "Column fraction 4", "after workup")
    example_store.put("lcms-run", {"id": new_id(), "sample_id": later, "lcms_source": "fraction run", "lcms_peaks": [lc_peak(2.1, 1., 273.11)]})
    said = []
    assert headless.analyse(example_store, controller, say=said.append) is None
    assert example_store.list("spectral-screen") and any(line.startswith("Column fraction 4: Analyzed from LC-MS only") for line in said)
    by_mass = example_store.get(headless.LCMS_EVIDENCE, later)["results"]
    product = next(item["id"] for item in example_store.list("candidate") if item["name"].startswith("DMC-2"))
    assert by_mass[product]["word"].startswith("Same mass as DMC-1")


def test_a_timepoint_compared_by_nmr_gets_the_same_lc_ms_evidence_beside_its_verdicts(example_store):
    """One LC-MS step for both routes: with NMR present its words are evidence, not the result, and say no "LC-MS only"."""
    from made_up_samples import lc_peak
    from reactionnmr.providers import load_settings
    controller = AnalysisController(example_store)
    example_store.put("settings", dict(load_settings(example_store), ms_polarity="+", lcms_trace="254 nm", lcms_source="run",
                                       lcms_peaks=[lc_peak(2.10, .8, 273.11)]))
    said = []
    assert headless.analyse(example_store, controller, say=said.append) is None
    record = example_store.get(headless.LCMS_EVIDENCE, controller.analysis["sample_id"])
    assert record["alone"] is False and record["advice"] == [] and not any("LC-MS only" in line for line in said)
    product = next(item["id"] for item in example_store.list("candidate") if item["name"].startswith("DMC-2"))
    assert record["results"][product]["word"].startswith("Same mass as DMC-1")
    assert "LC-MS only" not in record["results"][product]["reason"]


def test_a_compound_is_given_one_peak_with_its_fragments_as_clues_and_its_weaker_peak_left_open(tmp_path):
    """The rule: a structure that is clearly, or even probably, one peak is not given a second;
    fragments are clues even when small."""
    from reactionnmr.providers import load_settings

    def peak(minutes, *ions):
        return {"retention_time_min": minutes, "area_fraction": .5, "zone": None, "uv": None, "spectra": {},
                "ions": [{"mz": mz, "height": height, "polarity": "+"} for mz, height in ions],
                "all_ions": [[mz, height, None, "+"] for mz, height in ions]}
    with Store(tmp_path / "one-peak.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure("CC(C)(C)OC(=O)NCc1ccccc1", "Boc benzylamine")   # [M+H]+ 208.13, [M+H-C4H8]+ 152.07
        store.put("settings", dict(load_settings(store), ms_polarity="+", lcms_source="run",
                                   lcms_peaks=[peak(2.0, (208.13, 1e6), (152.07, 2e4)), peak(3.0, (208.13, 1e5))]))
        assert headless.analyse(store, controller, say=lambda line: None) is None
        (result,) = store.get(headless.LCMS_EVIDENCE, controller.analysis["sample_id"])["results"].values()
        lines = [item["text"] for item in result["evidence"]]
        assert result["word"] == "Mass seen" and lines[0].startswith("Its mass is seen at 2.00 min: [M+H]+ m/z 208.1")
        assert "Fragments seen there: 152.1 ([M+H-C4H8]+)." in lines[0]
        assert lines[1] == "Its mass is also at 3.00 min, weaker: left open (an isomer, or another compound of this mass)."


def test_a_compound_seen_only_as_a_groups_fragment_is_a_mass_seen_as_a_fragment(tmp_path):
    """Possibly from fragment: a Boc compound seen only as [M+H-C4H8]+ at S/N 25 or more has its
    mass seen, as a fragment; at S/N 10 it is a clue only."""
    from reactionnmr.providers import load_settings

    def peak(snr):
        return {"retention_time_min": 2.0, "ion_time_min": 2.0, "area_fraction": None, "zone": None, "uv": None, "spectra": {},
                "ions": [{"mz": 152.07, "height": 3e4, "signal": "MS +", "polarity": "+", "snr": snr}],
                "all_ions": [[152.07, 3e4, "MS +", "+"]], "all_snr": [snr]}
    for snr, word, state in ((30., "Mass seen as a fragment", "tentative"), (10., "Mass not seen", "not_checked")):
        with Store(tmp_path / f"fragment-{snr:.0f}.rnmr") as store:
            controller = AnalysisController(store)
            controller.add_structure("CC(C)(C)OC(=O)NCc1ccccc1", "Boc benzylamine")   # [M+H]+ 208.13, [M+H-C4H8]+ 152.07
            store.put("settings", dict(load_settings(store), ms_polarity="+", lcms_source="run", lcms_peaks=[peak(snr)]))
            assert headless.analyse(store, controller, say=lambda line: None) is None
            (result,) = store.get(headless.LCMS_EVIDENCE, controller.analysis["sample_id"])["results"].values()
            assert (result["word"], result["state"]) == (word, state)   # tentative: Possibly
            if snr == 30.:
                assert result["evidence"][0]["text"].startswith(
                    "Its mass is seen at 2.00 min: as the fragment [M+H-C4H8]+ m/z 152.1 at S/N 30, no parent ion at S/N 25")


def test_a_big_new_peak_with_the_wrong_mass_is_not_the_product_and_is_shown_as_open(tmp_path):
    """An obvious new peak of the reaction is not assigned as the product for being new."""
    from made_up_samples import lc_peak
    from reactionnmr import tubes
    from reactionnmr.models import new_id
    from reactionnmr.providers import load_settings
    with Store(tmp_path / "new-peak.rnmr") as store:
        controller = AnalysisController(store)
        store.put("reaction", {"id": "r", "reactants": ["O=Cc1ccccc1"], "reagents": [], "products": ["COC(=O)/C=C/c1ccccc1"]})
        controller.add_structure("O=Cc1ccccc1", "Benzaldehyde")
        controller.add_structure("COC(=O)/C=C/c1ccccc1", "Methyl (E)-cinnamate")
        start = tubes.new_timepoint(controller, "Starting material", "starting material")
        store.put("lcms-run", {"id": new_id(), "sample_id": start, "lcms_source": "start", "lcms_peaks": [lc_peak(1.0, 1., 107.05)]})
        store.put("settings", dict(load_settings(store), ms_polarity="+", lcms_trace="254 nm", lcms_source="crude",
                                   lcms_peaks=[lc_peak(1.0, .1, 107.05), lc_peak(3.0, .9, 250.1)]))   # big, new, wrong mass
        said = []
        assert headless.analyse(store, controller, say=said.append) is None
        record = store.get(headless.LCMS_EVIDENCE, controller.analysis["sample_id"])
        words = {item["name"]: record["results"][item["id"]]["word"] for item in store.list("candidate") if item["id"] in record["results"]}
        assert words["Methyl (E)-cinnamate"] == "Mass not seen" and words["Benzaldehyde"] == "Mass seen"
        assert record["open_peaks"] == [{"time_min": 3.0, "mz": [250.1], "uv_share": .9, "new": True, "main_ion": None}]
        assert any("New peak, not assigned: 3.00 min, m/z 250.1, 90% of the UV area." in line for line in said)


def test_a_run_says_whose_sample_it_is_and_when_it_was_injected():
    from reactionnmr.lcms import run_identity
    facts = {"sample": "XY-1-10wash", "date": "2026-10-27T11:52:07.7781667-04:00", "injection_volume": "2 µL",
             "method": "New 6min standard.amx"}
    assert run_identity({"lcms_run": {"facts": facts}}) == {"sample": "XY-1-10wash", "injected_at": "2026-10-27T15:52:07+00:00",
                                                           "injection_volume": "2 µL", "method": "New 6min standard.amx"}
    assert run_identity({"metadata": {}})["sample"] is None and run_identity({"run": {"facts": facts}})["injected_at"]


def test_another_samples_run_is_named_as_such_and_the_samples_own_run_is_its_own(tmp_path):
    """A fraction carried the wash's run; another fraction the mixture's (a prefix of its name is not it)."""
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.headless import _sample_key, run_owner
    from reactionnmr.store import Store
    assert _sample_key("XY-2-5B-C13") == _sample_key("XY-2-5B") == "xy25b" and _sample_key("XY-1-12P1") != _sample_key("XY-1-12")
    with Store(tmp_path / "x.rnmr") as store:
        own = AnalysisController(store).analysis["sample_id"]
        store.put("experiment", {"id": "e1", "sample_id": own, "role": "target", "kind": "13C", "source_name": "XY-1-10P1-C13/1"})
        store.put("lcms-run", {"sample_id": own, "lcms_peaks": [{"retention_time_min": 1.}], "observed_mz": [200.],
                               "lcms_run": {"facts": {"sample": "XY-1-10wash", "date": "2026-10-27T11:52:07-04:00"}}})
        owner = run_owner(store, own)
        assert owner["own"] is False and owner["why"] == (
            "The LC-MS run is of the sample XY-1-10wash, injected 2026-10-27, not of this timepoint's NMR sample "
            "(XY-1-10P1-C13): its ions are shown as clues and lift no verdict.")
        store.put("experiment", {"id": "e1", "sample_id": own, "role": "target", "kind": "19F", "source_name": "XY-1-10wash-F19/1"})
        assert run_owner(store, own)["own"] is True                   # the wash's own 19F spectrum: the run is its own


def test_a_pure_sample_keeps_the_conditions_products_and_a_form_follows_its_parent():
    from reactionnmr.headless import for_sample
    items = [{"smiles": "CCO", "role": "Possible product of the conditions", "suggested": True},
             {"smiles": "CC(=O)O", "role": "Co-product of a step", "suggested": True},
             {"smiles": "CC=O", "role": "Possible oxidation product", "suggested": True},
             {"smiles": "CC[O-]", "role": "Other form of a drawn compound", "form_of": "CCO", "suggested": True},
             {"smiles": "CC([O-])=O", "role": "Other form of a drawn compound", "form_of": "CC=O", "suggested": True}]
    kept = {item["smiles"]: item["suggested"] for item in for_sample({"candidates": items}, "pure")["candidates"]}
    assert kept == {"CCO": True, "CC(=O)O": True, "CC=O": False, "CC[O-]": True, "CC([O-])=O": False}


def test_an_open_mass_is_said_in_words_in_the_table_and_a_composition_as_a_chemist_says_it():
    from reactionnmr import candidate_pool, headless, lc_table
    alcohol = {"name": "the alcohol", "smiles": "CCO", "count": 2, "of": None}
    assert candidate_pool.in_words({"parts": [alcohol], "changes": {"H": -2, "O": 0, "CH2": 0}}) == "two units of the alcohol less 2 H"
    assert candidate_pool.in_words({"parts": [dict(alcohol, count=1), {"name": "styrene", "count": 3}],
                                    "changes": {"H": 2, "O": 1, "CH2": 1}}) == (
        "the alcohol and three units of styrene and an oxygen more and a CH2 more and 2 H more")
    made = {"words": "two units of the alcohol less 2 H", "formula": "C4H10O2", "reached": 0}
    none = headless.open_mass_text({"compositions": [made], "searched": True})
    assert none == "fits two units of the alcohol less 2 H (C4H10O2); no structure reached by the app's steps"
    assert headless.open_mass_text({"compositions": [made, made, dict(made, reached=2)], "searched": True}) == (
        "fits two units of the alcohol less 2 H (C4H10O2), or 2 other sums; 2 structures reached by the app's steps and listed")
    # the LC-MS table's Structure column and the sentence behind it
    row = {"lc": {"retention_time_min": 3.74}, "zone": None, "peak": None}
    peak = {"time_min": 3.74, "mz": [441.2, 463.2], "uv_share": .31, "new": True, "main_ion": None, "fits": none}
    words, sentence = lc_table.open_text(row, {3.74: peak}, {}, [])
    assert words == "New peak, not assigned: " + none
    assert sentence == ("New peak, not assigned: 3.74 min, m/z 441.2, 463.2, 31% of the UV area. No listed structure's mass explains "
                        f"its ions. Its mass {none}.")
    assert lc_table.open_text(row, {3.74: dict(peak, fits="")}, {}, [])[0] == "New peak, not assigned"   # nothing kept of its mass
    isomers = [{"name": "C24H28N2O6 (by mechanism)"}] * 5
    assert lc_table.more_text(isomers) == ": 5 isomers listed, which the mass cannot tell apart"
    assert lc_table.more_text(isomers[:1]) == "" and lc_table.more_text([{"name": "A"}, {"name": "B"}, {"name": "B"}]) == "; and 2 more"


def test_a_found_compound_is_a_unit_of_the_flask_and_the_internal_standard_is_not(tmp_path):
    from reactionnmr import candidate_pool
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    with Store(tmp_path / "flask.rnmr") as store:
        controller = AnalysisController(store)
        for smiles, name in (("C=Cc1ccccc1", "styrene"), ("Cc1cc(C)cc(C)c1", "mesitylene"), ("O=Cc1ccccc1", "the aldehyde")):
            controller.add_structure(smiles, name)
        store.put("reaction", {"reactants": ["C=Cc1ccccc1"], "reagents": [], "products": []})
        made = candidate_pool.flask(store, ["O=Cc1ccccc1", "CC1=CC(C)=CC(C)=C1", None], named=True)   # mesitylene: on the app's list of standards
        assert made["found"] == ["O=Cc1ccccc1"] and made["reactants"] == ["C=Cc1ccccc1"]
        assert made["names"]["O=Cc1ccccc1"] == "the aldehyde" and "names" not in candidate_pool.flask(store)
        assert [unit[0] for unit in candidate_pool._units(made)] == ["styrene", "the aldehyde"]


def test_the_second_pass_lists_structures_by_mechanism_for_open_masses_and_says_when_its_cap_binds(tmp_path, monkeypatch):
    """Stand-ins for the mechanism search: each open LC-MS mass is written as the flask's units and each
    composition's structures are listed with their steps; at most SECOND_PASS_MOST, and the cap is said."""
    from reactionnmr import candidate_pool, headless
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    asked = []
    from reactionnmr import batch, lcms
    monkeypatch.setattr(batch, "_saved_run", lambda store: {"made up": True})
    real = {"listed": True, "background": False, "contaminant": None, "uv": None}
    monkeypatch.setattr(lcms, "components", lambda run: [
        dict(real, neutral_mass=208.1, mass_from=[{"snr": 80.}], uv={"share": .2}, retention_time_min=3.74),
        dict(real, neutral_mass=294.2, mass_from=[{"snr": 40.}], retention_time_min=4.10),
        dict(real, neutral_mass=250.2, mass_from=[{"snr": 30.}], retention_time_min=4.60),   # after the cap: not searched
        dict(real, neutral_mass=512.3, mass_from=[{"snr": 26.}], retention_time_min=5.20),   # no sum of the flask's compounds
        dict(real, neutral_mass=104.1, mass_from=[{"snr": 300.}]),                    # styrene's own mass: explained
        dict(real, neutral_mass=150.0, mass_from=[{"snr": 12.}]),                     # under the S/N floor
        dict(real, neutral_mass=170.0, mass_from=[{"snr": 90.}], background=True)])
    monkeypatch.setattr(candidate_pool, "compositions", lambda mass, flask, tolerance=.3: asked.append(round(mass, 2)) or [
        {"text": f"composition of {mass:.1f}", "formula": "C16H16", "changes": {"H": -2, "O": 0, "CH2": 0},
         "parts": [{"name": "styrene", "smiles": "C=Cc1ccccc1", "count": 2, "of": None}]}] if mass < 300 else [])
    from reactionnmr import fragments
    pieces = [{"id": "F1", "text": "n-propyl on a hydrogen-free carbon", "smarts": "[CH3][CH2][CH2]", "per_standard": None, "signals": []},
              {"id": "S0", "text": "2 groups too crowded to read", "smarts": None, "per_standard": None, "signals": []}]
    monkeypatch.setattr(fragments, "open_fragments", lambda store, sample_id=None, screen=None: pieces)
    handed = []
    monkeypatch.setattr(candidate_pool, "explain", lambda composition, flask, fragments=(): handed.append(list(fragments)) or [
        {"smiles": "C" * n + ("O" if "208" in composition["text"] else "N"), "origin": "by mechanism",
         "steps": [f"step for {composition['text']}"]} for n in range(1, 16)])   # 15 per mass, 30 in all
    said = []
    with Store(tmp_path / "second.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure("C=Cc1ccccc1", "styrene")
        store.put("reaction", {"reactants": ["C=Cc1ccccc1"], "reagents": [], "products": []})
        listed = headless.second_pass(store, controller, {"id": "screen"}, said.append)
        assert len(listed) == headless.SECOND_PASS_MOST and {item["origin"] for item in listed} == {"by mechanism"}
        assert listed[0]["steps"] == ["step for composition of 208.1"]
        assert listed[0]["source"].startswith("by mechanism for M 208.1")
        # what each open mass came to is kept for the LC-MS table and the flask's Open list, in words
        sample = store.list("analysis")[-1]["sample_id"]
        kept, = store.list(headless.OPEN_MASSES, id=sample)
        assert [(item["mass"], item["minutes"], item["searched"], [made["reached"] for made in item["compositions"]]) for item in kept["masses"]] == [
            (208.1, 3.74, True, [15]), (294.2, 4.10, True, [5]), (250.2, 4.60, False, [0]), (512.3, 5.20, False, [])]
        assert headless.open_mass_words(store, sample, minutes=3.76) == (
            "fits two units of styrene less 2 H (C16H16); 15 structures reached by the app's steps and listed")
        assert headless.open_mass_words(store, sample, mass=250.3) == (
            "fits two units of styrene less 2 H (C16H16); not searched for structures, as the second pass had reached its limit")
        assert headless.open_mass_words(store, sample, minutes=5.2) == "no sum of the flask's compounds gives this mass"
        assert headless.open_mass_words(store, sample, minutes=9.) == "" and headless.open_mass_words(store, "another", mass=208.1) == ""
    assert asked == [208.1, 294.2, 250.2]   # real, open, above the floor, not background, the UV peak's first (the stand-in has no sum for 512.3)
    assert handed[0] == ["[CH3][CH2][CH2]"]   # the fragments a SMARTS names go to the search
    with Store(tmp_path / "second.rnmr") as store:
        headless.keep_fragments(store, {"id": "screen"}, said.append)
        kept = sorted(store.list(headless.FRAGMENT), key=lambda record: record["fragment_id"])
        assert [(record["fragment_id"], record["text"]) for record in kept] == [
            ("F1", "n-propyl on a hydrogen-free carbon"), ("S0", "2 groups too crowded to read")]
    assert said[-1].startswith("20 structures proposed by mechanism") and "stopped at its limit of 20 structures" in said[-1]


def test_uv_amounts_go_into_the_amount_rows_and_a_uv_only_compound_gets_a_row(tmp_path, monkeypatch):
    """A stand-in for lcms.uv_amounts: it is asked with each listed compound's retention time (the UV peak
    its mass stands on; the standard's is not needed, its area cancelling in one run); its answer goes into the rows, a
    UV-only compound gets a row of its own."""
    from reactionnmr import batch, headless, lcms
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    asked = {}
    monkeypatch.setattr(batch, "_saved_run", lambda store: {"array": "made up"})
    monkeypatch.setattr(lcms, "uv_amounts", lambda run, nmr: asked.update(nmr=nmr) or {
        key: {"per_standard": None if value["per_standard"] is not None else .09, "calibrant": "the product", "wavelength": 254,
              "note": ""} for key, value in nmr.items()}, raising=False)
    said = []
    with Store(tmp_path / "uv.rnmr") as store:
        controller = AnalysisController(store)
        own = controller.analysis["sample_id"]
        standard, product, dimer = (controller.add_structure(smiles, name)["id"] for smiles, name in
                                    (("Cc1cc(C)cc(C)c1", "mesitylene"), ("CC(=O)c1ccccc1", "product"), ("c1ccc(cc1)C1CCC1c1ccccc1", "dimer")))
        amounts = {"id": "made-up", "tubes": [{"sample_id": own, "measured": {"standard": standard, "rows": [
            {"id": standard, "amount": 1.}, {"id": product, "amount": .4}]}}]}
        cleaved = controller.add_structure("O=Cc1ccc(C#N)cc1", "cleavage product")["id"]   # its mass on the product's UV peak
        store.put(headless.LCMS_EVIDENCE, {"id": own, "results": {cleaved: {"uv": {"time_min": 3.11}}, standard: {"uv": {"time_min": 4.46}}, product: {"uv": {"time_min": 3.1}},
                                                                   dimer: {"uv": {"time_min": 4.9}}}})
        headless.uv_rows(store, amounts, {}, said.append)
        rows = {row["id"]: row for row in amounts["tubes"][0]["measured"]["rows"]}
        assert standard not in asked["nmr"] and asked["nmr"][product]["per_standard"] == .4 and asked["nmr"][dimer]["per_standard"] is None
        assert cleaved not in asked["nmr"]   # no UV peak of its own: the product's peak is the calibrant's
        assert rows[product]["uv"]["calibrant"] == "the product" and rows[dimer]["amount"] is None and rows[dimer]["uv"]["per_standard"] == .09
        store.put(headless.LCMS_EVIDENCE, {"id": own, "results": {product: {"uv": {"time_min": 3.1}}}})
        headless.uv_rows(store, {"id": "again", "tubes": [{"sample_id": own, "measured": {"standard": standard, "rows": [
            {"id": product, "amount": .4}]}}]}, {}, said.append)
        assert list(asked["nmr"]) == [product]
    assert said == []


def test_a_mass_whose_parent_ion_is_the_runs_background_is_said_so_not_unseen(tmp_path, monkeypatch):
    """DIPEA's [M+H]+ 130 stands all along the run: the LC-MS tab folds it into the background, so its word says the
    mass is in the background only, not that it was not seen."""
    from reactionnmr import headless, lcms
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    monkeypatch.setattr(lcms, "_background", lambda peaks, others, detectors=(): ({(130, "+")}, set()))
    monkeypatch.setattr(lcms, "combine", lambda candidates, *args, **options: {"tiers": {item[0]: {"seen": []} for item in candidates},
                                                                             "unassigned": [], "repeated": []})
    with Store(tmp_path / "bg.rnmr") as store:
        controller = AnalysisController(store)
        base = controller.add_structure("CCN(C(C)C)C(C)C", "DIPEA")["id"]
        other = controller.add_structure("CC(=O)c1ccccc1", "acetophenone")["id"]
        peaks = [{"retention_time_min": 2.07, "ions": [{"mz": 130.16, "snr": 40., "polarity": "+"}]}]   # its own major peaks
        out = headless.analyse_lcms(store, controller.analysis["sample_id"], {"lcms_peaks": peaks}, alone=False)
        results = out.get("results", out)
        assert results[base]["word"] == "Mass in the background only" and "m/z 130" in results[base]["reason"]
        assert results[other]["word"] == "Mass not seen"
        # an ion of that nominal mass at the background's level only: a compound that gives no ion is not said to be buried
        weak = [{"retention_time_min": 2.07, "ions": [{"mz": 130.16, "snr": 8., "polarity": "+"}]}]
        out = headless.analyse_lcms(store, controller.analysis["sample_id"], {"lcms_peaks": weak}, alone=False)
        assert out.get("results", out)[base]["word"] == "Mass not seen"


def test_the_analysis_is_up_to_date_until_a_compound_is_listed_and_an_empty_experiment_waits(tmp_path):
    """What the analysis that runs by itself asks first, in a process of its own: an analyzed example is up to date, a
    compound listed since makes it out of date, and an experiment with no NMR spectrum has nothing to analyze."""
    from reactionnmr.example import unpack_example
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        assert headless.up_to_date(store)
        AnalysisController(store).add_structure("CCCCCCO", name="hexanol")
        assert not headless.up_to_date(store)
    with Store(tmp_path / "empty.rnmr") as store:
        AnalysisController(store).add_structure("CCO", name="ethanol")
        assert headless.up_to_date(store)


def test_rows_the_analysis_listed_after_its_comparison_leave_it_up_to_date_and_an_edit_does_not(tmp_path):
    """On a 2D crude the analysis listed TMS (``list_background``) after its last comparison, so the experiment read
    out of date the moment the analysis ended and every click analyzed it again. Such a row is the analysis's own
    output; a compound the chemist adds or takes out still makes the experiment out of date."""
    from reactionnmr.common_impurities import BACKGROUND_SOURCE
    from reactionnmr.example import unpack_example
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        controller = AnalysisController(store)
        controller.add_structure("C[Si](C)(C)C", "Tetramethylsilane (TMS)", source=BACKGROUND_SOURCE + "tms")
        assert headless.up_to_date(store)
        listed = next(candidate for candidate in store.list("candidate") if not str(candidate.get("source") or "").startswith(BACKGROUND_SOURCE))
        with controller.lock, store.transaction():
            store.put("candidate", dict(listed, included=False))
        assert not headless.up_to_date(store)
        with controller.lock, store.transaction():
            store.put("candidate", listed)
        assert headless.up_to_date(store)
        controller.add_structure("CCCCCCO", name="hexanol")
        assert not headless.up_to_date(store)
