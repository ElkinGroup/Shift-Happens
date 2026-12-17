"""Prediction workers, jobs, caching, files, storage, export and import: one test per fault found in the audit."""
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reactionnmr import sharing, tubes, workspace
from reactionnmr.analysis import AnalysisController
from reactionnmr.jobs import JobCoordinator
from reactionnmr.models import input_hash
from reactionnmr.processed_spectra import current_processing, effective_experiment, ensure_processing
from reactionnmr.providers import ProviderWorkflow
from reactionnmr.store import Store


@pytest.fixture
def read_from_disk(tmp_path):
    """An experiment whose 1D 1H spectrum and COSY were read from absolute paths on this computer, both processed."""
    with Store(tmp_path / "made" / "Run.rnmr") as store:
        controller = AnalysisController(store)
        x = np.linspace(10, 0, 24001)
        y = .06 + .002 * (x - 4) ** 2 + 3 * np.exp(-((x - 7.285) / .003) ** 2)   # a curved baseline, CHCl3 0.025 ppm high
        run = tmp_path / "Data" / "Run 7"
        proton = controller.add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": y,
                                            "source_path": str(run / "1" / "pdata" / "1"),
                                            "axes": [{"isotope": "1H", "values": x, "frequency_mhz": 600}]})
        cosy = controller.add_experiment({"kind": "COSY", "name": "COSY", "solvent": "CDCl3", "data": np.zeros((64, 64)),
                                          "source_path": str(run / "2" / "pdata" / "1"),
                                          "axes": [{"isotope": "1H", "values": np.linspace(10, 0, 64), "reference_convention": "TMS"}] * 2})
        processed = {spectrum["id"]: ensure_processing(store, spectrum["id"]) for spectrum in (proton, cosy)}
        assert processed[proton["id"]]["alignment_ppm"] == pytest.approx(-.025, abs=.002)
        yield store, proton, cosy, processed


def test_an_imported_experiment_finds_the_processing_of_its_spectra(read_from_disk, tmp_path):
    store, proton, cosy, processed = read_from_disk
    exported = sharing.export_experiment(store, tmp_path / "out" / "Run.shexp")
    sharing.import_experiment(exported, tmp_path / "elsewhere" / "Run.rnmr")
    with Store(tmp_path / "elsewhere" / "Run.rnmr") as imported:
        assert imported.get("experiment", proton["id"])["source_path"] != proton["source_path"]   # the export rewrote it
        for spectrum in (proton, cosy):   # found as saved: the baseline and the referencing stand, nothing is made anew
            assert current_processing(imported, spectrum["id"]) == processed[spectrum["id"]]
            assert len(imported.list("spectrum-processing", experiment_id=spectrum["id"])) == 1
        used = effective_experiment(imported, imported.get("experiment", proton["id"]))
        assert (used["data_hash"], used["axes"][0]["values_hash"]) == (
            processed[proton["id"]]["data_hash"], processed[proton["id"]]["axis_hash"])


def test_a_processing_saved_under_another_key_is_found_by_what_it_was_made_from(read_from_disk):
    """As in a file whose saved key was made from the spectrum's path on another computer: the key cannot be made again."""
    store, proton, _cosy, processed = read_from_disk
    saved = processed[proton["id"]]
    store.delete("spectrum-processing", saved["id"])
    store.put("spectrum-processing", dict(saved, id="processing-" + "0" * 64, input_hash="0" * 64))
    assert current_processing(store, proton["id"])["id"] == "processing-" + "0" * 64
    assert ensure_processing(store, proton["id"])["id"] == "processing-" + "0" * 64
    other = dict(saved, id="processing-" + "1" * 64, source_data_hash="1" * 64)   # of other arrays: not this spectrum's
    store.delete("spectrum-processing", "processing-" + "0" * 64)
    store.put("spectrum-processing", other)
    assert current_processing(store, proton["id"]) is None


class _Model:
    """Stands in for one predictor behind the combined route: a structure it takes gets one 1H shift."""
    refuses = None    # a sentence: the predictor does not take the structure, said when the request is prepared
    waits = None      # an event its run waits for

    def __init__(self, config=None):
        self.config = dict(config or {})

    def prepare(self, molecule, solvent):
        if self.refuses:
            raise RuntimeError(self.refuses)
        request = {"identity_key": molecule["identity_key"], "solvent": solvent}
        return request, molecule["atom_ids"], input_hash(request)

    def validate_assets(self, cancelled):
        pass

    def validate_result(self, result, request, expected):
        return result

    def run(self, request, expected, directory, cancelled, progress=None):
        if self.waits:
            assert self.waits.wait(10)
        if self.fails:   # sentences for its next runs to fail with, as a worker that timed out or stopped does
            raise RuntimeError(self.fails.pop(0))
        return {"provider": self.name, "identity_key": request["identity_key"],
                "resonances": {"1H": [{"atom_ids": expected[:1], "shift_ppm": 7.26, "uncertainty_ppm": .1}]}}


@pytest.fixture
def predictors(monkeypatch):
    """The predictors behind the combined route, each replaced by a stand-in class a test sets up by its name."""
    from reactionnmr.adapters import combined
    made = {name: type(name, (_Model,), {"name": name, "fails": []}) for name in combined.SPECS}
    monkeypatch.setattr(combined, "_module", lambda provider: SimpleNamespace(**{combined.SPECS[provider][1]: made[provider]}))
    return made


def _predict(store, controller, compound):
    """Ask for a compound's prediction as an analysis does and wait for the job's end; the job as it ended."""
    coordinator = JobCoordinator(store)
    job = ProviderWorkflow(controller, coordinator).combined_predict(compound["id"], solvent="CDCl3")
    coordinator.shutdown(wait=True)
    return store.get("job", job["id"])


def test_a_prediction_job_left_by_a_program_that_ended_is_asked_for_again(tmp_path, predictors):
    with Store(tmp_path / "Run.rnmr") as store:
        controller = AnalysisController(store)
        compound = controller.add_structure("CCOC(=O)c1ccccc1", name="ethyl benzoate")
        left = _predict(store, controller, compound)
        for record in store.list("prediction"):   # as the program ended while the job ran: no answer, no thread on it
            store.delete("prediction", record["id"])
        store.put("job", dict(left, state="running", stage="Waiting for the local inference worker", result=None))
        again = _predict(store, controller, compound)
        assert again["id"] != left["id"] and again["state"] == "completed"
        assert [record["candidate_id"] for record in store.list("prediction", status="completed")] == [compound["id"]]
        set_aside = store.get("job", left["id"])
        assert (set_aside["state"], set_aside["superseded_by"]) == ("deferred", again["id"])


def test_a_prediction_job_in_hand_is_not_asked_for_twice(tmp_path, predictors):
    with Store(tmp_path / "Run.rnmr") as store:
        controller = AnalysisController(store)
        compound = controller.add_structure("CCOC(=O)c1ccccc1", name="ethyl benzoate")
        coordinator = JobCoordinator(store)
        workflow = ProviderWorkflow(controller, coordinator)
        predictors["CSP5"].waits = threading.Event()
        first = workflow.combined_predict(compound["id"], solvent="CDCl3")
        second = workflow.combined_predict(compound["id"], solvent="CDCl3")
        predictors["CSP5"].waits.set()
        coordinator.shutdown(wait=True)
        assert second["id"] == first["id"] and [job["state"] for job in store.list("job")] == ["completed"]


def test_reference_values_kept_because_the_main_model_failed_once_are_not_the_compound_s_for_good(tmp_path, predictors):
    with Store(tmp_path / "Run.rnmr") as store:
        controller = AnalysisController(store)
        compound = controller.add_structure("CCOC(=O)c1ccccc1", name="ethyl benzoate")

        def latest():
            record = store.list("prediction", candidate_id=compound["id"], status="completed")[-1]
            return record["provider"], record["bundle"]["combined_prediction"]["fallback_used"]

        predictors["CSP5"].fails.append("The prediction took longer than its time limit and was stopped. (timeout)")
        assert _predict(store, controller, compound)["state"] == "completed" and latest() == ("nmrshiftdb2", True)
        again = _predict(store, controller, compound)   # the model answers this time
        assert again["result"]["cache_hit"] is False and latest() == ("CSP5", False)
        assert _predict(store, controller, compound)["result"]["cache_hit"] is True and latest() == ("CSP5", False)


def test_reference_values_of_a_structure_the_main_model_refuses_are_kept(tmp_path, predictors):
    with Store(tmp_path / "Run.rnmr") as store:
        controller = AnalysisController(store)
        compound = controller.add_structure("CCOC(=O)c1ccccc1", name="ethyl benzoate")
        predictors["CSP5"].refuses = "CSP5 predicts one connected species at a time; draw an ion without its counter-ion."
        assert _predict(store, controller, compound)["result"]["cache_hit"] is False
        assert _predict(store, controller, compound)["result"]["cache_hit"] is True
        assert [record["provider"] for record in store.list("prediction", status="completed")] == ["nmrshiftdb2"]


def test_an_analysis_whose_compounds_the_predictors_refuse_says_why_and_goes_on_with_the_measured_data(tmp_path, predictors, monkeypatch):
    from reactionnmr import headless
    from reactionnmr.adapters import combined
    monkeypatch.setattr(combined, "combined_runtime_status", lambda settings=None: {"available": True, "reason": ""})
    predictors["CSP5"].refuses = "CSP5 has no trained element token for: Pd"
    predictors["nmrshiftdb2"].refuses = "No matching local reference environments for this structure."
    with Store(tmp_path / "Run.rnmr") as store:
        controller = AnalysisController(store)
        controller.add_structure("Cl[Pd]Cl", "Palladium chloride")
        axis = np.linspace(10, 0, 20001)
        controller.add_experiment({"kind": "1H", "name": "Crude", "solvent": "CDCl3", "data": np.exp(-((axis - 7.26) / .003) ** 2),
                                   "axes": [{"isotope": "1H", "values": axis, "frequency_mhz": 400, "reference_convention": "TMS"}]})
        said = []
        assert headless.analyse(store, controller, say=said.append) is None
        assert any("no trained element token for: Pd" in line and "continuing with measured" in line for line in said)
        assert len(store.list("spectral-screen")) == 1

        # a failure that is not the structure's stops the analysis, with its reason
        predictors["CSP5"].refuses = None
        predictors["CSP5"].fails.append("The prediction program stopped before it answered. Try again. (runtime_failed)")
        problem = headless.analyse(store, controller, say=said.append)
        assert problem.startswith("No compound could be predicted. ") and "stopped before it answered" in problem


def test_a_stored_bulk_answer_is_of_the_app_and_the_rdkit_build_that_made_it(monkeypatch):
    from reactionnmr.adapters import csp5
    config = {"model_sha256": {"CSP5q-1H": "1" * 64}, "seed": 2026, "num_conformers": 1, "max_iterations": 200}
    key = csp5._many_disk_key(config, None, "CCO")
    app, rdkit = csp5._build()
    assert rdkit and key == csp5._many_disk_key(dict(config), None, "CCO")
    for other in ((app + ".1", rdkit), (app, rdkit + ".1")):   # an update of the app, another RDKit
        monkeypatch.setattr(csp5, "_build", lambda other=other: other, raising=False)
        assert csp5._many_disk_key(config, None, "CCO") != key


@pytest.mark.parametrize("conditions,volume", [
    ("0.40 mL DMA, blue LED", .4), ("0,40 mL DMA, blue LED", .4), ("DMA (0.4 mL), 40 W blue LED", .4),
    ("K2CO3 (2 equiv),0.4 mL DMA", .4), ("TEA, 2 mL DMA; rt", 2.), ("DMA, 0.4 mL", None), ("blue LED, rt", None)])
def test_a_decimal_comma_in_the_conditions_is_not_the_end_of_an_item(conditions, volume):
    """ "0,40 mL DMA" was read as 40 mL, and the standard's amount came out 100 times too large."""
    assert tubes._volume(conditions, tubes.SOLVENT_VOLUMES["CC(=O)N(C)C"][0]) == volume


@pytest.mark.parametrize("conditions,metal", [
    ("blue LED 40 W, rt, 16 h", False), ("450 nm (34 W), DMA", False), ("dried over MgSO4", False), ("PEG, Mn 5000", False),
    ("TFA, DCM, rt", False), ("W(CO)6, 80 C", True), ("Na2WO4, H2O2", True), ("Mn(OAc)3, AcOH", True), ("Mn2(CO)10, hv", True),
    ("Mg turnings, THF", True), ("NiCl2 glyme (5 mol%), 34 W blue LED", True)])
def test_a_lamp_s_watts_a_polymer_s_molar_mass_and_a_drying_agent_are_not_a_metal_in_the_flask(conditions, metal):
    assert workspace._has_metal(None, {"reaction": {"conditions": conditions}, "listed": []}) is metal


def test_an_archive_unpacked_and_never_read_goes_when_the_program_ends(tmp_path):
    """The program ends with ``os._exit`` (work on a background thread must not keep it alive), which runs no exit
    handler: the unpacked copy of an archive staged on the start screen stayed in the temporary folder."""
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("sample/1/fid", b"0000")
    script = tmp_path / "run.py"
    script.write_text("import runpy, sys\nfrom pathlib import Path\nfrom reactionnmr import app\n"
                      "from reactionnmr.adapters import archives\n\n\n"
                      "def main():\n    print(archives.unpack(Path(sys.argv[1])), flush=True)\n    return 0\n\n\n"
                      "app.main = main\nrunpy.run_module('reactionnmr', run_name='__main__')\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(archive)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    made = next(folder for folder in Path(done.stdout.strip().splitlines()[-1]).parents if folder.name.startswith("shift-happens-"))
    assert not made.exists()
