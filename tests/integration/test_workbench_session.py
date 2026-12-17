"""The session object every workbench widget talks to: reads on the shipped example, selections, imports, structures."""
import json
import threading
import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from reactionnmr.ui.workbench.session import LCMS_ID, ORIGINS, Session, _drawn_lead, _shown_molblock


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def example(app, tmp_path):
    """The tarragon example: one timepoint with ¹H, HSQC and HMBC, two isomers compared by the app alone."""
    from reactionnmr.example import example_path
    session = Session(example_path(tmp_path, name="tarragon"))
    yield session
    session.close()


@pytest.fixture
def reaction(app, tmp_path):
    """The Mitsunobu example as it ships: a reaction scheme, four timepoints, a saved Full analysis."""
    from reactionnmr.example import example_path
    session = Session(example_path(tmp_path))
    yield session
    session.close()


@pytest.fixture
def unjudged(app, tmp_path):
    """The Mitsunobu example as the app alone compared it: its Full analysis and the consultation's reply taken out, so
    the app's own words and amounts lead."""
    from reactionnmr import detailed
    from reactionnmr.example import unpack_example
    from reactionnmr.store import Store
    path = unpack_example(tmp_path / "unjudged.rnmr")
    with Store(path) as store:
        for kind in (detailed.KIND, "consultation"):
            for record in store.list(kind):
                store.delete(kind, record["id"])
    session = Session(path)
    yield session
    session.close()


@pytest.fixture
def session(app, tmp_path):
    session = Session(tmp_path / "new.rnmr")
    yield session
    session.close()


def heard(signal):
    """The arguments of every emission of ``signal`` from now on."""
    calls = []
    signal.connect(lambda *args: calls.append(args))
    return calls


def wait_for(app, calls, count=1, seconds=30):
    """Run the event loop until ``calls`` (from ``heard``) holds ``count`` emissions; returns the last."""
    deadline = time.monotonic() + seconds
    while len(calls) < count:
        assert time.monotonic() < deadline, "the signal did not arrive"
        app.processEvents()
        time.sleep(.005)
    return calls[-1]


def spectrum_file(folder, name="crude", kind="1H"):
    x = np.linspace(12, -1, 4096)
    y = np.exp(-((x - 7.26) / .004) ** 2) + 5 * np.exp(-((x - 2.1) / .004) ** 2)
    path = folder / f"{name}.json"
    path.write_text(json.dumps({
        "kind": kind, "name": name, "solvent": "CDCl3", "axes": [{"isotope": kind, "values": x.tolist(), "frequency_mhz": 400.0}],
        "data": y.tolist()}), encoding="utf-8")
    return path


def test_example_reads(example, reaction):
    assert example.name and example.path.is_dir() and not example.analysing
    (timepoint,) = example.timepoints()
    assert timepoint["role"] == "reaction" and timepoint["order"] == 0 and timepoint["id"] == example.selected_timepoint()
    assert example.shown_timepoints() == [timepoint["id"]]
    experiment, hsqc, hmbc = example.experiments()
    assert experiment["id"] in timepoint["experiment_ids"] and experiment["id"] == example.selected_spectrum()
    assert (experiment["kind"], experiment["dimension"], experiment["isotopes"], experiment["solvent"]) == ("1H", 1, ["1H"], "METHANOL-D4")
    assert [(item["kind"], item["dimension"], item["isotopes"]) for item in (hsqc, hmbc)] == [
        ("HSQC", 2, ["1H", "13C"]), ("HMBC", 2, ["1H", "13C"])]
    assert experiment["timepoint_id"] == timepoint["id"] and experiment["axes"][0]["frequency_mhz"] == pytest.approx(399.78, abs=.01)
    assert example.experiments(timepoint["id"]) == [experiment, hsqc, hmbc] and example.experiments("no such timepoint") == []

    shown = example.spectrum(experiment["id"])
    (x,) = shown["axes"]
    assert shown["data"].shape == x.shape and x.size > 1000 and shown["experiment"]["id"] == experiment["id"]
    assert shown["processing"]["alignment_status"] and example.spectrum(experiment["id"]) is shown   # read once

    structures = example.structures()
    assert len(structures) == 5 and {item["role"] for item in structures} == {""}   # a fraction: no reaction scheme
    by_name = {item["name"]: item for item in reaction.structures()}   # an experiment with a scheme
    assert by_name["4-phenylbutan-2-ol"]["role"] == "reactant" and by_name["4-phenylbutan-2-ol"]["origin"] == "scheme"
    assert by_name["N-alkyl N-tosyl amide"]["role"] == "product"
    assert by_name["triphenylphosphine"]["role"] == "reagent"
    assert by_name["Phosphine oxide"]["role"] == "" and by_name["Phosphine oxide"]["origin"] == "suggested by the app"
    for item in structures:
        assert item["svg"].lstrip().startswith("<") and "M  END" in item["molblock"] and item["origin"] in ORIGINS
        assert item["note"] == ""
        assert item["result"]["word"] in ("Found", "Possibly", "Not found", "Not checked")
        assert item["result"]["reason"] and isinstance(item["result"]["evidence"], list)
        assert item["result"] == example.result(item["id"], timepoint["id"])
    assert example.result(structures[0]["id"], "no such timepoint") is None


def test_predicted_signals_name_atoms_of_the_drawing(example):
    isomer = next(item for item in example.structures() if item["name"].startswith("DMC-2"))
    signals = example.predicted(isomer["id"], example.selected_spectrum())
    benzylic = min(signals, key=lambda signal: signal["ppm"])
    assert 2.5 < benzylic["ppm"] < 3.2 and benzylic["ppm2"] is None
    assert benzylic["atom_ids"] == [6]   # COc1ccc(CCC(=O)...: a hydrogen is named by the atom that bears it
    assert sorted(atom for signal in signals for atom in signal["atom_ids"]) == [0, 0, 0, 3, 4, 6, 6, 7, 7, 11, 12, 14, 15, 17, 18, 19]
    assert example.predicted(isomer["id"], "no such spectrum") == [] and example.predicted("nobody", example.selected_spectrum()) == []


def test_one_compound_entered_with_and_without_its_stereo_marks_is_one_row_naming_both_origins(session):
    plain = session.add_structure("CC(C)N(C=CC(=O)c1ccccc1)C(C)C", name="Enaminone, isomer 1", origin="suggested by the app")
    marked = session.add_structure("CC(C)N(/C=C/C(=O)c1ccccc1)C(C)C", name="(E)-enaminone", origin="suggested by the consultation")
    (row,) = session.structures()
    assert row["id"] == marked and plain != marked
    assert row["origin"] == "suggested by the consultation; suggested by the app"
    from reactionnmr import composition   # the flask names both origins in its words
    found = composition.build(session.store, [dict(row, result={"state": "tentative", "word": "Tentative"})],
                              session.selected_timepoint(), None, {}, [])
    assert found["rows"][0]["origin"] == "consultation; rule"


def test_structures_are_added_removed_and_added_again(session):
    changed = heard(session.changed)
    first = session.add_structure("CCO", name="Ethanol")
    assert ("structures",) in changed
    (listed,) = session.structures()
    assert listed["id"] == first and listed["name"] == "Ethanol" and listed["origin"] == "drawn" and listed["result"] is None
    molblock = listed["molblock"]
    suggested = session.add_structure("c1ccccc1", origin="suggested by the consultation", note="1H 7.36 s")
    benzene = {item["id"]: item for item in session.structures()}[suggested]
    assert benzene["origin"] == "suggested by the consultation" and benzene["note"] == "1H 7.36 s"
    session.select_structure(first)
    changed.clear()
    session.remove_structure(first)
    assert changed == [("structures",), ("results",), ("assignments",)]   # one burst, all sent before it returns
    assert [item["id"] for item in session.structures()] == [suggested] and session.selected_structure() == ""
    assert session.add_structure(molblock) == first   # the same compound, back on the list
    assert len(session.structures()) == 2
    with pytest.raises(ValueError):
        session.add_structure("not a structure")
    with pytest.raises(ValueError):
        session.add_structure("CCO", origin="guessed")


def test_spectra_are_read_in_the_background_into_timepoints(app, session, tmp_path):
    changed, imported = heard(session.changed), heard(session.imported)
    own = session.selected_timepoint()
    session.import_paths([spectrum_file(tmp_path), tmp_path / "missing.xyz"])
    (added,) = wait_for(app, imported)
    assert added["timepoint_id"] == own and len(added["experiment_ids"]) == 1 and not added["scheme"] and not added["lcms"]
    assert len(added["errors"]) == 1 and added["notes"][-1] == added["errors"][0]
    assert session.selected_spectrum() == added["experiment_ids"][0]
    assert {("timepoints",), ("spectra",)} <= set(changed)

    session.import_paths([spectrum_file(tmp_path, "benzaldehyde")], role="starting material")
    after = session.add_timepoint("After workup", "after workup")
    session.import_paths([spectrum_file(tmp_path, "washed")], timepoint_id=after)
    wait_for(app, imported, 3)
    clean = imported[1][0]
    timepoints = session.timepoints()
    assert [item["role"] for item in timepoints] == ["starting material", "reaction", "after workup"]
    assert [item["name"] for item in timepoints] == ["benzaldehyde", "Reaction mixture", "After workup"]
    assert [item["section"] for item in timepoints] == ["Clean reference", "Crude", "After workup"]
    assert [len(item["experiment_ids"]) for item in timepoints] == [1, 1, 1]
    assert [item["name"] for item in session.experiments(after)] == ["washed"]
    assert session.spectrum(clean["experiment_ids"][0])["data"].size == 4096

    selected, spectra = heard(session.timepoint_selected), heard(session.spectrum_selected)
    session.select_timepoint(after)
    assert selected == [(after,)] and spectra == [(session.experiments(after)[0]["id"],)]
    session.rename_timepoint(after, "Washed with brine")
    assert session.timepoints()[2]["name"] == "Washed with brine"
    later, fraction = session.add_timepoint("2 h", "reaction"), session.add_timepoint("Fractions 3-5", "fraction")
    assert [(item["id"], item["section"]) for item in session.timepoints()[2:]] == [
        (later, "Crude 2"), (after, "After workup"), (fraction, "Column fraction group 1")]
    from reactionnmr import tubes
    assert tubes.sections(session.store) == {item["id"]: item["section"] for item in session.timepoints()}
    with pytest.raises(ValueError):
        session.add_timepoint("x", "quench")


def exported(session, folder, name="crude again"):
    """The example's spectrum as a file, as acquired."""
    record = session.store.get("experiment", session.experiments()[0]["id"])
    payload = {"kind": record["kind"], "name": name, "solvent": record["solvent"], "data": session.store.read_array(record["data_hash"]).tolist(),
               "axes": [{"isotope": axis["isotope"], "frequency_mhz": axis["frequency_mhz"],
                         "values": session.store.read_array(axis["values_hash"]).tolist()} for axis in record["axes"]]}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_the_solvent_peak_is_picked_and_can_be_changed(app, reaction, tmp_path):
    """The Mitsunobu crude's ¹H spectrum offers more than one residual-solvent peak: the nearest is taken, said, and changeable."""
    imported = heard(reaction.imported)
    reaction.import_paths([exported(reaction, tmp_path)], role="after workup")
    (added,) = wait_for(app, imported)
    (spectrum,) = added["experiment_ids"]
    (said,) = [note for note in added["notes"] if "residual solvent" in note]
    picked = reaction.solvent_peak(spectrum)
    assert said.startswith("crude again: the peak at ") and picked["by"] == "app" and picked["expected_ppm"] == pytest.approx(7.26)
    assert picked["ppm"] == picked["choices"][0]["ppm"] and abs(picked["ppm"] - 7.26) < .1
    assert reaction.spectrum(spectrum)["processing"]["alignment_status"] == "reviewed"
    assert reaction.spectrum(spectrum)["experiment"]["eligibility_reason"] == ""
    assert reaction.solvent_peak("another spectrum") is None

    changed = heard(reaction.changed)
    reaction.set_solvent_peak(spectrum, None)   # none of them: the file's own scale
    assert reaction.solvent_peak(spectrum)["by"] == "chemist" and reaction.solvent_peak(spectrum)["ppm"] is None
    assert reaction.solvent_peak(spectrum)["choices"] == picked["choices"] and ("spectra",) in changed
    assert reaction.spectrum(spectrum)["processing"]["alignment_status"] != "reviewed"


def test_every_timepoint_has_its_own_results(app, example, tmp_path):
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    own, structure = example.selected_timepoint(), example.structures()[0]["id"]
    imported = heard(example.imported)
    example.import_paths([exported(example, tmp_path)], role="after workup")
    later = wait_for(app, imported)[0]["timepoint_id"]
    assert example.result(structure, later) is None and example.result(structure, own)   # compared only once analyzed
    captured = capture_screen_inputs(example.store, sample_id=later)
    assert [item["name"] for item in captured["experiments"]] == ["crude again"]
    example.store.put("spectral-screen", compute_screen(example.store, captured))
    example._changed("results")
    # the first timepoint's two maps are not in the later one
    assert (example.result(structure, own)["word"], example.result(structure, later)["word"]) == ("Found", "Possibly")
    spectrum = example.experiments(later)[0]["id"]
    assert example.predicted(structure, spectrum) == example.predicted(structure, example.experiments(own)[0]["id"])
    assert {item["by"] for item in example.assignments(experiment_id=spectrum)} == {"app"}
    example.select_timepoint(later)
    assert example.structures()[0]["result"] == example.result(structure, later)
    # switching back and forth reads no comparison's inputs again (0.5-0.7 s each on a large crude)
    from reactionnmr import screening_workflow
    reads = []
    real = screening_workflow.capture_screen_inputs
    screening_workflow.capture_screen_inputs = lambda *given, **named: reads.append(1) or real(*given, **named)
    try:
        example.select_timepoint(own)
        example.select_timepoint(later)
        assert example.structures()[0]["result"] == example.result(structure, later) and reads == []
    finally:
        screening_workflow.capture_screen_inputs = real


def test_a_clean_starting_material_gives_its_measured_shifts(reaction, monkeypatch):
    """What a "starting material" timepoint measured for its compound is kept and offered to every acid timepoint."""
    from reactionnmr import measured_library, tubes
    store = reaction.store
    alcohol, acid = (next(item["id"] for item in reaction.structures() if item["name"] == name)
                     for name in ("4-phenylbutan-2-ol", "cyclobutanecarboxylic acid"))
    clean = reaction.add_timepoint("Alcohol, clean", "starting material")
    tube = {"sample_id": clean, "name": "Alcohol, clean", "role": "starting material", "compound_id": None, "created_at": "2026"}
    found = {"distinct": {"status": "found", "seen": [{"kind": "HSQC", "position": [10., 192.]}], "assigned": []}, "eligible": True,
             "pattern": {"matched": 4, "total": 4}}
    screen = {"results": [dict(found, candidate_id=alcohol)]}
    monkeypatch.setattr("reactionnmr.lcms.nmr_supports", lambda row: True)
    assert tubes.reference_compound(store, tube, screen) == alcohol                         # the one charged compound found
    both = {"results": [dict(found, candidate_id=alcohol), dict(found, candidate_id=acid)]}
    assert tubes.reference_compound(store, tube, both) is None                             # two: the app does not guess
    assert tubes.reference_compound(store, dict(tube, compound_id=acid), both) == acid   # the chemist's choice
    assert "could not tell which compound" in tubes.keep_reference(reaction.controller, tube, {}, both)

    monkeypatch.setattr(measured_library, "measure", lambda captured, screen, compound, analysis_name="": None)
    assert "fewer than 2 HSQC" in tubes.keep_reference(reaction.controller, tube, {}, screen)
    entry = {"identity_key": "key", "solvent": "CDCl3", "carried_solvent": None, "carbons": {"1": 192.3}, "hydrogens": {"1": [10.02]}}
    monkeypatch.setattr(measured_library, "measure", lambda captured, screen, compound, analysis_name="": dict(entry, id="new", stored_at="now"))
    said = tubes.keep_reference(reaction.controller, tube, {}, screen)
    tubes.keep_reference(reaction.controller, tube, {}, screen)   # the same measurement is the same entry
    (kept,) = tubes.references(store, reaction.selected_timepoint())
    assert said.startswith("4-phenylbutan-2-ol: the shifts measured in Alcohol, clean") and kept["carbons"] == {"1": 192.3}
    assert kept["id"].startswith("timepoint-") and kept["stored_at"] == "2026"
    assert tubes.references(store, clean) == []   # a clean sample is not compared against itself
    tubes.forget_references(store)
    assert tubes.references(store, reaction.selected_timepoint()) == []

    reaction.set_timepoint_compound(clean, alcohol)
    assert {item["id"]: item["compound_id"] for item in reaction.timepoints()}[clean] == alcohol


def test_timepoints_are_ordered_shown_and_given_roles(session):
    own = session.selected_timepoint()
    first, second = session.add_timepoint("30 min"), session.add_timepoint("2 h")
    assert [item["id"] for item in session.timepoints()] == [own, first, second]
    session.reorder_timepoints([second, own, first])
    assert [item["id"] for item in session.timepoints()] == [second, own, first]
    with pytest.raises(ValueError):
        session.reorder_timepoints([own, first])
    session.set_timepoint_role(first, "after workup")
    assert {item["id"]: item["role"] for item in session.timepoints()}[first] == "after workup"
    from reactionnmr import tubes
    tubes.new_timepoint(session.controller, "sibling run", "reference")   # read by the Claude modes alone: no timepoint here
    assert [item["id"] for item in session.timepoints()] == [second, own, first]

    changed = heard(session.changed)
    session.show_timepoints([own, first])
    assert session.shown_timepoints() == [own, first] and changed == [("shown",)]
    session.select_timepoint(first)
    assert session.shown_timepoints() == [own, first]   # selecting inside the stack keeps it
    session.select_timepoint(second)
    assert session.shown_timepoints() == [second]       # selecting outside it replaces it


def test_assignments_and_picked_peaks(example):
    experiment, structure = example.selected_spectrum(), example.structures()[0]["id"]
    changed = heard(example.changed)
    made = example.assign(experiment, {"ppm": 10.01, "ppm2": None}, structure, [3])
    picked = example.add_peak(experiment, {"ppm": 3.8, "ppm2": None, "range": [3.7, 3.9]})
    assert changed == [("assignments",), ("peaks",)]
    (listed,) = [item for item in example.assignments(experiment_id=experiment, candidate_id=structure) if item["by"] == "chemist"]
    assert {key: listed[key] for key in ("id", "experiment_id", "candidate_id", "atom_ids")} == {
        "id": made, "experiment_id": experiment, "candidate_id": structure, "atom_ids": [3]}
    assert listed["peak"]["ppm"] == pytest.approx(10.01) and listed["peak"]["ppm2"] is None
    assert example.assignments(candidate_id="another") == []
    assert example.peaks(experiment) == [{"id": picked, "experiment_id": experiment, "peak": {"ppm": 3.8, "ppm2": None, "range": [3.7, 3.9]}}]
    assert example.peaks("another") == []
    example.unassign(made)
    example.remove_peak(picked)
    assert [item for item in example.assignments() if item["by"] == "chemist"] == [] and example.peaks() == []
    with pytest.raises(ValueError):
        example.assign(experiment, {"ppm": 10.01, "ppm2": None}, structure, [1])   # the ether oxygen gives no 1H signal


def test_a_spectrum_whose_restore_lands_mid_read_is_not_listed_cleared(app, example, monkeypatch):
    """The restore's write finishing between ``cleared_spectra``'s read of the store and its look at the writes on their
    way listed the spectrum as still cleared (cluster runs of 2026-12-04)."""
    from reactionnmr.screening_workflow import PEAKS_CLEARED
    spectrum = example.selected_spectrum()
    example.clear_app_peaks(spectrum)
    example._flush()
    held = threading.Event()
    example._writes.submit(held.wait)   # the restore's write waits behind this
    example.restore_app_peaks(spectrum)
    read, main = example.store.list, threading.current_thread()

    def read_then_write(kind, *args, **kwargs):
        rows = read(kind, *args, **kwargs)
        if kind == PEAKS_CLEARED and threading.current_thread() is main and not held.is_set():
            held.set()
            example._flush()   # the write lands right after the store was read
        return rows
    monkeypatch.setattr(example.store, "list", read_then_write)
    assert example.cleared_spectra() == [] and not example.app_peaks_cleared(spectrum)


def test_the_apps_peaks_of_a_spectrum_are_cleared_listed_without_them_and_included_again(app, example, monkeypatch):
    """The button "Clear all" leaves the chemist's picks alone on a spectrum, for every analysis, until undone.
    Shown at once and written on the writing thread, as a picked peak (65-110 ms held per click)."""
    from reactionnmr.screening_workflow import PEAKS_CLEARED, capture_screen_inputs
    spectrum = example.selected_spectrum()
    listed = example.peak_table(spectrum)
    assert listed["listed"] and not listed["cleared"] and {row["by"] for row in listed["rows"]} == {"app"}
    picked = example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    rows = example.peak_table(spectrum)["rows"]
    assert len(rows) == len(listed["rows"]) + 1 and [row["id"] for row in rows if row["by"] == "chemist"] == [picked]
    key = capture_screen_inputs(example.store)["key"]
    changed, written_on, put = heard(example.changed), [], example.reader.put
    monkeypatch.setattr(example.reader, "put", lambda kind, *args, **kwargs: (
        written_on.append(threading.current_thread()) if kind == PEAKS_CLEARED else None, put(kind, *args, **kwargs))[1])
    example.clear_app_peaks(spectrum)
    assert ("peaks",) in changed and example.app_peaks_cleared(spectrum)
    example._flush()   # the analyses read the store after the writes on their way (``Session.analyse``)
    assert written_on and threading.current_thread() not in written_on and capture_screen_inputs(example.store)["key"] != key
    assert [(item["id"], item["picks"]) for item in example.cleared_spectra()] == [(spectrum, 1)]
    cleared = example.peak_table(spectrum)   # read again after the change
    assert cleared["cleared"] and [row["id"] for row in cleared["rows"]] == [picked]
    example.restore_app_peaks(spectrum)
    assert not example.app_peaks_cleared(spectrum) and example.cleared_spectra() == []
    example._flush()
    assert capture_screen_inputs(example.store)["key"] == key and len(example.peak_table(spectrum)["rows"]) == len(rows)
    example.clear_app_peaks(spectrum)
    example._flush()
    with example.store.transaction():   # the mark goes with its spectrum
        gone = example._delete_spectra({spectrum})
    assert any(kind == PEAKS_CLEARED and record["id"] == spectrum for kind, record in gone) and not example.store.list(PEAKS_CLEARED)


def test_a_picked_peak_reads_the_comparison_again_on_a_worker_thread_and_ends_as_a_read_made_then(app, example, monkeypatch):
    """A picked peak is an input of the comparison, whose inputs were read again on the window's thread
    (1 to 2 s per pick on a large crude). Now the comparison is shown as it was, marked stale, at once; the inputs are
    read on a worker thread, and what is kept then is what a read made after the pick gives."""
    from reactionnmr import screening_workflow
    timepoint = example.selected_timepoint()
    assert not example._screen(timepoint)["stale"]
    window, read_on = threading.current_thread(), []
    real = screening_workflow.capture_screen_inputs
    monkeypatch.setattr(screening_workflow, "capture_screen_inputs",
                        lambda *given, **named: read_on.append(threading.current_thread()) or real(*given, **named))
    changed = heard(example.changed)
    example.add_peak(example.selected_spectrum(), {"ppm": 3.8, "ppm2": None, "range": [3.7, 3.9]})
    assert example._screen(timepoint)["stale"] and window not in read_on   # at once: as it was, marked stale (the worker may already be reading)
    wait_for(app, changed, 2)   # the second "peaks": the read made on the worker thread is kept
    assert read_on and window not in read_on
    assert example._screen(timepoint) == screening_workflow.saved_screen(example.store, timepoint)


def test_an_early_analysis_says_its_stages_and_hands_on_the_comparison_on_its_own_thread(app, example, monkeypatch):
    """Data-first plan, 2026-11-30: the chain's ``prepared`` and ``settled`` reach the session's thread as signals, and
    a call ``when_compared`` asked for runs once, on the analysis's thread, when the result is saved."""
    from reactionnmr.ui.workbench import runner
    going = threading.Event()

    def chain(store, controller, progress=None, cancelled=None, say=print, prepared=None, settled=None, **_):
        if prepared:
            prepared({"unsettled": ["e1"]})
            going.wait(10)   # until the Analysis has asked for the comparison
            settled({"moved": []})

    monkeypatch.setattr(runner, "analyse", chain)
    monkeypatch.setattr(runner, "propose", lambda store, **_: None)   # the search after the result
    stages, last, finished = heard(example.prepared), heard(example.settled), heard(example.finished)
    threads = []
    example.analyse(consult=False, later=True, early=True)
    assert wait_for(app, stages) == ({"unsettled": ["e1"]},)
    example.when_compared(lambda: threads.append(threading.current_thread().name))
    going.set()
    wait_for(app, finished)
    assert last == [({"moved": []},)] and threads == ["analyse"]
    example.analyse(consult=False, later=True)   # an analysis that is not early says neither and calls nothing
    wait_for(app, finished, 2)
    assert len(stages) == 1 and threads == ["analyse"]


def test_analyze_right_after_adding_a_spectrum_waits_for_it(app, example, monkeypatch, tmp_path):
    """Analyze after adding spectra must use every spectrum. Files are read in the background (a Bruker
    folder takes seconds), so an analysis asked for meanwhile starts once they are in the experiment."""
    from reactionnmr.ui.workbench import runner
    seen = []

    def chain(store, controller, progress=None, cancelled=None, say=print, **_):
        seen.append(sorted(experiment["kind"] for experiment in store.list("experiment")))

    monkeypatch.setattr(runner, "analyse", chain)
    reading = example.controller.import_path

    def slow(path, **options):
        time.sleep(1)
        return reading(path, **options)

    monkeypatch.setattr(example.controller, "import_path", slow)
    progress, finished = heard(example.progress), heard(example.finished)
    example.import_paths([spectrum_file(tmp_path, "crude 13C", "13C")])
    example.analyse()
    assert example.analysing
    example.analyse()   # a second click while it waits starts nothing
    wait_for(app, finished)
    assert seen == [["13C", "1H", "HMBC", "HSQC"]] and ("Waiting for the files being added", -1.) in progress and not example.analysing


def test_an_experiment_analyzed_from_lc_ms_only_reads_by_mass_with_its_advice_and_mode(app, tmp_path):
    """The window reads an analysis from LC-MS alone like any other: mass words, UV shares as shares, the NMR advice."""
    from made_up_samples import lcms_only_store
    from reactionnmr import headless
    store, controller = lcms_only_store(tmp_path)
    assert headless.analyse(store, controller, say=lambda line: None) is None
    path = store.path
    store.close()
    session = Session(path)
    try:
        rows = {row["name"]: row for row in session.structures()}
        assert rows["Triphenylphosphine oxide"]["result"]["word"] == "Mass seen" and rows["Benzaldehyde"]["result"]["word"] == "Mass not seen"
        assert rows["Methyl (E)-cinnamate"]["result"]["state"] == "apart" and rows["Methyl (E)-cinnamate"]["shown"]
        oxide = rows["Triphenylphosphine oxide"]["result"]
        assert oxide["ratio"] is None and oxide["uv_share"] == pytest.approx(.3) and "not a mole ratio" in oxide["ratio_text"]
        assert session.lcms_headline() == ("Finished, analyzed from LC-MS only: 1 mass seen, 2 sharing a mass with another compound, "
                                           "1 mass not seen.")
        advice = session.next_steps()
        assert [row["run"] for row in advice] == ["¹H NMR, then HSQC or HMBC", "¹H NMR"] and not advice[0]["stale"]
        session.add_structure("CCO", name="Ethanol")   # listed since: Not checked, and the analysis is stale
        rows = {row["name"]: row for row in session.structures()}
        assert rows["Ethanol"]["result"]["word"] == "Not checked" and rows["Benzaldehyde"]["result"]["stale"]
    finally:
        session.close()


def test_an_nmr_result_carries_the_timepoints_lc_ms_evidence_line(example):
    from made_up_samples import lc_peak
    from reactionnmr import headless
    from reactionnmr.providers import load_settings
    run = dict(load_settings(example.store), ms_polarity="+", lcms_trace="254 nm", lcms_source="run", lcms_peaks=[lc_peak(2.1, .8, 273.11)])
    example.store.put("settings", run)
    headless.analyse_lcms(example.store, example.selected_timepoint(), run, alone=False)
    example._changed("results")
    rows = {row["name"]: row for row in example.structures()}
    lines = [item["text"] for item in rows["DMC-2 (4-O-methyldavidigenin)"]["result"]["evidence"] if item["kind"] == "LC-MS"]
    assert lines and lines[0].startswith("Same mass as DMC-1 (4'-O-methyldavidigenin). Its mass is seen at 2.10 min: [M+H]+ m/z 273.1")
    assert rows["DMC-2 (4-O-methyldavidigenin)"]["result"]["word"] == "Found"   # the NMR verdict stays
    assert example.lcms_only() is None and example.lcms_evidence()["alone"] is False


def test_an_lcms_run_belongs_to_its_timepoint(session, monkeypatch, tmp_path):
    """A run of the reaction timepoint lives in the settings, any other timepoint's in its own record; both are listed."""
    from reactionnmr import lcms
    assert LCMS_ID not in [item["id"] for item in session.experiments()]
    read = {"source": "run.rslt", "trace": None, "peaks": [], "method": "", "delay_min": 0., "delay_from": "stated by the run's software",
            "zones": [], "channels": [], "area_channel": None, "ripple": None, "ms_signals": [], "selected_ion_signals": []}
    monkeypatch.setattr(lcms, "read_run", lambda path: {"detectors": []})
    monkeypatch.setattr(lcms, "interpret", lambda run: read)
    monkeypatch.setattr(lcms, "vendor_comparison", lambda run, result: None)
    monkeypatch.setattr(lcms, "pack", lambda run, result: None)
    folder = tmp_path / "run.rslt"
    folder.mkdir()
    after = session.add_timepoint("After workup", "after workup")
    session.controller.import_lcms(folder)
    session.controller.import_lcms(folder, sample_id=after)
    session.controller.import_lcms(folder, sample_id=after)   # a second run of a timepoint replaces its first
    session._changed("spectra")
    runs = [item for item in session.experiments() if item["kind"] == "LC-MS"]
    assert [run["timepoint_id"] for run in runs] == [session.selected_timepoint(), after] and runs[0]["id"] == LCMS_ID
    shown = session.spectrum(runs[1]["id"])   # what ``lcms.saved_run`` gives: the viewer reads nothing else
    assert shown == {"kind": "LC-MS", "source": "run.rslt", "trace": None, "peaks": [], "run": shown["run"], "detectors": [], "array": None}
    assert {item["id"]: item["experiment_ids"] for item in session.timepoints()}[after] == [runs[1]["id"]]


def test_several_structures_are_listed_with_one_change_and_changes_from_another_thread_are_said_once(app, session):
    """A consultation's reply lists its structures from the analysis thread: the window re-read the comparison once per
    structure (2.7 s held for one reply). Now one change, whatever the number."""
    changed = heard(session.changed)
    ids = session.add_structures([{"text": "CCO", "name": "Ethanol", "origin": "suggested by the consultation", "note": "the 1.2 ppm triplet"},
                                  {"text": "not a structure"}, {"text": "CC(C)=O"}])
    assert ids[1] is None and all(ids[::2]) and changed.count(("structures",)) == 1 and changed.count(("results",)) == 1
    assert {item["id"]: item["note"] for item in session.structures()}[ids[0]] == "the 1.2 ppm triplet"
    del changed[:]
    worker = threading.Thread(target=lambda: [session.add_structure(smiles) for smiles in ("c1ccccc1", "CCCC", "CCCCC")])
    worker.start()
    worker.join()
    deadline = time.monotonic() + 5
    while not changed and time.monotonic() < deadline:
        app.processEvents()
    app.processEvents()
    assert changed.count(("structures",)) == 1 and changed.count(("results",)) == 1 and len(session.structures()) == 5


def test_a_session_holds_no_qt_thread(session):
    """``QObject.thread()`` ties the main thread's Python wrapper to the object asking: a session that asked, closed
    and left in a reference cycle, was collected with that wrapper, and the next window built segfaulted (share 11 of
    the suite, once the NMR viewer no longer kept every session alive)."""
    import gc

    from PySide6.QtCore import QThread
    session.add_structure("CCO")   # a change, said after the check of the thread it comes from
    assert not [item for item in gc.get_referents(session) if isinstance(item, QThread)]


def test_a_suggested_structure_is_kept_by_the_chemist(session):
    changed = heard(session.changed)
    suggested = session.add_structure("c1ccccc1", origin="suggested by the consultation")
    drawn = session.add_structure("CCO")
    kept = {item["id"]: item["kept"] for item in session.structures()}
    assert kept == {suggested: False, drawn: True}
    session.keep_structure(suggested)
    assert all(item["kept"] for item in session.structures()) and changed[-1] == ("structures",)
    assert ("assignments",) in changed   # the app's assignments are read from the results, so they follow them


def _claude_stand_ins(monkeypatch, calls, adds, fail=None):
    """The analysis chain, Claude's calls and the search after the result, as the runner and the session see them:
    each step appends to ``calls``; nothing is computed and no request leaves the tests. ``fail``: what the chain
    returns once pass 1 is out (a failed analysis), else None."""
    import threading
    from reactionnmr import consult
    from reactionnmr.ui.workbench import consult_widgets, runner
    sent = threading.Event()

    def chain(store, controller, progress=None, cancelled=None, say=print, ready=None, again=False, claude=False):
        calls.append("again" if again else "chain")
        if ready:   # the comparison is saved: pass 1 goes while the app finishes its own analysis
            ready()
        if claude:
            calls.append("pass 1 sent" if sent.wait(5) else "pass 1 not sent")
            if fail:
                return fail
            if cancelled.is_set():
                raise runner.Cancelled()
        say("again" if again else "first")
        return None

    def two_pass(controller, key, client=None, session=None, analysed=None, cancelled=None):
        calls.append("pass 1")
        sent.set()
        while not analysed.wait(.05):   # nothing is kept before the app's own analysis has ended
            if cancelled():
                calls.append("cancelled")
                return None
        calls.append("pass 2")
        if cancelled():
            return None
        added = session.add_structures(adds[0]) if adds[0] else []
        return {"added": added, "statuses": ["answered", "answered"], "seconds": 71., "dollars": .33}

    def propose(store, cancelled=None, say=None):   # the search for structures, after the result
        calls.append("pool")
        say("2 structures are suggested for what the list leaves unexplained.")

    monkeypatch.setattr(runner, "analyse", chain)
    monkeypatch.setattr(runner, "propose", propose)
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    monkeypatch.setattr(consult_widgets, "stored_key", lambda: "a key")
    monkeypatch.setattr(consult, "two_pass", two_pass)
    return sent


def test_analyze_with_claude_starts_on_the_comparison_and_shows_its_result_before_the_search_for_structures(app, example, monkeypatch):
    """Pass 1 is sent once the comparison is saved, on the whole sheet; what a reply adds is compared
    again (``again``); the result is shown, and the search for structures that explain what is left runs after it
    (the result first, then the pool), its remark added when it ends. Nothing is asked a second time."""
    monkeypatch.setattr(example, "out_of_date", lambda: True)   # the app's own analysis runs first
    from reactionnmr import consult
    calls, adds = [], [[{"text": "OCc1ccccc1", "name": "Benzyl alcohol", "origin": consult.ORIGIN, "note": "1H 8.12 d"}]]
    _claude_stand_ins(monkeypatch, calls, adds)
    finished, changed, proposed = heard(example.finished), heard(example.changed), heard(example.proposed)
    example.analyse()
    wait_for(app, finished)
    assert calls[:5] == ["chain", "pass 1", "pass 1 sent", "pass 2", "again"]
    said = f"The LLM analyzed in two calls in 71 s, about {consult.money(.33)}: 1 structure added."
    assert example.remarks()[:2] == ["again", said] and ("structures",) in changed
    wait_for(app, proposed)
    assert calls[5:] == ["pool"] and example.remarks()[-1].startswith("2 structures are suggested")
    suggested = {item["name"]: item for item in example.structures() if item["origin"] == "suggested by the consultation"}
    assert set(suggested) == {"Benzyl alcohol"} and suggested["Benzyl alcohol"]["note"] == "1H 8.12 d"
    assert not suggested["Benzyl alcohol"]["kept"]

    del calls[:]
    adds[0] = []   # it adds nothing: no further pass
    example.analyse()
    wait_for(app, finished, 2)
    wait_for(app, proposed, 2)
    assert calls == ["chain", "pass 1", "pass 1 sent", "pass 2", "pool"] and example.remarks()[0] == "first"

    del calls[:]
    example.analyse(consult=False)   # the chemist declined the spend past the monthly limit: the key is not used, no search after
    wait_for(app, finished, 3)
    assert calls == ["chain"]

    del calls[:]
    example.analyse(consult=False, later=True)   # the analysis an Analysis waits for: no model asked, its search after the result
    wait_for(app, finished, 4)
    wait_for(app, proposed, 3)
    assert calls == ["chain", "pass 1 sent", "pool"]


def test_quick_analysis_starts_at_once_when_the_apps_analysis_is_up_to_date(app, example, monkeypatch):
    """Skip when unchanged: with the app's own analysis up to date, Claude's starts at once and the
    app's analysis is not run again; what Claude adds is compared as before."""
    from reactionnmr import consult
    calls = []
    _claude_stand_ins(monkeypatch, calls, [[{"text": "OCc1ccccc1", "name": "Benzyl alcohol", "origin": consult.ORIGIN}]])
    monkeypatch.setattr(example, "out_of_date", lambda: False)
    finished = heard(example.finished)
    example.analyse()
    wait_for(app, finished)
    assert calls[:3] == ["pass 1", "pass 2", "again"] and "chain" not in calls


def test_a_failed_analysis_keeps_nothing_of_claude_started_on_the_comparison(app, example, monkeypatch):
    """The analysis fails after pass 1 was sent: the calls are cancelled, nothing is listed, no search runs after."""
    monkeypatch.setattr(example, "out_of_date", lambda: True)   # the app's own analysis runs first
    from reactionnmr import consult
    calls = []
    _claude_stand_ins(monkeypatch, calls, [[{"text": "OCc1ccccc1", "name": "Benzyl alcohol", "origin": consult.ORIGIN}]],
                      fail="No compound could be predicted.")
    failed = heard(example.failed)
    before = {item["id"] for item in example.structures()}
    example.analyse()
    assert wait_for(app, failed) == ("No compound could be predicted.",)
    deadline = time.monotonic() + 5
    while "cancelled" not in calls and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert calls == ["chain", "pass 1", "pass 1 sent", "cancelled"]
    assert {item["id"] for item in example.structures()} == before


def test_stop_while_pass_one_is_out_stops_both(app, example, monkeypatch):
    """Stop pressed while pass 1 is out and the app finishes its analysis: the analysis stops, the calls are
    cancelled, nothing more is sent or kept and no search runs after."""
    monkeypatch.setattr(example, "out_of_date", lambda: True)   # the app's own analysis runs first
    from reactionnmr import consult
    from reactionnmr.ui.workbench import runner
    calls = []
    sent = _claude_stand_ins(monkeypatch, calls, [[{"text": "OCc1ccccc1", "name": "Benzyl alcohol", "origin": consult.ORIGIN}]])
    plain = sent.wait
    sent.wait = lambda seconds: (plain(seconds), example.cancel())[0]   # Stop, the moment pass 1 is out
    failed = heard(example.failed)
    example.analyse()
    assert wait_for(app, failed) == (runner.STOPPED,)
    deadline = time.monotonic() + 5
    while "cancelled" not in calls and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert calls == ["chain", "pass 1", "pass 1 sent", "cancelled"]


def test_a_timepoint_is_removed_with_what_was_read_into_it(app, example, tmp_path):
    own, structure = example.selected_timepoint(), example.structures()[0]["id"]
    before = example.result(structure, own)
    imported = heard(example.imported)
    example.import_paths([exported(example, tmp_path)], role="after workup")
    later = wait_for(app, imported)[0]["timepoint_id"]
    (spectrum,) = [item["id"] for item in example.experiments(later)]
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    example.assign(spectrum, {"ppm": 10.01, "ppm2": None}, structure, [3])
    example.show_timepoints([own, later])
    example.select_timepoint(later)
    changed, selected = heard(example.changed), heard(example.timepoint_selected)
    example.remove_timepoint(later)
    assert [item["id"] for item in example.timepoints()] == [own] and example.experiments(later) == []
    assert selected == [(own,)] and example.selected_spectrum() == example.experiments(own)[0]["id"]
    assert example.shown_timepoints() == [own] and {("shown",), ("timepoints",), ("spectra",), ("results",)} <= set(changed)
    assert example.peaks() == [] and all(item["experiment_id"] != spectrum for item in example.assignments())
    assert example.solvent_peak(spectrum) is None and example.store.list("experiment", id=spectrum) == []
    assert example.result(structure, own) == before   # the reaction timepoint's results are untouched
    empty = example.add_timepoint("Added by mistake")
    example.remove_timepoint(empty)
    assert [item["id"] for item in example.timepoints()] == [own]
    with pytest.raises(ValueError):
        example.remove_timepoint(own)


def test_next_steps_reads_the_advice_the_analysis_saved(app, example, monkeypatch):
    """What to run next, as rows: other experiments, another solvent. Read as saved; nothing is computed by the read."""
    from copy import deepcopy
    from reactionnmr import headless, next_experiment
    from reactionnmr.adapters import csp5
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    store = example.store
    assert example.next_steps() == []   # the example as shipped holds no advice: its two maps tell the isomers apart
    for item in example.experiments():
        if item["dimension"] == 2:
            example.remove_spectrum(item["id"])
    captured = capture_screen_inputs(store)
    screen = compute_screen(store, captured)
    with store.transaction():   # the comparison the chain would have saved for this timepoint
        store.put("spectral-screen", screen)
        store.put(headless.LAST_SCREEN, {"id": example.selected_timepoint(), "screen_id": screen["id"]})
    next_experiment.compute(store, captured, screen)   # the step of the chain
    example._changed("results")
    rows = example.next_steps()
    names = {item["id"]: item["name"] for item in example.structures()}
    assert [(row["kind"], row["run"]) for row in rows] == [("experiment", "HMBC"), ("experiment", "HSQC"), ("experiment", "¹³C"),
                                                           ("experiment", "COSY")]   # isomers: LC-MS would not tell them apart
    hsqc = rows[1]
    assert hsqc["sentence"] == "HSQC (tens of minutes): predicted to help with 2 of 2 compounds." and hsqc["time"] == "tens of minutes"
    assert hsqc["open"] == ("DMC-1 (4'-O-methyldavidigenin), DMC-2 (4-O-methyldavidigenin) are isomers judged only tentatively, "
                            "and most of their predicted HSQC signals coincide.")
    assert {names[identifier] for identifier in hsqc["open_ids"]} == {"DMC-1 (4'-O-methyldavidigenin)", "DMC-2 (4-O-methyldavidigenin)"}
    assert sorted(hsqc["compound_ids"]) == sorted(hsqc["open_ids"]) and hsqc["checked"] == ""
    assert hsqc["details"][0].startswith("DMC-1 (4'-O-methyldavidigenin): aromatic CH predicted at 6.55 / 101.1 ppm")
    first = hsqc["signals"][0]
    assert names[first["candidate_id"]] == "DMC-1 (4'-O-methyldavidigenin)" and first["what"] == "aromatic CH"
    assert first["peak"] == {"ppm": pytest.approx(6.55, abs=.01), "ppm2": pytest.approx(101.1, abs=.1)}
    assert rows[2]["signals"][0]["peak"]["ppm2"] is None and len(rows[3]["compound_ids"]) == 1   # a COSY helps one of the two
    assert not any(row["stale"] for row in rows)
    assert all(row["timepoint_id"] == example.selected_timepoint() for row in rows)

    # Another solvent: predicted on demand (when the chemist opens the app's general advice), not by Analyze, in every
    # solvent that has a model, once per list, when something is open.
    isomer = next(identifier for identifier, name in names.items() if name.startswith("DMC-1"))
    by_smiles = {candidate["smiles"]: candidate for candidate in store.list("candidate")}
    asked = []

    class Adapter:
        def predict_many(self, smiles, solvent, cancelled):
            asked.append(solvent)
            predicted = {}
            for text in smiles:
                candidate = by_smiles[text]
                saved = store.list("prediction", candidate_id=candidate["id"], status="completed")
                if not saved:   # water, the residual solvent and the grease have no prediction
                    continue
                source = deepcopy(saved[-1])
                for signal in source["bundle"]["resonances"]["1H"]:   # in benzene one isomer's signals move 0.5 ppm upfield
                    signal["shift_ppm"] -= .5 if solvent == "benzene" and candidate["id"] == isomer else 0.
                predicted[text] = {"molecule": store.get("molecule", candidate["molecule_id"]), "source": source}
            return {"predicted": predicted, "failed": {}, "model": "stand-in"}

    monkeypatch.setattr(csp5, "LocalCSP5Adapter", Adapter)
    monkeypatch.setattr(next_experiment, "installed_solvents", lambda: (["chloroform", "benzene"], "models"))
    assert not [row for row in example.next_steps() if row["kind"] == "solvent"]   # nothing predicted yet
    changed = heard(example.changed)
    example.predict_solvents()   # what opening the app's general advice asks for
    deadline = time.monotonic() + 30
    while example._solvents is not None:   # until the prediction has ended and said so
        assert time.monotonic() < deadline
        app.processEvents()
    assert ("next steps",) in changed and not example.predicting_solvents
    example.predict_solvents()   # saved: the second request predicts nothing
    while example._solvents is not None:
        app.processEvents()
    assert asked == ["methanol", "chloroform", "benzene"]   # the sample's own solvent first
    (solvent,) = [row for row in example.next_steps() if row["kind"] == "solvent"]
    assert solvent["run"] == "benzene-d₆" and isomer in solvent["compound_ids"] and solvent["open_ids"] == hsqc["open_ids"]
    assert solvent["sentence"].startswith("benzene-d₆: predicted to pull a ¹H signal of ") and solvent["checked"].startswith("On a public table")
    assert any(line.startswith("DMC-1 (4'-O-methyldavidigenin): ") and "Here predicted at" in line for line in solvent["details"])
    assert all(signal["peak"]["ppm2"] is None for signal in solvent["signals"])

    example.add_structure("CCO", name="Ethanol")   # the list changed: the last advice stays, marked stale
    assert example.next_steps() and all(row["stale"] for row in example.next_steps())


def test_every_structure_keeps_its_marker_number(reaction):
    """Numbers from 0, the scheme's compounds first; a number stays with its structure when others come and go."""
    rows = reaction.structures()
    assert sorted(row["marker"] for row in rows) == [0, 1, 2, 3, *range(6, 35)]   # 4 and 5 are not among the rows shown
    assert {row["marker"] for row in rows if row["role"]} == {0, 1, 2, 3, 6, 7, 8, 9}   # reactants, product, solvent and reagents
    before = {row["id"]: row["marker"] for row in rows}
    gone = next(row["id"] for row in rows if row["marker"] == 1)
    reaction.remove_structure(gone)
    added = reaction.add_structure("CCO", name="Ethanol")
    after = {row["id"]: row["marker"] for row in reaction.structures()}
    assert after[added] == 1 and all(after[key] == before[key] for key in after if key != added)   # the lowest number not in use
    reaction.add_structure(next(row["smiles"] for row in rows if row["id"] == gone))   # back on the list: its number is taken now
    assert sorted(row["marker"] for row in reaction.structures()) == [0, 1, 2, 3, *range(6, 36)]


def test_the_chemist_sets_what_a_compound_is_in_the_scheme(reaction, session):
    assert session.scheme() is None
    read = reaction.scheme()
    acid, alcohol = "O=C(O)C1CCC1", "CC(O)CCc1ccccc1"
    assert read["reactants"] == ["Cc1ccc(S(=O)(=O)N=S=O)cc1", acid, alcohol] and len(read["products"]) == 3
    assert read["solvents"] == ["C1CCOC1"] and read["source"]
    rows = {row["name"]: row for row in reaction.structures()}
    changed = heard(reaction.changed)
    reaction.set_structure_role(rows["3-phenylpropan-1-ol"]["id"], "solvent")
    assert {("structures",), ("results",)} <= set(changed)
    assert reaction.scheme()["solvents"] == ["C1CCOC1", "OCCCc1ccccc1"] and "OCCCc1ccccc1" not in reaction.scheme()["reagents"]
    assert "OCCCc1ccccc1" in reaction.store.list("reaction")[-1]["reagents"]   # the record keeps a solvent among the species in the flask
    assert {row["name"]: row["role"] for row in reaction.structures()}["3-phenylpropan-1-ol"] == "solvent"
    assert reaction.store.list("reaction")[-1]["reaction_solvent"] == "tetrahydrofuran"   # the scheme's own solvent stays
    assert reaction.store.list("reaction")[-1]["roles_reviewed"] is True
    reaction.set_structure_role(rows["4-phenylbutan-2-ol"]["id"], "product")   # it leaves the reactants: one role at a time
    read = reaction.scheme()
    assert alcohol not in read["reactants"] and alcohol in read["products"]
    reaction.set_structure_role(rows["4-phenylbutan-2-ol"]["id"], "starting material")   # the bank's word for a reactant
    reaction.set_structure_role(rows["3-phenylpropan-1-ol"]["id"], "")
    read = reaction.scheme()
    assert sorted(read["reactants"]) == sorted(["Cc1ccc(S(=O)(=O)N=S=O)cc1", acid, alcohol])
    assert read["solvents"] == ["C1CCOC1"] and len(read["products"]) == 3
    assert reaction.store.list("reaction")[-1]["reaction_solvent"] == "tetrahydrofuran"   # back to what the scheme said
    with pytest.raises(ValueError):
        reaction.set_structure_role(rows["4-phenylbutan-2-ol"]["id"], "catalyst")

    drawn = session.add_structure("CCO", name="Ethanol")   # an experiment without a scheme gets one
    session.set_structure_role(drawn, "reactant")
    assert session.scheme()["reactants"] == ["CCO"] and session.structures()[0]["role"] == "reactant"
    session.set_structure_role(session.add_structure("CCOC(C)=O", name="Ethyl acetate"), "solvent")
    assert session.store.list("reaction")[-1]["reaction_solvent"] == "ethyl acetate"   # by the name the amounts read


def test_what_the_analysis_suggests_waits_in_the_bank_until_the_chemist_keeps_it(example, monkeypatch):
    """The pool's proposals and the checklist's less likely side products are shown, not listed: they change no result."""
    from reactionnmr import candidate_pool, headless
    proposal = {"smiles": "O=C(CCc1ccc(O)cc1)c1ccc(O)cc1O", "reason": "Loss of the methyl group.", "group": "NMR signals no listed compound explains",
                "kind": "family", "source": "rule", "index": 0, "status": "found", "seen": [],
                "compared": {"matched": 3, "total": 4, "kind": "HSQC"}}
    monkeypatch.setattr(candidate_pool, "current", lambda store, screen: {"a saved": "record"})
    monkeypatch.setattr(candidate_pool, "proposals", lambda record: [proposal] if record else [])
    checklist = {"candidates": [
        {"smiles": "COc1ccc(CCC(O)c2ccc(O)cc2O)cc1", "name": "Ketone reduction product", "reason": "A hydride source reduces the ketone.",
         "suggested": False},
        {"smiles": "COc1ccc(CCC(=O)c2ccc(O)cc2O)cc1", "name": "Starting material 1 (C16H16O4)", "reason": "Supplied in the scheme.",
         "suggested": True},
        {"smiles": "O", "name": "Water again", "reason": "Already on the list.", "suggested": False}]}
    before = {row["id"]: row["result"] for row in example.structures()}
    assert headless.suggest_structures(example.controller, example._screen(), checklist) == (1, 1)
    example._changed("structures")
    rows = example.structures()
    pool, unlikely = rows[5:]
    assert len(rows) == 7 and all(row["listed"] for row in rows[:5]) and {row["id"]: row["result"] for row in rows[:5]} == before
    for row in (pool, unlikely):
        assert (row["listed"], row["kept"], row["result"], row["origin"], row["role"]) == (False, False, None, "suggested by the app", "")
        assert row["svg"].lstrip().startswith("<") and "M  END" in row["molblock"]
        assert example.result(row["id"]) is None and example.predicted(row["id"], example.selected_spectrum()) == []
    assert pool["name"] == "C15H14O4" and unlikely["name"] == "Ketone reduction product" and (pool["marker"], unlikely["marker"]) == (5, 6)
    assert pool["note"] == ("Loss of the methyl group. Proposed for: NMR signals no listed compound explains. "
                            "NMR: found (3 of 4 predicted HSQC signals have a peak).")
    assert unlikely["note"] == "A hydride source reduces the ketone."

    example.select_structure(pool["id"])
    kept = example.keep_structure(pool["id"])   # it joins the list under a new id, with its note and its marker
    row = next(row for row in example.structures() if row["id"] == kept)
    assert kept != pool["id"] and example.selected_structure() == kept
    assert (row["listed"], row["kept"], row["marker"], row["note"], row["origin"]) == (True, True, 5, pool["note"], "suggested by the app")
    assert row["result"]["word"] == "Not checked" and row["result"]["stale"]   # compared at the next analysis
    with pytest.raises(ValueError):
        example.set_structure_role(unlikely["id"], "product")   # a suggestion has no role until it is kept

    changed = heard(example.changed)
    example.remove_structures([unlikely["id"]])   # dismissed for good
    assert changed == [("structures",)] and len(example.structures()) == 6
    assert headless.suggest_structures(example.controller, example._screen(), checklist) == (0, 0)   # one is listed now, one dismissed
    assert example.keep_structure(next(row["id"] for row in example.structures() if row["name"] == "Water"))   # a listed one is only marked kept


def test_the_internal_standard_and_the_compound_set_to_1(app, example):
    assert "Mesitylene" in [item["name"] for item in example.internal_standards()] and example.internal_standard() == ""
    listed = example.set_internal_standard("Mesitylene")
    row = next(item for item in example.structures() if item["id"] == listed)
    assert (row["name"], row["origin"], row["kept"], row["listed"]) == ("Mesitylene", "drawn", True, True)
    assert example.internal_standard() == "Mesitylene"
    with pytest.raises(ValueError):
        example.set_internal_standard("Table salt")
    assert example.set_internal_standard("") is None and example.internal_standard() == ""
    assert listed in [item["id"] for item in example.structures()]   # the structure stays until the chemist removes it
    example.remove_structure(listed)

    isomer = next(item["id"] for item in example.structures() if item["name"].startswith("DMC-1"))
    assert example.ratio_standard() == {"id": None, "suggested_id": None, "analysis_id": None, "reply_id": None}
    changed = heard(example.changed)
    example.set_ratio_standard(isomer)
    assert example.ratio_standard()["id"] == isomer and changed.count(("results",)) == 1
    deadline = time.monotonic() + 60
    while changed.count(("results",)) < 2:   # the amounts are measured again on a worker thread
        assert time.monotonic() < deadline
        app.processEvents()
        time.sleep(.01)
    assert example.result(isomer)["ratio"] == pytest.approx(1.)
    example.set_ratio_standard("")   # the session's word for "none", like None
    assert example.ratio_standard()["id"] is None


def test_a_compounds_measured_shifts_are_kept_listed_and_removed(example, monkeypatch):
    """The library of kept shifts is on this computer (a temporary folder in tests), outside the experiment."""
    from reactionnmr import measured_library
    isomer = next(item for item in example.structures() if item["name"].startswith("DMC-1"))
    assert example.kept_compounds() == [] and example.result(isomer["id"])["keepable"] is False
    assert example.result(isomer["id"])["kept_shifts"] is None
    assert example.keep_shifts(isomer["id"]) is None   # the comparison gave it fewer than two HSQC peaks: nothing to keep

    candidate = example.store.get("candidate", isomer["id"])
    molecule = example.store.get("molecule", candidate["molecule_id"])
    entry = {"method": measured_library.METHOD, "id": "kept-1", "identity_key": molecule["identity_key"], "name": "DMC-1",
             "smiles": isomer["smiles"], "molblock": molecule["molblock"], "charged": False, "solvent": "methanol",
             "carried_solvent": None, "carbons": {"1": 192.3, "3": 129.7}, "hydrogens": {"1": [10.02], "3": [7.88, None]},
             "from_analysis": "Tarragon example", "from_spectra": ["HSQC"], "stored_at": "2026-11-21T20:00:00+00:00"}
    monkeypatch.setattr(measured_library, "keep", lambda store, candidate_id: (measured_library.save(entry), entry)[1])
    changed = heard(example.changed)
    kept = example.keep_shifts(isomer["id"])
    assert ("results",) in changed and example.kept_compounds() == [kept]
    assert (kept["id"], kept["name"], kept["solvent"], kept["carbons"], kept["hydrogens"]) == ("kept-1", "DMC-1", "methanol", 2, 2)
    assert kept["candidate_id"] == isomer["id"] and kept["from_analysis"] == "Tarragon example" and kept["from_spectra"] == ["HSQC"]
    example.remove_structure(isomer["id"])
    assert example.kept_compounds()[0]["candidate_id"] is None   # kept on this computer whether or not it is listed here
    example.forget_shifts("kept-1")
    assert example.kept_compounds() == []


def test_the_chemist_adjusts_the_phase_of_a_spectrum_transformed_here(app, session, tmp_path):
    """A spectrum the app transformed keeps its imaginary part, so its phase can be corrected and put back."""
    from reactionnmr.processing import rephase
    imported = heard(session.imported)
    session.import_paths([spectrum_file(tmp_path)])
    (processed,) = wait_for(app, imported)[0]["experiment_ids"]
    assert session.phase(processed) is None   # read as a processed spectrum: nothing to phase
    with pytest.raises(ValueError):
        session.set_phase(processed, 10., 0.)
    x = np.linspace(12, -1, 4096)
    line = 1 / (1 + ((x - 2.1) / .004) ** 2)
    path = tmp_path / "from a fid.json"
    path.write_text(json.dumps({"kind": "1H", "name": "from a fid", "solvent": "CDCl3", "data": line.tolist(),
                                "imaginary": (line * (x - 2.1) / .004).tolist(),
                                "axes": [{"isotope": "1H", "values": x.tolist(), "frequency_mhz": 400.0}]}), encoding="utf-8")
    session.import_paths([path])
    (spectrum,) = wait_for(app, imported, 2)[0]["experiment_ids"]
    read = session.phase(spectrum)
    assert (read["zero"], read["first"]) == (0., 0.) and read["real"].shape == read["imaginary"].shape == (4096,)
    before = session.spectrum(spectrum)["data"].copy()
    changed = heard(session.changed)
    session.set_phase(spectrum, 40., -15.)
    assert {("spectra",), ("results",)} <= set(changed)
    turned = session.phase(spectrum)
    assert (turned["zero"], turned["first"]) == (40., -15.) and np.array_equal(turned["real"], read["real"])   # the stored parts are untouched
    after = session.spectrum(spectrum)["data"]
    wanted = rephase(read["real"], read["imaginary"], 40., -15.)
    assert not np.allclose(after, before) and abs(after.max() - wanted.max()) < .05 * abs(wanted).max()   # what is shown is the turned spectrum
    session.set_phase(spectrum, 0., 0.)
    assert np.allclose(session.spectrum(spectrum)["data"], before) and session.phase(spectrum)["zero"] == 0.


def test_amounts_saved_by_an_earlier_version_are_measured_again_on_opening(app, example):
    """An experiment that had ratios keeps having them after the way they are measured changed, without a whole analysis."""
    isomer = next(row["id"] for row in example.structures() if row["name"].startswith("DMC-1"))
    assert example.result(isomer)["ratio"] == pytest.approx(.20, abs=.02)   # as the example ships
    path = example.path
    for record in example.store.list("tube-amounts"):
        example.store.put("tube-amounts", dict(record, input_hash="an earlier key", method="tube-amounts-v1", tubes=[]))
    example.close()
    again = Session(path)
    try:
        changed = heard(again.changed)
        assert again.result(isomer)["ratio"] is None   # asked for once; measured on the worker thread
        wait_for(app, changed)
        assert changed == [("results",), ("assignments",)] and again.result(isomer)["ratio"] == pytest.approx(.20, abs=.02)
    finally:
        again.close()


def test_cosy_is_part_of_the_analysis_and_can_be_laid_over_the_map(session):
    """Every listed compound's predicted COSY cross-peaks are compared with the measured COSY: an evidence line says
    how many were seen, ``predicted`` says which, and the seen ones are the app's assignments on the two carbons."""
    from rdkit import Chem
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    store, controller = session.store, session.controller
    ethanol = session.add_structure("CCO", name="Ethanol")   # CH3 1.2 / 18, CH2 3.7 / 58, OH 2.5
    candidate = store.get("candidate", ethanol)
    molecule = store.get("molecule", candidate["molecule_id"])
    expanded = Chem.AddHs(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))
    protons = [{"shift_ppm": {0: 1.2, 1: 3.7, 2: 2.5}[atom.GetNeighbors()[0].GetIdx()],
                "atom_ids": [f"{molecule['atom_ids'][atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
               for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 1]
    carbons = [{"shift_ppm": shift, "atom_ids": [molecule["atom_ids"][index]]} for index, shift in ((0, 18.), (1, 58.))]
    store.put("prediction", {"candidate_id": ethanol, "molecule_id": molecule["id"], "status": "completed", "provider": "Made up",
                             "bundle": {"accepted_solvent": "chloroform", "resonances": {"1H": protons, "13C": carbons}}})
    h, c = np.linspace(8, 0, 401), np.linspace(100, 0, 401)

    def spots(x, y, peaks, widths):
        return sum(height * np.exp(-((x[None, :] - a) / widths[0]) ** 2 - ((y[:, None] - b) / widths[1]) ** 2) for a, b, height in peaks)

    def axis(isotope, values):
        return {"isotope": isotope, "values": values, "frequency_mhz": 400 if isotope == "1H" else 100, "reference_convention": "TMS"}

    controller.add_experiment({"kind": "HSQC", "name": "HSQC", "solvent": "CDCl3", "axes": [axis("1H", h), axis("13C", c)],
                               "data": spots(h, c, ((1.2, 18., 1.), (3.7, 58., 1.)), (.035, .35))})
    cosy = controller.add_experiment({"kind": "COSY", "name": "COSY", "solvent": "CDCl3", "axes": [axis("1H", h), axis("1H", h)],
                                      "data": spots(h, h, ((1.2, 1.2, 1.), (3.7, 3.7, 1.), (3.7, 1.2, .3), (1.2, 3.7, .3)), (.03, .03))})["id"]
    store.put("spectral-screen", compute_screen(store, capture_screen_inputs(store)))   # the step of the chain
    session._changed("spectra", "results")

    (predicted,) = session.predicted(ethanol, cosy)
    assert (predicted["ppm"], predicted["ppm2"], predicted["atom_ids"]) == (3.7, 1.2, [0, 1])   # the CH2 and CH3 hydrogens, by their carbons
    assert predicted["seen"] == {"ppm": pytest.approx(3.7, abs=.03), "ppm2": pytest.approx(1.2, abs=.03)}
    evidence = {entry["kind"]: entry for entry in session.result(ethanol)["evidence"]}
    assert evidence["COSY"]["text"] == ("1 of 1 predicted COSY cross-peaks have a peak nearby. A cross-peak missing from this "
                                        "spectrum does not count against a compound.") and evidence["COSY"]["experiment_id"] == cosy
    (matched,) = session.assignments(experiment_id=cosy)
    assert (matched["by"], matched["candidate_id"], matched["atom_ids"], matched["isotopes"]) == ("app", ethanol, [0, 1], ["1H", "1H"])
    assert matched["peak"] == predicted["seen"]
    hsqc = next(item["id"] for item in session.experiments() if item["kind"] == "HSQC")
    assert all(item["seen"] for item in session.predicted(ethanol, hsqc)) and len(session.predicted(ethanol, hsqc)) == 2


def test_a_spectrum_is_moved_to_another_timepoint_and_says_where_it_came_from(app, example, tmp_path):
    """See the file names, and sort the spectra into timepoints. Moving one makes earlier results out of date."""
    own, structure = example.selected_timepoint(), example.structures()[0]["id"]
    path = exported(example, tmp_path)
    imported = heard(example.imported)
    example.import_paths([path], role="after workup")
    added = wait_for(app, imported)[0]
    later, (spectrum,) = added["timepoint_id"], added["experiment_ids"]
    row = next(item for item in example.experiments() if item["id"] == spectrum)
    assert row["source_name"] == path.name and row["source_path"] == str(path)
    example.store.put("experiment", dict(example.store.get("experiment", spectrum), source_name="Run-1-30min/1"))
    example._changed("spectra")   # a reader's own name for the spectrum comes before the last part of its path
    assert next(item for item in example.experiments() if item["id"] == spectrum)["source_name"] == "Run-1-30min/1"
    first, *maps = example.experiments(own)
    assert first["source_name"] == first["source_path"] == "DMCfr_1HNMR_Batch6_1.50mg_200uL.jdf"   # the example keeps no folder
    assert example.result(structure, own)["stale"] is False
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})

    changed = heard(example.changed)
    assert example.move_spectrum(spectrum, own) == spectrum
    assert {("timepoints",), ("spectra",), ("results",)} <= set(changed)
    assert [item["id"] for item in example.experiments(own)] == [first["id"], *(item["id"] for item in maps), spectrum]
    assert example.experiments(later) == []
    assert example.result(structure, own)["stale"] is True   # the reaction timepoint now holds another spectrum
    assert example.spectrum(spectrum)["experiment"]["sample_relation"] == "same_sample" and len(example.peaks(spectrum)) == 1
    assert example.move_spectrum(spectrum, own) == spectrum   # already there: nothing to do
    example.move_spectrum(first["id"], later)   # the selected spectrum leaves the selected timepoint: the selection follows
    assert example.selected_spectrum() == maps[0]["id"] and [item["id"] for item in example.experiments(later)] == [first["id"]]
    with pytest.raises(ValueError):
        example.move_spectrum(spectrum, "no such timepoint")


def test_an_lcms_run_moves_between_timepoints(session):
    """The reaction timepoint's run lives in the settings and another timepoint's in its own record: a move converts it."""
    own = session.selected_timepoint()
    after, third = session.add_timepoint("After workup", "after workup"), session.add_timepoint("2 h")
    session.store.put("settings", dict(session.store.list("settings")[-1] if session.store.list("settings") else {"id": "project-policy"},
                                       lcms_source="crude.rslt", lcms_path="C:/runs/crude.rslt", lcms_peaks=[], observed_mz=[163.1], ms_polarity="+"))
    session._changed("spectra")
    (run,) = [item for item in session.experiments() if item["kind"] == "LC-MS"]
    assert (run["id"], run["timepoint_id"], run["source_name"], run["source_path"]) == (LCMS_ID, own, "crude.rslt", "C:/runs/crude.rslt")
    moved = session.move_spectrum(LCMS_ID, after)
    (run,) = [item for item in session.experiments() if item["kind"] == "LC-MS"]
    assert moved != LCMS_ID and (run["id"], run["timepoint_id"], run["source_name"]) == (moved, after, "crude.rslt")
    assert session.setting("observed_mz") is None and session.setting("lcms_source") is None   # its masses went with it
    assert session.move_spectrum(moved, third) == moved
    assert session.move_spectrum(moved, own) == LCMS_ID and session.setting("observed_mz") == [163.1]
    session.store.put("lcms-run", {"id": "second", "sample_id": after, "lcms_source": "washed.rslt", "lcms_peaks": []})
    with pytest.raises(ValueError):
        session.move_spectrum("second", own)   # the reaction timepoint has its run already


def test_the_compounds_the_ratios_can_be_relative_to(app, unjudged):
    """One read for "Amounts relative to": what can be chosen, in order, what is 1 now, and a chosen compound that is not found."""
    from reactionnmr import tubes
    example = unjudged

    def measured_with(candidate_id):
        """The read once the background measurement with this compound set to 1 has arrived."""
        example.set_ratio_standard(candidate_id)
        deadline = time.monotonic() + 120
        while not ((example._amounts() or {}).get("standard_id") == candidate_id):
            assert time.monotonic() < deadline
            app.processEvents()
            time.sleep(.01)
        return example.ratio_references()

    assert example.ratio_references()["current"] is None and example.ratio_references()["note"] == ""   # not measured yet
    tubes.compute(example.store)
    example._changed("results")
    read = example.ratio_references()
    names = {row["id"]: row["name"] for row in example.structures()}
    assert [(item["group"], item["name"], item["measured"]) for item in read["choices"]] == [
        ("starting material", "N-sulfinyl-p-toluenesulfonamide", True), ("starting material", "cyclobutanecarboxylic acid", False),
        ("starting material", "4-phenylbutan-2-ol", False), ("reagent", "triphenylphosphine", False),
        ("reagent", "diisopropyl azodicarboxylate", False), ("reagent", "N,N-diisopropylethylamine", False),
        ("product", "N-alkyl N-tosyl amide", True), ("found", "Phosphine oxide", True), ("found", "Reduced azodicarboxylate", True),
        ("found", "O-alkyl N-tosyl imidate, (R*)", True), ("found", "Water", False),
        ("other", "N-(4-phenylbutan-2-yl)cyclobutanecarboxamide", True), ("other", "N-(3-phenylpropyl)cyclobutanecarboxamide", True),
        ("other", "O-alkyl N-tosyl imidate of the primary alcohol", True), ("other", "O-propyl N-tosyl cyclobutanecarboximidate", True),
        ("other", "1,4-di-tert-butylbenzene (standard)", True)]
    assert names[read["current"]["id"]] == "N-alkyl N-tosyl amide" and read["current"]["by"] == "intended product" and read["note"] == ""
    by_name = {item["name"]: item for item in read["choices"]}
    undecided = "N-(3-phenylpropyl)cyclobutanecarboxamide"
    assert by_name["Phosphine oxide"]["word"] == "Found" and by_name[undecided]["word"] == "Possibly"

    read = measured_with(by_name[undecided]["id"])   # set to 1 on purpose: it is Possibly, not Found
    assert read["current"] == {"id": by_name[undecided]["id"], "by": "chosen"}
    assert read["note"].startswith(f"{undecided} is set to 1; its word in the analysis is Possibly.")
    product = next(row["result"] for row in example.structures() if row["name"] == "N-alkyl N-tosyl amide")
    assert product["ratio"] == pytest.approx(1 / 2.86, rel=.05)   # against the 2.86 of the set compound per the product
    assert f"against {undecided} = 1 (the compound you set to 1, whose word in the analysis is Possibly)." in product["ratio_text"]

    read = measured_with(by_name["triphenylphosphine"]["id"])   # found, but with no ¹H signal of its own to integrate
    assert read["current"]["by"] == "intended product" and read["note"] == (
        f"triphenylphosphine could not be used as the compound set to 1 in this timepoint, so the ratios here are "
        f"relative to {names[read['current']['id']]}. The compound set to 1 has no signal to integrate: its HSQC cross-peak "
        "is not seen, or another compound predicts that peak better.")

    drawn = example.add_structure("ClC(Cl)Cl", "Chloroform")   # drawn a moment ago: no shifts predicted for it yet
    example.set_structure_role(drawn, "reagent")
    read = measured_with(drawn)
    assert read["current"]["by"] == "intended product" and read["note"] == (
        f"Chloroform could not be used as the compound set to 1 in this timepoint, so the ratios here are relative to "
        f"{names[read['current']['id']]}. A compound added after the last analysis is measured after the next one.")


def test_dismissing_a_compound_keeps_the_others_ratios_until_the_next_analysis(app, example):
    """The amounts measure from the comparison the window shows: the last one, while the list changed since."""
    from reactionnmr import tubes
    names = {row["name"].split(" (")[0]: row["id"] for row in example.structures()}
    before = tubes.compute(example.store)["tubes"][0]
    assert before["reference"] == {"id": names["DMC-2"], "by": "largest found compound"}
    example.remove_structure(names["Methanol"])
    assert example.result(names["DMC-1"])["stale"] is True
    after = tubes.compute(example.store)["tubes"][0]
    assert after["reference"] == before["reference"]
    amounts = {row["id"]: row["amount"] for row in after["measured"]["rows"] if row["amount"] is not None}
    assert set(amounts) == {names[name] for name in ("DMC-1", "DMC-2", "Water", "Long-chain hydrocarbon")}

    example.remove_structure(names["Water"])   # the window measures them again by itself, in the background

    def measured():
        return {row["id"] for tube in (example._amounts() or {}).get("tubes", []) for row in (tube.get("measured") or {}).get("rows", [])}

    deadline = time.monotonic() + 60
    while names["Water"] in measured() or not measured():   # until then the earlier ratios stay shown, not blanks
        assert time.monotonic() < deadline
        app.processEvents()
        time.sleep(.01)
    assert example.result(names["DMC-2"])["ratio"] == pytest.approx(1)
    assert example.result(names["DMC-1"])["ratio"] is not None


def test_a_spectrum_is_removed_and_one_read_twice_is_not_added_again(app, example, tmp_path):
    """A spectrum can be deleted; one ¹³C file had been read twice into one timepoint."""
    own = example.selected_timepoint()
    first, *maps = [item["id"] for item in example.experiments(own)]
    path = exported(example, tmp_path)
    imported = heard(example.imported)
    example.import_paths([path], timepoint_id=own)   # the same spectrum again, into the same timepoint
    added = wait_for(app, imported)[0]
    assert added["experiment_ids"] == [] and [item["id"] for item in example.experiments(own)] == [first, *maps]
    assert added["notes"] == ["crude again.json: its 1H spectrum is already in this timepoint (read from "
                              "DMCfr_1HNMR_Batch6_1.50mg_200uL.jdf), so it was not added again."]

    later = example.add_timepoint("After workup", "after workup")
    example.import_paths([path], timepoint_id=later)   # the same file into another timepoint is a spectrum of its own
    (spectrum,) = wait_for(app, imported, count=2)[0]["experiment_ids"]
    example.select_timepoint(later)
    example.select_spectrum(spectrum)
    example.add_peak(spectrum, {"ppm": 3.8, "ppm2": None})
    other = spectrum_file(tmp_path, "second", "13C")
    example.import_paths([other], timepoint_id=later)
    (neighbour,) = wait_for(app, imported, count=3)[0]["experiment_ids"]
    example.select_spectrum(neighbour)
    example.remove_spectrum(neighbour)   # the last one of the timepoint: the one before it is selected
    assert example.selected_spectrum() == spectrum
    assert example.result(example.structures()[0]["id"], own)["stale"] is False
    changed = heard(example.changed)
    example.remove_spectrum(spectrum)
    assert {("timepoints",), ("spectra",), ("results",)} <= set(changed)
    assert example.experiments(later) == [] and example.selected_spectrum() == ""
    assert not [record for record in example.store.list("picked-peak") if record["experiment_id"] == spectrum]
    assert example.result(example.structures()[0]["id"], own)["stale"] is False   # the reaction timepoint's spectra are unchanged
    assert path.exists()   # the file is not touched
    for spectrum in maps:
        example.remove_spectrum(spectrum)
    with pytest.raises(ValueError, match="only spectrum"):
        example.remove_spectrum(first)   # an analysis needs one there


def test_an_lc_integration_and_picked_peaks_are_kept_moved_and_removed_with_their_run(session):
    """The LC viewer keeps the chemist's integration of each trace through these calls (it used a setting before), and
    the peaks picked on its traces."""
    own = session.selected_timepoint()
    settings = session.store.list("settings")[-1] if session.store.list("settings") else {"id": "project-policy"}
    state = {"points": [[1.0, 0.0], [2.0, 0.1]], "edited": True}
    session.store.put("settings", dict(settings, lcms_source="crude.rslt", lcms_peaks=[], observed_mz=[163.1],
                                       lc_integration={LCMS_ID: {"DAD1E": state}}))   # kept by the viewer's stand-in
    session._changed("spectra")
    assert session.lc_integration(LCMS_ID, "DAD1E") == state and session.setting("lc_integration") is None   # made a record
    changed = heard(session.changed)
    session.set_lc_integration(LCMS_ID, "array 277 nm", {"points": [], "edited": True})
    assert ("lc integration",) in changed and session.lc_integration(LCMS_ID, "array 277 nm") == {"points": [], "edited": True}
    assert session.lc_integrations(LCMS_ID) == {"DAD1E": state, "array 277 nm": {"points": [], "edited": True}}
    picked = session.add_lc_peaks(LCMS_ID, [{"trace": "DAD1E", "minutes": 2.0, "height": 120.}, {"trace": "+ mass spectrum",
                                                                                                    "minutes": 2.0, "height": 4e5, "mz": 163.1}])
    assert ("lc peaks",) in changed and [(pick["trace"], pick["mz"]) for pick in session.lc_peaks(LCMS_ID)] == [
        ("DAD1E", None), ("+ mass spectrum", 163.1)]
    later = session.add_timepoint("After workup", "after workup")
    moved = session.move_spectrum(LCMS_ID, later)
    assert session.lc_integration(moved, "DAD1E") == state and session.lc_integration(LCMS_ID, "DAD1E") is None
    assert {pick["id"] for pick in session.lc_peaks(moved)} == set(picked) and session.lc_peaks(LCMS_ID) == []
    session.remove_lc_peaks(picked[:1])
    assert [pick["mz"] for pick in session.lc_peaks(moved)] == [163.1]
    session.set_lc_integration(moved, "array 277 nm", None)   # back to the app's
    assert session.lc_integration(moved, "array 277 nm") is None
    session.remove_spectrum(moved)
    assert session.store.list("lc-integration") == session.store.list("lc-picked-peak") == [] and own == session.selected_timepoint()


def test_clearing_the_analysis_takes_out_what_it_made_keeps_the_chemists_work_and_can_be_undone(app, reaction):
    from reactionnmr.comparison import load_state
    from reactionnmr.processed_spectra import shift_reference
    from reactionnmr.ui.workbench.session import ANALYSIS_KINDS, CACHE_KINDS, CHEMIST_KINDS, CLEARED
    store, spectrum = reaction.store, reaction.selected_spectrum()
    listed = reaction.structures()
    theirs_before = {row["id"] for row in listed if row["kept"] and row["origin"] != "conditions"}   # the scheme's, the drawn, the kept
    app_listed = {row["id"] for row in listed} - theirs_before     # what the app, a consultation and the Full analysis listed
    assert {row["id"] for row in listed if row["role"] or row["origin"] == "drawn"} <= theirs_before
    assert {"Phosphine oxide", "Ir(ppy)2(dtbbpy)PF6", "Alcohol oxidation product"} <= {row["name"] for row in listed if row["id"] in app_listed}
    shift_reference(store, spectrum, [.05], "Made-up re-referencing by the analysis.")
    consulted = reaction.add_structure("CCCCO", "made-up proposal", origin="suggested by the consultation")
    detailed = reaction.add_structure("c1ccncc1", "made-up report compound", origin="suggested by the detailed analysis")
    drawn = reaction.add_structure("CCO", "made-up drawing")
    kept = reaction.keep_structure(reaction.add_structure("CCCCCO", "made-up kept", origin="suggested by the consultation"))
    redrawn = reaction.add_structure("CC(C)O", "made-up", origin="suggested by the consultation")
    assert reaction.add_structure("CC(C)O", "made-up drawn after") == redrawn     # one compound, now with the chemist's source
    assigned = reaction.add_structure("CC#N", "made-up assigned", origin="suggested by the app")
    reaction.assign(spectrum, {"ppm": 2.0, "ppm2": None}, assigned, [0])
    reaction.add_peak(spectrum, {"ppm": 2.1, "ppm2": None})
    reaction.set_nmr_integrals(spectrum, {"regions": [{"low": 2.0, "high": 2.2}], "reference": 0, "value": 3})
    reaction.set_setting("sample_type", "fraction")
    for kind in ANALYSIS_KINDS:      # one made-up record of every kind an analysis makes (bare: nothing reads them before the clear)
        store.put(kind, {"id": f"made-up {kind}"})
    theirs ={kind: store.list(kind) for kind in CHEMIST_KINDS if kind != "analysis"}
    cached = {kind: store.list(kind) for kind in CACHE_KINDS}
    before = {kind: {record["id"] for record in store.list(kind)} for kind in (*ANALYSIS_KINDS, "candidate")}
    assert reaction.can_clear() and not reaction.can_undo_clear()

    changed = heard(reaction.changed)
    assert reaction.clear_analysis() > 0
    assert {"structures", "results"} <= {kind for kind, in changed}
    assert all(store.list(kind) == [] for kind in ANALYSIS_KINDS)
    assert {row["id"] for row in reaction.structures()} == theirs_before | {drawn, kept, redrawn, assigned}
    assert not {consulted, detailed} & {row["id"] for row in reaction.structures()} and app_listed.isdisjoint(
        row["id"] for row in reaction.structures())
    assert all(row["result"] is None for row in reaction.structures()) and reaction.story() == []   # no verdict words
    assert load_state(store, spectrum)["processing"]["solvent_shift"] is None                     # the analysis's move is off
    assert {kind: store.list(kind) for kind in CHEMIST_KINDS if kind != "analysis"} == theirs
    assert all({record["id"] for record in cached[kind]} <= {record["id"] for record in store.list(kind)} for kind in CACHE_KINDS)
    assert not reaction.can_clear() and reaction.can_undo_clear() and reaction.clear_analysis() == 0

    reaction.undo_clear()
    assert {kind: {record["id"] for record in store.list(kind)} for kind in before} == before
    assert load_state(store, spectrum)["processing"]["solvent_shift"]["ppm"] == [.05]
    for kind in ANALYSIS_KINDS:
        store.delete(kind, f"made-up {kind}")
    assert any(row["result"] for row in reaction.structures())      # the reaction's own comparison is back
    assert not reaction.store.list(CLEARED) and not reaction.can_undo_clear()


def test_a_clear_waits_for_a_running_analysis_and_is_undone_only_until_the_next_one(app, example, monkeypatch):
    from reactionnmr import headless
    from reactionnmr.ui.workbench import runner
    from reactionnmr.ui.workbench.session import CLEARED
    started = threading.Event()

    def chain(store, controller, progress=None, cancelled=None, say=print, **_):
        started.set()
        if not cancelled.wait(30):
            return "never stopped"
        raise headless.Cancelled()

    monkeypatch.setattr(runner, "analyse", chain)
    failed = heard(example.failed)
    example.analyse()
    assert started.wait(30) and not example.can_clear()
    with pytest.raises(ValueError, match="Stop the analysis"):
        example.clear_analysis()
    example.cancel()
    wait_for(app, failed)
    assert example.clear_analysis() > 0 and example.can_undo_clear()
    example.store.put("detailed-analysis", {"id": "made-up run after the clear"})   # a report made since: nothing to put back over it
    assert not example.can_undo_clear()
    example.store.delete("detailed-analysis", "made-up run after the clear")
    assert example.can_undo_clear()
    example.analyse()
    assert not example.store.list(CLEARED) and not example.can_undo_clear()
    with pytest.raises(ValueError):
        example.undo_clear()
    example.cancel()
    wait_for(app, failed, 2)


def test_the_consultation_s_word_leads_where_the_rule_is_undecided_and_clear_and_undo_carry_it(example):
    """Claude decides the undecided: the session's result, the flask and the screens read the judged word."""
    from reactionnmr import consult
    grease = next(item["id"] for item in example.structures() if item["name"].startswith("Long-chain hydrocarbon"))   # undecided
    plain = example.result(grease)
    assert plain["word"] == "Possibly" and "source" not in plain   # no consultation: as before
    example.store.put("consultation", {"id": "look", "created_at": "2026-11-24T12:00:00", "judged": [
        {"candidate_id": grease, "label": "C5", "word": "Likely", "amount": .3, "why": "its 1.28 m", "rule": "Possibly"}]})
    example._changed("consultation")   # as the consultation's record arrives
    led = example.result(grease)
    assert (led["word"], led["source"], led["rule_word"], led["ratio"]) == ("Likely", consult.SOURCE_REPLY, "Possibly", plain["ratio"])
    row = next(row for row in example.composition()["rows"] if row["id"] == grease)
    assert row["word"] == "Likely" and row["source"] == consult.SOURCE_REPLY and row["source_note"].startswith("The LLM's reading")
    assert example.clear_analysis() > 0 and example.result(grease) is None
    example.undo_clear()
    assert example.result(grease)["word"] == "Likely"   # the consultation's record comes back with the analysis


def test_unticking_the_selected_compound_takes_its_marks_off_the_spectra(example):
    """Unticking a compound takes its annotations off the spectra, also when it is the selected one. The selected
    compound's marks are drawn whether it is ticked or not, so unticking it also ends its selection."""
    first, second = [row["id"] for row in example.structures() if row["listed"]][:2]
    example.select_structure(first)
    example.set_shown(second, False)
    assert example.selected_structure() == first        # another compound's tick does not touch the selection
    example.set_shown(first, False)
    assert example.selected_structure() == ""
    example.select_structure(first)                      # a click still shows an unticked compound
    assert example.selected_structure() == first
    example.set_shown(first, True)
    assert example.selected_structure() == first


def test_the_sample_button_says_what_the_analyzed_sample_is_in_words_no_section_uses(session):
    from reactionnmr.ui.workbench.sample_type import SampleTypeButton
    button = SampleTypeButton(session)
    assert button.text() == "Sample: crude" and [action.text() for action in button.menu().actions()] == ["Crude", "Purified", "Fraction", "Isolation"]
    session.set_setting("sample_type", "pure")
    assert button.text() == "Sample: purified" and "Purified: The main compound and its share" in button.toolTip()


def test_the_analysis_by_itself_waits_for_a_pause_in_the_chemists_input(app, example, monkeypatch):
    """Its reads and the window's update held a pan 40-140 ms mid-drag: they wait until no mouse, wheel or key input
    has come for ``IDLE_S``, and a stop ends the wait."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QWidget
    monkeypatch.setattr(type(example), "IDLE_S", .4)
    widget, done, stop = QWidget(), [], threading.Event()
    threading.Thread(target=lambda: (example._wait_idle(stop), done.append(time.monotonic())), daemon=True).start()
    moving = time.monotonic() + 1.
    while time.monotonic() < moving:   # input for a second: no update meanwhile
        QApplication.sendEvent(widget, QMouseEvent(QEvent.Type.MouseMove, QPointF(5, 5), QPointF(5, 5), Qt.MouseButton.NoButton,
                                                   Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        app.processEvents()
        time.sleep(.05)
    assert not done
    deadline = time.monotonic() + 3
    while not done and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert done and done[0] - moving >= .3
    stopped = []
    threading.Thread(target=lambda: (example._wait_idle(stop), stopped.append(True)), daemon=True).start()
    stop.set()
    deadline = time.monotonic() + 2
    while not stopped and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert stopped


def test_a_window_the_chemist_drew_leads_over_claudes_amount_in_the_unit_shown():
    """The drag overrides Claude's amounts too. The app's ratios are against its own unit
    (the product here); the Analysis shows amounts per mole of the standard, so the app's ratio is put in that unit."""
    def row(identifier, amount, drawn=False):
        return {"id": identifier, "amount": amount, "low": amount * .9, "high": amount * 1.1,
                "signals": [{"set_by": "chemist"} if drawn else {}]}
    tube = {"reference": {"id": "product", "by": "intended product"},
            "measured": {"rows": [row("product", 1.), row("standard", .5), row("side", .2, drawn=True), row("other", .4)]}}
    standard = {"id": "standard", "factor": 2., "by": "chosen"}
    claude = {"ratio": .3, "low": .3, "high": .3, "analysis": {"covers": 1, "low": .3, "high": .3}}
    names = {"standard": "Mesitylene"}.get
    lead = _drawn_lead(claude, "side", tube, standard, names)
    assert lead["ratio"] == pytest.approx(.4) and lead["low"] == pytest.approx(.36) and lead["ratio_by"] == "drawn"
    assert lead["analysis"]["low"] == pytest.approx(.36) and lead["ratio_reference"] == standard
    assert lead["ratio_text"] == "Measured by the app over the window you drew: 0.4 per mole of Mesitylene; the LLM's: 0.3."
    assert _drawn_lead(claude, "other", tube, standard, names) is claude   # no window drawn for it or its unit
    tube["measured"]["rows"][1]["signals"] = [{"set_by": "chemist"}]       # the unit's window: every row follows
    assert _drawn_lead(claude, "other", tube, standard, names)["ratio"] == pytest.approx(.8)
    tube["measured"]["rows"][1]["amount"] = None                           # no app amount for the unit: Claude's stays
    assert _drawn_lead(claude, "side", tube, standard, names) is claude


def test_a_stored_drawing_the_app_piled_up_is_shown_laid_out_again():
    """Drawing collisions are avoided. An experiment made before structures.layout keeps
    the old, piled-up drawing of a complex typed as SMILES; the cards show it laid out again, atoms in their order.
    A chemist's own drawing is shown as drawn."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from reactionnmr.adapters.structures import faults
    smiles = "CC(C)(C)c1cc[n+]2c(c1)-c1cc(C(C)(C)C)cc[n+]1[Ir-3]213(c2ccccc2-c2cccc[n+]12)c1ccccc1-c1cccc[n+]13"
    piled = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(piled)
    old = Chem.MolToMolBlock(piled)
    assert faults(Chem.MolFromMolBlock(old, removeHs=False)) > 0
    shown = Chem.MolFromMolBlock(_shown_molblock({"molblock": old, "source_format": "smiles"}), removeHs=False)
    assert faults(shown) == 0
    assert [atom.GetSymbol() for atom in shown.GetAtoms()] == [atom.GetSymbol() for atom in piled.GetAtoms()]
    assert _shown_molblock({"molblock": old, "source_format": "mol"}) == old


def test_the_apps_marks_wait_until_the_chemist_runs_quick_or_full_analysis(example, app_marks_shown, monkeypatch):
    """When the app's analysis runs by itself it draws nothing on the spectra, until the user runs an analysis
    mode. The shipped example was analyzed by the app alone: its
    matches, the owners they color and the ratio windows are kept back, the chemist's own assignment shows, and the
    words stay. A consultation that answered (Quick analysis) or a saved Analysis (Full analysis) brings the marks back;
    from then on the assignments on the timepoint it judged are that analysis's alone, not the app's matches,
    and this made-up one recorded none."""
    monkeypatch.setattr(Session, "app_marks_shown", app_marks_shown)   # the rule itself, not the tests' stand-in
    spectrum, structure = example.selected_spectrum(), example.structures()[0]["id"]
    measured = {"tubes": [{"experiment_id": spectrum, "sample_id": example.selected_timepoint(), "reference": {},
                           "measured": {"rows": [], "unit_area": 1.}}]}   # amounts measured on the spectrum

    def windows():
        example._cache["amounts"] = measured
        return example.ratio_evidence(spectrum)
    assert not example.app_marks_shown()
    assert example.assignments() == [] and windows() is None
    assert {item["kind"] for item in example.signal_owners(spectrum)} == {"open"}
    assert any(row["result"] and row["result"]["word"] for row in example.structures() if row["listed"])   # the words stay
    aromatic = min((item["position"][0] for item in example.signal_owners(spectrum)), key=lambda ppm: abs(ppm - 6.8))
    made = example.assign(spectrum, {"ppm": aromatic, "ppm2": None}, structure, [3])
    assert [item["id"] for item in example.assignments()] == [made]
    assert {(item["kind"], item["owner"]) for item in example.signal_owners(spectrum) if item["kind"] != "open"} == {("compound", structure)}
    example.store.put("consultation", {"id": "explained", "created_at": "2026-12-04T12:00:00", "status": "answered",
                                       "kind": "explanation", "formation": {}})
    example._changed("consultation")
    assert not example.app_marks_shown()   # how one compound forms is no analysis mode
    example.store.put("consultation", {"id": "look", "created_at": "2026-12-04T12:01:00", "status": "answered", "kind": "first look"})
    example._changed("consultation")
    assert example.app_marks_shown()
    assert {item["by"] for item in example.assignments()} == {"chemist"} and windows()["compounds"] == []
    owners = example.signal_owners(spectrum)
    assert "medium" in {item["kind"] for item in owners}   # the solvent's lines are still named
    assert {item["owner"] for item in owners if item["kind"] == "compound"} == {structure}   # a compound's only by an assignment
    example.store.delete("consultation", "look")
    example.store.put("detailed-analysis", {"id": "made-up run"})   # Full analysis
    example._changed("results")
    assert example.app_marks_shown() and {item["by"] for item in example.assignments()} == {"chemist"}


def test_after_a_full_analysis_the_marks_are_its_assignments_and_a_signal_is_one_color(reaction):
    """The marks drawn after an analysis are that analysis's. The app's rule matches, one picked line each, got
    easy assignments wrong and marked half a signal. The shipped example
    with a saved Full analysis: every assignment on the timepoint it judged is that analysis's, and every picked line
    inside an assigned range is that compound's. Its analysis named the atoms in words: a mark that has its atoms has
    them from the app's match on that peak (its shape and numbers), and says whose the number is."""
    session = reaction
    names = {row["id"]: row["name"] for row in session.structures()}
    crude = [item["id"] for item in session.experiments(session.selected_timepoint())]
    rows = [item for item in session.assignments() if item["experiment_id"] in crude]
    assert rows and {(item["by"], item["source"]) for item in rows} == {("analysis", "Full analysis")}
    ortho = next(item for item in rows if names.get(item["candidate_id"]) == "Phosphine oxide" and item["experiment_id"] == crude[0]
                 and item["said"] == "P(O)Ph3 ortho, para, meta")
    low, high = ortho["peak"]["range"]   # "7.656 dd", one shift written: the measured multiplet beside it
    assert high - low < .05 and low <= 7.656 <= high
    assert ortho["atom_ids"] == [3, 7, 9, 13, 15, 19] and ortho["numbered_by"] == "app"   # the six ortho CH
    assert all(item["numbered_by"] == "app" for item in rows if item["atom_ids"])
    owners = session.signal_owners(crude[0])
    owned = {names.get(item["owner"]) for item in owners if item["kind"] == "compound"}
    assert "cyclobutanecarboxylic acid" not in owned and "N-alkyl N-tosyl amide" in owned   # Not found in the analysis: no line of it
    for item in rows:   # no signal half colored: each line in a range belongs to a compound assigned that range
        low, high = item["peak"].get("range") or (1, 0)
        shared = {other["candidate_id"] for other in rows if other["peak"].get("range") and other["peak"]["range"][0] <= high
                  and other["peak"]["range"][1] >= low}
        inside = [line for line in owners if low <= line["position"][0] <= high and line["kind"] in ("compound", "open")]
        assert all(line["kind"] == "compound" and line["owner"] in shared for line in inside)


def test_an_lc_peak_is_the_chemists_then_the_analysis_s_then_the_apps_mass_match():
    """The LC peaks as well: a peak a Quick or Full analysis gave a structure is marked as that
    structure ahead of the app's own mass match there; the chemist's assignment still leads both."""
    from reactionnmr import lc_table
    row = {"lc": {"retention_time_min": 4.31}, "start": 4.2, "end": 4.4, "time": 4.31, "zone": None}
    fits = {4.31: [{"id": "by mass", "reagent_adduct": False}]}
    told = lc_table.told_of([{"by": "analysis", "candidate_id": "by analysis", "source": "Full analysis", "peak": {"minutes": 4.3, "mz": None}},
                             {"by": "analysis", "candidate_id": "nmr", "source": "Full analysis", "peak": {"ppm": 7.2, "ppm2": None}}])
    listed = {"by mass": 0, "by analysis": 1, "mine": 2}
    assert told == [(4.3, "by analysis", "Full analysis")]
    assert lc_table.compound(row, fits, [], listed) == "by mass"
    assert lc_table.compound(row, fits, [], listed, told) == "by analysis"
    assert lc_table.compound(row, fits, [(4.3, "mine")], listed, told) == "mine"
    assert lc_table.compound(dict(row, start=5., end=5.2, time=5.1), {}, [], listed, told) is None


def test_a_kept_question_reads_its_basis_off_the_window_thread(app, example, monkeypatch):
    """The NMR viewer asks for the kept questions' marks at every drawing of every spectrum, and their basis (the key of
    the comparison inputs) took 2.2 s on the window's thread as a chemist's crude with a kept question opened, and
    again at the first drawing after each pick (2026-12-05, measured on a copy of a real experiment). The first read
    brings it; after a change the last one is given until the reading thread's read arrives with changed("questions")."""
    from reactionnmr import consult, screening_workflow
    spectrum = example.selected_spectrum()
    example.store.put(consult.SIGNALS_KIND, {"id": "asked", "created_at": "2026-12-04T12:00:00", "asked": "what is it?",
                                             "basis": consult.question_basis(example.store),
                                             "chosen": [{"label": "Q1", "experiment_id": spectrum, "signal": {"ppm": 3.8}}]})
    example.keep(example.first_read()())
    window_thread, on_window, capture = threading.get_ident(), [], screening_workflow._capture
    monkeypatch.setattr(screening_workflow, "_capture", lambda *args, **kwargs: on_window.append(threading.get_ident() == window_thread)
                        or capture(*args, **kwargs))
    (mark,) = example.asked_marks(spectrum)
    assert mark["peak"] == {"ppm": 3.8} and not mark["stale"] and on_window == []
    assert [item["id"] for item in example.questions_asked()] == ["asked"] and on_window == []
    said = heard(example.changed)
    example.add_peak(spectrum, {"ppm": 2.0, "ppm2": None})   # a pick is an input: written, the answer is stale
    example._flush()
    (mark,) = example.asked_marks(spectrum)
    assert not mark["stale"]   # the basis read before the pick, until the new one is there
    deadline = time.monotonic() + 30
    while ("questions",) not in said:
        assert time.monotonic() < deadline, "the basis was not read again"
        app.processEvents()
        time.sleep(.005)
    (mark,) = example.asked_marks(spectrum)
    assert mark["stale"] and on_window and not any(on_window)


def test_a_cross_peak_the_full_analysis_recorded_is_drawn_where_it_is_with_its_atoms(app, tmp_path, monkeypatch):
    """The Full analysis assigns every spectrum in full. A cross-peak it recorded ("HSQC",
    "<1H>, <13C>", atom_numbers in its own SMILES) is marked on the picked cross-peak there, with the drawing's atoms,
    and that map gets none placed from the 1D shifts for the compound; numbers that fit no atom leave the words."""
    from rdkit import Chem

    from reactionnmr import analysis_report, assignments, detailed, knowns
    from reactionnmr.example import example_path
    session = Session(example_path(tmp_path, name="tarragon"))
    try:
        store, sample = session.store, session.controller.analysis["sample_id"]
        screen = session._screen(sample)
        hsqc = next(item for item in assignments.analyzed(store)[1] if knowns._kind(item) == "HSQC")
        scan = next(scan for scan in screen["scans"] if scan.get("experiment_id") == hsqc["id"])
        position = next(position for _, position, _ in knowns._peaks(scan) if len(position) == 2)
        proton, carbon = (position[hsqc["isotopes"].index(nucleus)] for nucleus in ("1H", "13C"))
        candidate = store.list("candidate")[0]
        molecule = store.get("molecule", candidate["molecule_id"])
        drawn = Chem.MolFromMolBlock(molecule["molblock"])
        written = Chem.MolToSmiles(drawn)   # another order of atoms than the drawing's
        order = Chem.MolFromSmiles(written)
        place = next(atom.GetIdx() for atom in order.GetAtoms() if atom.GetSymbol() == "C" and atom.GetTotalNumHs())
        given = {"smiles": written, "assignments": [
            {"atoms": "CH", "nucleus": "HSQC", "shift": f"{proton + .004:.3f}, {carbon + .2:.1f}", "atom_numbers": [place + 1]},
            {"atoms": "CH", "nucleus": "1H", "shift": f"{proton:.2f} m, 1 H", "atom_numbers": [place + 1]},
            {"atoms": "?", "nucleus": "HSQC", "shift": f"{proton + 3:.2f}, {carbon + 40:.1f}", "atom_numbers": [999]}]}
        evidence = analysis_report._evidence({"assignments": analysis_report._assignments(given)})
        assert evidence[0]["atom_numbers"] == [place + 1] and evidence[0]["atoms_in"] == written
        monkeypatch.setattr(detailed, "reading", lambda _store: {"by": {candidate["id"]: {"key": written}}})
        monkeypatch.setattr(detailed, "latest", lambda _store: {"report": {"compounds": [{"smiles": written, "evidence": evidence}]}})
        rows = assignments.from_analysis(store, screen)
        on_map = [row for row in rows if row["experiment_id"] == hsqc["id"]]
        assert len(on_map) == 2   # the two it recorded, and none placed from the 1H shift
        found, lost = on_map
        assert [found["peak"]["ppm"], found["peak"]["ppm2"]] == [float(value) for value in position]   # on the picked cross-peak
        atom, = found["atom_ids"]
        assert drawn.GetAtomWithIdx(atom).GetSymbol() == "C" and drawn.GetAtomWithIdx(atom).GetTotalNumHs()
        assert atom == drawn.GetSubstructMatch(order)[place] and found["by"] == "analysis" and found["said"] == "CH"
        assert lost["atom_ids"] == [] and lost["said"] == "?"   # no such atom: its words alone, where it was recorded
        one_d = next(row for row in rows if row["isotopes"] == ["1H"])
        assert one_d["atom_ids"] == [atom]
        # The same compound assigned as a reply may word it, with its carbon given though the tube has no 13C spectrum:
        # the 1H line is read ("1H NMR", a delta), and the carbon shift places the cross-peak, which carries the atom.
        worded = {"smiles": written, "assignments": [
            {"atoms": "CH", "nucleus": "1H NMR", "shift": f"\u03b4 {proton:.3f} (m, 1 H)", "atom_numbers": [place + 1]},
            {"atoms": "CH", "nucleus": "13C", "shift": f"{carbon:.1f} (HSQC f1)", "atom_numbers": [place + 1]}]}
        evidence = analysis_report._evidence({"assignments": analysis_report._assignments(worded)})
        monkeypatch.setattr(detailed, "latest", lambda _store: {"report": {"compounds": [{"smiles": written, "evidence": evidence}]}})
        rows = assignments.from_analysis(store, screen)
        assert [row["atom_ids"] for row in rows if row["isotopes"] == ["1H"]] == [[atom]]
        assert not any(row["isotopes"] == ["13C"] for row in rows)   # no 13C spectrum to draw it on
        placed = [row for row in rows if row["experiment_id"] == hsqc["id"]]
        assert [[row["peak"]["ppm"], row["peak"]["ppm2"]] for row in placed] == [[float(value) for value in position]]
        assert placed[0]["atom_ids"] == [atom]
        without = [dict(entry) for entry in evidence if entry["technique"] != "13C"]
        monkeypatch.setattr(detailed, "latest", lambda _store: {"report": {"compounds": [{"smiles": written, "evidence": without}]}})
        alone = [row for row in assignments.from_analysis(store, screen) if row["experiment_id"] == hsqc["id"]]
        assert len(alone) >= len(placed)   # by the 1H shift alone every cross-peak in that column is taken; the carbon picks one
    finally:
        session.close()


def test_an_analysis_of_spectra_filed_under_another_timepoint_marks_the_spectra_it_names(tmp_path, monkeypatch):
    """A clean adenosine: every spectrum sat in a timepoint of its own (a clean reference) and
    the reaction's held none, so the Full analysis, which read them as "T1", had none of its assignments drawn and the
    app's matches stayed. Its lines say which spectrum a shift is of ("S1", "same in S2"): a wetter tube's shifts were
    all laid on the first 1H spectrum. And water, which has no carbon, took HSQC cross-peaks at its 1H shift."""
    from rdkit import Chem

    from reactionnmr import assignments, detailed, knowns
    from reactionnmr.example import example_path
    from reactionnmr.store import Store
    assert assignments._named("CHD2 (S1; same in S6-S8), not S99", {f"S{n}": {} for n in range(1, 9)}) == ["S1", "S6", "S7", "S8"]
    with Store(example_path(tmp_path, name="tarragon")) as store:
        screen = assignments.current_screen(store)
        own, spectra = assignments.analyzed(store)
        for item in spectra:   # the spectra under a timepoint of their own; the reaction's is left with none
            store.put("experiment", dict(item, sample_id="tube-reference"))
        proton = next(item for item in spectra if item["dimension"] == 1 and item["isotopes"] == ["1H"])
        store.put("experiment", dict(proton, id="second-proton", sample_id="tube-reference"))
        judged, spectra = assignments.analyzed(store)
        assert own != "tube-reference" and judged == "tube-reference" and len(spectra) > 1
        labels = assignments.labelled(store)
        first, second = (next(label for label, item in labels.items() if item["id"] == identifier) for identifier in (proton["id"], "second-proton"))
        hsqc = next(item for item in spectra if knowns._kind(item) == "HSQC")
        scan = next(scan for scan in screen["scans"] if scan.get("experiment_id") == hsqc["id"])
        position = next(position for _, position, _ in knowns._peaks(scan) if len(position) == 2)
        shift = position[hsqc["isotopes"].index("1H")]
        candidate = store.list("candidate")[0]
        store.put("molecule", dict(store.get("molecule", candidate["molecule_id"]), id="water", molblock=Chem.MolToMolBlock(Chem.MolFromSmiles("O"))))
        store.put("candidate", dict(candidate, id="water", molecule_id="water", name="water", smiles="O"))
        line = {"technique": "1H", "observed": f"{shift:.3f} m, 1 H"}
        report = {"compounds": [
            {"smiles": "one", "evidence": [dict(line, shows=f"CH ({first})"), {"technique": "1H", "observed": "9.900 s", "shows": f"CHO ({second})"},
                                           {"technique": "1H", "observed": "2.500 quintet", "shows": f"CHD2 ({first}; same in {second})"},
                                           {"technique": "1H", "observed": "1.234 s", "shows": "no spectrum named"}]},
            {"smiles": "O", "evidence": [dict(line, shows=f"H2O ({first})")]}]}
        monkeypatch.setattr(detailed, "reading", lambda _store: {"by": {candidate["id"]: {"key": "one"}, "water": {"key": "O"}}})
        monkeypatch.setattr(detailed, "latest", lambda _store: {"report": report})
        rows = assignments.from_analysis(store, screen)
        on = {said: sorted(row["experiment_id"] for row in rows if row["said"] == said and row["isotopes"] == ["1H"])
              for said in {row["said"] for row in rows}}
        assert on[f"CH ({first})"] == [proton["id"]] and on[f"CHO ({second})"] == ["second-proton"]
        assert on[f"CHD2 ({first}; same in {second})"] == sorted([proton["id"], "second-proton"]) and on["no spectrum named"] == [proton["id"]]
        on_map = {row["candidate_id"] for row in rows if row["experiment_id"] == hsqc["id"]}
        assert on_map == {candidate["id"]}   # by its 1H shift alone, as it recorded no carbon; never water's
        led = assignments.led(store, assignments.from_screen(store, screen), screen)
        assert {row["by"] for row in led if row["experiment_id"] == proton["id"]} == {"analysis"}   # the app's matches there go


def test_the_isotope_pattern_check_is_said_where_it_agrees_and_where_it_refuses_a_mass():
    """The isotope pattern of a mass (the relative heights of its ions: 1:1 for Br, 3:1 for Cl) is checked, and
    the screen says what the check found."""
    from reactionnmr import lc_table, lcms
    from reactionnmr.ions import isotope_check
    bromide, row = {"C": 7, "H": 7, "Br": 1}, {"lc": {"retention_time_min": 2.}, "start": 1.9, "end": 2.1, "time": 2., "zone": None}
    one_to_one = isotope_check(bromide, [[171., 100.], [173., 95.]], 171.)
    three_to_one = isotope_check(bromide, [[171., 100.], [173., 33.]], 171.)
    assert lcms.pattern_words(one_to_one, bromide) == "Br pattern agrees (M+2 0.95 of the ion, 0.98 expected)"
    assert lcms.pattern_words(three_to_one, bromide) == "isotope pattern is not that of Br (M+2 0.33 of the ion, 0.98 expected)"
    assert lcms.pattern_words(isotope_check({"C": 7, "O": 1}, [[171., 100.], [173., 95.]], 171.), {"C": 7, "O": 1}).startswith("isotope pattern does not fit (")

    def seen(check, mass):
        match = {"adduct": "[M+H]+", "mz": 171., "height": 100., "snr": 90., "isotopes": check, "composition": bromide}
        return {"tiers": {"a": {"name": "Benzyl bromide", "seen": [{"retention_time_min": 2., "matches": [match], "mass": mass, "together": 1}]}}}
    fit, = lcms.peak_fits(seen(one_to_one, "seen"))[2.]
    assert lc_table.mass_text(row, {2.: [fit]}, []) == "m/z 171.0 [M+H]+ seen, one ion, Br pattern agrees (M+2 0.95 of the ion, 0.98 expected)"
    assert lcms.pattern_refused(seen(one_to_one, "seen")) == {}
    refused = lcms.pattern_refused(seen(three_to_one, None))
    assert refused == {2.: ["m/z 171.0 fits Benzyl bromide as [M+H]+, but its isotope pattern is not that of Br (M+2 0.33 of the ion, 0.98 expected)"]}


def test_what_a_quick_analysis_ledger_names_is_marked_on_the_spectrum(example, app_marks_shown, monkeypatch):
    """The ledger named 40 to 60 signals of a tube and no spectrum showed one of them."""
    import json

    from reactionnmr import consult
    monkeypatch.setattr(Session, "app_marks_shown", app_marks_shown)
    spectrum = example.selected_spectrum()
    example.store.put("consultation", {"id": "look", "created_at": "2026-12-04T12:01:00", "status": "answered", "kind": "first look"})
    example._changed("consultation")
    free = []   # five peaks nobody owns, each clear of the others
    for item in sorted(example.signal_owners(spectrum), key=lambda item: -item["height"]):
        if item["kind"] == "open" and all(abs(item["position"][0] - other) > .4 for other in free):
            free.append(item["position"][0])
    example.store.delete("consultation", "look")
    example._changed("consultation")
    data = consult.packet(example.store, unexplained=False)
    sheet = next(item["label"] for item in data["spectra"] if item["experiment_id"] == spectrum)
    here, away = data["listed"][0], data["listed"][1]
    reply = json.dumps({"findings": "f", "unit": here["label"], "ruled_out": [], "next_experiment": "", "compounds": [
        {"label": item["label"], "word": "Found" if item is here else "Not found", "amount": 1. if item is here else None, "why": "w"}
        for item in data["listed"]], "ledger": [
        {"signal": f"{sheet} {free[0]:.3f}", "is": f"{here['label']} ArH"}, {"signal": f"{sheet} {free[1]:.3f}", "is": "grease"},
        {"signal": f"{sheet} {free[2]:.3f}", "is": f"13C satellite of {here['label']} CHO"},
        {"signal": f"{sheet} {free[3]:.3f}", "is": "unassigned minor singlet"},
        {"signal": f"{sheet} {free[4]:.3f}", "is": f"{away['label']} CH3"}]})
    consult.quick_apply(example.controller, reply, session=example)
    owners = example.signal_owners(spectrum)

    def at(ppm):
        return next((item["kind"], item["owner"]) for item in owners if abs(item["position"][0] - ppm) < 1e-6)
    assert at(free[0]) == ("compound", here["id"])
    assert at(free[1]) == ("medium", "grease") and at(free[2]) == ("artifact", f"13C satellite of {here['label']} CHO")
    assert at(free[3]) == at(free[4]) == ("open", "")   # said to be unassigned; a compound the reply called Not found


def test_the_analysis_by_itself_does_not_start_while_a_dialog_is_open(app, example, monkeypatch):
    """The analysis by itself lets the chemist finish adding files: it does not start while a dialog is open."""
    from PySide6.QtWidgets import QApplication, QDialog

    from reactionnmr.ui.workbench import runner
    asked = []
    monkeypatch.setattr(runner, "up_to_date", lambda store: asked.append(1) or True)
    monkeypatch.setattr(Session, "BY_ITSELF_MS", 60000)
    dialog = QDialog()
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: dialog))
    example._by_itself.stop()
    example._analyse_by_itself()
    assert example._by_itself.isActive() and not asked   # put off, asked nothing of the store
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: None))
    example._by_itself.stop()
    example._analyse_by_itself()
    for _ in range(200):
        if asked:
            break
        app.processEvents()
        time.sleep(.01)
    assert asked and not example._by_itself.isActive()
    example._by_itself.stop()


def test_what_a_full_analysis_s_ledger_says_of_a_signal_is_marked_too(reaction):
    """Peaks stayed unmarked after a Full analysis. Its marks came from each compound's evidence
    lines only; the report's ledger of every 1H signal also gives signals to a compound, the solvent or a satellite."""
    from reactionnmr import detailed
    session = reaction
    names = {row["name"]: row["id"] for row in session.structures()}
    spectrum = session.experiments(session.selected_timepoint())[0]["id"]   # the crude's ¹H
    free = []
    for item in sorted(session.signal_owners(spectrum), key=lambda item: -item["height"]):
        if item["kind"] == "open" and all(abs(item["position"][0] - other) > .3 for other in free):
            free.append(item["position"][0])
    record = detailed.latest(session.store)
    amide = "N-(4-phenylbutan-2-yl) N-tosyl cyclobutanecarboxamide"   # the product, by its name in the report
    ledger = [{"id": "M1", "ppm": free[0], "by": amide, "state": "explained"},
              {"id": "M2", "ppm": free[1], "by": "grease", "state": "explained"},
              {"id": "M3", "ppm": free[2], "by": "13C satellite", "state": "explained"},
              {"id": "M4", "ppm": free[3], "by": "", "state": "unexplained"}]
    session.store.put(detailed.KIND, dict(record, report=dict(record["report"], ledger=ledger)))
    session._changed("results")
    owners = session.signal_owners(spectrum)

    def at(ppm):
        return next((item["kind"], item["owner"]) for item in owners if abs(item["position"][0] - ppm) < 1e-6)
    assert at(free[0]) == ("compound", names["N-alkyl N-tosyl amide"])
    assert at(free[1]) == ("medium", "grease") and at(free[2]) == ("artifact", "13C satellite") and at(free[3]) == ("open", "")
