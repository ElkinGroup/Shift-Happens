import pytest
from rdkit import Chem

from reactionnmr import next_experiment as nx
from reactionnmr.adapters.structures import normalize_structure
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store

RING = {"aromatic CH": 129.5, "aromatic C": 135., "CH₃": 21.6}
ACID, AMIDE, FLUORIDE, NITRILE = "Cc1ccc(cc1)C(O)=O", "Cc1ccc(cc1)C(N)=O", "Cc1ccc(cc1)C(F)=O", "Cc1ccc(cc1)C#N"


def resonances(molecule, carbons, protons=None):
    """Shifts set per carbon environment (and, for 1H, per environment of the carbon the hydrogen sits on)."""
    mol = Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    ids = molecule["atom_ids"]
    places = {atom.GetIdx(): nx._environment(atom) for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6}
    protons = protons or {"aromatic CH": 7.6, "CH₃": 2.4}
    proton_rows = [{"shift_ppm": protons[places[atom.GetNeighbors()[0].GetIdx()]],
                    "atom_ids": [f"{ids[atom.GetNeighbors()[0].GetIdx()]}:generated-H-{atom.GetIdx()}"]}
                   for atom in Chem.AddHs(mol).GetAtoms() if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetIdx() in places]
    return {"1H": proton_rows, "13C": [{"shift_ppm": carbons[place], "atom_ids": [ids[index]]} for index, place in places.items()]}


def compound(smiles, carbons, protons=None):
    value = normalize_structure(smiles, format="smiles")
    molecule = {"id": smiles, "molblock": value.molblock, "atom_ids": list(value.atom_ids)}
    return molecule, {"id": "p-" + smiles, "bundle": {"resonances": resonances(molecule, carbons, protons)}}


def listed(**compounds):
    return {name: pair[0] for name, pair in compounds.items()}, {name: pair[1] for name, pair in compounds.items()}


def test_acquired_names_the_catalogue_experiments_a_sample_has():
    experiments = [{"dimension": 1, "isotopes": ["1H"], "kind": "1H"}, {"dimension": 1, "isotopes": ["13C"], "kind": "DEPT-135"},
                   {"dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC"}, {"dimension": 2, "isotopes": ["1H", "1H"], "kind": "COSY"}]
    assert nx.acquired(experiments) == {"1H", "HSQC", "COSY"}
    # A DEPTQ shows every carbon, so 13C is not advised beside it; it is read as "DEPT" with its pulse program kept.
    deptq = {"dimension": 1, "isotopes": ["13C"], "kind": "DEPT", "acquisition": {"pulse_program": "deptqgpsp"}}
    assert nx.acquired([deptq]) == {"13C"} and nx.acquired([dict(deptq, acquisition={"pulse_program": "dept135"})]) == set()


def test_tentative_isomers_whose_carbon_patterns_coincide_are_open_and_the_clearer_experiment_comes_first():
    """The tarragon example's fraction: two dihydrochalcone regioisomers, each Tentative from its 1H signals, had no
    advice at all. They form a case; a non-isomer whose aromatic CHs also coincide does not join it."""
    def hc(*positions):
        return [{"position": list(position), "what": "aromatic CH"} for position in positions]
    hsqc = {"one": hc((6.40, 101.), (6.45, 107.), (7.80, 133.), (3.80, 55.6)),
            "two": hc((6.42, 101.5), (6.50, 107.8), (7.75, 133.4), (3.78, 55.4)),
            "aldehyde": hc((6.41, 101.2), (6.46, 107.3), (7.79, 133.1), (9.9, 192.))}
    tentative = {"eligible": True, "mixture_fit": {"call": "present"}}
    rows = [dict(tentative, candidate_id=identifier) for identifier in hsqc]
    formulas = {"one": "C16H16O4", "two": "C16H16O4", "aldehyde": "C8H8O3"}
    assert nx.cases(rows, hsqc, formulas) == [{"compounds": ["one", "two"], "reason": nx.LOOKALIKE}]
    assert nx.cases(rows, hsqc) == [] and nx.look_alike("aldehyde", hsqc) == "one"   # the formula check is what keeps it out

    # Both experiments help both isomers; the HSQC only just (2.6 prediction errors), the HMBC clearly (8): it comes first.
    predicted = {"HSQC": {"one": hc((6.40, 101.)), "two": hc((6.40, 103.6))},
                 "HMBC": {"one": hc((3.80, 165.)), "two": hc((3.80, 157.))}}
    options = nx.recommend({"compounds": ["one", "two"], "reason": nx.LOOKALIKE}, predicted)
    assert [(option["experiment"], nx._clear(option)) for option in options] == [("HMBC", True), ("HSQC", False)]


def test_compounds_that_differ_only_at_a_carbon_without_hydrogens_get_an_hmbc_and_every_helpful_experiment_is_listed():
    molecules, sources = listed(acid=compound(ACID, dict(RING, **{"C=O": 168.6})), fluoride=compound(FLUORIDE, dict(RING, **{"C=O": 157.1})),
                                nitrile=compound(NITRILE, dict(RING, **{"C≡N": 119.0})))
    case = {"compounds": ["acid", "fluoride", "nitrile"], "reason": nx.SHARED}
    predicted = nx.patterns(molecules, sources, {"1H", "HSQC", "COSY"})
    assert "HSQC" not in predicted and nx.own_signals(
        {name: nx.predicted("HSQC", molecules[name], sources[name]) for name in molecules}, "HSQC") == {"acid": [], "fluoride": [], "nitrile": []}
    options = nx.recommend(case, predicted)
    assert [option["experiment"] for option in options] == ["HMBC", "13C", "19F"]   # most compounds helped first, then the shorter experiment
    assert options[0]["separates"] == ["acid", "fluoride", "nitrile"] and options[2]["separates"] == ["fluoride"]
    signal = options[0]["signals"]["fluoride"][0]
    assert signal["what"] == "C=O" and signal["position"][1] == 157.1 and signal["nearest"]["compound"] == "acid"
    assert round(signal["margin"], 1) == 11.5
    head, lines = nx.option_text(options[0], {"acid": "4-Methylbenzoic acid", "fluoride": "4-Methylbenzoyl fluoride"})
    assert head == "HMBC (tens of minutes to an hour): predicted to help with 3 of 3 compounds"
    assert any(line.startswith("4-Methylbenzoyl fluoride: C=O predicted at 7.60 / 157.1 ppm; the nearest predicted signal of "
                               "another compound is 4-Methylbenzoic acid's C=O at 7.60 / 168.6 ppm, 11.5 prediction errors away") for line in lines)
    assert nx.option_text(options[2], {})[1] == ["fluoride is the only one with this nucleus (1 signal).",
                                                 "No signal of their own there: acid, nitrile."]


def test_when_no_experiment_helps_that_is_said_with_lcms_and_authentic_material_as_the_other_ways():
    molecules, sources = listed(acid=compound(ACID, dict(RING, **{"C=O": 168.6})), amide=compound(AMIDE, dict(RING, **{"C=O": 169.2})))
    case = {"compounds": ["acid", "amide"], "reason": nx.SHARED}
    options = nx.recommend(case, nx.patterns(molecules, sources, {"1H", "HSQC"}))
    assert options == [] and "No further NMR experiment in this solvent is predicted to help" in nx.case_text(dict(case, options=options), {})
    lines = nx.advice(case, options, {"acid": ACID, "amide": AMIDE}, {"acid": "the acid", "amide": "the amide"}, has_masses=False)
    assert lines[0].startswith("LC-MS: the acid (136.05 Da), the amide (135.07 Da) differ in mass from each other")
    assert lines[1].startswith("Authentic material: no experiment here is predicted to give the acid, the amide a signal of their own.")
    assert len(nx.advice(case, options, {"acid": ACID, "amide": AMIDE}, {}, has_masses=True)) == 1   # masses already observed


def test_a_tube_acquired_too_fast_for_integrals_gets_a_relaxation_delay_line():
    quick = {"quantitative": False, "text": "30° pulse every 2.0 s."}
    lines = nx.delay_advice({"tubes": [{"sample_id": "s", "name": "30 min", "measured": {"rows": []}, "quantitative": quick},
                                       {"sample_id": "t", "name": "t0", "measured": {"rows": []}, "quantitative": dict(quick, quantitative=True)}]})
    assert lines == ["Amounts in 30 min: 30° pulse every 2.0 s. Acquire the ¹H spectrum again with a relaxation delay of about "
                     "25 s (five times a long T1) before comparing integrals."]


def test_cases_group_compounds_that_share_signals_and_keep_unclear_ones_apart():
    rows = [{"candidate_id": "a", "distinct": {"status": "indistinguishable", "shares_with": ["b", "found"]}},
            {"candidate_id": "b", "distinct": {"status": "indistinguishable", "shares_with": ["a"]}},
            {"candidate_id": "found", "distinct": {"status": "found", "shares_with": ["a"]}},
            {"candidate_id": "u", "distinct": {"status": "unclear", "shares_with": []}},
            {"candidate_id": "h", "mixture_fit": {"call": "undetermined", "trades_with": ["i"]}},
            {"candidate_id": "i", "mixture_fit": {"call": "present", "trades_with": []}}]
    assert nx.cases(rows) == [{"compounds": ["a", "b"], "reason": nx.SHARED}, {"compounds": ["h", "i"], "reason": nx.TRADED},
                              {"compounds": ["u"], "reason": nx.UNCLEAR}]


def test_solvents_are_listed_when_a_signal_comes_clear_of_the_other_compounds_there():
    def shifts(aromatic):
        return {"aromatic CH": aromatic, "CH₃": 2.4}
    acid = {s: compound(ACID, dict(RING, **{"C=O": 168.6}), shifts(a)) for s, a in (("chloroform", 7.60), ("benzene", 7.95), ("acetone", 7.63))}
    amide = {s: compound(AMIDE, dict(RING, **{"C=O": 169.2}), shifts(a)) for s, a in (("chloroform", 7.62), ("benzene", 7.70), ("acetone", 7.66))}
    molecules = {"acid": acid["chloroform"][0], "amide": amide["chloroform"][0]}
    by_solvent = {solvent: {"acid": acid[solvent][1], "amide": amide[solvent][1]} for solvent in acid}
    case = {"compounds": ["acid", "amide"], "reason": nx.SHARED}
    listing = nx.solvent_listing(case, molecules, by_solvent, "chloroform")
    assert [entry["solvent"] for entry in listing] == ["benzene"]   # 0.25 ppm apart there; 0.03 ppm in acetone; the methyls never part
    signal = listing[0]["signals"]["acid"][0]
    assert signal["what"] == "aromatic CH" and round(signal["gap"], 2) == 0.25 and round(signal["now_gap"], 2) == 0.02
    assert signal["now_with"] == {"compound": "amide", "what": "aromatic CH", "ppm": 7.62}   # the pair that overlaps now is named
    by_solvent["benzene"].pop("amide")   # a compound not predicted in a solvent is named, not silently ignored
    listing = nx.solvent_listing(case, molecules, by_solvent, "chloroform")
    assert listing[0]["not_predicted"] == ["amide"]


def many(shifts_by_solvent, calls):
    """A stand-in for `LocalCSP5Adapter.predict_many`: aromatic 1H shifts per solvent and structure; the nitrile is refused."""
    def predict_many(smiles, solvent):
        calls.append((solvent, list(smiles)))
        predicted, failed = {}, {}
        for text in smiles:
            name = {Chem.CanonSmiles(ACID): "acid", Chem.CanonSmiles(AMIDE): "amide", Chem.CanonSmiles(FLUORIDE): "fluoride"}.get(Chem.CanonSmiles(text))
            if name is None:
                failed[text] = "CSP5 could not make a 3D structure for it."
                continue
            molecule, source = compound(text, dict(RING, **{"C=O": 168.6}), {"aromatic CH": shifts_by_solvent[solvent][name], "CH₃": 2.4})
            predicted[text] = {"molecule": molecule, "source": source}
        return {"predicted": predicted, "failed": failed, "model": "test-" + solvent}
    return predict_many


SHIFTS = {"chloroform": {"acid": 7.60, "amide": 7.62, "fluoride": 7.61}, "benzene": {"acid": 7.95, "amide": 7.70, "fluoride": 7.40}}


@pytest.fixture
def project(tmp_path):
    """Three compounds with an HSQC that cannot tell them apart; (store, captured, screen, ids)."""
    with Store(tmp_path / "next.rnmr") as store:
        controller = AnalysisController(store)
        ids, sources = {}, {}
        for name, smiles, carbonyl in (("acid", ACID, 168.6), ("amide", AMIDE, 169.2), ("fluoride", FLUORIDE, 157.1)):
            candidate = controller.add_structure(smiles, name)
            ids[name] = candidate["id"]
            molecule = store.get("molecule", candidate["molecule_id"])
            sources[candidate["id"]] = store.put("prediction", {
                "candidate_id": candidate["id"], "molecule_id": molecule["id"], "status": "completed", "provider": "test",
                "bundle": {"accepted_solvent": "chloroform", "resonances": resonances(molecule, dict(RING, **{"C=O": carbonyl}))}})
        experiment = {"id": "hsqc", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "solvent": "CDCl3"}
        store.put("experiment", {"id": "proton", "role": "target", "dimension": 1, "isotopes": ["1H"], "kind": "1H", "solvent": "CDCl3"})
        captured = {"experiments": [experiment], "sources_by_experiment": {"hsqc": sources}, "candidates": store.list("candidate"),
                    "molecules": {m["id"]: m for m in store.list("molecule")}}
        others = {name: sorted(set(ids.values()) - {identifier}) for name, identifier in ids.items()}
        screen = {"id": "screen-test", "input_hash": "test", "results": [
            {"candidate_id": ids[name], "distinct": {"status": "indistinguishable", "shares_with": others[name]}} for name in ids]}
        yield store, captured, screen, ids


def test_recommendations_are_saved_with_the_screen_and_read_by_the_report_and_the_compound_details(project):
    store, captured, screen, ids = project
    assert nx.current(store, screen) is None
    record = nx.compute(store, captured, screen)
    assert nx.current(store, screen)["id"] == record["id"] and nx.compute(store, captured, screen)["id"] == record["id"]
    case = record["cases"][0]
    assert case["compounds"] == sorted(ids.values()) and [option["experiment"] for option in case["options"]] == ["HMBC", "13C", "19F"]
    assert case["options"][0]["separates"] == [ids["fluoride"]]
    html = nx.report_html(record)
    assert "predicted to help" in html and "HMBC (tens of minutes to an hour): predicted to help with 1 of 3 compounds" in html
    assert "a missing cross-peak does not rule one out" in html   # what is said of the HMBC recommendation is shown with it
    assert any(f"Authentic material: no experiment here is predicted to give {pair} a signal of their own" in html
               for pair in ("acid, amide", "amide, acid"))   # compounds are listed in the order of their ids
    assert nx.candidate_text(record, ids["fluoride"]) == "Predicted to help: HMBC, ¹³C, ¹⁹F. See What to run next."
    assert nx.candidate_text(record, ids["acid"]).startswith("No further NMR experiment is predicted to give it a signal of its own")
    alike = [dict(c, name="Acyl compound") if c["id"] in (ids["acid"], ids["amide"]) else c for c in captured["candidates"]]
    names = nx.compute(store, dict(captured, candidates=alike), dict(screen, input_hash="same names"))["names"]
    assert names[ids["acid"]] == f"Acyl compound ({store.get('candidate', ids['acid'])['smiles']})"   # one name, two compounds: the structure is added
    assert names[ids["fluoride"]] == "fluoride"


def test_the_listed_compounds_are_predicted_once_per_solvent_and_the_shifts_are_saved(project):
    store, _, _, ids = project
    AnalysisController(store).add_structure(NITRILE, "nitrile")   # one compound the model refuses
    calls, said = [], []
    record = nx.solvent_shifts(store, ["chloroform", "benzene"], many(SHIFTS, calls), "models-1", progress=said.append)
    assert [solvent for solvent, _ in calls] == ["chloroform", "benzene"] and all(len(smiles) == 4 for _, smiles in calls)
    assert said == ["Predicting the listed compounds in chloroform-d (1 of 2 solvents)", "Predicting the listed compounds in benzene-d₆ (2 of 2 solvents)"]
    assert set(record["sources"]["benzene"]) == set(ids.values()) == set(record["molecules"])
    assert list(record["failed"]["chloroform"].values()) == ["CSP5 could not make a 3D structure for it."]
    assert "13C" not in record["sources"]["benzene"][ids["acid"]]["bundle"]["resonances"]   # only what the comparison reads is kept
    assert nx.solvent_shifts(store, ["chloroform", "benzene"], many(SHIFTS, calls), "models-1")["id"] == record["id"] and len(calls) == 2
    listing = nx.solvent_listing({"compounds": [ids["acid"]]}, record["molecules"], record["sources"], "chloroform")
    assert [entry["solvent"] for entry in listing] == ["benzene"] and round(listing[0]["signals"][ids["acid"]][0]["gap"], 2) == 0.25


def test_solvents_a_compound_would_dissolve_poorly_in_are_left_out_with_the_reason():
    """A Swertia extract: the solvent advice proposed benzene-d6, chloroform-d, THF-d8 and TFA-d for glycosides."""
    glycoside = "OC[C@H]1O[C@@H](OC2OC=C3C(=O)OCC[C@]23O)[C@H](O)[C@@H](O)[C@@H]1O"   # swertiamarin-like
    poor = nx.poorly_dissolved(glycoside)
    assert set(poor) == {*nx.NONPOLAR_SOLVENTS, "tfad"} and poor["tfad"].startswith("has an acetal or glycosidic bond")
    assert set(nx.poorly_dissolved("COc1ccc(C(=O)CCc2ccc(O)cc2)c(O)c1")) == {"water"}   # a dihydrochalcone: not for D2O
    assert nx.poorly_dissolved("COC(=O)/C=C/c1ccccc1") == {}
    sentence = nx.left_out({"compounds": ["g"]}, {"g": glycoside}, {"g": "Swertiamarin"}, ["benzene", "tfad", "methanol"])
    assert sentence.startswith("benzene-d₆ left out: Swertiamarin is polar (logP ") and "; TFA-d left out: Swertiamarin has" in sentence
    assert nx.left_out({"compounds": ["g"]}, {"g": glycoside}, {}, ["methanol"]) == ""


def test_the_sample_comes_first_and_a_reagent_ion_is_never_the_question(monkeypatch):
    """On real crudes the advice asked to spike with acetate while the reaction solvent hid the open product's N-CH3."""
    from reactionnmr import knowns, next_experiment
    candidates = [{"id": "ac", "smiles": "CC(=O)[O-]", "source": "Reaction checklist · Unreacted reagent"},
                  {"id": "acid", "smiles": "CC(=O)O", "source": "suggested by the consultation"},
                  {"id": "na", "smiles": "[Na+]", "source": "Reaction checklist · Unreacted reagent"},
                  {"id": "dma", "smiles": "CC(=O)N(C)C", "source": "Reaction checklist · Reaction solvent"},
                  {"id": "p", "smiles": "CN(CCCc1ccccc1)c1ccccc1", "source": "Reaction checklist · Product"}]
    assert next_experiment.reagent_ions(candidates) == {"ac", "acid", "na"}
    monkeypatch.setattr(knowns, "reach", lambda store, experiment_id: {"kind": "HSQC", "noise": 1., "sentence": "This HSQC would show a "
                                                                       "compound only above about 18 % of mesitylene (per H)."})
    peaks = [{"positions": [2.95, 35.1], "magnitude": 6000.}, {"positions": [2.08, 21.4], "magnitude": 5000.}] + [
        {"positions": [7. + k / 10, 128. + k], "magnitude": 300.} for k in range(4)]
    screen = {"scans": [{"experiment_id": "hsqc", "peaks": peaks}],
              "results": [{"candidate_id": "p", "distinct": {"status": "unclear", "seen": []}}]}
    hsqc = {"dma": [{"position": [2.94, 35.0]}, {"position": [2.08, 21.5]}], "p": [{"position": [2.91, 38.4]}, {"position": [7.2, 129.]}]}
    lines = next_experiment.sample_quality(None, screen, [{"id": "hsqc", "dimension": 2}], ["p", "dma"], hsqc, ["dma"], {"dma": "DMA", "p": "the product"})
    assert lines[0].startswith("HSQC: its fifth strongest cross-peak that no solvent or standard explains stands only 300 times above the noise.")
    assert "about 1.7 times more concentrated, or about 3 times the scans" in lines[0]
    assert lines[1].startswith("HSQC: the reaction solvent (DMA) raises the map at 2.95 ppm; the cross-peak of the product predicted "
                               "at 2.91 / 38.4 ppm lies there and was not seen.") and len(lines) == 2   # nothing about DMA hiding DMA
    strong = [dict(peak, magnitude=peak["magnitude"] * 10) for peak in peaks]
    assert len(next_experiment.sample_quality(None, dict(screen, scans=[{"experiment_id": "hsqc", "peaks": strong}]),
                                              [{"id": "hsqc", "dimension": 2}], ["p"], hsqc, ["dma"], {})) == 1   # only the solvent line
    assert next_experiment.sample_quality(None, screen, [{"id": "hsqc", "dimension": 2}], [], hsqc, ["dma"], {}) == []   # all found
    weak = next_experiment.sample_quality(None, screen, [{"id": "hsqc", "dimension": 2}], [], hsqc, ["dma"], {}, lcms_only_seen=True)
    assert len(weak) == 1 and "fifth strongest" in weak[0]   # nothing open, but a compound only LC-MS sees: said
