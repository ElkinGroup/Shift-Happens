"""The Analysis's one report (analysis_report): checked, saved as the record the window reads, its compounds listed, its
words leading in the rows with the rule's word beside, and the signals it gives no owner. Made-up reports on the tarragon
example; no request leaves this computer."""
import itertools
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from reactionnmr import analysis_report, batch, consult, detailed, sheet, signal_table
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture(scope="module")
def app():
    from reactionnmr.ui.theme import apply_theme
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


@pytest.fixture
def fraction(app, tmp_path):
    """A session on the tarragon example: two regioisomers the rule finds, water, residual methanol and grease."""
    from reactionnmr.example import example_path
    from reactionnmr.ui.workbench.session import Session
    session = Session(example_path(tmp_path, "tarragon"))
    yield session
    session.close()


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


MAJOR, MINOR = "DMC-2 (4-O-methyldavidigenin)", "DMC-1 (4'-O-methyldavidigenin)"   # as the example lists them
MAJOR_SMILES, MINOR_SMILES = "COc1ccc(CCC(=O)c2ccc(O)cc2O)cc1", "COc1ccc(C(=O)CCc2ccc(O)cc2)c(O)c1"
METHANOL, GREASE = "Methanol (residual of the NMR solvent)", "Long-chain hydrocarbon (grease), drawn as eicosane"
CARBONS = itertools.count(100)   # each made-up compound its own 13C line, so that no two share a signal
RESTS_ON = {"certain": ["c13_lines", "mass_major_ion"], "probable": ["c13_lines"]}   # the kinds that give each word by the rule


def compound(name, smiles, confidence, amount="", basis="", role="side product", **more):
    return dict({"name": name, "smiles": smiles, "role": role, "confidence": confidence, "amount": amount, "amount_basis": basis,
                 "rests_on": RESTS_ON.get(confidence, []), "forms_by": f"how {name} forms",
                 "assignments": [dict({"atoms": "its ring", "nucleus": "13C", "shift": f"{next(CARBONS)}.0"},
                                      **({"signal": more.pop("signal")} if "signal" in more else {}))]}, **more)


def made_up(labels, run_id="run 1", minor="probable", ended=True):
    """A report in the analysts' form on the tarragon fraction: its two listed compounds, grease ruled out by a bound,
    water, residual methanol, and a by-product, a standard and an alcohol that are not listed."""
    medium = detailed.MEDIUM_ROLE
    return {"sample": "The fraction, 1H, HSQC and HMBC, CD3OD.", "axis_note": "1H on residual CHD2OD at 3.31; no offset.", "unit": MAJOR,
            "compounds": [compound(MAJOR, MAJOR_SMILES, "certain", "1", "OCH3 3.74, 3 H", "intended product"),
                          compound(MINOR, MINOR_SMILES, minor, "0.25", "OCH3 3.82, 3 H", "side product"),
                          compound("Triphenylphosphine oxide", "O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "certain", "1.1", "ortho 6 H", "reagent or its by-product"),
                          compound("Water", "O", "probable", "0.6", "4.87 s, 2 H", medium),
                          compound(METHANOL, "CO", "certain", "0.02", "3.31, 1 H", medium),
                          compound("1,3,5-Trimethoxybenzene (internal standard)", "COc1cc(OC)cc(OC)c1", "certain", "0.5", "6.08 s, 3 H", medium),
                          compound("Benzyl alcohol", "OCc1ccccc1", "possible", "", "", at_most=.05)],
            "sets": [], "absent": [{"name": GREASE, "smiles": "CCCCCCCCCCCCCCCCCCCC", "at_most": .02, "amount_basis": "no CH2 envelope at 1.26"}],
            "next_experiments": [{"experiment": "13C", "settles": "whether 2.17 is acetone"}],
            "mass_balance": "The dihydrochalcone skeleton: 1.25 of 1.3 charged; 0.05 is missing.",
            "run": {"run_id": run_id, "status": "finished", "message": "Done.", "model": consult.MODEL, "seconds": 60., "turns": 4,
                    "input_tokens": 1000, "output_tokens": 500, "cache_write_tokens": 0, "cache_read_tokens": 0, "request_id": "req",
                    "requests": [], "calls": [], "ended": ended}}


def test_the_report_is_saved_read_back_and_its_words_lead_in_every_row(fraction):
    store = fraction.store
    smiles = {item["id"]: item["smiles"] for item in store.list("candidate")}
    labels = {smiles[key]: label for key, label in sheet.labels(store).items()}
    fraction.add_structures([{"text": "CCOC(C)=O", "name": "Ethyl acetate"}])   # listed, and left out of the report
    said = analysis_report.keep(fraction.controller, made_up(labels), fraction.add_structures)
    assert said["compounds"] == 7 and said["refused"] == []
    record = detailed.latest(store)
    assert record["id"] == said["record_id"] and record["status"] == "finished" and record["cost"] == pytest.approx(consult.price(1000, 500))
    report = record["report"]
    assert [item["name"] for item in report["absent"]] == [GREASE] and report["unit"] == MAJOR
    assert report["notes"]["mass balance"] == [{"text": "The dihydrochalcone skeleton: 1.25 of 1.3 charged; 0.05 is missing.", "settle_by": ""}]
    assert report["notes"]["next experiment"] == [{"text": "13C: whether 2.17 is acetone", "settle_by": ""}] and report["summary"].startswith("The dihydrochalcone")
    assert report["compounds"][1]["forms_by"] == f"how {MINOR} forms" and report["compounds"][1]["evidence"][0]["shows"] == "its ring"
    # every compound recorded present and not listed is listed now: the by-product, the standard, the alcohol
    added = {store.get("candidate", key)["name"]: key for key in said["added"]}
    assert set(added) == {"Triphenylphosphine oxide", "1,3,5-Trimethoxybenzene (internal standard)", "Benzyl alcohol"}
    assert all(store.get("candidate", key)["origin"] == detailed.ORIGIN for key in added.values())
    fraction.analysis_recorded()
    rows = {row["name"]: row["result"] for row in fraction.structures()}
    assert rows[MAJOR]["source"] == consult.SOURCE_ANALYSIS and rows[MAJOR]["ratio"] == pytest.approx(1.)
    minor = rows[MINOR]
    assert (minor["word"], minor["ratio"], minor["rule_word"]) == ("Likely", pytest.approx(.25), "Found")   # the rule's word beside, never over it
    assert rows[GREASE]["word"] == "Not found" and rows[GREASE]["rule_word"] == "Possibly"
    assert rows[GREASE]["at_most"] == pytest.approx(.02) and rows[GREASE]["reason"].startswith("The full analysis (absent): no CH2")
    for name, word, ratio in (("Water", "Likely", .6), (METHANOL, "Found", .02),
                              ("1,3,5-Trimethoxybenzene (internal standard)", "Found", .5)):
        assert (rows[name]["word"], rows[name]["ratio"], rows[name]["analysis"]["place"]) == (word, pytest.approx(ratio), 2), name
    alcohol = rows["Benzyl alcohol"]
    assert (alcohol["word"], alcohol["ratio"], alcohol["at_most"]) == ("Possibly", None, pytest.approx(.05))   # a bound, no amount
    assert rows["Ethyl acetate"].get("source") != consult.SOURCE_ANALYSIS and rows["Ethyl acetate"]["ratio"] is None   # not judged: the app's word
    flask = fraction.composition()
    assert flask["analysis"]["balance"] == ["The dihydrochalcone skeleton: 1.25 of 1.3 charged; 0.05 is missing."]
    from reactionnmr.ui.workbench import report_document
    page = report_document.detailed_html(report_document.detailed_section(store, fraction.structures()))
    assert f"how {MINOR} forms".replace("'", "&#x27;") in page and "Looked for and not found" in page and "Mass balance by group" in page
    assert "at most 0.05" in page and "Likely" in page


def test_each_call_of_a_run_replaces_its_record_the_cost_is_written_once_and_a_new_run_makes_its_own(fraction):
    store = fraction.store
    labels = {item["smiles"]: sheet.labels(store)[item["id"]] for item in store.list("candidate")}
    first = analysis_report.keep(fraction.controller, made_up(labels, ended=False), fraction.add_structures)
    assert detailed.latest(store)["cost"] is None and consult.spent()["calls"] == 0   # not before the run ends
    again = analysis_report.keep(fraction.controller, made_up(labels, minor="possible", ended=False), fraction.add_structures)
    assert again["record_id"] == first["record_id"] and len(store.list(detailed.KIND)) == 1 and again["added"] == first["added"]
    fraction.analysis_recorded()
    assert {row["name"]: row["result"]["word"] for row in fraction.structures()}[MINOR] == "Possibly"
    # the run ends: called with the run alone, its last report stands and its cost is written once
    ended = analysis_report.keep(fraction.controller, {"run": dict(made_up(labels)["run"], status="stopped")})
    record = detailed.latest(store)
    assert ended["record_id"] == first["record_id"] and record["status"] == "stopped" and record["report"]["compounds"][1]["confidence"] == "possible"
    assert record["cost"] == pytest.approx(consult.price(1000, 500)) and consult.spent()["calls"] == 1
    other = analysis_report.keep(fraction.controller, made_up(labels, run_id="run 2"), fraction.add_structures)
    assert other["record_id"] != first["record_id"] and detailed.latest(store)["id"] == other["record_id"]
    # a run that submitted nothing leaves a record of its own with an empty report; one that sent nothing leaves none
    failed = analysis_report.keep(fraction.controller, {"run": dict(made_up(labels)["run"], run_id="run 3", status="failed")})
    assert detailed.latest(store)["id"] == failed["record_id"] and detailed.latest(store)["report"]["compounds"] == [] and failed["added"] == []
    assert analysis_report.keep(fraction.controller, {"run": {"run_id": "run 4", "turns": 0, "ended": True}})["record_id"] is None


def test_what_cannot_be_read_is_refused_with_what_to_put_right(tarragon):
    controller = AnalysisController(tarragon)
    good = {"compounds": [compound("An ether", "COc1ccccc1", "certain", "0.4", "OCH3")], "unit": "An ether"}
    analysis_report.keep(controller, good)
    pair = {"name": "A pair", "members": [{"name": "Ethanol", "smiles": "CCO", "role": "side product"}], "confidence": "probable",
            "amount": "", "amount_basis": "", "forms_by": "", "assignments": [], "told_apart_by": 2}
    bad = dict(good, compounds=[compound("A complex", "[Ir](", "certain", "0.1", ""), compound("An ether", "COc1ccccc1", "sure", signal="M999")],
               unit="Nothing", sets=[pair], next_experiments=[{"experiment": "13C", "settles": "which"}])
    with pytest.raises(ValueError) as refused:
        analysis_report.keep(controller, bad)
    said = str(refused.value)
    for part in ("not one complete structure", "an amount needs its basis", "An ether: confidence is one of", "no signal M999",
                 "unit names 'Nothing'", "A pair: a set has two members or more", "A pair: told_apart_by is the number",
                 "A pair: rests_on lists the kinds of evidence", analysis_report.EDIT_REPORT):
        assert part in said, part
    with pytest.raises(ValueError, match="next_experiments holds at most 3"):
        analysis_report.keep(controller, dict(good, next_experiments=[{"experiment": str(n), "settles": ""} for n in range(4)]))
    assert len(tarragon.list(detailed.KIND)) == 1   # nothing saved


def test_the_ledger_says_each_signals_owner_from_the_assignments(tarragon):
    sample = tarragon.list("analysis")[-1]["sample_id"]
    items = signal_table.table(tarragon, sample)["spectra"][0]["items"]
    ids = [item["id"] for item in items if item["snr"] >= 5 and not item.get("owner")]
    report = {"compounds": [compound("An ether", "COc1ccccc1", "possible", "0.4", "OCH3", signal=ids[0]),
                            compound("Estragole", "C=CCc1ccc(OC)cc1", "certain", "1", "OCH3 3 H", signal=ids[1])]}
    analysis_report.keep(AnalysisController(tarragon), report)
    ledger = {row["id"]: row for row in detailed.latest(tarragon)["report"]["ledger"]}
    assert ledger[ids[1]]["state"] == "explained" and ledger[ids[1]]["by"] == "Estragole"
    assert ledger[ids[0]]["state"] == "contested" and "only possible" in ledger[ids[0]]["note"]   # a possible compound closes no signal
    assert {ledger[key]["state"] for key in ids[2:]} == {"unexplained"}


def test_a_compound_recorded_without_stereo_stands_for_its_listed_stereoisomers_and_is_not_listed_again(fraction):
    store = fraction.store
    fraction.add_structures([{"text": "COC(=O)/C=C/c1ccccc1", "name": "Methyl (E)-cinnamate"},
                             {"text": "COC(=O)/C=C\\c1ccccc1", "name": "Methyl (Z)-cinnamate"}])
    report = {"compounds": [compound("Methyl cinnamate, E and Z not told apart", "COC(=O)C=Cc1ccccc1", "certain", "1.2", "OCH3 3.80 and 3.72",
                                     configuration="open", configuration_basis="the alkene couplings are overlapped")],
              "isomer_ratios": [{"isomers": "E : Z", "ratio": "2 : 1", "read_from": "OCH3 3.80 and 3.72"}]}
    with pytest.raises(ValueError, match="configuration is one of assigned, relative, open"):
        analysis_report.keep(fraction.controller, dict(report, compounds=[dict(report["compounds"][0], configuration="cis")]))
    said = analysis_report.keep(fraction.controller, report, fraction.add_structures)
    recorded = [entry["name"] for entry in detailed.latest(store)["by_candidate"].values() if entry["source"] == "report"]
    assert said["added"] == [] and recorded == ["Methyl cinnamate, E and Z not told apart"]   # once, beside the app's own rows
    verdicts = {entry["name"]: entry["verdict"] for entry in detailed.latest(store)["report"]["verdicts"].values()}
    assert verdicts["Methyl (E)-cinnamate"] == verdicts["Methyl (Z)-cinnamate"] == "present"
    fraction.analysis_recorded()
    rows = {row["name"]: row["result"] for row in fraction.structures()}
    assert rows["Methyl (E)-cinnamate"]["word"] == rows["Methyl (Z)-cinnamate"]["word"] == "Found"
    assert rows["Methyl (Z)-cinnamate"]["analysis"]["covers"] == 2
    # the word is for the atoms and bonds: the configuration is said apart from it, and the two rows are one folded group
    assert "Configuration not assigned: the alkene couplings are overlapped." in rows["Methyl (Z)-cinnamate"]["reason"]
    assert detailed.latest(store)["report"]["notes"]["isomer ratios"] == [{"text": "E : Z: 2 : 1, read from OCH3 3.80 and 3.72", "settle_by": ""}]
    group = next(group for group in fraction.lookalikes()["groups"] if group["kind"] == "stereo")
    assert len(group["ids"]) == 2 and group["word"] == "Found"
    assert group["headline"] == "Methyl cinnamate, E and Z not told apart: 2 stereoisomers the full analysis did not tell apart"
    story = [line["text"] for line in batch.summarize(store)["story"] if "cinnamate" in line["text"]]   # one amount, said once
    assert len(story) == 1 and story[0].endswith("for its 2 listed stereoisomers together: the full analysis did not tell them apart.")


def test_a_set_is_one_row_with_its_own_word_and_sum_and_closes_the_signals_it_owns(fraction, tarragon):
    """A set has its own confidence. Its members, each possible alone, had shown as Possibly rows for
    a reaction's main products, and every signal credited to them stayed contested."""
    store = fraction.store
    pair = {"name": "the dihydrochalcones", "members": [{"name": MAJOR, "smiles": MAJOR_SMILES, "role": "intended product"},
                                                        {"name": MINOR, "smiles": MINOR_SMILES, "role": "side product"}],
            "confidence": "certain", "amount": "1.2", "amount_basis": "OCH3 3.74 and 3.82 together, 3 H", "forms_by": "Both are in the plant.",
            "rests_on": ["c13_lines", "mass_major_ion"], "told_apart_by": 1,
            "assignments": [{"atoms": "C=O", "nucleus": "13C", "shift": "205.9"}]}   # a set that cites no signal is possible
    report = {"compounds": [compound("1,3,5-Trimethoxybenzene (internal standard)", "COc1cc(OC)cc(OC)c1", "certain", "1", "6.08 s, 3 H",
                                     detailed.MEDIUM_ROLE)],
              "sets": [pair], "next_experiments": [{"experiment": "NOESY", "settles": "which ring carries the methoxy"}],
              "unit": "1,3,5-Trimethoxybenzene (internal standard)"}
    analysis_report.keep(fraction.controller, report, fraction.add_structures)
    record = detailed.latest(store)
    assert record["report"]["sets"][0]["name"] == "the dihydrochalcones"
    assert record["report"]["sets"][0]["told_apart_by"] == "NOESY: which ring carries the methoxy"
    verdicts = {entry["name"]: entry for entry in record["report"]["verdicts"].values()}
    assert verdicts[MINOR]["basis"] == "recorded by the report in the dihydrochalcones: certain, 1.2 together"
    fraction.analysis_recorded()
    rows = {row["name"]: row["result"] for row in fraction.structures()}
    assert rows[MINOR]["word"] == "Possibly" and rows[MINOR]["shared"]["ratio"] == pytest.approx(1.2)
    made = next(row for row in fraction.composition()["rows"] if row["name"] == "the dihydrochalcones")
    assert (made["word"], made["state"], made["amount"]) == ("Found", "found", pytest.approx(1.2))
    from reactionnmr.ui.workbench import report_document
    page = report_document.detailed_html(report_document.detailed_section(store, fraction.structures()))
    assert f"set of {MAJOR}, {MINOR}".replace("'", "&#x27;") in page and "OCH3 3.74 and 3.82 together" in page
    # on the ledger a set owns signals as a compound does, by its own confidence
    ids = [item["id"] for item in signal_table.table(tarragon, tarragon.list("analysis")[-1]["sample_id"])["spectra"][0]["items"] if item["snr"] >= 5]
    ethers = dict(pair, name="the ethers", assignments=[{"atoms": "OCH3", "nucleus": "1H", "shift": "3.8 s", "signal": ids[0]}], members=[{"name": "Anisole", "smiles": "COc1ccccc1", "role": "side product"},
                                                                     {"name": "4-Methylanisole", "smiles": "Cc1ccc(OC)cc1", "role": "side product"}])
    for confidence, state in (("probable", "explained"), ("possible", "contested")):
        analysis_report.keep(AnalysisController(tarragon), {"compounds": [], "sets": [dict(ethers, confidence=confidence, rests_on=RESTS_ON.get(confidence, []))],
                                                            "next_experiments": [{"experiment": "13C", "settles": "which ether"}]})
        ledger = {row["id"]: row for row in detailed.latest(tarragon)["report"]["ledger"]}
        assert (ledger[ids[0]]["state"], ledger[ids[0]]["by"]) == (state, "the ethers"), confidence


def test_the_report_needs_per_compound_only_what_a_chemist_decides():
    compounds = analysis_report.SUBMIT_TOOL["input_schema"]["properties"]["compounds"]["items"]
    assert compounds["required"] == ["name", "smiles", "role", "confidence", "rests_on", "amount", "amount_basis"] and "signals" in compounds["properties"]
    assert "residual line, water, TMS and grease: you need not list them" in analysis_report.SUBMIT_TOOL["description"]


def test_the_apps_own_rows_stay_rows_with_its_word_where_the_report_leaves_them_out(tarragon):
    """The NMR solvent's residual, water, TMS and grease are the app's rows (common_impurities.list_background): on a
    nitrosation crude the run's report left out the residual chloroform, and its row went with it."""
    controller = AnalysisController(tarragon)
    app_rows = {item["name"]: item["id"] for item in tarragon.list("candidate") if item.get("known_word")}
    water = compound("Water", "[2H]O[2H]", "probable", "0.3", "4.87 s, 2 H", detailed.MEDIUM_ROLE)   # the report's, isotopes and all
    analysis_report.keep(controller, {"compounds": [compound("Estragole", "C=CCc1ccc(OC)cc1", "certain", "1", "OCH3 3 H"), water]})
    report = detailed.latest(tarragon)["report"]
    rows = {item["name"]: item for item in report["compounds"]}
    assert rows["Water"]["source"] == "report" and rows["Water"]["confidence"] == "probable" and "Water" not in [
        name for name, item in rows.items() if item["source"] == "app"]
    methanol, grease = rows["Methanol (residual of the NMR solvent)"], rows["Long-chain hydrocarbon (grease), drawn as eicosane"]
    assert (methanol["source"], methanol["confidence"], methanol["role"]) == ("app", "certain", detailed.MEDIUM_ROLE)
    assert methanol["reason"].startswith("Residual methanol C-H") and (grease["source"], grease["confidence"]) == ("app", "possible")
    verdicts = {entry["candidate_id"]: entry for entry in report["verdicts"].values()}
    assert verdicts[app_rows["Methanol (residual of the NMR solvent)"]]["basis"].startswith("the app's word, as the report left it out")
    told = detailed.reading(tarragon)["by"]
    assert told[app_rows["Methanol (residual of the NMR solvent)"]]["word"] == "Found"
    assert told[app_rows["Long-chain hydrocarbon (grease), drawn as eicosane"]]["word"] == "Possibly"
    assert told[app_rows["Water"]]["word"] == "Likely"   # the report's water, written as D2O, is the app's water row: the report's word
    # grease has no one structure: a report that names grease in its own drawing keeps the app's grease row out
    analysis_report.keep(controller, {"compounds": [compound("Silicone grease", "C[Si](C)(C)O[Si](C)(C)C", "possible", role=detailed.MEDIUM_ROLE)]})
    assert [item["name"] for item in detailed.latest(tarragon)["report"]["compounds"] if item["source"] == "app"] == [
        "Water", "Methanol (residual of the NMR solvent)"]



def proton(shift, atoms="H", signal=None, **more):
    return dict({"atoms": atoms, "nucleus": "1H", "shift": shift}, **({"signal": signal} if signal else {}), **more)


ACETATE = {"name": "Ethyl acetate", "smiles": "CCOC(C)=O", "confidence": "certain", "rests_on": ["own_1h_multiplets", "h_ratio"],
           "assignments": [proton("4.12 q, J 7.1, 2 H", "OCH2", "M9"), proton("2.05 s, 3 H", "CH3C=O", "M5"), proton("1.26 t, J 7.1, 3 H", "CH3", "M2")]}


def test_the_word_is_the_apps_by_one_rule_from_the_kinds_of_evidence_and_the_assignments():
    """A full 1H pattern is enough for certain; HSQC counts as 1H."""
    word = analysis_report.rule_word
    alone = {"compounds": [ACETATE]}
    assert word(ACETATE, alone) == "certain"   # every hydrogen environment on an own signal, in hydrogen ratio
    assert word(dict(ACETATE, rests_on=["own_1h_multiplets"]), alone) == "probable"   # the ratio not stated: one kind
    partial = dict(ACETATE, assignments=ACETATE["assignments"][:2])
    assert word(partial, {"compounds": [partial]}) == "probable"   # the ethyl CH3 unassigned: not the full pattern
    for kinds, said in ((["own_1h_multiplets", "hmbc_or_cosy"], "certain"), (["own_1h_multiplets", "hsqc"], "probable"),
                        (["hsqc", "second_tube_same_ratio"], "probable"), (["c13_lines", "mass_major_ion"], "certain"),
                        (["mass_major_ion"], "possible"), ([], "possible")):
        assert word(dict(partial, rests_on=kinds), {"compounds": [partial]}) == said, kinds   # the 1H kinds, HSQC, a second tube: one
    # a compound whose whole pattern is one singlet is certain on it, unless another entry claims it, by id or by shift
    acetone = {"name": "Acetone", "smiles": "CC(C)=O", "confidence": "probable", "rests_on": ["own_1h_multiplets"],
               "assignments": [proton("2.17 s, 6 H", "CH3", "M6")]}
    assert word(acetone, {"compounds": [acetone]}) == "certain"
    other = {"name": "Another", "smiles": "CC(=O)O", "confidence": "possible", "rests_on": [], "signals": ["M6"]}
    assert word(acetone, {"compounds": [acetone, other]}) == "possible"   # every signal shared
    by_shift = dict(acetone, assignments=[proton("2.17 s, 6 H", "CH3")])
    unknown = {"name": "Unknown A", "fragment": "a methyl singlet", "assignments": [proton("2.175 s")]}
    assert word(by_shift, {"compounds": [by_shift], "unknowns": [unknown]}) == "possible"
    assert word(dict(acetone, assignments=[proton("2.17 s, 6 H", "CH3", "M6", shared=True)]), {"compounds": [acetone]}) == "possible"
    # own multiplets count only with an own 1H signal; an OH is no part of the pattern
    carbons = dict(acetone, rests_on=["own_1h_multiplets", "c13_lines"], assignments=[{"atoms": "C=O", "nucleus": "13C", "shift": "206.7"}])
    assert word(carbons, {"compounds": [carbons]}) == "probable"
    ethanol = {"name": "Ethanol", "smiles": "CCO", "confidence": "certain", "rests_on": ["own_1h_multiplets", "h_ratio"],
               "assignments": [proton("3.72 q, 2 H", "CH2"), proton("1.24 t, 3 H", "CH3"), proton("1.6 br s, 1 H", "OH")]}
    assert word(ethanol, {"compounds": [ethanol]}) == "certain"
    # a set: the pattern of its member with fewest environments; absent stays absent
    pair = {"name": "two ethers", "members": [{"name": "Anisole", "smiles": "COc1ccccc1"}, {"name": "Dimethyl ether", "smiles": "COC"}],
            "confidence": "probable", "rests_on": ["own_1h_multiplets"], "assignments": [proton("3.4 s, 6 H", "OCH3")]}
    assert word(pair, {"sets": [pair]}) == "certain"
    assert analysis_report._environments("CCO") == (2, 5) and analysis_report._environments("O") == (1, 2)   # water: its own singlet
    gone = {"name": "Benzaldehyde", "smiles": "O=Cc1ccccc1", "at_most": .02, "amount_basis": "no CHO"}
    assert word(gone, {"absent": [gone]}) == "absent" and word(dict(acetone, confidence="absent"), {}) == "absent"


def test_one_entry_is_read_alone_and_a_structure_not_established_is_an_unknown():
    """5 of 37 entries of the newest runs were drawn stand-ins for unknowns."""
    read = analysis_report.read_entry
    made, said = read(dict(ACETATE, smiles="O=C(C)OCC", role="reagent or its by-product", amount="0.3", amount_basis="OCH2 2 H",
                           signals=["m9"]), "compound")
    assert said == "" and made["smiles"] == "CCOC(C)=O" and made["signals"] == ["M9", "M5", "M2"] and made["rests_on"] == ACETATE["rests_on"]
    for name in ("Unassigned minor signals (no structure)", "Aryl sulfide, drawn as diphenyl disulfide", "Candidate for the dimer"):
        made, said = read(dict(ACETATE, name=name, role="side product", amount="", amount_basis=""), "compound")
        assert made is None and "record it under unknowns" in said, name
    made, said = read(dict(ACETATE, name="Long-chain hydrocarbon (grease), drawn as eicosane", smiles="CCCCCCCCCCCCCCCCCCCC",
                           role=detailed.MEDIUM_ROLE, amount="", amount_basis=""), "compound")
    assert said == ""   # the app draws grease as one structure itself
    made, said = read(dict(ACETATE, role="side product", amount="", amount_basis="", rests_on=["a hunch"]), "compound")
    assert made is None and "rests_on lists the kinds of evidence" in said
    unknown = {"name": "Unknown A", "fragment": "a tert-butyl ether, 1.32 s 9 H, HSQC 28.4, HMBC to 77.0", "signals": ["M7"],
               "amount": "0.05", "amount_basis": "1.32 s as 9 H", "tried": "tert-butanol: its carbon is 31.2",
               "candidates": [{"smiles": "CC(C)(C)OC", "settles": "HMBC from 3.2"}], "named_by": 1}
    made, said = read(unknown, "unknown")
    assert said == "" and made["candidates"] == [{"smiles": "COC(C)(C)C", "settles": "HMBC from 3.2"}] and made["named_by"] == 1
    made, said = read(dict(unknown, fragment="", amount_basis="", candidates=[{"smiles": "C", "settles": ""}] * 4, named_by=7), "unknown")
    assert made is None and all(part in said for part in ("needs its fragment", "an amount needs its basis", "at most 3", "named_by is the number"))
    made, said = read({"name": "Benzaldehyde", "smiles": "O=Cc1ccccc1", "at_most": .02, "amount_basis": "no CHO singlet"}, "absent")
    assert said == "" and made["at_most"] == .02


def test_unknowns_rule_words_and_shifts_reach_the_record_the_ledger_and_the_page(tarragon):
    """The word shown is the rule's with Claude's beside it; an unknown is shown by its fragment with no structure; an
    assignment by shift alone explains its signal."""
    from reactionnmr.ui.workbench import report_document
    sample = tarragon.list("analysis")[-1]["sample_id"]
    items = [item for item in signal_table.table(tarragon, sample)["spectra"][0]["items"] if item["snr"] >= 5 and not item.get("owner")
             and item["ppm"] > 1]
    estragole = compound("Estragole", "C=CCc1ccc(OC)cc1", "certain", "1", "OCH3 3 H")
    estragole.update(rests_on=["own_1h_multiplets"], assignments=[proton(f"{items[0]['ppm']:.3f} s, 3 H", "OCH3")])   # by shift, no id
    unknown = {"name": "Unknown A", "fragment": "a methyl singlet", "signals": [items[1]["id"]], "amount": "0.02",
               "amount_basis": f"{items[1]['ppm']:.2f} as 3 H", "tried": "acetone: no carbon at 206", "candidates": [], "named_by": None}
    analysis_report.keep(AnalysisController(tarragon), {"compounds": [estragole], "unknowns": [unknown], "unit": "Estragole"})
    report = detailed.latest(tarragon)["report"]
    kept = report["compounds"][0]
    assert (kept["confidence"], kept["claude_confidence"], kept["rests_on"]) == ("possible", "certain", ["own_1h_multiplets"])
    ledger = {row["id"]: row for row in report["ledger"]}
    assert (ledger[items[0]["id"]]["state"], ledger[items[0]["id"]]["by"]) == ("contested", "Estragole")   # by its shift
    assert (ledger[items[1]["id"]]["state"], ledger[items[1]["id"]]["note"]) == ("unexplained", "Unknown: a methyl singlet")
    told = detailed.reading(tarragon)
    assert {"name": "Unknown: a methyl singlet", "amount": (.02, .02), "text": "0.02", "unknown": True} in told["unlisted"]
    estragole_row = next(entry for entry in told["by"].values() if entry["name"] == "Estragole")
    assert (estragole_row["word"], estragole_row["claude_word"]) == ("Possibly", "Found")
    page = report_document.detailed_html(report_document.detailed_section(tarragon, []))
    assert "Unknown: a methyl singlet" in page and "acetone: no carbon at 206" in page and "own_1h_multiplets; certain by the LLM" in page


def test_the_residual_nmr_solvent_reads_found_and_carries_no_amount_where_hidden(tarragon):
    """The residual solvent shows as found; where its line is hidden it says so, with no amount."""
    controller = AnalysisController(tarragon)
    residual = next(item for item in tarragon.list("candidate") if str(item.get("source")).endswith("nmr solvent"))
    analysis_report.keep(controller, {"compounds": [compound("Methanol", residual["smiles"], "possible", "0.4", "3.31 as 3 H", detailed.MEDIUM_ROLE)]})
    kept = {item["name"]: item for item in detailed.latest(tarragon)["report"]["compounds"]}["Methanol"]
    assert (kept["confidence"], kept["amount"]) == ("certain", "0.4")   # the report's word was possible
    analysis_report.keep(controller, {"compounds": [], "absent": [{"name": "Methanol", "smiles": "CO", "at_most": .01, "amount_basis": "none"}]})
    report = detailed.latest(tarragon)["report"]
    assert report["absent"] == [] and {item["name"]: item["confidence"] for item in report["compounds"]}[residual["name"]] == "certain"
    tarragon.put("candidate", dict(residual, known_word=dict(residual["known_word"], hidden=True, reason="Hidden under other signals.")))
    analysis_report.keep(controller, {"compounds": [compound("Methanol", "CO", "probable", "0.4", "3.31 as 3 H", detailed.MEDIUM_ROLE)]})
    kept = detailed.latest(tarragon)["report"]["compounds"][0]
    assert (kept["confidence"], kept["amount"], kept["reason"]) == ("certain", "", "Hidden under other signals.")


def test_review_faults_of_the_word_rule_are_put_right():
    """An entry that cites no signal is possible whatever it rests on; with the signal table,
    a listed id and the same signal's shift are one own signal, and a signal cited by id in one entry and by shift in
    another is shared."""
    word = analysis_report.rule_word
    bare = dict(ACETATE, rests_on=["hsqc", "c13_lines"], assignments=[])
    assert word(bare, {"compounds": [bare]}) == "possible"
    table = {"spectra": [{"items": [{"id": "M6", "ppm": 2.17, "range_ppm": [2.16, 2.18]}, {"id": "M7", "ppm": 2.30, "range_ppm": [2.29, 2.31]}]}]}
    propanone = {"name": "Butanone", "smiles": "CCC(C)=O", "confidence": "probable", "rests_on": ["own_1h_multiplets", "h_ratio"],
                 "signals": ["M6"], "assignments": [proton("2.17 s, 3 H", "CH3")]}
    places = analysis_report._places(propanone, table)
    assert [place["signal"] for place in places] == ["M6"]   # one signal, cited both ways
    assert [place["signal"] for place in analysis_report._places(propanone)] == [""]   # without the table the listed id is left out
    by_id = {"name": "Acetic acid", "smiles": "CC(=O)O", "confidence": "possible", "rests_on": [], "signals": ["M6"]}
    acetone = {"name": "Acetone", "smiles": "CC(C)=O", "confidence": "probable", "rests_on": ["own_1h_multiplets"],
               "assignments": [proton("2.171 s, 6 H", "CH3")]}
    both = {"compounds": [acetone, by_id]}
    assert word(acetone, both, table) == "possible"   # shared: the id and the shift are one signal
    assert word(acetone, {"compounds": [acetone]}, table) == "certain"


def test_a_next_experiment_past_the_list_is_said_and_submitted_owners_reach_the_ledger(tarragon):
    """named_by past next_experiments failed the run with an IndexError; owners a report
    submits close their signals in the ledger, by id, by shift or by a checks item's id."""
    controller = AnalysisController(tarragon)
    sample = tarragon.list("analysis")[-1]["sample_id"]
    items = [item for item in signal_table.table(tarragon, sample)["spectra"][0]["items"] if item["snr"] >= 5 and not item.get("owner")
             and item["ppm"] > 1]
    unknown = {"name": "Unknown A", "fragment": "a methyl singlet", "signals": [items[0]["id"]], "amount": "", "amount_basis": "",
               "tried": "", "candidates": [], "named_by": 2}
    good = {"compounds": [compound("An ether", "COc1ccccc1", "certain", "0.4", "OCH3")], "unit": "An ether"}
    with pytest.raises(ValueError, match="named_by is the number of the entry of next_experiments, which holds 0"):
        analysis_report.keep(controller, dict(good, unknowns=[unknown]))
    owners = {items[1]["id"]: "artifact", f"{items[2]['ppm']:.3f}": "13C satellite", f"unused {items[3]['ppm']:.3f}": "solvent",
              "hsqc 3.27/35.5": "artifact"}
    analysis_report.keep(controller, dict(good, owners=owners))
    ledger = {row["id"]: row for row in detailed.latest(tarragon)["report"]["ledger"]}
    assert [(ledger[item["id"]]["state"], ledger[item["id"]]["by"].split(" (")[0]) for item in items[1:4]] == [
        ("explained", "artifact"), ("explained", "13C satellite"), ("explained", "solvent")]
    with pytest.raises(ValueError, match="is owned by one of solvent, residue, 13C satellite, artifact"):
        analysis_report.keep(controller, dict(good, owners={items[1]["id"]: "noise"}))


def test_a_listed_drawing_with_an_open_centre_takes_the_verdict_recorded_with_it_set(fraction):
    """A compound listed with centres open was recorded absent with them set, was filed "not
    examined", and its row kept the app's own Found. Recorded present, it was listed a second time."""
    store = fraction.store
    listed, = fraction.add_structures([{"text": "CC(O)C(C)c1ccccc1", "name": "3-Phenyl-2-butanol"}])
    report = {"compounds": [compound(MAJOR, MAJOR_SMILES, "certain", "1", "OCH3 3.74, 3 H", "intended product")],
              "absent": [{"name": "3-Phenyl-2-butanol (as drawn)", "smiles": "C[C@H](O)[C@@H](C)c1ccccc1", "at_most": .03,
                          "amount_basis": "no CH-O multiplet at 3.9"}]}
    said = analysis_report.keep(fraction.controller, report, fraction.add_structures)
    verdict = next(entry for entry in detailed.latest(store)["report"]["verdicts"].values() if entry["candidate_id"] == listed)
    assert (verdict["verdict"], verdict["basis"]) == ("absent", "no CH-O multiplet at 3.9") and said["added"] == []
    fraction.analysis_recorded()
    assert {row["name"]: row["result"]["word"] for row in fraction.structures()}["3-Phenyl-2-butanol"] == "Not found"
    present = {"compounds": [compound("3-Phenyl-2-butanol", "C[C@H](O)[C@@H](C)c1ccccc1", "certain", "0.4", "CH-O 3.9, 1 H")]}
    said = analysis_report.keep(fraction.controller, present, fraction.add_structures)
    assert said["added"] == [] and listed in detailed.latest(store)["by_candidate"]


def test_a_set_s_assignments_are_marked_for_each_of_its_listed_members(fraction):
    """A main component that is a set of two compounds no signal tells apart is still annotated in full: its
    evidence is recorded on the set, and without this neither member's row has one mark."""
    from reactionnmr import assignments
    store = fraction.store
    pair = {"name": "the dihydrochalcones", "members": [{"name": MAJOR, "smiles": MAJOR_SMILES, "role": "intended product"},
                                                        {"name": MINOR, "smiles": MINOR_SMILES, "role": "side product"}],
            "confidence": "certain", "amount": "1.2", "amount_basis": "OCH3 3.74 and 3.82 together, 3 H", "forms_by": "Both are in the plant.",
            "rests_on": ["c13_lines", "mass_major_ion"], "told_apart_by": 1,
            "assignments": [{"atoms": "OCH3", "nucleus": "1H", "shift": "3.74 s, 3 H"}]}
    report = {"compounds": [compound("1,3,5-Trimethoxybenzene (internal standard)", "COc1cc(OC)cc(OC)c1", "certain", "1", "6.08 s, 3 H",
                                     detailed.MEDIUM_ROLE)],
              "sets": [pair], "next_experiments": [{"experiment": "NOESY", "settles": "which ring carries the methoxy"}],
              "unit": "1,3,5-Trimethoxybenzene (internal standard)"}
    analysis_report.keep(fraction.controller, report, fraction.add_structures)
    names = {item["id"]: item["name"] for item in store.list("candidate")}
    marks = [item for item in assignments.from_analysis(store) if abs(item["peak"]["ppm"] - 3.74) < .005]
    assert sorted(names[item["candidate_id"]] for item in marks) == [MINOR, MAJOR]
    assert {item["said"] for item in marks} == {"OCH3"}
