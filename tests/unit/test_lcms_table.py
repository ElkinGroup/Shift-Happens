"""The LC-MS table the sheet prints: components with the listed compounds their ions match, and the major ions no listed
compound explains, from what Analyze already computed (made-up runs)."""
from reactionnmr import headless, lcms, lcms_table
from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store


def component(minutes, mass, ions, uv=None):
    return {"id": f"c{minutes}", "retention_time_min": minutes, "uv": uv, "neutral_mass": mass, "ionizes": bool(ions),
            "mass_from": [{"ion": label, "mz": mz, "snr": snr} for label, mz, snr in ions],
            "ions": [{"mz": mz, "snr": snr, "polarity": "+", "role": "family"} for _, mz, snr in ions], "background": False, "contaminant": None}


def test_each_component_names_the_listed_compounds_its_ions_match_and_each_open_ion_its_formulas_and_structure(tmp_path, monkeypatch):
    run = [component(3.10, 120.1, [("[M+H]+", 121.07, 400.)], {"share": .62, "lambda_max_nm": 245.}),   # acetophenone's own ion
           component(4.02, 142.1, [("[M+Na]+", 143.05, 10.)]),                                          # its sodium adduct, weak: a clue
           component(5.20, 180.1, [("[M+H]+", 181.09, 90.)]),                                           # no listed compound
           component(6.00, None, [])]                                                                   # no UV peak, no mass: left out
    monkeypatch.setattr(lcms, "components", lambda *args, **options: run)
    monkeypatch.setattr(headless, "run_settings", lambda store, sample_id, settings: {"lcms_peaks": ["made up"], "mz_tolerance_da": .3})
    monkeypatch.setattr(headless, "open_mass_words", lambda store, sample_id, minutes=None, mass=None, tolerance=.3:
                        "fits two units of the ketone less 2 H (C16H14O2); no structure reached by the app's steps")
    with Store(tmp_path / "lc.rnmr") as store:
        controller = AnalysisController(store)
        own = controller.analysis["sample_id"]
        ketone = controller.add_structure("CC(=O)c1ccccc1", "acetophenone")["id"]
        store.put(headless.LCMS_EVIDENCE, {"id": own, "results": {}, "open_peaks": [
            {"time_min": 5.20, "mz": [181.09], "uv_share": None, "new": True, "main_ion": None}]})
        found = lcms_table.table(store, own)
    first, clue, other = found["components"]
    assert first["listed"] == [{"candidate_id": ketone, "name": "acetophenone", "adduct": "[M+H]+", "mz": 121.1, "seen": True}]
    assert first["line"] == ("3.10 min · UV 62 % (245 nm) · M 120.1 from [M+H]+ 121.1 (S/N 400) · acetophenone seen as [M+H]+ 121.1")
    assert clue["listed"][0]["seen"] is False and "acetophenone a clue only as [M+Na]+ 143.1" in clue["line"]   # under S/N 25
    assert other["listed"] == [] and other["line"].endswith("no listed compound")
    open_ion, = found["unmatched"]
    assert open_ion["neutral_mass"] == 180.1 and open_ion["fitting"] >= 1 and " · new · " in open_ion["line"]
    assert open_ion["line"].endswith("no structure reached by the app's steps") and "M 180.1: " in open_ion["line"]


def test_a_compound_seen_only_as_a_groups_fragment_is_seen_as_the_fragment(tmp_path, monkeypatch):
    """Possibly from fragment: combine's rule, in the table Claude reads."""
    run = [component(2.00, 151.1, [("[M+H]+", 152.07, 30.)]),    # a Boc benzylamine's [M+H-C4H8]+ alone, S/N 30
           component(3.00, 151.1, [("[M+H]+", 152.07, 10.)])]    # the same, S/N 10: a clue
    monkeypatch.setattr(lcms, "components", lambda *args, **options: run)
    monkeypatch.setattr(headless, "run_settings", lambda store, sample_id, settings: {"lcms_peaks": ["made up"], "mz_tolerance_da": .3})
    with Store(tmp_path / "lc.rnmr") as store:
        controller = AnalysisController(store)
        boc = controller.add_structure("CC(C)(C)OC(=O)NCc1ccccc1", "Boc benzylamine")["id"]
        seen, weak = lcms_table.table(store, controller.analysis["sample_id"])["components"]
    assert seen["listed"] == [{"candidate_id": boc, "name": "Boc benzylamine", "adduct": "[M+H-C4H8]+", "mz": 152.1, "seen": True, "fragment": True}]
    assert seen["line"].endswith("Boc benzylamine seen as the fragment [M+H-C4H8]+ 152.1")
    assert weak["listed"][0]["seen"] is False and weak["line"].endswith("Boc benzylamine a clue only as [M+H-C4H8]+ 152.1")
