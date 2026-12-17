"""Reference-pattern screening must never manufacture mixture assignments."""

import numpy as np

from reactionnmr.analysis import AnalysisController
from reactionnmr.common_impurities import screen
from reactionnmr.comparison import split_lines
from reactionnmr.store import Store


def trace(solvent_peak=False, complete=True):
    x = np.linspace(10.2, -.3, 60001)
    y = np.zeros(len(x))
    lines = [(2.05, 1.)]
    if complete:
        lines += split_lines(4.12, [7, 7, 7], 400) + split_lines(1.26, [7, 7], 400)
    if solvent_peak:
        lines += [(7.26, 1)]
    for center, height in lines:
        y += height * np.exp(-.5*((x-center)/.0009)**2)
    return x, y


def test_conflict_blocks_hints_and_reference_review_is_disclosed():
    x, y = trace()
    result = screen(x, y, "CDCl3", metadata={"name": "crude_MeOD", "frequency_mhz": 400})
    assert result["status"] == "needs-solvent-review" and not result["flags"]
    provisional = screen(x, y, "CDCl3", metadata={"frequency_mhz": 400}, alignment_status="review")
    assert provisional["warnings"] and provisional["flags"]
    assert screen(x, y, None)["flags"] == []
    assert screen(x, y, "CDCl3", isotope="13C")["status"] == "unsupported"


# ---- the table's 13C shifts and C-H pairs, and compounds whose whole measured pattern is seen ----

from rdkit import Chem   # noqa: E402

from reactionnmr.common_impurities import register_seen, seen   # noqa: E402

WINDOW = [[0., 10.], [0., 160.]]
ESTER = Chem.MolToSmiles(Chem.MolFromSmiles("CCOC(C)=O"))


def proton(x, y):
    return ("1H", "chloroform", (x, y, {"frequency_mhz": 400}, "aligned"), None)


def singlets(*positions):
    x = np.linspace(10.2, -.3, 60001)
    return x, sum(np.exp(-.5 * ((x - centre) / .0009) ** 2) for centre in positions)


def names(detected, **options):
    return {entry["name"]: entry["seen"] for entry in seen(None, detected=(detected, options.get("listed", set())))}


def test_an_hsqc_decides_and_a_crowded_1h_spectrum_only_adds():
    pairs = [[2.05, 21.0], [4.07, 60.3], [1.22, 14.2]]      # ethyl acetate's three C-H positions, within the picker's merge width
    assert names([("HSQC", "chloroform", pairs, WINDOW)]) == {"ethyl acetate": {"HSQC": 3}}
    assert names([proton(*singlets(2.05)), ("HSQC", "chloroform", pairs, WINDOW)]) == {"ethyl acetate": {"HSQC": 3}}
    assert names([proton(*trace()), ("HSQC", "chloroform", pairs[:2], WINDOW)]) == {}       # the 1H pattern is there, a cross-peak is not
    assert names([proton(*trace()), ("HSQC", "chloroform", pairs, WINDOW)]) == {"ethyl acetate": {"1H": 3, "HSQC": 3}}
    assert names([("HSQC", "chloroform", pairs[:2], [[0., 10.], [18., 160.]])]) == {}        # two cross-peaks, the third outside the window: too few


def test_a_seen_residue_is_added_to_the_compound_list_with_its_source(tmp_path):
    with Store(tmp_path / "seen.rnmr") as store:
        controller = AnalysisController(store)
        entries = seen(None, detected=([proton(*trace())], set()))
        (added,) = register_seen(controller, entries)
        candidate = store.get("candidate", added)
        assert candidate["name"] == "Ethyl acetate" and "Residue table" in " ".join(candidate["sources"])
        assert "10.1021/om100106e" in candidate["generation_provenance"][-1]["reason"]
        assert register_seen(controller, entries) == []


def test_a_small_molecule_the_knowns_found_is_listed_as_a_residue_once(tmp_path, monkeypatch):
    """Acetone explained a 1H singlet and its HSQC cross-peak: it is listed as a solvent or workup residue (so it takes a
    word and an amount), once however many signals or timepoints it explains; a known that is not a small molecule
    (the NMR solvent) is not listed; and not where a listed compound still in play predicts a methyl there."""
    from reactionnmr import common_impurities, knowns, screening_workflow
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    rows = [{"experiment_id": "e1", "owner": "acetone", "corrected": [2.17]}, {"experiment_id": "e2", "owner": "acetone", "corrected": [2.15, 30.9]},
            {"experiment_id": "e1", "owner": "nmr solvent", "corrected": [7.26]}]
    monkeypatch.setattr(knowns, "explained", lambda store, sample_id, screen=None: rows)
    monkeypatch.setattr(screening_workflow, "saved_screen", lambda store, sample_id: None)
    with Store(tmp_path / "residue.rnmr") as store:
        controller = AnalysisController(store)
        added = common_impurities.list_explained(controller, ["s1", "s2"])
        listed = [store.get("candidate", identifier) for identifier in added]
        assert [(item["name"], item["source"]) for item in listed] == [("Acetone", "Residue table · Solvent or workup residue")]
        assert common_impurities.list_explained(controller, ["s1"]) == []   # already listed
    # a listed compound in play predicting a C-H at the small molecule's cross-peak keeps it (DBU's ring CH2 against
    # acetic acid); named through an HMBC, its hydrogens near the line with a carbon of its own near the HMBC's carbon
    assert common_impurities._signal_predicted([([1.78, 1.78], [(1.78, 20.5)], [20.5])], 1.94, 20.9)
    assert not common_impurities._signal_predicted([([2.12, 2.12, 2.12], [(2.12, 23.5)], [23.5])], 2.17, 30.9)   # carbon elsewhere
    assert not common_impurities._signal_predicted([([1.96, 1.96, 1.96], [(1.96, 1.8)], [1.8, 117.9])], 2.06, None, 172.4)   # CH3CN
    assert common_impurities._signal_predicted([([2.12, 2.12, 2.12], [(2.12, 24.4)], [24.4, 170.0])], 2.06, None, 172.4)   # an acetyl

def test_a_residue_is_offered_by_its_carbons_where_its_1h_line_moved_and_not_by_rows_a_listed_compound_explains():
    """A concentrated crude moved acetonitrile's singlet from 2.10 to 1.865 (0.08 per standard, never named): its CH3
    carbon (1.65) and the HMBC to its nitrile (116.5) still name it. A tosyl group's CH3 and ring rows fit toluene but are
    claimed by a listed compound, and a lone CH3 near methanol's carbon is one carbon: neither is offered."""
    from reactionnmr.common_impurities import by_carbons

    def row(ident, h, c, sign="+", hmbc=(), claimed=()):
        return {"id": ident, "h": h, "c": c, "sign": sign, "hmbc": list(hmbc), "claimed": list(claimed)}

    rows = [row("H1", 1.865, 1.65, hmbc=[116.5]), row("H2", 2.348, 21.47, hmbc=[142.8, 129.3], claimed=["C4"]),
            row("H3", 7.12, 126.0, claimed=["C4"]), row("H4", 7.21, 128.4, claimed=["C4"]), row("H5", 7.22, 129.29, hmbc=[137.4], claimed=["C4"]),
            row("H6", 3.40, 50.1)]
    offered = {offer["name"]: offer for offer in by_carbons(rows, "chloroform")}
    assert list(offered) == ["acetonitrile"] and offered["acetonitrile"]["rows"] == ["H1"]
    assert "proposal to test, never a result" in offered["acetonitrile"]["sentence"]
    assert not by_carbons(rows, "chloroform", listed={"CC#N"})   # listed already: the sheet has it
    assert not by_carbons([row("H1", 1.865, 1.65, hmbc=[])], "chloroform")   # one carbon only
    assert not by_carbons([row("H1", 1.865, 1.65, sign="-", hmbc=[116.5])], "chloroform")   # a CH2 by its sign


def test_a_residue_is_offered_only_where_all_its_rows_share_one_1h_offset():
    """A medium moves one compound's lines alike: ethyl acetate's OCH2 and acetyl rows at the table's places with its CH3
    taken from another compound's 0.96 / 13.4 (0.30 off) is not ethyl acetate; with its own CH3 row it is."""
    from reactionnmr.common_impurities import by_carbons

    def row(ident, h, c, sign, hmbc=()):
        return {"id": ident, "h": h, "c": c, "sign": sign, "hmbc": list(hmbc), "claimed": []}

    rows = [row("H1", 4.08, 60.2, "-", [171.1]), row("H2", 2.07, 20.9, "+", [171.1]), row("H3", 0.96, 13.4, "+")]
    assert "ethyl acetate" not in {offer["name"] for offer in by_carbons(rows, "chloroform")}   # its CH3 has no row at the offset
    offered = {offer["name"]: offer for offer in by_carbons(rows + [row("H4", 1.24, 14.1, "+")], "chloroform")}
    assert set(offered["ethyl acetate"]["rows"]) == {"H1", "H2", "H4"}
    # rows that three listed compounds claim (phenyl CH of a crude's products) are evidence of no residue
    phenyl = [dict(row(f"P{index}", h, c, "+"), claimed=["C1", "C2", "C3"]) for index, (h, c) in enumerate(((7.26, 128.5), (7.18, 128.5), (7.18, 126.0)))]
    assert "toluene" not in {offer["name"] for offer in by_carbons(phenyl + [row("H5", 2.40, 22.0, "+", [137.9])], "chloroform")}


def test_a_residue_resting_only_on_benzenoid_aromatic_rows_is_not_offered():
    """Imidazole was offered on two aromatic C-H rows (7.63 / 134.5, the main product's ring CH, and 7.15 / 122.8) that
    any arene of the crude can give: a residue needs one carbon outside that region."""
    from reactionnmr.common_impurities import by_carbons

    rows = [{"id": "H14", "h": 7.63, "c": 134.5, "sign": "+", "hmbc": [], "claimed": ["C1"]},
            {"id": "H30", "h": 7.15, "c": 122.8, "sign": "+", "hmbc": [], "claimed": []}]
    assert "imidazole" not in {offer["name"] for offer in by_carbons(rows, "chloroform")}


def test_a_solvent_is_read_by_its_name_or_its_smiles_and_neither_is_none(capfd):
    from reactionnmr.common_impurities import smiles_of
    assert smiles_of("dichloromethane") == smiles_of("Dichloromethane") == smiles_of("C(Cl)Cl") == "ClCCl"
    assert smiles_of("dimethylacetamide") == "CC(=O)N(C)C"
    assert smiles_of("not a solvent") is None and smiles_of("") is None
    assert "SMILES Parse Error" not in capfd.readouterr().err   # a name never reaches RDKit's parser


def test_a_residual_nmr_solvent_whose_line_is_hidden_is_found_with_no_amount(monkeypatch):
    """The residual solvent shows as found; where its line is hidden the row says so and has no amount."""
    from reactionnmr import common_impurities, knowns
    monkeypatch.setattr(knowns, "_sample", lambda store, sample_id: ([], {}, "chloroform", None))
    monkeypatch.setattr(knowns, "reference", lambda store, sample_id: {})
    wanted = {}
    common_impurities._residual_and_tms(None, "s1", [], {"chloroform": "ClC(Cl)Cl"}, wanted)
    name, kind, state, why, _owner, hidden = wanted["ClC(Cl)Cl"]
    assert (kind, state, hidden) == ("nmr solvent", "found", True) and "hidden under other signals" in why and "no amount" in why
    pinned = {"ClC(Cl)Cl": ("Chloroform (residual of the NMR solvent)", "nmr solvent", "found", "residual chloroform at 7.26", "nmr solvent", False)}
    common_impurities._residual_and_tms(None, "s1", [], {"chloroform": "ClC(Cl)Cl"}, pinned)
    assert pinned["ClC(Cl)Cl"][-1] is False   # a line the knowns pinned stays as it was
