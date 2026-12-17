import pytest
from rdkit import Chem

from reactionnmr.analysis import AnalysisController
from reactionnmr.store import Store
from reactionnmr.reaction_candidates import (catalyst, reaction_checklist, register_checklist)


def wittig():
    return {"reactants": ["O=Cc1ccccc1"],
            "reagents": ["COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1"],
            "products": ["COC(=O)/C=C/c1ccccc1"], "workup": "Ethyl acetate extraction"}


def test_charged_ylide_resonance_form_yields_same_oxide():
    reaction = wittig()
    reaction["reagents"] = ["COC(=O)[CH-][P+](c1ccccc1)(c1ccccc1)c1ccccc1"]
    result = reaction_checklist(reaction)
    assert result["reaction_family"] == "Wittig"
    assert next(c for c in result["candidates"] if c["role"] == "Wittig byproduct")["name"] == "Triphenylphosphine oxide"


def test_invalid_scheme_is_rejected_before_any_registration(tmp_path):
    with Store(tmp_path / "invalid.rnmr") as store:
        controller = AnalysisController(store)
        with pytest.raises(ValueError, match="Invalid structure"):
            register_checklist(controller, {"reactants": ["CCO", "nonsense"]})
        assert not store.list("candidate") and not store.list("generation")


def test_an_observed_mass_ticks_the_proposal_it_fits_and_a_missing_mass_unticks_nothing():
    reaction = {"reactants": ["COC(=O)C1CCCN1C(=O)OC(C)(C)C"], "conditions": "DCM, rt, 16 h"}
    amine = "COC(=O)C1CCCN1"   # proline methyl ester, [M+H]+ 130.086
    plain = {c["smiles"]: c for c in reaction_checklist(reaction)["candidates"]}
    fitted = {c["smiles"]: c for c in reaction_checklist(reaction, [130.1])["candidates"]}
    assert not plain[amine]["suggested"] and fitted[amine]["suggested"]
    assert "m/z 130.1 fits [M+H]+" in fitted[amine]["reason"]
    assert fitted[reaction["reactants"][0]]["suggested"] and sum(c["suggested"] for c in fitted.values()) == 2   # the supplied reactant stays ticked


def test_isomers_of_a_product_are_proposed_unticked_and_only_where_they_can_form():
    from reactionnmr.reaction_candidates import other_stereoisomers, ring_position_isomers

    boronate = "B1(OC(C)(C)C(C)(C)O1)B1OC(C)(C)C(C)(C)O1"
    result = reaction_checklist({"reactants": ["Cc1ccccn1"], "reagents": [boronate],
                                 "products": ["Cc1cc(B2OC(C)(C)C(C)(C)O2)ccn1"]})
    moved = [c for c in result["candidates"] if c["role"] == "Possible regioisomer"]
    assert {c["smiles"] for c in moved} == {Chem.CanonSmiles(s) for s in (   # boron at C3, C5 and C6; the methyl stays
        "Cc1ncccc1B1OC(C)(C)C(C)(C)O1", "Cc1ccc(B2OC(C)(C)C(C)(C)O2)cn1", "Cc1cccc(B2OC(C)(C)C(C)(C)O2)n1")}
    assert not any(c["suggested"] for c in moved)
    # A group that replaces a leaving group, or that the reaction only transforms, has no position isomers.
    assert ring_position_isomers("O=C(Cl)c1ccc(-c2ccccc2)cc1", ["Brc1ccc(C(=O)Cl)cc1", "OB(O)c1ccccc1"]) == []
    assert ring_position_isomers("COC(=O)/C=C/c1ccccc1", ["O=Cc1ccccc1"]) == [] and ring_position_isomers("Cc1ccccc1Br", []) == []
    # One diastereomer of each mirror-image pair; nothing when the only other form is the enantiomer.
    assert other_stereoisomers("C[C@H](O)[C@@H](C)Cl") == ["C[C@H](O)[C@H](C)Cl"]
    assert other_stereoisomers("CC(O)CC") == [] and other_stereoisomers("C[C@H](O)CC") == []
    assert other_stereoisomers("C/C=C/c1ccccc1") == ["C/C=C\\c1ccccc1"]
    result = reaction_checklist({"reactants": ["CC(=O)C(C)Cl"], "products": ["C[C@H](O)[C@@H](C)Cl"]})
    isomer = next(c for c in result["candidates"] if c["role"] == "Possible stereoisomer")
    assert isomer["name"] == "Stereoisomer of product 1" and not isomer["suggested"]


def by_role(reaction, role):
    return {c["smiles"]: c["suggested"] for c in reaction_checklist(reaction)["candidates"] if c["role"] == role}


def test_drawn_reagents_bring_their_by_products():
    coupling = {"reactants": ["OC(=O)c1ccccc1"], "products": ["O=C(NCc1ccccc1)c1ccccc1"],
                "reagents": ["NCc1ccccc1", "C(=NC1CCCCC1)=NC1CCCCC1"]}
    assert by_role(coupling, "Reagent by-product") == {"O=C(NC1CCCCC1)NC1CCCCC1": True}   # dicyclohexylurea
    mitsunobu = {"reactants": ["OCc1ccccc1"], "products": ["c1ccc(COc2ccccc2)cc1"],
                 "reagents": ["Oc1ccccc1", "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "CC(C)OC(=O)N=NC(=O)OC(C)C"]}
    assert by_role(mitsunobu, "Reagent by-product") == {"O=P(c1ccccc1)(c1ccccc1)c1ccccc1": True,
                                                         "CC(C)OC(=O)NNC(=O)OC(C)C": True}
    bromination = {"reactants": ["Cc1ccccc1"], "reagents": ["O=C1CCC(=O)N1Br"], "products": ["BrCc1ccccc1"]}
    assert "O=C1CCC(=O)N1" in by_role(bromination, "Reagent by-product")   # succinimide
    uronium = {"reactants": ["OC(=O)c1ccccc1"], "reagents": ["CN(C)C(On1nnc2cccnc21)=[N+](C)C.F[P-](F)(F)(F)(F)F"]}
    assert set(by_role(uronium, "Reagent by-product")) == {"CN(C)C(=O)N(C)C", "On1nnc2cccnc21"}   # tetramethylurea, HOAt
    # An ester is not an acylating agent: the Wittig reagent's methyl ester gives no acid.
    assert by_role(wittig(), "Reagent by-product") == {}


def test_a_scheme_with_many_repeat_structures_lists_them_unticked(monkeypatch):
    polyol = {"reactants": ["OCC(O)C(O)C(O)C(O)CO"], "reagents": ["BrCc1ccccc1"], "products": ["OCC(O)C(O)C(O)C(O)COCc1ccccc1"]}
    assert all(by_role(polyol, "Possible repeat of the reaction").values())   # seven structures: few enough to rank
    monkeypatch.setattr("reactionnmr.reaction_candidates.MOST_REPEATS_TICKED", 5)
    repeats = by_role(polyol, "Possible repeat of the reaction")
    assert len(repeats) == 7 and not any(repeats.values())


def _listed(reaction):
    from reactionnmr.reaction_candidates import reaction_checklist

    result = reaction_checklist(reaction)
    return {item["smiles"]: item for item in result["candidates"]}, result


def test_what_leaves_in_a_step_is_worked_out_from_the_atoms_the_product_lost():
    from rdkit import Chem
    from reactionnmr.reaction_candidates import BOND_FORMING, REAGENT_ACTIONS, SIDE_REACTIONS, WIDER_REACTIONS, _released

    def rule(name, table):
        return next(row[-2] if table is REAGENT_ACTIONS else row[1] for row in table if row[0] == name)

    def released(smarts, *smiles):
        return _released(smarts, [Chem.MolFromSmiles(text) for text in smiles])

    assert released(rule("Diazonium ion from the anilide", REAGENT_ACTIONS), "CCC(=O)Nc1ccc(C)cc1") == ["CCC(=O)O"]   # the acid, not the amide
    assert released(rule("Ester hydrolysis", SIDE_REACTIONS), "CCOC(=O)c1ccccc1") == ["CCO"]
    assert released(rule("Boc removal", SIDE_REACTIONS), "CC(C)(C)OC(=O)NCc1ccccc1") == ["CC(C)(C)O"]         # after loss of CO2
    assert released(rule("Silyl ether cleavage", SIDE_REACTIONS), "C[Si](C)(C)OCc1ccccc1") == ["C[Si](C)(C)O"]
    assert released(rule("Amide hydrolysis", WIDER_REACTIONS), "CCNC(=O)c1ccccc1") == ["CCN"]
    assert released(rule("Acetal hydrolysis", WIDER_REACTIONS), "c1ccccc1C1OCCO1") == ["OCCO"]
    assert released(rule("O-Benzyl removal", WIDER_REACTIONS), "CCCCCCOCc1ccccc1") == ["Cc1ccccc1"]
    assert released(rule("N-Acylation", BOND_FORMING), "NCc1ccccc1", "CCC(=O)OC(=O)CC") == ["CCC(=O)O"]     # the anhydride's other half
    assert released(rule("O-Alkylation", BOND_FORMING), "Oc1ccccc1", "CCCCOS(=O)(=O)c1ccc(C)cc1") == ["Cc1ccc(S(=O)(=O)O)cc1"]
    # Nothing a tube or a run shows as a compound: water, hydrogen halides, nitrogen, boric acid, methane, formaldehyde.
    assert released(rule("Acid chloride hydrolysis", SIDE_REACTIONS), "CCCCC(=O)Cl") == []
    assert released(rule("Diazotisation", REAGENT_ACTIONS), "Nc1ccc(C)cc1") == []
    assert released(rule("Protodeboronation", SIDE_REACTIONS), "OB(O)c1ccc(C)cc1") == []
    assert released(rule("Aryl methyl ether cleavage", WIDER_REACTIONS), "COc1ccccc1") == []
    assert released(rule("Alkene cleavage", WIDER_REACTIONS), "C=Cc1ccccc1") == [] and released(
        rule("Alkene cleavage", WIDER_REACTIONS), "CCC=Cc1ccccc1") == ["CCC=O"]
    # In the checklist: ticked with its ticked step, whatever its size; not listed for a step the scheme does not promote.
    anilide = {"reactants": ["CC(=O)Nc1ccc(C)cc1"], "reagents": ["CC(C)CCON=O"], "products": []}
    acid = _listed(anilide)[0]["CC(=O)O"]
    assert acid["suggested"] and acid["role"] == "Co-product of a step" and acid["name"] == "Acetic acid"
    assert "Diazonium ion from the anilide" in acid["reason"]
    assert "CC(=O)OC(C)=O" not in _listed(anilide)[0]   # what leaves is not taken a step further (no anhydride of it)
    assert "CC(=O)O" not in _listed({**anilide, "reagents": []})[0]
    ester_only = {"reactants": ["CCOC(=O)c1ccccc1"], "reagents": [], "products": []}
    assert "CCO" not in _listed(ester_only)[0] and "CCO" not in _listed({**ester_only, "conditions": "toluene, 110 C"})[0]
    assert _listed({**ester_only, "conditions": "then aqueous NaOH"})[0]["CCO"]["suggested"]
    ester_aminolysis = {"reactants": ["CCOC(=O)c1ccccc1", "NCc1ccccc1"], "reagents": [], "products": ["O=C(NCc1ccccc1)c1ccccc1"]}
    assert _listed(ester_aminolysis)[0]["CCO"]["role"] == "Co-product of a step"
    acylation = {"reactants": ["NCc1ccccc1"], "reagents": ["CCC(=O)OC(=O)CC"], "products": ["CCC(=O)NCc1ccccc1"]}
    drawn = _listed(acylation)[0]["CCC(=O)O"]   # the step that gives the drawn product releases the acid
    assert drawn["suggested"] and "the step that gives the drawn product" in drawn["reason"]


def test_textbook_generalizations_and_bench_mechanisms():
    from rdkit import Chem

    def has(reaction, smiles):
        listed, _ = _listed(reaction)
        return listed.get(Chem.MolToSmiles(Chem.MolFromSmiles(smiles)))

    # 1. Prototropic tautomer ambident reactivity (N1/N3 benzimidazole, N1/N2 indazole, N/O pyridone)
    benz = {"reactants": ["Cc1ccc2[nH]cnc2c1", "BrCc1ccccc1"], "products": ["Cc1ccc2ncn(Cc3ccccc3)c2c1"]}
    assert has(benz, "Cc1ccc2c(c1)ncn2Cc1ccccc1") and has(benz, "Cc1ccc2c(c1)n(Cc1ccccc1)cn2")
    indazole = {"reactants": ["c1ccc2[nH]ncc2c1", "BrCc1ccccc1"], "products": ["c1ccc(Cn2ncc3ccccc32)cc1"]}
    assert has(indazole, "c1ccc(Cn2ncc3ccccc32)cc1") and has(indazole, "c1ccc(Cn2nc3ccccc3c2)cc1")
    pyridone = {"reactants": ["O=c1cccc[nH]1", "BrCc1ccccc1"], "products": ["O=c1ccccn1Cc1ccccc1"]}
    assert has(pyridone, "c1ccc(COc2ccccn2)cc1")

    # 2. Unified acyl substitution (Cbz-OSu active carbonate, CDI symmetrical urea, ester aminolysis)
    cbz = {"reactants": ["NCc1ccc(O)cc1"], "reagents": ["O=C(OCc1ccccc1)ON1C(=O)CCC1=O"],
           "products": ["O=C(NCc1ccc(O)cc1)OCc1ccccc1"]}
    assert has(cbz, "NCc1ccc(OC(=O)OCc2ccccc2)cc1") and has(cbz, "ON1C(=O)CCC1=O")
    cdi = {"reactants": ["NCc1ccccc1"], "reagents": ["O=C(n1ccnc1)n1ccnc1"], "products": []}
    assert has(cdi, "O=C(NCc1ccccc1)NCc1ccccc1")["suggested"] and has(cdi, "c1c[nH]cn1")

    # 3. Ring openings (epoxide both carbons + hydrolysis, cyclic anhydride) & intramolecular 5/6-cyclisation
    epox = {"reactants": ["C1OC1c1ccccc1", "NCc1ccccc1"], "products": []}
    assert has(epox, "OC(CNc1ccccc1)c1ccccc1") or has(epox, "OCC(NCc1ccccc1)c1ccccc1")
    assert has(epox, "OC(CNCc1ccccc1)c1ccccc1") and has(epox, "OCC(O)c1ccccc1")
    anh = {"reactants": ["O=C1CCC(=O)O1", "NCc1ccccc1"], "products": []}
    assert has(anh, "O=C(O)CCC(=O)NCc1ccccc1")
    lactam = {"reactants": ["COC(=O)CCCCN"], "products": []}
    assert has(lactam, "O=C1CCCCN1")

    # 4. General SNAr (DMF dimethylamination), Glaser diyne, allylic migration, nitrile dimer, Grignard 2x, benzylic NBS
    snar = {"reactants": ["Fc1ccc([N+](=O)[O-])cc1"], "reagents": ["CN(C)C=O"], "products": []}
    assert has(snar, "CN(C)c1ccc([N+](=O)[O-])cc1")["suggested"]
    glaser = {"reactants": ["C#Cc1ccccc1"], "reagents": ["[Cu]I"], "products": []}
    assert has(glaser, "C(#Cc1ccccc1)C#Cc1ccccc1")["suggested"]
    allyl = {"reactants": ["C=CCc1ccccc1"], "products": []}
    assert has(allyl, "CC=Cc1ccccc1")
    nitrile = {"reactants": ["N#Cc1ccccc1"], "conditions": "H2, Pd/C", "products": []}
    assert has(nitrile, "NCc1ccccc1")["suggested"] and has(nitrile, "c1ccc(CNCc2ccccc2)cc1")["suggested"]
    grignard = {"reactants": ["COC(=O)c1ccccc1"], "reagents": ["C[Mg]Br"], "products": []}
    assert has(grignard, "CC(C)(O)c1ccccc1")["suggested"]
    nbs = {"reactants": ["Cc1ccccc1"], "reagents": ["O=C1CCC(=O)N1Br"], "products": ["BrCc1ccccc1"]}
    assert has(nbs, "BrC(Br)c1ccccc1")


def test_the_solvent_and_a_named_quench_are_reactants():
    from rdkit import Chem
    from reactionnmr.reaction_candidates import reacting_reagents

    def canonical(smiles):
        return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))

    aniline = {"reactants": ["Cc1ccc(N)cc1"], "reagents": ["CC(C)CCON=O"], "products": []}
    assert not _listed(aniline)[0][canonical("Cc1ccc(Cl)cc1")]["suggested"]
    assert _listed({**aniline, "conditions": "isoamyl nitrite, then CDCl3"})[0][canonical("Cc1ccc(Cl)cc1")]["suggested"]   # chlorine from the solvent
    chloride = {"reactants": ["O=C(Cl)c1ccccc1", "NCc1ccccc1"], "reagents": [], "products": ["O=C(NCc1ccccc1)c1ccccc1"]}
    assert reacting_reagents(chloride) == [] and canonical("COC(=O)c1ccccc1") not in _listed(chloride)[0]
    quenched = {**chloride, "workup": "quenched with MeOH"}
    assert reacting_reagents(quenched) == ["CO"] and canonical("COC(=O)c1ccccc1") in _listed(quenched)[0]   # the methyl ester
    assert reacting_reagents({"reagents": [], "conditions": "LiAlH4, then acetone"}) == ["CC(C)=O", "CC(C)O"]   # the hydride makes isopropanol of it


def test_forms_of_one_compound_are_tied_to_it():
    from reactionnmr.reaction_candidates import forms

    acid = "Cc1ccc(cc1)B(O)O"
    flask = {"reactants": [acid], "reagents": ["CCC(=O)[O-].[K+]"], "products": []}
    made = {item["name"]: item for item in forms(acid, flask)}
    assert made["Boroxine (anhydride of the boronic acid)"]["smiles"] == "Cc1ccc(B2OB(c3ccc(C)cc3)OB(c3ccc(C)cc3)O2)cc1"
    assert made["Boronate (carboxylate on boron)"]["smiles"] == "CCC(=O)O[B-](O)(O)c1ccc(C)cc1"
    assert "Boronate (hydroxide on boron)" not in made and all(item["form_of"] == "Cc1ccc(B(O)O)cc1" for item in made.values())
    assert [item["smiles"] for item in forms(acid, {"reactants": [acid], "conditions": "K2CO3, water"})
            if item["name"] == "Boronate (hydroxide on boron)"] == ["Cc1ccc([B-](O)(O)O)cc1"]
    listed, _ = _listed(flask)
    assert listed["CCC(=O)O[B-](O)(O)c1ccc(C)cc1"]["role"] == "Other form of a drawn compound"
    assert listed["CCC(=O)O[B-](O)(O)c1ccc(C)cc1"]["preformed_ion"] == "M-"
    # A base as a reagent is listed protonated; as a substrate only when the scheme names an acid.
    assert [item["smiles"] for item in forms("CCN(CC)CC", {"reactants": [], "reagents": ["CCN(CC)CC"]})] == ["CC[NH+](CC)CC"]
    assert forms("CN(C)Cc1ccccc1", {"reactants": ["CN(C)Cc1ccccc1"], "reagents": []}) == []
    assert [item["smiles"] for item in forms("CN(C)Cc1ccccc1", {"reactants": ["CN(C)Cc1ccccc1"], "conditions": "TFA"})] == ["C[NH+](C)Cc1ccccc1"]
    amidine = forms("C1CCC2=NCCCN2CC1", {"reagents": ["C1CCC2=NCCCN2CC1"]})   # DBU takes its proton on the imine nitrogen
    assert [item["smiles"] for item in amidine] == ["C1CCC2=[NH+]CCCN2CC1"]


def test_a_catalyst_is_found_by_any_writing_of_its_name_and_its_cation_is_matched_as_itself():
    from reactionnmr.ions import matches
    from reactionnmr.reaction_candidates import component_mass, preformed_ion

    iridium = catalyst("[Ir(ppy)2(dtbbpy)]PF6")
    for name in ("Ir(ppy)2(dtbbpy)PF6", "ir(ppy)2(dtbbpy)", " [Ir(dtbbpy)(ppy)2]PF6 ", "[Ir(ppy)2(dtbbpy)](PF6)",
                 "[Ir(ppy)2(dtbbpy)]PF6 1 mol %", "[Ir(ppy)2(dtbbpy)]PF6 (2.5 mol%)"):
        assert catalyst(name) == iridium, name
    assert catalyst("Ru(bpy)3Cl2") == catalyst("Ru(bpy)3Cl2·6H2O") == catalyst("[Ru(bpy)3](PF6)2") and catalyst("4CzIPN") and catalyst("fac-Ir(ppy)3")
    assert catalyst("Pd(dppf)Cl2·CH2Cl2") == catalyst("PdCl2(dppf)") != catalyst("Pd(PPh3)4")
    assert catalyst("") is None and catalyst("DMA") is None and catalyst("palladium") is None and catalyst("Ir(ppy)2") is None
    # The cation is read as M+, never as [M+H]+ of a neutral molecule one proton lighter.
    assert preformed_ion(iridium) == "M+" and preformed_ion(catalyst("Ru(bpy)3Cl2")) == "M2+" and preformed_ion(catalyst("4CzIPN")) is None
    assert [(match["adduct"], round(match["mz"], 1)) for match in matches(iridium, [768.3, 769.3, 770.3], tolerance_da=.3, polarity="+")] == [("M+", 769.3)]
    assert abs(component_mass(iridium) - 768.28) < .01 and abs(component_mass("O=Cc1ccccc1") - 106.042) < .001
    assert abs(component_mass(catalyst("Ru(bpy)3Cl2")) - (285.055 - 1.007)) < .01 and component_mass("") is None


def test_a_metal_complex_is_listed_whole_carries_its_ion_and_is_not_reacted(tmp_path):
    from rdkit import Chem

    iridium = catalyst("[Ir(dF(CF3)ppy)2(dtbbpy)]PF6")   # its ligand has aryl fluorides, which an amine would otherwise be arylated by
    flask = {"reactants": ["NCc1ccccc1", "BrCc1ccc(C)cc1"], "reagents": [iridium + ".F[P-](F)(F)(F)(F)F"], "products": ["Cc1ccc(CNCc2ccccc2)cc1"]}
    listed, _ = _listed(flask)
    complexes = [item for item in listed.values() if "Ir" in item["smiles"]]
    assert [item["preformed_ion"] for item in complexes] == ["M+"] and complexes[0]["role"] == "Unreacted reagent"
    assert complexes[0]["smiles"] == Chem.MolToSmiles(Chem.MolFromSmiles(iridium))
    # Drawn as a bare ion beside its ligands, the complex is still one entry, without its hexafluorophosphate.
    apart = "[Ir+3].[c-]1ccccc1-c1ccccn1.[c-]1ccccc1-c1ccccn1.c1ccnc(c1)-c1ccccn1.F[P-](F)(F)(F)(F)F"
    listed, _ = _listed({**flask, "reagents": [apart]})
    assert [(item["preformed_ion"], item["smiles"].count(".")) for item in listed.values() if "Ir" in item["smiles"]] == [("M+", 3)]
    assert not any("c1ccccn1" in smiles and "Ir" not in smiles for smiles in listed)   # no free ligand
    with Store(tmp_path / "complex.rnmr") as store:
        controller = AnalysisController(store)
        register_checklist(controller, flask)
        kept = [candidate for candidate in store.list("candidate") if "Ir" in candidate["smiles"]]
        assert len(kept) == 1 and kept[0]["preformed_ion"] == "M+"


def test_an_earlier_checklists_names_follow_the_checklist_and_the_chemists_do_not(tmp_path):
    """An experiment listed before the names changed gets the new names at its next listing; a name the chemist gave stays."""
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.common_impurities import mark_solvents
    from reactionnmr.reaction_candidates import register_checklist
    from reactionnmr.store import Store

    with Store(tmp_path / "names.rnmr") as store:
        controller = AnalysisController(store)
        reaction = store.put("reaction", {"reactants": ["CC(=O)Nc1ccccc1"], "reagents": ["ClCCl", "CCN(CC)CC"], "products": []})
        old = controller.add_structure("ClCCl", "Unreacted reagent 1 (CH2Cl2)", source="Reaction checklist · Unreacted reagent")
        store.put("candidate", dict(old, generation_provenance=[{"name": "Unreacted reagent 1 (CH2Cl2)"}]))
        mine = controller.add_structure("CCN(CC)CC", "My base", source="manual")
        reaction = store.put("reaction", mark_solvents(reaction))
        assert reaction["solvents"] == ["ClCCl"] and reaction["reagents"] == ["ClCCl", "CCN(CC)CC"] and reaction["reaction_solvent"] == "dichloromethane"
        assert mark_solvents(reaction) is reaction   # read once: what the chemist then sets is not undone
        register_checklist(controller, reaction)
        names = {candidate["smiles"]: candidate["name"] for candidate in store.list("candidate")}
        assert names["ClCCl"] == "Dichloromethane" and names["CCN(CC)CC"] == "My base" and mine["id"]


def _has(reaction, smiles):
    listed, _ = _listed(reaction)
    return listed.get(Chem.MolToSmiles(Chem.MolFromSmiles(smiles)))


def test_condensation_steps_need_only_the_functional_groups_drawn():
    """No flask rule names a ring system or a named reaction: each is tried here on a flask it was not written for."""
    aldehyde = "O=Cc1ccccc1"
    assert _has({"reactants": [aldehyde, "N#CCC#N"], "products": []}, "N#CC(C#N)=Cc1ccccc1")["suggested"]       # a CH2 between two nitriles
    assert _has({"reactants": [aldehyde, "CC1(C)CC(O)=CC(=O)C1"], "products": []}, "CC1(C)CC(=O)C(=Cc2ccccc2)C(=O)C1")["suggested"]   # a 1,3-diketone drawn as its enol
    assert _has({"reactants": [aldehyde, "CC(=O)c1ccccc1"], "products": []}, "O=C(C=Cc1ccccc1)c1ccccc1")["suggested"]   # the chalcone
    assert _has({"reactants": [aldehyde, "CC(C)=CC(C)=O"], "products": []}, "CC(=O)C=C(C)/C=C/c1ccccc1")["suggested"]   # the methyl across the double bond
    assert _has({"reactants": [aldehyde, "Cc1ccccn1"], "products": []}, "C(=C/c1ccccn1)\\c1ccccc1")["suggested"]       # 2-picoline
    assert _has({"reactants": ["NCc1ccccc1", "CC(=O)CC(C)=O"], "products": []}, "CC(=O)/C=C(/C)NCc1ccccc1")["suggested"]
    # A 1,3-dicarbonyl compound reacts at its CH2: its ketone is not also taken as a plain ketone.
    assert not _has({"reactants": [aldehyde, "CCOC(=O)CC(C)=O"], "products": []}, "CCOC(=O)CC(=O)C=Cc1ccccc1")
    chlorides = {"reactants": ["Clc1ccccn1", "Clc1cccnc1"], "products": []}
    assert _has(chlorides, "Oc1ccccn1")["suggested"] is False and not _has(chlorides, "Oc1cccnc1")   # only beside or across from the ring nitrogen


def test_the_three_component_dihydropyridine_flask_is_listed_from_general_steps():
    flask = {"reactants": ["COc1ccc(C=O)cc1", "CCOC(=O)CC(C)=O"], "reagents": ["CC(=O)[O-].[NH4+]", "CCO"],
             "products": ["CCOC(=O)C1=C(C)NC(C)=C(C(=O)OCC)C1c1ccc(OC)cc1"]}
    for smiles in ("CCOC(=O)/C=C(/C)N",                                                    # the enamine of the ketoester
                   "CCOC(=O)C(=Cc1ccc(OC)cc1)C(C)=O",                                      # the aldehyde on its CH2
                   "CCOC(=O)c1c(C)nc(C)c(C(=O)OCC)c1-c1ccc(OC)cc1",                        # the pyridine: the ring N-H gives a hydrogen
                   "CCOC(=O)C1=C(C)NC(/C=C/c2ccc(OC)cc2)=C(C(=O)OCC)C1c1ccc(OC)cc1"):      # the aldehyde on a ring methyl
        assert _has(flask, smiles)["suggested"], smiles
    second = _has(flask, "CCOC(=O)/C=C(N)/C=C/c1ccc(OC)cc1")                                # the aldehyde on the enamine's methyl
    assert second and not second["suggested"] and "second step" in second["reason"]
    assert _has(flask, "CCOC(OCC)c1ccc(OC)cc1")["suggested"] is False                       # the acetal with the solvent


def test_a_ring_one_h2_short_of_aromatic_loses_it_and_the_scheme_decides_the_tick():
    from reactionnmr.reaction_candidates import aromatized

    def made(smiles):
        return aromatized(Chem.MolFromSmiles(smiles))

    def canonical(smiles):
        return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))

    assert made("C1C=CNC=C1") == [("c1ccncc1", True)] and made("C1=CC=CNC1") == [("c1ccncc1", True)]   # 1,4- and 1,2-dihydropyridine
    assert made("C1C=CCC=C1") == [("c1ccccc1", False)]
    assert made("c1ccc2c(c1)CCN2") == [(canonical("c1ccc2[nH]ccc2c1"), False)]            # indoline: nitrogen stays and gives its lone pair
    assert made("C1C=CCO1") == [("c1ccoc1", False)]
    # Not one H2 short: a quaternary carbon, an N-alkyl ring (it would be a pyridinium ion), a ring carbonyl, four saturated members.
    for other in ("CC1(C)C=Cc2ccccc2N1", "CN1C=CCC=C1", "CCOC(=O)C1=C(C)NC(=O)NC1c1ccccc1", "c1ccc2c(c1)CCCC2", "c1ccc2c(c1)CCCO2", "C1CCC=CC1"):
        assert made(other) == [], other
    pyrazoline, pyrazole = "c1ccc(cc1)C1CC(=NN1)c1ccccc1", "c1ccc(-c2cc(-c3ccccc3)[nH]n2)cc1"
    assert _has({"reactants": [pyrazoline], "products": []}, pyrazole)["suggested"] is False   # its two hydrogens leave carbon
    assert _has({"reactants": [pyrazoline], "products": [], "conditions": "air, 60 C"}, pyrazole)["suggested"]


def test_tautomers_do_not_dearomatize_phenols_but_keep_azole_shifts():
    from rdkit import Chem
    from reactionnmr.reaction_candidates import prototropic_tautomers

    phenol = Chem.MolFromSmiles("Oc1ccccc1")
    tauts = [Chem.MolToSmiles(m) for m in prototropic_tautomers(phenol, limit=4)]
    assert tauts == [Chem.MolToSmiles(phenol)]

    indazole = Chem.MolFromSmiles("c1ccc2[nH]ncc2c1")
    ind_tauts = {Chem.MolToSmiles(m) for m in prototropic_tautomers(indazole, limit=4)}
    assert len(ind_tauts) >= 2


def test_aldol_rejects_esters_and_crossed_claisen_forms_beta_diketone():
    from rdkit import Chem
    from reactionnmr.reaction_candidates import BOND_FORMING, _apply

    aldol = next(smarts for name, smarts in BOND_FORMING if name == "Aldol condensation")
    claisen = next(smarts for name, smarts in BOND_FORMING if name == "Crossed Claisen condensation")
    acetophenone = Chem.MolFromSmiles("CC(=O)c1ccccc1")
    methyl_benzoate = Chem.MolFromSmiles("COC(=O)c1ccccc1")
    assert _apply(aldol, [acetophenone, methyl_benzoate]) == []
    dibenzoylmethane = Chem.MolToSmiles(Chem.MolFromSmiles("O=C(CC(=O)c1ccccc1)c1ccccc1"))
    assert dibenzoylmethane in _apply(claisen, [acetophenone, methyl_benzoate])


def test_rule_rounds_conserves_elements_and_stays_fast_on_cbz_protection():
    import time
    from rdkit import Chem
    from reactionnmr.candidate_pool import rule_rounds

    rxn = {
        "reactants": ["O=C(OCc1ccccc1)ON1C(=O)CCC1=O", "NCc1ccc(O)cc1"],
        "products": ["O=C(NCc1ccc(O)cc1)OCc1ccccc1"],
        "reagents": ["CCN(CC)CC"],
        "conditions": "Et3N, DCM, 25 C",
    }
    t0 = time.perf_counter()
    pool = rule_rounds(rxn)
    dt = time.perf_counter() - t0
    assert dt < 4.0
    for entry in pool:
        mol = Chem.MolFromSmiles(entry["smiles"])
        assert mol is not None
        assert not mol.HasSubstructMatch(Chem.MolFromSmarts("[$([NX3+](=O)[O-]),$([NX2]=O),F]"))


def test_coupling_partner_hydrolyses():
    # Sulfonyl chloride -> sulfonic acid
    assert _has({"reactants": ["Cc1ccc(S(=O)(=O)Cl)cc1"], "products": [], "conditions": "Et3N, H2O"},
                "Cc1ccc(S(=O)(=O)O)cc1")["suggested"]
    # Isocyanate -> aniline (via carbamic acid decarboxylation)
    assert _has({"reactants": ["O=C=Nc1ccccc1"], "products": [], "conditions": "H2O"},
                "Nc1ccccc1")["suggested"]
    # Pinacol boronate ester -> boronic acid
    assert _has({"reactants": ["CC1(C)OB(c2ccccc2)OC1(C)C"], "products": [], "conditions": "K2CO3, H2O"},
                "OB(O)c1ccccc1")["suggested"]


def test_cross_coupling_and_ligand_phenyl_transfer():
    # Sonogashira coupling
    assert _has({"reactants": ["Brc1ccccc1", "C#Cc1ccc(C)cc1"], "products": ["Cc1ccc(C#Cc2ccccc2)cc1"],
                 "conditions": "Pd(PPh3)2Cl2, CuI, Et3N"},
                "Cc1ccc(C#Cc2ccccc2)cc1") is not None
    # Heck linear + branched
    heck_rxn = {"reactants": ["Brc1ccccc1", "C=CC(=O)OC"], "products": ["COC(=O)/C=C/c1ccccc1"],
                "conditions": "Pd(OAc)2, PPh3, Et3N"}
    assert _has(heck_rxn, "C=C(c1ccccc1)C(=O)OC") is not None
    # Pd(PPh3)4 phenyl transfer onto aryl bromide -> biphenyl
    assert _has({"reactants": ["Brc1ccc(C)cc1"], "products": [], "conditions": "Pd(PPh3)4, K2CO3"},
                "Cc1ccc(-c2ccccc2)cc1")["suggested"]


def test_epoxidation_and_baeyer_villiger():
    assert _has({"reactants": ["C=Cc1ccccc1"], "products": [], "conditions": "mCPBA, DCM"},
                "c1ccc(C2CO2)cc1") is not None
    # Acyclic Baeyer-Villiger (acetophenone -> phenyl acetate)
    assert _has({"reactants": ["CC(=O)c1ccccc1"], "products": [], "conditions": "mCPBA, DCM"},
                "CC(=O)Oc1ccccc1") is not None
    # Cyclic Baeyer-Villiger (cyclohexanone -> epsilon-caprolactone)
    assert _has({"reactants": ["O=C1CCCCC1"], "products": [], "conditions": "mCPBA, DCM"},
                "O=C1CCCCCO1") is not None


def test_deoxyhalogenation_protecting_groups_and_tert_butylation():
    # Deoxychlorination of alcohol
    assert _has({"reactants": ["OCc1ccccc1"], "products": [], "conditions": "SOCl2, DCM"},
                "ClCc1ccccc1")["suggested"]
    # Deoxyfluorination of alcohol
    assert _has({"reactants": ["OCc1ccccc1"], "products": [], "conditions": "DAST, DCM"},
                "FCc1ccccc1")["suggested"]
    # tert-Butyl ether cleavage
    assert _has({"reactants": ["CC(C)(C)Oc1ccccc1"], "products": [], "conditions": "TFA, DCM"},
                "Oc1ccccc1")["suggested"]
    # Sulfonamide cleavage
    assert _has({"reactants": ["Cc1ccc(S(=O)(=O)Nc2ccccc2)cc1"], "products": [], "conditions": "HBr, AcOH"},
                "Nc1ccccc1") is not None
    # Friedel-Crafts tert-butylation from Boc under acid
    assert _has({"reactants": ["CC(C)(C)OC(=O)n1ccc2ccccc21"], "products": ["c1ccc2[nH]ccc2c1"],
                 "conditions": "TFA, DCM"},
                "CC(C)(C)c1cc2ccccc2[nH]1")["suggested"]


def test_protodecarboxylation_nitro_dimers_acyl_migration_and_curtius():
    # Protodecarboxylation
    assert _has({"reactants": ["O=C(O)c1ccc([N+](=O)[O-])cc1"], "products": [], "conditions": "150 C"},
                "O=[N+]([O-])c1ccccc1") is not None
    # Nitro reduction azoxy dimer
    assert _has({"reactants": ["O=[N+]([O-])c1ccccc1"], "products": ["Nc1ccccc1"], "conditions": "H2, Pd/C"},
                "[O-][N+](c1ccccc1)=Nc1ccccc1") is not None
    # Intramolecular O -> N acyl migration (2-aminoethyl benzoate -> N-(2-hydroxyethyl)benzamide)
    assert _has({"reactants": ["NCCOC(=O)c1ccccc1"], "products": [], "conditions": "Et3N, MeOH"},
                "O=C(NCCO)c1ccccc1") is not None
    # Curtius rearrangement (benzoyl azide -> phenyl isocyanate + aniline; acid + DPPA -> isocyanate)
    assert _has({"reactants": ["O=C(N=[N+]=[N-])c1ccccc1"], "products": [], "conditions": "toluene, 90 C"},
                "O=C=Nc1ccccc1") is not None
    assert _has({"reactants": ["O=C(N=[N+]=[N-])c1ccccc1"], "products": [], "conditions": "toluene, 90 C"},
                "Nc1ccccc1") is not None
    assert _has({"reactants": ["O=C(O)c1ccccc1"], "products": [], "conditions": "DPPA, Et3N, toluene"},
                "O=C=Nc1ccccc1")["suggested"]


def test_acyl_smarts_excludes_ordinary_esters_acids_and_carbamates_and_blocks_imidic_tautomers():
    import time
    from reactionnmr.candidate_pool import rule_rounds

    rxn = {
        "reactants": ["CCOC(=O)c1ccc(N)cc1", "ClC(=O)c1ccccc1"],
        "products": ["CCOC(=O)c1ccc(NC(=O)c2ccccc2)cc1"],
        "reagents": [],
        "conditions": "",
    }
    listed, _ = _listed(rxn)
    # Ethyl ester must NOT be treated as an active acylating agent in N-Acylation again.
    bad_oligomer = Chem.MolToSmiles(Chem.MolFromSmiles("CCOC(=O)c1ccc(NC(=O)c2ccc(N)cc2)cc1"))
    assert bad_oligomer not in listed or listed[bad_oligomer]["role"] != "Possible repeat of the reaction"
    # Acyclic imidic acid tautomers (-N=C(OH)-) must not appear.
    assert not any("N=C(O)c" in smi for smi in listed)
    t0 = time.perf_counter()
    rule_rounds(rxn)
    assert time.perf_counter() - t0 < 15.0


def test_drawn_reagent_smarts_trigger_named_conditions_without_text():
    from reactionnmr.reaction_candidates import named_conditions

    def check(reagent_smiles):
        return named_conditions({"reactants": ["c1ccccc1"], "products": ["c1ccccc1"],
                                 "reagents": [reagent_smiles], "conditions": ""})

    mcpba = check("O=C(OO)c1cccc(Cl)c1")
    assert mcpba["peroxide"] and mcpba["oxidant"] and not mcpba["cleaving oxidant"]
    assert check("CC(C)(C)OO")["peroxide"]
    pdpph3 = check("[Pd](P(c1ccccc1)(c1ccccc1)c1ccccc1)(P(c1ccccc1)(c1ccccc1)c1ccccc1)(P(c1ccccc1)(c1ccccc1)c1ccccc1)P(c1ccccc1)(c1ccccc1)c1ccccc1")
    assert pdpph3["palladium"] and pdpph3["aryl phosphine"]
    assert check("[K+].[K+].[O-]C(=O)[O-]")["water or base"]
    assert check("FB(F)F")["acid"]
    assert check("FC(F)(F)S(=O)(=O)O[Si](C)(C)C")["acid"]
    assert check("O=P(Br)(Br)Br")["deoxybrominating"]
    assert check("O=[Mn]=O")["oxidant"]


def test_heteroarene_n_protecting_group_cleavages():
    indole = "c1ccc2[nH]ccc2c1"
    for smi in ("O=C(OCc1ccccc1)n1ccc2ccccc21", "Cc1ccc(S(=O)(=O)n2ccc3ccccc32)cc1", "c1ccc(Cn2ccc3ccccc32)cc1"):
        assert _has({"reactants": [smi], "products": [], "conditions": "DCM"}, indole) is not None
    assert _has({"reactants": ["c1ccc(C(c2ccccc2)(c2ccccc2)n2cnc3ccccc32)cc1"], "products": [], "conditions": "DCM"},
                "c1ccc2[nH]cnc2c1") is not None


def test_dmf_snar_and_mcpba_alkene_selectivity():
    amide = {
        "reactants": ["O=C(O)c1ccc(F)cc1", "NCc1ccc(OC)cc1"],
        "products": ["COc1ccc(CNC(=O)c2ccc(F)cc2)cc1"],
        "reagents": ["CCN=C=NCCCN(C)C", "CCN(CC)CC"],
        "conditions": "EDC, HOBt, Et3N, DMF, 25 C",
    }
    assert _has(amide, "CN(C)c1ccc(C(=O)O)cc1") is None
    mcpba_rxn = {
        "reactants": ["CC(=O)c1ccc(C=CC)cc1"],
        "products": ["CC(=O)c1ccc(C2OC2C)cc1"],
        "reagents": ["O=C(OO)c1cccc(Cl)c1"],
        "conditions": "mCPBA, DCM, 0 C",
    }
    assert _has(mcpba_rxn, "CC(=O)Oc1ccc(C=CC)cc1")["suggested"]
    assert _has(mcpba_rxn, "CC(=O)c1ccc(C=O)cc1")["suggested"] is False


def test_every_reaction_template_compiles_and_the_amide_and_lactam_rules_give_whole_molecules():
    from rdkit.Chem import AllChem

    import reactionnmr.reaction_candidates as tables

    def templates(value):
        if isinstance(value, str):
            return [value] if ">>" in value else []
        return [text for item in value for text in templates(item)] if isinstance(value, (list, tuple)) else []

    found = {name: templates(getattr(tables, name)) for name in dir(tables) if name.isupper()}
    assert sum(map(len, found.values())) > 150
    for name, rules in found.items():
        for smarts in rules:
            rule = AllChem.ReactionFromSmarts(smarts.replace("[X]", "Cl"))   # the halogen of HALOGENATIONS is filled in at use
            assert rule.Validate(silent=True)[1] == 0, (name, smarts)

    def products(name, table, smiles):
        made = set()
        for smarts in (row[-2] if table is tables.REAGENT_ACTIONS else row[1] for row in table if row[0] == name):
            for outcome in AllChem.ReactionFromSmarts(smarts).RunReactants((Chem.MolFromSmiles(smiles),)):
                for product in outcome:
                    Chem.SanitizeMol(product)
                made.add(".".join(sorted(Chem.MolToSmiles(product) for product in outcome)))
        return made

    hydrolysis = ("Amide hydrolysis", tables.WIDER_REACTIONS)
    assert products(*hydrolysis, "CC(=O)Nc1ccccc1") == {"CC(=O)O.Nc1ccccc1"}
    assert products(*hydrolysis, "CN(C)C(=O)c1ccccc1") == {"CNC.O=C(O)c1ccccc1"}
    assert products(*hydrolysis, "O=C1CCCCN1c1ccccc1") == {"O=C(O)CCCCNc1ccccc1"}   # a lactam opens to one amino acid
    assert products(*hydrolysis, "O=C1CCCN1") == {"NCCCC(=O)O"}
    assert products(*hydrolysis, "O=C1CCCCCN1") == {"NCCCCCC(=O)O"}
    assert products(*hydrolysis, "CC(=O)NC1CCC(=O)NC1") == {"CC(=O)O.NC1CCC(=O)NC1", "CC(=O)NC(CN)CCC(=O)O"}
    chlorination = ("Lactam deoxychlorination", tables.REAGENT_ACTIONS)
    assert products(*chlorination, "O=c1cccc[nH]1") == {"Clc1ccccn1"}
    assert products(*chlorination, "O=c1ccc2ccccc2[nH]1") == {"Clc1ccc2ccccc2n1"}
    assert products(*chlorination, "O=c1[nH]cnc2ccccc12") == {"Clc1ncnc2ccccc12"}
