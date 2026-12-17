"""Scheme files are written here from the CDXML, RXN and MOL format rules, then read through RDKit."""
import pytest
from rdkit import Chem
from rdkit.Chem import rdChemReactions

from reactionnmr.adapters.scheme_files import read_scheme, scheme_from_text
from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.store import Store

ACID = ('<fragment id="1"><n id="2" p="60 110" Element="6"/><n id="3" p="74 102" Element="6"/><n id="4" p="88 110" Element="8"/>'
        '<n id="5" p="74 88" Element="8"/><b B="2" E="3"/><b B="3" E="4"/><b B="3" E="5" Order="2"/></fragment>')
ETHANOL = ('<fragment id="10"><n id="11" p="140 110" Element="6"/><n id="12" p="154 102" Element="6"/>'
           '<n id="13" p="168 110" Element="8"/><b B="11" E="12"/><b B="12" E="13"/></fragment>')
ESTER = ('<fragment id="20"><n id="21" p="310 110" Element="6"/><n id="22" p="324 102" Element="6"/><n id="23" p="338 110" Element="8"/>'
         '<n id="24" p="324 88" Element="8"/><n id="25" p="352 102" Element="6"/><n id="26" p="366 110" Element="6"/>'
         '<b B="21" E="22"/><b B="22" E="23"/><b B="22" E="24" Order="2"/><b B="23" E="25"/><b B="25" E="26"/></fragment>')
SULFURIC = ('<fragment id="40"><n id="41" p="220 85" Element="8"/><n id="42" p="232 78" Element="16"/><n id="43" p="244 85" Element="8"/>'
            '<n id="44" p="232 64" Element="8"/><n id="45" p="232 92" Element="8"/><b B="41" E="42"/><b B="42" E="43"/>'
            '<b B="42" E="44" Order="2"/><b B="42" E="45" Order="2"/></fragment>')
CONDITIONS = '<t id="60" p="205 122" BoundingBox="205 114 265 126"><s font="3" size="10">toluene, 110 &#176;C,\n4 h</s></t>'
NUMBER = '<t id="61" p="60 150" BoundingBox="60 142 70 154"><s font="3" size="10">1a</s></t>'   # a compound number, not conditions
ARROW = ('<graphic id="70" BoundingBox="280 110 190 110" GraphicType="Line" ArrowType="FullHead" SupersededBy="71"/>'
         '<arrow id="71" BoundingBox="190 106 280 114" ArrowheadHead="Full" Head3D="280 110 0" Tail3D="190 110 0"/>')
STEP = ('<scheme id="80"><step id="81" ReactionStepReactants="1 10" ReactionStepProducts="20" ReactionStepArrows="70" '
        'ReactionStepObjectsAboveArrow="40" ReactionStepObjectsBelowArrow="60"/></scheme>')
ESTERIFICATION = {"reactants": ["CC(=O)O", "CCO"], "reagents": ["O=S(=O)(O)O"], "products": ["CCOC(C)=O"]}


def cdxml(*parts):
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML CreationProgram="ChemDraw 23.1.1.3" BondLength="14.4"><page id="100">' + "".join(parts) + "</page></CDXML>")


def roles(scheme):
    return {role: scheme[role] for role in ESTERIFICATION}


def test_structures_without_an_arrow_are_added_without_roles_and_a_structure_off_the_step_is_kept(tmp_path):
    scheme = scheme_from_text(cdxml(ACID, ETHANOL), "two.cdxml")
    assert roles(scheme) == {"reactants": [], "reagents": [], "products": []} and scheme["others"] == ["CC(=O)O", "CCO"]
    assert scheme["notes"] == ["two.cdxml has no reaction arrow, so its structures were added as compounds without roles."]
    step = STEP.replace('ReactionStepObjectsAboveArrow="40" ', "")   # sulfuric acid drawn, but not part of the step
    assert scheme_from_text(cdxml(ACID, ETHANOL, ESTER, SULFURIC, ARROW, step), "aside.cdxml")["others"] == ["O=S(=O)(O)O"]


def test_an_abbreviation_is_expanded_and_a_generic_or_unrecognised_label_is_left_out_with_the_reason():
    def acetyl(node):
        return ('<fragment id="1"><n id="2" p="60 110" Element="6"/><n id="3" p="74 102" Element="6"/>'
                '<n id="4" p="74 88" Element="8"/>' + node + '<b B="2" E="3"/><b B="3" E="4" Order="2"/><b B="3" E="5"/></fragment>')
    methoxy = ('<n id="5" p="88 110" NodeType="Fragment"><fragment id="50"><n id="51" p="88 110" Element="8"/>'
               '<n id="52" p="102 102" Element="6"/><n id="53" p="74 102" NodeType="ExternalConnectionPoint"/>'
               '<b B="51" E="52"/><b B="53" E="51"/></fragment><t p="84 114"><s>OMe</s></t></n>')
    assert scheme_from_text(cdxml(acetyl(methoxy)), "ester.cdxml")["others"] == ["COC(C)=O"]
    generic = '<n id="5" p="88 110" NodeType="GenericNickname" GenericNickname="R"><t p="84 114"><s>R</s></t></n>'
    scheme = scheme_from_text(cdxml(acetyl(generic), ETHANOL), "generic.cdxml")
    assert scheme["others"] == ["CCO"] and "was left out: it has a generic group" in scheme["notes"][0]
    unknown = '<n id="5" p="88 110" NodeType="Unspecified"><t p="84 114"><s>Ar</s></t></n>'   # RDKit alone would read a carbon
    scheme = scheme_from_text(cdxml(acetyl(unknown), ETHANOL), "label.cdxml")
    assert scheme["others"] == ["CCO"] and "its label 'Ar' is not a group ChemDraw could expand" in scheme["notes"][0]


def test_files_that_cannot_give_one_reaction_say_what_to_do(tmp_path):
    second = ARROW.replace('id="71"', 'id="72"').replace('id="70"', 'id="73"')
    with pytest.raises(BridgeError, match="holds 2 reaction steps, and one crude is compared with one step. Keep the step you ran"):
        scheme_from_text(cdxml(ACID, ESTER, ARROW, second), "route.cdxml")
    with pytest.raises(BridgeError, match="could not be read as a ChemDraw file .* Save the scheme again from ChemDraw"):
        scheme_from_text(cdxml(ACID).replace("</page>", ""), "cut.cdxml")
    with pytest.raises(BridgeError, match="holds no chemical structure. Draw the reaction in ChemDraw"):
        scheme_from_text(cdxml(CONDITIONS), "words.cdxml")
    picture = tmp_path / "scheme.png"
    picture.write_bytes(b"\x89PNG")
    with pytest.raises(BridgeError, match="scheme.png is a picture or a document, .* save it as .cdxml and add that file"):
        read_scheme(picture)
    with pytest.raises(BridgeError, match="holds no structure this app can read"):
        scheme_from_text("see my notebook", "The pasted text")


def test_rxn_mol_sdf_and_smiles_are_read(tmp_path):
    reaction = rdChemReactions.ReactionFromSmarts("CC(=O)O.OCC>OS(=O)(=O)O>CC(=O)OCC", useSmiles=True)
    (tmp_path / "ester.rxn").write_text(rdChemReactions.ReactionToRxnBlock(reaction, separateAgents=True), encoding="utf-8")
    assert roles(read_scheme(tmp_path / "ester.rxn")) == ESTERIFICATION
    alanine = Chem.MolToMolBlock(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    (tmp_path / "two.sdf").write_text(alanine + "$$$$\n" + Chem.MolToMolBlock(Chem.MolFromSmiles("CCO")) + "$$$$\n", encoding="utf-8")
    assert read_scheme(tmp_path / "two.sdf")["others"] == ["C[C@H](N)C(=O)O", "CCO"]   # the stereocentre is kept
    assert scheme_from_text(alanine, "ala.mol")["others"] == ["C[C@H](N)C(=O)O"]
    assert roles(scheme_from_text("CC(=O)O.OCC>OS(=O)(=O)O>CC(=O)OCC esterification")) == ESTERIFICATION
    pasted = scheme_from_text("c1ccccc1 benzene\nCCO\nnot-a-smiles\n")
    assert pasted["others"] == ["c1ccccc1", "CCO"] and "'not-a-smiles' in The pasted text is not a structure" in pasted["notes"][0]
    assert pasted["names"] == {"c1ccccc1": "benzene"}   # the text after a SMILES names it, as in a .smi file


def test_a_scheme_is_summed_up_as_read_and_one_that_cannot_be_the_reaction_gets_a_sentence():
    from reactionnmr.adapters.scheme_files import scheme_caution, scheme_summary
    assert scheme_summary(ESTERIFICATION) == "2 starting materials, 1 reagent, 1 product" and scheme_caution(ESTERIFICATION) == ""
    assert scheme_summary(dict(ESTERIFICATION, solvents=["Cc1ccccc1"], reagents=[])) == "2 starting materials, 1 solvent, 1 product"
    unchanged = scheme_from_text("CC(=O)O>O=S(=O)(O)O>CC(O)=O")          # the acid again, written another way
    assert unchanged["reactants"] == unchanged["products"] == ["CC(=O)O"]
    assert scheme_caution(unchanged) == ("The product was read as the same structure as a starting material (C2H4O2), so as read "
                                         "nothing reacts and the app cannot tell which reaction it is. Check what stands after the arrow.")
    partly = dict(ESTERIFICATION, products=["CCOC(C)=O", "CCO"])
    assert scheme_caution(partly) == "A product was read as the same structure as a starting material (C2H6O). Check what stands after the arrow."
    assert scheme_summary(dict(ESTERIFICATION, products=[])) == "2 starting materials, 1 reagent, no product"
    assert scheme_caution(dict(ESTERIFICATION, products=[])) == ""   # no product is the chemist's choice, asked before analyzing
    assert scheme_caution({"reactants": [], "reagents": [], "products": []}) == ""   # structures without roles: nothing to flag


def test_adding_a_scheme_saves_the_reaction_and_lists_compounds_drawn_beside_it(tmp_path):
    with Store(tmp_path / "project.rnmr") as store:
        controller = AnalysisController(store)
        path = tmp_path / "esterification.cdxml"
        path.write_text(cdxml(ACID, ETHANOL, ESTER, SULFURIC, CONDITIONS, ARROW, STEP,
                              '<fragment id="90"><n id="91" p="60 200" Element="6"/><n id="92" p="74 192" Element="8"/>'
                              '<n id="93" p="88 200" Element="6"/><b B="91" E="92"/><b B="92" E="93"/></fragment>'), encoding="utf-8")
        result = controller.import_path(path)
        assert result["experiment_ids"] == [] and result["notes"] == []
        reaction = store.get("reaction", result["reaction_id"])
        assert {role: reaction[role] for role in ESTERIFICATION} == ESTERIFICATION
        assert (reaction["conditions"], reaction["reaction_solvent"], reaction["source"]) == (
            "toluene, 110 °C, 4 h", "toluene", "esterification.cdxml")
        assert reaction["roles_reviewed"] is False and store.read_artifact(reaction["source_document_hash"]).startswith(b"<?xml")
        assert [item["smiles"] for item in store.list("candidate")] == ["COC"]   # dimethyl ether, drawn off the step
        only_structures = controller.import_scheme(text="CCO\nc1ccccc1")
        assert only_structures["reaction_id"] is None and len(only_structures["candidate_ids"]) == 2
        assert len(store.list("reaction")) == 1
        (tmp_path / "points.csv").write_text("1,2", encoding="utf-8")
        with pytest.raises(BridgeError, match="points.csv is a table of points without the experiment's details"):
            controller.import_path(tmp_path / "points.csv")
        (tmp_path / "data.zip").write_bytes(b"no archive")   # an archive is unpacked for the reading; a damaged one says so
        with pytest.raises(BridgeError, match="data.zip could not be unpacked .* Unpack it and add the folder."):
            controller.import_path(tmp_path / "data.zip")


def test_a_drawn_bracket_is_no_compound_and_a_structure_rdkit_cannot_take_is_kept_by_its_label(tmp_path):
    """One scheme drew brackets with a "4" subscript around a catalyst RDKit cannot sanitize: the bracket came
    in as propane and the catalyst was left out. Made-up here: a bracket group, and a five-bonded carbon labelled CatW."""
    bracket = ('<group id="90"><fragment id="91"><n id="92" p="232 200"/><n id="93" p="228 191"/><n id="94" p="232 191"/>'
               '<b B="93" E="94"/><b B="94" E="92"/></fragment>'
               '<t id="95" p="234 193" BoundingBox="234 188 238 193"><s font="3" size="7">4</s></t></group>')
    crowded = ('<fragment id="30"><n id="31" p="240 300" Element="6"/><n id="32" p="226 300" Element="6"/><n id="33" p="254 300" Element="6"/>'
               '<n id="34" p="240 286" Element="6"/><n id="35" p="240 314" Element="6"/><n id="36" p="250 290" Element="6"/>'
               '<b B="31" E="32"/><b B="31" E="33"/><b B="31" E="34"/><b B="31" E="35"/><b B="31" E="36"/></fragment>')
    label = '<t id="37" p="262 304" BoundingBox="262 296 290 306"><s font="3" size="10">CatW</s></t>'
    at_arrow = '<t id="60" p="205 122" BoundingBox="205 114 265 126"><s font="3" size="10">toluene, 5% CatW</s></t>'
    text = cdxml(ACID, ETHANOL, ESTER, ARROW, at_arrow, bracket, crowded, label)
    scheme = scheme_from_text(text, "drawn.cdxml")
    assert roles(scheme) == {"reactants": ["CC(=O)O", "CCO"], "reagents": [], "products": ["CCOC(C)=O"]}
    assert scheme["others"] == []                                          # no propane from the bracket
    assert scheme["unread"] == [{"name": "CatW", "formula": "C6H15", "why": "its valences are not valid as drawn", "role": "reagents"}]
    assert scheme["notes"] == ["CatW (C6H15) in drawn.cdxml is kept by its name, without a structure: its valences are not valid as "
                               "drawn. It is not predicted or compared with the spectra."]
    with Store(tmp_path / "drawn.rnmr") as store:
        AnalysisController(store).import_scheme(text=text)
        assert store.list("reaction")[-1]["unread"] == scheme["unread"]
