"""Protocol/identity conformance fixtures; no simulated scores assert vendor science."""
import pytest

from reactionnmr.adapters.structures import map_structure, normalize_structure


def test_source_ids_explicit_hydrogens_and_sdf_order():
    record = normalize_structure('[H:31][O:42][CH3:63]')
    assert record.atom_map['31'] == 'atom-0'
    assert record.atom_ids == ('atom-0', 'atom-1', 'atom-2')


def test_cdxml_source_atom_associations_and_abbreviation_rejection():
    xml = '<CDXML BondLength="14.4"><page id="1"><fragment id="2"><n id="37" p="1 1" Element="6"/><n id="82" p="2 2" Element="8"/><b id="5" B="37" E="82" Order="1"/></fragment></page></CDXML>'
    record = normalize_structure(xml, 'cdxml')
    assert record.atom_map == {'37': 'atom-0', '82': 'atom-1'}
    assert record.canonical_smiles == 'CO'
    with pytest.raises(ValueError, match='abbreviations'):
        normalize_structure(xml.replace('Element="8"', 'NodeType="Nickname"'), 'cdxml')
    with pytest.raises(ValueError, match='Query atoms'):
        normalize_structure('*C')


def test_many_tert_butyls_translate_by_symmetry_class():
    # Four tert-butyls give 6^4 = 1,296 methyl permutations, past the 1,000 limit; adding a structure already listed
    # raised and failed the whole analysis.
    record = normalize_structure('CC(C)(C)OC(=O)N(C(=O)OC(C)(C)C)C(CCC(=O)OC(C)(C)C)C(=O)NCC(=O)OC(C)(C)C')
    mapping = map_structure(record, record.molblock)
    assert len(mapping['mappings']) == 1 and mapping['ambiguous']
    sizes = sorted(len(atoms) for atoms in mapping['source_atom_id'].values())
    # the two N-Boc groups are alike (methyls any of 6, other atoms any of 2), each ester's methyls any of 3
    assert sizes == [1] * 16 + [2] * 8 + [3] * 6 + [6] * 6


def test_listing_a_compound_with_many_tert_butyls_again_keeps_one_candidate(tmp_path):
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store
    smiles = 'CC(C)(C)OC(=O)N(C(=O)OC(C)(C)C)C(CCC(=O)OC(C)(C)C)C(=O)NCC(=O)OC(C)(C)C'
    with Store(tmp_path / 'many.rnmr') as store:
        controller = AnalysisController(store)
        first = controller.add_structure(smiles, 'starting material')
        assert controller.add_structure(smiles, 'again')['id'] == first['id']



def test_a_labeled_structure_s_formula_writes_its_isotope_apart():
    from reactionnmr.adapters.structures import normalize_structure
    assert normalize_structure("CC(=O)[15NH2]").formula == "C2H5O[15N]"
    assert normalize_structure("CC(N)=O").formula == "C2H5NO"


def test_a_metal_complex_typed_as_smiles_is_drawn_without_collisions():
    # [Ir(ppy)2(dtbbpy)]+ was drawn with its ligands piled on the metal (RDKit: 10 atom clashes,
    # 18 bond crossings). Drawn ligand by ligand round the metal, nothing collides and the compound is unchanged.
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from reactionnmr.adapters.structures import faults
    smiles = "CC(C)(C)c1cc[n+]2c(c1)-c1cc(C(C)(C)C)cc[n+]1[Ir-3]213(c2ccccc2-c2cccc[n+]12)c1ccccc1-c1cccc[n+]13"
    record = normalize_structure(smiles)
    assert faults(Chem.MolFromMolBlock(record.molblock, removeHs=False)) == 0
    assert normalize_structure(record.molblock, "mol").identity_key == record.identity_key   # no Ir@OH read from it
    # a chemist's own drawing keeps its coordinates, collisions and all
    piled = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(piled)
    assert faults(piled) > 0
    drawn = Chem.MolFromMolBlock(normalize_structure(Chem.MolToMolBlock(piled), "mol").molblock)
    assert abs(drawn.GetConformer().GetPositions() - piled.GetConformer().GetPositions()).max() < 1e-3
