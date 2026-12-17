"""Which atoms of a structure give one NMR signal: by its symmetries, stereo marks included."""
from collections import Counter

from rdkit import Chem
from rdkit.Chem import AllChem

from reactionnmr import equivalence, first_order

DIMER = "c1ccc2c(c1)[C@H]1c3ccccc3[C@@H]2[C@H]2c3ccccc3[C@@H]1c1ccccc12"   # the [4+4] photodimer of anthracene, as it was entered


def hydrogens(smiles, written_out=False):
    """The C-H hydrogens of each class, the largest class first."""
    mol = Chem.MolFromSmiles(smiles)
    if written_out:
        mol = Chem.AddHs(mol)
    ranks = equivalence.ranks(mol)
    counts = Counter()
    for atom in mol.GetAtoms():
        if written_out and atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 6:
            counts[ranks[atom.GetIdx()]] += 1
        elif not written_out and atom.GetAtomicNum() == 6:
            counts[ranks[atom.GetIdx()]] += atom.GetTotalNumHs()
    return sorted((count for count in counts.values() if count), reverse=True)


def test_a_symmetric_structure_with_stereo_marks_has_its_signals_whole():
    """The photodimer's signals at 6.95, 6.82 and 4.57 ppm were counted as 1 H each (they
    are 8, 8 and 4 H), and the app showed 23.0 to 1 dimer to anthracene where its own areas give 2.9 to 1."""
    plain = list(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(DIMER), breakTies=False))
    assert len(set(plain)) == len(plain)                       # RDKit's ranking: every atom its own class
    assert hydrogens(DIMER) == hydrogens(DIMER, written_out=True) == [8, 8, 4]
    assert hydrogens("c1ccc2c(c1)C1c3ccccc3C2C2c3ccccc3C1c1ccccc12") == [8, 8, 4]      # as without the marks
    # the count a predicted signal is given, where the amounts read it
    mol = Chem.AddHs(Chem.MolFromSmiles(DIMER))
    AllChem.Compute2DCoords(mol)
    bridgehead = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and not atom.GetIsAromatic())
    aromatic = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetIsAromatic() and atom.GetTotalNumHs(includeNeighbors=True))
    assert first_order._read(mol, [bridgehead], {}, 500.)["hydrogens"] == 4
    assert first_order._read(mol, [aromatic], {}, 500.)["hydrogens"] == 8


def test_atoms_a_rotation_or_a_reflection_exchanges_are_one_class():
    assert hydrogens("C[C@H]1CCCC[C@H]1C")[0] == 6          # cis-1,2-dimethylcyclohexane: a mirror plane (meso)
    assert hydrogens("C[C@H]1CCCC[C@@H]1C")[0] == 6         # trans: a twofold axis
    assert hydrogens("C[C@H]1CC[C@@H](O)CC1") == hydrogens("CC1CCC(O)CC1") == [4, 4, 3, 1, 1]   # the ring CH2 pairs
    assert hydrogens("O[C@H](C(=O)O)[C@@H](O)C(=O)O") == hydrogens("O[C@H](C(=O)O)[C@H](O)C(=O)O") == [2]   # tartaric acids
    # no symmetry: every carbon of menthol's ring is its own, as before (its isopropyl methyls stay RDKit's one class)
    assert hydrogens("CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O") == [6, 3, 2, 2, 2, 1, 1, 1, 1]
    # without stereo marks the classes are RDKit's own
    mol = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
    assert equivalence.ranks(mol) == list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    assert equivalence.ranks(mol) == equivalence.ranks(mol)   # kept on the molecule and read again


def test_a_structure_with_too_many_symmetries_keeps_rdkit_s_classes(monkeypatch):
    monkeypatch.setattr(equivalence, "MOST", 2)
    mol = Chem.MolFromSmiles(DIMER)
    assert equivalence.ranks(mol) == list(Chem.CanonicalRankAtoms(mol, breakTies=False))
