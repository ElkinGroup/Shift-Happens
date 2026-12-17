"""First-order multiplets from the structure (first_order): the n + 1 reading a chemist makes, and what it leaves silent."""
from rdkit import Chem
from rdkit.Chem import AllChem

from reactionnmr import first_order


def drawn(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.Compute2DCoords(mol)
    return mol


def js(mol, index, shifts=None):
    found = first_order.pattern(mol, [index], shifts or {}, 400.)
    return None if found is None else found["couplings_hz"]


def test_exchanging_hydrogens_split_nothing_and_an_amide_n_h_couples():
    pentanol = drawn("CCCCCO")
    assert js(pentanol, 4) == [7., 7.] and js(pentanol, 5) is None   # CH2OH a triplet; O-H exchanges
    amide = drawn("CC(=O)NCC")
    assert js(amide, 3) == [6., 6.] and js(amide, 4) == [6., 7., 7., 7.]   # N-H t; N-CH2 couples to N-H and CH3


def test_a_structures_classes_are_worked_out_once(monkeypatch):
    """Every comparison capture builds the structure again from its molblock, and with stereo marks its classes take a
    symmetry search (0.3-0.5 s each on a chemist's crude): the classes of one molblock are kept for the process."""
    from reactionnmr import equivalence
    mol = drawn("C[C@H]1CC[C@@H](O)CC1")   # trans-4-methylcyclohexanol: the ring CH2 pairs are one signal each
    molecule = {"molblock": Chem.MolToMolBlock(mol), "atom_ids": [f"atom-{index}" for index in range(mol.GetNumAtoms())]}
    peaks = [{"marker_index": index, "ppm": 1.0 + index / 10, "atom_ids": [index]} for index in (1, 2, 4)]
    searched, joined = [], equivalence._joined
    monkeypatch.setattr(equivalence, "_joined", lambda *args: searched.append(1) or joined(*args))
    first_order._classes.cache_clear()
    first = first_order.patterns(molecule, peaks, 400.)
    assert first and first_order.patterns(molecule, peaks, 400.) == first and len(searched) == 1
    assert first_order._classes(molecule["molblock"]) == ",".join(map(str, equivalence.ranks(Chem.MolFromMolBlock(molecule["molblock"], removeHs=False))))


def test_aromatic_meta_and_ortho_and_equivalent_protons():
    aryl = drawn("O=C(O)c1cc(Cl)cc(Cl)c1")   # 3,5-dichloro: H4 t, H2,6 d, all meta
    assert js(aryl, 4) == [2.] and js(aryl, 7) == [2., 2.]
    fluoro = drawn("COc1ccc(F)cc1")
    assert js(fluoro, 3) == [5.5, 8.] and js(fluoro, 4) == [8., 9.]   # H meta to F; H ortho to F


def test_vinyl_geometry_fluorine_and_what_is_left_silent():
    assert first_order.pattern(drawn("CN(C)/C=C/C(C)=O"), [3], {}, 400.)["j_ranges"] == [[11.5, 18.5]]   # E: trans class
    assert first_order.pattern(drawn("CN(C)C=CC(C)=O"), [3], {}, 400.)["j_ranges"] == [[6., 18.5]]   # undrawn: either
    assert js(drawn("C=Cc1ccccc1"), 0) is None   # =CH2: two different hydrogens
    assert js(drawn("FCC"), 1) == [7., 7., 7., 47.]   # CH2F: q of d, 2J(HF)
    assert js(drawn("CCC(F)(C)C"), 1) == [7., 7., 7., 20.]   # CH2 beside C-F, 3J(HF)
    # three kinds of J: too complex to read first order
    assert js(drawn("FC(F)C=CC"), 3) is None
    # two coupled groups 0.02 ppm apart at 400 MHz (8 Hz) against a 7 Hz J: second order, no pattern
    mol = drawn("CCCCC")
    assert js(mol, 1, {1: 1.30, 2: 1.32}) is None and js(mol, 1, {1: 1.30, 2: 1.60}) == [7., 7., 7., 7., 7.]


def test_an_h_on_a_15n_is_split_by_the_one_bond_coupling():
    amide = drawn("CC(=O)[15NH]CC")
    assert js(amide, 3) == [6., 6., 90.]   # the amide N-H: its H-N-C-H couplings and 1J(15N,1H)
    amine = drawn("CC[15NH2]")
    assert js(amine, 2) == [67.] and js(drawn("CCN"), 2) is None   # a 15N amine's N-H: a doublet; unlabeled it exchanges
