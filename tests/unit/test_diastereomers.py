"""Diastereomers of a compound drawn flat: one of each mirror pair, every centre marked, named cis or trans on a ring."""
from reactionnmr import diastereomers


def test_no_open_centre_no_members_open_chain_relative_descriptors_and_the_cap():
    assert diastereomers.members("CC(=O)C1(C)CCCCCC1") == []      # the starting material: no stereocentre
    assert diastereomers.members("C[C@@H]1CCCC[C@H]1C") == []     # drawn with its centres: nothing open
    assert {diastereomers.label(smiles) for smiles in diastereomers.members("CC(O)C(C)O")} == {"(R*,R*)", "(R*,S*)"}
    assert diastereomers.members("OCC(O)C(O)C(O)C(O)C") is None  # more than CAP diastereomers: compared as drawn


def test_a_pseudoasymmetric_centre_keeps_its_small_letter_and_one_failure_leaves_the_others_listed(monkeypatch):
    """Two runs stopped on KeyError 's' (2026-11-26): RDKit gives r or s to a centre between two mirror-image halves."""
    labels = {diastereomers.label(smiles) for smiles in diastereomers.members("CC(O)C(O)C(C)O")}   # pentane-2,3,4-triol
    assert labels == {"(R*,R*)", "(R*,r*,S*)", "(R*,s*,S*)"}

    class Store:
        def __init__(self):
            self.rows = [{"id": "a", "smiles": "CC(O)C(C)O", "name": "butanediol"}, {"id": "b", "smiles": "CC1CCCCC1C", "name": "ring"}]

        def list(self, kind):
            return list(self.rows)

        def put(self, kind, row):
            self.rows = [other for other in self.rows if other["id"] != row["id"]] + [row]
            return row

    class Controller:
        store = Store()

        def add_structure(self, smiles, name, source=None):
            return self.store.put("candidate", {"id": smiles, "smiles": smiles, "name": name})

    real, said = diastereomers.label, []
    monkeypatch.setattr(diastereomers, "label", lambda smiles: real(smiles) if "1" in smiles else {}["no name"])
    added = diastereomers.expand(Controller(), said.append)
    assert {row["name"] for row in added} == {"ring, cis", "ring, trans"}          # the ring's two are listed
    rows = {row["id"]: row for row in Controller.store.rows}
    assert not rows["a"].get("family") and rows["b"]["family"]                     # the diol stays as drawn
    assert any(line.startswith("butanediol: its diastereomers could not be listed (KeyError") for line in said)


def test_a_stereoisomer_that_cannot_be_built_is_not_listed_suggested_or_predicted():
    """The [4+4] photodimer of anthracene has four bridgehead centres and one geometry; three
    "diastereomers" were listed and compared."""
    from reactionnmr import consult, reaction_candidates
    dimer = "c1ccc2c(c1)C1c3ccccc3C2C2c3ccccc3C1c1ccccc12"
    real = "c1ccc2c(c1)[C@H]1c3ccccc3[C@@H]2[C@H]2c3ccccc3[C@@H]1c1ccccc12"
    assert diastereomers.buildable(real) and not diastereomers.buildable("c1ccc2c(c1)[C@H]1c3ccccc3[C@H]2[C@H]2c3ccccc3[C@H]1c1ccccc12")
    assert diastereomers.members(dimer) == []                       # one form only: compared as drawn
    assert reaction_candidates.other_stereoisomers(dimer) == []     # nothing suggested beside it
    assert diastereomers.buildable(consult._one_isomer(dimer))      # what the proposals' check has predicted
    assert consult._one_isomer("CC=CC") == "C/C=C/C" and consult._one_isomer("CCO") == "CCO"
    # real stereoisomers stay: a fused ring both ways, a norbornanol, a ring's cis and trans
    assert all(diastereomers.buildable(text) for text in ("C1CC[C@H]2CCCC[C@@H]2C1", "C1CC[C@H]2CCCC[C@H]2C1", "O[C@H]1C[C@@H]2CC[C@H]1C2"))
    assert not diastereomers.buildable("O[C@H]1C[C@@H]2CC[C@@H]1C2")   # norbornane with one bridgehead turned inside out
    assert len(diastereomers.members("CC1CCCCC1C")) == 2 and reaction_candidates.other_stereoisomers("C[C@H]1CCCC[C@H]1C") == ["C[C@H]1CCCC[C@@H]1C"]


def test_members_that_differ_in_a_double_bond_say_its_geometry():
    found = diastereomers.members("Cc1ccc(S(=O)(=O)N=C(OC(C)CCc2ccccc2)C2CCC2)cc1")   # an imidate: one centre, one C=N
    assert sorted(diastereomers.label(smiles) for smiles in found) == ["(E,R*)", "(Z,R*)"]
