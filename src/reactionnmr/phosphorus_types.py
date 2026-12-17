"""What a structure predicts for a 31P spectrum: the type of each phosphorus and the range of shifts of that type.

No 31P shift predictor ships with the app, so a phosphorus is placed by its type alone (``phosphorus_type``: a
phosphine, a phosphine oxide, a phosphonate, PF6-, ...) and the typical range of that type, in ppm from 85 % H3PO4
(``RANGES``). The ranges are written by hand from the standard reference tables (L. D. Quin and J. G. Verkade,
Phosphorus-31 NMR Spectral Properties in Compound Characterization and Structural Analysis, 1994; O. Kuhl,
Phosphorus-31 NMR Spectroscopy, 2008), a few ppm wider than the common examples they list; they were not measured
on a public set as the 19F ranges were, so how often a shift falls outside its type's range is not known. Only types
whose range those tables agree on are listed: a phosphorus of any other type (bound to a metal, to a halogen, a
phosphonite, a phosphoramidite, a protonated phosphine, ...) has no range and cannot be judged by position.
``fluorine_types.match`` matches the signals with this table (``RANGES``); as for 19F, position can rule a compound
out but never tells two compounds with the same phosphorus group apart.
"""
from __future__ import annotations

from collections import Counter

from . import equivalence
from .fluorine_types import _plain, kinds_at as _kinds_at, range_of

METHOD = "phosphorus-types-v1"
ORGANIC = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}   # H B C N O F Si P S Cl Se Br I: any other neighbour is a metal


def _entry(kind, low, high):
    return {"kind": kind, "low": float(low), "high": float(high), "median": None, "records": None, "level": "type"}


# (low, high) in ppm from 85 % H3PO4, with common examples (CDCl3 unless said).
RANGES = {"source": "hand-made from reference tables of 31P shifts (Quin and Verkade 1994; Kuhl 2008)", "types": {
    "triarylphosphine": _entry("phosphine", -40, 0),             # PPh3 -6, P(p-tolyl)3 -8, P(o-tolyl)3 -29, P(mesityl)3 -36
    "tertiary phosphine": _entry("phosphine", -80, 65),          # PMe3 -62, PBu3 -32, PEt3 -20, PCy3 +10, PtBu3 +62, P(2-furyl)3 -77
    "secondary phosphine": _entry("phosphine", -105, 25),        # Me2PH -99, Ph2PH -40, Cy2PH -27, tBu2PH +20
    "primary phosphine": _entry("phosphine", -170, -100),        # MePH2 -164, PhPH2 -122, CyPH2 -110
    "phosphine oxide": _entry("phosphine oxide", 15, 70),        # Ph3PO +29, Me3PO +36, Bu3PO +43, Et3PO +48, Cy3PO +50
    "secondary phosphine oxide": _entry("phosphine oxide", 5, 75),   # Ph2P(O)H +21, Cy2P(O)H +50, tBu2P(O)H +69
    "phosphine sulfide": _entry("phosphine sulfide", 30, 75),    # Ph3PS +43, Bu3PS +48, Me3PS +59
    "phosphonium salt": _entry("phosphonium", 15, 45),           # Ph3PMe+ +22, Ph4P+ +23, Ph3PCH2Ph+ +23, Bu4P+ +33
    "phosphorus ylide": _entry("ylide", -5, 30),                 # Ph3P=CHCO2Et about +17 (broad), Ph3P=CH2 +20
    "phosphite": _entry("phosphite", 115, 145),                  # P(OPh)3 +128, P(OiPr)3 +138, P(OEt)3 +139, P(OMe)3 +141
    "phosphate": _entry("phosphate", -25, 5),                    # (PhO)3PO -18, pyrophosphates -5 to -13, (EtO)3PO -1, H3PO4 0, (MeO)3PO +2
    "phosphonate": _entry("phosphonate", 5, 45),                 # (EtO)2P(O)CH2CN +14, (EtO)2P(O)Ph +19, (EtO)2P(O)CH2CO2Et +20, (MeO)2P(O)Me +33
    "phosphinate": _entry("phosphinate", 20, 65),                # Ph2P(O)OH +25 (DMSO), Ph2P(O)OEt +31
    "H-phosphonate": _entry("H-phosphonate", -5, 15),            # (PhO)2P(O)H +1, (EtO)2P(O)H +7, (MeO)2P(O)H +11
    "phosphoramide": _entry("phosphoramide", -15, 35),           # (PhO)2P(O)N3 -11, (EtO)2P(O)NHR +7 to +10, HMPA +24
    "hexafluorophosphate": _entry("PF6-", -150, -138),           # PF6- -144 (septet, 1J(PF) about 710 Hz)
}}


def _triaryl(mol, carbons) -> bool:
    """Whether each carbon is a member of a benzene-type ring (six carbons, aromatic): a triarylphosphine's."""
    rings = [ring for ring in mol.GetRingInfo().AtomRings() if len(ring) == 6
             and all(mol.GetAtomWithIdx(member).GetSymbol() == "C" and mol.GetAtomWithIdx(member).GetIsAromatic() for member in ring)]
    return all(any(carbon.GetIdx() in ring for ring in rings) for carbon in carbons)


def phosphorus_type(mol, index: int) -> tuple[str, str, str]:
    """(kind, family, type) of one phosphorus atom, from what it is bonded to; a type ``RANGES`` lacks has no range.

    A zwitterion drawn for a double bond (P+-O-, P+-S-, P+-C-) is read as that double bond. The type names a group
    ("phosphine oxide", "phosphonate"); the kind is coarser ("phosphine" for a primary, secondary or tertiary one); the
    family of a tertiary phosphine is "tertiary phosphine" whatever its carbons, so that a triarylphosphine whose type
    is unknown would fall back to it.
    """
    atom = mol.GetAtomWithIdx(index)
    if atom.GetAtomicNum() != 15:
        raise ValueError("Not a phosphorus atom.")
    neighbours = list(atom.GetNeighbors())
    if any(other.GetAtomicNum() not in ORGANIC for other in neighbours):
        return ("phosphorus bound to a metal",) * 3
    if len(neighbours) == 6 and all(other.GetSymbol() == "F" for other in neighbours):
        return "PF6-", "hexafluorophosphate", "hexafluorophosphate"
    charge = atom.GetFormalCharge()
    doubled = [bond.GetOtherAtom(atom) for bond in atom.GetBonds() if bond.GetBondTypeAsDouble() == 2]
    ionic = [other for other in neighbours if other.GetFormalCharge() == -1 and other.GetSymbol() in ("O", "S", "C")
             and (other.GetSymbol() == "C" or other.GetDegree() == 1)]
    if charge == 1 and ionic and not doubled:
        doubled, charge = ionic[:1], 0
    double = {other.GetIdx() for other in doubled}
    singles = Counter(other.GetSymbol() for other in neighbours if other.GetIdx() not in double)
    hydrogens = atom.GetTotalNumHs(includeNeighbors=True)
    carbons, oxygens, nitrogens = singles["C"], singles["O"], singles["N"]
    other = ("other phosphorus",) * 3
    if len(doubled) > 1 or sum(singles.values()) + hydrogens != (4 if charge == 1 and not doubled else 3):
        return other
    if not doubled:
        if charge == 1:
            return ("phosphonium", "phosphonium salt", "phosphonium salt") if carbons == 4 else other
        if charge:
            return other
        if carbons == 3:
            bonded = [neighbour for neighbour in neighbours if neighbour.GetSymbol() == "C"]
            return "phosphine", "tertiary phosphine", "triarylphosphine" if _triaryl(mol, bonded) else "tertiary phosphine"
        if carbons == 2 and hydrogens == 1:
            return "phosphine", "secondary phosphine", "secondary phosphine"
        if carbons == 1 and hydrogens == 2:
            return "phosphine", "primary phosphine", "primary phosphine"
        return ("phosphite",) * 3 if oxygens == 3 else other
    if charge:
        return other
    partner = doubled[0].GetSymbol()
    if partner == "C" and carbons == 3:
        return "ylide", "phosphorus ylide", "phosphorus ylide"
    if partner == "S" and carbons == 3:
        return ("phosphine sulfide",) * 3
    if partner != "O":
        return other
    named = {(3, 0, 0, 0): ("phosphine oxide", "phosphine oxide"), (2, 0, 0, 1): ("phosphine oxide", "secondary phosphine oxide"),
             (2, 1, 0, 0): ("phosphinate", "phosphinate"), (1, 2, 0, 0): ("phosphonate", "phosphonate"),
             (0, 3, 0, 0): ("phosphate", "phosphate"), (0, 2, 0, 1): ("H-phosphonate", "H-phosphonate")}
    found = named.get((carbons, oxygens, nitrogens, hydrogens))
    if found:
        return found[0], found[1], found[1]
    if nitrogens and not carbons and not hydrogens:
        return ("phosphoramide",) * 3
    return other


def expected(mol) -> list[dict]:
    """The phosphorus environments of a structure, one per set of symmetry-equivalent phosphorus atoms, in the form
    ``fluorine_types.match`` reads: ``{"atoms" (indices in ``mol``), "fluorines", "kind", "family", "type", "range"
    (``range_of`` in ``RANGES``; None for a type without one), "predicted" (None: no 31P shift is predicted),
    "geminal_h" (0: the 1H-coupling check is 19F's)}``."""
    plain, place = _plain(mol)
    back = {new: old for old, new in place.items()}
    ranks = list(equivalence.ranks(plain))
    groups = {}
    for atom in plain.GetAtoms():
        if atom.GetAtomicNum() == 15:
            groups.setdefault(ranks[atom.GetIdx()], []).append(atom.GetIdx())
    found = []
    for atoms in groups.values():
        names = phosphorus_type(plain, atoms[0])
        found.append({"atoms": sorted(back[atom] for atom in atoms), "fluorines": len(atoms), "kind": names[0], "family": names[1],
                      "type": names[2], "range": range_of(names, RANGES), "predicted": None, "geminal_h": 0})
    return sorted(found, key=lambda item: item["atoms"])


def kinds_at(ppm: float) -> list[str]:
    """The kinds of phosphorus whose type's range holds this shift: all that position says of an unexplained 31P signal."""
    return _kinds_at(ppm, RANGES)
