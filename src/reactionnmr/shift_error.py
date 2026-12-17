"""How far a predicted 1H shift may fall from the measured one, by the kind of carbon the proton sits on.

Measured 2026-11-27 (scripts and rows outside the repository): CSP5 against measured nmrshiftdb2
shifts in CDCl3, 3,747 C-H proton groups (a carbon's protons averaged, as the 1H fit groups them) on 422 compounds,
the terpene test compounds left out. nmrshiftdb2 is probably among the predictor's training data, so these are a floor:
a compound unlike those can miss by more. The error is heavy-tailed: half of the groups miss by less than a fifth of
what one in ten misses by. CSP5's own stated uncertainty (about 0.2 ppm for nearly every group) ranks the real error
poorly (Spearman 0.39), so it is not used for this.
"""
from __future__ import annotations

KINDS = {   # kind: (median miss, 90th percentile miss) in ppm, and the proton groups each was measured on
    "aromatic CH": (.030, .13, 1125),
    "alkyl CH3": (.035, .15, 414),
    "sp3 CH next to C=X, C=C or aryl": (.040, .22, 601),
    "aldehyde or formyl CH": (.042, .23, 21),
    "alkene CH": (.058, .25, 320),
    "alkyl CH2 or CH": (.050, .30, 668),
    "sp3 CH on N, O, S or halogen": (.050, .34, 592),
}
WIDEST = max(p90 for _, p90, _ in KINDS.values())   # for a proton of no kind measured here (an alkyne CH: 6 groups)
HETERO = {7, 8, 9, 15, 16, 17, 35, 53}
SHEET_NOTE = ("How far a predicted 1H shift misses (the app's predictor against 422 measured compounds; 9 in 10 within, half within a "
              "fifth of that): " + ", ".join(f"{name} {p90:.2f}" for name, (_, p90, _) in KINDS.items()) + " ppm. A compound unlike "
              "the predictor's training data can miss by more. A measured signal farther than this from every place a compound "
              "predicts speaks against it; one within it is no evidence for it, since a look-alike's prediction is usually as near.")


def kind(atom) -> str | None:
    """The kind of carbon a C-H proton sits on (``KINDS``), None for an atom that is not such a carbon."""
    from rdkit import Chem
    if atom.GetAtomicNum() != 6:
        return None
    if atom.GetIsAromatic():
        return "aromatic CH"
    hybrid = atom.GetHybridization()
    if hybrid == Chem.HybridizationType.SP2:
        oxo = any(bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(atom).GetAtomicNum() == 8 for bond in atom.GetBonds())
        return "aldehyde or formyl CH" if oxo else "alkene CH"
    if hybrid == Chem.HybridizationType.SP:
        return None
    if any(other.GetAtomicNum() in HETERO for other in atom.GetNeighbors()):
        return "sp3 CH on N, O, S or halogen"
    if any(other.GetIsAromatic() or other.GetHybridization() in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP)
           for other in atom.GetNeighbors()):
        return "sp3 CH next to C=X, C=C or aryl"
    return "alkyl CH3" if atom.GetTotalNumHs(includeNeighbors=True) == 3 else "alkyl CH2 or CH"


def within(atom) -> float:
    """The miss (ppm) nine in ten predicted 1H shifts of protons on ``atom`` stay within."""
    found = kind(atom)
    return KINDS[found][1] if found else WIDEST
