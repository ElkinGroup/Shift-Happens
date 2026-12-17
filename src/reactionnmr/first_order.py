"""First-order ¹H multiplets predicted from the structure (the n + 1 rule), so a measured multiplet can be matched where
no model predicts J: CSP5, NMRNet and nmrshiftdb2 give shifts only, and Mnova's coupling prediction is optional.

The hydrogens of one atom are split by the hydrogens and fluorines they couple to, one J for each, from the class of
the bonds between them. The ranges are those of the ¹H-¹H and ¹H-¹⁹F coupling-constant tables of E. Pretsch,
P. Bühlmann and M. Badertscher, *Structure Determination of Organic Compounds: Tables of Spectral Data*, 4th ed.
(Springer, 2009), not fitted to any tube. A pattern too complex for a first-order reading (more than two kinds of J,
or a coupled group closer in hertz than three times their J) is not predicted: no pattern, so no claim either way.
A singlet carries no pattern for the splitting match; ``kind`` gives it as "s" for claiming a measured singlet.
"""
from __future__ import annotations

from functools import lru_cache

from . import equivalence

# (low, high, typical) in Hz
VICINAL = (5.5, 8.5, 7.)          # H-C-C-H, freely rotating (sp3-sp3, sp3-sp2)
VINYL_TRANS = (11.5, 18.5, 15.)   # H-C=C-H trans; an enamine's or an enone's (12-14 Hz) lies inside
VINYL_CIS = (6., 12., 10.)        # H-C=C-H cis
VINYL = (6., 18.5, 12.)           # H-C=C-H, geometry not drawn
ORTHO = (6.5, 9.5, 8.)            # benzene ring, ortho
META = (1., 3.2, 2.)              # benzene ring, meta
ALDEHYDE = (1., 3.5, 2.)          # H-C(=O)-C-H
AMIDE_NH = (4.5, 7.5, 6.)         # H-N-C-H of an amide, carbamate or urea N-H (an amine's or alcohol's exchanges)
HF_GEMINAL = (44., 52., 47.)      # H-C-F
HF_VICINAL = (12., 28., 20.)      # H-C-C-F, sp3
HF_ORTHO = (6., 11.5, 9.)         # benzene ring, H and F ortho
HF_META = (3.5, 7.5, 5.5)         # benzene ring, H and F meta
# 1J(15N,1H) of an N-H on a 15N-labeled nitrogen (Pretsch; the sign dropped): an amine's (sp3, NH3 61 Hz, alkylamines
# about 65 Hz), an amide's, aniline's or pyrrole's (sp2, 78-97 Hz). 2J and 3J to 15N are under 5 Hz and not predicted.
N15_SP3 = (60., 78., 67.)
N15_SP2 = (78., 100., 90.)
MOST_PARTNERS = 8                 # more coupled nuclei than this is no first-order pattern (the measurement's own cap)
STRONG = 3.                       # coupled groups closer than this many J (in Hz) are second order


def _benzene(atom):
    return atom.GetIsAromatic() and atom.GetSymbol() == "C" and atom.IsInRingSize(6)


def _amide_nitrogen(atom):
    return atom.GetSymbol() == "N" and not atom.GetIsAromatic() and any(
        neighbour.GetSymbol() == "C" and any(bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(neighbour).GetSymbol() in ("O", "S")
                                             for bond in neighbour.GetBonds()) for neighbour in atom.GetNeighbors())


def _aldehyde(atom):
    return atom.GetSymbol() == "C" and atom.GetTotalNumHs(includeNeighbors=True) == 1 and any(
        bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(atom).GetSymbol() == "O" for bond in atom.GetBonds())


def _vinyl(bond):
    from rdkit import Chem
    stereo = bond.GetStereo()
    if stereo in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return VINYL_TRANS   # the two drawn substituents trans, so the two hydrogens too
    if stereo in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return VINYL_CIS
    return VINYL


def _hydrogens(atom):
    return atom.GetTotalNumHs(includeNeighbors=True)


def pattern(mol, atoms, shifts, frequency_mhz):
    """``{"couplings_hz", "j_ranges", "hydrogens"}`` for the hydrogens on ``atoms`` (equivalent atoms of one predicted
    peak), or None (no coupling, or too complex for first order). ``shifts``: predicted ppm by atom index, for the
    strong-coupling check; ``mol`` with its hydrogens (``removeHs=False``) and 2D coordinates, so a drawn E/Z is read."""
    found = _read(mol, atoms, shifts, frequency_mhz)
    return found if found and found["couplings_hz"] else None


def kind(mol, atoms, shifts, frequency_mhz):
    """The type of one predicted peak as a chemist reads it, for claiming a measured multiplet by type (step 3 of the
    data-first flow): ``{"multiplicity", "hydrogens", "couplings_hz", "j_ranges"}``, a singlet included ("s": no
    hydrogen or fluorine it couples to), or None where no first-order type can be read (an exchanging O-H or N-H, a
    =CH2, a heteroaromatic ring, more than two kinds of J, second order)."""
    found = _read(mol, atoms, shifts, frequency_mhz)
    if found is None:
        return None
    # "coarse": as a spectrum shows it when the small couplings (meta, to an aldehyde H) are not resolved
    return dict(found, multiplicity=multiplicity(found["j_ranges"]),
                coarse=multiplicity([pair for pair in found["j_ranges"] if pair[1] > UNRESOLVED_HZ]))


UNRESOLVED_HZ = 3.5   # a coupling no larger than this may not be resolved in a crude's 1H spectrum
LETTERS = {1: "d", 2: "t", 3: "q", 4: "quint", 5: "sext", 6: "sept"}


def multiplicity(j_ranges) -> str:
    """The multiplet's name from its couplings, largest J first: "s", "d", "t", "dd", "dt", "td", ...; "m" for a
    kind of J split by more than six nuclei."""
    counts = {}
    for low, high in j_ranges:
        counts[(low, high)] = counts.get((low, high), 0) + 1
    letters = [LETTERS.get(count, "m") for _, count in sorted(counts.items(), key=lambda item: -(item[0][0] + item[0][1]))]
    return "m" if "m" in letters else "".join(letters) or "s"


def _read(mol, atoms, shifts, frequency_mhz):
    from rdkit import Chem
    a = mol.GetAtomWithIdx(atoms[0])
    labeled = a.GetSymbol() == "N" and a.GetIsotope() == 15 and _hydrogens(a)
    one_bond = [((N15_SP3 if a.GetHybridization() == Chem.HybridizationType.SP3 else N15_SP2), 1, None)] if labeled else []
    if (a.GetSymbol() == "O" or a.GetSymbol() == "N" and not _amide_nitrogen(a) or a.GetSymbol() not in ("C", "N")) and not labeled:
        return None   # an O-H or an amine N-H exchanges: no coupling seen
    if a.GetSymbol() == "C" and a.GetHybridization() == Chem.HybridizationType.SP2 and _hydrogens(a) == 2 and not a.GetIsAromatic():
        return None   # a =CH2: its two hydrogens differ (cis and trans to the substituent), not one group
    rank = list(equivalence.ranks(mol))
    own = {rank[index] for index in atoms}
    # the hydrogens the multiplet stands for: those of every atom equivalent to this one (CSP5 lists each H apart)
    hydrogens = sum(_hydrogens(atom) for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1 and rank[atom.GetIdx()] in own)
    if labeled and not _amide_nitrogen(a):   # an amine's N-H exchanges its H-N-C-H couplings away, not the 1J to its own 15N
        return {"couplings_hz": [one_bond[0][0][2]], "j_ranges": [list(one_bond[0][0][:2])], "hydrogens": hydrogens}
    partners = list(one_bond)   # (class, count, coupled atom or None)

    def heavy(atom):
        return [neighbour for neighbour in atom.GetNeighbors() if neighbour.GetAtomicNum() > 1]
    for b in heavy(a):
        bond = mol.GetBondBetweenAtoms(a.GetIdx(), b.GetIdx())
        if b.GetSymbol() == "F":
            partners.append((HF_GEMINAL, 1, None))
            continue
        count = _hydrogens(b)
        if count and rank[b.GetIdx()] not in own:
            if b.GetSymbol() == "O" or b.GetSymbol() == "N" and not _amide_nitrogen(b):
                pass   # exchanges
            elif a.GetSymbol() == "N" or b.GetSymbol() == "N":
                partners.append((AMIDE_NH, count, b.GetIdx()))
            elif bond.GetIsAromatic():
                if not (_benzene(a) and _benzene(b)):
                    return None   # a heteroaromatic ring's couplings: not read here
                partners.append((ORTHO, count, b.GetIdx()))
            elif bond.GetBondTypeAsDouble() == 2:
                if count == 2:   # =CH2: one cis and one trans hydrogen
                    partners += [(VINYL_CIS, 1, b.GetIdx()), (VINYL_TRANS, 1, b.GetIdx())]
                else:
                    partners.append((_vinyl(bond), count, b.GetIdx()))
            elif _aldehyde(a) or _aldehyde(b):
                partners.append((ALDEHYDE, count, b.GetIdx()))
            else:
                partners.append((VICINAL, count, b.GetIdx()))
        for c in heavy(b):
            if c.GetIdx() == a.GetIdx():
                continue
            ring = _benzene(a) and _benzene(b) and _benzene(c) and mol.GetBondBetweenAtoms(b.GetIdx(), c.GetIdx()).GetIsAromatic()
            if c.GetSymbol() == "F":
                if _benzene(a) and _benzene(b):
                    partners.append((HF_ORTHO, 1, None))
                elif b.GetHybridization() == Chem.HybridizationType.SP3 and a.GetSymbol() == "C":
                    partners.append((HF_VICINAL, 1, None))
            elif ring and _hydrogens(c) and rank[c.GetIdx()] not in own:
                partners.append((META, _hydrogens(c), c.GetIdx()))
            if ring:
                for d in heavy(c):
                    if d.GetSymbol() == "F" and d.GetIdx() != b.GetIdx():
                        partners.append((HF_META, 1, None))
    if not partners:
        return {"couplings_hz": [], "j_ranges": [], "hydrogens": hydrogens}   # a singlet
    kinds = {kind for kind, _, _ in partners}
    if len(kinds) > 2 or sum(count for _, count, _ in partners) > MOST_PARTNERS:
        return None
    for kind, _, other in partners:   # second order: a coupled group too close in hertz
        if other is not None and atoms[0] in shifts and other in shifts and abs(shifts[atoms[0]] - shifts[other]) * frequency_mhz < STRONG * kind[2]:
            return None
    lines = sorted((kind for kind, count, _ in partners for _ in range(count)), key=lambda kind: kind[2])
    return {"couplings_hz": [kind[2] for kind in lines], "j_ranges": [[kind[0], kind[1]] for kind in lines], "hydrogens": hydrogens}


@lru_cache(maxsize=512)
def _classes(molblock: str) -> str | None:
    """``equivalence.ranks`` of the molecule ``molblock`` builds, as the text it keeps on a molecule: for a structure
    with stereo marks they take a symmetry search, 0.3-0.5 s each, and every comparison capture asked again."""
    from rdkit import Chem
    from .equivalence import KEPT, ranks
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    if mol is None:
        return None
    ranks(mol)
    return mol.GetProp(KEPT)


def patterns(molecule, peaks, frequency_mhz) -> dict:
    """``{marker index: pattern}`` for a prediction's ¹H peaks (``comparison.prediction_peaks``) on ``molecule``
    (``{"molblock", "atom_ids"}``); peaks with no first-order pattern are left out."""
    from rdkit import Chem
    from .assignments import drawn_atoms
    from .equivalence import KEPT
    mol = Chem.MolFromMolBlock(molecule.get("molblock") or "", removeHs=False) if molecule else None
    if mol is None or not frequency_mhz:
        return {}
    mol.SetProp(KEPT, _classes(molecule["molblock"]))   # read by equivalence.ranks
    placed = {}
    for peak in peaks:
        try:
            placed[peak["marker_index"]] = (drawn_atoms(molecule, peak.get("atom_ids") or []), peak["ppm"])
        except ValueError:
            continue
    shifts = {atom: ppm for atoms, ppm in placed.values() for atom in atoms}
    found = {}
    for marker, (atoms, _) in placed.items():
        if atoms and all(mol.GetAtomWithIdx(atom).GetAtomicNum() > 1 for atom in atoms):
            value = pattern(mol, atoms, shifts, frequency_mhz)
            if value:
                found[marker] = value
    return found
