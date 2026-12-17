"""Vicinal 1H-1H couplings of a ring CH predicted from the 3D structure, for telling diastereomers apart by their
multiplets.

Each member's conformers are embedded (RDKit ETKDG) and minimised (MMFF94); each H-C-C-H coupling of the chosen carbon's
hydrogen is computed from its dihedral angle by the Haasnoot-de Leeuw-Altona relation (C. A. G. Haasnoot, F. A. A. M.
de Leeuw, C. Altona, Tetrahedron 1980, 36, 2783: the parameter set by the number of non-hydrogen substituents on the
H-C-C-H fragment, Huggins electronegativity differences with the beta correction), and averaged over the conformers by
their Boltzmann weights at 298 K. ``predict`` caches by structure and atom, so a family is embedded once per run.
"""
from __future__ import annotations

import math
from functools import lru_cache

# (P1, P2, P3, P4, P5, P6) by the number of non-hydrogen substituents on the fragment (Haasnoot et al. 1980, Table 2)
HLA = {2: (13.70, -0.73, 0.00, 0.56, -2.47, 16.9), 3: (13.22, -0.99, 0.00, 0.87, -2.46, 19.9), 4: (13.24, -0.91, 0.00, 0.53, -2.41, 15.5)}
BETA = 0.14                                      # P7: the beta substituents' correction to an alpha substituent's difference
HUGGINS = {"H": 2.20, "C": 2.60, "N": 3.05, "O": 3.50, "F": 3.90, "S": 2.60, "Cl": 3.15, "Br": 2.95, "I": 2.65, "P": 2.19,
           "Si": 1.90, "B": 2.04}
CONFORMERS = 30
RT = 0.5925                                      # kcal/mol at 298 K
SEED = 0xC0DE


def _delta(atom, away):
    """The substituent's electronegativity difference to hydrogen, less ``BETA`` times its own substituents' (but not
    the fragment carbon it hangs on)."""
    chi = HUGGINS.get(atom.GetSymbol(), 2.6) - HUGGINS["H"]
    beta = sum(HUGGINS.get(n.GetSymbol(), 2.6) - HUGGINS["H"] for n in atom.GetNeighbors() if n.GetIdx() != away and n.GetAtomicNum() > 1)
    return chi - BETA * beta


def coupling(phi, substituents):
    """3J(H,H) in Hz for the dihedral ``phi`` (degrees) and the fragment's substituents [(delta chi, xi)]."""
    p1, p2, p3, p4, p5, p6 = HLA[min(4, max(2, len(substituents)))]
    rad = math.radians(phi)
    j = p1 * math.cos(rad) ** 2 + p2 * math.cos(rad) + p3
    for chi, xi in substituents:
        j += chi * (p4 + p5 * math.cos(math.radians(xi * phi + p6 * abs(chi))) ** 2)
    return j


def _dihedral(conf, a, b, c, d):
    from rdkit.Chem import rdMolTransforms
    return rdMolTransforms.GetDihedralDeg(conf, a, b, c, d)


KIND = "predicted-couplings"   # ``predict``'s result kept in an experiment's store (``kept``)


def kept(store, molblock: str, atom: int) -> tuple[float, ...]:
    """``predict`` once per structure, atom and version of this module in an experiment: saved in ``store`` (kind
    ``KIND``) for the next process to read. A family's 13 members took 49 s in each analysis process of a real crude,
    and the comparison after a reply runs in a process of its own (2026-11-28). A store that cannot be written keeps
    nothing."""
    from pathlib import Path

    from .models import input_hash
    key = input_hash({"code": Path(__file__).read_bytes().hex(), "molblock": molblock, "atom": atom})
    try:
        return tuple(store.get(KIND, key)["values"])
    except (KeyError, AttributeError, TypeError):
        pass
    values = predict(molblock, atom)
    try:
        store.put(KIND, {"id": key, "values": list(values)})
    except Exception:   # a snapshot of records, a database locked past its timeout: computed again next time
        pass
    return values


@lru_cache(maxsize=256)
def predict(molblock: str, atom: int) -> tuple[float, ...]:
    """The Boltzmann-averaged vicinal couplings (Hz, largest first) of the hydrogen on heavy atom ``atom`` of the
    molecule ``molblock`` (with or without its hydrogens), one per neighbouring hydrogen; () when it has none or
    no conformer embeds."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    if mol is None:
        return ()
    mol = Chem.AddHs(mol, addCoords=True)
    centre = mol.GetAtomWithIdx(atom)
    own = [n.GetIdx() for n in centre.GetNeighbors() if n.GetAtomicNum() == 1]
    if len(own) != 1:
        return ()
    h1 = own[0]
    pairs = []   # (h2, c2): each hydrogen on a heavy neighbour of the centre
    for neighbour in centre.GetNeighbors():
        if neighbour.GetSymbol() == "C":   # an O-H or N-H exchanges: no coupling is seen
            pairs += [(h.GetIdx(), neighbour.GetIdx()) for h in neighbour.GetNeighbors() if h.GetAtomicNum() == 1]
    if not pairs:
        return ()
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=CONFORMERS, params=params))
    if not ids:
        return ()
    energies = [energy for _, energy in AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)] if AllChem.MMFFHasAllMoleculeParams(mol) else [0.] * len(ids)
    low = min(energies)
    weights = [math.exp(-(energy - low) / RT) for energy in energies]
    total = sum(weights)
    # a CH2's two hydrogens carry no label of their own: which one is axial differs between conformers, so each
    # neighbour's couplings are ranked within a conformer (largest first) and averaged rank by rank
    groups = {}
    for h2, c2 in pairs:
        groups.setdefault(c2, []).append(h2)
    found = []
    for c2, hydrogens in groups.items():
        averaged = [0.] * len(hydrogens)
        for conf_id, weight in zip(ids, weights):
            conf = mol.GetConformer(conf_id)
            values = []
            for h2 in hydrogens:
                phi = _dihedral(conf, h1, atom, c2, h2)
                subs = []
                for carbon, other, hydrogen in ((atom, c2, h1), (c2, atom, h2)):   # the non-H substituents on each fragment carbon
                    for sub in mol.GetAtomWithIdx(carbon).GetNeighbors():
                        if sub.GetIdx() in (other, hydrogen) or sub.GetAtomicNum() == 1:
                            continue
                        # orientation xi: -1 where the substituent stands +120 degrees round from the fragment's hydrogen, +1
                        # at -120; this sign gives a chair's couplings (ax-ax 11, ax-eq 4.7, eq-eq 3 Hz), the other 2.4 for ax-eq
                        ref = _dihedral(conf, sub.GetIdx(), carbon, other, h2 if carbon == atom else h1)
                        xi = -1 if math.sin(math.radians(ref - phi)) > 0 else 1
                        subs.append((_delta(sub, carbon), xi))
                values.append(coupling(phi, subs))
            if len(hydrogens) == 3:   # a methyl turns freely: its three couplings are one average
                values = [sum(values) / 3] * 3
            for rank, value in enumerate(sorted(values, reverse=True)):
                averaged[rank] += weight * value / total
        found += averaged
    return tuple(sorted((round(j, 2) for j in found), reverse=True))


def large(js, threshold=7.0) -> int:
    """How many couplings are large (an axial-axial pair on a chair: about 10 Hz)."""
    return sum(j >= threshold for j in js)


def distance(predicted, measured) -> float:
    """Root mean square difference (Hz) between a measured multiplet's couplings and a member's predicted ones, both
    largest first, over as many as were measured (small couplings may stay unresolved)."""
    n = min(len(predicted), len(measured))
    if n == 0:
        return float("inf")
    return math.sqrt(sum((p - m) ** 2 for p, m in zip(predicted[:n], measured[:n])) / n)


def pair(predicted: dict, measured: dict, error: float) -> dict:
    """The best pairing of measured sets {set: js} with members {member: js}, the swapped one's distance, the margin, and
    whether it decides (margin above ``error``). One set: each member tried on it. Two sets, two members: both ways."""
    members, sets = list(predicted), list(measured)
    if not members or not sets:
        return {"pairing": {}, "rms": {}, "margin": 0., "outcome": "not assigned"}
    if len(sets) == 1:
        costs = sorted((distance(predicted[m], measured[sets[0]]), m) for m in members)
        best, second = costs[0], costs[1] if len(costs) > 1 else (float("inf"), None)
        margin = second[0] - best[0]
        pairing = {sets[0]: best[1]}
        rms = {"best": round(best[0], 2), "swapped": round(second[0], 2) if second[1] else None}
    else:
        a, b = members[:2]
        s1, s2 = sets[:2]
        straight = math.hypot(distance(predicted[a], measured[s1]), distance(predicted[b], measured[s2])) / math.sqrt(2)
        swapped = math.hypot(distance(predicted[b], measured[s1]), distance(predicted[a], measured[s2])) / math.sqrt(2)
        pairing = {s1: a, s2: b} if straight <= swapped else {s1: b, s2: a}
        best, worse = min(straight, swapped), max(straight, swapped)
        margin = worse - best
        rms = {"best": round(best, 2), "swapped": round(worse, 2)}
    return {"pairing": pairing, "rms": rms, "margin": round(margin, 2) if math.isfinite(margin) else None,
            "outcome": "assigned" if math.isfinite(margin) and margin > error else "not assigned"}
