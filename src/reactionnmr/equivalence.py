"""Which atoms of a structure are equivalent in an NMR spectrum.

``ranks`` gives one class number per atom, as ``Chem.CanonicalRankAtoms(mol, breakTies=False)`` does, and is that
ranking for a structure without stereo marks. For a structure with stereo marks RDKit's ranking tells apart atoms
that a symmetry of the molecule exchanges: the anthracene photodimer drawn with its four bridgehead marks had twenty
hydrogens in twenty classes where the molecule has three (8, 8 and 4), so each of its 1H signals counted for one
hydrogen and its amount came out eight times too large against anthracene (a ratio of 23 to 1 shown where 2.9 to 1
was measured); the two methyl groups of cis-1,2-dimethylcyclohexane were two classes.

So the symmetries of such a structure are listed and atoms a symmetry exchanges are joined to RDKit's classes. A
symmetry is a mapping of the structure onto itself that keeps every stereocentre (a rotation), or onto its mirror
image (a reflection: the two halves of a meso compound). A mapping that would turn over an unmarked saturated atom
it leaves in place is no rotation and is not taken. Nothing RDKit joins is split here, so its own joins stand where
they are too generous: the two outer methyl groups of (1S,3S)-1,2,3-trimethylcyclohexane, one cis and one trans to
the middle one, stay one class of six hydrogens, as before.
"""
from __future__ import annotations

MOST = 4000             # symmetries listed at most; a structure with more keeps RDKit's classes
KEPT = "_nmr_classes"   # the classes, kept on the molecule: a multiplet is read once per signal of one structure


def ranks(mol) -> list[int]:
    """One class number per atom of ``mol`` (with or without explicit hydrogens): equal numbers, one NMR signal."""
    from rdkit import Chem

    if mol.HasProp(KEPT):
        return [int(value) for value in mol.GetProp(KEPT).split(",")]
    found = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    if any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in mol.GetAtoms()):
        found = _joined(mol, found)
    mol.SetProp(KEPT, ",".join(str(value) for value in found))
    return found


def _turned(atom, symmetry) -> bool | None:
    """Whether a symmetry that leaves ``atom`` in place turns it over (an odd exchange of its neighbours), for a
    saturated atom with four different places around it and no mark of its own; None where that says nothing (an
    atom with two hydrogens, a flat atom, a marked atom: RDKit compares its mark)."""
    from rdkit import Chem

    if (atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED or atom.GetHybridization() != Chem.HybridizationType.SP3
            or atom.GetTotalNumHs() > 1 or atom.GetDegree() + atom.GetTotalNumHs() != 4):
        return None
    around = [neighbour.GetIdx() for neighbour in atom.GetNeighbors()]
    moved = [around.index(symmetry[place]) for place in around]
    seen, odd = set(), False
    for start in range(len(moved)):   # the parity of the exchange, cycle by cycle
        length = 0
        while start not in seen:
            seen.add(start)
            start = moved[start]
            length += 1
        if length and length % 2 == 0:
            odd = not odd
    return odd


def _joined(mol, found) -> list[int]:
    """RDKit's classes of a structure with stereo marks, with the atoms joined that a symmetry exchanges. Hydrogens
    are left out of the matching (three on a methyl carbon are six mappings of nothing new) and take the class of the
    atom they are on."""
    from rdkit import Chem

    marked = Chem.Mol(mol)
    for atom in marked.GetAtoms():
        atom.SetIntProp("_place", atom.GetIdx())
    heavy = Chem.RemoveHs(marked)
    places = [atom.GetIntProp("_place") for atom in heavy.GetAtoms()]
    mirror = Chem.Mol(heavy)
    for atom in mirror.GetAtoms():
        atom.InvertChirality()
    parent = list(range(heavy.GetNumAtoms()))

    def root(place):
        while parent[place] != place:
            parent[place] = parent[parent[place]]
            place = parent[place]
        return place

    for query, reflected in ((heavy, False), (mirror, True)):
        symmetries = heavy.GetSubstructMatches(query, uniquify=False, useChirality=True, maxMatches=MOST)
        if len(symmetries) >= MOST:
            return found
        for symmetry in symmetries:
            turns = [_turned(atom, symmetry) for atom in heavy.GetAtoms() if symmetry[atom.GetIdx()] == atom.GetIdx()]
            if any(turn is not None and turn != reflected for turn in turns):
                continue      # it would turn over an atom that a rotation keeps (or keep one a reflection turns)
            for one, other in enumerate(symmetry):
                first, second = root(one), root(other)
                if first != second:
                    parent[second] = first
    orbit = {places[place]: places[root(place)] for place in range(heavy.GetNumAtoms())}
    for atom in mol.GetAtoms():   # a hydrogen written out: with those on the atoms of its atom's class
        if atom.GetIdx() not in orbit:
            on = [neighbour.GetIdx() for neighbour in atom.GetNeighbors()]
            orbit[atom.GetIdx()] = orbit.get(on[0], atom.GetIdx()) if on else atom.GetIdx()
    # RDKit's classes joined along the orbits: one number per joined set
    joined = list(range(mol.GetNumAtoms()))

    def top(place):
        while joined[place] != place:
            joined[place] = joined[joined[place]]
            place = joined[place]
        return place

    first_of = {}
    for atom in mol.GetAtoms():
        place = atom.GetIdx()
        heavy_atom = atom.GetAtomicNum() > 1
        for key in (("rank", found[place]), ("orbit", orbit[place], heavy_atom)):
            if key in first_of:
                a, b = top(first_of[key]), top(place)
                if a != b:
                    joined[b] = a
            else:
                first_of[key] = place
    return [top(place) for place in range(mol.GetNumAtoms())]
