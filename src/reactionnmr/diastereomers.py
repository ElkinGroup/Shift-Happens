"""Diastereomers of a compound drawn flat: every stereocenter is marked explicitly, and the diastereomers are
assigned wherever the data can tell them apart.

A listed compound whose stereocentres the drawing leaves open stands for its diastereomers: ``expand`` lists each one
(one of each mirror-image pair: NMR in an achiral solvent cannot tell enantiomers apart) as a compound of its own, every
stereocentre marked, named so the relation reads at once ("cis" / "trans" for two centres on one ring, relative
descriptors such as "(1R*,3S*)" otherwise). The flat entry stays as their family: set aside from the comparison
(``included`` False, ``family`` True, ``members``), its id the family's for the amounts; each member carries
``family_id`` and ``form_of`` (the flat compound's key, so the verdict folds them into one word until a test assigns
one). At most ``CAP`` members: past that the compound is left as drawn and the app says why.
"""
from __future__ import annotations

from functools import lru_cache

CAP = 4                  # members of one family (three stereocentres): each is predicted and compared, in seconds
ORIGIN = "diastereomer"
SEED = 0xD1A5            # the 3D embedding that reads cis or trans, fixed so the name never changes between runs


def _mirror(smiles):
    from rdkit import Chem
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles.replace("@@", "!").replace("@", "@@").replace("!", "@")))


def open_centres(smiles) -> list[int]:
    """Atom indices of the tetrahedral stereocentres the drawing leaves open."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return []
    return [index for index, tag in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False) if tag == "?"]


@lru_cache(maxsize=2048)
def buildable(smiles: str) -> bool:
    """Whether a structure with its stereocentres marked can be built in 3D. Marking every centre of a cage both ways
    writes stereoisomers no molecule can have: the [4+4] photodimer of anthracene has four bridgehead centres and one
    geometry, the cage fixes them, yet three "diastereomers" were listed and compared (those are left
    out). RDKit's distance geometry builds every real structure tried in milliseconds (decalins, norbornanes,
    steroids) and fails on an impossible one, from ordered and from random starting coordinates alike. A structure
    that cannot be read is left to whoever reads it next (True)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return True
    mol = Chem.AddHs(mol)
    return (AllChem.EmbedMolecule(mol, randomSeed=SEED, maxAttempts=20) == 0
            or AllChem.EmbedMolecule(mol, randomSeed=SEED, maxAttempts=20, useRandomCoords=True) == 0)


def members(smiles) -> list[str] | None:
    """The marked diastereomers of a structure drawn flat, one of each mirror pair (canonical SMILES), in a fixed order;
    [] when it has none to open (no open centre, only enantiomers, or one form only that can be built), None when
    more than ``CAP``. A stereoisomer that cannot be built in 3D is none (``buildable``)."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    if not open_centres(smiles):
        return []
    options = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=4 * CAP + 1, unique=True)
    seen, kept = set(), []
    for isomer in EnumerateStereoisomers(Chem.MolFromSmiles(smiles), options=options):
        text = Chem.MolToSmiles(isomer)
        if text in seen:
            continue
        seen.update((text, _mirror(text)))
        if buildable(text):
            kept.append(min(text, _mirror(text)))
    if len(kept) > CAP:
        return None
    return sorted(kept) if len(kept) > 1 else []


def label(smiles) -> str:
    """"cis" or "trans" for two stereocentres on one ring, read off a fixed 3D embedding (the two substituents off the
    ring on one face or on opposite faces); otherwise each marked double bond's E or Z, then the centres' relative
    descriptors, the first set to R*."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    centres = Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)
    ring = mol.GetRingInfo()
    if len(centres) == 2:
        rings = [set(atoms) for atoms in ring.AtomRings() if centres[0][0] in atoms and centres[1][0] in atoms]
        if rings:
            heavy = Chem.AddHs(mol)
            if AllChem.EmbedMolecule(heavy, randomSeed=SEED) == 0:
                xyz = heavy.GetConformer().GetPositions()
                atoms = sorted(rings[0])
                centre = xyz[atoms].mean(axis=0)
                normal = np.linalg.svd(xyz[atoms] - centre)[2][2]
                faces = []
                for index, _ in centres:   # the face of each centre's substituent, read from its hydrogen where it has one
                    near = [n for n in heavy.GetAtomWithIdx(index).GetNeighbors() if n.GetIdx() not in rings[0]]
                    hydrogen = [n.GetIdx() for n in near if n.GetAtomicNum() == 1]
                    other = [n.GetIdx() for n in near if n.GetAtomicNum() > 1]
                    sign = np.sign(np.dot(xyz[hydrogen[0]] - xyz[index], normal)) * -1 if hydrogen else np.sign(np.dot(xyz[other[0]] - xyz[index], normal))
                    faces.append(sign)
                return "cis" if faces[0] == faces[1] else "trans"
    # relative descriptors: the mirror image is taken where the first R or S is S. A pseudoasymmetric centre's r or s
    # (pentane-2,3,4-triol's middle carbon) is the same in both mirror images and stays as it is.
    flip = {"R": "S", "S": "R"}
    first = next((tag for _, tag in centres if tag in flip), "R")
    # a double bond drawn without its geometry is opened too (an imidate's C=N): its E or Z leads, or two members
    # that differ only there carry one name (both "(R*)" in the Mitsunobu example)
    # (read from the structure as parsed: finding the centres above rewrites a bond's E or Z as cis or trans)
    bonds = [{Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}[bond.GetStereo()] for bond in Chem.MolFromSmiles(smiles).GetBonds()
             if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)]
    return "(" + ",".join(bonds + [f"{flip[tag] if first == 'S' and tag in flip else tag}*" for _, tag in centres]) + ")"


def expand(controller, say=print) -> list[dict]:
    """List the diastereomers of every included compound drawn flat (see the module); returns the members listed now."""
    from .knowns import _canonical
    store = controller.store
    listed = {_canonical(item.get("smiles")): item for item in store.list("candidate") if item.get("smiles")}
    added = []
    for flat in [item for item in store.list("candidate") if item.get("included", True) and item.get("smiles")
                 and not item.get("background") and not item.get("family") and item.get("origin") != ORIGIN]:
        found = members(flat["smiles"])
        if found is None:
            say(f"{flat.get('name') or flat['smiles']} has {len(open_centres(flat['smiles']))} stereocentres the drawing leaves open: "
                f"more than {CAP} diastereomers, so it is compared as drawn, not one by one. Draw the stereocentres to compare them.")
            continue
        if not found:
            continue
        name = flat.get("name") or flat["smiles"]
        try:   # one compound whose diastereomers cannot be named or listed stays as drawn; the others go on
            labels = {smiles: label(smiles) for smiles in found}
            ids = []
            for smiles in found:
                record = listed.get(_canonical(smiles)) or controller.add_structure(smiles, f"{name}, {labels[smiles]}", source=f"diastereomer of {name}")
                record = store.put("candidate", dict(record, included=True, origin=ORIGIN, family_id=flat["id"], form_of=_canonical(flat["smiles"]),
                                                     name=f"{name}, {labels[smiles]}", kept=True))
                ids.append(record["id"])
                added.append(record)
            store.put("candidate", dict(flat, included=False, family=True, members=ids))
        except Exception as error:
            say(f"{name}: its diastereomers could not be listed ({type(error).__name__}: {error}). It is compared as drawn, "
                "its stereocentres left open.")
            continue
        say(f"{name} is drawn without its {len(open_centres(flat['smiles']))} stereocentres: its {len(ids)} diastereomers are listed "
            f"({', '.join(labels[smiles] for smiles in found)}), each with its stereocentres marked.")
    return added
