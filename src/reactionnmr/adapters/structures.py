"""RDKit structure identity and explicit source/provider atom associations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import xml.etree.ElementTree as ET

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdCoordGen, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from ..workers import MIRROR_ONLY, one_enantiomer, open_stereo


@dataclass(frozen=True)
class StructureRecord:
    canonical_smiles: str
    identity_key: str
    molblock: str
    atom_ids: tuple[str, ...]
    atom_map: dict[str, str]
    restrictions: tuple[str, ...]
    source_format: str
    source_text: str
    svg: str
    formula: str
    charge: int

    def to_dict(self) -> dict:
        result = asdict(self)
        result['smiles'] = self.canonical_smiles
        return result


_METALS = frozenset((*range(21, 31), *range(39, 49), *range(57, 81)))   # d- and f-block atomic numbers
_ALL_METALS = _METALS | frozenset({3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83})


def faults(mol) -> int:
    """How badly a 2D drawing collides: pairs of unbonded atoms closer than a quarter of the median bond, pairs of
    bonds that cross, and bonds over 2.5 median bonds long. A bridged ring (camphor, adamantane) crosses a bond
    however it is drawn."""
    pos = mol.GetConformer().GetPositions()[:, :2]
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]).reshape(-1, 2)
    if not len(bonds):
        return 0
    start, end = pos[bonds[:, 0]], pos[bonds[:, 1]]
    lengths = np.linalg.norm(start - end, axis=1)
    bond = np.median(lengths)
    apart = np.eye(len(pos), dtype=bool)
    apart[bonds[:, 0], bonds[:, 1]] = apart[bonds[:, 1], bonds[:, 0]] = True
    clashes = np.triu((np.linalg.norm(pos[:, None] - pos[None], axis=-1) < .25 * bond) & ~apart).sum()

    def side(o, p, q):    # sign of the turn o -> p -> q; exactly 0 where two bonds share an atom
        return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    a1, a2, b1, b2 = start[:, None], end[:, None], start[None], end[None]
    crossings = np.triu((side(b1, b2, a1) * side(b1, b2, a2) < 0) & (side(a1, a2, b1) * side(a1, a2, b2) < 0)).sum()
    return int(clashes + crossings + (lengths > 2.5 * bond).sum())


def _around_metal(mol) -> bool:
    """A one-piece metal complex drawn ligand by ligand: each ligand laid out with the metal (a chelate with its
    ring), turned to face the metal from its own share of the circle (one share per donor atom), the shares in
    turn round the metal; then the metal's bonds lengthened until nothing collides. RDKit and CoordGen lay all the
    chelate rings out as one fused ring system and pile the ligands on the metal. False when ``mol`` is not such
    a complex; the coordinates are then left as they were."""
    if len(Chem.GetMolFrags(mol)) > 1:
        return False
    metal, ligands = None, ()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in _METALS:
            loose = Chem.RWMol(mol)
            for neighbor in atom.GetNeighbors():
                loose.RemoveBond(atom.GetIdx(), neighbor.GetIdx())
            pieces = [piece for piece in Chem.GetMolFrags(loose) if atom.GetIdx() not in piece]
            if len(pieces) > len(ligands):
                metal, ligands = atom.GetIdx(), pieces
    if len(ligands) < 2:
        return False
    bound = {neighbor.GetIdx() for neighbor in mol.GetAtomWithIdx(metal).GetNeighbors()}
    donors = [[i for i in ligand if i in bound] for ligand in ligands]
    share = 2 * math.pi / sum(map(len, donors))
    placed, turned = [], 0
    for ligand, own in zip(ligands, donors):
        kept = sorted({*ligand, metal})
        piece = Chem.RWMol(mol)
        for index in reversed(range(mol.GetNumAtoms())):
            if index not in kept:
                piece.RemoveAtom(index)
        rdDepictor.Compute2DCoords(piece)
        pos = piece.GetConformer().GetPositions()[:, :2]
        at = {index: k for k, index in enumerate(kept)}
        centre = pos[[at[i] for i in own]].mean(axis=0)
        axis = centre - pos[at[metal]]
        # The metal sits back from the donors far enough that neighboring donors are one share apart as seen from it.
        width = max(np.linalg.norm(pos[at[i]] - pos[at[j]]) for i in own for j in own)
        reach = width / 2 / math.tan(min((len(own) - 1) * share, 2.9) / 2) if len(own) > 1 else np.linalg.norm(axis)
        angle = (turned + (len(own) - 1) / 2) * share
        turned += len(own)
        turn = angle - math.atan2(axis[1], axis[0])
        rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        placed.append((ligand, (pos[[at[i] for i in ligand]] - centre) @ rotation.T,
                       reach * np.array([math.cos(angle), math.sin(angle)])))
    best = None
    for stretch in (1, 1.25, 1.5, 2, 2.5, 3, 4):
        conformer = Chem.Conformer(mol.GetNumAtoms())    # the metal at the origin
        conformer.Set3D(False)     # else a MOL file reads its geometry as stereo (an octahedral Ir@OH)
        for ligand, pos, offset in placed:
            for index, (x, y) in zip(ligand, pos + stretch * offset):
                conformer.SetAtomPosition(index, (float(x), float(y), 0.))
        mol.RemoveAllConformers()
        mol.AddConformer(conformer)
        found = faults(mol)
        if best is None or found < best[0]:
            best = found, conformer
        if not found:
            break
    mol.RemoveAllConformers()
    mol.AddConformer(best[1])
    return True


def layout(mol) -> None:
    """2D coordinates, in place, for a structure that has no drawing of its own (a SMILES): RDKit's layout, or, where
    that draws atoms on one another or bonds across one another (``faults``), the least faulty of it, CoordGen's
    (better on crowded and bridged organics) and a metal complex drawn ligand by ligand (``_around_metal``). A
    chemist's own drawing is never laid out again."""
    # canonOrient=False, as RDKit's MOL writer lays out a structure without coordinates: rings square to the page.
    # The Python default (True) tilts them.
    rdDepictor.Compute2DCoords(mol, canonOrient=False)
    least = faults(mol)
    if not least:
        return
    kept = Chem.Conformer(mol.GetConformer())
    for other in (rdCoordGen.AddCoords, _around_metal):
        if other(mol) is not False and faults(mol) < least:
            least, kept = faults(mol), Chem.Conformer(mol.GetConformer())
    mol.RemoveAllConformers()
    mol.AddConformer(kept)


def _record(mol, text: str, format: str) -> StructureRecord:
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('No valid complete molecular structure was supplied.')
    if any(a.HasQuery() or a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise ValueError('Query atoms and unresolved abbreviations must be resolved in ChemDraw.')
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        if any(a.GetAtomicNum() in _ALL_METALS for a in mol.GetAtoms()):
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            mol.UpdatePropertyCache(strict=False)
        else:
            raise
    if not mol.GetNumConformers():
        layout(mol)     # a SMILES; MOL and CDXML keep the chemist's drawing
    ids = tuple(f'atom-{i}' for i in range(mol.GetNumAtoms()))
    source_map = {}
    for i, atom in enumerate(mol.GetAtoms()):
        source = (str(atom.GetIntProp('_CDX_ATOM_ID')) if atom.HasProp('_CDX_ATOM_ID')
                  else str(atom.GetAtomMapNum()) if atom.GetAtomMapNum() else f'index-{i}')
        if source in source_map:
            raise ValueError('Source atom IDs must be unique.')
        source_map[source] = ids[i]
    identity_mol = Chem.Mol(mol)
    for atom in identity_mol.GetAtoms():
        atom.SetAtomMapNum(0)
    # Remove only ordinary explicit hydrogens for identity; isotopes are retained.
    identity_mol = Chem.RemoveHs(identity_mol)
    smiles = Chem.MolToSmiles(identity_mol, canonical=True, isomericSmiles=True)
    identity_text = smiles
    if identity_mol.GetStereoGroups():
        params = Chem.SmilesWriteParams()
        identity_text = Chem.MolToCXSmiles(identity_mol, params,
                                         flags=Chem.CXSmilesFields.CX_ENHANCEDSTEREO)
    restrictions = []
    if len(Chem.GetMolFrags(mol)) > 1:
        restrictions.append('Disconnected components retained; provider coverage requires review.')
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        restrictions.append('Radical chemistry requires provider qualification.')
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        restrictions.append('Isotope labels retained; prediction isotope coverage requires qualification.')
    if mol.GetStereoGroups():
        restrictions.append('Enhanced stereo groups retained; resolve alternatives before 3D prediction.')
    if any(s.specified == Chem.StereoSpecified.Unspecified for s in open_stereo(mol)):
        restrictions.append(MIRROR_ONLY if one_enantiomer(mol) is not None else
                            'Unspecified stereochemistry retained; resolve alternatives before 3D prediction.')
    drawer = rdMolDraw2D.MolDraw2DSVG(220, 130)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, identity_mol)
    drawer.FinishDrawing()
    return StructureRecord(smiles, sha256(('rdkit-isomeric-v1:' + identity_text).encode()).hexdigest(),
                           Chem.MolToMolBlock(mol, forceV3000=True), ids, source_map,
                           tuple(restrictions), format, text, drawer.GetDrawingText(),
                           rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True), Chem.GetFormalCharge(mol))


def normalize_structures(text: str, format: str = 'smiles') -> list[StructureRecord]:
    """Return complete structures; a disconnected salt remains one graph."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Select a complete structure or supply SMILES/MOL/CDXML.')
    format = format.lower()
    if format == 'smiles':
        params = Chem.SmilesParserParams()
        params.removeHs = False
        parsed = Chem.MolFromSmiles(text.strip(), params)
        if parsed is None:
            params.sanitize = False
            raw = Chem.MolFromSmiles(text.strip(), params)
            if raw is not None and any(a.GetAtomicNum() in _ALL_METALS for a in raw.GetAtoms()):
                parsed = raw
        mols = [parsed]
    elif format in {'mol', 'molv2000', 'molv3000', 'sdf'}:
        if text.count('$$$$') > 1:
            raise ValueError('Import one SDF structure at a time to retain atom associations.')
        mols = [Chem.MolFromMolBlock(text.split('$$$$')[0], removeHs=False, strictParsing=True)]
    elif format == 'cdxml':
        if '<!ENTITY' in text.upper():
            raise ValueError('CDXML entities are not accepted.')
        tree = ET.fromstring(text)
        nodes = list(tree.iter('n'))
        for node in nodes:
            if node.get('NodeType', 'Element') != 'Element':
                raise ValueError('Expand abbreviations and resolve query atoms in ChemDraw before transfer.')
        # RDKit 2026 clears private CDXML IDs on return. Its documented parser
        # handles ReactionStepAtomMap before that cleanup. A temporary no-role
        # scheme retains node identity as atom-map labels without changing the
        # graph; restore original reaction maps and keep the original CDXML.
        source_ids = [int(node.attrib['id']) for node in nodes]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError('CDXML source atom IDs must be unique.')
        original_maps = {}
        for step in tree.iter('step'):
            pairs = step.get('ReactionStepAtomMap', '').split()
            if len(pairs) % 2:
                raise ValueError('CDXML reaction atom map is incomplete.')
            for index in range(0, len(pairs), 2):
                original_maps[int(pairs[index])] = index // 2 + 1
                original_maps[int(pairs[index + 1])] = index // 2 + 1
        pages = list(tree.iter('page'))
        if not pages or not source_ids:
            raise ValueError('CDXML contains no molecular atom nodes.')
        next_id = max(int(node.get('id', '0')) for node in tree.iter()) + 1
        scheme = ET.SubElement(pages[-1], 'scheme', {'id': str(next_id)})
        ET.SubElement(scheme, 'step', {'id': str(next_id + 1),
                      'ReactionStepAtomMap': ' '.join(str(i) for node_id in source_ids for i in (node_id, node_id))})
        mols = list(Chem.MolsFromCDXML(ET.tostring(tree, encoding='unicode'), removeHs=False))
        seen = []
        for mol in mols:
            for atom in mol.GetAtoms():
                label = atom.GetAtomMapNum()
                if label < 1 or label > len(source_ids):
                    raise ValueError('CDXML parser did not preserve an explicit source atom association.')
                source_id = source_ids[label - 1]
                seen.append(source_id)
                atom.SetIntProp('_CDX_ATOM_ID', source_id)
                atom.SetAtomMapNum(original_maps.get(source_id, 0))
        if sorted(seen) != sorted(source_ids):
            raise ValueError('CDXML parser omitted or duplicated atoms; use a validated MOL export.')
        if not mols:
            raise ValueError('CDXML contains no supported complete structures.')
    else:
        raise ValueError('Supported structure formats are SMILES, MOL V2000/V3000, SDF and CDXML.')
    return [_record(mol, text, format) for mol in mols]


def normalize_structure(text: str, format: str = 'smiles') -> StructureRecord:
    structures = normalize_structures(text, format)
    if len(structures) != 1:
        raise ValueError('Selection contains several structures; use normalize_structures.')
    return structures[0]


# Isotope labels (an option in the scheme to add 15N labeled compounds, and have the model handle them
# accordingly). Ketcher draws one from an atom's properties; SMILES writes it "[15NH2]". The label stays on the
# structure, so masses (RDKit's exact mass takes the isotope's) and the first-order 1H patterns (``first_order``) see
# it; the shift models take no labels, and a label moves a shift by under 0.01 ppm, so they predict the unlabeled
# structure, atom for atom (``unlabeled_molecule``).
LABELED = ("A compound listed with an isotope label carries that isotope at the named atom(s): "
           "for 15N (+0.997 Da), an H on 15N is a doublet with 1J(15N,1H) ~ 90 Hz (2J/3J < 5 Hz) and 15N/1H-15N maps may be present; "
           "for 2H (deuterium, +1.0063 Da per D), C-D positions are silent in 1H NMR and 1H-13C HSQC, appear in 13C{1H} as 1:1:1 triplets (CD, 1J_CD ~ 19-30 Hz), quintets (CD2) or septets (CD3) shifted -0.25 to -0.45 ppm/D upfield with reduced intensity (no 1H NOE), geminal CHD protons shift -0.015 to -0.04 ppm upfield (2J_HD ~ 2 Hz), and partial deuteration/KIE/H-D exchange gives d0/d1/d2... isotopologues at the same LC-MS retention time (quantify %D from both residual 1H integration and LC-MS M+n deconvolution); "
           "for 13C (+1.0034 Da), attached protons split by 1J(13C,1H) ~ 120-200 Hz.")


def isotope_labels(smiles: str) -> str:
    """The isotope labels of a structure in words ("15N at N6", "3x 2H (D) on C1"), "" for none."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles or "", params)
    if mol is None:
        return ""
    parts, d_by_parent = [], {}
    for atom in mol.GetAtoms():
        iso = atom.GetIsotope()
        if not iso:
            continue
        if atom.GetAtomicNum() == 1 and iso == 2 and atom.GetDegree() == 1:
            nb = atom.GetNeighbors()[0]
            key = f"{nb.GetSymbol()}{nb.GetIdx() + 1}"
            d_by_parent[key] = d_by_parent.get(key, 0) + 1
        else:
            parts.append(f"{iso}{atom.GetSymbol()} at {atom.GetSymbol()}{atom.GetIdx() + 1}")
    for key, cnt in d_by_parent.items():
        parts.append(f"{f'{cnt}x ' if cnt > 1 else ''}2H (D) on {key}")
    return ", ".join(parts)


def strip_deuterium_1h(labeled_smiles: str, entry: dict) -> dict:
    """For a predicted entry whose labeled SMILES carries [2H] (deuterium), drop the corresponding 2H atom(s)
    from resonances['1H'] so predictors, screening, and assign never expect a 1H or HSQC peak at a C-D site."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    lmol = Chem.MolFromSmiles(str(labeled_smiles or ""), params)
    if lmol is None or not any(a.GetAtomicNum() == 1 and a.GetIsotope() == 2 for a in lmol.GetAtoms()):
        return entry
    mb_text = (entry.get("molecule") or {}).get("molblock") or ""
    atom_ids = (entry.get("molecule") or {}).get("atom_ids") or []
    pmol = Chem.MolFromMolBlock(mb_text, removeHs=False)
    if pmol is None or len(atom_ids) != pmol.GetNumAtoms():
        return entry
    # Match unlabeled heavy+H graph of lmol (with AddHs) to pmol to identify which H indices in pmol are 2H
    l_full = Chem.AddHs(lmol)
    d_indices_in_l = {a.GetIdx() for a in l_full.GetAtoms() if a.GetAtomicNum() == 1 and a.GetIsotope() == 2}
    l_plain = _unlabeled(l_full)
    match = pmol.GetSubstructMatch(l_plain)
    if not match:
        return entry
    drop_ids = {atom_ids[match[idx]] for idx in d_indices_in_l if idx < len(match)}
    if not drop_ids:
        return entry
    res = ((entry.get("source") or {}).get("bundle") or {}).get("resonances") or {}
    h_rows = [row for row in res.get("1H") or [] if not (set(row.get("atom_ids") or []) <= drop_ids)]
    new_res = dict(res, **{"1H": h_rows})
    new_bundle = dict((entry.get("source") or {}).get("bundle") or {}, resonances=new_res)
    new_source = dict(entry.get("source") or {}, bundle=new_bundle)
    return dict(entry, source=new_source)


def _unlabeled(mol):
    plain = Chem.Mol(mol)
    for atom in plain.GetAtoms():
        atom.SetIsotope(0)
    return plain


def unlabeled_smiles(smiles: str) -> str:
    """The structure without its isotope labels, as canonical SMILES; ``smiles`` itself when it has none."""
    mol = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(_unlabeled(mol)) if mol is not None and any(a.GetIsotope() for a in mol.GetAtoms()) else smiles


def unlabeled_molecule(molecule: dict) -> dict:
    """A saved molecule (``{"molblock", "identity_key", "atom_ids"}``) without its isotope labels, for a shift model:
    the same atoms in the same order, so its shifts belong to the labeled structure's atoms; ``molecule`` itself
    when it has no label."""
    mol = Chem.MolFromMolBlock(molecule.get("molblock") or "", removeHs=False, strictParsing=True)
    if mol is None or not any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return molecule
    block = Chem.MolToMolBlock(_unlabeled(mol), forceV3000="V3000" in molecule["molblock"])
    return dict(molecule, molblock=block, identity_key=normalize_structure(block, "mol").identity_key)


def map_structure(record: StructureRecord, authoritative_molblock: str,
                  max_matches: int = 1000) -> dict:
    """Translate each source atom to authoritative IDs, retaining symmetry alternatives."""
    authoritative = normalize_structure(authoritative_molblock, 'mol')
    if record.identity_key != authoritative.identity_key:
        raise ValueError('Atom mapping requires identical charge/isotope/stereo chemical identities.')
    # Query only source atoms: enumerating newly generated hydrogen permutations
    # adds factorial alternatives that do not translate any drawing atom.
    source = Chem.MolFromMolBlock(record.molblock, removeHs=False)
    target_original = Chem.MolFromMolBlock(authoritative.molblock, removeHs=False)
    target = Chem.AddHs(target_original)
    ids = list(authoritative.atom_ids)
    for index in range(target_original.GetNumAtoms(), target.GetNumAtoms()):
        parent = target.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        ids.append(f'{authoritative.atom_ids[parent]}:generated-H-{index}')
    matches = target.GetSubstructMatches(source, uniquify=False, useChirality=True,
                                        maxMatches=max_matches + 1)
    if not matches:
        raise ValueError('Atom translation is unavailable.')
    over = len(matches) > max_matches
    if over:
        matches = matches[:1]
    translations = [{source_id: ids[match[record.atom_ids.index(internal_id)]]
                     for source_id, internal_id in record.atom_map.items()} for match in matches]
    if over:
        # Symmetric groups multiply: four tert-butyls alone give 6^4 = 1,296 methyl permutations. Past the limit,
        # keep one translation and give each atom its symmetry class as its alternatives, which is what the
        # full enumeration would have listed atom by atom.
        classes = list(Chem.CanonicalRankAtoms(target, breakTies=False))
        members = {}
        for index, rank in enumerate(classes):
            members.setdefault(rank, []).append(ids[index])
        source_atoms = {source_id: sorted(members[classes[matches[0][record.atom_ids.index(internal_id)]]])
                        for source_id, internal_id in record.atom_map.items()}
    else:
        # Keep full alternatives so correlated atom choices are never flattened away.
        source_atoms = {source_id: sorted({mapping[source_id] for mapping in translations})
                        for source_id in record.atom_map}
    return {'source_atom_id': source_atoms, 'ambiguous': any(len(v) > 1 for v in source_atoms.values()),
            'mappings': translations, 'identity_key': record.identity_key,
            'hydrogen_convention': 'explicit authoritative/provider hydrogens'}
