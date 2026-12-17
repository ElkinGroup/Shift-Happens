"""Reaction schemes and structures from ChemDraw, RXN, MOL and SDF files, or from pasted text.

A scheme gives the reaction the app analyses: reactants, reagents and products as SMILES, the
conditions text written at the arrow and, when that text names exactly one, the reaction solvent.
RDKit parses the structures. Roles come from ChemDraw's own reaction step or, in a file without
one, from where each object sits relative to the arrow.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from ..models import BridgeError

STRUCTURE_SUFFIXES = {".cdxml", ".cdx", ".rxn", ".mol", ".sdf", ".smi", ".smiles"}
PICTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".svg", ".emf", ".pdf", ".pptx", ".docx"}
SIZE_LIMIT_BYTES = 64 * 1024 * 1024
ROLES = ("reactants", "reagents", "products")
# Solvents as written at an arrow, under the names `processing.normalize_solvent` gives them.
SOLVENT_WORDS = {
    "mecn": "acetonitrile", "ch3cn": "acetonitrile", "acetonitrile": "acetonitrile",
    "thf": "tetrahydrofuran", "tetrahydrofuran": "tetrahydrofuran",
    "dcm": "dichloromethane", "ch2cl2": "dichloromethane", "dichloromethane": "dichloromethane",
    "chcl3": "chloroform", "chloroform": "chloroform", "meoh": "methanol", "methanol": "methanol",
    "dmso": "dimethylsulfoxide", "acetone": "acetone", "benzene": "benzene", "phh": "benzene",
    "toluene": "toluene", "phme": "toluene", "dmf": "dimethylformamide", "etoh": "ethanol", "ethanol": "ethanol",
    "et2o": "diethyl ether", "dioxane": "1,4-dioxane", "dce": "1,2-dichloroethane", "etoac": "ethyl acetate",
    "h2o": "water", "water": "water", "hexane": "hexane", "hexanes": "hexane",
}   # pyridine and Et3N are left out: at an arrow they are far more often the base than the solvent


def is_scheme_path(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in STRUCTURE_SUFFIXES | PICTURE_SUFFIXES


def named_solvent(conditions: str) -> str:
    """The reaction solvent, when the conditions text names exactly one; a mixture or none gives ''."""
    found = {SOLVENT_WORDS[word] for word in re.findall(r"[a-z0-9]+", conditions.lower()) if word in SOLVENT_WORDS}
    return found.pop() if len(found) == 1 else ""


def scheme_summary(scheme: dict) -> str:
    """How a scheme was read, in a chemist's words: "1 starting material, 3 reagents, 1 product".

    ``scheme`` is anything with ``reactants``, ``reagents`` and ``products`` lists (and ``solvents``, when it has
    them): what ``read_scheme`` returns, or a saved ``reaction`` record.
    """
    def count(key, one):
        number = len(scheme.get(key) or ())
        return f"{number} {one}{'' if number == 1 else 's'}" if number else ""

    parts = [count("reactants", "starting material") or "no starting material", count("reagents", "reagent"),
             count("solvents", "solvent"), count("products", "product") or "no product"]
    return ", ".join(part for part in parts if part)


def scheme_caution(scheme: dict) -> str:
    """One sentence when a scheme, as read, cannot be the reaction that was run; '' when nothing is wrong with it.

    The case: a product that is the same structure as a starting material (pasted reaction SMILES with one structure
    on both sides read exactly so). A scheme without a product is no fault (the user may leave the
    product blank): ``scheme_summary`` says "no product", and the window asks once before its first analysis
    (``ui.workbench.window.NO_PRODUCT_QUESTION``).
    """
    reactants, products = list(scheme.get("reactants") or ()), list(scheme.get("products") or ())
    same = [smiles for smiles in products if smiles in reactants]
    if not same:
        return ""
    mol = Chem.MolFromSmiles(same[0])
    formula = f" ({rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True)})" if mol is not None else ""
    if len(same) == len(products):
        return (f"The product was read as the same structure as a starting material{formula}, so as read nothing reacts "
                "and the app cannot tell which reaction it is. Check what stands after the arrow.")
    return f"A product was read as the same structure as a starting material{formula}. Check what stands after the arrow."


def _smiles(mol) -> str:
    """Canonical SMILES of one complete structure, without atom maps; ValueError says why it is not one."""
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("it could not be read")
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError("it has a generic group (R, X or a label ChemDraw could not expand)")
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(mol)
    except Exception as error:   # RDKit raises several unrelated exception types here
        raise ValueError("its valences are not valid as drawn") from error
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _formula(mol) -> str:
    mol.UpdatePropertyCache(strict=False)
    return rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True)


def _scheme(name: str, roles: dict, others=(), texts=(), notes=(), source: str | None = None) -> dict:
    """The record handed to ``AnalysisController.add_scheme``: role lists, structures without a role, conditions."""
    unique = {role: list(dict.fromkeys(roles.get(role, ()))) for role in ROLES}
    notes = list(notes)
    if (unique["products"] or unique["reagents"]) and not unique["reactants"]:
        notes.append(f"No structure stands before the arrow in {name}, so its structures were added as compounds without roles.")
        others = [smiles for role in ROLES for smiles in unique[role]] + list(others)
        unique = {role: [] for role in ROLES}
    conditions = "; ".join(" ".join(text.split()) for text in texts if text.strip())
    placed = {smiles for role in ROLES for smiles in unique[role]}
    return {**unique, "others": [smiles for smiles in dict.fromkeys(others) if smiles not in placed],
            "conditions": conditions, "solvent": named_solvent(conditions), "notes": notes, "source_name": name,
            "original_cdxml": source, "unread": []}


def _arrow_role(along: float, across: float) -> str | None:
    """The role of an object from where it sits relative to the reaction arrow, or None when it has none.

    ``along`` is the object's position on the arrow's own axis: 0 at the tail, 1 at the head, negative
    before the tail, above 1 past the head. ``across`` is its distance from that axis in arrow lengths
    (always positive, whichever side). Returns "reactants", "reagents" or "products".
    """
    if along < 0:
        return "reactants"
    if along > 1:
        return "products"
    return "reagents" if across <= 1 else None   # further from the shaft than the arrow is long: a title or a legend


def _point(text: str) -> tuple[float, float]:
    x, y = (float(value) for value in text.split()[:2])
    return x, y


def _centre(element) -> tuple[float, float] | None:
    """Mean position of a structure's own atoms, or the middle of a text's box."""
    points = [_point(node.get("p")) for node in element.findall("n") if node.get("p")]
    if not points and element.get("BoundingBox"):
        box = [float(value) for value in element.get("BoundingBox").split()]
        points = [(box[0], box[1]), (box[2], box[3])]
    if not points and element.get("p"):
        points = [_point(element.get("p"))]
    return (sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points)) if points else None


def _place(point, tail, head) -> tuple[float, float]:
    """A point as (fraction of the way from tail to head, distance from the arrow's line in arrow lengths)."""
    dx, dy = head[0] - tail[0], head[1] - tail[1]
    length = dx * dx + dy * dy
    px, py = point[0] - tail[0], point[1] - tail[1]
    return (px * dx + py * dy) / length, abs(px * dy - py * dx) / length


MARK = re.compile(r"(?:\d+|n)?\s*[+\-\u2212\u2013]?\d*")   # a subscript or a charge beside a drawn bracket: "4", "2-", "n", "3+"


def _from_cdxml(text: str, name: str) -> dict:
    again = "Save the scheme again from ChemDraw as .cdxml and add that file."
    if "<!ENTITY" in text.upper():
        raise BridgeError(f"{name} declares XML entities, which are not accepted. {again}")
    try:
        root = ET.fromstring(text)
        with rdBase.BlockLogs():
            drawn = {mol.GetProp("CDX_FRAG_ID"): mol for mol in Chem.MolsFromCDXML(text, sanitize=False, removeHs=False)}
            valid = {mol.GetProp("CDX_FRAG_ID"): mol for mol in Chem.MolsFromCDXML(text)}   # sanitised: keeps wedge stereo
    except (ET.ParseError, RuntimeError, KeyError, ValueError) as error:
        raise BridgeError(f"{name} could not be read as a ChemDraw file ({error}). {again}") from error
    parent = {child: element for element in root.iter() for child in element}
    by_id = {element.get("id"): element for element in root.iter() if element.get("id")}

    def within(element, container):
        while element is not None and element is not container:
            element = parent.get(element)
        return element is container

    # A fragment inside an atom is an abbreviation's expansion (Ph, Boc), not a structure of its own.
    fragments = {key: item for key, item in by_id.items() if item.tag == "fragment" and parent[item].tag != "n" and key in drawn}
    def said(element):
        return "".join(part.text or "" for part in element.iter("s"))

    def undefined_label(fragment):
        """The text of an atom label that stands for no defined atom or group; RDKit would read it as a carbon."""
        for node in fragment.iter("n"):
            kind = node.get("NodeType", "Element")
            expanded = kind in ("Fragment", "Nickname") and node.find("fragment") is not None
            if kind not in ("Element", "ExternalConnectionPoint", "GenericNickname") and not expanded:
                return said(node) or kind
        return None

    def bracket(fragment):
        """A drawn bracket (around a salt's ion, a polymer's unit): unlabelled carbons only, in a group whose other
        members are only a subscript or a charge ("4", "2-", "n"). RDKit reads it as an alkane; it is no compound."""
        group = parent.get(fragment)
        others = [child for child in group if child is not fragment] if group is not None and group.tag == "group" else []
        return bool(others) and all(child.tag == "t" and MARK.fullmatch(" ".join(said(child).split())) for child in others) and all(
            node.get("Element", "6") == "6" and node.get("NodeType", "Element") == "Element" and node.find("t") is None
            for node in fragment.iter("n"))

    def label_near(fragment):
        """The text nearest to a structure that names something (not an atom's label, a subscript or a charge)."""
        here = _centre(fragment)
        words = [(element, " ".join(said(element).split())) for element in root.iter("t")
                 if parent[element].tag != "n" and _centre(element) and here]
        named = [(abs(_centre(element)[0] - here[0]) + abs(_centre(element)[1] - here[1]), text)
                 for element, text in words if re.search(r"[A-Za-z]{2}", text)]
        return min(named)[1] if named else ""

    fragments = {key: item for key, item in fragments.items() if not bracket(item)}
    smiles, unread, notes = {}, {}, []
    for key, item in fragments.items():
        try:
            if undefined_label(item):
                raise ValueError(f"its label '{undefined_label(item)}' is not a group ChemDraw could expand")
            smiles[key] = _smiles(valid.get(key) or drawn[key])
        except ValueError as error:
            if "valences" not in str(error):
                notes.append(f"The structure {_formula(drawn[key])} in {name} was left out: {error}.")
                continue
            # A structure RDKit cannot take (a polyoxometalate, a metal cluster) is still part of the reaction: kept by
            # its formula and the label beside it, without a structure, so it is neither predicted nor lost.
            label = label_near(item)
            unread[key] = {"name": label or _formula(drawn[key]), "formula": _formula(drawn[key]), "why": str(error)}
            notes.append(f"{label + ' (' if label else ''}{_formula(drawn[key])}{')' if label else ''} in {name} is kept by "
                         f"its name, without a structure: {error}. It is not predicted or compared with the spectra.")
    if not fragments:
        raise BridgeError(f"{name} holds no chemical structure. Draw the reaction in ChemDraw, save it as .cdxml and add that file.")

    def members(ids):
        """The structures and the texts that the object ids of a reaction-step attribute stand for."""
        elements = [by_id[key] for key in (ids or "").split() if key in by_id]
        return ([key for element in elements for key, item in fragments.items() if key in smiles | unread.keys() and within(item, element)],
                [said(element) for element in elements if element.tag == "t"])

    steps = [step for step in root.iter("step") if step.get("ReactionStepReactants") or step.get("ReactionStepProducts")]
    arrows = list(root.iter("arrow")) or [item for item in root.iter("graphic")
                                          if item.get("GraphicType") == "Line" and item.get("ArrowType", "NoHead") != "NoHead"]
    if len(steps) > 1 or not steps and len(arrows) > 1:
        raise BridgeError(f"{name} holds {max(len(steps), len(arrows))} reaction steps, and one crude is compared with one "
                          "step. Keep the step you ran, save the file and add it again.")
    roles, texts = {role: [] for role in ROLES}, []
    if steps:
        step = steps[0]
        roles["reactants"], _ = members(step.get("ReactionStepReactants"))
        roles["products"], _ = members(step.get("ReactionStepProducts"))
        for side in ("ReactionStepObjectsAboveArrow", "ReactionStepObjectsBelowArrow"):
            structures, words = members(step.get(side))
            roles["reagents"] += structures
            texts += words
    elif arrows:
        arrow = arrows[0]
        if arrow.tag == "arrow":
            tail, head = _point(arrow.get("Tail3D")), _point(arrow.get("Head3D"))
        else:   # a line graphic's box runs from the head to the tail
            head, tail = _point(arrow.get("BoundingBox")), _point(" ".join(arrow.get("BoundingBox").split()[2:]))
        for key, item in fragments.items():
            role = _arrow_role(*_place(_centre(item), tail, head)) if key in smiles | unread.keys() else None
            if role:
                roles[role].append(key)
        labels = [item for item in root.iter("t") if parent[item].tag != "n" and _centre(item)]
        labels.sort(key=lambda item: _centre(item)[1])   # top to bottom, as read
        texts = [said(item) for item in labels if _arrow_role(*_place(_centre(item), tail, head)) == "reagents"]
    else:
        notes.append(f"{name} has no reaction arrow, so its structures were added as compounds without roles.")
    placed = {key for role in ROLES for key in roles[role]}
    # its role from the step or the arrow; else a reagent when its label is among the words at the arrow ("3% NaDT")
    said_at_arrow = " ".join(" ".join(words.split()) for words in texts)
    kept = [dict(unread[key], role=next((role for role in ROLES if key in roles[role]), "")
                 or ("reagents" if unread[key]["name"] and re.search(rf"(?<!\w){re.escape(unread[key]['name'])}(?!\w)", said_at_arrow) else ""))
            for key in unread]
    return dict(_scheme(name, {role: [smiles[key] for key in roles[role] if key in smiles] for role in ROLES},
                        [value for key, value in smiles.items() if key not in placed], texts, notes, text), unread=kept)


def _from_cdx(path: Path) -> dict:
    """A binary ChemDraw file: structures, and the roles of ChemDraw's own reaction step when it has one."""
    parameters = Chem.CDXMLParserParams()
    parameters.format = Chem.CDXMLFormat.CDX
    loose = Chem.CDXMLParserParams()
    loose.format, loose.sanitize, loose.removeHs = Chem.CDXMLFormat.CDX, False, False
    try:
        with rdBase.BlockLogs():
            valid = {mol.GetProp("CDX_FRAG_ID"): mol for mol in Chem.MolsFromCDXMLFile(str(path), parameters)}
            drawn = {mol.GetProp("CDX_FRAG_ID"): mol for mol in Chem.MolsFromCDXMLFile(str(path), loose)}
    except (RuntimeError, KeyError, ValueError, OSError) as error:
        raise BridgeError(f"{path.name} could not be read as a ChemDraw file ({error}). Save the scheme from ChemDraw "
                          "as .cdxml and add that file.") from error
    if not drawn:
        raise BridgeError(f"{path.name} holds no chemical structure. Draw the reaction in ChemDraw, save it as .cdxml "
                          "and add that file.")
    if len({mol.GetProp("CDX_STEP_ID") for mol in drawn.values() if mol.HasProp("CDX_STEP_ID")}) > 1:
        raise BridgeError(f"{path.name} holds more than one reaction step, and one crude is compared with one step. "
                          "Keep the step you ran, save the file and add it again.")
    roles, others, notes = {role: [] for role in ROLES}, [], []
    for key, mol in drawn.items():
        try:
            smiles = _smiles(valid.get(key) or mol)
        except ValueError as error:
            notes.append(f"The structure {_formula(mol)} in {path.name} was left out: {error}.")
            continue
        role = next((role for role, mark in zip(ROLES, ("CDX_REAGENT_ID", "CDX_AGENT_ID", "CDX_PRODUCT_ID"))
                     if mol.HasProp(mark)), None)   # RDKit calls a reactant a reagent and a reagent an agent
        (roles[role] if role else others).append(smiles)
    # A binary file cannot be inspected here the way a .cdxml file is, so two things are not checked or read.
    notes.append(f"{path.name} is a binary ChemDraw file: text at the arrow is not read, and a label ChemDraw did not "
                 "recognise is read as a carbon. Save it as .cdxml to have both handled.")
    return _scheme(path.name, roles, others, notes=notes)


def _from_rxn(text: str, name: str) -> dict:
    try:
        with rdBase.BlockLogs():
            reaction = rdChemReactions.ReactionFromRxnBlock(text)
        groups = (reaction.GetReactants(), reaction.GetAgents(), reaction.GetProducts())
    except (RuntimeError, ValueError, AttributeError) as error:
        raise BridgeError(f"{name} could not be read as an RXN file ({error}). Save the scheme from ChemDraw as .cdxml "
                          "and add that file.") from error
    roles, notes = {role: [] for role in ROLES}, []
    for role, mols in zip(ROLES, groups):
        for mol in mols:
            try:
                roles[role].append(_smiles(mol))
            except ValueError as error:
                notes.append(f"The structure {_formula(Chem.Mol(mol))} in {name} was left out: {error}.")
    return _scheme(name, roles, notes=notes)


def _from_molblocks(text: str, name: str) -> dict:
    others, notes = [], []
    supplier = Chem.SDMolSupplier()
    with rdBase.BlockLogs():
        supplier.SetData(text)
        mols = list(supplier)   # one entry per record; None where RDKit could not parse it
    for number, mol in enumerate(mols, 1):
        try:
            others.append(_smiles(mol))
        except ValueError as error:
            notes.append(f"Structure {number} of {len(mols)} in {name} was left out: {error}.")
    if not others:
        raise BridgeError(f"{name} holds no structure this app can read. Add a ChemDraw scheme (.cdxml) or paste SMILES.")
    return _scheme(name, {}, others, notes=notes)


def _from_smiles(text: str, name: str) -> dict:
    """One structure (or reaction SMILES) per line; text after the SMILES on its line is that compound's name, as in
    a .smi file. A name after a reaction SMILES is not used."""
    roles, others, notes, names = {role: [] for role in ROLES}, [], [], {}
    for line in (line.strip() for line in text.splitlines() if line.strip()):
        line, _, label = line.partition(" ") if " " in line else line.partition("\t")
        parts = line.split(">") if line.count(">") == 2 else None   # reaction SMILES: reactants>reagents>products
        for role, group in zip(ROLES, parts) if parts else ((None, line),):
            for piece in filter(None, group.split(".") if parts else [group]):
                try:
                    with rdBase.BlockLogs():
                        smiles = _smiles(Chem.MolFromSmiles(piece))
                except ValueError:
                    notes.append(f"'{piece[:40]}' in {name} is not a structure this app can read as SMILES.")
                    continue
                (roles[role] if role else others).append(smiles)
                if not parts and label.strip():
                    names[smiles] = " ".join(label.split())
    if not others and not any(roles.values()):
        raise BridgeError(f"{name} holds no structure this app can read. Add a ChemDraw scheme (.cdxml), an RXN, MOL or "
                          "SDF file, or paste SMILES.")
    return {**_scheme(name, roles, others, notes=notes), "names": names}


def scheme_from_drawing(data: bytes, name: str = "The copied drawing") -> dict:
    """A scheme from binary ChemDraw data, as ChemDraw puts it on the clipboard; RDKit reads that format from a file."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="shift-happens-") as folder:
        copied = Path(folder) / "drawing.cdx"
        copied.write_bytes(data)
        scheme = _from_cdx(copied)
    return {**scheme, "source_name": name, "notes": [note.replace("drawing.cdx", name) for note in scheme["notes"]]}


def scheme_from_text(text: str, name: str = "The pasted text") -> dict:
    """A scheme from the text of a structure file or from pasted text, recognised by its content."""
    start = text.lstrip()[:400]
    if start.startswith("<") and ("<CDXML" in text[:4000] or "cdxml.dtd" in start):
        return _from_cdxml(text, name)
    if start.startswith("$RXN"):
        return _from_rxn(text, name)
    if "M  END" in text:
        return _from_molblocks(text, name)
    return _from_smiles(text, name)


def read_scheme(path: Path) -> dict:
    """The reaction scheme, or the structures, in a ChemDraw, RXN, MOL, SDF or SMILES file."""
    suffix = path.suffix.lower()
    if suffix in PICTURE_SUFFIXES:
        raise BridgeError(f"{path.name} is a picture or a document, and structures are not read from those. Open the "
                          "scheme in ChemDraw, save it as .cdxml and add that file.")
    if path.stat().st_size > SIZE_LIMIT_BYTES:
        raise BridgeError(f"{path.name} is larger than 64 MB. Save only the reaction scheme as .cdxml and add that file.")
    if suffix == ".cdx":
        return _from_cdx(path)
    return scheme_from_text(path.read_text(encoding="utf-8-sig", errors="replace"), path.name)
