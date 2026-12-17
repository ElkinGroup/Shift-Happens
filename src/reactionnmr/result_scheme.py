"""The result of an analysis as a reaction scheme: reactants, arrow, then every listed compound with what the spectra say.

``build`` chooses where each compound goes and writes its caption from the screen and the amounts; the report
page draws it (``ui/workbench/report_document``) and ``cdxml`` writes it for ChemDraw. The word and the reason of a compound are those of the compound list (``result_text.result``):
there is one vocabulary. Compounds that are found, tentative or cannot be told apart are drawn after the arrow, the
intended product always, whatever the spectra say of it, in the order of the compound list (found first, then by
ratio); the compounds that were not found or not
checked are kept in ``more`` and named under the drawing, so no listed compound leaves without notice.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from . import result_text

METHOD = "result-scheme-v2"
DRAWN = ("found", "tentative", "lcms", "apart")   # states drawn after the arrow; the others are listed under the drawing
# other origins read as they are stored, but for the mode stored under its earlier names (``detailed.ORIGINS``)
ORIGIN = {"scheme": "from the scheme", "drawn": "drawn by the chemist", "suggested by the Analysis": "suggested by the full analysis",
          "suggested by the detailed analysis": "suggested by the full analysis"}
SLOT, FIRST, PRODUCTS, CDX_TOP, BOND = 120., 60., 220., 95., 14.4   # CDXML layout in points; ACS 1996 bond length
PER_ROW, ROW = 4, 175.                                  # compounds after the arrow in one CDXML row; distance between rows


def ratio_text(row):
    """One compound's ratio in one tube: "0.33 (0.31–0.35)"; the range is left out when it is narrower than 0.01."""
    return f"{row['amount']:.2f}" + (f" ({row['low']:.2f}–{row['high']:.2f})" if row["high"] - row["low"] >= .01 else "")


def why_no_ratio(row, measured=None) -> str:
    """Why a compound drawn after the arrow has no ratio, in a few words after "no ratio: ". ``row`` is its result
    row of the comparison, ``measured`` its row of the amounts when it was among the compounds measured. A later
    timepoint's amounts are measured for the compounds the spectra speak for (``result_text.speaks_for``)."""
    if measured is not None:
        return "no ¹H signal of its own"
    if result_text.speaks_for(row):
        return "not measured in this timepoint"
    distinct = (row or {}).get("distinct")
    if distinct and distinct.get("status") != "not_found":
        return "no signal of its own is seen"
    call = ((row or {}).get("mixture_fit") or {}).get("call")
    if call == "undetermined" and not distinct:
        return "the ¹H fit cannot tell whether it is there"
    return "the spectra do not show it"


def reference_words(tube, names) -> str:
    """The compound whose ratio is 1 in ``tube``, named, and why when the chemist did not choose it:
    "Triphenylphosphine oxide (the largest compound)"."""
    chosen = (tube.get("reference") or {})
    identifier = tube["measured"].get("standard") or chosen.get("id")
    name = names.get(identifier)
    if not name:
        return "the largest compound"
    short = {"largest scheme compound": "scheme's largest"}   # as long as "largest compound" was: the line still fits
    return name if chosen.get("by") in (None, "", "chosen") else f"{name} (the {short.get(chosen['by'], chosen['by'])})"


def build(reaction, candidates, screen, amounts, origins=None, drawn=None):
    """What to draw: ``{"headline", "left", "right", "more", "conditions", "unexplained", "notes"}``.

    ``left`` holds the reactants and the listed reagents, ``right`` the compounds drawn after the arrow, ``more`` the listed compounds that
    were not found or not checked. Each compound is ``{"id", "name", "smiles", "state", "word", "reason", "amount",
    "low", "high", "ratio", "intended", "unreacted", "origin", "caption"}``; ``state`` is None before the spectra
    were compared, ``ratio`` says why when a drawn compound has none. ``origins`` maps compound ids to who proposed
    them. The amounts are those of the ranked tube; without saved amounts the captions carry the words alone.
    ``drawn``, when given, holds the ids of the compounds to draw after the arrow whatever their word (the ones
    the chemist ticked); the others go to ``more``.
    """
    from .tubes import _canonical

    rows = {row["candidate_id"]: row for row in (screen or {}).get("results", [])}
    names = {candidate["id"]: candidate.get("name") or candidate["id"] for candidate in candidates}
    tube = next((item for item in (amounts or {}).get("tubes", []) if not item["start"] and item.get("measured")), None)
    start = next((item for item in (amounts or {}).get("tubes", []) if item["start"] and item.get("measured")), None)
    measured = {row["id"]: row for row in (tube or {}).get("measured", {}).get("rows", [])}
    reactants = {_canonical(text) for text in reaction.get("reactants", [])}
    charged = reactants | {_canonical(text) for text in reaction.get("reagents", [])}   # a listed reagent is drawn before the arrow too
    products = {_canonical(text) for text in reaction.get("products", [])}
    left, right, more = [], [], []
    for candidate in candidates:
        if not candidate.get("included", True) or not candidate.get("smiles"):
            continue
        identifier, name, key = candidate["id"], names[candidate["id"]], _canonical(candidate["smiles"])
        origin = (origins or {}).get(identifier) or ""
        origin = ORIGIN.get(origin, origin)
        bare = name.removesuffix(" (unreacted)")   # the checklist names what is left of a reagent this way
        if key in charged:
            at_start = next((row for row in (start or {}).get("measured", {}).get("rows", []) if row["id"] == identifier), None)
            ratio = f"ratio {ratio_text(at_start)} at the start" if at_start and at_start.get("amount") is not None else ""
            left.append({"id": identifier, "name": bare, "smiles": candidate["smiles"], "ratio": ratio, "reactant": key in reactants,
                         "caption": [bare] + ([ratio] if ratio else [])})
        state, reason = result_text.result(rows.get(identifier), names, (screen or {}).get("fragments")) if screen else (None, "")
        if screen and rows.get(identifier) is None and candidate.get("known_word"):   # a medium's row: the knowns' word, as the bank says
            state, reason = candidate["known_word"]["state"], candidate["known_word"]["reason"]
        row = measured.get(identifier)
        has_amount = row is not None and row.get("amount") is not None
        entry = {"id": identifier, "name": name, "smiles": candidate["smiles"], "state": state,
                 "word": result_text.WORDS.get(state, ""), "reason": reason, "intended": key in products,
                 "unreacted": key in charged, "origin": origin, "amount": row["amount"] if has_amount else None,
                 "low": row["low"] if has_amount else None, "high": row["high"] if has_amount else None}
        after_arrow = identifier in drawn if drawn is not None else state is None or state in DRAWN or entry["intended"]
        if has_amount:
            entry["ratio"] = "ratio " + ratio_text(row)
        elif tube and state is not None and after_arrow:   # say why, so a missing ratio is not read as an oversight
            entry["ratio"] = "no ratio: " + why_no_ratio(rows.get(identifier), row)
        else:
            entry["ratio"] = ""
        entry["caption"] = [line for line in (bare + (" (unreacted)" if entry["unreacted"] else ""), entry["word"], entry["ratio"]) if line]
        (right if after_arrow else more).append(entry)

    def order(item):   # what was found first, the larger ratio first within one word
        return (result_text.ORDER.index(item["state"]) if item["state"] else 0, -(item["amount"] or 0.), item["name"])

    left.sort(key=lambda item: not item["reactant"])
    right.sort(key=order)
    more.sort(key=order)
    conditions = re.sub(r"\s*\bdegrees?\s*C\b", " °C", str(reaction.get("conditions") or ""))   # as typed in some schemes
    words = [part.strip() for part in re.split(r"[;,]", conditions) if part.strip()]
    half = (len(words) + 1) // 2
    unexplained = []
    for row in (tube or {}).get("unassigned", []):
        if row["unassigned_hydrogens"] >= .1:
            low, high = row["range_ppm"]
            unexplained.append(f"{low:g}–{high:g} ppm: {row['unassigned_hydrogens']:.1f} H of ¹H signal belongs to no listed compound "
                               "(counted in hydrogens of the compound whose ratio is 1).")
    notes = []
    if more:
        shown = ", ".join(f"{item['name']} ({item['word'].lower()})" for item in more[:12])
        notes.append(f"{len(more)} more listed compound{'' if len(more) == 1 else 's'} not drawn here: {shown}"
                     + (f" and {len(more) - 12} others." if len(more) > 12 else "."))
    if tube:
        notes.append(f"Ratios: ¹H integrals per hydrogen, with {reference_words(tube, names)} = 1"
                     + (", from a spectrum whose relaxation delay is not recorded." if not tube.get("quantitative") else
                        ". " + tube["quantitative"]["text"]) + " Ratios are not yields.")
    elif screen and (left or right):
        notes.append("No ratios: the amounts have not been measured for this list of compounds and spectra.")
    used = [state for state in result_text.ORDER if any(item["state"] == state for item in right + more)]
    if used:
        notes.append(" ".join(f"{result_text.WORDS[state]}: {result_text.MEANING[state]}." for state in used)
                     + " Structures are assigned from predicted shifts.")
    return {"method": METHOD, "left": left, "right": right, "more": more,
            "headline": result_text.headline([item["state"] for item in right + more if item["state"]]) if screen else "",
            "conditions": [", ".join(words[:half]), ", ".join(words[half:])], "unexplained": unexplained, "notes": notes}


def _mol(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from .adapters.structures import layout

    mol = Chem.MolFromSmiles(smiles)
    layout(mol)
    rdDepictor.StraightenDepiction(mol)
    return mol


CHEMICAL_BREAKS = frozenset("-,)]/")


def _wrap(text, width):
    """Wrap ``text`` to ``width`` characters, breaking at spaces and chemical punctuation (``-``, ``,``, ``)``, ``]``,
    ``/``) without ever splitting inside an unbroken word."""
    lines = []
    for part in text.splitlines():
        if not part.strip():
            lines.append("")
            continue
        current = ""
        for word in part.split():
            # Split a long hyphenated/bracketed chemical name only at chemical punctuation, never mid-word.
            pieces = re.findall(r"[^-,)\]/]+[-,)\]/]*|[-,)\]/]+", word) if len(word) > width else [word]
            for index, piece in enumerate(pieces):
                sep = " " if current and index == 0 else ""
                if current and len(current) + len(sep) + len(piece) > width:
                    lines.append(current)
                    current = piece
                else:
                    current += sep + piece
        if current:
            lines.append(current)
    return lines or [""]


def _fragment(mol, centre, offset):
    """RDKit's CDXML fragment for a molecule, scaled to ``BOND``, moved to ``centre``, ids shifted; and its lower edge."""
    from rdkit import Chem

    root = ET.fromstring(Chem.MolToCDXMLBlock(mol))
    piece = root.find(".//fragment")
    nodes = list(piece.iter("n"))
    points = [tuple(map(float, node.get("p").split())) for node in nodes]
    ends = {node.get("id"): point for node, point in zip(nodes, points)}
    bond = next(piece.iter("b"), None)
    scale = 1.
    if bond is not None:
        (x1, y1), (x2, y2) = ends[bond.get("B")], ends[bond.get("E")]
        scale = BOND / (((x1 - x2) ** 2 + (y1 - y2) ** 2) ** .5 or 1.)
    xs, ys = [x * scale for x, _ in points], [y * scale for _, y in points]
    move = (centre[0] - (min(xs) + max(xs)) / 2, centre[1] - (min(ys) + max(ys)) / 2)
    for element in piece.iter():
        for name in ("id", "B", "E"):
            if element.get(name):
                element.set(name, str(int(element.get(name)) + offset))
        if element.get("p"):
            x, y = map(float, element.get("p").split())
            element.set("p", f"{x * scale + move[0]:.2f} {y * scale + move[1]:.2f}")
        element.attrib.pop("BoundingBox", None)
    return root, piece, max(ys) + move[1]


def _cdx_caption(item, product):
    """The lines under a structure in the ChemDraw file. A reactant: its name and start ratio, as captioned. A
    compound after the arrow: its name, its word and its amount, each always said."""
    parts = ([item["caption"][0], item["word"] or "Not analyzed yet", item["ratio"] or "no ratio: amounts not measured"]
             if product else item["caption"])
    return [line for part in parts for line in _wrap(part, 24)]


def cdxml(scheme):
    """The reaction scheme as a ChemDraw CDXML document: the reactants, one arrow with the conditions, then the
    compounds after the arrow (the ones ticked), each captioned with its name, word and amount. Editable structures,
    captions as text; no title or notes.

    Every compound is drawn, ``PER_ROW`` to a row after the arrow. Structures are written by RDKit's CDXML writer; the
    document is read back with RDKit and must return the same structures, else ValueError, as when there is no
    compound at all.
    """
    from rdkit import Chem

    species = scheme["left"] + scheme["right"]
    count_left = len(scheme["left"])
    document = page = None
    font, counter, intended = "3", 90000, []

    def text(x, y, words):
        nonlocal counter
        counter += 1
        item = ET.SubElement(page, "t", id=str(counter), p=f"{x:.2f} {y:.2f}", Justification="Center", InterpretChemically="no")
        ET.SubElement(item, "s", font=font, size="9", face="0").text = words.replace("–", "-")   # the font table is ISO 8859-1, which has no en dash

    after = FIRST + max(count_left, 1) * SLOT + (PRODUCTS - FIRST - SLOT)   # x of the first compound after the arrow
    places = [(FIRST + index * SLOT, 0) if index < count_left else
              (after + ((index - count_left) % PER_ROW) * SLOT, (index - count_left) // PER_ROW) for index in range(len(species))]
    rows = max((row for _, row in places), default=0) + 1
    lowest = [CDX_TOP + ROW * row for row in range(rows)]
    for index, (item, (x, row)) in enumerate(zip(species, places)):
        mol = _mol(item["smiles"])
        root, piece, bottom = _fragment(mol, (x, CDX_TOP + ROW * row), 1000 * (index + 1))
        if document is None:
            document, page = root, root.find(".//page")
            for old in list(page):
                page.remove(old)
            if root.find("fonttable") is None:
                ET.SubElement(ET.SubElement(root, "fonttable"), "font", id=font, charset="iso-8859-1", name="Arial")
            else:
                font = root.find("fonttable")[0].get("id")
        page.append(piece)
        intended.append(Chem.MolToSmiles(mol))
        lowest[row] = max(lowest[row], bottom)
    if document is None:
        raise ValueError("There is no compound to draw yet.")
    captions = [_cdx_caption(item, index >= count_left) for index, item in enumerate(species)]
    for index, (item, (x, row)) in enumerate(zip(species, places)):
        if index not in (0, count_left) and (index < count_left or (index - count_left) % PER_ROW):
            text(x - SLOT / 2, CDX_TOP + ROW * row + 3, "+")
        text(x, lowest[row] + 18, "\n".join(captions[index]))
    tail = FIRST + (max(count_left, 1) - 1) * SLOT + 38
    head = tail + PRODUCTS - FIRST - 76
    counter += 1
    ET.SubElement(page, "arrow", id=str(counter), BoundingBox=f"{tail:.2f} {CDX_TOP - 2:.2f} {head:.2f} {CDX_TOP + 2:.2f}",
                  FillType="None", ArrowheadHead="Full", ArrowheadType="Solid", HeadSize="1000", ArrowheadCenterSize="875",
                  ArrowheadWidth="250", Head3D=f"{head:.2f} {CDX_TOP:.2f} 0", Tail3D=f"{tail:.2f} {CDX_TOP:.2f} 0")
    text((tail + head) / 2, CDX_TOP - 6, scheme["conditions"][0])
    text((tail + head) / 2, CDX_TOP + 13, scheme["conditions"][1])
    caption_lines = max(len(lines) for lines, (_, row) in zip(captions, places) if row == rows - 1)
    page.set("BoundingBox", f"0 0 {max(x for x, _ in places) + SLOT:.0f} {lowest[-1] + 40 + 11 * caption_lines:.0f}")
    for name, value in (("BondLength", str(BOND)), ("LineWidth", "0.6"), ("BoldWidth", "2"), ("HashSpacing", "2.5"),
                        ("MarginWidth", "1.6"), ("BondSpacing", "18"), ("LabelFont", font), ("LabelSize", "10"),
                        ("LabelFace", "96"), ("CaptionFont", font), ("CaptionSize", "10")):
        document.set(name, value)
    document.attrib.pop("BoundingBox", None)
    written = ('<?xml version="1.0" encoding="UTF-8" ?>\n<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
               + ET.tostring(document, encoding="unicode"))
    back = sorted(Chem.MolToSmiles(mol) for mol in Chem.MolsFromCDXML(written) if mol is not None)
    if back != sorted(intended):
        raise ValueError("The ChemDraw file did not read back as the structures drawn; it was not written.")
    return written
