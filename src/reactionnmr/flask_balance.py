"""The balance of a reaction timepoint (data-first flow, step 4): hydrogens per region of its 1H spectrum, and material
per input (each substrate, reagent, catalyst and solvent), each closing within its error or a named shortfall.

The aim: find the mass balance and hunt down anything that is missing. The record
(``KIND``, one per timepoint, ``read``) is made by Analyze from records it already keeps: the reaction record and its
conditions text, the tube's amounts (``tubes.current``) and the comparison's words. It measures nothing again, so it
costs well under a second.

- Inputs (``inputs``): the scheme's starting materials and reagents, and each part of the conditions that names an
  amount ("20% 4-ClC6H4SH", "5 mol% TBADT", "mesitylene (0.05 mmol) internal standard") or solvents ("MeCN:H2O 9:1"). A name
  is matched to a drawn structure of the scheme (its own name, or the same heteroatoms: "4-ClC6H4SH" to the drawn
  4-chlorothiophenol), then to the app's name and solvent tables; a name matched to nothing stays an input without a
  structure ("no structure").
- What an input became: every listed compound in the flask that holds most of its heavy atoms in one piece
  (``tubes._holds``), counted as many times as it holds them (a disulfide holds two thiols), the input itself included.
- Without the standard's amount only ratios exist: an input is then compared with the limiting substrate's total, in
  equivalents ("4-chlorothiophenol: 0.06 equiv found of 0.10 charged"), and no yield is stated.
- Hydrogens per region: the hydrogens the measured compounds account for there (amount x the hydrogens of their
  signals in the region) against the hydrogens the spectrum holds there (``amounts.unassigned``); needs no standard.
"""
from __future__ import annotations

import math
import re

import numpy as np

KIND = "flask-balance"
METHOD = "flask-balance-v3"   # v2: diastereomer families and look-alike sets counted once (isomers); set-aside lines by what they measured
#                               v3: an input seen without an amount is SEEN, not "not found"; Claude's words lead (claude_states)
TOLERANCE = .15      # a balance closes within this share of what is expected, beyond its error (tubes.BALANCE_SHORT)
INTEGRATION = .10    # the error of an integrated amount beyond the range its signals give
MEDIUM_HOLDS = 3.    # a region whose set-aside hydrogens are this many times the claimed ones is the medium's: not read
#                      (every DMA vial's aliphatic region read 100-200 H "over", from the medium's feet, satellites and water)
CATALYST = .05       # an input charged at this many equivalents or fewer is a catalyst
COUNTED = ("found", "tentative", "apart", "lcms")   # words whose compounds count toward a balance (composition.IN_FLASK)
SEEN = "seen, no amount"   # an input's status when its own structure reads Found or Likely but no amount could be measured
SEEN_WORDS = ("found", "tentative")   # the words that make an input seen: the Overview table's Found and Likely
AMOUNT = re.compile(r"(?P<value>\d*\.?\d+)\s*(?P<unit>mol\s*%|%|equiv\.?|eq\.?|mmol)", re.I)
ABBREVIATIONS = ("Ph", "Me", "Et", "Pr", "Bu", "Bn", "Bz", "Ac", "Ts", "Ms", "Tf", "Py", "Ar", "Cy")   # carbon groups, no heteroatom
ELEMENTS = {"H", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K", "Ca", "Cu", "Zn", "Br", "Ag", "Sn",
            "I", "Ir", "Pt", "Pd", "Ni", "Co", "Fe", "Mn", "Cr", "Ti", "Li", "Cs", "Ru", "Rh", "Au", "W", "Se"}


def _canonical(smiles):
    from .tubes import _canonical as canonical
    return canonical(smiles)


def _heteroatoms_of_smiles(smiles) -> frozenset:
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    return frozenset() if molecule is None else frozenset(atom.GetSymbol() for atom in molecule.GetAtoms()) - {"C", "H"}


def _heteroatoms_of_name(name) -> frozenset | None:
    """The heteroatoms a condensed name spells ("4-ClC6H4SH": Cl and S), or None when it is not one (a word, "TBADT")."""
    text = re.sub(r"^[\d,\-\s]+", "", name.strip())
    for abbreviation in ABBREVIATIONS:
        text = text.replace(abbreviation, "")
    parts = re.findall(r"[A-Z][a-z]?|\d+|[a-z]+|\(|\)", text)
    if not parts or any(part[0].islower() for part in parts if part not in "()"):
        return None
    symbols = [part for part in parts if part[0].isupper()]
    if any(symbol not in ELEMENTS for symbol in symbols):
        return None
    return frozenset(symbols) - {"C", "H"}


def _structure(name, drawn) -> str | None:
    """The SMILES a name in the conditions stands for: a drawn structure of the scheme with that name or with exactly the
    heteroatoms the name spells (one such structure only), else the app's solvent and name tables; None otherwise."""
    from .common_impurities import _names
    from .processing import normalize_solvent
    key = name.strip().lower()
    named = [smiles for smiles, title in drawn.items() if title and title.strip().lower() == key]
    if len(named) == 1:
        return named[0]
    spelled = _heteroatoms_of_name(name)
    if spelled:
        same = [smiles for smiles in drawn if _heteroatoms_of_smiles(smiles) == spelled]
        if len(same) == 1:
            return same[0]
    solvent = normalize_solvent(name)
    table = {title: smiles for smiles, title in _names().items()}
    if solvent in table or key in table:
        return table.get(solvent) or table.get(key)
    try:
        from .ui.workbench.name_search import search
    except Exception:   # the name table cannot be read here: the name stays without a structure
        return None
    hits = [hit for hit in search(name, 3) if hit.get("matched", "").strip().lower() == key and hit.get("smiles")]
    return hits[0]["smiles"] if len(hits) == 1 else None


def inputs(store) -> list[dict]:
    """What went into the flask: ``[{"key", "name", "smiles", "role", "charged": {"amount", "unit", "text"} | None}]``,
    ``role`` "substrate", "reagent", "catalyst", "solvent" or "standard"; ``unit`` "mmol", "equiv" or "parts"."""
    from .batch import loading_mmol
    from .knowns import tube_knowns
    from .reaction_candidates import table_name
    reaction = (store.list("reaction") or [{}])[-1]
    conditions = reaction.get("conditions") or ""
    candidates = [item for item in store.list("candidate") if item.get("smiles")]
    names = {_canonical(item["smiles"]): item.get("name") for item in candidates}
    scheme = {_canonical(text) for field in ("reactants", "reagents", "products") for text in reaction.get(field) or []}
    drawn = {_canonical(item["smiles"]): item.get("name") for item in candidates   # drawn in the scheme, with no role
             if reaction.get("source") and item.get("source") == reaction.get("source") and _canonical(item["smiles"]) not in scheme}
    found, order = {}, []

    def add(smiles, name, role, charged=None):
        key = _canonical(smiles) if smiles else f"name:{name.strip().lower()}"
        entry = found.get(key)
        if entry is None:
            entry = found[key] = {"key": key, "name": name or names.get(key) or table_name(smiles or ""), "smiles": key if smiles else None,
                                  "role": role, "charged": charged}
            order.append(key)
        else:
            entry["charged"] = entry["charged"] or charged
            if role in ("standard", "catalyst") or entry["role"] == "reagent" and role == "solvent":
                entry["role"] = role
        return entry

    loading = loading_mmol(conditions)
    equivalents = bool(AMOUNT.search(conditions))
    for text in reaction.get("reactants") or []:
        add(text, names.get(_canonical(text)), "substrate",
            {"amount": loading, "unit": "mmol", "text": f"{loading:g} mmol, as the conditions give it"} if loading else
            {"amount": 1., "unit": "equiv", "text": "1 equiv: the equivalents in the conditions are given against it"} if equivalents else None)
    for text in reaction.get("reagents") or []:
        add(text, names.get(_canonical(text)), "reagent")
    for text in reaction.get("solvents") or []:
        add(text, names.get(_canonical(text)), "solvent")
    for part in (piece.strip() for piece in re.split(r";|,\s", conditions) if piece.strip()):
        amount = AMOUNT.search(part)
        if "standard" in part.lower():
            name = AMOUNT.sub("", re.sub(r"internal|standard", "", part, flags=re.I)).strip(" ,:()")
            smiles = _structure(name, drawn) if name else None
            unit = amount.group("unit").lower().replace(" ", "") if amount else ""
            value = float(amount.group("value")) if amount else None
            add(smiles, name or part, "standard",
                {"amount": value, "unit": "mmol", "text": part} if unit == "mmol" else
                {"amount": value / 100 if "%" in unit else value, "unit": "equiv", "text": part} if amount else None)
        elif amount:
            name = (part[:amount.start()] + part[amount.end():]).strip(" ,:()")
            unit = amount.group("unit").lower().replace(" ", "")
            value = float(amount.group("value"))
            if unit in ("%", "mol%"):
                value, unit = value / 100, "equiv"
            elif unit.startswith("eq"):
                unit = "equiv"
            if not name or re.match(r"(of\s+)?(each|every|the)?\s*substrates?\b", name, re.I):   # the loading ("of each substrate")
                continue
            smiles = _structure(name, drawn)
            role = "catalyst" if unit == "equiv" and value <= CATALYST else "reagent"
            add(smiles, name, role, {"amount": value, "unit": unit, "text": part})
        else:   # solvents, alone or as a mixture with a ratio ("MeCN:H2O 9:1")
            for word, smiles, share in solvent_part(part, drawn):
                add(smiles, word, "solvent", {"amount": share, "unit": "parts", "text": part} if share is not None else None)
    for key in tube_knowns(store)["standards"]:
        add(key, names.get(key), "standard")
    for unread in reaction.get("unread") or []:   # drawn, but no structure RDKit can take (decatungstate as drawn)
        name = str(unread.get("name") or unread.get("formula") or "").strip()
        if not name:
            continue
        role = {"reactants": "substrate", "reagents": "reagent", "solvents": "solvent"}.get(unread.get("role"), "reagent")
        entry = found.get(f"name:{name.lower()}") or add(None, name, role)
        entry.update(formula=unread.get("formula"), unread=unread.get("why"))
    return [found[key] for key in order]


VOLUME = re.compile(r"\d*\.?\d+\s*(?:mL|ml|µL|uL|L)\b")
DEUTERATED = re.compile(r"(^|[^a-z])(cd\d?|d\d|d2o)|-d\d+$", re.I)   # an NMR solvent (CDCl3, DMSO-d6, D2O), never a reaction solvent


def solvent_part(part, drawn=None) -> list[tuple[str, str, float | None]]:
    """The solvents one part of the conditions names: ``[(word, SMILES, share or None)]``, all or nothing. Every word of
    the part (split on ":", "/" and "+"; a volume and a trailing ratio set aside) must be a solvent of the app's table;
    a part with any other word ("rt", "30 min", "427 nm lamp"), with "NMR" or with a deuterated name gives []."""
    if "nmr" in part.lower() or AMOUNT.search(part):
        return []
    text = VOLUME.sub("", part).strip(" ,")
    ratio = re.search(r"(\d+(?:\.\d+)?(?:\s*:\s*\d+(?:\.\d+)?)+)\s*$", text)
    words = [word for word in re.split(r"\s*[:/+]\s*", (text[:ratio.start()] if ratio else text).strip()) if word]
    shares = [float(value) for value in re.split(r"\s*:\s*", ratio.group(1))] if ratio else []
    found = []
    for word in words:
        smiles = None if DEUTERATED.search(word) else _structure(word, drawn or {})
        if not smiles or not _solvent(smiles):
            return []
        found.append(smiles)
    return [(word, smiles, shares[index] if len(shares) == len(words) else None) for index, (word, smiles) in enumerate(zip(words, found))]


def fill_solvents(store) -> list[str]:
    """Write the reaction solvents the conditions text names into the reaction record (``solvents``), where the medium,
    the solvent rows and the balance read them, once: only when the record has none and none were written before
    (``solvents_from``). A drawn or typed solvent is never overwritten. Returns the SMILES written."""
    reactions = store.list("reaction")
    if not reactions:
        return []
    reaction = reactions[-1]
    if reaction.get("solvents") or reaction.get("solvents_from"):
        return []
    parts = [piece.strip() for piece in re.split(r";|,\s", reaction.get("conditions") or "") if piece.strip()]
    named = [(part, solvent_part(part)) for part in parts]
    written = list(dict.fromkeys(smiles for _, found in named for _, smiles, _ in found))
    if written:   # as a solvent given its role in the workbench (``Session.set_role``): among the reagents too, and named
        from .common_impurities import name_of
        reagents = list(reaction.get("reagents") or []) + [smiles for smiles in written if smiles not in (reaction.get("reagents") or [])]
        with store.transaction():
            store.put("reaction", dict(reaction, solvents=written, reagents=reagents, reaction_solvent=name_of(written[0]) or written[0],
                                       solvents_from="; ".join(part for part, found in named if found)))
    return written


def _solvent(smiles) -> bool:
    from .common_impurities import solvent_name
    return solvent_name(smiles) is not None


def _copies(part, whole) -> int:
    """How many times a compound holds an input's common piece (maximum common substructure, whole rings), at least 1."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    first, second = Chem.MolFromSmiles(part or ""), Chem.MolFromSmiles(whole or "")
    if first is None or second is None:
        return 1
    common = rdFMCS.FindMCS([first, second], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
    pattern = Chem.MolFromSmarts(common.smartsString) if common.numAtoms else None
    taken, copies = set(), 0
    for match in second.GetSubstructMatches(pattern, uniquify=True) if pattern else ():
        if not taken & set(match):
            taken |= set(match)
            copies += 1
    return max(copies, 1)


def _keeps_a_heteroatom(part, whole) -> bool:
    """Whether the piece an input shares with a compound holds one of the input's heteroatoms, for an input that has
    any (an input of carbon and hydrogen alone keeps the common-piece test only). A thiol and nitrobenzene share only
    their benzene ring, and nitrobenzene is no product of the thiol; a disulfide holds the thiol's S and Cl, a
    positional isomer the ketone's O. Known limit: a product that loses every heteroatom of its input (a biaryl from a
    boronic acid) is not counted toward it."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    first, second = Chem.MolFromSmiles(part or ""), Chem.MolFromSmiles(whole or "")
    if first is None or second is None:
        return False
    if all(atom.GetSymbol() in ("C", "H") for atom in first.GetAtoms()):
        return True
    common = rdFMCS.FindMCS([first, second], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
    pattern = Chem.MolFromSmarts(common.smartsString) if common.numAtoms else None
    match = first.GetSubstructMatch(pattern) if pattern else ()
    return any(first.GetAtomWithIdx(index).GetSymbol() not in ("C", "H") for index in match)


def _holds_input(part, whole, entries) -> bool:
    """Whether a compound is made from an input, by the test ``_counted`` uses (against the other substrates)."""
    from .tubes import _holds
    others = [entry["smiles"] for entry in entries if entry["role"] == "substrate" and entry["smiles"] and entry["smiles"] != part]
    return bool(whole) and _holds(part, whole, others) and _keeps_a_heteroatom(part, whole)


def _counted(entry, compounds, others) -> list[dict]:
    """The flask's compounds an input became (itself included), each with how many units of the input it holds."""
    from .tubes import _holds
    if not entry["smiles"]:
        return []
    found = []
    for compound in compounds:
        if compound["smiles"] == entry["smiles"]:
            copies = 1
        elif (entry["role"] in ("solvent", "standard") or compound.get("lookup") or not _holds(entry["smiles"], compound["smiles"], others)
              or not _keeps_a_heteroatom(entry["smiles"], compound["smiles"])):
            continue
        else:
            copies = _copies(entry["smiles"], compound["smiles"])
        found.append(dict(compound, copies=copies))
    return found


def _status(found, expected, error) -> str:
    if expected is None:
        return "no charge"
    if found is None or found <= 0:
        return "not found"
    if found < expected * (1 - TOLERANCE) - error:
        return "short"
    if found > expected * (1 + TOLERANCE) + error:
        return "over"
    return "closes"


def _hydrogen(tube, compounds, unit_name, aside=(), integrate=None, unmeasured=()) -> list[dict]:
    """Hydrogens per region: those the reaction's measured compounds account for (amount x the hydrogens of their
    signals there, located or predicted) against those the spectrum holds there. ``aside``: the ids of the compounds
    left out on both sides (the medium, the internal standard, knowns such as water and the residual NMR solvent):
    their integrated areas come off the spectrum's total and they claim nothing (water's lines, each read as one
    hydrogen, claimed a thousand hydrogens in one crude). ``integrate(low, high)``: the spectrum's area over a stretch,
    for the set-aside compounds' windows (merged, so a stretch counts once); without it nothing comes off.
    ``unmeasured``: [(name, [ppm of its claimed multiplets])] of compounds that cannot be told apart and have no amount:
    a region left over where they hold signals says so, rather than leaving the hydrogens simply unaccounted for."""
    from .tubes import REGIONS
    measured = tube.get("measured") or {}
    totals = {tuple(row["range_ppm"]): row["total_hydrogens"] for row in tube.get("unassigned") or []}
    excluded = tube.get("excluded") or []   # windows the totals leave out (the residual NMR solvent's): nothing to set aside there
    unit_area = measured.get("unit_area") or 0.
    words = {compound["id"]: compound for compound in compounds}

    def place(signal):
        return signal.get("observed_ppm") if signal.get("observed_ppm") is not None else float(np.mean(signal.get("predicted_ppm") or [math.nan]))
    lines = []
    for low, high in REGIONS:
        total = totals.get((low, high))
        claimed, least, most, who, stretches = 0., 0., 0., [], []
        for row in measured.get("rows", []) + (measured.get("isomers") or []):
            if row["id"] in aside or row.get("medium"):
                signals = [signal for signal in row.get("signals", []) if signal.get("range_ppm") and low <= place(signal) < high
                           and not any(start <= place(signal) <= end for start, end in excluded)]   # already out of the total
                used = [signal for signal in signals if signal.get("used")] or signals
                stretches += [(sorted(signal["range_ppm"]), (row.get("amount") or 0.) * (1. if row.get("basis") == "hydrogens" else signal.get("hydrogens") or 0.)
                               if signal in used else 0.) for signal in signals]
                continue
            if row.get("amount") is None or row["id"] not in words:
                continue
            here = sum(signal.get("hydrogens") or 0. for signal in row.get("signals", []) if low <= place(signal) < high)
            if here:
                claimed += row["amount"] * here
                least += (row.get("low") if row.get("low") is not None else row["amount"]) * here
                most += (row.get("high") if row.get("high") is not None else row["amount"]) * here
                who.append({"id": row["id"], "name": words[row["id"]]["name"], "hydrogens": row["amount"] * here})
        label = "aromatic and alkene" if low >= 6 else "aliphatic"
        if total is None:
            lines.append({"experiment_id": tube.get("experiment_id"), "region": [low, high], "label": label, "measured": None,
                          "claimed": claimed, "low": least, "high": most, "ratio": None, "status": "no unit", "compounds": who,
                          "sentence": f"Hydrogens {low:g}-{high:g} ppm: the spectrum has no unit to count them in."})
            continue
        merged = []   # [start, end, hydrogens the set-aside rows measured there]
        for (start, end), hydrogens in sorted(stretches):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2] += hydrogens
            else:
                merged.append([start, end, hydrogens])
        # a stretch's integral, or what its rows measured where that is more: a broad line (water at 1.62 ppm, read as
        # 72 H on its fitted line) spills far past its window, and its integral there set aside 2.5 H of it
        removed = sum(max(integrate(start, end) / unit_area if integrate and unit_area else 0., hydrogens) for start, end, hydrogens in merged)
        total = max(total - removed, 0.)
        error = (most - least) / 2 + INTEGRATION * max(claimed, total)
        status = "closes" if abs(total - claimed) <= TOLERANCE * max(claimed, total) + error else "over" if total > claimed else "short"
        if status != "closes" and removed >= MEDIUM_HOLDS * max(claimed, 1.):   # the medium's feet, satellites and water outweigh it
            status = "medium"
        ratio = total / claimed if claimed > 0 else None
        sentence = (f"Hydrogens {low:g}-{high:g} ppm ({label}): {total:.2f} in the spectrum besides the medium, the standard and "
                    f"knowns, {claimed:.2f} accounted for by the reaction's compounds (per hydrogen of {unit_name})")
        sentence += {"closes": ": closes.", "short": f": the compounds need {claimed - total:.2f} more than the spectrum holds, so an amount reads high.",
                     "over": f": {total - claimed:.2f} not accounted for, from compounds not listed or not measured." if not (
                         here_apart := [name for name, places in unmeasured if any(low <= ppm < high for ppm in places)]) else
                         f": {total - claimed:.2f} not accounted for; {len(here_apart)} compounds that cannot be told apart "
                         f"({', '.join(here_apart)}) hold signals here and have no amount.",
                     "medium": f": the medium, the standard and knowns hold {removed:.0f} here, and what is left over their lines' feet, "
                               "satellites and water cannot be read to this precision."}[status]
        lines.append({"experiment_id": tube.get("experiment_id"), "region": [low, high], "label": label, "measured": total,
                      "claimed": claimed, "low": least, "high": most, "ratio": ratio, "status": status, "compounds": who,
                      "set_aside": removed, "sentence": sentence})
    return lines


def _molecules(row, candidates, field="amount") -> float | None:
    """A row's amount in molecules per unit: as measured, except a background row read in hydrogens (``basis``
    "hydrogens", ``tubes._background_rows``: every line counted as one hydrogen, water's two and acetonitrile's three
    summed), which is divided by the molecule's hydrogens; None for one with no formula (grease)."""
    value = row.get(field) if row.get(field) is not None else row.get("amount")
    if value is None or row.get("basis") != "hydrogens":
        return value
    from rdkit import Chem
    molecule = Chem.MolFromSmiles((candidates.get(row["id"]) or {}).get("smiles") or "")
    hydrogens = sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms()) if molecule is not None else 0
    return value / hydrogens if hydrogens else None


def _claims_record(store, timepoint_id) -> dict | None:
    """The claims record (``claims.claims``, the data-first flow's step 3), or None when it or its code is absent."""
    try:
        from . import claims
    except ImportError:
        return None
    return claims.claims(store, timepoint_id)


def _claiming(store, timepoint_id) -> set | None:
    """The compounds the claims record has claiming signals, or None without it (the words decide then)."""
    record = _claims_record(store, timepoint_id)
    if not record:
        return None
    return {compound["candidate_id"] for compound in record.get("compounds", []) if compound.get("basis") not in (None, "none")}


def settle(entries, compounds, unit, seen=frozenset()) -> list[dict]:
    """Each input (``inputs``) with what it became among ``compounds`` (``[{"id", "name", "smiles", "word", "amount",
    "low", "high", "medium"}]``, amounts per unit compound) and its balance: ``counted``, ``found``, ``expected``,
    ``shortfall``, ``error``, ``basis``, ``status`` and ``sentence``. ``unit``: ``{"name", "mmol", "equiv"}``; with its mmol
    the balances are in mmol; with its equivalents (the standard charged at 0.5 equiv of the limiting substrate) they are
    in equivalents charged; else an input charged in equivalents is counted against the limiting substrate's total.
    ``seen``: the canonical SMILES of compounds the comparison reads Found or Likely without an amount. An input among
    them with nothing counted is ``SEEN``: "none found" beside its own card's "Found" said it was absent."""
    unit_mmol, unit_equiv = unit.get("mmol"), unit.get("equiv")
    # an input's own atoms are those no other substrate holds (as the scheme check): a small reagent's one-carbon common
    # piece matched every carbon of styrene and left it no atoms of its own, so phenylboronic acid counted as its product
    held = [entry["smiles"] for entry in entries if entry["role"] == "substrate" and entry["smiles"]]
    for entry in entries:
        entry["counted"] = [{key: item[key] for key in ("id", "name", "word", "amount", "low", "high", "copies")}
                            for item in _counted(entry, [c for c in compounds if not c.get("medium") or entry["role"] == "solvent"],
                                                 [other for other in held if other != entry["smiles"]])]
        entry["found"] = sum(item["amount"] * item["copies"] for item in entry["counted"]) if entry["counted"] else None
        entry["error"] = sum(((item["high"] if item["high"] is not None else item["amount"]) - (item["low"] if item["low"] is not None else item["amount"])) / 2
                             * item["copies"] for item in entry["counted"]) + INTEGRATION * (entry["found"] or 0.)
    limiting = next((entry for entry in entries if entry["role"] == "substrate" and entry["found"]), None)
    absolute = unit_mmol is not None
    for entry in entries:
        charged, found = entry["charged"], entry["found"]
        if absolute and charged and charged["unit"] == "mmol":
            basis, expected, scale = "mmol", charged["amount"], unit_mmol
        elif absolute and charged and charged["unit"] == "equiv" and limiting and (limiting["charged"] or {}).get("unit") == "mmol":
            basis, expected, scale = "mmol", charged["amount"] * limiting["charged"]["amount"], unit_mmol
        elif unit_equiv and charged and charged["unit"] == "equiv":   # the standard charged in equivalents: yields in equivalents
            basis, expected, scale = "equiv charged", charged["amount"], unit_equiv
        elif charged and charged["unit"] == "equiv" and limiting and entry is not limiting:
            basis, expected, scale = f"equiv of {limiting['name']}", charged["amount"], 1 / limiting["found"]
        else:
            basis, expected, scale = "per unit", None, 1.
        entry.update(basis=basis, expected=expected,
                     found=found * scale if found is not None else None, error=entry["error"] * scale,
                     shortfall=(expected - found * scale) if expected is not None and found is not None else expected)
        entry["status"] = "no structure" if not entry["smiles"] else _status(entry["found"], expected, entry["error"])
        if entry["found"] is None and entry["smiles"] in seen and entry["status"] in ("not found", "no charge"):
            entry["status"] = SEEN
        entry["sentence"] = _sentence(entry, unit, limiting)
        if entry["role"] == "standard":   # the unit, not a balance
            entry.update(status="unit", found=None, expected=None, shortfall=None,
                         sentence=f"{entry['name']}: the internal standard" + (f", {entry['charged']['text']}" if entry["charged"] else ", its amount not given"))
    return entries


def compute(store, timepoint_id) -> dict | None:
    """The timepoint's balance, saved as a ``KIND`` record (``read``); None when its tube has no amounts."""
    from . import tubes
    from .batch import standard_mmol
    from .models import input_hash, timestamp
    from .result_text import result as result_of
    from .screening_workflow import saved_screen
    record = tubes.current(store) or {}
    tube = next((item for item in record.get("tubes", []) if item["sample_id"] == timepoint_id and item.get("measured")), None)
    if tube is None:
        return None
    measured = tube["measured"]
    screen = saved_screen(store, timepoint_id) or {}
    candidates = {item["id"]: item for item in store.list("candidate")}
    names = {key: item.get("name") or item.get("smiles") or key for key, item in candidates.items()}
    words = {}
    for row in screen.get("results", []):
        try:
            words[row["candidate_id"]] = result_of(row, names, screen.get("fragments"))[0]
        except Exception:   # a row the wording cannot read counts as not in the flask
            continue
    if timepoint_id == (store.list("analysis") or [{}])[-1].get("sample_id"):   # the timepoint Claude was asked about, as the cards
        words.update({key: state for key, state in claude_states(store).items() if key in words})
    standard = measured.get("standard")
    from .knowns import tube_knowns   # the unit is an internal standard (no input's product) or a compound of the reaction
    internal = (tube.get("reference") or {}).get("by") == "internal standard" or _canonical(
        (candidates.get(standard) or {}).get("smiles")) in tube_knowns(store)["standards"]
    covered = {key for row in measured.get("isomers") or [] for key in row["covers"]}
    compounds = [{"id": row["id"], "name": names.get(row["id"], row["id"]), "smiles": _canonical((candidates.get(row["id"]) or {}).get("smiles")),
                  "word": words.get(row["id"]), "amount": _molecules(row, candidates), "low": _molecules(row, candidates, "low"),
                  "high": _molecules(row, candidates, "high"), "medium": bool(row.get("medium") or row.get("basis")),
                  "lookup": str((candidates.get(row["id"]) or {}).get("source") or "").startswith("lookup")}
                 for row in measured["rows"] if row["amount"] is not None and not (row["id"] == standard and internal)
                 and (words.get(row["id"]) in COUNTED or row.get("medium") or row.get("basis") or row["id"] == standard)
                 and _molecules(row, candidates) is not None and row["id"] not in covered]
    # a diastereomer family or a look-alike set of them counts once, on its own row (isomers.rows), its members never
    compounds += [{"id": row["id"], "name": row["name"], "smiles": _canonical(row.get("smiles")), "amount": row["amount"],
                   "low": row["low"], "high": row["high"], "medium": False, "lookup": False,
                   "word": next((words[key] for key in row["covers"] if words.get(key) in COUNTED), None)}
                  for row in measured.get("isomers") or [] if any(words.get(key) in COUNTED for key in row["covers"])]
    conditions = ((store.list("reaction") or [{}])[-1]).get("conditions") or ""
    stated = tube.get("stated") or {}
    unit_mmol = standard_mmol(conditions) if internal else None
    unit_text = "as the conditions give it" if unit_mmol else ""
    if unit_mmol is None and stated.get("standard_mmol"):
        unit_mmol, unit_text = stated["standard_mmol"], stated.get("basis") or "as the solvent ratio gives it"
    unit = {"id": standard, "name": names.get(standard, standard), "by": (tube.get("reference") or {}).get("by"),
            "mmol": unit_mmol, "mmol_text": unit_text, "equiv": None}
    entries = inputs(store)
    given = next((entry["charged"] for entry in entries if entry["role"] == "standard" and internal and entry["charged"]
                  and entry["smiles"] == _canonical((candidates.get(standard) or {}).get("smiles"))), None)
    if given and given["unit"] == "equiv" and unit_mmol is None:
        unit["equiv"] = given["amount"]
    seen = {_canonical(candidates[key]["smiles"]) for key, word in words.items()
            if word in SEEN_WORDS and (candidates.get(key) or {}).get("smiles")}
    entries = settle(entries, compounds, unit, seen)
    absolute = unit_mmol is not None or unit["equiv"] is not None
    # look-alike compounds without an amount that an input became: its total lacks them, and what is counted against it reads high
    measured_ids = {row["id"] for row in measured["rows"] if row.get("amount") is not None} | covered
    unread = [key for key, word in words.items() if word == "apart" and key not in measured_ids]
    for entry in entries:
        lacking = [names.get(key, key) for key in unread if entry["smiles"] and entry["role"] == "substrate"
                   and (_canonical((candidates.get(key) or {}).get("smiles")) == entry["smiles"]
                        or _holds_input(entry["smiles"], _canonical((candidates.get(key) or {}).get("smiles")), entries))]
        if lacking:
            entry["lacking"] = lacking
            entry["sentence"] += (f" Its total lacks {len(lacking)} compounds that cannot be told apart and have no amount "
                                  f"({', '.join(lacking)}), so it is low and what is counted against it reads high.")
            for other in entries:
                if other is not entry and other["basis"] == f"equiv of {entry['name']}":
                    other["against_lacking"] = len(lacking)
                    other["sentence"] += f" (Against {entry['name']}'s total, which lacks {len(lacking)} look-alike compounds: this reads high.)"
    sentences = [entry["sentence"] for entry in entries]
    if not absolute:
        sentences.append(f"No amount of {unit['name']} is given (a yield needs the internal standard and its amount: the scheme's optional line), so the balances are ratios (per {unit['name']} or in equivalents "
                         "of the limiting substrate) and no yield is stated.")
    aside = {row["id"] for row in measured["rows"] if row["id"] == standard and internal
             or str((candidates.get(row["id"]) or {}).get("source") or "").lower().startswith("knowns")}
    from .amounts import baseline, integral
    experiment = next(iter(store.list("experiment", id=tube.get("experiment_id"))), None)
    integrate = None
    if experiment:   # the set-aside compounds' windows are read off the timepoint's own 1H spectrum
        x, flat, _ = baseline(store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"]))

        def integrate(low, high):
            return integral(x, flat, low, high)
    isomer_ids = {row["id"] for row in measured.get("isomers") or []}   # a family's own row claims what its members claim
    claiming = _claiming(store, timepoint_id)   # with the claims record, the compounds claiming signals count; else the words
    unmeasured = [(names.get(entry["candidate_id"], entry["candidate_id"]), [item["ppm"] for item in entry.get("items", [])])
                  for entry in (_claims_record(store, timepoint_id) or {}).get("compounds", [])
                  if words.get(entry["candidate_id"]) == "apart" and entry["candidate_id"] not in measured_ids and entry.get("items")]
    hydrogen = _hydrogen(tube, [compound for compound in compounds if not compound["medium"] and (claiming is None or compound["id"] in claiming or compound["id"] in isomer_ids)],
                         unit["name"], aside, integrate, unmeasured)
    sentences += [line["sentence"] for line in hydrogen]
    claude = claude_mark(store)
    balance = {"id": f"{KIND}-{timepoint_id}", "timepoint_id": timepoint_id, "method": METHOD, "claude": claude,
               "input_hash": input_hash({"amounts": record.get("id"), "screen": screen.get("id"), "method": METHOD, "claude": claude,
                                         "reaction": (store.list("reaction") or [{}])[-1].get("id")}),
               "unit": unit, "absolute": absolute, "hydrogen": hydrogen, "inputs": entries, "sentences": sentences,
               "created_at": timestamp()}
    with store.transaction():
        store.put(KIND, balance)
    return balance


def _sentence(entry, unit, limiting) -> str:
    """One input's balance in words."""
    name, status = entry["name"], entry["status"]
    if status == "no structure":
        drawn = f" (drawn as {entry['formula']}, but {entry['unread']})" if entry.get("formula") and entry.get("unread") else ""
        charged = f", {entry['charged']['text']}" if entry.get("charged") else ""
        return f"{name}{charged}: no structure is known for it{drawn}, so it is not followed."
    if status == SEEN:
        charged = "" if entry["expected"] is None else (
            f" against {entry['expected']:.3g} mmol" if entry["basis"] == "mmol" else f" against {entry['expected']:.2g} equiv")
        return f"{name}: seen in the spectra, but its amount could not be measured, so its balance{charged} charged is open." \
            if charged else f"{name}: seen in the spectra, but its amount could not be measured."
    held = ", ".join(f"{item['name']}" + (f" x{item['copies']}" if item["copies"] > 1 else "") for item in entry["counted"])
    if entry["basis"] == "mmol":
        amount = f"{entry['found']:.3g} mmol" if entry["found"] is not None else "none"
    elif entry["basis"].startswith("equiv"):
        amount = f"{entry['found']:.2g} equiv" if entry["found"] is not None else "none"
    else:
        amount = f"{entry['found']:.3g} per {unit['name']}" if entry["found"] is not None else "none"
    if entry is limiting and entry["basis"] == "per unit":
        return f"{name}: {amount} in all its forms ({held}); the equivalents of the other inputs are counted against it."
    text = f"{name}: {amount} found" + (f" ({held})" if held else "")
    if entry["expected"] is None:
        return text + "; how much was charged is not given."
    charged = f"{entry['expected']:.3g} mmol" if entry["basis"] == "mmol" else f"{entry['expected']:.2g} equiv"
    if status == "closes":
        return text + f" of {charged} charged: closes."
    if status == "not found":
        return f"{name}: none found of {charged} charged."
    if status == "short":
        return text + f" of {charged} charged: {entry['shortfall']:.2g} {'mmol' if entry['basis'] == 'mmol' else 'equiv'} unaccounted for."
    return text + f" of {charged} charged: more than was put in, so an amount or the charge is in doubt."


def read(store, timepoint_id) -> dict | None:
    """The balance Analyze kept for a timepoint (``compute``), or None."""
    found = store.list(KIND, id=f"{KIND}-{timepoint_id}")
    return found[-1] if found else None


def claude_states(store) -> dict:
    """Each listed compound's state where Claude judged it, by the rule the compound cards follow (``Session.result``):
    the latest Quick analysis's word (``consult.lead_result``), and over it the latest Analysis's (``detailed.lead_result``;
    rows defer to the Analysis). {} before any Claude run. The balance read the spectra-only word,
    so a reagent the Analysis called absent was counted as unreacted in it, beside a card saying Not found."""
    from . import consult, detailed
    states = {}
    for candidate in store.list("candidate"):
        line = consult.judged_line(store, candidate["id"])
        if line is not None:
            states[candidate["id"]] = consult.judged_state(line["word"])
    for key, entry in ((detailed.reading(store) or {}).get("by") or {}).items():
        states[key] = consult.judged_state(entry["word"])
    return states


def claude_mark(store) -> list:
    """Which Claude runs a balance reads: [the latest consultation that judged compounds, the latest Analysis], ids or
    None. A kept balance whose mark differs was made before a Claude run and is made again (``Session.composition``)."""
    from . import detailed
    judged = max((record for record in store.list("consultation") if record.get("judged")),
                 key=lambda record: record.get("created_at") or "", default=None)
    report = detailed.latest(store)
    return [(judged or {}).get("id"), (report or {}).get("id")]
