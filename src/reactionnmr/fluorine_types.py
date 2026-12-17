"""What a structure predicts for a 19F spectrum, and which listed compounds the spectrum's signals fit.

A fluorine is placed in two ways, both from the assigned 19F spectra of nmrshiftdb2:
- by its type (``fluorine_type``: "CF3 on aryl", "aryl F beside a ring N", ...) and the range of measured shifts of
  that type (``data/fluorine_ranges.json``). 97 of 100 public shifts lie inside the range of their type, so a
  compound one of whose fluorine types has no signal in its range is not there.
- by the nearest known environment (``lookup``, ``data/fluorine_shifts.json``; the HOSE-code idea). Its error is
  2.0 ppm at the median and 14 ppm at the 90th percentile, too wide a tail to bound a signal with, but among five
  candidate environments it names the right owner of a signal in 77 % of public cases (71 % for groups that are
  not part of a perfluorinated chain). It is used only to prefer one explanation of a signal over another (``match``).
Neither can tell two compounds with the same fluorinated group apart. Both tables are made by
``scripts/build_fluorine_ranges.py``.

``match`` serves 31P too (``phosphorus_types``): its table is made by hand from reference tables, so its entries
carry no count of measured shifts (``records`` None) and are taken as they are.
"""
from __future__ import annotations

from . import equivalence

import json
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

MATCH_METHOD = "fluorine-range-and-nearest-v1"
FEWEST_RECORDS = 8        # a type with fewer measured shifts than this takes the range of its family, then of its kind
GEMINAL_WIDTH_HZ = 35.0   # a fluorine with a hydrogen on its own carbon is split by 45 to 60 Hz when 1H is not decoupled
MEASURED_PPM = 0.3        # how far a signal may lie from the shift measured for the compound in another tube of the reaction
RADII = (6, 5, 4, 3, 2)   # atom-environment sizes looked up, the largest first
# The scale on which a signal's distance from a predicted shift is counted when explanations are compared: the 90th
# percentile of the look-up's error at each matched radius on the public shifts (radius 0: the median of the type).
PREFER_PPM = {6: 3., 5: 3., 4: 8., 3: 8., 2: 20., 0: 55.}
ANALOGUE_PPM = 3.0        # a second compound with the same fluorinated group lies this close: fluorines alike to five bonds do in 9 of 10 public cases
RATIO_TOLERANCE = 0.25    # how far two areas may be from the ratio of their fluorine counts when no acquisition record says
MOST_CHOICES = 5          # signals tried for each environment when a compound's signals are assigned together
OUTBID = 3.0              # a claim on a signal beyond the prediction's error is given up when another listed compound's fluorine is this many times nearer
MOST_ALTERNATIVES = 3     # further signals named for a compound with one fluorine type, all within its prediction's error
HETERO = ("O", "S", "N", "Cl", "Br", "I", "Si", "P")
KIND_ORDER = ("CF3", "CF2", "aryl F", "alkyl F", "vinyl F", "acyl fluoride", "F on sulfur")
NEIGHBOUR_ORDER = HETERO + ("aryl", "C=O", "alkene", "alkyne", "CF", "alkyl", "H")


def _carbon_label(atom) -> str:
    from rdkit import Chem

    if atom.GetIsAromatic():
        return "aryl"
    if any(bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(atom).GetSymbol() in ("O", "N", "S") for bond in atom.GetBonds()):
        return "C=O"
    if atom.GetHybridization() == Chem.HybridizationType.SP2:
        return "alkene"
    if atom.GetHybridization() == Chem.HybridizationType.SP:
        return "alkyne"
    if any(other.GetAtomicNum() == 9 for other in atom.GetNeighbors()):
        return "CF"
    return "alkyl"


def fluorine_type(mol, index: int) -> tuple[str, str, str]:
    """(kind, family, type) of one fluorine atom, from the atom it is bonded to and that atom's other neighbours.

    The kind is the coarsest (CF3, CF2, alkyl F, aryl F, vinyl F, acyl fluoride, F on sulfur, ...), the type the
    finest ("CF3 on aryl": a CF3 group on an aromatic carbon). For a fluorine on a saturated carbon the family says
    whether that carbon also carries a heteroatom, sits beside another fluorinated carbon, or neither.
    """
    from rdkit import Chem

    atom = mol.GetAtomWithIdx(index)
    if atom.GetAtomicNum() != 9:
        raise ValueError("Not a fluorine atom.")
    if atom.GetDegree() != 1:
        return ("fluoride",) * 3
    centre = atom.GetNeighbors()[0]
    symbol = centre.GetSymbol()
    if symbol == "S":
        oxo = sum(1 for bond in centre.GetBonds() if bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(centre).GetSymbol() == "O")
        return "F on sulfur", "F on sulfur", "sulfonyl fluoride" if oxo >= 2 else "F on sulfur"
    if symbol != "C":
        return (f"F on {symbol}",) * 3
    others = [other for other in centre.GetNeighbors() if other.GetAtomicNum() != 9]
    fluorines = centre.GetDegree() - len(others)
    if centre.GetIsAromatic():
        ring = [other for other in others if other.GetIsAromatic()]
        if any(other.GetSymbol() == "N" for other in ring):
            return "aryl F", "aryl F", "aryl F beside a ring N"
        if any(far.GetAtomicNum() == 9 for other in ring for far in other.GetNeighbors()):
            return "aryl F", "aryl F", "aryl F beside an aryl F"
        rings = [members for members in mol.GetRingInfo().AtomRings() if centre.GetIdx() in members]
        hetero = any(mol.GetAtomWithIdx(member).GetSymbol() != "C" for members in rings for member in members)
        return "aryl F", "aryl F", "heteroaryl F" if hetero else "aryl F"
    if centre.GetHybridization() == Chem.HybridizationType.SP2:
        if any(bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(centre).GetSymbol() == "O" for bond in centre.GetBonds()):
            return ("acyl fluoride",) * 3
        return "vinyl F", "vinyl F", "vinyl CF2" if fluorines == 2 else "vinyl F"
    if centre.GetHybridization() != Chem.HybridizationType.SP3:
        return ("F on sp carbon",) * 3
    labels = [_carbon_label(other) if other.GetSymbol() == "C" else other.GetSymbol() for other in others]
    labels += ["H"] if centre.GetTotalNumHs(includeNeighbors=True) and not labels else []
    first = min(labels, key=lambda label: NEIGHBOUR_ORDER.index(label) if label in NEIGHBOUR_ORDER else -1) if labels else "nothing"
    hydrogens = centre.GetTotalNumHs(includeNeighbors=True)
    kind = {3: "CF3", 2: "CF2"}.get(fluorines, "alkyl F")
    group = {3: "CF3", 2: "CF2H" if hydrogens else "CF2"}.get(fluorines, {2: "CH2F", 1: "CHF"}.get(hydrogens, "CF"))
    family = (f"{kind} with a heteroatom on the carbon" if any(label not in NEIGHBOUR_ORDER[len(HETERO):] for label in labels)
              else f"{kind} beside a fluorinated carbon" if "CF" in labels else f"{kind} on carbon")
    return kind, family, f"{group} on {first}"


@lru_cache(maxsize=1)
def ranges() -> dict:
    """The shipped table of types: ``{"types": {name: {"low", "high", "median", "records", "level", "kind"}}, "source", "checked"}``."""
    return json.loads((Path(__file__).parent / "data" / "fluorine_ranges.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def shifts() -> dict:
    """The shipped look-up table: ``{"environments": {"<radius>:<identifier>": [median shift, records]}}``."""
    return json.loads((Path(__file__).parent / "data" / "fluorine_shifts.json").read_text(encoding="utf-8"))


def _enough(entry) -> bool:
    """Whether a table entry has enough measured shifts to stand on; an entry of a hand-made table (no count) does."""
    return entry["records"] is None or entry["records"] >= FEWEST_RECORDS


def range_of(names: tuple[str, str, str], table: dict | None = None) -> dict | None:
    """The range an atom of this (kind, family, type) is looked for in: that of the finest level with enough records."""
    types = (table or ranges())["types"]
    for level, name in zip(("type", "family", "kind"), reversed(names)):
        entry = types.get(name)
        if entry and _enough(entry):
            return {"low": entry["low"], "high": entry["high"], "median": entry.get("median"), "records": entry["records"],
                    "level": level, "name": name}
    return None


def _plain(mol):
    """(copy without explicit hydrogens, {atom index in ``mol``: index in the copy}): one form for every table key."""
    from rdkit import Chem

    marked = Chem.Mol(mol)
    for atom in marked.GetAtoms():
        atom.SetIntProp("_was", atom.GetIdx())
    plain = Chem.RemoveHs(marked)
    return plain, {atom.GetIntProp("_was"): atom.GetIdx() for atom in plain.GetAtoms()}


@lru_cache(maxsize=None)
def _generator(radius: int):
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=2048)


def environment_keys(plain, index: int) -> dict[int, str]:
    """``{radius: key}`` of the atom environments around a fluorine of a molecule without explicit hydrogens.

    The key is RDKit's Morgan identifier of all atoms within ``radius`` bonds of the fluorine (element, number of
    neighbours and hydrogens, charge, ring membership, and how they are bonded): two fluorines with the same key
    have the same surroundings out to that distance, which is what a HOSE code states.
    """
    from rdkit.Chem import rdFingerprintGenerator

    keys = {}
    for radius in RADII:
        extra = rdFingerprintGenerator.AdditionalOutput()
        extra.AllocateBitInfoMap()
        _generator(radius).GetSparseCountFingerprint(plain, fromAtoms=[index], additionalOutput=extra)
        found = [bit for bit, uses in extra.GetBitInfoMap().items() if (index, radius) in uses]
        if found:
            keys[radius] = f"{radius}:{found[0]}"
    return keys


def lookup(keys: dict[int, str], table: dict | None = None) -> dict | None:
    """The median measured shift of the largest environment the table knows: ``{"ppm", "radius", "records"}`` or None."""
    environments = (table or shifts())["environments"]
    for radius in RADII:
        entry = environments.get(keys.get(radius, ""))
        if entry:
            return {"ppm": entry[0], "radius": radius, "records": entry[1]}
    return None


def expected(mol, table: dict | None = None, known: dict | None = None) -> list[dict]:
    """The fluorine environments of a structure, one per set of symmetry-equivalent fluorines.

    Each: ``{"atoms" (indices in ``mol``), "fluorines" (equivalent atoms; phosphorus atoms for 31P), "kind", "family", "type", "keys" (``environment_keys``),
    "range" (``range_of``; None when the type is unknown to the table), "predicted" (``{"ppm", "radius", "records"}``
    from ``lookup``, else the type's median at radius 0, else None), "geminal_h" (hydrogens on the fluorine's
    carbon), "vicinal_h"}``. ``table`` and ``known`` replace the shipped tables.
    """

    plain, place = _plain(mol)
    back = {new: old for old, new in place.items()}
    ranks = list(equivalence.ranks(plain))
    groups = {}
    for atom in plain.GetAtoms():
        if atom.GetAtomicNum() == 9:
            groups.setdefault(ranks[atom.GetIdx()], []).append(atom.GetIdx())
    found = []
    for atoms in groups.values():
        names = fluorine_type(plain, atoms[0])
        centre = next(iter(plain.GetAtomWithIdx(atoms[0]).GetNeighbors()), None)
        on_carbon = centre is not None and centre.GetSymbol() == "C"
        keys = environment_keys(plain, atoms[0])
        span = range_of(names, table)
        predicted = lookup(keys, known) or ({"ppm": span["median"], "radius": 0, "records": span["records"]}
                                            if span and span.get("median") is not None else None)
        found.append({"atoms": sorted(back[atom] for atom in atoms), "fluorines": len(atoms), "kind": names[0], "family": names[1],
                      "type": names[2], "keys": keys, "range": span, "predicted": predicted,
                      "geminal_h": centre.GetTotalNumHs(includeNeighbors=True) if on_carbon else 0,
                      "vicinal_h": sum(other.GetTotalNumHs(includeNeighbors=True) for other in centre.GetNeighbors()
                                       if other.GetAtomicNum() != 9) if on_carbon else 0})
    return sorted(found, key=lambda item: item["atoms"])


def kinds_at(ppm: float, table: dict | None = None) -> list[str]:
    """The kinds of fluorine (CF3, CF2, aryl F, ...) that have a type whose range holds this shift, in a fixed order.

    This is all that position says about a signal no listed compound explains. The kinds are not ranked: the public
    shifts are mostly of perfluorinated compounds, so how often a kind occurs in them says little about a reaction mixture.
    """
    types = (table or ranges())["types"]
    held = {entry["kind"] for entry in types.values() if entry["level"] == "type" and _enough(entry)
            and entry["low"] <= ppm <= entry["high"]}
    return [kind for kind in KIND_ORDER if kind in held] + sorted(held - set(KIND_ORDER))


def _assign(rows, by_id, tolerance):
    """The signals a compound's environments best take together: ``([signal id per environment], areas fit)``.

    Every environment takes a different signal from those in its range. The choice minimises the distance of each
    signal from the environment's predicted (or measured) shift, counted in ``PREFER_PPM`` for the radius the
    prediction rests on, plus how far the areas per fluorine are from equal, counted in the tolerance.

    When the ranges hold too few signals for that (two different aryl CF3 groups and one CF3 signal), the
    environments share signals, as two groups whose shifts coincide do, and the areas never fit: such a compound is
    seen as a possibility, never as alone explaining its signals.
    """
    choices = []
    for row in rows:
        centre = row.get("measured_ppm", row.get("predicted_ppm"))
        ranked = sorted(row["signals"], key=lambda identifier: abs(by_id[identifier]["ppm"] - centre) if centre is not None
                        else -by_id[identifier]["share"])
        choices.append(ranked[:MOST_CHOICES if len(rows) <= 4 else 3])
    distinct = _best(rows, by_id, tolerance, choices, shared=False)
    if distinct or not all(choices):
        return distinct or ([], False)
    chosen, _ = _best(rows, by_id, tolerance, choices, shared=True)
    return chosen, False


def _best(rows, by_id, tolerance, choices, shared):
    """``_assign``'s search: (signals, areas fit) of the least cost, or None; ``shared`` lets environments share a signal."""
    best = None
    for combination in product(*choices):
        if not shared and len(set(combination)) < len(combination):
            continue
        cost = 0.
        for row, identifier in zip(rows, combination):
            centre = row.get("measured_ppm", row.get("predicted_ppm"))
            if centre is not None:
                cost += ((by_id[identifier]["ppm"] - centre) / row["prefer_ppm"]) ** 2
        each = [by_id[identifier]["share"] / row["fluorines"] for row, identifier in zip(rows, combination)]
        spread = math.log(max(each) / min(each)) / math.log(1 + tolerance) if min(each) > 0 else 9.
        cost += spread ** 2
        if best is None or cost < best[0]:
            best = (cost, list(combination), spread <= 1.)
    return (best[1], best[2]) if best else None


def match(compounds: dict, reading: dict, window_ppm, *, decoupled: bool | None = None, measured: dict | None = None,
          measured_ppm: float = MEASURED_PPM, ratio_tolerance: float = RATIO_TOLERANCE, table: dict | None = None) -> dict:
    """Which signals of a 19F spectrum each listed compound could own, and which compounds the spectrum rules out.

    ``compounds``: ``{id: environments from ``expected``}`` for the listed compounds that hold fluorine.
    ``reading``: the result of ``fluorine.signals``. ``window_ppm``: the two ends of the spectrum. ``measured``:
    ``{id: [shift of each environment, in the order of ``expected``, or None]}`` for compounds whose 19F shifts were
    measured in another tube of the reaction; such an environment is looked for within ``measured_ppm`` of that shift.
    ``ratio_tolerance``: how far two areas may be from the ratio of their fluorine counts (``integral_cautions``).

    Per compound (``"compounds"``): ``status`` is
      "ruled_out"  one of its environments has no signal in its range, and the spectrum covers that range;
      "measured"   every environment has a signal at its measured shift;
      "fits"       every environment has at least one signal in its range;
      "unknown"    an environment's type is not in the table, or its range lies partly outside the spectrum and
                   nothing was found in the part that is covered;
    with ``environments`` (each with the ids of the signals in its range), ``assigned`` (the signal each environment
    best takes, ``_assign``), ``claims`` (False where that signal lies beyond the prediction's error and far nearer
    another listed compound's fluorine), ``alternatives`` (for a compound with one fluorine type, the other signals
    within its prediction's error), ``areas_fit`` (whether the assigned signals' areas stand in the ratio of the fluorine counts),
    ``most_share`` (the largest share of all fluorine seen the compound can account for) and ``shares_with`` (other
    listed compounds whose assigned signals include one of its own).
    Per signal (``"signals"``): ``fits`` lists the (compound id, environment number) pairs that best take it,
    ``in_range_of`` every pair whose range holds it, ``kinds`` the kinds of fluorine found at that shift, and
    ``like`` the compound whose fluorine pattern it repeats (``"sets"``).
    ``"sets"``: further groups of signals, not taken by any compound, whose areas stand in the ratio of a listed
    compound's fluorine counts: another compound with that fluorinated group (``like``; ``also_like`` names the other
    listed compounds that took the same signals).
    13C satellites are left out. Position never makes a compound found: two compounds with the same fluorinated
    group fit the same signal.
    """
    low, high = sorted(float(value) for value in window_ppm)
    own = [signal for signal in reading["signals"] if not signal.get("satellite_of")]
    by_id = {signal["id"]: signal for signal in own}
    result = {"method": MATCH_METHOD, "compounds": {}, "signals": [], "sets": [], "detection_limit_share": reading.get("detection_limit_share")}
    for identifier, environments in compounds.items():
        known = (measured or {}).get(identifier) or [None] * len(environments)
        rows, statuses = [], []
        for environment, shift in zip(environments, known):
            row = {key: environment[key] for key in ("atoms", "fluorines", "type", "kind", "geminal_h")}
            predicted = environment.get("predicted")
            row.update(predicted_ppm=predicted["ppm"] if predicted else None, predicted_radius=predicted["radius"] if predicted else None,
                       prefer_ppm=PREFER_PPM[predicted["radius"]] if predicted else PREFER_PPM[0],
                       type_range=[environment["range"]["low"], environment["range"]["high"]] if environment["range"] else None)
            if shift is not None:
                row.update(range_ppm=[shift - measured_ppm, shift + measured_ppm], measured_ppm=float(shift), prefer_ppm=measured_ppm,
                           range_from="measured in another tube")
            elif environment["range"]:
                span = environment["range"]
                row.update(range_ppm=[span["low"], span["high"]],
                           range_from=f"{span['records']} measured shifts of {span['name']}" if span["records"] is not None
                           else f"the typical range of {span['name']}")
            else:
                row.update(range_ppm=None, range_from="no measured shifts of this type", signals=[])
                rows.append(row)
                statuses.append("unknown")
                continue
            inside = [signal for signal in own if row["range_ppm"][0] <= signal["ppm"] <= row["range_ppm"][1]]
            # A fluorine with a hydrogen on its carbon must be split wide in a spectrum that is not 1H-decoupled.
            narrow = [signal["id"] for signal in inside if decoupled is False and environment["geminal_h"]
                      and signal.get("width_hz") is not None and signal["width_hz"] < GEMINAL_WIDTH_HZ]
            row["signals"] = [signal["id"] for signal in inside]
            row["pattern_conflict"] = bool(inside) and len(narrow) == len(inside)
            row["most_share"] = max((signal["share"] for signal in inside), default=0.) / environment["fluorines"]
            covered = low <= row["range_ppm"][0] and row["range_ppm"][1] <= high
            statuses.append("seen" if inside else "missing" if covered else "unknown")
            rows.append(row)
        status = ("ruled_out" if "missing" in statuses else "unknown" if "unknown" in statuses
                  else "measured" if all(shift is not None for shift in known) else "fits")
        total = sum(environment["fluorines"] for environment in environments)
        assigned, areas_fit = _assign(rows, by_id, ratio_tolerance) if status in ("fits", "measured") else ([], False)
        result["compounds"][identifier] = {
            "status": status, "environments": rows, "shares_with": [], "assigned": assigned, "areas_fit": areas_fit,
            "most_share": min((row.get("most_share", 0.) for row in rows), default=0.) * total if assigned else 0.}
    present = {identifier: verdict for identifier, verdict in result["compounds"].items() if verdict["assigned"]}

    def distance(row, signal):
        """How far a signal lies from where an environment is expected, in that expectation's own error; None when nothing is expected."""
        centre = row.get("measured_ppm", row.get("predicted_ppm"))
        return None if centre is None else abs(by_id[signal]["ppm"] - centre) / row["prefer_ppm"]

    centres = [(identifier, row) for identifier, verdict in result["compounds"].items() for row in verdict["environments"]]
    taken = {}
    for identifier, verdict in present.items():
        verdict["claims"], verdict["alternatives"] = [], []
        for number, (row, signal) in enumerate(zip(verdict["environments"], verdict["assigned"])):
            mine = distance(row, signal)
            rivals = [value for other, rival in centres if other != identifier
                      for value in [distance(rival, signal) if rival.get("range_ppm") else None] if value is not None]
            # A signal further from this fluorine's expected place than its error, and far nearer another listed
            # compound's, is that compound's: the claim is given up (OUTBID times nearer).
            kept = not (mine is not None and mine > 1. and rivals and min(rivals) < mine / OUTBID)
            verdict["claims"].append(kept)
            if kept:
                taken.setdefault(signal, []).append((identifier, number))
        if len(verdict["environments"]) == 1 and verdict["claims"][0]:
            # One fluorine type and no areas to compare: every signal within the error of its expected place is as good.
            row = verdict["environments"][0]
            others = sorted((signal for signal in row["signals"] if signal != verdict["assigned"][0]
                             and (distance(row, signal) or 0.) <= 1.), key=lambda signal: distance(row, signal) or 0.)[:MOST_ALTERNATIVES]
            verdict["alternatives"] = others
            for signal in others:
                taken.setdefault(signal, []).append((identifier, 0))
    for owners in taken.values():
        for identifier, _ in owners:
            present[identifier]["shares_with"] = sorted(set(present[identifier]["shares_with"]) | ({other for other, _ in owners} - {identifier}))
    # Signals nobody took that repeat a listed compound's pattern: its kinds of fluorine, areas in the ratio of its counts.
    free = [signal for signal in own if signal["id"] not in taken]
    like = {}
    patterns = sorted((item for item in present.items() if len(item[1]["environments"]) > 1 and all(item[1]["claims"])),
                      key=lambda item: -len(item[1]["environments"]))
    for identifier, verdict in patterns:
        while True:
            rows = [dict(row, signals=[signal["id"] for signal in free   # in the type's range, also for a compound placed by a measured shift
                                       if row["type_range"] and row["type_range"][0] <= signal["ppm"] <= row["type_range"][1]],
                         predicted_ppm=by_id[first]["ppm"], prefer_ppm=ANALOGUE_PPM)
                    for row, first in zip(verdict["environments"], verdict["assigned"])]
            if any(not row["signals"] for row in rows):
                break
            for row in rows:   # an analogue's signals lie near the compound's own: the nearest first
                row.pop("measured_ppm", None)
            chosen, areas_fit = _assign(rows, by_id, ratio_tolerance)
            if not chosen or not areas_fit or any(abs(by_id[signal]["ppm"] - row["predicted_ppm"]) > ANALOGUE_PPM
                                                  for signal, row in zip(chosen, rows)):
                break
            same = sorted(other for other, rival in present.items() if other != identifier and sorted(rival["assigned"]) == sorted(verdict["assigned"]))
            result["sets"].append({"like": identifier, "also_like": same, "signals": chosen})
            for signal in chosen:
                like[signal] = identifier
            free = [signal for signal in free if signal["id"] not in chosen]
    for signal in own:
        within = [(identifier, number) for identifier, verdict in result["compounds"].items()
                  for number, row in enumerate(verdict["environments"]) if signal["id"] in row.get("signals", [])]
        result["signals"].append({"id": signal["id"], "ppm": signal["ppm"], "share": signal["share"], "fits": taken.get(signal["id"], []),
                                  "in_range_of": within, "like": like.get(signal["id"]), "kinds": kinds_at(signal["ppm"], table)})
    return result
