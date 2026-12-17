"""Amounts of isomers the spectra cannot tell apart:
one amounts row per diastereomer family, and one per look-alike set of families that
claim the same signal sets, each counted once.

The claims record holds the families (``claims.claims(...)["families"]``: members with every stereocentre marked, the
sets of signals each one diastereomer's own, measured by their parts, which can lie in one multiplet: two methyl
doublets 2.4 Hz apart read as one dd, each with its own area from the line fit's four lines). Here:

- a set's amount is its parts' fitted areas per predicted hydrogen, over the unit's area per hydrogen (the median of
  its parts, their range its spread);
- a family's amount is the sum of its sets, cross-checked against the family's own items no other compound claims
  (``check``); with no resolved set, it is read on those items alone and the split is "not resolved";
- the split is each set's share of the sum, with its error, named for a member only where the claims assign the set;
- families whose sets are the same signals (also_claimed_by joins them: the 2-, 3- and 4-methyl isomers of one ring
  each claim the same two doublets) are one look-alike set: its amount is those sets counted once, worded "Product 1,
  Product 2 or Product 3 together: 0.82", and a family's own share is given only where it has a signal of its own type
  no other family claims;
- ``flask_balance`` counts each row once and never the members it covers (``covers``).

Rows are added to the tube's measured rows: ``{"id", "name", "smiles", "amount", "low", "high", "isomers": {"kind":
"family" | "look-alike set", "families": [names], "sets": [{set_id, amount, share, member, label}], "split",
"split_error", "assigned", "own": [{family, item, amount}], "check", "text"}, "covers": [ids], "signals": [...]}``.
"""
from __future__ import annotations

import numpy as np

METHOD = "isomers-v1"
AREA_ERROR = .05   # the relative error of one fitted area (its share of the split's error)


def _per_h(area, hydrogens, unit_area):
    return area / hydrogens / unit_area if area and hydrogens and unit_area else None


def _set_amount(one, family, unit_area):
    """A set's amount from its parts (median per hydrogen), with its low and high."""
    values = [_per_h(part.get("area"), (family["items"].get(part["item"]) or {}).get("predicted_hydrogens"), unit_area)
              for part in one.get("parts") or []]
    values = [value for value in values if value]
    if not values:
        return None
    amount = float(np.median(values))   # one part: its fitted area's own error; more: their range as well
    return {"amount": amount, "low": min(min(values), amount * (1 - AREA_ERROR)), "high": max(max(values), amount * (1 + AREA_ERROR))}


def _own_items(family, items_by_id, unit_area):
    """The family's items of its own type that no compound outside it claims and no set of it holds: (item, amount)."""
    in_sets = {part["item"] for one in family.get("sets") or [] for part in one.get("parts") or []}
    found = []
    for item, claim in family["items"].items():
        if claim.get("how") != "type and shift" or claim.get("also_claimed_by") or item in in_sets:
            continue
        area = (items_by_id.get(item) or {}).get("area")
        value = _per_h(area, claim.get("predicted_hydrogens"), unit_area)
        if value:
            found.append({"item": item, "amount": value})
    return found


def _signature(one):
    return tuple(sorted((part["item"], tuple(round(ppm, 4) for ppm in (part.get("lines") or []))) for part in one.get("parts") or []))


def _linked(families):
    """Families joined when one's set parts are claimed by another's members: [[family, ...], ...]."""
    member_of = {member["member_id"]: index for index, family in enumerate(families) for member in family["members"]}
    parent = list(range(len(families)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for index, family in enumerate(families):
        in_sets = {part["item"] for one in family.get("sets") or [] for part in one.get("parts") or []}
        for item in in_sets:
            for other in (family["items"].get(item) or {}).get("also_claimed_by") or []:
                if other in member_of:
                    parent[root(member_of[other])] = root(index)
    groups = {}
    for index in range(len(families)):
        groups.setdefault(root(index), []).append(families[index])
    return list(groups.values())


def _split(sets, total):
    """Each set's share of the sum and the error of the shares (fitted areas at AREA_ERROR each)."""
    if not total:
        return [], None
    shares = [one["amount"] / total for one in sets]
    error = AREA_ERROR * float(np.sqrt(sum(share ** 2 * (1 - share) ** 2 * 2 for share in shares))) if len(shares) > 1 else 0.
    return shares, error


def rows(store, sample_id, measured, items=None) -> list[dict]:
    """The amounts rows of the timepoint's diastereomer families and look-alike sets (see the module), [] without a
    families record or a unit. ``items``: the typed table's items by id (``signal_table``), read here when None."""
    from . import claims, signal_table
    record = claims.claims(store, sample_id) or {}
    families = record.get("families") or []
    unit_area = (measured or {}).get("unit_area")
    if not families or not unit_area:
        return []
    if items is None:
        table = signal_table.table(store, sample_id) or {}
        items = {item["id"]: item for spectrum in table.get("spectra", []) for item in spectrum.get("items", [])}
    found = []
    for group in _linked(families):
        sets, seen = [], set()
        for family in group:
            labels = {member["member_id"]: member.get("label") for member in family["members"]}
            for one in family.get("sets") or []:
                key = _signature(one)
                if key in seen:   # the same signals another family of the set claims: counted once
                    continue
                seen.add(key)
                amount = _set_amount(one, family, unit_area)
                if amount:
                    sets.append(dict(amount, set_id=one["set_id"], member=one.get("member"), label=labels.get(one.get("member")),
                                     family=family["name"]))
        own = [{"family": family["name"], **item} for family in group
               for item in _own_items(family, items, unit_area)]
        total = sum(one["amount"] for one in sets)
        names = [family["name"] for family in group]
        check = None
        if len(group) == 1:   # a family alone: its own items cross-check the sum of its sets, or give its amount
            check = float(np.median([item["amount"] for item in own])) if own else None
        if not sets and check is None:
            continue
        shares, error = _split(sets, total)
        for one, share in zip(sets, shares):
            one["share"] = share
        amount = total if sets else check
        low = sum(one["low"] for one in sets) if sets else amount
        high = sum(one["high"] for one in sets) if sets else amount
        if check is not None and sets:
            low, high = min(low, check), max(high, check)
        kind = "family" if len(group) == 1 else "look-alike set"
        assigned = any(one.get("member") for one in sets)
        split = ":".join(f"{round(100 * share)}" for share in shares)
        if kind == "family":
            text = (f"{names[0]}: {amount:.3g} per unit as its diastereomers together"
                    + (f", {len(sets)} sets {split} ± {100 * error:.0f}" + ("" if assigned else ", not assigned") if len(sets) > 1 else "")
                    + ("" if sets else ", read on its own signals (its sets are not resolved)")
                    + (f"; its own signals give {check:.3g}" if check is not None and sets else "") + ".")
        else:
            text = (f"{', '.join(names[:-1])} or {names[-1]} together: {amount:.3g} per unit; the spectra cannot tell which of them "
                    f"holds the {len(sets)} sets of signals ({split} ± {100 * error:.0f})"
                    + ("" if not own else "; a signal of its own type gives " + ", ".join(f"{item['family']} {item['amount']:.3g}" for item in own)) + ".")
        first = group[0]
        members = [member["member_id"] for family in group for member in family["members"]]
        found.append({"id": first["family_id"] if kind == "family" else "isomers-" + "-".join(sorted(family["family_id"][:8] for family in group)),
                      "name": names[0] if kind == "family" else f"{', '.join(names[:-1])} or {names[-1]} together",
                      "smiles": first.get("smiles_flat"), "amount": amount, "low": low, "high": high, "flags": [], "by": "isomers",
                      "covers": members + [family["family_id"] for family in group],
                      "isomers": {"kind": kind, "method": METHOD, "families": names, "sets": sets, "split": split, "split_error": error,
                                  "assigned": assigned, "own": own, "check": check, "text": text},
                      "signals": _signals(first, items)})
    return found


def _signals(family, items) -> list[dict]:
    """What the hydrogen balance counts for a row: the family's claimed items (amount x their hydrogens), scaled down to
    the molecule's hydrogens where the claims hold more (two methyl items claimed as one product's CH3: 20 H of 18)."""
    from rdkit import Chem
    signals = [{"observed_ppm": (items.get(item) or {}).get("ppm"), "hydrogens": float(claim.get("predicted_hydrogens") or 0.), "used": False,
                "by": "isomers"} for item, claim in family["items"].items() if (items.get(item) or {}).get("ppm") is not None]
    molecule = Chem.MolFromSmiles(family.get("smiles_flat") or "")
    held = sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms()) if molecule is not None else 0
    claimed = sum(signal["hydrogens"] for signal in signals)
    if held and claimed > held:
        for signal in signals:
            signal["hydrogens"] *= held / claimed
    return signals
