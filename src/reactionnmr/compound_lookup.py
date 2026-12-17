"""Name a group of HSQC cross-peaks by looking it up among the molecules of patent reactions.

``data/compound_lookup.zip`` holds the predicted C-H cross-peaks of 91,378 molecules that occur in US-patent
reactions (Lowe, CC0), most frequent first; ``scripts/build_compound_lookup.py`` makes it.

A group is a set of cross-peaks [1H, 13C] taken to belong to one compound. A library compound *holds* a group when
every cross-peak of the group lies on its own predicted cross-peak within `REACH` nominal prediction errors and no
predicted carbon of the compound is left without one: the group must be the whole compound, not a part of it. Its
score is the root mean square distance, in those errors. A compound in the residue table (`common_impurities`) is
judged on its measured shifts in the sample's solvent instead of its prediction.

`proposals` returns groups in the form `candidate_pool.propose(..., groups=...)` takes: ``{"label", "positions",
"candidates": [{"smiles", "source", "reason"}, ...]}``, for groups of at least `FEWEST` cross-peaks. A candidate
is "this compound or a close relative": compounds that differ only where there is no hydrogen predict the same
cross-peaks. Nothing here is evidence that a structure is present, and nothing here is on the ticked checklist.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .multispectral import PATTERN_UNITS

METHOD = "compound-lookup-v1"
SOURCE = "compound lookup (patent molecules)"
UNITS = (PATTERN_UNITS["1H"], PATTERN_UNITS["13C"])
REACH = 3.      # a cross-peak this many nominal prediction errors from a predicted one is not that one
LIMIT = 1.      # a compound is proposed only when its score is at most this
FEWEST = 4      # cross-peaks a group needs: the rule for the full library (smaller groups are held by chance too often)
SHOWN = 3       # proposals for one group


@lru_cache(maxsize=1)
def library() -> dict:
    """The index as arrays: ``smiles``, ``reactions``, ``signals``, ``carbons`` per compound; ``h``, ``c`` (in units) and ``owner`` per cross-peak."""
    path = Path(__file__).parent / "data" / "compound_lookup.zip"   # package data ships as data/*.zip
    with zipfile.ZipFile(path) as archive:
        raw = {name: archive.read(name) for name in archive.namelist()}
    provenance = json.loads(raw.pop("provenance.json"))
    if hashlib.sha256(b"".join(raw[name] for name in sorted(raw))).hexdigest() != provenance["arrays_sha256"]:
        raise ValueError("The compound lookup index has changed since it was built. Reinstall Shift Happens.")
    signals = np.frombuffer(raw["signals.u1"], dtype="u1").astype(np.int64)
    smiles = raw["smiles.txt"].decode("utf-8").split("\n")
    return {"smiles": smiles, "where": {text: index for index, text in enumerate(smiles)},
            "reactions": np.frombuffer(raw["reactions.u4"], dtype="<u4"), "signals": signals,
            "carbons": np.frombuffer(raw["carbons.u1"], dtype="u1").astype(np.int64),
            "start": np.concatenate([[0], np.cumsum(signals)]), "owner": np.repeat(np.arange(len(smiles)), signals),
            "h": (np.frombuffer(raw["proton.u2"], dtype="<u2") * .001 - 5.) / UNITS[0],
            "c": (np.frombuffer(raw["carbon.u2"], dtype="<u2") * .01 - 50.) / UNITS[1],
            "provenance": provenance, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@lru_cache(maxsize=16)
def _measured(solvent) -> dict:
    """Residue-table compounds with measured C-H positions in this NMR solvent: canonical SMILES -> positions in units."""
    from rdkit import Chem
    from .common_impurities import library as residues, measured
    found = {}
    for compound in residues()["compounds"] if solvent else ():
        molecule = Chem.MolFromSmiles(compound.get("smiles") or "")
        positions = measured(compound, solvent)[0] if molecule is not None else []
        if positions and len(positions) == len(compound.get("pairs", [])):   # every C-H of the compound, or it is not a whole pattern
            found[Chem.MolToSmiles(molecule)] = np.asarray(positions, dtype=float) / UNITS
    return found


def _score(group, h, c):
    """Root mean square distance of the group from one compound's cross-peaks, or None when it does not hold the whole group."""
    from scipy.optimize import linear_sum_assignment
    if len(h) < len(group):
        return None
    cost = (group[:, :1] - h[None, :]) ** 2 + (group[:, 1:] - c[None, :]) ** 2
    rows, columns = linear_sum_assignment(np.where(cost <= REACH * REACH, cost, 1e6))
    chosen = cost[rows, columns]
    if (chosen > REACH * REACH).any() or len(set(np.round(c, 3))) != len(set(np.round(c[columns], 3))):
        return None
    return float(np.sqrt(chosen.mean()))


def holders(positions, solvent=None) -> list[dict]:
    """Every library compound that holds the whole group, best first: ``{"smiles", "score", "reactions", "measured"}``.

    ``solvent`` is the residue table's name of the sample's NMR solvent (``processing.normalize_solvent``); with it,
    a residue-table compound is judged on its measured positions there, whether or not the index holds it.
    """
    index = library()
    group = np.asarray(positions, dtype=float).reshape(-1, 2) / UNITS
    found, measured = [], _measured(solvent)
    for smiles, table in measured.items():
        score = _score(group, table[:, 0], table[:, 1])
        if score is not None:
            place = index["where"].get(smiles)
            found.append({"smiles": smiles, "score": score, "measured": True,
                          "reactions": int(index["reactions"][place]) if place is not None else 0})
    held = np.zeros(len(index["smiles"]), dtype=np.int64)
    for h, c in group:
        near = (index["h"] - h) ** 2 + (index["c"] - c) ** 2 <= REACH * REACH
        has = np.zeros(len(held), dtype=bool)
        has[index["owner"][near]] = True
        held += has
    # A compound with more carbons than the group has cannot be accounted for; one with fewer signals cannot take them all.
    for place in np.flatnonzero((held == len(group)) & (index["carbons"] <= len(group)) & (index["signals"] >= len(group))):
        smiles = index["smiles"][place]
        if smiles in measured:
            continue
        span = slice(index["start"][place], index["start"][place + 1])
        score = _score(group, index["h"][span], index["c"][span])
        if score is not None:
            found.append({"smiles": smiles, "score": score, "measured": False, "reactions": int(index["reactions"][place])})
    return sorted(found, key=lambda item: (item["score"], -item["reactions"], item["smiles"]))


def proposals(groups, listed=(), solvent=None) -> list[dict]:
    """For each group of at least `FEWEST` cross-peaks, up to `SHOWN` compounds that hold it whole within `LIMIT`.

    ``groups`` are ``{"label": where the group comes from, "positions": [[1H, 13C], ...]}``; ``listed`` are canonical
    SMILES already on the compound list, which are not named again. Returns, per group that names something,
    ``{"label", "positions", "close", "candidates"}`` as `candidate_pool.propose` takes it: ``close`` is the number of
    library compounds within the limit (the candidates and what was cut), and each candidate is ``{"smiles",
    "source", "reason"}`` with its ``score`` and ``measured``, best first.
    """
    known, found = set(listed), []
    for group in groups:
        positions = [list(map(float, position)) for position in group.get("positions", [])]
        if len(positions) < FEWEST:
            continue
        close = [item for item in holders(positions, solvent) if item["score"] <= LIMIT and item["smiles"] not in known]
        if not close:
            continue
        others = len(close) - 1
        found.append({"label": group.get("label"), "positions": positions, "close": len(close), "candidates": [
            {"smiles": item["smiles"], "source": SOURCE, "score": round(item["score"], 3), "measured": item["measured"],
             "reason": (f"This compound or a close relative: its {'measured' if item['measured'] else 'predicted'} C–H signals are the "
                        f"{len(positions)} cross-peaks of one group, {item['score']:.1f} prediction errors away on average"
                        + (f"; {others} other library compound{'s' if others > 1 else ''} fit{'' if others > 1 else 's'} as closely." if others else
                           "; no other library compound fits as closely.")
                        + " Compounds that differ only where there is no hydrogen cannot be told apart this way.")}
            for item in close[:SHOWN]]})
    return found


def fragment_groups(observed, only=None) -> list[dict]:
    """The cross-peaks of each fragment (`fragments.observe`) as a group; ``only`` keeps the fragments with these ids.

    A fragment is the hydrogens that couplings link, so it is one compound but often only a part of it; pass the ids
    no listed compound explains (`fragments.explain` ``["unexplained"]``).
    """
    nodes = {node.get("id", index): node for index, node in enumerate(observed.get("nodes", []))}
    found = []
    for fragment in observed.get("fragments", []):
        if only is not None and fragment["id"] not in only:
            continue
        positions = sorted([nodes[index]["h"], nodes[index]["c"]] for index in fragment["nodes"]
                           if index in nodes and nodes[index].get("c") is not None)
        if positions:
            found.append({"label": f"fragment {fragment['id']}", "positions": positions})
    return found


def change_groups(groups, crosspeaks, reach_ppm=.03) -> list[dict]:
    """The cross-peaks under each group of 1H signals that changed alike between two tubes (`tube_changes.groups`).

    ``crosspeaks`` are one tube's HSQC peaks [1H, 13C] on the earlier tube's axis, which the signals' ranges are on;
    a cross-peak belongs to a signal when its 1H position lies in the signal's range, widened by ``reach_ppm``. The group of signals that did not change is left out: it is
    everything that took no part, not one compound.
    """
    found = []
    for number, group in enumerate(groups, 1):
        if group.get("unchanged"):
            continue
        positions = sorted({(float(h), float(c)) for row in group["rows"] for h, c in crosspeaks
                            if row["range_ppm"][0] - reach_ppm <= h <= row["range_ppm"][1] + reach_ppm})
        if positions:
            found.append({"label": f"signals that changed {group['factor']:.2g}-fold between two tubes (group {number})",
                          "positions": [list(position) for position in positions]})
    return found
