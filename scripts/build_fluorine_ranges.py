"""Make the two 19F tables the app ships: ``src/reactionnmr/data/fluorine_ranges.json`` and ``fluorine_shifts.json``.

Usage: python scripts/build_fluorine_ranges.py <nmrshiftdb2withsignals.sd> [--check-only]

Source: the assigned 19F spectra of nmrshiftdb2 (https://nmrshiftdb.nmr.uni-koeln.de, nmrshiftdb2 Database
License). A fluorine environment is a set of symmetry-equivalent fluorines; repeat spectra of one structure count
once, at their median. A carbon-bound fluorine entered above +80 ppm is left out (no such shift exists; these are
values on another scale).

- ``fluorine_ranges.json``: for each fluorine type, family and kind (``fluorine_types.fluorine_type``) the range of
  its measured shifts, their median and their number. A range runs from the 1st to the 99th percentile for 40
  records or more, else from the lowest to the highest, widened by 3 ppm.
- ``fluorine_shifts.json``: for each atom environment of 2 to 6 bonds around a fluorine
  (``fluorine_types.environment_keys``) the median measured shift and the number of structures. No structure is stored.

The checks printed and stored with the tables leave each structure out in turn: the share of measured shifts inside
the range made from the other structures; the error of the look-up made from the other structures; and how often,
among a signal's true environment and four drawn from other structures, the look-up's prediction for the true one
lies nearest the measured shift.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reactionnmr.fluorine_types import FEWEST_RECORDS, RADII, expected  # noqa: E402

MARGIN_PPM = 3.0
PERCENTILE_FROM = 40
CARBON_KINDS = ("CF3", "CF2", "alkyl F", "aryl F", "vinyl F", "acyl fluoride")
NOTHING = {"types": {}}, {"environments": {}}   # empty tables: only names and keys are wanted from ``expected`` here


def sd_records(path):
    lines = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("$$$$"):
                lines.append(line)
                continue
            text, lines = "".join(lines), []
            block, _, rest = text.partition("M  END")
            yield block + "M  END\n", {name: value.strip() for name, value in re.findall(r"^> <(.*?)>\n(.*?)(?=\n> <|\Z)", rest, re.M | re.S)}


def environments(sd_file):
    """One row per fluorine environment and structure: ``{"structure", "kind", "family", "type", "keys", "shift"}``."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    merged = {}
    for block, tags in sd_records(sd_file):
        names = [name for name in tags if name.startswith("Spectrum 19F")]
        mol = Chem.MolFromMolBlock(block, removeHs=False) if names else None
        if mol is None:
            continue
        try:
            found = expected(mol, *NOTHING)
            structure = Chem.MolToInchiKey(mol).split("-")[0]
        except Exception:   # a structure RDKit cannot take the hydrogens off or name
            continue
        owner = {atom: number for number, environment in enumerate(found) for atom in environment["atoms"]}
        for name in names:
            values = defaultdict(list)
            try:
                for entry in filter(None, tags[name].split("|")):
                    shift, _, atom = entry.split(";")
                    values[owner[int(atom)]].append(float(shift))
            except (ValueError, KeyError):   # a signal list that is not read, or one assigned to another element
                continue
            for number, shifts in values.items():
                environment = found[number]
                row = merged.setdefault((structure, number), {"structure": structure, **{
                    key: environment[key] for key in ("kind", "family", "type", "keys")}, "shifts": []})
                row["shifts"].append(float(np.mean(shifts)))
    rows = []
    for row in merged.values():
        row["shift"] = float(np.median(row.pop("shifts")))
        if not (row["kind"] in CARBON_KINDS and row["shift"] > 80):
            rows.append(row)
    return rows


def span(values):
    values = np.asarray(values, dtype=float)
    low, high = (np.percentile(values, [1, 99]) if len(values) >= PERCENTILE_FROM else (values.min(), values.max()))
    return round(float(low) - MARGIN_PPM, 1), round(float(high) + MARGIN_PPM, 1)


def type_table(rows):
    types = {}
    for level in ("kind", "family", "type"):   # a name used at two levels keeps the finest
        by_name = defaultdict(list)
        for row in rows:
            by_name[row[level]].append(row)
        for name, members in by_name.items():
            values = [row["shift"] for row in members]
            low, high = span(values)
            if name == "CF on Cl":   # CFCl3, the reference of the scale (0 ppm), is one of its records
                high = max(high, round(float(max(values)) + MARGIN_PPM, 1))
            types[name] = {"low": low, "high": high, "median": round(float(np.median(values)), 1), "records": len(values),
                           "level": level, "kind": members[0]["kind"]}
    return types


def shift_table(rows):
    by_key = defaultdict(list)
    for row in rows:
        for key in row["keys"].values():
            by_key[key].append(row["shift"])
    return {key: [round(float(np.median(values)), 2), len(values)] for key, values in sorted(by_key.items())}


def check(rows):
    """Leave-one-structure-out figures for both tables over the carbon-bound environments."""
    structures = np.array([row["structure"] for row in rows])
    shifts = np.array([row["shift"] for row in rows])
    members = defaultdict(list)
    for index, row in enumerate(rows):
        for level in ("type", "family", "kind"):
            members[(level, row[level])].append(index)
        for key in row["keys"].values():
            members[key].append(index)
    judged = inside = 0
    predicted, radius = np.full(len(rows), np.nan), np.zeros(len(rows), dtype=int)
    for index, row in enumerate(rows):
        for level in ("type", "family", "kind"):
            others = [other for other in members[(level, row[level])] if structures[other] != row["structure"]]
            if len(others) >= FEWEST_RECORDS:
                low, high = span(shifts[others])
                judged += 1
                inside += low <= row["shift"] <= high
                predicted[index] = np.median(shifts[others])
                break
        for size in RADII:
            others = [other for other in members.get(row["keys"].get(size, ""), []) if structures[other] != row["structure"]]
            if others:
                predicted[index], radius[index] = np.median(shifts[others]), size
                break
    known = np.isfinite(predicted)
    error = np.abs(predicted - shifts)
    rng = np.random.default_rng(0)
    wins = draws = 0
    for index in np.flatnonzero(known):
        pool = np.flatnonzero(known & (structures != structures[index]))
        for _ in range(10):
            rivals = rng.choice(pool, 4, replace=False)
            wins += error[index] < np.abs(predicted[rivals] - shifts[index]).min()
            draws += 1
    by_radius = {int(size): {"environments": int((radius[known] == size).sum()),
                             "median_error": round(float(np.median(error[known & (radius == size)])), 2),
                             "error_90th_percentile": round(float(np.percentile(error[known & (radius == size)], 90)), 2)}
                 for size in sorted(set(radius[known]), reverse=True)}
    return {"inside_range": int(inside), "of": int(judged), "lookup_median_error": round(float(np.median(error[known])), 2),
            "lookup_error_90th_percentile": round(float(np.percentile(error[known], 90)), 2), "lookup_by_radius": by_radius,
            "nearest_of_five": round(wins / draws, 3)}


def main(argv):
    rows = environments(argv[0])
    carbon = [row for row in rows if row["kind"] in CARBON_KINDS]
    checked = check(carbon)
    print(f"{len(rows)} fluorine environments in {len({row['structure'] for row in rows})} structures; {len(carbon)} on carbon")
    print(json.dumps(checked, indent=1))
    if "--check-only" in argv:
        return
    source = "assigned 19F spectra of nmrshiftdb2 (nmrshiftdb2 Database License)"
    folder = Path(__file__).resolve().parents[1] / "src" / "reactionnmr" / "data"
    common = {"made": date.today().isoformat(), "environments": len(rows), "structures": len({row["structure"] for row in rows}),
              "checked_on_carbon_bound": checked}
    (folder / "fluorine_ranges.json").write_text(json.dumps({
        "source": source + "; ranges, medians and counts only", **common,
        "rule": f"1st to 99th percentile for {PERCENTILE_FROM} records or more, else lowest to highest, widened by {MARGIN_PPM:g} ppm; "
                "CF on Cl up to CFCl3, the reference of the scale (0 ppm), which is one of its records",
        "types": dict(sorted(type_table(rows).items()))}, indent=1) + "\n", encoding="utf-8")
    (folder / "fluorine_shifts.json").write_text(json.dumps({
        "source": source + "; median shift and count per atom environment, no structures", **common,
        "environments": shift_table(rows)}, separators=(",", ":")) + "\n", encoding="utf-8")
    print("written", folder / "fluorine_ranges.json", "and", folder / "fluorine_shifts.json")


if __name__ == "__main__":
    main(sys.argv[1:])
