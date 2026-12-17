"""Make the table of measured shifts the app ships: ``src/reactionnmr/data/reported_shifts.zip``.

Usage: python scripts/build_reported_shifts.py <nmrshiftdb2withsignals.sd>

Source: the 1H and 13C spectra of nmrshiftdb2 (https://nmrshiftdb.nmr.uni-koeln.de, nmrshiftdb2 Database License).
A spectrum that names a program (a HOSE-code, ACD/Labs or CSEARCH prediction, a quantum-chemical calculation) is
calculated and left out: only measured spectra are kept. No structure is stored; a compound is found by its InChIKey
(``reactionnmr.reported``).

The table: ``{"compounds": {first block of the InChIKey: [[rest of the key, nmrshiftdb2 id, nucleus, solvent,
shifts]]}}``. ``solvent`` is the app's name for it, the file's own words for one the app has no name for, "" when the
record gives none (most do not). ``shifts`` is one string, highest first: a 13C shift with the letter of its carbon
type where the record has one (s, d, t, q: C, CH, CH2, CH3) and ``*n`` for n carbons at one shift ("128.9d*2"); a 1H
shift with ``*n`` for n hydrogens.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_fluorine_ranges import sd_records  # noqa: E402

from reactionnmr.processing import normalize_solvent  # noqa: E402

TARGET = ROOT / "src" / "reactionnmr" / "data" / "reported_shifts.zip"
CALCULATED = ("Program", "NMRProgram")   # a spectrum named under either was calculated, not measured
NO_SOLVENT = {"unreported", "unknown", ""}
KNOWN = {"chloroform", "dimethylsulfoxide", "methanol", "water", "acetone", "benzene", "acetonitrile", "pyridine",
         "dichloromethane", "tetrahydrofuran", "toluene", "dimethylformamide"}


def indexed(value: str) -> dict:
    """``"0:Chloroform-D1 (CDCl3) 1:Unreported"`` -> ``{0: "Chloroform-D1 (CDCl3)", 1: "Unreported"}``."""
    parts = re.split(r"(?:^|\s)(\d+):", value or "")
    return {int(parts[place]): parts[place + 1].strip() for place in range(1, len(parts) - 1, 2)}


def solvent(words: str) -> str:
    if words.strip().lower() in NO_SOLVENT:
        return ""
    if "+" in words:   # a mixture: its shifts are not those of either solvent
        return words.strip().lower()
    formula = re.search(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$", words)
    tries = [words, words.split("(")[0], *(formula.group(1).split(",") if formula else [])]
    for text in tries:
        for spelled in (text, re.sub(r"-d\d+\b", "", text, flags=re.I).replace("sulph", "sulf").replace("Pyridin", "Pyridine").replace("Pyridinee", "Pyridine")):
            name = normalize_solvent(spelled)
            if name in KNOWN:
                return name
    return words.strip().lower()


def shifts(value: str, nucleus: str) -> str:
    """The record's ``shift;intensity and type;atom|...`` as the table's string; "" when no shift can be read."""
    seen = Counter()
    for entry in value.split("|"):
        fields = entry.split(";")
        try:
            ppm = round(float(fields[0]), 2)
        except ValueError:
            continue
        letter = fields[1][-1:].lower() if nucleus == "13C" and len(fields) > 1 and fields[1][-1:].upper() in "SDTQ" else ""
        seen[(ppm, letter)] += 1
    return " ".join(f"{ppm:g}{letter}" + (f"*{count}" if count > 1 else "") for (ppm, letter), count in sorted(seen.items(), reverse=True))


def table(sd_file) -> dict:
    compounds, spectra, calculated = {}, Counter(), 0
    for _, tags in sd_records(sd_file):
        key = (tags.get("INChI key") or "").strip()
        if not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
            continue
        programs = [indexed(tags.get(name, "")) for name in CALCULATED]
        solvents = indexed(tags.get("Solvent", ""))
        for name, value in tags.items():
            found = re.fullmatch(r"Spectrum (1H|13C) (\d+)", name)
            if not found:
                continue
            nucleus, index = found.group(1), int(found.group(2))
            if any(program.get(index) for program in programs):
                calculated += 1
                continue
            text = shifts(value, nucleus)
            row = [key[15:], tags.get("nmrshiftdb2 ID", "").strip(), nucleus, solvent(solvents.get(index, "")), text]
            rows = compounds.setdefault(key[:14], [])
            if text and not any(other[0] == row[0] and other[2:] == row[2:] for other in rows):
                rows.append(row)
                spectra[nucleus] += 1
    return {"source": "measured 1H and 13C spectra of nmrshiftdb2 (nmrshiftdb2 Database License); calculated spectra left out, no structures",
            "made": date.today().isoformat(), "spectra": dict(spectra), "calculated_left_out": calculated,
            "compounds": dict(sorted(compounds.items()))}


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    built = table(argv[1])
    text = json.dumps(built, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    with zipfile.ZipFile(TARGET, "w", zipfile.ZIP_LZMA) as archive:
        archive.writestr(zipfile.ZipInfo("reported_shifts.json", (2026, 1, 1, 0, 0, 0)), text)   # a fixed date: the same table gives the same file
        archive.writestr(zipfile.ZipInfo("provenance.json", (2026, 1, 1, 0, 0, 0)),
                         json.dumps({"sd_sha256": hashlib.sha256(Path(argv[1]).read_bytes()).hexdigest(),
                                     "table_sha256": hashlib.sha256(text).hexdigest(), "made": built["made"]}))
    with_solvent = sum(1 for rows in built["compounds"].values() for row in rows if row[3])
    print(f"{len(built['compounds'])} compounds, spectra {built['spectra']}, {with_solvent} with a solvent, "
          f"{built['calculated_left_out']} calculated spectra left out; {TARGET.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
