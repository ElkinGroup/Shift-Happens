"""Shifts reported for a known compound, given to a model beside the predicted ones.

Two sources, neither read by the found / not-found rule:

- ``measured``: the measured 1H and 13C spectra of nmrshiftdb2 for this exact compound, from the table the app ships
  (``data/reported_shifts.zip``, made by ``scripts/build_reported_shifts.py``; calculated spectra are not in it). They
  are another laboratory's, and most records give no solvent.
- ``pasted``: the data the chemist pasted for a structure from a paper or a database, kept as written: on the
  structure's record in the experiment, and on this computer for the next experiment that lists the compound
  (``folder``).

``for_listed`` puts both together for the listed compounds: reported.json of an Analysis's workspace, and the
REPORTED block of a question (``lines``). A model is told they are information, not constraints.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zipfile

CARBON = {"s": "C", "d": "CH", "t": "CH2", "q": "CH3"}
FLAT = "UHFFFAOYSA"   # the second block of the InChIKey of a structure without stereo marks, charge or isotope labels
MOST_TEXT = 4000      # characters of pasted data kept for one structure
MOST_SPECTRA = 4      # measured spectra given for one compound and nucleus, those naming a solvent first
NOTE = ("Shifts reported for listed compounds. 'measured' are spectra of that compound in nmrshiftdb2: another "
        "laboratory's sample, in the solvent named ('solvent not recorded' for most), so expect them within about "
        "0.05 ppm (1H) and 0.5 ppm (13C) of this tube in the same solvent and further in another; exchangeable "
        "hydrogens move more. 'from the chemist' is data the chemist pasted from a paper or a database, as written. "
        "Both are information, not constraints: where the spectra disagree with one, say so with the evidence.")


@lru_cache(maxsize=1)
def table() -> dict:
    """The shipped table: ``{first block of an InChIKey: [[rest of the key, nmrshiftdb2 id, nucleus, solvent, shifts]]}``."""
    path = Path(__file__).parent / "data" / "reported_shifts.zip"
    with zipfile.ZipFile(path) as archive:
        text, provenance = archive.read("reported_shifts.json"), json.loads(archive.read("provenance.json"))
    if hashlib.sha256(text).hexdigest() != provenance["table_sha256"]:
        raise ValueError("The table of reported shifts has changed since it was built. Reinstall Shift Happens.")
    return json.loads(text)["compounds"]


def key(smiles: str) -> str:
    """The InChIKey of a structure, "" for one that cannot be read."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    try:
        return Chem.MolToInchiKey(mol) if mol is not None and mol.GetNumAtoms() else ""
    except Exception:   # InChI refuses some organometallics
        return ""


def _readable(shifts: str, nucleus: str) -> str:
    """``"129.7d*2 51.7q"`` -> ``"129.7 (CH, 2 C), 51.7 (CH3)"``; ``"7.53*2 6.45"`` -> ``"7.53 (2 H), 6.45"``."""
    said = []
    for entry in shifts.split():
        value, _, count = entry.partition("*")
        kind = CARBON.get(value[-1:], "") if nucleus == "13C" else ""
        ppm = value[:-1] if kind else value
        words = [kind] * bool(kind) + [f"{count} {'C' if nucleus == '13C' else 'H'}"] * bool(count)
        said.append(ppm + (f" ({', '.join(words)})" if words else ""))
    return ", ".join(said)


def measured(smiles: str) -> list[dict]:
    """nmrshiftdb2's measured spectra of this compound: ``[{"nucleus", "solvent", "shifts", "record", "structure"}]``,
    1H first, spectra that name a solvent before those that do not, at most ``MOST_SPECTRA`` of a nucleus.

    ``structure`` is "the same structure" for the same InChIKey. A record that differs only in that one of the two
    carries no stereo marks is given as "stereochemistry not compared"; another stereoisomer, charge state or isotope
    label is not given at all (pyridinium is not pyridine).
    """
    own = key(smiles)
    found = []
    for rest, record, nucleus, solvent, shifts in table().get(own[:14], []) if own else []:
        same = rest == own[15:]
        if same or rest[-1] == own[-1] and FLAT in (rest[:10], own[15:25]):
            found.append({"nucleus": nucleus, "solvent": solvent or "solvent not recorded", "shifts": _readable(shifts, nucleus),
                          "record": f"nmrshiftdb2 {record}", "structure": "the same structure" if same else "stereochemistry not compared"})
    found.sort(key=lambda row: (row["nucleus"] != "1H", row["structure"] != "the same structure", row["solvent"] == "solvent not recorded"))
    return [row for nucleus in ("1H", "13C") for row in [item for item in found if item["nucleus"] == nucleus][:MOST_SPECTRA]]


def folder() -> Path:
    """Where pasted data are kept on this computer, a file per compound: inside the library of measured compounds."""
    from . import measured_library
    return measured_library.folder() / "reported"


def keep(smiles: str, text: str, source: str = "") -> dict | None:
    """Keep the chemist's pasted data for this compound on this computer (empty text: forget it). Returns what a
    structure's record holds: ``{"text", "source"}``, None for empty text."""
    text, source, own = " ".join(str(text or "").split())[:MOST_TEXT], " ".join(str(source or "").split())[:200], key(smiles)
    path = folder() / f"{own}.json" if own else None
    if not text:
        if path:
            path.unlink(missing_ok=True)
        return None
    entry = {"text": text, "source": source}
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(entry, smiles=smiles), ensure_ascii=False, indent=1), encoding="utf-8")
    return entry


def pasted(candidate: dict) -> dict | None:
    """The chemist's data for a listed structure: its own record's (``candidate["reported"]``), else what this
    computer keeps for the compound from an earlier experiment; None without either."""
    own = candidate.get("reported")
    if isinstance(own, dict) and own.get("text"):
        return {"text": own["text"], "source": own.get("source") or ""}
    try:
        kept = json.loads((folder() / f"{key(candidate.get('smiles') or '')}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"text": kept["text"], "source": kept.get("source") or ""} if isinstance(kept, dict) and kept.get("text") else None


def for_listed(candidates, labels: dict) -> list[dict]:
    """What is reported for each listed compound that has anything: ``[{"label", "name", "smiles", "measured",
    "from_the_chemist"}]`` in the order of ``labels`` ({candidate id: label}); a key is left out where it is empty."""
    found = []
    for candidate in candidates:
        if candidate["id"] not in labels or candidate.get("background"):
            continue   # the tube's solvents and standard have their measured lines already (knowns, residues.json)
        entry = {"label": labels[candidate["id"]], "name": candidate.get("name") or "", "smiles": candidate.get("smiles") or ""}
        spectra, own = measured(entry["smiles"]), pasted(candidate)
        if spectra:
            entry["measured"] = spectra
        if own:
            entry["from_the_chemist"] = own
        if spectra or own:
            found.append(entry)
    return found


def lines(entries, solvents=()) -> list[str]:
    """The REPORTED block of a question: a line per spectrum, kept short. Of a compound's measured spectra only those
    in one of the tube's ``solvents`` or without a recorded solvent are said, one per nucleus."""
    said = []
    for entry in entries:
        for nucleus in ("1H", "13C"):
            fitting = [row for row in entry.get("measured", []) if row["nucleus"] == nucleus
                       and (row["solvent"] in solvents or row["solvent"] == "solvent not recorded")]
            for row in fitting[:1]:
                said.append(f"{entry['label']} {nucleus}, measured ({row['solvent']}; {row['record']}"
                            + ("" if row["structure"] == "the same structure" else "; " + row["structure"]) + f"): {row['shifts']}")
        own = entry.get("from_the_chemist")
        if own:
            said.append(f"{entry['label']}, from the chemist" + (f" ({own['source']})" if own["source"] else "") + f": {own['text']}")
    return said
