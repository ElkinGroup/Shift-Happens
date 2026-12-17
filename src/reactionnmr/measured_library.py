"""The library: compounds the chemist has confirmed, each kept with the shifts measured for it.

An entry is one compound in one solvent: its structure and the 13C and 1H shifts of the atoms whose signals the
confirming analysis saw (the HSQC, 13C and HMBC peaks that the found / not-found rule gave to the compound). When the
same compound is listed in a later analysis in the same solvent, ``with_library`` puts those shifts in place of the
predicted ones, with the small width a measured shift moves between tubes (``WIDTH_PPM``), so the compound is looked
for where it was seen and not within the error of a prediction. Atoms without a measured signal keep their prediction.

The library is a folder of JSON files on this computer (``folder``). No analysis, backup or export copies an entry;
a later analysis holds only the shifts it used and the name of the analysis they came from.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

from . import APP_NAME
from .models import new_id, timestamp
from .processing import normalize_solvent

METHOD = "measured-library-v1"
WIDTH_PPM = {"1H": .03, "13C": .2}   # how far a neutral compound's measured shift moved between tubes in one solvent
MIXED_WIDTH_PPM = {"1H": .15, "13C": 1.}   # ...and in a mixed medium (a protio reaction solvent far above the standard)
SOURCE_KIND = "measured-library"
FEWEST = 2   # signals of an HSQC or 13C spectrum an entry needs: a compound is not recognised by one peak


def folder() -> Path:
    """Where the entries are kept: the per-user data folder of this computer, which is not synced or roamed."""
    chosen = os.environ.get("SHIFT_HAPPENS_LIBRARY")
    if chosen:
        return Path(chosen)
    from PySide6.QtCore import QStandardPaths
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / APP_NAME / "library"


_READ = {}   # folder -> (what its files looked like, the entries): the window asks for the library on every refresh


def read(directory: Path | None = None) -> list[dict]:
    """Every entry in the library, oldest first; a file that cannot be read is skipped."""
    directory = directory or folder()
    try:   # one directory listing gives every file's size and time: the library is asked for on every refresh
        with os.scandir(directory) as listing:
            files = sorted((item.name, item.stat().st_mtime_ns, item.stat().st_size) for item in listing if item.name.endswith(".json"))
    except OSError:
        return []
    if _READ.get(str(directory), (None, None))[0] == files:
        return deepcopy(_READ[str(directory)][1])
    entries = []
    for path in (directory / name for name, _, _ in files):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(entry, dict) and entry.get("method") == METHOD and entry.get("identity_key"):
            entries.append(entry)
    entries.sort(key=lambda entry: entry.get("stored_at", ""))
    _READ[str(directory)] = (files, deepcopy(entries))
    return entries


def save(entry: dict, directory: Path | None = None) -> Path:
    directory = directory or folder()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{entry['id']}.json"
    path.write_text(json.dumps(entry, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def remove(entry_id: str, directory: Path | None = None) -> None:
    ((directory or folder()) / f"{entry_id}.json").unlink(missing_ok=True)


def carried_solvent(reaction, solvent):
    """The reaction solvent an aliquot carries into the tube, when the scheme names one other than the NMR solvent."""
    carried = normalize_solvent((reaction or {}).get("reaction_solvent") or (reaction or {}).get("solvent"))
    return carried if carried and carried != solvent else None


def find(entries, molecule, solvent, carried=None):
    """The newest entry for this structure in this NMR solvent and with this carried reaction solvent; None without one."""
    fitting = [entry for entry in entries if entry["identity_key"] == (molecule or {}).get("identity_key")
               and entry.get("solvent") == solvent and entry.get("carried_solvent") == carried]
    return fitting[-1] if fitting else None


def _hydrogens(molecule, source):
    """{parent heavy-atom ID: its hydrogens' atom IDs in the order of their predicted shifts}."""
    from .multispectral import _expanded

    expanded, lookup = _expanded(molecule)
    if expanded is None:
        return {}
    names = {index: identifier for identifier, index in lookup.items()}
    found = {}
    for row in (source or {}).get("bundle", {}).get("resonances", {}).get("1H", []):
        shift = row.get("predicted_shift_ppm", row.get("shift_ppm"))
        for identifier in row.get("atom_ids", []):
            index = lookup.get(identifier)
            if index is not None and isinstance(shift, (int, float)) and expanded.GetAtomWithIdx(index).GetAtomicNum() == 1:
                parent = names[expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()]
                found.setdefault(parent, []).append((float(shift), identifier))
    return {parent: [identifier for _, identifier in sorted(values)] for parent, values in found.items()}


def measure(captured, screen, candidate_id, analysis_name=""):
    """An entry from what this analysis measured for one compound; None when the rule gave it fewer than ``FEWEST`` HSQC or 13C peaks.

    ``row["distinct"]["assigned"]`` lists the peaks the found / not-found rule gave to the compound's signals. An
    HSQC peak gives the shift of its carbon and of the hydrogens on it, a 13C or HMBC peak the shift of its carbon;
    a carbon seen in more than one spectrum takes the mean.
    """
    from rdkit import Chem
    from . import joint_fit
    from .multispectral import hc_signals, hmbc_carbon_signals

    row = next((row for row in screen.get("results", []) if row["candidate_id"] == candidate_id), None)
    candidate = next((item for item in captured["candidates"] if item["id"] == candidate_id), None)
    assigned = ((row or {}).get("distinct") or {}).get("assigned") or []
    molecule = captured["molecules"].get((candidate or {}).get("molecule_id"))
    if not assigned or not molecule:
        return None
    index = {identifier: position for position, identifier in enumerate(molecule.get("atom_ids") or [])}
    experiments = {experiment["id"]: experiment for experiment in captured["experiments"]}
    carbons, protons, solvent, used, hydrogens, deciding = {}, {}, None, [], {}, 0
    for item in assigned:
        experiment = experiments.get(item["experiment_id"])
        source = captured["sources_by_experiment"].get(item["experiment_id"], {}).get(candidate_id)
        if not experiment or not source:
            continue
        if item["kind"] == "13C":
            table = [([signal["ppm"]], signal["atom_ids"], []) for signal in joint_fit.carbon_signals(
                source.get("bundle", {}).get("resonances", {}).get("13C", []), set())]
        elif item["kind"] == "HMBC":
            table = [(position, atoms, []) for position, atoms in hmbc_carbon_signals(molecule, source, atoms=True)]
        elif item["kind"] in ("HSQC", "HMQC"):
            table = hc_signals(molecule, source, atoms=True)
        else:
            continue
        atoms = next((entry for entry in table if all(abs(a - b) < 1e-6 for a, b in zip(entry[0], item["position"]))), None)
        if atoms is None:
            continue
        solvent = solvent or normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
        used.append(experiment.get("name") or item["kind"])
        deciding += item["kind"] != "HMBC"
        hydrogens = hydrogens or _hydrogens(molecule, source)
        for identifier in atoms[1]:
            if identifier in index:
                carbons.setdefault(index[identifier], []).append(float(item["peak"][-1]))
        for identifier in atoms[2]:
            protons[identifier] = float(item["peak"][0])
    if deciding < FEWEST or not solvent:
        return None
    mol = Chem.MolFromMolBlock(molecule.get("molblock") or "", removeHs=False)
    return {
        "method": METHOD, "id": new_id(), "identity_key": molecule["identity_key"], "name": candidate.get("name", ""),
        "smiles": candidate.get("smiles"), "molblock": molecule["molblock"], "charged": bool(mol is not None and Chem.GetFormalCharge(mol)),
        "solvent": solvent, "carried_solvent": carried_solvent(captured.get("reaction"), solvent),
        "carbons": {str(position): round(sum(values) / len(values), 3) for position, values in sorted(carbons.items())},
        # per carbon, one value for each of its hydrogens in the order of their predicted shifts; None where not seen
        "hydrogens": {str(index[parent]): [None if identifier not in protons else round(protons[identifier], 4) for identifier in ordered]
                      for parent, ordered in hydrogens.items() if parent in index and any(identifier in protons for identifier in ordered)},
        "from_analysis": analysis_name, "from_spectra": sorted(set(used)), "stored_at": timestamp()}


def storable(row):
    """The peaks a comparison gave to a compound in an HSQC or 13C spectrum: what an entry is recognised by later."""
    return [item for item in ((row or {}).get("distinct") or {}).get("assigned", []) if item["kind"] in ("HSQC", "HMQC", "13C")]


def keep(store, candidate_id, directory: Path | None = None):
    """Store what the analysis's current comparison measured for one compound, in place of an older entry for the
    same compound and solvent. Returns the entry; None when the comparison gave the compound too few peaks."""
    from .screening_workflow import capture_screen_inputs, compute_screen

    captured = capture_screen_inputs(store, library=read(directory))
    analysis = (store.list("analysis") or [{}])[-1]
    entry = measure(captured, compute_screen(store, captured), candidate_id, analysis_name=analysis.get("name") or Path(store.path).stem)
    if entry:
        for older in read(directory):
            if all(older.get(key) == entry[key] for key in ("identity_key", "solvent", "carried_solvent")):
                remove(older["id"], directory)
        save(entry, directory)
    return entry


def _measured(row, value, width):
    row.update(predicted_shift_ppm=row["shift_ppm"], shift_ppm=round(float(value), 4), uncertainty_ppm=width,
               shift_q05_ppm=round(value - 1.645 * width, 4), shift_q95_ppm=round(value + 1.645 * width, 4), measured=True)


def apply(source, molecule, entry, widths=None):
    """A copy of a compound's prediction with the entry's measured shifts in place of the predicted ones.

    The entry's atoms are matched to this analysis's drawing of the structure by its bonds, so the two need not list
    their atoms in the same order. A resonance takes a measured shift only when every atom it stands for has one;
    it then carries ``measured`` and the width a measured shift moves between tubes. An ion keeps the nominal
    prediction error as its width: the one ion measured in several tubes moved up to 0.10 ppm (1H) and 1.0 ppm (13C).
    Returns the source unchanged when the structures cannot be matched or nothing applies.
    """
    from rdkit import Chem
    from .multispectral import PATTERN_UNITS

    later = Chem.MolFromMolBlock((molecule or {}).get("molblock") or "", removeHs=False)
    stored = Chem.MolFromMolBlock(entry.get("molblock") or "", removeHs=False)
    ids = (molecule or {}).get("atom_ids") or []
    if later is None or stored is None or later.GetNumAtoms() != stored.GetNumAtoms() or len(ids) != later.GetNumAtoms():
        return source
    match = later.GetSubstructMatch(stored, useChirality=True) or later.GetSubstructMatch(stored)
    if len(match) != later.GetNumAtoms():
        return source
    widths = widths or (PATTERN_UNITS if entry.get("charged") else WIDTH_PPM)
    carbon = {ids[match[int(position)]]: value for position, value in entry.get("carbons", {}).items()}
    ordered = _hydrogens(molecule, source)
    proton = {}
    for position, values in entry.get("hydrogens", {}).items():
        atoms = ordered.get(ids[match[int(position)]], [])
        if len(atoms) == len(values):
            proton.update({identifier: value for identifier, value in zip(atoms, values) if value is not None})
    measured, changed = deepcopy(source), 0
    resonances = measured.get("bundle", {}).get("resonances", {})
    for nucleus, values in (("13C", carbon), ("1H", proton)):
        for row in resonances.get(nucleus, []):
            atoms = row.get("atom_ids") or []
            if atoms and all(identifier in values for identifier in atoms) and isinstance(row.get("shift_ppm"), (int, float)):
                _measured(row, sum(values[identifier] for identifier in atoms) / len(atoms), widths[nucleus])
                changed += 1
    if not changed:
        return source
    measured.update(id=f"{source['id']}:{entry['id']}", source_kind=SOURCE_KIND,
                    library_entry={"id": entry["id"], "from_analysis": entry.get("from_analysis", ""), "stored_at": entry.get("stored_at", ""),
                                   "solvent": entry.get("solvent"), "carried_solvent": entry.get("carried_solvent"), "resonances": changed})
    return measured


def with_library(sources, candidates, molecules, solvent, carried, entries, widths=None):
    """``sources`` ({compound ID: prediction}) with measured shifts put in for every compound the library holds in this solvent.
    ``widths``: how far a measured shift may have moved (``WIDTH_PPM`` by default; ``MIXED_WIDTH_PPM`` in a mixed medium)."""
    if not entries:
        return sources
    result = dict(sources)
    for candidate in candidates:
        source = sources.get(candidate["id"])
        molecule = molecules.get(candidate.get("molecule_id"))
        entry = find(entries, molecule, solvent, carried) if source and molecule else None
        if entry:
            result[candidate["id"]] = apply(source, molecule, entry, widths)
    return result
