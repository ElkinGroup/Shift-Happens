"""The tubes of one reaction and the amount of each listed compound in each of them.

A tube is the set of spectra that share a ``sample_id``; the workbench calls it a timepoint. Every tube's spectra can
be compared with the listed compounds (``screening_workflow.capture_screen_inputs(store, sample_id=...)``). A tube
whose role is "starting material" is a clean sample of one compound: it has no amounts, and what its spectra measure
for that compound is used in place of the predicted shifts when the other tubes are compared (``keep_reference``),
by the rule of the library of measured compounds. A starting (t0) tube is the reaction mixture before it reacted.
A tube whose role is "reference" (an aliquot of a sibling run, an isolated compound) is read by the Claude modes alone:
it is no tube of this reaction (``tubes`` leaves it out), so it is never compared, measured or shown as a timepoint.
Amounts come from ``amounts.measure`` on each tube's 1H spectrum, for the compounds that are there: in the
starting tube what the scheme says was charged, in a later tube what the ranking supports (a listed compound the
spectra do not support would otherwise claim the peaks of one that is present). Each compound's predicted proton signals are
placed on the peaks its atoms are assigned to in the tube (``_follow_assignments``), else on the observed peaks
(through its HSQC match where the tube has an HSQC), integrated per hydrogen and divided by that of the compound the
chemist sets to 1.

Beside the amounts, each tube is compared with the next (``tube_changes``): which signals changed by the same factor,
which are new or gone, and how much signal was lost and gained; and the label groups of the charged reactants (a
methyl singlet, an ethyl CH2 quartet) are counted in every tube, with those that no measured compound explains.
"""
from __future__ import annotations

from html import escape

import re

import numpy as np

from . import amounts, joint_fit, tube_changes
from .models import input_hash, timestamp
from .processing import RESIDUAL_1H, RESIDUAL_13C, normalize_solvent

METHOD = "tube-amounts-v2"   # v2: without a chosen compound the ratios are relative to a compound the spectra found
REGIONS = [[6., 10.5], [.3, 6.]]   # where unassigned and lost signal are reported: aromatic/alkene, aliphatic
CARRIED_PPM = .15                  # half-width left out around a protio reaction solvent: its 13C satellites sit 0.11 ppm out at 600 MHz
ANCHOR_UNITS = 1.5                 # an HSQC match this close (in nominal prediction errors) places a 1H signal
HIDDEN = "the HSQC shows another compound's carbon at this proton shift"
UNANCHORED = "its HSQC cross-peak is not seen, or another compound predicts that peak better"
FIRST = ("chemist HSQC", "chemist 1H", "app HSQC", "app 1H")   # which assignment of an atom places its hydrogens
BY_USER = "left out by the user"


def _settings(store):
    saved = store.list("settings")
    return saved[-1] if saved else {}


def options(store):
    """The user's choices for amounts: ``standard_id`` (the compound set to 1) and ``signals``."""
    return dict(_settings(store).get("amounts") or {})


def choose(controller, **changes):
    """Save choices for amounts (see ``options``); a value of None removes the choice."""
    with controller.lock, controller.store.transaction():
        current = _settings(controller.store)
        chosen = {key: value for key, value in {**(current.get("amounts") or {}), **changes}.items() if value is not None}
        controller.store.put("settings", dict(current, amounts=chosen))
        controller.change("Choices for amounts changed")


REFERENCE_ROLE = "reference"   # a tube measured beside the reaction for the Claude modes to read, never compared
FRACTION_ROLE = "fraction"     # a group of column fractions: measured, never compared with the next tube as a later time
ROLES = ("starting material", "reaction", "after workup", FRACTION_ROLE)   # a timepoint's roles, in their default order
# The section each role files a timepoint in; a second one of a kind is "Crude 2", fractions are numbered from 1.
SECTIONS = {"reaction": "Crude", "starting material": "Clean reference", FRACTION_ROLE: "Column fraction group", "after workup": "After workup"}


def placed(record: dict, role: str) -> tuple:
    """Where a timepoint goes among the others: in the chemist's order once set, else by role and then by age."""
    return (0, record["order"], "") if "order" in record else (1, ROLES.index(role), record.get("created_at") or "")


def section_names(roles) -> list[str]:
    """The section of each timepoint, given their roles in order: "Crude", "Crude 2", "Column fraction group 1"."""
    seen, found = {}, []
    for role in roles:
        seen[role] = seen.get(role, 0) + 1
        word = SECTIONS.get(role, role)
        found.append(f"{word} {seen[role]}" if seen[role] > 1 or role == FRACTION_ROLE else word)
    return found


def sections(store) -> dict:
    """``{sample_id: section}`` of every timepoint, as the workbench orders and names them (a reference tube has none)."""
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    records = {record["sample_id"]: record for record in store.list("tube")}
    held = [experiment.get("sample_id", own) for experiment in store.list("experiment") if experiment.get("role") == "target"]
    held += [record["sample_id"] for record in store.list("lcms-run")]
    samples = [sample for sample in dict.fromkeys([own, *records, *held])
               if sample is not None and (records.get(sample) or {}).get("role") != REFERENCE_ROLE]
    roles = {sample: (records.get(sample) or {}).get("role") or "reaction" for sample in samples}
    samples.sort(key=lambda sample: placed(records.get(sample) or {}, roles[sample]))
    return dict(zip(samples, section_names(roles[sample] for sample in samples)))


def tubes(store):
    """The reaction's tubes, the starting one first: ``{"sample_id", "name", "start", "experiments"}``; reference
    tubes (``reference_tubes``) are not among them."""
    return [tube for tube in _every_tube(store) if tube["role"] != REFERENCE_ROLE]


def reference_tubes(store):
    """The tubes whose role is "reference", in the shape ``tubes`` gives."""
    return [tube for tube in _every_tube(store) if tube["role"] == REFERENCE_ROLE]


def _every_tube(store):
    analysis = (store.list("analysis") or [{}])[-1]
    records = {record["sample_id"]: record for record in store.list("tube")}
    found = {}
    for experiment in store.list("experiment"):
        if experiment.get("role") != "target":
            continue
        sample = experiment.get("sample_id", analysis.get("sample_id"))
        record = records.get(sample, {})
        found.setdefault(sample, {"sample_id": sample, "start": bool(record.get("start")), "experiments": [],
                                  "ranked": sample == analysis.get("sample_id"), "role": record.get("role") or "reaction",
                                  "compound_id": record.get("compound_id"), "created_at": record.get("created_at"),
                                  "name": record.get("name") or ("Reaction mixture" if sample == analysis.get("sample_id") else sample)}
                         )["experiments"].append(experiment)
    return sorted(found.values(), key=lambda tube: (not tube["start"], not tube["ranked"], tube["name"]))


def name_tube(controller, sample_id, name=None, start=None):
    """Name a tube or mark it as the starting (t0) tube; only one tube is the start."""
    store = controller.store
    with controller.lock, store.transaction():
        records = {record["sample_id"]: record for record in store.list("tube")}
        record = records.get(sample_id) or {"sample_id": sample_id, "created_at": timestamp()}
        if name:
            record["name"] = name
        if start is not None:
            record["start"] = bool(start)
            for other in records.values():
                if start and other["sample_id"] != sample_id and other.get("start"):
                    store.put("tube", dict(other, start=False))
        store.put("tube", record)
        controller.change("Tube described", spectra=True)


def describe(controller, sample_id, **changes):
    """Set fields of one timepoint's ``tube`` record (``name``, ``role``, ``order``, ``compound_id``), making it if
    there is none: the reaction timepoint is called "Reaction mixture" until named."""
    own = controller.analysis["sample_id"]
    with controller.lock, controller.store.transaction():
        record = next((record for record in controller.store.list("tube") if record["sample_id"] == sample_id), None)
        record = record or {"sample_id": sample_id, "start": False, "created_at": timestamp(),
                            "name": "Reaction mixture" if sample_id == own else sample_id}
        controller.store.put("tube", dict(record, **changes))
        controller.change("Timepoint described", spectra=True)


def acquired_at(store, sample_id) -> str | None:
    """When a timepoint's first spectrum was acquired (ISO 8601, from the spectra's parameters), or None."""
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    times = [(experiment.get("acquisition") or {}).get("acquired_at") for experiment in store.list("experiment")
             if experiment.get("sample_id", own) == sample_id and experiment.get("role") == "target"]
    times = sorted(time for time in times if time)
    return times[0] if times else None


def _folder(experiment) -> str:
    """The sample folder a spectrum came from ("XY-3-1-p2" of "XY-3-1-p2/1"), or its file's name."""
    return str(experiment.get("source_name") or experiment.get("name") or "").split("/")[0].strip()


def split_fractions(controller, sample_id) -> list[str]:
    """Separate samples that were added to one timepoint: when the timepoint holds one kind of spectrum from two sample
    folders (two 1H spectra, of fractions p1 and p2), each folder after the first becomes a timepoint of its own,
    named "<timepoint>: <folder>", with the same role, and the first is renamed likewise. Folders that each give
    another kind (a 1H folder and a 13C folder of one tube) stay together. Returns the folders moved."""
    store = controller.store
    own = controller.analysis["sample_id"]
    spectra = [experiment for experiment in store.list("experiment")
               if experiment.get("sample_id", own) == sample_id and experiment.get("role") == "target"]
    kinds = {}
    for experiment in spectra:
        kinds.setdefault(experiment.get("kind"), set()).add(_folder(experiment))
    if not any(len(folders) > 1 for folders in kinds.values()):
        return []
    folders = sorted({_folder(experiment) for experiment in spectra})
    record = next((record for record in store.list("tube") if record["sample_id"] == sample_id), {})
    name = record.get("name") or ("Reaction mixture" if sample_id == own else sample_id)
    role = record.get("role") or "reaction"
    describe(controller, sample_id, name=f"{name}: {folders[0]}")
    for folder in folders[1:]:
        moved = new_timepoint(controller, f"{name}: {folder}", role)
        with controller.lock, store.transaction():
            for experiment in spectra:
                if _folder(experiment) == folder:
                    store.put("experiment", dict(experiment, sample_id=moved))
            controller.change("Fractions separated", spectra=True)
    return folders[1:]


def new_timepoint(controller, name, role="reaction"):
    """A new, empty timepoint of ``role`` (``ROLES`` or "reference"); returns its id."""
    from .models import new_id
    sample_id = "tube-" + input_hash({"name": name, "at": timestamp(), "id": new_id()})[:10]
    describe(controller, sample_id, name=name.strip() or role.capitalize(), role=role)
    return sample_id


def add_tube(controller, path, name=None, start=False, notes=None):
    """Add the spectra of another tube of the same reaction (a Bruker sample folder or a spectrum file)."""
    from pathlib import Path
    from .adapters.instrument_files import read_spectra

    spectra, skipped = read_spectra(Path(path))
    if notes is not None:
        notes.extend(skipped)
    sample_id = "tube-" + input_hash({"path": str(path), "at": timestamp()})[:10]
    with controller.lock, controller.store.transaction():
        added = [controller.add_experiment(dict(payload, sample_id=sample_id), allow_related=True) for payload in spectra]
        name_tube(controller, sample_id, name or Path(path).name, start)
    return sample_id, added


def as_compared(experiment):
    """A spectrum of another tube as the comparison takes it when that tube is the one compared."""
    referenced = all(axis.get("reference_convention") for axis in experiment["axes"])
    return dict(experiment, sample_relation="same_sample", eligibility="scoring" if referenced else "annotation_only",
                eligibility_reason="" if referenced else "Reference convention has not been established")


REFERENCE = "timepoint-reference"   # what a clean starting-material tube measured for its compound


def references(store, sample_id):
    """The measured-compound entries that this experiment's clean starting-material tubes give to the comparison of
    ``sample_id``; none to the comparison of such a tube itself."""
    records = {record["sample_id"]: record for record in store.list("tube")}
    if (records.get(sample_id) or {}).get("role") == "starting material":
        return []
    return [record["entry"] for record in store.list(REFERENCE)]


def forget_references(store):
    with store.transaction():
        for record in store.list(REFERENCE):
            store.delete(REFERENCE, record["id"])


def reference_compound(store, tube, screen):
    """The compound a clean starting-material tube is a sample of: the chemist's choice, else the one compound
    charged in the scheme that the tube's own spectra find; None when neither settles it."""
    from .result_text import result

    candidates = {item["id"]: item for item in store.list("candidate") if item.get("included", True)}
    if tube.get("compound_id") in candidates:
        return tube["compound_id"]
    reaction = (store.list("reaction") or [{}])[-1]
    charged = {_canonical(text) for key in ("reactants", "reagents") for text in reaction.get(key, [])}
    names = {key: item.get("name") or key for key, item in candidates.items()}
    found = [row["candidate_id"] for row in screen.get("results", []) if row["candidate_id"] in candidates
             and _canonical(candidates[row["candidate_id"]].get("smiles")) in charged
             and result(row, names, screen.get("fragments"))[0] == "found"]
    return found[0] if len(found) == 1 else None


def keep_reference(controller, tube, captured, screen):
    """Keep what a clean starting-material tube's comparison measured for its compound; returns a sentence saying what was done."""
    from . import measured_library

    store = controller.store
    compound = reference_compound(store, tube, screen)
    if compound is None:
        return (f"{tube['name']}: the app could not tell which compound this clean sample is, so its measured shifts are not "
                "used. Choose the compound.")
    name = store.get("candidate", compound).get("name") or "the compound"
    entry = measured_library.measure(captured, screen, compound, analysis_name=tube["name"])
    if entry is None:
        return (f"{tube['name']}: fewer than {measured_library.FEWEST} HSQC or ¹³C peaks of {name} were seen, so its measured "
                "shifts are not used. An HSQC or ¹³C spectrum of the clean sample would give them.")
    # The same measurement gives the same entry, so comparing the other tubes again reuses their saved comparison.
    entry.update(stored_at=tube.get("created_at") or "", id="timepoint-" + input_hash(
        {key: entry[key] for key in ("identity_key", "solvent", "carried_solvent", "carbons", "hydrogens")} | {"sample": tube["sample_id"]})[:16])
    with controller.lock, store.transaction():
        store.put(REFERENCE, {"id": entry["id"], "sample_id": tube["sample_id"], "candidate_id": compound, "entry": entry})
    return f"{name}: the shifts measured in {tube['name']} are used when the other timepoints are compared."


def known_windows(solvent, reaction):
    """1H windows that hold no compound of interest: TMS, the residual NMR solvent and a protio reaction solvent."""
    windows = [[-.05, .05]]
    if solvent in RESIDUAL_1H:
        windows.append([RESIDUAL_1H[solvent] - .05, RESIDUAL_1H[solvent] + .05])
    carried = normalize_solvent((reaction or {}).get("reaction_solvent") or (reaction or {}).get("solvent"))
    if carried != solvent and carried in RESIDUAL_1H:   # an aliquot carries it: a large signal with 13C satellites
        windows.extend([ppm - CARRIED_PPM, ppm + CARRIED_PPM] for ppm in _protio_ppm(carried, solvent))
    return windows


def _protio_ppm(carried, solvent) -> list:
    """Where the C-H signals of a protio solvent lie in an NMR solvent, from the table of measured shifts
    (``common_impurities``): methanol in CDCl3 is at 3.49 ppm, not at the 3.31 of CD3OD's own residual line. An O-H
    signal moves with the sample and is left in. Empty when the table lacks the solvent or the NMR solvent."""
    from .common_impurities import library
    for compound in library()["compounds"]:
        if normalize_solvent(compound["name"]) == carried:
            return [sum(signal["regions_ppm"][solvent]) / 2 for signal in compound["signals"]
                    if signal["environment"] != "OH" and solvent in signal["regions_ppm"]]
    return []


def _hsqc(store, experiment, sources, candidates, molecules, tolerances):
    """(cross-peak positions, anchors per candidate) from a tube's HSQC or HMQC; empty without one."""
    from .multispectral import PATTERN_UNITS, hc_signals, pattern_match, scan_hc

    if experiment is None:
        return [], {}
    scan = scan_hc(experiment, [store.read_array(axis["values_hash"]) for axis in experiment["axes"]],
                   store.read_array(experiment["data_hash"]), tolerances)
    solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
    peaks = [peak["positions"] for peak in scan["peaks"]
             if not (solvent in RESIDUAL_13C and abs(peak["positions"][0] - RESIDUAL_1H[solvent]) <= .06
                     and abs(peak["positions"][1] - RESIDUAL_13C[solvent]) <= 1.)]
    units = np.array([PATTERN_UNITS["1H"], PATTERN_UNITS["13C"]])

    def apart(a, b):
        return float(np.sqrt((((np.array(a) - np.array(b)) / units) ** 2).sum()))

    predicted = {identifier: hc_signals(molecules.get(next(item for item in candidates if item["id"] == identifier).get("molecule_id")), source)
                 for identifier, source in sources.items()}
    anchors = {}
    for identifier, signals in predicted.items():
        others = [signal for other, values in predicted.items() if other != identifier for signal in values]
        # A cross-peak places a compound's proton signal when it is close and no other compound predicts that peak better.
        anchors[identifier] = [(signal[0], peak[0]) for signal, peak in (pattern_match(signals, peaks, units) or {}).get("assignments", [])
                               if apart(signal, peak) <= ANCHOR_UNITS and not any(apart(other, peak) < apart(signal, peak) for other in others)]
    return peaks, anchors


def _outranked(records, hsqc_ids, standards=()) -> set:
    """Ids of the app's HSQC assignments that lose their cross-peak to another compound's app assignment of it.

    The comparison can give one cross-peak to several compounds; established for all of them, it is no compound's
    alone (``amounts.clean_signals``), and in a crude the internal standard's 2 H, shared so with an amide's ortho H,
    left the standard no signal and the tube no amounts. The cross-peak is established for a listed internal standard
    (``standards``), which is charged into every tube (another crude's standard lost its 2 H to a listed compound the
    analyst did not find there), else for the compound whose prediction is closer (``_hsqc``'s rule)."""
    from .multispectral import PATTERN_UNITS
    units = np.array([PATTERN_UNITS["1H"], PATTERN_UNITS["13C"]])
    by_peak = {}
    for record in records:
        if record["by"] == "app" and record["experiment_id"] in hsqc_ids and record["peak"].get("ppm2") is not None:
            by_peak.setdefault((round(record["peak"]["ppm"], 4), round(record["peak"]["ppm2"], 3)), []).append(record)
    outranked = set()
    for (h, c), named in by_peak.items():
        if len({record["candidate_id"] for record in named}) < 2:
            continue
        apart = {record["id"]: float(np.sqrt((((np.array(record.get("predicted") or (np.inf, np.inf), float) - (h, c)) / units) ** 2).sum()))
                 for record in named}
        best = min(named, key=lambda record: (record["candidate_id"] not in standards, apart[record["id"]]))["candidate_id"]
        outranked |= {record["id"] for record in named if record["candidate_id"] != best}
    return outranked


def _follow_assignments(groups, records, molecule, hsqc_ids, outranked=()):
    """A compound's predicted proton groups placed where its assignments in this tube put their atoms, so that each
    ratio window sits on the peak its marker points to and every assigned peak has a window.

    ``records``: the compound's assignments (``assignments.listing`` form) in the tube's 1H spectrum and HSQC
    (``hsqc_ids``). Each hydrogen goes by its atom's first assignment in ``FIRST`` order. The app's 1H match of a
    multiplet that holds the atoms of more than one group places none of them: the comparison merges close predicted
    signals into one match, and it put an internal standard's 2 H and 1 H, predicted 0.15 ppm apart, on one peak.
    A group whose hydrogens go to different peaks is split, its hydrogens counted out to each part; each placed part
    carries ``assigned_ppm`` (the peak's 1H shift; a cross-peak's 1H axis) and ``assigned_by`` ("HSQC" for a
    cross-peak, which the tube's HSQC rule counts as established, else "assignment"), and ``contested`` when the
    cross-peak went to another compound (its id is in ``outranked``). The rest keep the prediction.
    """
    from .assignments import drawn_atoms
    if not records:
        return groups
    try:
        atoms = [[drawn_atoms(molecule, [hydrogen])[0] for hydrogen in group["atom_ids"]] for group in groups]
    except (ValueError, TypeError, KeyError):   # predicted for another drawing of the compound: no atom to match
        return groups
    group_of = {atom: index for index, held in enumerate(atoms) for atom in held}

    def rank(record):
        return FIRST.index(f"{record['by']} {'HSQC' if record['experiment_id'] in hsqc_ids else '1H'}")
    placed = {}
    for record in sorted(records, key=rank):
        if rank(record) == FIRST.index("app 1H") and len({group_of[atom] for atom in record["atom_ids"] if atom in group_of}) > 1:
            continue
        contested = record["id"] in outranked
        for atom in record["atom_ids"]:
            placed.setdefault(atom, (float(record["peak"]["ppm"]), "HSQC" if record["experiment_id"] in hsqc_ids and not contested else "assignment",
                                     contested))
    split = []
    for group, held in zip(groups, atoms):
        parts = {}
        for hydrogen, atom in zip(group["atom_ids"], held):
            parts.setdefault(placed.get(atom), []).append(hydrogen)
        for place, hydrogens in parts.items():
            part = dict(group, atom_ids=hydrogens, protons=group["protons"] * len(hydrogens) / len(group["atom_ids"]))
            if place:
                part["assigned_ppm"], part["assigned_by"], part["contested"] = place
            split.append(part)
    return split


def _last_screen(store, sample_id):
    """The comparison a tube's last analysis saved (``headless.LAST_SCREEN``), whose matches are its app assignments."""
    from .headless import LAST_SCREEN
    last = store.list(LAST_SCREEN, id=sample_id)
    return store.last("spectral-screen", id=last[-1]["screen_id"]) if last else None


def gather(store, screen=None, before=None, standard_id=None):
    """Everything the amounts depend on, read in one transaction, with a key that changes when any of it does.
    ``screen``: the analysis's own comparison (``screening_workflow.saved_screen``) when the caller has it already;
    looked up when None. ``before`` (a sample id) and ``standard_id`` are the balance's (``balance``): that timepoint
    is read as the start tube whatever its role, and that compound is measured in every tube."""
    from rdkit import Chem
    from .assignments import from_screen, listing
    from .multispectral import hc_kind
    from .processed_spectra import effective_experiment
    from .result_text import result as result_of, speaks_for
    from .screening_workflow import _sources_for_experiment, expected_sources, saved_screen
    from .spectral_screen import DEFAULT_TOLERANCES

    with store.reading():   # read only: waits for no write the analysis child holds
        candidates = [item for item in store.list("candidate") if item.get("included", True)]
        predictions = store.list("prediction", status="completed")
        references = store.list("literature-reference")
        molecules = {item["id"]: item for item in store.list("molecule")}
        reaction = (store.list("reaction") or [{}])[-1]
        chosen = options(store) if not standard_id else dict(options(store), standard_id=standard_id)
        charged = {_canonical(text) for key in ("reactants", "reagents") for text in reaction.get(key, [])}
        drawn = charged | {_canonical(text) for text in reaction.get("products", [])}
        # The comparison the window shows: the present one, else the last one until the next analysis. Without
        # the fallback, dismissing or drawing one compound left every found compound unmeasured.
        screen = screen or saved_screen(store)
        screens = [screen] if screen else []
        listed = {item["id"] for item in candidates}
        supported = {row["candidate_id"] for row in (screen["results"] if screen else []) if speaks_for(row)} & listed
        # the unit is never the tube's background (a solvent, a residue: THF was the unit of a crude); the standard is
        # passed apart and stays the unit whenever it is measured
        aside = {item["id"] for item in candidates if item.get("background") not in (None, "standard")}
        found = {row["candidate_id"] for row in (screen["results"] if screen else [])
                 if row["candidate_id"] in listed - aside and result_of(row, {}, screen.get("fragments"))[0] == "found"}
        # the words the screens show choose the unit: where Claude judged a compound, its word (the
        # rule's Found oxanthrone was the unit while the reply had the intended product Found and doubted oxanthrone)
        from .consult import judged_line
        for identifier in listed - aside:
            line = judged_line(store, identifier)
            if line:
                (found.add if line["word"] == "Found" else found.discard)(identifier)
        found = sorted(found)
        products = [item["id"] for item in candidates
                    if _canonical(item.get("smiles")) in {_canonical(text) for text in reaction.get("products", [])}]
        from .knowns import tube_knowns, with_measured
        in_tube = tube_knowns(store)   # the internal standard is the unit of the amounts whenever it is measured
        standards = [item["id"] for key in in_tube["standards"] for item in candidates if _canonical(item.get("smiles")) == key]
        medium = [item["id"] for item in candidates if _canonical(item.get("smiles")) in set(in_tube["solvents"])]
        from .evidence import origin
        scheme = [item["id"] for item in candidates if origin(item, in_tube) == "scheme" and item["id"] not in aside]

        def present(candidate, tube):
            """Whether this compound is measured in this tube (see the module's first lines)."""
            if tube["role"] == "starting material":   # a clean sample of one compound: nothing to give a ratio to
                return False
            if candidate["id"] == chosen.get("standard_id") or candidate["id"] in standards:
                return True
            if tube["start"]:
                return _canonical(candidate.get("smiles")) in charged if charged else True
            return candidate["id"] in supported if screens else (_canonical(candidate.get("smiles")) in drawn if drawn else True)

        tolerances = dict(DEFAULT_TOLERANCES, **_settings(store).get("screening_tolerances", {}))
        labile = {}
        for candidate in candidates:
            record = molecules.get(candidate.get("molecule_id")) or {}
            mol = Chem.MolFromMolBlock(record.get("molblock") or "", removeHs=False)
            labile[candidate["id"]] = [] if mol is None else [
                atom_id for atom, atom_id in zip(mol.GetAtoms(), record.get("atom_ids") or []) if atom.GetAtomicNum() in (7, 8, 16)]
        chemist = listing(store, screen={})
        own = (store.list("analysis") or [{}])[-1].get("sample_id")
        by_id = {item["id"]: item for item in candidates}
        gathered = []
        for tube in tubes(store):
            if tube["sample_id"] == before:
                tube = dict(tube, role="reaction", start=True)
            proton = next((e for e in tube["experiments"] if e["dimension"] == 1 and e["isotopes"] == ["1H"]), None)
            if proton is None:
                gathered.append(dict(tube, experiments=None, proton=None))
                continue
            proton = effective_experiment(store, proton)
            solvent = normalize_solvent(proton.get("solvent") or proton.get("metadata", {}).get("solvent"))
            # the standard and the reaction solvents on their measured shifts, as the comparison reads them (a predicted
            # mesitylene 0.1 ppm off left the internal standard unmeasured in a crude)
            sources = with_measured(expected_sources(candidates, predictions, references, proton), candidates, solvent,
                                    set(in_tube["standards"]) | set(in_tube["solvents"]))
            hsqc = next((e for e in tube["experiments"] if e["dimension"] == 2 and hc_kind(e) in ("HSQC", "HMQC")), None)
            hsqc = effective_experiment(store, hsqc) if hsqc else None
            predicted = {identifier: joint_fit.proton_groups(source.get("bundle", {}).get("resonances", {}).get("1H", []),
                                                            labile_parents=labile[identifier])
                         for identifier, source in sources.items()}
            # the assignments the tube's markers show: the chemist's, then the matches of its comparison (the analysis's
            # own is ``screen``; another tube's is the one its last analysis saved)
            hsqc_ids = {hsqc["id"], hsqc.get("source_experiment_id")} - {None} if hsqc else set()
            spectra = hsqc_ids | {proton["id"], proton.get("source_experiment_id")} - {None}
            own_screen = screen if tube["sample_id"] == own else _last_screen(store, tube["sample_id"])
            measured = [identifier for identifier in predicted if present(by_id[identifier], tube)]
            records = [record for record in chemist + (from_screen(store, own_screen) if own_screen else [])
                       if record["experiment_id"] in spectra and record["candidate_id"] in measured]
            outranked = _outranked(records, hsqc_ids, standards)
            gathered.append(dict(
                tube, experiments=None, proton=proton, solvent=solvent, hsqc=hsqc, windows=known_windows(solvent, reaction),
                hsqc_sources=with_measured(_sources_for_experiment(candidates, predictions, references, hsqc), candidates, solvent,
                                          set(in_tube["standards"]) | set(in_tube["solvents"])) if hsqc else {},
                predicted=predicted,   # every listed compound's signals; ``groups`` holds those measured in this tube
                residues=sorted(item["id"] for item in candidates if str(item.get("source") or "").startswith("Residue table")),
                carbons={identifier: {row["atom_ids"][0]: row["shift_ppm"] for row in source.get("bundle", {}).get("resonances", {}).get("13C", [])
                                      if row.get("atom_ids") and isinstance(row.get("shift_ppm"), (int, float))}
                         for identifier, source in sources.items()},
                groups={identifier: _follow_assignments(predicted[identifier], [record for record in records if record["candidate_id"] == identifier],
                                                        molecules.get(by_id[identifier].get("molecule_id")), hsqc_ids, outranked)
                        for identifier in measured}))
        from . import conditioning, isomers, knowns   # what names the medium's and the knowns' lines: amounts saved before a change are measured again
        key = input_hash({"method": METHOD, "amounts": amounts.METHOD, "changes": tube_changes.METHOD, "knowns": knowns.METHOD, "isomers": isomers.METHOD,
                          "conditioning": conditioning.METHOD, "chosen": chosen, "reaction": reaction,
                          "found": found, "screen": screen["id"] if screen else None, "standards": standards, "medium": medium, "scheme": scheme,
                          "candidates": [(item["id"], item.get("smiles")) for item in candidates],
                          "tubes": [{"sample_id": tube["sample_id"], "start": tube["start"], "name": tube["name"],
                                     "data": (tube["proton"] or {}).get("data_hash"), "groups": tube.get("groups"),
                                     "axis": ((tube["proton"] or {}).get("axes") or [{}])[0].get("values_hash"),
                                     "hsqc": [(tube.get("hsqc") or {}).get("data_hash")] + [axis["values_hash"] for axis in (tube.get("hsqc") or {}).get("axes", [])],
                                     "hsqc_sources": sorted((identifier, source["id"]) for identifier, source in tube.get("hsqc_sources", {}).items())}
                                    for tube in gathered], "tolerances": tolerances})
    return {"key": key, "candidates": candidates, "reaction": reaction, "chosen": chosen, "tubes": gathered,
            "molecules": molecules, "tolerances": tolerances, "found": found, "products": products,
            "standards": standards, "medium": medium, "scheme": scheme}


def _claimed_signals(store, tube) -> dict:
    """In a tube without an HSQC, each compound's signals as its claims placed them (``claims.claims``, the data-first
    flow's step 3): one signal per claimed multiplet of the typed table (``signal_table.table``), its range and the
    hydrogens the claim predicts there (a collapsed AA'BB' pair is one 4H signal), marked ``own_type`` where the claim
    is of its own type, with the area of the multiplet's fitted lines (``line_area``), which ``amounts.measure`` reads
    in place of the window's integral: a starting material's singlet on the base of other methyl lines read 0.43 per
    unit by its window and 0.31 by its fitted line, the analyst's 0.31. {} with an HSQC (its anchors place the signals) or without both records. A thiol's window at its
    predicted shifts sat on the wrong line and read six times the analysts' amount; its claim is the 7.22 line."""
    from . import claims, signal_table
    if tube.get("crosspeaks") or tube.get("proton") is None:
        return {}
    record, table = claims.claims(store, tube["sample_id"]), signal_table.table(store, tube["sample_id"])
    if not record or not table:
        return {}
    ids = {tube["proton"]["id"], tube["proton"].get("source_experiment_id")} - {None}
    items = {item["id"]: item for spectrum in table.get("spectra", []) if spectrum.get("experiment_id") in ids for item in spectrum.get("items", [])}
    found = {}
    for entry in record.get("compounds", []):
        for claim in entry.get("items", []):
            item = items.get(claim["item"])
            hydrogens = (claim.get("predicted") or {}).get("hydrogens")
            if item is None or not hydrogens or claim.get("experiment_id") not in ids:
                continue
            found.setdefault(entry["candidate_id"], []).append({
                "range_ppm": [float(value) for value in item["range_ppm"]], "hydrogens": float(hydrogens), "observed_ppm": float(item["ppm"]),
                "predicted_ppm": [claim["predicted"]["ppm"]], "located_by": "claims", "groups": 1, "item": claim["item"],
                "own_type": claim["item"] in (entry.get("own_type") or ()),
                # the claim's own fitted lines (claims._line_area), else the item's window: a tall neighbour's wing stays out
                "line_area": float(claim.get("line_area") or item.get("area") or 0.) or None})
    return found


def _compounds(tube, peaks, chosen):
    """Each compound's located signals in this tube, with the user's choices and the HSQC check applied; in a tube
    without an HSQC a compound its claims place is measured on its claimed multiplets (``_claimed_signals``)."""
    choices = (chosen.get("signals") or {}).get(tube["sample_id"], {})
    compounds = []
    for identifier, groups in tube["groups"].items():
        claimed = (tube.get("claimed") or {}).get(identifier)
        signals = ([dict(signal) for signal in claimed] if claimed else
                   amounts.locate(groups, peaks, tube["anchors"].get(identifier, ()), tube.get("edge", amounts.EDGE_PPM)))
        for signal in signals:
            if not signal["range_ppm"]:
                continue
            signal["key"] = f"{signal['observed_ppm']:.2f}"
            choice = choices.get(identifier, {}).get(signal["key"], {})
            if choice.get("baseline") == "local":
                signal["baseline"] = "local"
            if choice.get("range"):   # the chemist dragged the window's ends: integrated as drawn (``amounts.measure``)
                signal["range_ppm"], signal["set_by"] = sorted(map(float, choice["range"])), "chemist"
                signal.pop("line_area", None)
            under = amounts.carbons_under(signal["range_ppm"], tube["crosspeaks"])
            if len(under) > signal["groups"]:
                signal["carbons_under"] = under
            if choice.get("skip"):
                signal["skip"] = BY_USER
            elif tube["crosspeaks"] and signal["located_by"] != "HSQC" and choice.get("skip") is not False:
                signal["skip"] = UNANCHORED   # in a tube with an HSQC only signals it establishes are integrated
        # A signal with a second carbon under it is set aside while the compound has another signal to go by.
        for signal in signals:
            others = [other for other in signals if other is not signal and other["range_ppm"] and not other.get("skip")
                      and not other.get("carbons_under")]
            if signal.get("carbons_under") and not signal.get("skip") and others and choices.get(identifier, {}).get(
                    signal["key"], {}).get("skip") is not False:
                signal["skip"], signal["shared"] = HIDDEN, True
        compounds.append({"id": identifier, "signals": signals, "yields": identifier in set(tube.get("residues") or ())})
    return compounds


def _residual_at(store, experiment):
    """Where conditioning fitted the residual NMR solvent's 1H line in this spectrum (``knowns.conditioned``), or None."""
    from .knowns import conditioned
    return next((line["ppm"] for line in conditioned(store, experiment).get("medium", []) if line["owner"].startswith("residual")), None)


POOR_EDGE = 2.   # with broad or shouldered lines (conditioning.line_shape) the windows reach this much further
RESIDUAL_OWN_PPM = .03   # the residual NMR solvent's fitted line is taken out only this close to its tabulated shift...
RESIDUAL_MIXED_PPM = .12  # ...or this close in a mixed medium, which moves it
OWNED_HZ = 8.    # a medium line owns this far either side of its top (at least 3 widths)


def _owned(store, experiment, candidates, medium):
    """The stretches of a tube's 1H spectrum that the medium's lines own (the lines conditioning subtracted:
    ``knowns.conditioned``; each line and its foot, not its 13C satellites), ``[(low, high, owner's candidate id or
    None, owner's name)]``; the ids of the listed compounds that are medium: the reaction solvents (``medium``) and
    every listed compound conditioning took lines of (a base in excess); and the residual NMR solvent's fitted line
    ``[(ppm, height, width_hz)]``, which owns nothing but is taken out of the spectrum the integrals read
    (``_without_residual``): the residual CHCl3 sits on aromatic multiplets (7.31-7.35 with dimethylacetamide), and
    owning its stretch left a phenylboronic acid unintegrated. The fit never sees these lines, so an integral that
    reaches into a solvent's line counts the medium."""
    from . import conditioning
    from .knowns import conditioned, medium as medium_of
    residual = RESIDUAL_1H.get(normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent")))
    # the residual NMR solvent owns its stretch only where it was found on its own shift: conditioning looks for it
    # 0.15 ppm either side, and a compound's singlet there (benzene at 7.36 in CDCl3, no CHCl3 line) is no residual. In
    # a mixed medium the medium moves it (CHCl3 at 7.31-7.35 with dimethylacetamide), and its sharp line is it
    mixed = conditioning.mixed_medium(store, [experiment], {experiment["id"]: conditioning.inputs(store, experiment)})
    reach = RESIDUAL_MIXED_PPM if mixed else RESIDUAL_OWN_PPM
    lines = [line for line in conditioned(store, experiment).get("medium", [])
             if not line["owner"].startswith("residual") or (residual is not None and abs(line["ppm"] - residual) <= reach)]
    smiles = {entry["name"]: entry["smiles"] for entry in medium_of(store, experiment.get("sample_id"))}
    ids = {_canonical(item.get("smiles")): item["id"] for item in candidates}
    mhz = float((experiment.get("axes") or [{}])[0].get("frequency_mhz") or 400.)
    owned, owners, residual_lines = [], set(medium), []
    for line in lines:
        if line["owner"].startswith("residual"):
            residual_lines.append((line["ppm"], line["height"], float(line.get("width_hz") or 0.)))
            continue
        who = ids.get(_canonical(smiles.get(line["owner"])))
        if who:
            owners.add(who)
        reach = max(OWNED_HZ, 3 * float(line.get("width_hz") or 0.)) / mhz
        owned.append((line["ppm"] - reach, line["ppm"] + reach, who, line["owner"]))   # its line and foot; its 13C
        # satellites (0.55 % each) own nothing: dimethylacetamide's CH3CO satellite falls on mesitylene's CH3 window
    return owned, sorted(owners), residual_lines


def _pedestal_of(store, experiment, axis, data):
    """The medium's pedestal conditioning takes off this spectrum (``conditioning._pedestal``), on its axis: an
    integral is read over it, so a product's window under the base of a solvent's line counts the product alone."""
    from . import conditioning
    pedestal = conditioning.condition_spectrum(store, axis, data, experiment, conditioning.inputs(store, experiment)).get("pedestal")
    return pedestal if pedestal is not None and len(pedestal) == len(data) else 0.


def _without_residual(axis, data, lines, mhz):
    """``data`` with the residual NMR solvent's fitted lines (``_owned``: ppm, height, full width at half height in Hz)
    taken out, each as one Lorentzian: a compound's multiplet under it keeps its own intensity."""
    if not lines:
        return data
    x = np.asarray(axis, dtype=float)
    clean = np.asarray(data, dtype=float).copy()
    for ppm, height, width in lines:
        half = max(width, .5) / 2
        clean -= height / (1 + ((x - ppm) * mhz / half) ** 2)
    return clean


def mixture_fit(store, sample_id, screen=None) -> tuple[dict, str | None]:
    """The 1H mixture fit of one timepoint's saved comparison, ``({candidate id: mixture_fit row}, the comparison's
    id)``, for ``amounts.measure``: where a window holds another compound's signal, the fit decides."""
    from .screening_workflow import saved_screen
    screen = screen or saved_screen(store, sample_id) or {}
    return ({row["candidate_id"]: row["mixture_fit"] for row in screen.get("results", []) if row.get("mixture_fit")},
            screen.get("id"))


def measure_tube(tube, axis, data, chosen, found=(), products=(), standards=(), medium=(), scheme=(), fit=None, located=None):
    """One tube's amounts: ``amounts.measure`` with and without the chosen compound, unassigned signal and the checks.

    ``result["reference"]`` says which compound's amount is 1 and why: ``{"id", "by"}`` with ``by`` "chosen" (the
    chemist set it), "internal standard", "intended product", "largest found compound" or "largest scheme compound".
    Without a chosen compound the reference is the internal standard (``standards``: the listed standards,
    ``knowns.tube_knowns``) when its signals can be integrated, else one the spectra found (``found``: ids): the
    intended product (``products``) when it has a signal of its own, else the found compound with the largest amount;
    with none found (a 1H spectrum alone), the largest compound the scheme names or the chemist drew (``scheme``).
    Never a solvent of the reaction (``medium``) and never a structure the app's rules or a consultation proposed
    (a proposed beta-keto amide, tentative, was the unit of every amount): without
    such a compound the tube has no amounts, and says why. ``fit``: the tube's 1H mixture fit (``mixture_fit``).
    """
    from .conditioning import line_shape
    owned = tube.get("owned", ())
    # the medium is measured by its own lines: the fit runs on the spectrum conditioning took its lines from, so its
    # value for a solvent or a base in excess is near 0 and says nothing (dimethylacetamide: "fit 0.41, signals 26.39")
    fit = {key: value for key, value in (fit or {}).items() if key not in medium} or None
    # the signals are found on ``located`` (the trace before the medium's pedestal came off, as conditioning picks its
    # peaks) and integrated on ``data``: found on the pedestal-free trace, the whole-spectrum baseline of the peak finder
    # fell from 74 to 26 times the noise at 2.375 in a CH3CN-rich tube (the pedestal 200-300 Hz away lowered its chunk's
    # median), a flat stretch 34 times the noise became a peak, and an acid's CH3 was read there at 1/28 of its ArH
    spectrum = joint_fit.integrate_spectrum(axis, data if located is None else located, excluded_windows=tube["windows"])
    at = tube.get("residual_ppm", ())   # where conditioning found the residual line; None: it found none, so no reading
    shape = None if at is None else line_shape(axis, data, tube.get("solvent"), (tube["proton"].get("axes") or [{}])[0].get("frequency_mhz"),
                                               at=at if at != () else None)
    poor = bool(shape and shape["poor"])
    compounds = _compounds(dict(tube, edge=POOR_EDGE * amounts.EDGE_PPM if poor else amounts.EDGE_PPM), joint_fit.find_peaks(spectrum), chosen)
    # An overlapped window that holds a line of the listed internal standard is not decided by the joint fit:
    # a crude's window held the standard's H4 and an unlisted cation's doublet, and the fit gave that area
    # to a listed compound the analyst found absent. Such a window gives no amount and says why.
    held = [sorted(signal["range_ppm"]) for compound in compounds if compound["id"] in standards for signal in compound["signals"] if signal.get("range_ppm")]
    for compound in compounds:
        for signal in compound["signals"] if compound["id"] not in standards else ():
            if (signal.get("range_ppm") and signal.get("set_by") != "chemist" and not signal.get("skip")
                    and any(low < max(signal["range_ppm"]) and high > min(signal["range_ppm"]) for low, high in held)):
                signal["with_standard"] = True
    result = {"sample_id": tube["sample_id"], "name": tube["name"], "start": tube["start"], "line_shape": shape,
              "warnings": [] if not poor else [
                  f"The lines are {'shouldered' if shape['shoulder'] else 'broad'} ({shape['width_hz']:.1f} Hz at half height on the "
                  f"{shape['on']} line): the integration windows were widened {POOR_EDGE:g}-fold, and where lines overlap the amounts "
                  "can read low by up to 30 %."],
              "experiment_id": tube["proton"]["id"], "experiment_name": tube["proton"].get("name"),
              "quantitative": amounts.quantitative(tube["proton"].get("acquisition")), "measured": None, "plain": None}
    try:
        result["plain"] = amounts.measure(axis, data, compounds, owned=owned, located=located)
    except ValueError as error:
        result["warnings"].append(str(error))
        return result
    standard = chosen.get("standard_id")
    result["measured"], result["reference"] = None, None
    if standard and any(compound["id"] == standard for compound in compounds):
        try:
            result["measured"], result["reference"] = amounts.measure(axis, data, compounds, standard, fit, standard in standards, owned, located), {"id": standard, "by": "chosen"}
        except ValueError as error:
            result["warnings"].append(str(error))
    elif standard:
        result["warnings"].append("The compound set to 1 is not measured in this tube, so amounts "
                                  "here are relative to another compound.")
    if result["reference"] is None:
        amount = {row["id"]: row["amount"] for row in result["plain"]["rows"]
                  if row["amount"] is not None and row["amount"] > 0 and row["id"] not in medium}
        product = next((identifier for identifier in products if identifier in amount and identifier in found), None)
        # The internal standard, the intended product, else the found compounds from the largest down: the first one
        # whose signals can be integrated as the unit (a signal on a sunken baseline has no positive area).
        picks = [identifier for identifier in standards if identifier in amount]
        picks += sorted((identifier for identifier in amount if identifier in found and identifier not in picks),
                        key=lambda identifier: (identifier != product, -amount[identifier]))
        picks += sorted((identifier for identifier in amount if identifier in scheme and identifier not in picks),
                        key=lambda identifier: -amount[identifier])
        for pick in picks:
            try:
                result["measured"] = amounts.measure(axis, data, compounds, pick, fit, pick in standards, owned, located)
            except ValueError:
                continue
            result["reference"] = {"id": pick, "by": "internal standard" if pick in standards else
                                   "intended product" if pick == product else
                                   "largest found compound" if pick in found else "largest scheme compound"}
            break
        else:
            result["warnings"].append("No internal standard, found compound or compound of the scheme has a signal that can "
                                      "be integrated, so this tube has no amounts: a solvent or a proposed structure is "
                                      "never their unit.")
            return result
    measured = result["measured"]
    result["warnings"] += measured["warnings"]
    for row in measured["rows"]:
        row["medium"] = row["id"] in medium   # a solvent or a base in excess: no percent of the loading, no fit
    for row in measured["rows"]:
        hidden = [signal for signal in row["signals"] if signal.get("carbons_under") and signal["used"]]
        if hidden:
            result["warnings"].append(
                f"{'The only usable signal of the compound set to 1' if row['id'] == standard else 'The only usable signal of a compound'} near "
                f"{hidden[0]['observed_ppm']:.2f} ppm has {len(hidden[0]['carbons_under'])} carbons at its proton shift in the "
                "HSQC: another compound probably lies under it.")
    result["unassigned"] = amounts.unassigned(axis, data, compounds, measured["unit_area"], REGIONS, tube["windows"])
    result["excluded"] = [sorted(window) for window in tube["windows"]]   # left out of the totals too (flask_balance)
    return result


# Reaction solvents whose volume the conditions may give, for the standard's amount from the solvent ratio:
# canonical SMILES -> (names as written in conditions, density g/mL, molar mass g/mol)
SOLVENT_VOLUMES = {
    "CC(=O)N(C)C": (("dma", "dmac", "dimethylacetamide", "n,n-dimethylacetamide"), .937, 87.12),
    "CN(C)C=O": (("dmf", "dimethylformamide", "n,n-dimethylformamide"), .944, 73.09),
    "CS(C)=O": (("dmso", "dimethyl sulfoxide", "dimethylsulfoxide"), 1.100, 78.13),
    "CC#N": (("mecn", "ch3cn", "acetonitrile"), .786, 41.05),
    "C1CCOC1": (("thf", "tetrahydrofuran"), .889, 72.11),
    "ClCCl": (("dcm", "ch2cl2", "dichloromethane"), 1.326, 84.93),
}
ABOVE = 1.05            # an amount this many times what was put in is flagged: more than was put in


def yield_percent(moles, charged) -> tuple[float, bool]:
    """A yield in percent, and whether it stands above what was put in (more than ``ABOVE`` times it).

    A yield is moles of product per mole of the limiting starting material (``charged``, in the unit of ``moles``),
    one product per starting material. No coefficient of the scheme is read: a product that holds two units of the
    starting material (a dimer, a homocoupling product) reads half the yield counted by units, and the limiting
    starting material is the one charged in the smallest amount. Of something put in, against its own charge, the
    same percent is what is left of it."""
    return 100 * moles / charged, moles > ABOVE * charged


def _volume(conditions: str, names) -> float | None:
    """The mL written beside one of a solvent's ``names`` in the conditions ("0.40 mL DMA", "DMA (0.4 mL)"), or None.
    The conditions are read item by item; a comma between two digits is a decimal comma ("0,40 mL"), not the end of
    an item."""
    volume = None
    for part in re.split(r";|,(?!\d)|(?<!\d),", conditions):
        found = re.search(r"(\d*[.,]?\d+)\s*ml\b", part, re.I)
        if found and any(re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", part.lower()) for name in names):
            volume = float(found.group(1).replace(",", "."))
    return volume


def _solvent_ratio(store, tube, axis, data, measured, reaction):
    """The internal standard's mmol from the reaction solvent's volume in the conditions and its line against the
    standard in this tube (the analysts' route when no amount of standard is written: "0.114 mmol if DMA is 0.40 mL"):
    ``(mmol, sentence)`` or None. The solvent's tallest line near its tabulated shift is integrated valley to valley;
    its hydrogens are those behind the line in the solvent's structure (``knowns.line_hydrogens``: THF's "CH2(2,5)" 4,
    dimethyl sulfoxide's "CH3" 6). Only lines of hydrogens on carbon are read."""
    from . import common_impurities, knowns
    from .processing import normalize_solvent
    conditions = str(reaction.get("conditions") or "")
    for smiles in reaction.get("solvents") or []:
        entry = SOLVENT_VOLUMES.get(_canonical(smiles))
        if not entry:
            continue
        names, density, molar_mass = entry
        volume = _volume(conditions, names)
        name = common_impurities.name_of(smiles)
        compound = next((item for item in common_impurities.library()["compounds"] if item["name"] == name), None) if name else None
        nmr = normalize_solvent(tube["proton"].get("solvent"))
        if not volume or compound is None or not measured.get("unit_area"):
            continue
        x, flat, _ = amounts.baseline(axis, data)
        best = None
        lines = [signal for signal in compound["signals"] if signal["regions_ppm"].get(nmr)]
        for signal, hydrogens in zip(lines, knowns.line_hydrogens(name, smiles, [signal["environment"] for signal in lines])):
            where = signal["regions_ppm"][nmr][0]
            if not hydrogens or "CH" not in signal["environment"]:
                continue
            near = (x >= where - .15) & (x <= where + .15)
            if near.sum() < 3:
                continue
            top = float(x[near][int(np.argmax(flat[near]))])
            low, high = amounts._valleys(x, flat, top - .05, top + .05, top)
            per = amounts.integral(x, flat, low, high) / hydrogens / measured["unit_area"]
            if per > 0 and (best is None or per > best[0]):
                best = (per, signal["environment"], top)
        if best is None:
            continue
        solvent_mmol = volume * density / molar_mass * 1000
        return (solvent_mmol / best[0], f"from the {name} ratio ({best[0]:.1f} {name} per standard by its {best[1]} line at "
                f"{best[2]:.2f} ppm), assuming {volume:g} mL {name} as the conditions give it ({density} g/mL)")
    return None


def stated(store, results) -> None:
    """Each measured tube's amounts in mmol and as a percent of the limiting substrate, when the standard's amount
    is known: written in the conditions (``batch.standard_mmol``), else from the solvent ratio (``_solvent_ratio``),
    the assumption written beside it. Adds ``result["stated"]`` = ``{"standard_mmol", "basis", "loading_mmol"}``
    and per row ``mmol``, ``percent`` (``yield_percent``; none for the medium: a solvent is no share of the substrate); a compound holding a substrate's group at more than ``ABOVE`` times the
    loading is flagged "above 100 % of the limiting substrate". Changes ``results`` in place."""
    from .batch import loading_mmol, standard_mmol
    from .providers import load_settings
    reaction = (store.list("reaction") or [{}])[-1]
    conditions = str(reaction.get("conditions") or "")
    named = _canonical((load_settings(store).get("internal_standard") or {}).get("smiles"))
    smiles = {item["id"]: _canonical(item.get("smiles")) for item in store.list("candidate")}
    substrates = [_canonical(text) for text in reaction.get("reactants") or [] if _canonical(text)]
    skipped = {_canonical(text) for key in ("reagents", "solvents") for text in reaction.get(key) or []} | {named}
    loading = loading_mmol(conditions)
    for result in results:
        measured = result.get("measured")
        if not measured or not measured.get("standard") or smiles.get(measured["standard"]) != named:
            continue
        mmol, basis = standard_mmol(conditions), "as the conditions give it"
        if not mmol and result.get("_spectrum") is not None:
            found = _solvent_ratio(store, result["_tube"], *result["_spectrum"], measured, reaction)
            mmol, basis = found if found else (None, "")
        if not mmol:
            continue
        result["stated"] = {"standard_mmol": mmol, "basis": basis, "loading_mmol": loading}
        for row in measured["rows"]:
            if row["amount"] is None:
                continue
            row["mmol"] = row["amount"] * mmol
            row["percent"], above = yield_percent(row["mmol"], loading) if loading and not row.get("medium") else (None, False)
            key = smiles.get(row["id"])
            if (above and key not in skipped
                    and any(_shared_share(substrate, key) >= SCHEME_GROUP_SHARE for substrate in substrates)):
                row.setdefault("flags", []).append(f"above 100 % of the limiting substrate ({row['percent']:.0f} %)")


def portions(store) -> dict:
    """How many portions of its limiting starting material the reaction's vial holds: ``{"times", "by", "levels"}``.
    ``by`` "chemist" (a ``portions: 2`` line of scheme.txt, on the reaction record), "design" (a screen's comparison
    found two portions, ``batch.SHARED``) or "" (one portion); ``levels`` are the starting materials whose amount stands
    between ``batch.MAY_PORTIONS`` and ``batch.TWO_PORTIONS`` times their level in the screen's other vials
    ({SMILES: {"name", "ratio"}}), said and not decided."""
    from .batch import SHARED
    reaction = (store.list("reaction") or [{}])[-1]
    if reaction.get("portions"):
        return {"times": int(reaction["portions"]), "by": "chemist", "levels": {}}
    record = (store.list(SHARED, id=SHARED) or [None])[-1] or {}
    held = record.get("portions") or {}
    substrates = [_canonical(text) for text in reaction.get("reactants") or [] if _canonical(text)]
    times = min((held.get(smiles, 1) for smiles in substrates), default=1) if held else 1
    return {"times": times, "by": "design" if times > 1 else "", "levels": {} if times > 1 else dict(record.get("levels") or {})}


def with_portions(store, measured) -> list[dict]:
    """``measured`` (tubes of ``compute``'s record) read against what the vial holds (``portions``): with two portions
    of the limiting starting material the loading is twice the stated one, so each percent is halved and the "above
    100 % of the limiting substrate" flag kept only where it still holds; ``stated`` gains ``"portions"``. With a level
    between one and two portions, ``stated`` gains ``"portions_note"`` ("styrene is 1.6 times its level in the other
    styrene vials; the vial may hold more than one portion") and no amount is flagged above 100 % for it. The
    amounts are cached before the batch is compared, so this is applied where they are read. Returns copies."""
    from copy import deepcopy
    held = portions(store)
    if held["times"] == 1 and not held["levels"]:
        return measured
    read = []
    for tube in measured:
        stated, rows = tube.get("stated") or {}, (tube.get("measured") or {}).get("rows", [])
        if not stated.get("loading_mmol") or not rows:
            read.append(tube)
            continue
        tube = deepcopy(tube)
        if held["times"] == 1:   # more than one portion is possible, not established: said, and nothing flagged for it
            notes = [f"{level['name']} is {level['ratio']:.1f} times its level in the other {level['name']} vials; the vial "
                     "may hold more than one portion" for level in held["levels"].values()]
            tube["stated"] = dict(stated, portions_note="; ".join(notes) + ".")
            for row in tube["measured"]["rows"]:
                row["flags"] = [flag for flag in row.get("flags") or [] if not flag.startswith("above 100 %")]
            read.append(tube)
            continue
        loading = stated["loading_mmol"] * held["times"]
        tube["stated"] = dict(stated, loading_mmol=loading, portions=held["times"])
        for row in tube["measured"]["rows"]:
            if row.get("percent") is None or row.get("mmol") is None:
                continue
            row["percent"], above = yield_percent(row["mmol"], loading)
            limiting = [flag for flag in row.get("flags") or [] if flag.startswith("above 100 % of the limiting substrate")]
            row["flags"] = [flag for flag in row.get("flags") or [] if not flag.startswith("above 100 % of the limiting substrate")]
            if limiting and above:
                row["flags"].append(f"above 100 % of the limiting substrate ({row['percent']:.0f} %)")
        read.append(tube)
    return read


def with_balance(store, measured) -> list[dict]:
    """``measured`` with the doubt the balance found: a compound a group's "over" balance rests on (the reaction
    timepoint's ``batch.BALANCE`` record, ``"doubt"``) gets the flag "above 100 % of what was put in for its <group>
    groups (...), of which it carries ...", so its amount is not stated as a fact (the story reads flags by that start) (a product at 0.79 per standard, 0.44 by hand, whose group
    alone gave 1.58 against 0.99 put in). Returns copies; ``measured`` is unchanged."""
    from copy import deepcopy

    from .batch import BALANCE
    doubts = {}
    for tube in measured:
        record = (store.list(BALANCE, id=tube["sample_id"]) or [None])[-1] or {}
        for entry in record.get("doubt") or []:
            doubts.setdefault(tube["sample_id"], []).append(entry)
    if not doubts:
        return measured
    smiles = {item["id"]: _canonical(item.get("smiles")) for item in store.list("candidate")}
    read = []
    for tube in measured:
        if (tube.get("stated") or {}).get("portions_note"):   # the loading itself is in question: no flag rests on it
            read.append(tube)
            continue
        tube = deepcopy(tube)
        for row in (tube.get("measured") or {}).get("rows", []):
            for entry in doubts.get(tube["sample_id"], []):
                if smiles.get(row["id"]) == entry["smiles"]:
                    row.setdefault("flags", []).append(
                        f"above 100 % of what was put in for its {entry['group']} groups ({entry.get('held', entry['alone']):.2f} "
                        f"per standard against {entry['put']:.2f}), of which it carries {entry['alone']:.2f}")
        read.append(tube)
    return read


def _fits(store, gathered, screen=None, screens=None):
    """Each measured timepoint's mixture fit (``mixture_fit``) and the amounts' cache key, which holds the comparisons
    the fits come from as well as everything ``gather`` reads. ``screens``: the timepoints' comparisons the caller has
    read already (``screening_workflow.saved_screen``), by sample id; ``screen`` the analysis's own."""
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    screens = dict(screens or {}, **({own: screen} if screen else {}))
    fits = {tube["sample_id"]: mixture_fit(store, tube["sample_id"], screens.get(tube["sample_id"]))
            for tube in gathered["tubes"] if tube["proton"] is not None and tube["role"] != "starting material"}
    return fits, input_hash({"gathered": gathered["key"], "fits": sorted((sample, str(screen_id)) for sample, (_, screen_id) in fits.items())})


def _background_rows(store, result, tube, candidates):
    """Amount rows for what the knowns name in this tube (``knowns.KNOWN_ONLY``): the area of the 1H lines the knowns gave
    each, per hydrogen of the unit, on the spectrum as measured (the residual line is taken out of the integrals of the
    others). The NMR solvent's residual has one hydrogen a molecule, so its amount is in mol; water (its line holds
    exchanging OH too) and grease (no one formula) are in hydrogens (``basis``)."""
    from .knowns import KNOWN_ONLY, _width_hz, explained
    measured = result.get("measured")
    rows = {row["id"]: row for row in (measured or {}).get("rows", [])}
    unit = rows.get((result.get("reference") or {}).get("id")) or {}
    per_hydrogen = [signal["per_hydrogen"] for signal in unit.get("signals", []) if signal.get("used") and signal.get("per_hydrogen")]
    owned = {item.get("known_owner"): item["id"] for item in candidates if item.get("background") in KNOWN_ONLY and item.get("known_owner")}
    proton = tube.get("proton")
    if not measured or not per_hydrogen or not owned or proton is None:
        return
    per_hydrogen = float(np.median(per_hydrogen))
    axis = np.asarray(store.read_array(proton["axes"][0]["values_hash"]), dtype=float)
    data = np.asarray(store.read_array(proton["data_hash"]), dtype=float)
    mhz = float(proton["axes"][0].get("frequency_mhz") or 400.)
    windows = {}
    for row in explained(store, tube["sample_id"]):
        identifier = owned.get(row["owner"])
        if identifier is None or row["experiment_id"] != proton["id"] or len(row["position"]) != 1:
            continue
        at = row["position"][0]
        width = _width_hz(axis, data, int(np.argmin(np.abs(axis - at))), mhz)
        reach = max(.01, 1.5 * width / mhz) if np.isfinite(width) else .02
        windows.setdefault(identifier, []).append((at, at - reach, at + reach))
    residual = owned.get("nmr solvent")   # its 1H line is taken away with the medium: read where conditioning found it
    if residual is not None and residual not in windows:
        from .knowns import conditioned
        for peak in conditioned(store, proton).get("peaks", []):
            if peak.get("subtracted") and str(peak.get("owner") or "").startswith("residual") and "ppm" in peak:
                windows.setdefault(residual, []).append((peak["ppm"], peak["ppm"] - .02, peak["ppm"] + .02))
    for identifier, places in windows.items():
        merged = []
        for _, low, high in sorted(places, key=lambda item: item[1]):
            if merged and low <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        area = sum(float(abs(np.trapezoid(data[(axis >= low) & (axis <= high)], axis[(axis >= low) & (axis <= high)]))) for low, high in merged)
        kind = next(item.get("background") for item in candidates if item["id"] == identifier)
        amount = area / per_hydrogen
        measured["rows"].append({"id": identifier, "amount": amount, "low": amount, "high": amount, "flags": [], "flagged": False,
                                 "basis": "mol" if kind == "nmr solvent" else "hydrogens",
                                 "signals": [{"observed_ppm": at, "hydrogens": 1., "located_by": "the knowns", "used": True, "by": "integral",
                                              "range_ppm": [low, high]} for at, low, high in places]})


def compute(store, screen=None):
    """Amounts in every tube, a suggestion for the compound to set to 1, and signal lost since the start; cached.
    ``screen`` as in ``gather``."""
    gathered = gather(store, screen)
    fits, key = _fits(store, gathered, screen)
    cached = store.list("tube-amounts", input_hash=key)
    if cached:
        return cached[-1]
    chosen, candidates = gathered["chosen"], gathered["candidates"]
    results, fitted = [], []
    reactants = _labelled_reactants(gathered)
    # Fitting lines costs seconds per tube: only when two tubes can be compared or a reactant has a label to count.
    wanted = reactants or sum(1 for tube in gathered["tubes"] if tube["proton"] is not None) > 1
    for tube in gathered["tubes"]:
        if tube["role"] == "starting material":
            continue
        if tube["proton"] is None:
            results.append({"sample_id": tube["sample_id"], "name": tube["name"], "start": tube["start"], "measured": None,
                            "plain": None, "warnings": ["This tube has no 1H spectrum, so it has no amounts."]})
            continue
        tube["crosspeaks"], tube["anchors"] = _hsqc(
            store, tube["hsqc"], {key: value for key, value in tube["hsqc_sources"].items() if key in tube["groups"]},
            candidates, gathered["molecules"], gathered["tolerances"])
        tube["claimed"] = _claimed_signals(store, tube)
        axis, data = store.read_array(tube["proton"]["axes"][0]["values_hash"]), store.read_array(tube["proton"]["data_hash"])
        tube["residual_ppm"] = _residual_at(store, tube["proton"])
        tube["owned"], medium, lines = _owned(store, tube["proton"], candidates, gathered["medium"])
        located = _without_residual(axis, data, lines, float(tube["proton"]["axes"][0].get("frequency_mhz") or 400.))
        data = located - _pedestal_of(store, tube["proton"], axis, data)
        results.append(measure_tube(tube, axis, data, chosen, gathered["found"], gathered["products"],
                                    gathered["standards"], medium, gathered["scheme"], fits[tube["sample_id"]][0], located))
        results[-1]["_tube"], results[-1]["_spectrum"] = tube, (axis, data)
        _background_rows(store, results[-1], tube, candidates)
        if results[-1]["measured"]:   # one amount per diastereomer family and per look-alike set of them (isomers.rows)
            from . import isomers
            results[-1]["measured"]["isomers"] = isomers.rows(store, tube["sample_id"], results[-1]["measured"])
        frequency = tube["proton"]["axes"][0].get("frequency_mhz")
        if wanted and results[-1]["measured"] and frequency:
            from .deconvolution import fit_lines
            fit = fit_lines(axis, data, frequency)
            fitted.append(dict(tube, result=results[-1], fit=fit, frequency=frequency, unit=_line_unit(fit, results[-1]["measured"])))
    stated(store, results)
    for result in results:   # what ``stated`` needed of the tube, never saved
        result.pop("_tube", None), result.pop("_spectrum", None)
    start = next((tube for tube in results if tube["start"] and tube["measured"]), None)
    later = [tube for tube in results if not tube["start"] and tube["measured"]]
    standard = chosen.get("standard_id")
    suggested = None
    if not standard and start and later:
        suggested = amounts.suggest_standard(start["plain"], later[0]["plain"])
    if not standard and suggested is None:
        # A listed compound that is one of the known internal standards and has a signal of its own is offered as
        # the compound to set to 1. It is offered, never set: the chemist knows whether it was added in known amount.
        from .reaction_candidates import INTERNAL_STANDARDS
        known = {_canonical(smiles) for _, smiles in INTERNAL_STANDARDS}
        measured = {row["id"] for tube in results if tube.get("plain") for row in tube["plain"]["rows"] if row["amount"] is not None}
        suggested = next((item["id"] for item in candidates if _canonical(item.get("smiles")) in known and item["id"] in measured), None)
    if standard and start and start["measured"]["standard"] == standard:
        # With the same compound set to 1 in both tubes, their signal totals are on one scale and can be compared.
        totals = {tuple(row["range_ppm"]): row["total_hydrogens"] for row in start.get("unassigned", [])}
        for tube in later:
            if tube["measured"]["standard"] == standard:
                tube["lost"] = [{"range_ppm": row["range_ppm"], "start_hydrogens": totals[tuple(row["range_ppm"])],
                                 "hydrogens": row["total_hydrogens"]} for row in tube["unassigned"] if tuple(row["range_ppm"]) in totals]
    record = {"id": "tube-amounts-" + key, "input_hash": key, "method": METHOD,
              "standard_id": standard, "suggested_standard_id": suggested,
              "names": {item["id"]: item.get("name") or item["id"] for item in candidates},
              "tubes": results, "changes": _changes([tube for tube in fitted if tube["role"] != FRACTION_ROLE], standard), "labels": _labels(gathered, reactants, fitted),
              "created_at": timestamp()}
    with store.transaction():
        store.put("tube-amounts", record)
    return record


# ---- scheme check -------------------------------------------------------------------------------------

SCHEME_GROUP_SHARE = .75    # a compound holding this share of a substrate's heavy atoms (common substructure) holds its group
SCHEME_OWN_SHARE = .5      # ...and this share of the atoms that are its own, held by no other starting material
SCHEME_OPEN_SHARE = .5      # the main signals are unexplained when this share of the reaction's own 1H signal is
SCHEME_CHECK = "scheme-check"   # the record (id: the reaction sample) a positive check is kept in, for its scheme
PRESENT_STATES = ("found", "tentative", "apart")   # listed compounds the scheme check counts as there
SIDE_ROLES = ("Unreacted reagent", "Reaction solvent", "Reagent by-product", "Possible workup residue")   # checklist roles


def _shared_share(substrate, other) -> float:
    """The share of a substrate's heavy atoms that a compound holds in one piece (maximum common substructure, whole
    rings only)."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    first, second = Chem.MolFromSmiles(substrate or ""), Chem.MolFromSmiles(other or "")
    if first is None or second is None or not first.GetNumHeavyAtoms():
        return 0.
    found = rdFMCS.FindMCS([first, second], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
    return found.numAtoms / first.GetNumHeavyAtoms()


def _common_atoms(substrate, other) -> list[set]:
    """The substrate's atom indices that a compound holds in one piece (maximum common substructure, whole rings
    only), one set per place it sits in the substrate."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    first, second = Chem.MolFromSmiles(substrate or ""), Chem.MolFromSmiles(other or "")
    if first is None or second is None:
        return []
    found = rdFMCS.FindMCS([first, second], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
    pattern = Chem.MolFromSmarts(found.smartsString) if found.numAtoms else None
    return [set(match) for match in first.GetSubstructMatches(pattern, uniquify=False, maxMatches=200)] if pattern else []


def _holds(substrate, other, others=()) -> bool:
    """Whether a compound holds a substrate's group: ``SCHEME_GROUP_SHARE`` of its heavy atoms in one piece, of which at
    least ``SCHEME_OWN_SHARE`` of the atoms that are the substrate's own (those no other starting material of the
    scheme, ``others``, holds). An N-acyl amino acid holds 11 of an N-nitroso-N-phenethylacetamide's 14 atoms through
    the amino acid's own N-CH-CH2-Ph chain, and is no product of that reagent."""
    return _shared_share(substrate, other) >= SCHEME_GROUP_SHARE and _own_share(substrate, other, others) >= SCHEME_OWN_SHARE


def _own_share(substrate, other, others=()) -> float:
    """The share of a substrate's own atoms (those no other starting material, ``others``, holds) that a compound holds
    in one piece with it; 1 when the substrate has no atoms of its own."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(substrate or "")
    common = set().union(*(atoms for third in others if third != substrate for atoms in _common_atoms(substrate, third)))
    own = set(range(molecule.GetNumHeavyAtoms())) - common if molecule is not None else set()
    if not own:
        return 1.
    return max((len(atoms & own) for atoms in _common_atoms(substrate, other)), default=0) / len(own)


def _absent(substrates, present) -> list:
    """The substrates (SMILES) no compound of ``present`` holds a group of (``_holds``)."""
    return [smiles for smiles in substrates if not any(_holds(smiles, other, substrates) for other in present)]


def _scheme_check(substrates, present, peaks, names) -> dict | None:
    """The decision of ``scheme_check``: ``substrates`` and ``present`` are SMILES (the starting materials; the listed
    compounds the comparison calls Found); ``peaks`` are ``(size, explained)`` of the reaction's own 1H peaks."""
    absent = _absent(substrates, present)
    total = sum(size for size, _ in peaks)
    if not absent or not total:
        return None
    share = sum(size for size, explained in peaks if not explained) / total
    if share < SCHEME_OPEN_SHARE:
        return None
    named = [names.get(smiles) or smiles for smiles in absent]
    listed = ", ".join(named[:-1]) + " and " + named[-1] if len(named) > 1 else named[0]
    return {"substrates": named, "open_share": share,
            "sentence": f"The tube does not match the scheme: nothing of {listed} is found, and {100 * share:.0f} % of the "
                        "reaction's 1H signal (solvents, reagents, the standard and known compounds aside) is explained by "
                        "no listed compound. Check the sample and the scheme before reading the results."}


def scheme_check(store, data=None) -> dict | None:
    """Whether the reaction tube matches its scheme, without asking a model: when a stated
    starting material has no group in the tube (no found, tentative or look-alike compound holds ``SCHEME_GROUP_SHARE``
    of its heavy atoms) and ``SCHEME_OPEN_SHARE`` of the tube's 1H signal is explained by no such compound, the check
    returns ``{"substrates", "open_share", "sentence"}``; otherwise None. Reads the comparison as the consultation's
    packet does (``consult.packet``; ``data``: that packet when the caller built it already, without credits).

    Only a compound called Found or Cannot tell apart vouches for a substrate: a Tentative one is held by any signal
    it shares with the tube's real products (the absent N-nitroso amide of a made-up case below was Tentative on the
    CH2 its phenyl-alkyl chain shares with them, while its acetyl and N-CH2 signals were missing); one that cannot be
    told apart fits every signal and only a look-alike competes, so its group is there (a control vial's amine,
    "cannot be told apart" at 1.4 per standard, was said to be absent). The share is taken over the reaction's
    own 1H signal: the solvents' windows, the knowns' lines (``knowns.explained``) and the peaks only a side compound
    explains (a reagent, its by-product, a solvent or residue, the internal standard) are left out, since a base used in
    excess can carry most of the tube's signal; a peak only an absent substrate explains counts as unexplained.
    A tube measured by 1H alone is not checked: its comparison calls no compound found and assigns no signal, so a
    present substrate would read as absent (a control vial holding only its substrate was told it did not match).
    The check is judged on the scheme's and the rules' compounds (the origin tiers, ``evidence.origin``): a proposal of
    the consultation or one pooled from another reaction counts as explaining signal only when it holds an absent
    starting material's own atoms, so the check gives the same answer after the consultation's look and the pooling
    as at the first comparison (a tube whose reagent never reacted read as matching once the look's structures
    explained its signal)."""
    from . import consult, knowns
    from .processing import normalize_solvent
    from .providers import load_settings
    from .result_text import WORDS
    reaction = (store.list("reaction") or [{}])[-1]
    substrates = [_canonical(text) for text in reaction.get("reactants", []) if _canonical(text)]
    if not substrates:
        return None
    own = store.list("analysis")[-1]["sample_id"]
    kinds = {experiment.get("kind") for experiment in store.list("experiment")
             if experiment.get("sample_id", own) == own and experiment.get("role") == "target"}
    if not kinds & {"13C", "HSQC", "HMBC", "COSY"}:
        return None
    from .result_text import result
    rows = {row["candidate_id"]: row for row in next(store.newest("spectral-screen"), {}).get("results", [])}
    vouch = {key for key, row in rows.items() if result(row)[0] in ("found", "apart") or (row.get("distinct") or {}).get("status") == "indistinguishable"}
    if data is None:
        # Fast path: check whether any substrate is actually absent before paying 7-32 s to build consult.packet(store).
        quick_present = []
        for cand in store.list("candidate"):
            if not cand.get("included", True) or not cand.get("smiles"):
                continue
            line = consult.judged_line(store, cand["id"])
            word = (line or {}).get("word") or (WORDS.get(result(rows[cand["id"]])[0], "") if cand["id"] in rows else "")
            if word == WORDS["found"] or cand["id"] in vouch:
                quick_present.append(_canonical(cand["smiles"]))
        if not _absent(substrates, quick_present):
            return None
        data = consult.packet(store)
    present = [_canonical(item["smiles"]) for item in data["listed"]
               if item["word"] == WORDS["found"] or item["id"] in vouch]   # a
    # proposal among them vouches only through the starting material's own atoms (``_holds``)
    absent = set(_absent(substrates, present))
    candidates = {candidate["id"]: candidate for candidate in store.list("candidate")}
    standard = _canonical((load_settings(store).get("internal_standard") or {}).get("smiles"))

    def side(item):
        candidate = candidates.get(item["id"]) or {}
        source = str(candidate.get("source") or "")
        return (item["role"] == "reagent" or source.startswith("Residue table") or source.rpartition(" · ")[2] in SIDE_ROLES
                or "standard" in str(candidate.get("role") or "") or (standard and _canonical(item["smiles"]) == standard))

    from .batch import POOLED
    from .evidence import origin
    in_tube = knowns.tube_knowns(store)

    def proposed(item):   # a model's proposal or one pooled from another reaction: a lead, not the scheme's or the rules'
        candidate = candidates.get(item["id"]) or {}
        return candidate.get("origin") == POOLED or origin(candidate, in_tube) == "consultation"

    def explains(item):   # a proposal explains signal only when it holds an absent starting material's own atoms
        return not proposed(item) or any(_own_share(smiles, _canonical(item["smiles"]), substrates) >= SCHEME_OWN_SHARE for smiles in absent)

    shown = [item for item in data["listed"] if item["word"] in [WORDS[state] for state in PRESENT_STATES]]
    sides = {item["label"] for item in shown if side(item)}
    main = {item["label"] for item in shown if item["label"] not in sides and _canonical(item["smiles"]) not in absent and explains(item)}
    names = {_canonical(candidate.get("smiles")): candidate.get("name") for candidate in candidates.values()}
    known = {}
    for line in knowns.explained(store, own):
        known.setdefault(line["experiment_id"], []).append(line["position"][0])
    peaks = []
    for spectrum in data["spectra"]:
        experiment = store.get("experiment", spectrum["experiment_id"]) if spectrum["isotopes"] == ["1H"] else None
        if not experiment or experiment.get("sample_id", own) != own:
            continue
        windows = known_windows(normalize_solvent(spectrum.get("solvent")), reaction)
        for peak in spectrum["peaks"]:
            labels = set(peak["assigned"])
            if any(low <= peak["ppm"] <= high for low, high in windows) or any(
                    abs(peak["ppm"] - value) <= .01 for value in known.get(spectrum["experiment_id"], [])) or (
                    labels & sides and not labels & main):
                continue
            peaks.append((peak.get("size") or 0., bool(labels & main)))
    return _scheme_check(substrates, present, peaks, names)


# ---- balance per group -------------------------------------------------------------------------------

BALANCE_SHORT = .85     # a group summing to less than this share of its reference is short: "not in solution or not found"
BALANCE_OVER = 1.15     # more than this share: more than was put in, so the stated amount (or the reference) is in doubt
GROUP_PATTERNS = {      # the parts of a substrate that are followed through the products, with what counts them
    "aryl": "c1ccccc1",                         # a benzene ring (carbocyclic: pyridine is a reagent's, not the substrate's)
    "acetyl": "[CH3]C(=O)[#7,#8]",              # an acetyl on nitrogen or oxygen (acetanilides, acetic acid, acetates)
    "alkyl chain": "[CH2X4][CH2X4][CH2X4,CH3X4]",   # three saturated carbons in a row (3-phenylpropyl, a butyl)
    "fluorine": "[F]",                          # each fluorine atom
}


def groups(smiles) -> dict:
    """How many of each group (``GROUP_PATTERNS``) a structure holds: ``{group: count}``, only those it has."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return {}
    found = {}
    for group, pattern in GROUP_PATTERNS.items():
        matches = mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))
        count = len(_chains(mol, matches)) if group == "alkyl chain" else len(matches)
        if count:
            found[group] = count
    return found


def _chains(mol, matches) -> list:
    """Separate saturated chains among overlapping three-carbon matches: a propyl and a butyl count once each."""
    chains = []
    for match in matches:
        atoms = set(match)
        joined = [chain for chain in chains if chain & atoms]
        chains = [chain for chain in chains if not chain & atoms] + [atoms.union(*joined)]
    return chains


BALANCE_IMPOSSIBLE = 3.   # a group read at more than this many times what was put in is a misread, never stated as a percent


def _share_text(share) -> str:
    """"87 %", or "more than three times that" for a share no tube can hold."""
    return f"{100 * share:.0f} %" if share <= BALANCE_IMPOSSIBLE else f"more than {BALANCE_IMPOSSIBLE:g} times that"


def group_balance(substrates, amounts, reference, basis, names=None, fitted=(), by_fit=None, families=None) -> list[dict]:
    """Amounts summed by group against a reference: ``[{"group", "in_solution", "reference", "share", "flag",
    "sentence", "suspect"}]``, for the groups the substrates hold; ``suspect`` is the SMILES of the compound an "over"
    group rests on (its largest holder), which ``with_balance`` flags. No share above ``BALANCE_IMPOSSIBLE`` is said
    as a percent.

    ``substrates``: SMILES of the starting materials; ``amounts``: ``{smiles: mol per mol of standard}`` of the tube's
    compounds (the standard and the solvents left out by the caller); ``reference``: ``{smiles: mol per mol of
    standard}`` of the "before" tube, or the loading of each substrate; ``basis`` names it ("the before tube",
    "the loading in the conditions"). ``flag`` is "short" under ``BALANCE_SHORT`` of the reference (the rest is not in
    solution or not found: a solid, a gas, or a compound not on the list) and "over" above ``BALANCE_OVER`` (more than
    was put in: the stated amount or the reference is in doubt, or the amount of the compound that carries most of
    the group, which the sentence names from ``names``, {smiles: name}: in a crowded region one misread signal can
    give a compound many times its real amount). ``fitted``: SMILES whose signals' amount the 1H mixture fit contradicts
    (``balance``), and ``by_fit`` the amounts with the fit's amount for those. The balance is the signals'; where a
    contradicted compound holds the group, the fit's balance is worked out too: the same verdict, and its percent is
    said beside; another verdict, and the group is flagged "in doubt" with both (in a screen vial the signals gave
    styrene 0.66 per standard, the hand analysis 0.60 and the fit 0.34, so the fit is not the better number by rule).
    ``families``: {SMILES: family key} (``evidence.families``): a compound and its forms read the same signals, so a
    family's groups count once, at its largest member's (a boronic acid and its boroxine made the aryl balance 300 %)."""

    def summed(found):
        largest = {}
        for smiles, held in found.items():
            key = (families or {}).get(smiles, smiles)
            largest[key] = max(largest.get(key, 0.), held)
        return sum(largest.values())
    wanted = {}
    for smiles in substrates:
        for group in groups(smiles):
            wanted[group] = True
    found = []
    for group in wanted:
        parts = {smiles: amount * groups(smiles).get(group, 0) for smiles, amount in amounts.items() if amount is not None}
        held = summed(parts)
        put = sum(amount * groups(smiles).get(group, 0) for smiles, amount in reference.items() if amount is not None)
        if put <= 0:   # the reference has no amount of any compound holding the group: said, not left out silently
            words = {"aryl": "Aryl groups", "acetyl": "Acetyl groups", "alkyl chain": "Alkyl chains", "fluorine": "Fluorine atoms"}[group]
            found.append({"group": group, "in_solution": held, "reference": None, "share": None, "flag": "no reference",
                          "sentence": f"{words}: {held:.2f} per standard in solution; {basis} gives no amount of the substrate "
                                      "that holds them (its signals could not be integrated), so there is no balance."})
            continue
        share = held / put
        flag = "short" if share < BALANCE_SHORT else "over" if share > BALANCE_OVER else None
        words = {"aryl": "Aryl groups", "acetyl": "Acetyl groups", "alkyl chain": "Alkyl chains", "fluorine": "Fluorine atoms"}[group]
        sentence = f"{words}: {held:.2f} per standard in solution against {put:.2f} in {basis} ({_share_text(share)})"
        suspect = None
        if flag == "over":
            suspect = largest = max(parts, key=parts.get)
            sentence += (f": more than was put in. {(names or {}).get(largest) or largest} alone gives {parts[largest]:.2f}; its "
                         "amount, the stated amount or the reference is in doubt.")
        else:
            sentence += "; the rest is not in solution or not found." if flag == "short" else "."
        from_fit = [(names or {}).get(smiles) or smiles for smiles in fitted if groups(smiles).get(group)]
        if from_fit and by_fit is not None:
            other = summed({smiles: amount * groups(smiles).get(group, 0) for smiles, amount in by_fit.items() if amount is not None}) / put
            verdict = "short" if other < BALANCE_SHORT else "over" if other > BALANCE_OVER else None
            if verdict != flag:
                flag = "in doubt"
                readings = sorted(((share, "the signals"), (other, "the ¹H fit")))
                if readings[1][0] > BALANCE_IMPOSSIBLE:   # one reading cannot be: the other is said, with the doubt
                    (kept, said), (_, wrong) = readings
                    sentence = (f"{words}: {kept * put:.2f} per standard in solution by {said} ({_share_text(kept)}) against "
                                f"{put:.2f} in {basis}; {wrong} give more than {BALANCE_IMPOSSIBLE:g} times what was put in, "
                                f"so they are misread for {', '.join(from_fit)} and the balance is in doubt.")
                else:
                    sentence = (f"{words}: {held:.2f} per standard in solution by the signals ({100 * share:.0f} %), "
                                f"{other * put:.2f} by the ¹H fit ({100 * other:.0f} %), against {put:.2f} in {basis}: the two "
                                f"disagree for {', '.join(from_fit)}, so the balance is in doubt.")
            else:
                sentence += f" The ¹H fit gives {_share_text(other)} (it disagrees with the signals of {', '.join(from_fit)})."
        found.append({"group": group, "in_solution": held, "reference": put, "share": share, "flag": flag, "sentence": sentence,
                      "suspect": suspect if flag == "over" else None, "alone": parts[suspect] if suspect and flag == "over" else None})
    return found


def balance(store, standard_mmol=None, loading_mmol=None, screen=None) -> list[dict]:
    """The balance per group of each reaction timepoint (``group_balance``): ``[{"sample_id", "name", "basis",
    "groups"}]``. Amounts are taken against the internal standard, so the balance needs one measured in the tube: the
    compound the chemist set to 1, else the internal standard the scheme or its conditions name (the setting
    ``internal_standard``), which the amounts shown elsewhere are never set to unasked. The reference is the "before"
    tube (the start tube, or a timepoint whose role is "starting material") when it has a 1H spectrum measured against
    the same standard, otherwise the loading the conditions give
    ("0.1 mmol of each substrate") when the standard's amount is known. [] when neither exists.

    A compound whose row is flagged "fit and integral disagree" (``amounts.measure``) is named, and the group's balance
    by the fit is worked out beside the signals' (``group_balance``): a verdict the two do not share is "in doubt", so
    no "more than was put in" rests on a number the fit contradicts (a nitration product: 14.7 per standard by its
    signals, 0 by the fit, 0.15 by hand) and no shortfall on one the signals contradict (styrene: 0.66, 0.34, 0.60).
    ``screen``: the analysis's own comparison when the caller has it already (``gather``)."""
    from .providers import load_settings

    gathered = gather(store, screen)
    named = _canonical((load_settings(store).get("internal_standard") or {}).get("smiles"))
    standard = gathered["chosen"].get("standard_id") or next(
        (item["id"] for item in gathered["candidates"] if named and _canonical(item.get("smiles")) == named), None)
    if not standard:
        return []
    # A bundle's "before reaction (starting material)" tube holds the substrate with the reagents and the standard,
    # not one clean compound: it is read as the start tube here.
    before = next((tube["sample_id"] for tube in gathered["tubes"] if (tube["role"] == "starting material" or tube["start"])
                   and tube["proton"] is not None), None)
    gathered = gather(store, screen, before=before, standard_id=standard)
    chosen = gathered["chosen"]
    reaction = (store.list("reaction") or [{}])[-1]
    substrates = [text for text in reaction.get("reactants", []) if text]
    skipped = {_canonical(text) for text in reaction.get("solvents", [])} | {None}
    smiles = {item["id"]: _canonical(item.get("smiles")) for item in gathered["candidates"]}
    names = {smiles[item["id"]]: item.get("name") for item in gathered["candidates"]}
    from .evidence import families as family_keys
    families = {smiles[key]: family for key, family in family_keys(gathered["candidates"]).items()}

    fitted, alternative = set(), {}   # compounds whose signals the 1H fit contradicts, and the amounts with the fit's for them

    def per_standard(measured):
        if not measured or measured.get("standard") != standard:
            return None
        rows = {}
        alternative.clear()
        for row in measured["rows"]:
            key, amount = smiles.get(row["id"]), row["amount"]
            if row["id"] == standard or key in skipped or amount is None or row.get("medium"):
                continue
            rows[key] = rows.get(key, 0.) + amount
            disagree = row.get("fit_amount") is not None and any(flag.startswith("fit and integral disagree") for flag in row.get("flags") or [])
            if disagree:
                fitted.add(key)
            alternative[key] = alternative.get(key, 0.) + (row["fit_amount"] if disagree else amount)
        return rows

    def measured(tube):   # as ``compute`` measures a tube, against the standard
        tube["crosspeaks"], tube["anchors"] = _hsqc(
            store, tube["hsqc"], {key: value for key, value in tube["hsqc_sources"].items() if key in tube["groups"]},
            gathered["candidates"], gathered["molecules"], gathered["tolerances"])
        tube["claimed"] = _claimed_signals(store, tube)
        axis, data = store.read_array(tube["proton"]["axes"][0]["values_hash"]), store.read_array(tube["proton"]["data_hash"])
        tube["residual_ppm"] = _residual_at(store, tube["proton"])
        tube["owned"], medium, lines = _owned(store, tube["proton"], gathered["candidates"], gathered["medium"])   # as ``compute``
        located = _without_residual(axis, data, lines, float(tube["proton"]["axes"][0].get("frequency_mhz") or 400.))
        data = located - _pedestal_of(store, tube["proton"], axis, data)
        return measure_tube(tube, axis, data, chosen, gathered["found"], gathered["products"], medium=medium,
                            fit=mixture_fit(store, tube["sample_id"])[0], located=located)["measured"]
    reference, basis = None, ""
    before = next((tube for tube in gathered["tubes"] if tube["sample_id"] == before), None)
    if before is not None:
        reference = per_standard(measured(before))
        basis = f"the before tube ({before['name']})"
    if not reference and standard_mmol and loading_mmol:
        from .batch import SHARED   # the chemist's portions (scheme.txt), else those a screen's design finds in this vial
        given = reaction.get("portions") or 0
        held = {} if given else ((store.list(SHARED, id=SHARED) or [None])[-1] or {}).get("portions") or {}
        reference = {_canonical(text): (given or held.get(_canonical(text), 1)) * loading_mmol / standard_mmol for text in substrates}
        basis = "the loading in the conditions" + (f" ({given} portions, as scheme.txt gives it)" if given > 1 else
                                                   " (two portions, as the screen's design reads it)" if held else "")
    if not reference:
        return []
    levels = portions(store)["levels"] if basis.startswith("the loading") else {}
    found = []
    for tube in gathered["tubes"]:
        if tube is before or tube["role"] in ("starting material", FRACTION_ROLE) or tube["proton"] is None:   # a fraction holds part of it
            continue
        fitted.clear()
        amounts = per_standard(measured(tube))
        if amounts:
            lines = group_balance([_canonical(text) for text in substrates], amounts, reference, basis, names,
                                  sorted(fitted), dict(alternative), families)
            for line in lines:   # over, and resting on a starting material that may stand at more than one portion
                level = levels.get(line.get("suspect"))
                if line["flag"] == "over" and level:
                    line.update(flag="level", suspect=None, sentence=(
                        f"{line['sentence'].split(': more than was put in')[0]}: {level['name']} is {level['ratio']:.1f} times "
                        f"its level in the other {level['name']} vials, so the vial may hold more than one portion."))
            found.append({"sample_id": tube["sample_id"], "name": tube["name"], "basis": basis, "fit_disagrees": sorted(fitted),
                          "groups": lines})
    return found


def _line_unit(fit, measured):
    """Area, in a tube's fitted lines, of one hydrogen of the compound the tube's ratios are given against."""
    rows = [row for row in measured["rows"] if row["amount"] is not None and measured["standard"] in (None, row["id"])]
    if not rows:
        return None
    narrow = tube_changes.BROAD * fit["line_width_ppm"]   # as the comparison counts them: broad lines are left out
    values = [sum(line["area"] for line in fit["lines"] if signal["range_ppm"][0] <= line["ppm"] <= signal["range_ppm"][1]
                  and line["width_ppm"] <= narrow)
              / signal["hydrogens"] for signal in max(rows, key=lambda row: row["amount"])["signals"] if signal["used"]]
    return float(np.median(values)) if values and np.median(values) > 0 else None


def _changes(fitted, standard):
    """Each tube against the next: the signals that changed alike, those new and gone, and what was lost and gained."""
    def slim(row):
        return {"ppm": float(np.mean(row["range_ppm"])), "range_ppm": row["range_ppm"], "before": row["before"], "after": row["after"],
                "factor": row["factor"], "moved_ppm": row.get("moved_ppm")}

    found = []
    for first, second in zip(fitted, fitted[1:]):
        entry = {"before": first["name"], "after": second["name"], "before_id": first["sample_id"], "after_id": second["sample_id"],
                 "from_start": first["start"]}
        found.append(entry)
        if not standard or any(tube["result"]["measured"]["standard"] != standard or not tube["unit"] for tube in (first, second)):
            entry["note"] = "Set a compound to 1 that is measured in both tubes, and the app compares them."
            continue
        result = tube_changes.compare(first["fit"], second["fit"], first["frequency"], first["windows"], (first["unit"], second["unit"]))
        rows = result["rows"]
        # The scale is the chosen compound's: its own signals must come out unchanged, or every factor is off with them.
        own = [signal["range_ppm"] for row in first["result"]["measured"]["rows"] if row["id"] == standard
               for signal in row["signals"] if signal["used"]]
        off = [row["factor"] for row in rows if row["state"] == "both" and any(low <= np.mean(row["range_ppm"]) <= high for low, high in own)
               and not 1 / (1 + tube_changes.TOLERANCE / 2) <= row["factor"] <= 1 + tube_changes.TOLERANCE / 2]
        if off:
            entry["check"] = (f"The compound set to 1 itself reads ×{min(off):.2f}" + (f"–{max(off):.2f}" if max(off) > min(off) else "")
                              + " between these tubes: one of its signals is overlapped in one of them, so every factor "
                              "here is off by about as much.")
        entry.update(offset_ppm=result["offset_ppm"], ledger=tube_changes.ledger(rows),
                     groups=[{"factor": group["factor"], "low": group["low"], "high": group["high"], "unchanged": group["unchanged"],
                              "signals": [slim(row) for row in sorted(group["rows"], key=lambda row: -row["range_ppm"][0])]}
                             for group in tube_changes.groups(rows)],
                     **{state: [slim(row) for row in reversed(rows) if row["state"] == state] for state in ("new", "gone")})
    return found


def _labelled_reactants(gathered):
    """(candidate, its label groups) for each charged reactant that has any."""
    charged = {_canonical(text) for text in gathered["reaction"].get("reactants", [])}
    found = []
    for candidate in gathered["candidates"]:
        molecule = gathered["molecules"].get(candidate.get("molecule_id")) or {}
        labels = tube_changes.label_groups(molecule.get("molblock"), molecule.get("atom_ids")) if _canonical(candidate.get("smiles")) in charged else []
        if labels:
            found.append((candidate, labels))
    return found


def _labels(gathered, reactants, fitted):
    """The charged reactants' label groups and, in every tube, the signals of that kind with the compound that explains each."""
    names = {item["id"]: item.get("name") or item["id"] for item in gathered["candidates"]}
    start = next((tube for tube in fitted if tube["start"]), None)
    found = []
    for candidate, labels in reactants if fitted else ():
        seen = []
        for label in labels:
            group = next((group for group in fitted[0]["predicted"].get(candidate["id"], [])
                          if any(atom.split(":")[0] == label["parent"] for atom in group.get("atom_ids", []))), None)
            if group is None or any(group is other for other in seen):   # three methyls of a tert-butyl are one signal
                continue
            seen.append(group)
            ppm, carbon = group["ppm"], fitted[0]["carbons"].get(candidate["id"], {}).get(label["parent"])
            if start:   # where the reactant's own signal and its carbon are seen, when there is a starting tube
                located = [signal for row in start["result"]["measured"]["rows"] if row["id"] == candidate["id"] for signal in row["signals"]
                           if signal.get("range_ppm") and any(abs(value - group["ppm"]) < 1e-6 for value in signal["predicted_ppm"])]
                if located:
                    ppm = located[0]["observed_ppm"]
                    carbon = min((c for h, c in start["crosspeaks"] if abs(h - ppm) <= tube_changes.LABEL_HSQC_PPM
                                  and (carbon is None or abs(c - carbon) <= tube_changes.LABEL_CARBON_PPM)), default=carbon,
                                 key=lambda c: 0. if carbon is None else abs(c - carbon))
            entry = {"candidate_id": candidate["id"], "name": label["name"], "hydrogens": group["protons"], "ppm": ppm, "tubes": []}
            found.append(entry)
            for tube in fitted:
                row = {"sample_id": tube["sample_id"], "name": tube["name"], "signals": [], "note": None}
                entry["tubes"].append(row)
                if not tube["unit"]:
                    row["note"] = "no compound is measured in this tube, so its signals have no scale"
                    continue
                if label["lines"] == 1 and not tube["crosspeaks"]:
                    row["note"] = "singlets are counted only where an HSQC shows their carbon, and this tube has none"
                    continue
                one = tube["unit"] * group["protons"]
                band = [ppm - tube_changes.LABEL_BAND_PPM, ppm + tube_changes.LABEL_BAND_PPM]
                windows = [(names[item["id"]], signal["range_ppm"]) for item in tube["result"]["measured"]["rows"]
                           for signal in item["signals"] if signal.get("range_ppm")]
                taken = []
                for signal in tube_changes.pattern_signals(tube["fit"], tube["frequency"], band, label["lines"]):
                    confirmed = None if not tube["crosspeaks"] else any(
                        abs(h - signal["ppm"]) <= tube_changes.LABEL_HSQC_PPM and (carbon is None or abs(c - carbon) <= tube_changes.LABEL_CARBON_PPM)
                        for h, c in tube["crosspeaks"])
                    if (signal["area"] / one < tube_changes.LABEL_LEAST or (label["lines"] == 1 and not confirmed)
                            or any(low <= signal["ppm"] <= high for low, high in tube["windows"])):
                        continue
                    row["signals"].append({"ppm": signal["ppm"], "amount": signal["area"] / one, "hsqc": confirmed,
                                           "listed": next((name for name, (low, high) in windows if low <= signal["ppm"] <= high), None)})
                    taken += signal["lines"]
                if label["lines"] > 1:   # a multiplet hidden among others is not found: say how much signal is left over
                    row["other_amount"] = sum(
                        line["area"] for line in tube["fit"]["lines"] if band[0] <= line["ppm"] <= band[1]
                        and line["width_ppm"] <= tube_changes.BROAD * tube["fit"]["line_width_ppm"] and line["ppm"] not in taken
                        and not any(low <= line["ppm"] <= high for _, (low, high) in windows)
                        and not any(low <= line["ppm"] <= high for low, high in tube["windows"])) / one
    return found


def _canonical(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(mol) if mol is not None else None


def current(store, screen=None, screens=None):
    """The saved amounts for the project's present inputs, or None; never computes (reports read, they do not refit).
    ``screens``: the timepoints' comparisons read already, by sample id (``_fits``)."""
    if not store.has("tube-amounts"):   # none saved: no need for the inputs' key (it reads every spectrum's scans)
        return None
    cached = store.list("tube-amounts", input_hash=_fits(store, gather(store, screen), screen, screens)[1])
    return cached[-1] if cached else None


def amount_text(row):
    """One compound's ratio in one tube, as the short text shown in the table."""
    if row is None or row.get("amount") is None:
        return "no signal of its own" if row is not None else ""
    text = f"{row['amount']:.2f}"
    if row["high"] - row["low"] >= .01:
        text += f" ({row['low']:.2f}–{row['high']:.2f})"
    return text + (" ⚑" if row.get("flagged") else "")


def summary_html(result, link=False):
    """The ratios as HTML: one table of compounds by tubes, then each tube's checks and signals."""
    measured = [tube for tube in result["tubes"] if tube.get("measured")]
    if not measured:
        notes = "".join(f"<p>{escape(text)}</p>" for tube in result["tubes"] for text in tube["warnings"])
        return "<p>No amounts yet: add a 1H spectrum and predict the listed compounds.</p>" + notes
    names, standard = result["names"], result["standard_id"]
    unit = (escape(names.get(standard, "the chosen compound")) + " = 1") if standard else "the largest compound = 1"
    html = [f"<h3>Ratios ({unit})</h3>"]
    if not standard:
        suggested = result.get("suggested_standard_id")
        html.append("<p>No compound is set to 1 yet, so each tube is scaled to its own largest compound and tubes cannot "
                    "be compared. Choose the compound above"
                    + (f"; <b>{escape(names[suggested])}</b> would suit, since its signals neither move nor change between "
                       "the tubes." if suggested else ".") + "</p>")
    html.append("<table cellspacing='0' cellpadding='4'><tr><th align='left'>Compound</th>"
                + "".join(f"<th align='left'>{escape(tube['name'])}{' (start)' if tube['start'] else ''}</th>" for tube in measured) + "</tr>")
    rows = {tube["sample_id"]: {row["id"]: row for row in tube["measured"]["rows"]} for tube in measured}
    for identifier in names:
        if not any(identifier in rows[tube["sample_id"]] for tube in measured):
            continue
        cells = "".join("<td>" + escape(amount_text(rows[tube["sample_id"]].get(identifier))) + "</td>" for tube in measured)
        html.append(f"<tr><td>{escape(names[identifier])}{' (set to 1)' if identifier == standard else ''}</td>{cells}</tr>")
    html.append("</table><p>Ratios of ¹H integrals per hydrogen: the median over each compound's own signals, with their "
                "range. ⚑ marks signals that disagree by more than 15%, which usually means an overlap.</p>")
    for tube in measured:
        html.append(f"<h4>{escape(tube['name'])}</h4>")
        for row in tube.get("unassigned", []):
            low, high = row["range_ppm"]
            lost = next((item for item in tube.get("lost", []) if item["range_ppm"] == row["range_ppm"]), None)
            html.append(f"<p>{low:g}–{high:g} ppm: {row['total_hydrogens']:.1f} H of signal on the same scale, of which "
                        f"{max(row['unassigned_hydrogens'], 0):.1f} H belongs to no listed compound (a compound is missing from the list)"
                        + (f"; the starting tube held {lost['start_hydrogens']:.1f} H here, so "
                           f"{max(lost['start_hydrogens'] - lost['hydrogens'], 0):.1f} H gives no signal any more (out of solution, "
                           "broadened, or volatile)" if lost else "") + ".</p>")
        if tube.get("quantitative"):
            html.append(f"<p>{escape(tube['quantitative']['text'])}</p>")
        else:
            html.append("<p>The relaxation delay of this spectrum is not recorded, so the app cannot check that its "
                        "integrals are quantitative.</p>")
        html += [f"<p><b>Check:</b> {escape(text)}</p>" for text in tube["warnings"]]
        html.append("<p><b>Signals used</b></p><ul>")
        for row in tube["measured"]["rows"]:
            for signal in row["signals"]:
                if not signal.get("range_ppm"):
                    html.append(f"<li>{escape(names[row['id']])}: predicted {signal['predicted_ppm'][0]:.2f} ppm, "
                                f"{signal['hydrogens']:g} H: {signal['why']}</li>")
                    continue
                state = "used" if signal["used"] else "left out: " + signal["why"]
                extra = ""
                if signal.get("baseline_flagged"):
                    extra = (f"; the baseline beside the signal gives {signal['local_area'] / signal['whole_area']:.0%} of the "
                             "whole-spectrum baseline's area" if signal["whole_area"] else "; its two baselines disagree")
                actions = ""
                if link:
                    address = f"{tube['sample_id']}/{row['id']}/{signal['key']}"
                    actions = (f" <a href='signal:{'use' if signal.get('skip') else 'skip'}/{address}'>"
                               f"{'use it' if signal.get('skip') else 'leave out'}</a>")
                    if signal.get("baseline_flagged") or signal.get("baseline") == "local":
                        other = "whole" if signal.get("baseline") == "local" else "local"
                        actions += f" · <a href='signal:{other}/{address}'>use the {other} baseline</a>"
                html.append(f"<li>{escape(names[row['id']])}: {signal['observed_ppm']:.2f} ppm, {signal['hydrogens']:g} H "
                            f"(placed by {signal['located_by']}) → {signal['amount']:.2f}; {escape(state)}{escape(extra)}{actions}</li>")
        html.append("</ul>")
    return "".join(html) + changes_html(result)


def changes_html(result):
    """What changed between the tubes and the reactants' label signals, as HTML; empty when there is neither."""
    names, html = result["names"], []

    def signal(row):
        moved = f", moved {row['moved_ppm'] * 1000:+.0f} ppb" if row.get("moved_ppm") else ""
        return f"{row['ppm']:.2f} ({row['before']:.2f} → {row['after']:.2f} H{moved})"

    def title(group):
        if group["unchanged"]:
            return "Unchanged"
        return f"{'Rose' if group['factor'] > 1 else 'Fell'}, ×{group['low']:.2f}" + (f"–{group['high']:.2f}" if group["high"] / group["low"] > 1.01 else "")

    for pair in result.get("changes") or []:
        html.append(f"<h3>What changed: {escape(pair['before'])} → {escape(pair['after'])}</h3>")
        if pair.get("note"):
            html.append(f"<p>{escape(pair['note'])}</p>")
            continue
        rows = ([("Gone", pair["gone"])] + [(title(group), group["signals"]) for group in pair["groups"]] + [("New", pair["new"])])
        html.append("<table cellspacing='0' cellpadding='4'><tr><th align='left'>Change</th><th align='left'>Signals, ppm "
                    "(hydrogens before → after)</th></tr>"
                    + "".join(f"<tr><td>{escape(name)}</td><td>{escape(', '.join(signal(row) for row in signals))}</td></tr>"
                              for name, signals in rows if signals) + "</table>")
        if pair.get("check"):
            html.append(f"<p><b>Check:</b> {escape(pair['check'])}</p>")
        ledger = pair["ledger"]
        html.append(f"<p><b>Changed alike: one compound, or several.</b> Signals in one row changed by the same factor (within "
                    f"{tube_changes.TOLERANCE:.0%}). That is what the signals of one compound do, and it is also what two compounds do "
                    "when they happen to change by the same factor: on real tubes about one pair in seven of signals from different "
                    "compounds shared a row. New and gone signals have no factor, so they are listed and not split."
                    + (" A starting tube and one later tube cannot separate the products from each other: every product is simply "
                       "new. A second later tube can." if pair.get("from_start") else "") + "</p>")
        html.append(f"<p>In all, {ledger['lost']:.1f} H of signal fell or went and {ledger['gained']:.1f} H rose or appeared "
                    f"({ledger['before']:.1f} H before, {ledger['after']:.1f} H after; hydrogens of the compound set to 1; the later "
                    f"tube's axis was shifted by {pair['offset_ppm'] * 1000:+.0f} ppb to line the tubes up).</p>")
    labels = [label for label in result.get("labels") or [] if any(tube["signals"] or tube["note"] for tube in label["tubes"])]
    if labels:
        html.append("<h3>Label signals</h3><p>A methyl singlet or the CH₂ quartet of an ethyl group stays recognisable in whatever "
                    "its compound becomes. Each such signal is at least one compound that still carries the group; a signal that "
                    "no measured compound explains is a compound missing from the list.</p>")
    for label in labels:
        html.append(f"<p><b>{escape(names.get(label['candidate_id'], ''))}: {escape(label['name'])}, {label['hydrogens']:g} H, "
                    f"near {label['ppm']:.2f} ppm in the reactant</b></p><ul>")
        for tube in label["tubes"]:
            if tube["note"]:
                html.append(f"<li>{escape(tube['name'])}: {escape(tube['note'])}.</li>")
                continue
            unlisted = [row for row in tube["signals"] if not row["listed"]]
            listed = ", ".join(f"{row['ppm']:.2f} ({row['amount']:.2f}, {row['listed'] or 'no listed compound'})" for row in tube["signals"])
            held, other = sum(row["amount"] for row in tube["signals"]), tube.get("other_amount", 0.)
            total = ""
            if other >= tube_changes.LABEL_LEAST:   # the stretch's total beside what is explained: hidden multiplets show up here
                total = (f" The stretch within {tube_changes.LABEL_BAND_PPM:g} ppm holds {held + other:.2f} of this group in all: "
                         f"{held - sum(row['amount'] for row in unlisted):.2f} explained by measured compounds, "
                         f"{sum(row['amount'] for row in unlisted):.2f} in the signals no measured compound explains, and {other:.2f} "
                         "that is not resolved into separate signals (multiplets lying under one another).")
            html.append(f"<li>{escape(tube['name'])}: {len(tube['signals'])} signal{'' if len(tube['signals']) == 1 else 's'}"
                        + (f": {escape(listed)}. " if listed else ". ")
                        + (f"<b>{len(unlisted)} belong{'s' if len(unlisted) == 1 else ''} to no measured compound</b>, holding "
                           f"{sum(row['amount'] for row in unlisted):.2f}." if unlisted else
                           "Every one is explained by a measured compound." if listed else "")
                        + total + "</li>")
        html.append("</ul>")
    return "".join(html)
