"""Analyze many reactions in one go: one bundle per reaction in, one experiment and one summary per reaction out.

The chemist adds one bundle of files per reaction, each with its scheme in a text file, and clicks "Process all" in
the batch window. Two bundles are in ``examples/``.

A batch is a folder: ``batch.json`` (its reactions and their states, rewritten after every change, so a batch
closed half way goes on where it stopped) and one experiment folder (``.rnmr``) per reaction, which the window opens
like any other. ``Batch.add`` reads bundles into experiments; ``Batch.start`` analyzes the waiting ones in the
background, a few at once, each analysis in a process of its own (``runner.Runner``, the window's own route), and
writes a summary per reaction when it ends. Nothing here uses Qt: the window wraps the ``report`` callback in
signals.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import threading
import time
import traceback
import zipfile
from pathlib import Path

from .adapters import archives
from .models import BridgeError, new_id, timestamp
from .result_text import PHRASES

SCHEME_FILE = "scheme.txt"
FOR_PEOPLE = (".txt", ".md", ".pdf", ".docx", ".png", ".jpg")   # a bundle's notes and pictures: skipped without a word
STATE_FILE = "batch.json"
STATES = ("waiting", "running", "done", "failed", "stopped", "not ready")
ROLES = {"starting material": "reactants", "reactant": "reactants", "reagent": "reagents", "catalyst": "reagents",
         "solvent": "reagents", "product": "products", "compound": None,
         "internal standard": None, "standard": None}   # role word -> the reaction's list (None: listed only)
STANDARD_ROLES = ("internal standard", "standard")
TIMEPOINT_ROLES = ("starting material", "reaction", "after workup", "reference")   # reference: tubes.REFERENCE_ROLE
# What one analysis needs (its process and its prediction workers), from one batch run.
# Measured: peak 1.9-2.0 GB per reaction, taken with a quarter more; cores not measured apart (two
# prediction workers and the chain).
PER_REACTION_GB = 2.5
CORES_PER_REACTION = 4
MOST_AT_ONCE = 4
MINUTES_PER_REACTION = .7   # before any reaction of the batch has finished: 0.53-0.70 min each in that run
CONSULT_SECONDS = 15        # one call to the model: 7.5 to 22.4 s measured; up to 2 per reaction
TIMES_FILE = "analysis-times.json"   # beside this computer's record of consultation calls: the window's last analysis


def remember_analysis(seconds: float) -> None:
    """Keep how long the window's last whole analysis took, for the next batch's estimate (on this computer only)."""
    from .consult import ledger
    path = ledger().parent / TIMES_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"last_seconds": round(float(seconds), 1), "at": timestamp()}), encoding="utf-8")
    except OSError:   # the estimate then falls back to MINUTES_PER_REACTION
        pass


def last_analysis_minutes() -> float | None:
    """How long the window's last whole analysis took, in minutes; None when none was recorded here."""
    from .consult import ledger
    try:
        return float(json.loads((ledger().parent / TIMES_FILE).read_text(encoding="utf-8"))["last_seconds"]) / 60
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ---- the scheme file ---------------------------------------------------------------------------------------------

def read_scheme(text: str) -> dict:
    """What a bundle's ``scheme.txt`` says: ``{"name", "conditions", "reaction", "compounds": [{role, text, smiles,
    name}], "timepoints": [{name, role, files}], "notes": [sentences], "portions"}``; ``portions`` (a whole number from a
    ``portions: 2`` line, else None) is how many portions of its starting materials the vial holds.

    ``reaction`` is reaction SMILES ("reactants>reagents>products") from a ``reaction:`` line or a line that is one,
    "" when there is none. Each compound line (``starting material: benzaldehyde``) is resolved to a structure here:
    SMILES, a CAS number or a name the app knows (``ui.workbench.name_search``, on this computer only). A line that
    cannot be read gives one sentence in ``notes`` and is left out.
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    read = {"name": "", "conditions": "", "reaction": "", "compounds": [], "timepoints": [], "notes": [], "portions": None}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, colon, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not colon:
            if ">" in line and _reaction(line):
                read["reaction"] = line
            else:
                read["notes"].append(f"Line {number} of {SCHEME_FILE} ({line[:40]}) has no word before a colon, such as "
                                     "\"reagent: DBU\"; it was left out.")
            continue
        if key in ("name", "conditions"):
            read[key] = value
        elif key == "reaction":
            if _reaction(value):
                read["reaction"] = value
            else:
                read["notes"].append(f"Line {number} of {SCHEME_FILE} is not reaction SMILES (reactants>reagents>products); "
                                     "it was left out.")
        elif key in ROLES:
            found, problem = resolve(value)
            if found:
                read["compounds"].append({"role": key, "text": value, **found})
            else:
                read["notes"].append(f"Line {number} of {SCHEME_FILE}: {problem}")
        elif key == "portions":   # the chemist says how many portions of its starting materials the vial holds
            if value.isdigit() and int(value) >= 1:
                read["portions"] = int(value)
            else:
                read["notes"].append(f"Line {number} of {SCHEME_FILE}: portions takes a whole number (portions: 2); it was left out.")
        elif key == "timepoint":
            timepoint, problem = _timepoint(value)
            if timepoint:
                read["timepoints"].append(timepoint)
            else:
                read["notes"].append(f"Line {number} of {SCHEME_FILE}: {problem}")
        else:
            read["notes"].append(f"Line {number} of {SCHEME_FILE} starts with \"{key}\", which is not one of: name, "
                                 f"conditions, reaction, {', '.join(ROLES)}, timepoint, portions; it was left out.")
    return read


def _reaction(text):
    from rdkit.Chem import rdChemReactions
    parts = text.split(">")
    if len(parts) != 3 or not parts[0].strip():
        return False
    try:
        return rdChemReactions.ReactionFromSmarts(text, useSmiles=True) is not None
    except ValueError:
        return False


def resolve(text: str) -> tuple[dict | None, str]:
    """One compound as written in a scheme file: ``({"smiles", "name"}, "")``, or ``(None, sentence)`` saying why not.

    Tried in this order: a CAS number, SMILES ("O=Cc1ccccc1"), a whole name or abbreviation the app knows
    ("benzaldehyde", "DBU", "DCM"), then SMILES followed by a name ("CC1=CCC(=C(C)C)CC1 terpinolene"), for a
    compound the name table lacks. A name only partly matched is not taken; the sentence offers the closest one.
    """
    from rdkit import Chem
    from .ui.workbench import name_search   # no window: the table is plain data, its widgets are not made here
    text = text.strip()
    if not text:
        return None, "the compound is empty."
    number = name_search.cas_number(text)
    if number == "":
        return None, f"{text} looks like a CAS number, but its check digit does not fit."
    found = name_search.search(text, most=3)
    if number:
        whole = [entry for entry in found if number in entry.get("cas", ())]
        return ({"smiles": whole[0]["smiles"], "name": whole[0]["name"]}, "") if whole else (
            None, f"the CAS number {number} is not one the app knows here; write the compound's SMILES.")
    if " " not in text and Chem.MolFromSmiles(text) is not None:
        return {"smiles": Chem.MolToSmiles(Chem.MolFromSmiles(text)), "name": ""}, ""
    key = name_search._key(text)
    whole = [entry for entry in found if key in {name_search._key(name) for name in entry.get("names", ())}
             or key in entry.get("shorthand", ())]
    if whole:
        return {"smiles": whole[0]["smiles"], "name": text}, ""
    first, _, rest = text.partition(" ")
    if rest.strip() and Chem.MolFromSmiles(first) is not None:
        return {"smiles": Chem.MolToSmiles(Chem.MolFromSmiles(first)), "name": rest.strip()}, ""
    closest = f" (closest: {found[0]['name']})" if found else ""
    return None, f"\"{text}\" is not a name the app knows{closest}; write its SMILES or CAS number."


def _timepoint(value):
    """``30 min (reaction): crude/1, crude/2`` -> {name, role, files}."""
    head, colon, files = value.partition(":")
    match = re.fullmatch(r"\s*(.*?)\s*(?:\(([^)]*)\))?\s*", head)
    name, role = match.group(1), (match.group(2) or "reaction").strip().lower()
    if role not in TIMEPOINT_ROLES:
        return None, f"a timepoint's role is one of: {', '.join(TIMEPOINT_ROLES)} (\"{role}\" was given)."
    if not colon or not files.strip():
        return None, f"the timepoint \"{name}\" names no files (write \"timepoint: {name} ({role}): folder, file\")."
    return {"name": name or role.capitalize(), "role": role, "files": [item.strip() for item in files.split(",") if item.strip()]}, ""


# ---- a bundle into an experiment ---------------------------------------------------------------------------------

def peek(bundle: Path) -> dict:
    """What a bundle holds, read at once (no spectrum is read): ``{"name", "scheme", "scheme_source", "files",
    "problems"}``. ``scheme`` is ``read_scheme``'s dict or None, ``files`` the bundle's top-level items (relative
    names; the scheme file and notes for people left out), ``problems`` one sentence each, as the batch window lists a
    bundle before "Process all"."""
    bundle = Path(bundle)
    if bundle.suffix.lower() == ".zip":
        with zipfile.ZipFile(bundle) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            tops = {name.split("/")[0] for name in names}
            prefix = f"{next(iter(tops))}/" if len(tops) == 1 and any("/" in name for name in names) else ""
            inside = [name[len(prefix):] for name in names if name.startswith(prefix)]
            scheme_name = next((name for name in inside if name.lower() == SCHEME_FILE), None)
            text = archive.read(prefix + scheme_name).decode("utf-8-sig") if scheme_name else None
            items = sorted({name.split("/")[0] for name in inside})
    elif archives.is_archive(bundle):   # an archive that lists nothing without unpacking: looked at as the folder it holds
        with archives.unpacked(bundle) as folder:
            return peek(folder if folder.is_dir() else folder.parent)
    else:
        scheme_file = next((item for item in bundle.iterdir() if item.name.lower() == SCHEME_FILE), None)
        text = scheme_file.read_text(encoding="utf-8-sig") if scheme_file else None
        items = sorted(item.name for item in bundle.iterdir())
    scheme = read_scheme(text) if text is not None else None
    files = [item for item in items if item.lower() != SCHEME_FILE and not item.startswith((".", "_"))
             and Path(item).suffix.lower() not in FOR_PEOPLE]
    problems = list((scheme or {}).get("notes", []))
    if scheme is None:
        problems.append(f"No {SCHEME_FILE}: add one with the reaction (see the format), or a ChemDraw or RXN file.")
    if not files:
        problems.append("The bundle holds no spectrum or LC-MS run.")
    return {"name": (scheme or {}).get("name") or bundle.stem, "scheme": scheme, "scheme_source": SCHEME_FILE if scheme else "",
            "files": files, "problems": problems}


def read_bundle(bundle: Path, experiment: Path, scheme_text: str | None = None) -> dict:
    """Read one bundle (a folder, or an archive of one) into a new experiment at ``experiment``.

    ``scheme_text`` replaces the bundle's ``scheme.txt`` (the chemist corrected it in the batch window).
    Returns ``{"name", "conditions", "notes", "ready"}``: ``notes`` has one sentence per line or file that could not
    be read; ``ready`` is False when there is nothing to analyze (no scheme, or no NMR spectrum in the reaction
    timepoint), and then the last note says why. Spectra a timepoint line names go to that timepoint; every other
    file or folder of the bundle goes to the reaction timepoint.
    """
    from .analysis import AnalysisController
    from .store import Store
    from . import tubes
    bundle = Path(bundle)
    with contextlib.ExitStack() as opened:
        # an archive is read from a temporary copy: its one folder (a zip of the bundle's folder), else its content
        root = opened.enter_context(archives.unpacked(bundle)) if archives.is_archive(bundle) else bundle
        root = root if root.is_dir() else root.parent   # an archive of one file
        scheme_file = next((item for item in root.iterdir() if item.name.lower() == SCHEME_FILE), None)
        scheme_text = scheme_text if scheme_text is not None else (scheme_file.read_text(encoding="utf-8-sig") if scheme_file else None)
        scheme = read_scheme(scheme_text) if scheme_text is not None else None
        name = (scheme or {}).get("name") or bundle.stem
        notes = list((scheme or {}).get("notes", []))
        with Store(experiment) as store:
            controller = AnalysisController(store)
            store.put("analysis", dict(controller.analysis, title=name, conditions=(scheme or {}).get("conditions", ""),
                                       bundle=str(bundle)))
            standard = {"name": "", "choices": []}
            if scheme:
                _list_scheme(controller, scheme, notes)
                standard = describe(controller, scheme, notes)
            placed = {}
            own = controller.analysis["sample_id"]
            first_reaction = True
            for timepoint in (scheme or {}).get("timepoints", []):
                if timepoint["role"] == "reaction" and first_reaction:
                    sample, first_reaction = own, False
                    tubes.describe(controller, own, name=timepoint["name"], role="reaction")
                else:
                    sample = tubes.new_timepoint(controller, timepoint["name"], timepoint["role"])
                for item in timepoint["files"]:
                    path = (root / item).resolve()
                    if not path.is_relative_to(root.resolve()):   # "../x" or a full path: a bundle reads its own files only
                        notes.append(f"{item}, named in a timepoint line of {SCHEME_FILE}, lies outside the bundle; it was not read.")
                        continue
                    placed[os.path.normcase(str(path))] = (item, sample)
            items = [item for item in sorted(root.iterdir()) if item != scheme_file and not item.name.startswith((".", "_"))
                     and item.suffix.lower() not in FOR_PEOPLE and os.path.normcase(str(item.resolve())) not in placed]
            for path in items:
                _import(controller, path, None, notes, root)
            for key, (item, sample) in placed.items():
                path = Path(key)
                if not path.exists():
                    notes.append(f"{item}, named in a timepoint line of {SCHEME_FILE}, is not in the bundle.")
                    continue
                _import(controller, path, sample, notes, root)
            for sample in [own, *dict.fromkeys(sample for _, sample in placed.values())]:   # fractions are samples apart
                moved = tubes.split_fractions(controller, sample)
                if moved:
                    notes.append(f"{_and(moved)} {'gives' if len(moved) == 1 else 'give'} the same kind of spectrum as another "
                                 f"sample folder of its timepoint, so {'it is' if len(moved) == 1 else 'they are'} judged as "
                                 f"{'a sample' if len(moved) == 1 else 'samples'} of {'its' if len(moved) == 1 else 'their'} own.")
            from .headless import number_markers
            number_markers(controller)   # each compound's number and shape, as the window gives them
            has_scheme = bool(store.list("reaction")) or bool([item for item in store.list("candidate") if item.get("included", True)])
            has_proton = any(record.get("role") == "target" and record.get("sample_id", own) == own and record.get("dimension")
                             for record in store.list("experiment"))
            from .providers import load_settings
            st_now = load_settings(store)
            has_chrom_ms = bool(st_now.get("lcms_peaks") or st_now.get("observed_mz") or store.list("lcms-run"))
            if not has_scheme:
                notes.append(f"The bundle has no {SCHEME_FILE} and no scheme file it could read, so there is nothing to look for.")
            elif not (has_proton or has_chrom_ms):
                notes.append("The bundle has no NMR spectrum or chromatography/MS run for the reaction timepoint, so there is nothing to analyze.")
    return {"name": name, "conditions": (scheme or {}).get("conditions", ""), "notes": notes,
            "ready": has_scheme and (has_proton or has_chrom_ms), "standard": standard["name"], "standard_choices": standard["choices"]}


AMOUNT = re.compile(r"\(?\b\d+(?:\.\d+)?\s*(?:mol\s*%|mmol|equiv\.?|eq\.?|mg|g|ml|µl|ul|%|mm|m|nm)(?=\W|$)\)?", re.I)


def catalysts_in(conditions: str) -> list[tuple[str, str]]:
    """The catalysts a conditions text names, as ``[(name as written, SMILES)]``: each part of the text (between
    commas and semicolons, its amounts taken off: "[Ir(ppy)2(dtbbpy)]PF6 1 mol %" is "[Ir(ppy)2(dtbbpy)]PF6"), and each
    word of it, is looked up with ``reaction_candidates.catalyst`` (the candidate-list package's table: name or
    abbreviation to the species in the tube)."""
    from .reaction_candidates import catalyst as lookup
    found = {}
    for part in re.split(r"[;,]", conditions or ""):
        part = " ".join(AMOUNT.sub(" ", part).split())
        for name in [part, *part.split()]:
            smiles = lookup(name) if name else None
            if smiles and smiles not in found.values():
                found[name] = smiles
                break
    return list(found.items())


def list_catalysts(controller) -> list[str]:
    """List each catalyst the reaction's conditions name (``catalysts_in``) as a structure, once, origin "conditions":
    a photocatalyst written only in the conditions was never a compound the app looked for (seven
    vials of a photoredox screen). Returns the names newly listed."""
    from .tubes import _canonical
    reaction = (controller.store.list("reaction") or [{}])[-1]
    listed = {_canonical(item.get("smiles")) for item in controller.store.list("candidate")}
    added = []
    for name, smiles in catalysts_in(reaction.get("conditions") or ""):
        if _canonical(smiles) in listed:
            continue
        try:
            record = controller.add_structure(smiles, name, "smiles", source="conditions")
        except (BridgeError, ValueError):     # a structure reader that refuses a metal complex leaves it unlisted
            continue
        controller.store.put("candidate", dict(record, included=True, origin="conditions"))
        added.append(name)
    return added


def standard_of(scheme: dict) -> tuple[dict | None, list[dict]]:
    """The internal standard a scheme.txt names: ``(compound, [])`` when one is told, ``(None, choices)`` when the
    conditions speak of a standard but which compound it is cannot be told, ``(None, [])`` when nothing names one.

    Told by, in order: one line with the role "internal standard" (or "standard"); otherwise one compound whose name,
    or the name of the known standard of its structure, is in the part of the conditions that says "standard"
    ("...; mesitylene internal standard; ..."); otherwise one known standard named there though no line lists it.
    When nothing speaks of a standard: the one compound listed without a role whose structure is a known standard
    (a bundle may list a fluorinated internal standard as "compound:" beside the reaction's own species).
    """
    from .reaction_candidates import INTERNAL_STANDARDS
    from .tubes import _canonical
    compounds = scheme.get("compounds", [])
    written = [compound for compound in compounds if compound["role"] in STANDARD_ROLES]
    if written:
        return (written[0], []) if len(written) == 1 else (None, written)
    # clauses split at ";" and ", ", so "1,3,5-trimethoxybenzene" stays whole
    clauses = [part for part in re.split(r";|,\s", scheme.get("conditions", "").lower()) if "standard" in part]
    known = {_canonical(smiles): name.lower() for name, smiles in INTERNAL_STANDARDS}
    if not clauses:
        plain = [compound for compound in compounds if ROLES[compound["role"]] is None and _canonical(compound["smiles"]) in known]
        return (plain[0], []) if len(plain) == 1 else (None, [])

    def said(*names):
        return any(name and re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", clause) for name in names for clause in clauses)
    named = [compound for compound in compounds if said(compound["name"].lower(), known.get(_canonical(compound["smiles"]), ""))]
    if len(named) == 1:
        return named[0], []
    if not named:
        unlisted = [{"role": "internal standard", "text": name, "smiles": smiles, "name": name}
                    for name, smiles in INTERNAL_STANDARDS if said(name.lower())]
        if len(unlisted) == 1:
            return unlisted[0], []
    return None, named or [compound for compound in compounds if ROLES[compound["role"]] is None]


def describe(controller, scheme: dict, notes: list) -> dict:
    """What scheme.txt says beyond structures, into the experiment: its conditions on the reaction (the consultation
    and the report read them there), and its internal standard as the analysis's chosen one, listed and kept.

    The conditions are put on the reaction after its compounds are listed, so the list is the one the batch made
    before (conditions words decide which side products start ticked: a change to measure first).
    Returns ``{"name", "choices"}``: the standard chosen, or "" with the compounds to ask about (``{"name", "smiles"}``)
    when it is unclear."""
    store = controller.store
    reactions = store.list("reaction")
    if reactions and (scheme.get("conditions") or scheme.get("portions")):
        given = {key: scheme[key] for key in ("conditions", "portions") if scheme.get(key)}
        store.put("reaction", dict(reactions[-1], source=SCHEME_FILE, **given))
    found, choices = standard_of(scheme)
    if found:
        choose_standard(controller, found["name"] or found["smiles"], found["smiles"])
        return {"name": found["name"] or found["smiles"], "choices": []}
    if choices:
        notes.append(f"The conditions name an internal standard, but which compound it is could not be told from "
                     f"{SCHEME_FILE}; choose it in the batch window.")
    return {"name": "", "choices": [{"name": compound["name"] or compound["smiles"], "smiles": compound["smiles"]}
                                    for compound in choices]}


def choose_standard(controller, name: str, smiles: str) -> str | None:
    """Make ``name`` (``smiles``) the experiment's internal standard, listed, included and kept; returns its id."""
    from .reaction_candidates import choose_standard as choose, register_standard
    with controller.lock, controller.store.transaction():
        choose(controller, name, smiles)
        listed = register_standard(controller)
        candidate = controller.store.get("candidate", listed) if listed else None
        if candidate:
            controller.store.put("candidate", dict(candidate, included=True, kept=True, origin=candidate.get("origin") or "drawn"))
    return listed


def name_listed(store, names: dict) -> bool:
    """Put the names a chemist wrote (a scheme.txt's, SMILES -> name) on the compounds listed with those structures,
    over a name the app gave them: none, or one its reaction checklist recorded (the shipped table's name, "Product 1
    (C10H10O2)"); never over a name the chemist typed, which no checklist recorded. Returns whether a name changed.
    (The checklist names every compound it lists, so "only where there is no name" never applied.)"""
    from .tubes import _canonical
    wanted = {_canonical(smiles): name for smiles, name in names.items() if name}
    changed = False
    for candidate in store.list("candidate"):
        name, current = wanted.get(_canonical(candidate.get("smiles"))), candidate.get("name")
        given = {entry.get("name") for entry in candidate.get("generation_provenance", [])}
        if name and current != name and (not current or current in given):
            store.put("candidate", dict(candidate, name=name))
            changed = True
    return changed


def _list_scheme(controller, scheme, notes):
    """The scheme file's reaction and compounds into the experiment: one reaction record, as the window's scheme import."""
    lists = {"reactants": [], "reagents": [], "products": []}
    if scheme["reaction"]:
        reactants, reagents, products = scheme["reaction"].split(">")
        for key, part in zip(lists, (reactants, reagents, products)):
            lists[key] += [smiles for smiles in part.split(".") if smiles]
    named = {}
    loose = []
    for compound in scheme["compounds"]:
        target = ROLES[compound["role"]]
        if target is None:
            loose.append(compound)
            continue
        lists[target].append(compound["smiles"])
        if compound["name"]:
            named[compound["smiles"]] = compound["name"]
    if lists["reactants"]:
        text = ".".join(lists["reactants"]) + ">" + ".".join(lists["reagents"]) + ">" + ".".join(lists["products"])
        try:
            notes += controller.import_scheme(text=text)["notes"]
            from .headless import list_drawn_compounds
            list_drawn_compounds(controller)   # listed at once, as the window does when a scheme is read
        except BridgeError as error:
            notes.append(f"The scheme could not be read: {error}")
    elif lists["reagents"] or lists["products"]:
        notes.append(f"The scheme names no starting material, so its {'reagents' if lists['reagents'] else 'products'} "
                     "were listed as compounds without a reaction.")
        loose += [{"smiles": smiles, "name": named.get(smiles, "")} for smiles in lists["reagents"] + lists["products"]]
    store = controller.store
    name_listed(store, named)   # the names the chemist wrote, on the compounds the scheme listed
    for compound in loose:
        try:
            added = controller.add_structure(compound["smiles"], compound["name"], "smiles", source="bundle")
            store.put("candidate", dict(added, included=True, origin="drawn"))
        except (BridgeError, ValueError) as error:
            notes.append(f"{compound.get('name') or compound['smiles']} could not be listed: {error}")


def _import(controller, path, sample, notes, root):
    try:
        added = controller.import_path(path, sample_id=sample)
        notes += added.get("notes", [])
    except (BridgeError, OSError, ValueError) as error:
        notes.append(f"{path.relative_to(root)}: {error}")


# ---- what an analysis found ---------------------------------------------------------------------------------------

def summarize(store, screen_of=None) -> dict:
    """One reaction's results for the batch table: ``{"found", "tentative", "unexpected", "suggested",
    "next_experiment", "listed", "cost_usd"}``.

    ``found`` and ``tentative`` are the reaction timepoint's compounds of that result, each ``{id, name, marker,
    ratio}`` (``ratio`` against the compound whose ratio is 1, None when it has none); ``unexpected`` the found or
    tentative ones the scheme did not name, ``{id, name, marker, why}`` (``why``: where the compound came from);
    ``suggested`` the names of structures the analysis or the consultation proposes that nobody kept;
    ``next_experiment`` the first next step the app advises ("" when none); ``cost_usd`` what this experiment's
    consultations cost (None when a call's cost is unknown, 0 when none was made). ``screen_of(sample id)``: a
    timepoint's saved comparison (``screening_workflow.saved_screen``) from a caller that keeps them, as the window
    does; each is megabytes to read."""
    from . import consult, headless, next_experiment, result_text, tubes
    from .headless import SUGGESTION
    from .screening_workflow import saved_screen
    from .tubes import _canonical
    own = store.list("analysis")[-1]["sample_id"]
    screen_of = screen_of or (lambda sample_id: saved_screen(store, sample_id))
    screen = screen_of(own)
    candidates = {item["id"]: item for item in store.list("candidate") if item.get("included", True)}
    names = {key: result_text.label(dict(item, id=key)) for key, item in candidates.items()}
    reaction = (store.list("reaction") or [{}])[-1]
    schemed = {_canonical(smiles) for key in ("reactants", "reagents", "products") for smiles in reaction.get(key, [])}
    words = {}
    for row in (screen or {}).get("results", []):
        if row["candidate_id"] in candidates:
            words[row["candidate_id"]] = result_text.result(row, names, screen.get("fragments"))[0]
    judged, rule = {}, dict(words)   # a reply's word leads for every compound it judged (as lead_result)
    for key in list(words):
        line = consult.judged_line(store, key)
        if line:
            judged[key], words[key] = line["word"], consult.judged_state(line["word"])
    amounts = tubes.current(store, screen) if screen else None
    measured = tubes.with_balance(store, tubes.with_portions(store, [tube for tube in (amounts or {}).get("tubes", []) if tube["sample_id"] == own]))
    ratio = {row["id"]: row["amount"] for tube in measured for row in (tube.get("measured") or {}).get("rows", [])}

    def entry(key, **more):
        source = {"source": consult.SOURCE_REPLY, "word": judged[key]} if key in judged else {}
        return {"id": key, "name": names[key], "marker": candidates[key].get("marker", 0), **source, **more}

    found = [entry(key, ratio=ratio.get(key)) for key, word in words.items() if word == "found"]
    tentative = [entry(key, ratio=ratio.get(key)) for key, word in words.items() if word == "tentative"]
    seen_by_lcms = [entry(key, ratio=ratio.get(key)) for key, word in words.items() if word == "lcms"]   # its mass, not NMR
    why = {"suggested by the consultation": "suggested by the consultation", "suggested by the app": "suggested by the app",
           "drawn": "listed by the chemist", POOLED: "found or proposed in another reaction of the batch",
           "conditions": "named in the conditions"}
    named = schemed | {_canonical(item.get("smiles")) for item in candidates.values() if item.get("source") == "bundle"}
    unexpected = [entry(key, why=why.get(candidates[key].get("origin"), "a side product the app lists from the scheme"))
                  for key, word in words.items() if word in ("found", "tentative", "lcms")
                  and _canonical(candidates[key].get("smiles")) not in named]
    suggested = [record["name"] for record in store.list(SUGGESTION) if record.get("state") == "waiting"]
    suggested += [item.get("name") or item.get("smiles") for item in candidates.values()
                  if item.get("origin") == "suggested by the consultation" and not item.get("kept")]
    spectra = [record for record in store.list("experiment")
               if record.get("role") == "target" and record.get("sample_id", own) == own and record.get("dimension")]
    steps = next_experiment.steps(store, screen, spectra, measured, own) if screen else []
    advice = next((row["sentence"] for row in steps if row["kind"] != "none"), "")
    spent = consult.spent_here(store)
    return {"found": found, "tentative": tentative, "lcms": seen_by_lcms, "unexpected": unexpected, "suggested": suggested,
            "next_experiment": advice, "listed": len(candidates),
            "cost_usd": None if spent["unknown"] else round(spent["dollars"], 4), "timepoints": _timepoints(store, candidates, names, screen_of),
            "scheme_check": next((record["sentence"] for record in store.list(tubes.SCHEME_CHECK, id=own)), ""),
            # nothing analyzed (never, or cleared), nothing to tell: no product is "not found" before anything was compared
            "story": _story(store, screen, candidates, names, words, measured, reaction, advice, judged, rule)
                     if screen or store.list(headless.LCMS_EVIDENCE) else []}


def _with_reading(lines: list[dict], judged: dict, rule: dict, names: dict) -> list[dict]:
    """The story with one sentence, after its headline, naming the compounds whose verdict is the consultation's
    (Claude decides the undecided) and what the spectra alone said of each; unchanged without one."""
    from . import ai_services, consult
    from .result_text import WORDS
    if not judged:
        return lines
    said = "; ".join(f"{names[key]}: {word} ({consult.SOURCE_RULE}: {WORDS.get(rule.get(key), rule.get(key) or 'not compared')})"
                     for key, word in judged.items())
    line = {"text": f"{ai_services.first(consult.SOURCE_REPLY)} decides what the spectra alone left undecided: {said}.", "kind": "reading",
            "compounds": list(judged), "signals": []}
    at = next((number + 1 for number, item in enumerate(lines) if item["kind"] == "headline"), 0)
    return lines[:at] + [line] + lines[at:]


def _story(store, screen, candidates, names, words, measured, reaction, advice, judged, rule) -> list[dict]:
    """The story of ``summarize``: written from the Full analysis where one judged this experiment (``analysis_story``,
    under the app's own cautions), else the app's own with the consultation's sentence."""
    from . import detailed
    own = story(store, screen, candidates, names, words, measured, reaction, advice)
    told = detailed.reading(store)
    if told is None:
        return _with_reading(own, judged, rule, names)
    steps = ((detailed.latest(store).get("report") or {}).get("notes") or {}).get("next experiment") or []
    return ([line for line in own if line["kind"] == "caution"]
            + analysis_story(told, candidates, names, reaction, rule, steps[0]["text"] if steps else ""))


def analysis_story(told: dict, candidates: dict, names: dict, reaction: dict, rule: dict, settle: str = "") -> list[dict]:
    """The reaction told from a Full analysis's reading (``detailed.reading``), in the form of ``story``. The rows defer
    to the Analysis and so do these sentences: the app's rule said "cannot tell apart" of the one
    compound the Analysis had found and set to 1, and put the amount of a compound it recorded absent in doubt.
    ``rule``: the app's own state per compound, said of those the Analysis did not judge; ``settle``: the
    Analysis's first next experiment.

    In order: the compound its amounts are per mole of; each compound of the scheme, or drawn by the chemist, that it
    did not find; the others it found, largest first, compounds it could not tell apart in one sentence; what it did not
    judge; how many groups of signals it left without a structure; its next experiment. Solvents, standards and
    contaminants are left out, as in ``story``."""
    from .tubes import _canonical
    lines = []

    def say(kind, text, compounds=()):
        lines.append({"text": text, "kind": kind, "compounds": list(compounds), "signals": []})

    keyed = {key: _canonical(item.get("smiles")) for key, item in candidates.items()}
    group = {name: {_canonical(text) for text in reaction.get(name) or []} for name in ("reactants", "reagents", "products", "solvents")}
    listed = [key for key, item in candidates.items() if keyed[key] not in group["solvents"] and not item.get("background")]
    by = {key: told["by"][key] for key in listed if key in told["by"] and not told["by"][key].get("medium")}
    role = {key: "The intended product " if keyed[key] in group["products"] else "Starting material " if keyed[key] in group["reactants"]
            else "Reagent " if keyed[key] in group["reagents"] else "" for key in by}
    unit = told.get("reference") if told.get("reference") in by else None

    def amount(key):
        """ ": 0.48 (0.40 to 0.55)" as the Analysis wrote it, "" for the unit itself or without one."""
        text = by[key].get("amount_text") or ""
        if key == unit or not text:
            return ""
        first, _, more = text.partition(", ")
        return f": {first} ({more})" if more else f": {first}"

    if unit:
        word = by[unit]["word"].lower()
        say("headline", (f"{role[unit]}{names[unit]} ({word})." if role[unit] else f"The main compound is {names[unit]} ({word}).")
            + " The amounts here are per mole of it."
            + (f" It stands for its {by[unit]['covers']} listed stereoisomers together." if by[unit].get("covers", 1) > 1 else ""), [unit])
    for key, entry in by.items():   # what was expected and is not there
        if entry["word"] == "Not found" and (role[key] or candidates[key].get("origin") == "drawn"):
            most = f" (at most {entry['at_most']:.2g})" if entry.get("at_most") is not None else ""
            say("headline", f"{role[key]}{names[key]} is not found{most}.", [key])
    present = sorted((key for key, entry in by.items() if entry["word"] != "Not found" and key != unit),
                     key=lambda key: -((by[key].get("amount") or (0., 0.))[1]))
    sets, alike = {}, {}   # alike: the listed stereoisomers one recorded compound stands for, said once with its one amount
    for key in present:
        if by[key].get("set_name"):
            sets.setdefault(by[key]["set_name"], []).append(key)
        elif by[key].get("covers", 1) > 1:
            alike.setdefault(by[key]["key"], []).append(key)
    for key in present:
        entry = by[key]
        members = sets.get(entry.get("set_name") or "")
        same = alike.get(entry.get("key") or "") if members is None else None
        if same and unit and by[unit].get("key") == entry["key"]:
            continue   # the main compound's own stereoisomers: its sentence says so
        if same:
            if key == same[0]:
                say("product", f"{role[key]}{entry.get('name') or names[key]} ({entry['word'].lower()}){amount(key)}, for its "
                               f"{entry['covers']} listed stereoisomers together: the full analysis did not tell them apart.", same)
        elif members is None:
            say("product", f"{role[key]}{names[key]} ({entry['word'].lower()}){amount(key)}.", [key])
        elif key == members[0]:   # once per set
            together = f": together {entry['set_text']}" if entry.get("set_text") else ""
            word = (entry.get("set_word") or entry["word"]).lower()
            if len(members) == 1:
                say("product", f"{names[key]} ({word}) is one of “{entry['set_name']}”, which the full analysis could not tell apart{together}.", [key])
            else:
                say("product", f"The full analysis could not tell apart {', '.join(names[other] for other in members)} ({word}){together}.", members)
    unjudged = [key for key in listed if key not in told["by"] and rule.get(key) in PRESENT]
    if unjudged:
        say("product", "Not judged by the full analysis, so the app's own rule speaks: "
            + "; ".join(f"{names[key]} ({WORD_TEXT[rule[key]]})" for key in unjudged) + ".", unjudged)
    unknowns = sum(bool(item.get("unknown")) for item in told.get("unlisted") or [])
    if unknowns:
        say("open", f"The full analysis left {unknowns} group{'s' if unknowns != 1 else ''} of signals without a structure; its report describes "
            f"{'them' if unknowns != 1 else 'it'}.")
    if settle:
        say("open", f"The full analysis's first suggestion for what is open: {settle.rstrip('.')}.")
    return lines


WORD_TEXT = {state: PHRASES[state] for state in ("found", "tentative", "lcms", "apart")}
# "The intended product X cannot be told apart ...", not "is cannot be"
IS_WORD = {state: f"is {PHRASES[state]}" for state in ("found", "tentative", "lcms")} | {
    "apart": "fits, but every signal it has is shared with a look-alike"}   # "The intended product X fits, but ..."
SCREEN_SAID = {"hit": "The screen shows a hit in this vial", "trace": "The screen shows a trace of a cross product in this vial",
               "nothing": "The screen shows no cross product in this vial"}
PRESENT = ("found", "tentative", "apart", "lcms")


def _amount_text(row, standard_name, stated):
    """"about 0.26 per mesitylene (26 % of the loading)", by NMR, or by UV calibrated on a compound; "" without one."""
    if row is None:
        return ""
    if row.get("amount") is not None:
        text = f"about {row['amount']:.2g} per {standard_name}"
        if row.get("percent") is not None and stated:
            text += f" ({row['percent']:.0f} % of the loading, if the standard is {stated['standard_mmol']:.3g} mmol)"
        return text
    uv = row.get("uv") or {}
    if uv.get("per_standard") is not None:
        return f"about {uv['per_standard']:.2g} per {standard_name} by UV, calibrated on {uv.get('calibrant') or 'a compound the NMR counted'}"
    return ""


def story(store, screen, candidates, names, words, measured, reaction, advice) -> list[dict]:
    """The reaction told in plain sentences from the saved results, with no model, to explain to the chemist what
    is going on in the sample: ``[{"text", "kind", "compounds": [ids],
    "signals": [{"experiment_id", "ppm", "ppm2"}]}]`` in reading order, each part only when the data support it:

    - "caution": only what changes how everything else is read (the tube does not match its scheme; the LC-MS run is of
      another sample); the panel sets these apart above the rest;
    - "headline": what became of the limiting starting material and the main product, taken among the Found compounds
      first (a Tentative one is named as tentative);
    - "screen": a screen vial's call, in plain words;
    - "left": each starting material and reagent, and in what form; "product": each other compound with its amount,
      basis and origin, look-alikes in one sentence; "balance": where material went, when it does not close; "open":
      what is unexplained and the one experiment most likely to settle it;
    - "doubt": last, one sentence naming every compound whose amount is flagged, with what was measured.

    A flagged amount is never stated as a fact elsewhere (one screen's story printed "about 40 per mesitylene (4060 % of the
    loading)" as a main product). A compound not found gets no sentence unless it is the intended product."""
    from . import headless, tubes
    from .tubes import _canonical
    own = store.list("analysis")[-1]["sample_id"]
    lines = []

    kind = ["caution"]   # the part being told: each say() below sets it before its sentences

    def say(text, compounds=(), signals=()):
        lines.append({"text": text, "kind": kind[0], "compounds": list(compounds), "signals": list(signals)})

    # sentences saved at analysis time (the scheme check, the screen's reason, the balance) name a structure listed
    # without a name as the app named it ("Candidate 12"): told with its label ("C15H14N2 (by mechanism)")
    renamed = sorted(((item.get("name") or "", names[key]) for key, item in candidates.items()
                      if (item.get("name") or "") != names.get(key) and re.fullmatch(r"Candidate \d+", item.get("name") or "")),
                     key=lambda pair: -len(pair[0]))

    def relabel(text):
        for old, new in renamed:
            text = re.sub(rf"\b{re.escape(old)}\b", new, text)
        return text

    tube = (measured or [{}])[0]
    amounts = tube.get("measured") or {}
    rows = {row["id"]: row for row in amounts.get("rows", [])}
    standard = amounts.get("standard")
    standard_name = names.get(standard, "the compound set to 1") if standard else "the compound set to 1"
    stated = tube.get("stated")
    keyed = {key: _canonical(item.get("smiles")) for key, item in candidates.items()}
    group = {name: {_canonical(text) for text in reaction.get(name) or []} for name in ("reactants", "reagents", "products", "solvents")}
    doubts = {key: [flag for flag in (row.get("flags") or []) if flag.startswith(("fit and integral disagree", "above 100 %"))]
              for key, row in rows.items() if key in candidates and words.get(key) in PRESENT}
    doubts = {key: flags for key, flags in doubts.items() if flags}

    def amount(key):
        """Its amount as a statement, or "" when the amount is flagged (it is said with its doubt, last) or is more
        than was put in (a medium's "4201 % of the loading" is no statement about the reaction)."""
        if key in doubts or ((rows.get(key) or {}).get("percent") or 0.) > 100:
            return ""
        return _amount_text(rows.get(key), standard_name, stated)

    # what changes how everything else is read
    for record in store.list(tubes.SCHEME_CHECK, id=own):
        say(relabel(record["sentence"]))
    try:
        owner = headless.run_owner(store, own)
        if owner.get("own") is False:
            say(owner["why"])
    except Exception:
        pass

    # the headline: the limiting starting material and the main product
    kind[0] = "headline"
    reactants = [key for key, smiles in keyed.items() if smiles in group["reactants"]]
    # the compound set to 1 is left out of the products only when it is a standard, not the largest compound found
    is_standard = (tube.get("reference") or {}).get("by") in ("internal standard", "chosen")
    side = group["reagents"] | group["solvents"] | ({keyed.get(standard)} if is_standard else set())
    if stated and stated.get("portions") == 2:   # the batch's design: this vial was loaded twice (tubes.with_portions)
        say("This vial holds two portions of its starting material; each percentage is of the two together.")
    if stated and stated.get("loading_mmol"):
        lefts = [(rows.get(key, {}).get("percent"), key) for key in reactants if words.get(key) in PRESENT and key not in doubts]
        gone = [key for key in reactants if words.get(key) not in PRESENT]
        doubted = [key for key in reactants if words.get(key) in PRESENT and key in doubts]
        if gone:
            say(f"{names[gone[0]]} is not found: used up, or below what these spectra show.", [gone[0]])
        elif lefts and not doubted and all(left is not None for left, _ in lefts):
            left, key = min(lefts)
            note = stated.get("portions_note") or ""   # its level beside the other vials suggests more than one portion
            say(f"{names[key]} is left. {note[:1].upper()}{note[1:]}" if note else f"{names[key]}: about {left:.0f} % of its loading is left.",
                [key])
        elif doubted:   # present, but how much is left cannot be said: it is told with the doubts, last
            say(f"{names[doubted[0]]} is still present; how much of it is left is in doubt.", [doubted[0]])
    # the main product: the Found compound with the largest amount, in doubt or not (a doubt is said, no smaller one
    # takes its place: on one screen a 0.27 by-product was named while the real 0.44 product was in doubt); a Tentative one
    # only when no product is Found, and only with an amount not in doubt
    def product(key, word):
        return (words.get(key) == word and key in candidates and keyed[key] not in group["reactants"] | side
                and not candidates[key].get("form_of") and not candidates[key].get("background"))

    found_products = [key for key in words if product(key, "found")]
    measured = sorted((key for key in found_products if (rows.get(key) or {}).get("amount")), key=lambda key: -rows[key]["amount"])
    maybe = sorted((key for key in words if product(key, "tentative") and key not in doubts and (rows.get(key) or {}).get("amount")),
                   key=lambda key: -rows[key]["amount"]) if not found_products else []
    told = set()
    role = "product" if reactants else "compound"
    if measured:
        key = measured[0]
        said = ("its amount is in doubt" if key in doubts else
                "1 (the compound the others are measured against)" if key == standard else amount(key))
        say(f"The main {role} is {names[key]} (found)" + (f"; {said}" if key in doubts else f", {said}" if said else "") + ".", [key])
        told.add(key)
    elif maybe:
        key = maybe[0]
        said = amount(key)
        say(f"The main {role} may be {names[key]} (Possibly)" + (f", {said}" if said else "") + ".", [key])
        told.add(key)
    unmeasured = [key for key in found_products if key not in told and keyed[key] not in group["products"]]
    if reactants and not told and unmeasured:   # found, but no amount at all: named, not ranked
        say(f"{', '.join(names[key] for key in unmeasured)} {'is' if len(unmeasured) == 1 else 'are'} found, "
            "without an amount that holds.", unmeasured)
        told.update(unmeasured)
    for key, smiles in keyed.items():   # the intended product: what the spectra say of it
        if smiles in group["products"] and key not in told:
            if words.get(key) in PRESENT:
                said = amount(key)
                say(f"The intended product {names[key]} {IS_WORD[words[key]]}" + (f", {said}" if said else "") + ".", [key])
                told.add(key)
            else:
                say(f"The intended product {names[key]} is not found.", [key])

    # a screen vial's call
    kind[0] = "screen"
    shared = (store.list(SHARED, id=SHARED) or [None])[-1]
    if shared and shared.get("call"):
        say(f"{SCREEN_SAID.get(shared['call'], 'The screen calls this vial ' + shared['call'])}: {relabel(shared['why'])}")

    # what is left of each starting material and reagent, and in what form
    kind[0] = "left"
    forms = {}
    for key, item in candidates.items():
        if item.get("form_of") and words.get(key) in PRESENT:
            forms.setdefault(item["form_of"], []).append(key)
    for key, smiles in keyed.items():
        if smiles not in group["reactants"] | group["reagents"] or smiles == keyed.get(standard):
            continue
        present = words.get(key) in PRESENT
        shapes = forms.get(smiles, [])
        if present:
            said = amount(key)
            role = "Starting material" if smiles in group["reactants"] else "Reagent"
            say(f"{role} {names[key]}: {WORD_TEXT[words[key]]}" + (f", {said}" if said else "") + "."
                + (f" Also present as {', '.join(names[form] for form in shapes)}." if shapes else ""), [key, *shapes])
        elif shapes:
            say(f"{names[key]} is present as {', '.join(names[form] for form in shapes)}.", [key, *shapes])

    # every other compound: amount, basis and where it comes from; look-alikes in one sentence
    kind[0] = "product"
    solvent_names = [names[key] for key, smiles in keyed.items() if smiles in group["solvents"]]
    apart = []
    for key, word in words.items():
        if key not in candidates or word not in PRESENT or keyed[key] in group["reactants"] | group["reagents"] | group["solvents"]:
            continue
        if (key == standard and is_standard) or key in told or candidates[key].get("form_of") or candidates[key].get("background"):
            continue   # the tube's background (solvents, residues, water, grease) is no part of the reaction's story
        if word == "apart":
            apart.append(key)
            continue
        item, said = candidates[key], amount(key)
        source = str(item.get("source") or "")
        released = next((entry.get("reason") for entry in reversed(item.get("generation_provenance") or [])
                         if entry.get("role") == "Co-product of a step"), "")
        step = re.match(r"What leaves in this step: (.*?) \(", released or "")
        solvent = any(name and name.lower() in source.lower() for name in solvent_names)
        labelled = names[key] != (item.get("name") or "")   # its label already says where it came from ("... (by mechanism)")
        origin = ((f"first step: {item['steps'][0].rstrip('.')}" if labelled else f"by mechanism: {item['steps'][0].rstrip('.')}")
                  + ("; comes from the solvent" if solvent else "") if item.get("steps") else
                  f"released in the step {step.group(1)}" if step else
                  "a by-product of the reagent" if source.endswith("Reagent by-product") else
                  "a solvent or work-up residue" if source.startswith("Residue table") else
                  "" if labelled else
                  "found or proposed in another reaction of the batch" if item.get("origin") == POOLED else
                  "suggested by the consultation" if item.get("origin") == "suggested by the consultation" else "")
        say(f"{names[key]} ({WORD_TEXT[word]})" + (f", {said}" if said else "") + (f"; {origin}" if origin else "") + ".", [key])
    if apart:
        say(f"These spectra cannot tell apart {', '.join(names[key] for key in apart)}: each fits, none has a signal of its own.", apart)

    # where the material went: the balance, when it does not close
    kind[0] = "balance"
    for record in store.list(BALANCE, id=own):
        for line in record.get("lines") or []:
            say(relabel(line))

    # what is not explained, and the experiment most likely to settle it
    kind[0] = "open"
    fit = (screen or {}).get("mixture_fit") or {}
    if fit.get("explained_area") is not None and fit["explained_area"] < .9:
        say(f"About {100 * (1 - fit['explained_area']):.0f} % of the fitted 1H signal is explained by no listed compound.")
    evidence = (store.list(headless.LCMS_EVIDENCE, id=own) or [{}])[-1]
    if evidence.get("open_peaks"):
        say(f"{len(evidence['open_peaks'])} LC-MS peak{'s' if len(evidence['open_peaks']) != 1 else ''} no listed compound explains.")
    pieces = [record for record in store.list(headless.FRAGMENT, sample_id=own) if record.get("text")]
    if pieces:
        say("Open signals form: " + "; ".join(record["text"].split(". ")[0].rstrip(".") for record in pieces[:3]) + ".",
            signals=[signal for record in pieces[:3] for signal in record.get("signals") or []])
    if advice:
        say(f"Most likely to settle what is open: {relabel(advice)}")

    # last: every amount in doubt, in one sentence
    kind[0] = "doubt"
    if doubts:
        say("Amounts in doubt, not stated above: " + "; ".join(f"{names[key]} ({', '.join(flags)})" for key, flags in doubts.items()) + ".",
            list(doubts))
    return lines


def _timepoints(store, candidates, names, screen_of) -> list[dict]:
    """Every timepoint's own words, not only the reaction timepoint's: ``[{"sample_id", "name", "role", "acquired_at",
    "hours_after", "found", "tentative", "compared"}]``. ``hours_after`` counts from the reaction timepoint's first
    spectrum (a tube kept 71 h, a 15 h tube); ``compared`` is False for a timepoint no analysis compared yet."""
    from datetime import datetime
    from . import result_text, tubes
    own = store.list("analysis")[-1]["sample_id"]
    start = tubes.acquired_at(store, own)
    found = []
    for tube in tubes.tubes(store):
        screen = screen_of(tube["sample_id"])
        words = {}
        for row in (screen or {}).get("results", []):
            if row["candidate_id"] in candidates:
                words[row["candidate_id"]] = result_text.result(row, names, screen.get("fragments"))[0]
        when = tubes.acquired_at(store, tube["sample_id"])
        hours = ((datetime.fromisoformat(when) - datetime.fromisoformat(start)).total_seconds() / 3600 if when and start else None)
        found.append({"sample_id": tube["sample_id"], "name": tube.get("name") or tube["sample_id"], "role": tube["role"],
                      "acquired_at": when, "hours_after": round(hours, 2) if hours is not None else None,
                      "found": [names[key] for key, word in words.items() if word == "found"],
                      "tentative": [names[key] for key, word in words.items() if word == "tentative"], "compared": screen is not None})
    return found


# ---- comparing the reactions of a batch ---------------------------------------------------------------------------
# The vials of a screen compared: a call per vial (hit / trace / nothing) and yields against the standard. The rule for the calls is a reading of six real vials.

BACKGROUND_SHARE = .5   # a component in more than this share of a batch's reactions (and in 3 or more) is background
CONSUMED_SHARE = .25    # a starting material whose UV area (or NMR amount per standard) is under this share of the median
                        # in the other reactions that hold it, or whose UV peak is gone, counts as consumed
WEIGHT_UV = .03         # a new component has real weight with this share of its run's UV ...
WEIGHT_IONS = 2         # ... or a neutral mass this many ions agree on
RT_MATCH = .03          # min: one compound in two runs of one method elutes this close (0.012 min on the six real runs)
LAMBDA_MATCH = 8        # nm: ... with its UV maximum this close (or its neutral mass within MASS_REACH)
MASS_REACH = .5         # Da: a component within this of a listed compound's mass is that compound
INJECTION_EDGE = .1     # min after the injection zone in which no component counts as new
MOST_MASSES = 3         # new components named in a reaction's sentence, weightiest first
SEARCH_MIN = .3         # min either side of a starting material's peak in which its UV spectrum (or its ion) is looked for
TWO_PORTIONS = 1.7      # a vial whose substrate amount is this many times the other vials' (or more) holds two portions
MAY_PORTIONS = 1.4      # from this many times up to TWO_PORTIONS the ratio is said, and nothing decided
OUT_OF_LINE = 2.5       # ... unless it is this many times or more: then its amount is more likely misread than loaded
METALS = ("Ir", "Ru", "Pd", "Ni", "Cu", "Co", "Fe", "Rh", "Pt", "Au", "Ag", "Mn", "Cr")


def _components(run, others, solvents, elements=None, preformed=(), losses=None):
    """``lcms.components`` of one run, given the batch's other runs, the reaction solvent, the elements the flask holds
    the ions it holds as drawn and the losses its groups allow (tests stand in here)."""
    from .lcms import components
    return components(run, others=others, solvents=solvents, elements=elements, preformed=preformed, losses=losses)


def _saved_run(store):
    """The reaction timepoint's LC-MS run as ``lcms.saved_run`` gives it, or None."""
    from .lcms import saved_run
    from .providers import load_settings
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    runs = [record for record in [load_settings(store)] + store.list("lcms-run") if record.get("lcms_peaks")]
    if not runs:
        return None
    saved = next((record for record in runs if record.get("sample_id") == own), runs[0])
    traces = store.read_artifact(saved["lcms_traces"]) if saved.get("lcms_traces") else None
    return saved_run(saved, traces)


def _run_peak(run, component):
    """The run's UV peak a component stands on, or None."""
    if not (component.get("uv") or {}).get("share"):
        return None
    when = component["retention_time_min"]
    peak = min((peak for peak in run["peaks"] if peak.get("uv")), key=lambda peak: abs(peak["retention_time_min"] - when), default=None)
    return peak if peak is not None and abs(peak["retention_time_min"] - when) <= .02 else None


def _areas(peak) -> dict:
    return {name: float(channel.get("area") or 0) for name, channel in ((peak or {}).get("uv") or {}).get("channels", {}).items()}


def _uv_area(run, component) -> dict:
    """A component's UV peak areas by channel ({} when it has no UV peak)."""
    return _areas(_run_peak(run, component))


def _peak_spectrum(run, peak):
    """A UV peak's spectrum from ``lcms.MATCH_FROM_NM`` up (its stretch less the local background), or None without
    the run's diode-array spectra."""
    import numpy as np
    from .lcms import MATCH_FROM_NM, peak_stretch, stretch_spectrum
    array = run.get("array") if run else None
    if not array or not peak or not peak.get("uv"):
        return None
    start, end = peak_stretch(peak)
    spectrum = stretch_spectrum(array["time_min"], array["data"], start, end)[0]
    return np.asarray(spectrum)[np.asarray(array["labels"], dtype=float) >= MATCH_FROM_NM]


def _by_spectrum(run, reference, when):
    """The run's UV peak within ``SEARCH_MIN`` of ``when`` whose spectrum has the reference's shape
    (``lcms.match_factor`` of ``lcms.SAME_SHAPE`` or more), best match first; None when none has; "unknown" when the run
    keeps no diode-array spectra to compare."""
    from .lcms import SAME_SHAPE, match_factor
    if reference is None or not run or not run.get("array"):
        return "unknown"
    best, score = None, 0.
    for peak in run["peaks"]:
        if not peak.get("uv") or peak.get("zone") or abs(peak["retention_time_min"] - when) > SEARCH_MIN:
            continue
        spectrum = _peak_spectrum(run, peak)
        found = match_factor(reference, spectrum) if spectrum is not None and len(spectrum) == len(reference) else 0.
        if found >= SAME_SHAPE and found > score:
            best, score = peak, found
    return best


def _ion_height(run, mass, when):
    """The tallest [M+H]+ or [M+Na]+ extracted-ion signal within ``SEARCH_MIN`` of ``when`` in a run, or None when the
    run keeps no mass spectra."""
    import numpy as np
    from .lcms import ion_trace
    detectors = [detector for detector in (run or {}).get("detectors") or () if detector.get("kind") == "MS"]
    if mass is None or not detectors:
        return None
    tallest = 0.
    for detector in detectors:
        for shift in (1.00728, 22.98922):     # [M+H]+, [M+Na]+
            time, signal = ion_trace(detector, mass + shift)
            time = np.asarray(time, dtype=float)
            inside = np.abs(time - when) <= SEARCH_MIN
            if inside.any():
                tallest = max(tallest, float(np.asarray(signal)[inside].max()))
    return tallest


def _mass(smiles):
    """The neutral mass a component table gives this compound (a pre-formed ion a proton away from its own mass)."""
    from .reaction_candidates import component_mass
    return component_mass(smiles)


def loading_mmol(conditions: str) -> float | None:
    """Each starting material's amount when the conditions give one for all ("0.1 mmol of each substrate"), else None."""
    found = re.search(r"(\d*\.?\d+)\s*mmol\s+(?:of\s+)?each\s+(?:substrate|starting material|reactant)", conditions or "", re.I)
    return float(found.group(1)) if found else None


def standard_mmol(conditions: str) -> float | None:
    """The internal standard's amount when the part of the conditions that names it gives one ("mesitylene (0.05 mmol)
    internal standard"), else None."""
    for part in re.split(r";|,\s", conditions or ""):
        found = re.search(r"(\d*\.?\d+)\s*mmol", part, re.I) if "standard" in part.lower() else None
        if found:
            return float(found.group(1))
    return None


def catalyst_metal(conditions: str) -> tuple[str, str]:
    """The metal of a catalyst the conditions name ("[Ir(ppy)2(dtbbpy)]PF6": "Ir") and "photocatalyst" or "catalyst"
    (photocatalyst when the conditions speak of light); ("", "") when they name none."""
    metal = next((metal for metal in METALS if re.search(rf"(?<![A-Za-z]){metal}(?![a-z])", conditions or "")), "")
    light = re.search(r"\d\s*nm\b|lamp|light|led\b|photo", conditions or "", re.I)
    return metal, ("photocatalyst" if light else "catalyst") if metal else ""


def _reaction_facts(item, runs: bool = True) -> dict:
    """What compare needs of one reaction: its name, starting materials, listed compounds and their masses, standard,
    the words and amounts of its compounds, and its LC-MS run. ``item`` is a batch row (``name``, ``experiment``,
    ``summary``) or an experiment folder."""
    from .providers import load_settings
    from .reaction_candidates import INTERNAL_STANDARDS
    from .store import Store
    from .tubes import _canonical
    row = item if isinstance(item, dict) else {"experiment": str(item)}
    with Store(Path(row["experiment"])) as store:
        summary = row.get("summary") or summarize(store)
        reaction = (store.list("reaction") or [{}])[-1]
        candidates = {entry["id"]: entry for entry in store.list("candidate")}
        standard = load_settings(store).get("internal_standard") or {}
        run = _saved_run(store) if runs else None
        title = (store.list("analysis") or [{}])[-1].get("title")
    word = {entry["id"]: kind for kind in ("found", "tentative", "lcms") for entry in summary.get(kind, [])}
    ratio = {entry["id"]: entry.get("ratio") for kind in ("found", "tentative", "lcms") for entry in summary.get(kind, [])}
    by_smiles = {}
    for key, entry in candidates.items():
        canonical = _canonical(entry.get("smiles"))
        if canonical and (canonical not in by_smiles or key in word):
            by_smiles[canonical] = {"id": key, "name": entry.get("name") or entry.get("smiles"), "word": word.get(key, "not found"),
                                    "ratio": ratio.get(key), "smiles": entry.get("smiles"), "origin": entry.get("origin"),
                                    "included": entry.get("included", True)}
    starting = [smiles for smiles in (_canonical(text) for text in reaction.get("reactants", [])) if smiles]
    solvents = [smiles for smiles in (_canonical(text) for text in reaction.get("solvents", [])) if smiles]
    other = {smiles for smiles in (_canonical(text) for key in ("reagents", "solvents") for text in reaction.get(key, [])) if smiles}
    std = _canonical(standard.get("smiles")) if standard.get("smiles") else None
    if std is None:     # none chosen: a listed compound on the app's list of internal standards is taken for it
        usual = {_canonical(smiles) for _, smiles in INTERNAL_STANDARDS}
        std = next((smiles for smiles in by_smiles if smiles in usual), None)
        standard = {"name": by_smiles[std]["name"]} if std else {}
    known = list(dict.fromkeys(starting + sorted(other) + ([std] if std else [])))
    names = {smiles: (by_smiles.get(smiles) or {}).get("name") or smiles for smiles in known}
    zones = (run or {}).get("run", {}).get("zones") or {}
    return {"name": row.get("name") or title or Path(row["experiment"]).stem, "experiment": row["experiment"],
            "conditions": reaction.get("conditions") or "",
            "starting": starting, "known": known, "standard": std, "standard_name": standard.get("name", ""),
            "compounds": by_smiles, "run": run, "names": names, "masses": [(names[smiles], _mass(smiles)) for smiles in known],
            "solvents": [(names[smiles], _mass(smiles)) for smiles in solvents if _mass(smiles)],
            "first_min": float(zones.get("injection_until_min") or 0) + INJECTION_EDGE, "catalyst": catalyst_metal(reaction.get("conditions") or "")}


def _design(facts, amounts=None) -> list[dict]:
    """The design of a screen from each reaction's starting materials: per reaction ``{"reaction", "substrates",
    "role", "controls", "duplicates", "portions", "conversion"}``.

    ``role`` is "control" for a reaction with one starting material that another reaction combines with others,
    "combination" for one with two or more, "alone" otherwise. ``controls`` are the control reactions of a
    combination's starting materials; ``duplicates`` the reactions with the same starting materials. ``amounts`` is
    ``{smiles: {index: mol per mol of standard}}``: a reaction whose amount of a starting material is ``TWO_PORTIONS``
    times the other reactions' median (or more) is said to hold two portions of it (``portions``: {name: 2}); from
    ``OUT_OF_LINE`` times it is not read as portions (``out_of_line``: {name: ratio}; in a screen of single and double
    loadings, a ratio of three or four comes from a misread amount, such as the standard's) and that amount is used for
    no conversion. The
    conversion of a combination's starting material is read against its control's amount per portion
    (``conversion``: {name: {"per_standard", "reference", "converted", "basis"}}), not against the nominal loading."""
    sets = [frozenset(fact["starting"]) for fact in facts]
    amounts = amounts or {}
    found = []
    for index, (fact, held) in enumerate(zip(facts, sets)):
        combined = any(len(other) > 1 and held < other for other in sets)
        role = "combination" if len(held) > 1 else "control" if combined else "alone"
        controls = [other for other, kept in enumerate(sets) if len(held) > 1 and len(kept) == 1 and kept <= held]
        duplicates = [other for other, kept in enumerate(sets) if other != index and kept == held and held]
        found.append({"reaction": fact["name"], "index": index, "substrates": [fact["names"].get(smiles, smiles) for smiles in fact["starting"]],
                      "role": role, "controls": [facts[other]["name"] for other in controls], "control_indices": controls,
                      "duplicates": [facts[other]["name"] for other in duplicates], "duplicate_indices": duplicates,
                      "portions": {}, "portions_by_smiles": {}, "levels": {}, "out_of_line": {}, "conversion": {}})
    portions, misread = {}, set()   # (smiles, index) -> 2 for a vial holding two portions; (smiles, index) read too high
    for smiles, by_vial in amounts.items():
        for index, value in by_vial.items():
            rest = sorted(other for vial, other in by_vial.items() if vial != index)
            ratio = value / rest[len(rest) // 2] if rest and rest[len(rest) // 2] > 0 else 0
            name = facts[index]["names"].get(smiles, smiles)
            if ratio >= OUT_OF_LINE:
                misread.add((smiles, index))
                found[index]["out_of_line"][name] = round(ratio, 2)
            elif ratio >= TWO_PORTIONS:
                portions[(smiles, index)] = 2
                found[index]["portions"][name] = 2
                found[index]["portions_by_smiles"][smiles] = 2
            elif ratio >= MAY_PORTIONS:   # said as measured, not decided (tubes.with_portions)
                found[index]["levels"][smiles] = {"name": name, "ratio": round(ratio, 2)}
    for entry in found:
        index = entry["index"]
        for smiles in facts[index]["starting"]:
            mine = None if (smiles, index) in misread else amounts.get(smiles, {}).get(index)
            references = [amounts[smiles][other] / portions.get((smiles, other), 1) for other in entry["control_indices"]
                          if other in amounts.get(smiles, {}) and smiles in facts[other]["starting"] and (smiles, other) not in misread]
            if mine is None or not references:
                continue
            reference = sum(references) / len(references)
            name = facts[index]["names"].get(smiles, smiles)
            controls = [facts[other]["name"] for other in entry["control_indices"] if smiles in facts[other]["starting"]]
            halved = any(portions.get((smiles, other)) for other in entry["control_indices"] if smiles in facts[other]["starting"])
            entry["conversion"][name] = {
                "per_standard": mine, "reference": reference, "converted": max(0., 1 - mine / reference) if reference else None,
                "basis": f"NMR amount per standard against {_and(controls)}" + (" (taken per portion: it holds two)" if halved else "")}
    return found


def design(experiments) -> list[dict]:
    """The design of a screen (``_design``) from its reactions' records alone, without their LC-MS runs: which
    starting materials each reaction holds, controls and duplicates, two portions, conversion against the control."""
    facts = [_reaction_facts(item, runs=False) for item in experiments]
    return _design(facts, _nmr_amounts(facts))


def _nmr_amounts(facts) -> dict:
    """``{smiles: {index: mol per mol of standard}}`` of each reaction's starting materials, from the amounts its
    analysis measured (both read in its reaction timepoint)."""
    amounts = {}
    for index, fact in enumerate(facts):
        standard = fact["compounds"].get(fact["standard"]) if fact["standard"] else None
        unit = standard and standard.get("ratio")
        for smiles in fact["starting"]:
            compound = fact["compounds"].get(smiles)
            if unit and compound and compound.get("ratio") is not None:
                amounts.setdefault(smiles, {})[index] = compound["ratio"] / unit
    return amounts


POOLED = "pooled"           # the origin of a structure listed because another reaction of the batch found or was offered it
BALANCE = "balance"         # record per reaction timepoint (id = its sample_id): the balance sentences of its last analysis and "doubt", the compounds an over-group rests on
PRECURSOR_SHARE = .75       # a structure holds a starting material when it holds this share of its heavy atoms in one piece


def pooled(experiments) -> dict:
    """What each reaction of a batch should also look for: ``{reaction name: [{"smiles", "name", "from", "precursors"}]}``.

    A structure found (or called tentative) in one reaction, or proposed for it by the consultation, is a candidate in
    every other reaction that holds its precursors: the starting materials it holds ``PRECURSOR_SHARE`` of
    (``tubes._shared_share``), all of them. Reactions with one scheme (duplicates, the fractions and washes of one
    reaction in separate bundles) share everything; a combination gets its controls' products when it holds their
    starting materials. A structure that holds no starting material is not pooled (a reagent's product is the same
    in every reaction that has the reagent, and its own rules list it). In the study 11 of the 17 compounds never
    listed had been listed for a duplicate or a sibling."""
    from .tubes import _shared_share
    facts = [_reaction_facts(item, runs=False) for item in experiments]
    held = [set(fact["starting"]) for fact in facts]
    offers = []     # (structure, name, from, precursors)
    for fact in facts:
        for smiles, compound in fact["compounds"].items():
            if smiles in fact["known"] or not compound.get("included", True):
                continue
            if compound.get("origin") != "suggested by the consultation" and compound["word"] not in ("found", "tentative"):
                continue
            precursors = {start for start in fact["starting"] if _shared_share(start, smiles) >= PRECURSOR_SHARE}
            if precursors:
                offers.append((smiles, compound["name"], fact["name"], precursors))
    found = {fact["name"]: [] for fact in facts}
    for index, fact in enumerate(facts):
        listed = set(fact["compounds"])
        for smiles, name, source, precursors in offers:
            if source != fact["name"] and smiles not in listed and precursors <= held[index]:
                listed.add(smiles)
                found[fact["name"]].append({"smiles": smiles, "name": name, "from": source,
                                            "precursors": [fact["names"].get(start, start) for start in sorted(precursors)]})
    return found


def pool(experiments) -> dict:
    """List in each reaction's experiment what ``pooled`` offers it (origin ``POOLED``, source "pooled from <reaction>");
    returns ``{reaction name: [names listed]}``. The comparison of a reaction that gained structures must run again."""
    from .analysis import AnalysisController
    from .store import Store
    offered = pooled(experiments)
    added = {}
    for item in experiments:
        row = item if isinstance(item, dict) else {"experiment": str(item)}
        name = _reaction_facts(row, runs=False)["name"]
        if not offered.get(name):
            continue
        with Store(Path(row["experiment"])) as store:
            controller = AnalysisController(store)
            for offer in offered[name]:
                try:
                    record = controller.add_structure(offer["smiles"], offer["name"], "smiles", source=f"pooled from {offer['from']}")
                except (BridgeError, ValueError):
                    continue
                store.put("candidate", dict(record, included=True, origin=POOLED))
                added.setdefault(name, []).append(offer["name"])
    return added


def _tie(present: set, holders: dict) -> tuple[list, bool]:
    """Which starting material (or pair) a component goes with: ``(smiles list, exactly)``. Exactly: the reactions that
    show it are those that hold that starting material (or both of the pair); otherwise the starting materials every
    one of those reactions holds, if any."""
    singles = [smiles for smiles, where in holders.items() if where == present]
    if singles:
        return sorted(singles), True
    names = sorted(holders)
    pairs = [[first, second] for index, first in enumerate(names) for second in names[index + 1:]
             if holders[first] & holders[second] == present]
    if len(pairs) == 1:
        return pairs[0], True
    return sorted(smiles for smiles, where in holders.items() if present <= where), False


def _same(first, second) -> bool:
    """Whether two runs' components are one compound: they elute together and share a UV maximum or a neutral mass. The
    UV decides first: the mass read from weak ions differs from run to run."""
    if abs(first["retention_time_min"] - second["retention_time_min"]) > RT_MATCH:
        return False
    bands = [(part.get("uv") or {}).get("lambda_max_nm") if (part.get("uv") or {}).get("share") else None for part in (first, second)]
    if None not in bands:
        return abs(bands[0] - bands[1]) <= LAMBDA_MATCH
    masses = [part.get("neutral_mass") for part in (first, second)]
    return None not in masses and abs(masses[0] - masses[1]) <= MASS_REACH


def _features(parts) -> list[dict]:
    """The compounds of a batch, from its runs' components (``parts``: (reaction's index, component)): each is
    ``{"first", "members": {index: component}}``, the components that are one compound with its first (``_same``), one
    of a run at most. The components are taken in order of elution (the larger UV peak first where two elute
    together), not reaction by reaction, so the compounds do not depend on the order the reactions were added in."""
    def place(part):
        component, uv = part[1], part[1].get("uv") or {}
        return (component["retention_time_min"], -(uv.get("share") or 0), uv.get("lambda_max_nm") or 0, component.get("neutral_mass") or 0)
    features = []
    for index, component in sorted(parts, key=place):
        home = next((feature for feature in features if index not in feature["members"] and _same(feature["first"], component)), None)
        if home is None:
            home = {"first": component, "members": {}}
            features.append(home)
        home["members"][index] = component
    return features


def _label(component) -> str:
    """How a component is named in a sentence: its main ion, or its UV peak when it has no ion."""
    if component.get("mass_from"):
        return f"m/z {round(component['mass_from'][0]['mz'])}"
    return f"the UV peak at {component['retention_time_min']:.2f} min"


def _weight(component) -> str:
    """What gives a component real weight ("34 % of the UV", "3 ions agree"), or "" when nothing does."""
    share = (component.get("uv") or {}).get("share") or 0
    if share >= WEIGHT_UV:
        return f"{100 * share:.0f} % of the UV"
    if len(component.get("mass_from") or ()) >= WEIGHT_IONS:
        return f"{len(component['mass_from'])} ions agree"
    return ""


def _area(feature, index, channel):
    return feature["members"][index]["uv_area"].get(channel, 0.) if index in feature["members"] else 0.


def compare(experiments, standard_amount: float | None = None) -> dict:
    """Compare the reactions of one batch: which LC-MS components go with which starting materials, a call per
    reaction, and amounts against the internal standard.

    ``experiments``: batch rows (``name``, ``experiment``, ``summary``) or experiment folders. ``standard_amount``:
    the internal standard's amount in mmol, when the chemist gave it (the conditions are read for it first).

    Each run is reduced to its components (``lcms.components``, given the other runs and the reaction solvent), and
    components of different runs that elute together with one UV maximum or one neutral mass are one compound
    (``_same``). A compound in more than ``BACKGROUND_SHARE`` of the reactions (and three or more) is background; one
    with a listed compound's mass is that compound (``known``); one with the isotope pattern of a metal the conditions
    name is the catalyst; the others are tied to the starting material, or pair, present exactly where they are
    (``_tie``). A starting material is consumed in a reaction when its UV peak is gone there, or is under
    ``CONSUMED_SHARE`` of the median in the other reactions that hold it (by absolute area; shares of a run's UV are
    not comparable between runs); likewise its NMR amount per mol of standard.

    Returns ``{"ions", "summary", "yields", "needs"}``:
    ``ions``: ``{"rows": [...], "background": [...]}``, one row per compound: ``{"label", "mz", "neutral_mass", "rt",
    "uv_share", "uv_shares"`` (its share of each reaction's UV area, by reaction name: the screen map's)``, "reactions", "tied_to", "exactly", "background", "known"}``.
    ``summary``: ``[{"reaction", "call", "why", "new_masses", "consumed", "new"}]``: "hit" when a starting material is
    consumed and a new component has real weight (``WEIGHT_UV`` of the UV, or ``WEIGHT_IONS`` ions agreeing on its
    mass); "trace" when new components tied exactly to its starting materials appear otherwise; "nothing" when none
    does. A structure NMR calls found makes no call by itself; the sentence says what the call rests on.
    ``yields``: ``[{"reaction", "standard", "standard_mmol", "loading_mmol", "rows": [{"name", "kind", "word",
    "per_standard", "mmol", "percent"}], "note", "short_note"}]``.
    ``needs`` lists "standard_amount" when a standard is chosen but its amount is not known."""
    facts = [_reaction_facts(item) for item in experiments]
    count = len(facts)
    holders = {}
    for index, fact in enumerate(facts):
        for smiles in fact["starting"]:
            holders.setdefault(smiles, set()).add(index)
    names = {smiles: name for fact in facts for smiles, name in fact["names"].items()}
    runs = [fact["run"] for fact in facts]
    parts = []
    for index, fact in enumerate(facts):
        if fact["run"] is None:
            continue
        try:
            from . import consult, ions
            flask = fact["known"] + list(fact["compounds"])
            found = _components(fact["run"], [run for other, run in enumerate(runs) if other != index and run is not None], fact["solvents"],
                                elements=ions.elements(flask) | consult.conditions_elements(fact["conditions"]),
                                preformed=ions.preformed(flask), losses=ions.group_losses(flask))
        except Exception:   # a run kept without its traces, or an older form: this reaction is compared without LC-MS
            traceback.print_exc()
            continue
        for component in found:
            if component.get("background") or component.get("contaminant") or not (
                    component.get("neutral_mass") is not None or (component.get("uv") or {}).get("share")):
                continue
            parts.append((index, dict(component, uv_area=_uv_area(fact["run"], component))))
    features = _features(parts)
    metal_counts = {}
    for feature in features:
        present = set(feature["members"])
        members = list(feature["members"].values())
        strongest = max(members, key=lambda part: ((part.get("uv") or {}).get("share") or 0, len(part.get("mass_from") or ())))
        patterns = [(part.get("isotopes") or {}).get("pattern") for part in members]
        named = {facts[index]["catalyst"][0] for index in present} - {""}
        metal = next((pattern for pattern in named if 2 * patterns.count(pattern) > len(patterns)), "")   # in most of its members
        known = next((name for index, part in feature["members"].items() if part.get("neutral_mass") is not None   # its own reaction's
                      for name, mass in facts[index]["masses"] if mass and abs(mass - part["neutral_mass"]) <= MASS_REACH), "")
        tied, exactly = _tie(present, holders)
        # in most reactions, but not exactly where one starting material is (that is the starting material, or its product)
        background = (not known and not metal and not (exactly and len(tied) == 1)
                      and len(present) >= 3 and len(present) > BACKGROUND_SHARE * count)
        if background or known or metal:
            tied, exactly = [], False
        feature.update(present=present, strongest=strongest, metal=metal, known=known, background=background,
                       tied=tied, exactly=exactly)
        if metal:
            metal_counts.setdefault(metal, []).append(feature)
    catalyst = {}
    for metal, group in metal_counts.items():   # the metal compound in most reactions is the catalyst cation itself
        main = max(group, key=lambda feature: (len(feature["present"]), max(part.get("mass_from", [{}])[0].get("snr", 0) if part.get("mass_from") else 0
                                                                            for part in feature["members"].values())))
        catalyst[metal] = main
        for feature in group:
            kind = next(facts[index]["catalyst"][1] for index in feature["present"] if facts[index]["catalyst"][0] == metal)
            feature["known"] = (f"the {kind} cation named in the conditions" if feature is main
                                else f"a species of the {kind} named in the conditions")
    rows = []
    for feature in features:
        part = feature["strongest"]
        rows.append({"label": _label(part), "mz": round(part["mass_from"][0]["mz"]) if part.get("mass_from") else None,
                     "neutral_mass": part.get("neutral_mass"), "rt": round(part["retention_time_min"], 2),
                     "uv_share": max(((member.get("uv") or {}).get("share") or 0) for member in feature["members"].values()),
                     "uv_shares": {facts[index]["name"]: (member.get("uv") or {}).get("share") for index, member in feature["members"].items()},
                     "reactions": [facts[index]["name"] for index in sorted(feature["present"])], "indices": sorted(feature["present"]),
                     "tied_to": [names.get(smiles, smiles) for smiles in feature["tied"]], "tied_smiles": feature["tied"],
                     "exactly": feature["exactly"], "background": feature["background"], "known": feature["known"],
                     "catalyst": bool(feature["metal"]),
                     "ions": sorted({round(member["mass_from"][0]["mz"], 2) for member in feature["members"].values() if member.get("mass_from")}),
                     "masses": sorted({round(member["neutral_mass"], 3) for member in feature["members"].values()
                                       if member.get("neutral_mass") is not None})})
    own_feature = {}    # each starting material's UV peak, to tell where it is consumed
    for smiles, where in holders.items():
        name = names.get(smiles, smiles)
        if len(where) < 2:
            continue
        matched = [feature for feature in features if feature["known"] == name and any(part["uv_area"] for part in feature["members"].values())]
        if not matched:     # a starting material that does not ionize: the UV peak only (and in most of) its reactions show
            matched = [feature for feature in features if not feature["known"] and not feature["background"] and len(feature["present"]) >= 2
                       and feature["present"] <= where and 2 * len(feature["present"]) >= len(where)
                       and not any(feature["present"] <= other for key, other in holders.items() if key != smiles)
                       and 2 * sum(part.get("neutral_mass") is None for part in feature["members"].values()) >= len(feature["members"])
                       and any(part["uv_area"] for part in feature["members"].values())]
        if matched:
            own_feature[smiles] = max(matched, key=lambda feature: sum(max(part["uv_area"].values(), default=0)
                                                                        for part in feature["members"].values()))
    lines_of, amounts = [], {}
    for index, fact in enumerate(facts):
        amount = standard_amount if standard_amount else standard_mmol(fact["conditions"])
        loading = loading_mmol(fact["conditions"])
        std = fact["compounds"].get(fact["standard"]) if fact["standard"] else None
        std_ratio = std and std.get("ratio")
        lines = []
        for smiles, compound in fact["compounds"].items():
            if smiles in fact["known"] and smiles not in fact["starting"] or compound["word"] != "found" and smiles not in fact["starting"]:
                continue
            kind = "starting material" if smiles in fact["starting"] else "new"
            per = compound["ratio"] / std_ratio if compound.get("ratio") is not None and std_ratio else None
            mmol = per * amount if per is not None and amount else None
            lines.append({"name": compound["name"], "kind": kind, "word": compound["word"], "per_standard": per, "mmol": mmol,
                          "percent": 100 * mmol / loading if mmol is not None and loading else None, "smiles": smiles})
            if kind == "starting material" and per is not None:
                amounts.setdefault(smiles, {})[index] = per
        lines_of.append((lines, amount, loading, std_ratio))
    layout = _design(facts, amounts)
    summary, yields, needs = [], [], []
    for index, fact in enumerate(facts):
        lines, amount, loading, std_ratio = lines_of[index]
        consumed, told, untold = [], [], []
        for smiles in fact["starting"]:
            name = names.get(smiles, smiles)
            feature = own_feature.get(smiles)
            others = [other for other in holders[smiles] if other != index]
            said = _consumption(feature, index, others, facts, name, _mass(smiles)) if feature and others else None
            if said is not None:     # its UV peak (by time, or by spectrum) or its ion told
                told.append(name)
                if said:
                    consumed.append(said)
                continue
            nmr = amounts.get(smiles, {})
            rest = sorted(value for other, value in nmr.items() if other != index)
            if index in nmr and rest:
                told.append(name)
                if nmr[index] < CONSUMED_SHARE * rest[len(rest) // 2]:
                    consumed.append(f"{name} is mostly used up (by NMR against the standard, "
                                    f"{100 * nmr[index] / rest[len(rest) // 2]:.0f} % of that in the other reactions with {name})")
            elif feature and others:
                untold.append(name)
        own_peaks = [id(feature) for feature in own_feature.values()]
        new = [feature for feature in features if index in feature["present"] and not feature["background"] and not feature["known"]
               and id(feature) not in own_peaks
               and feature["exactly"] and set(feature["tied"]) <= set(fact["starting"])
               and feature["members"][index]["retention_time_min"] >= fact["first_min"]]
        new.sort(key=lambda feature: (-((feature["members"][index].get("uv") or {}).get("share") or 0),
                                      -len(feature["members"][index].get("mass_from") or ())))
        weighty = [feature for feature in new if _weight(feature["members"][index])]
        controls = set(layout[index]["control_indices"])
        product = [feature for feature in weighty if not feature["present"] & controls]   # absent from every control vial
        said_new = _new_words(weighty or new, index, fact, names)
        used = "; ".join(consumed)
        if consumed and product:
            call, why = "hit", f"{_first(used)}; {_new_words(product, index, fact, names)}."
        elif consumed and weighty:
            call, why = "trace", (f"{_first(used)}, but its weighty components are also in the control "
                                  f"vial{'s' if len(controls) > 1 else ''} {_and([facts[other]['name'] for other in sorted(controls)])}: {said_new}.")
        elif new:
            call = "trace"
            why = (f"{_first(used)}, but its new components are weak: {said_new}." if consumed else
                   f"{_first(said_new)}; by MS only, and " + ("no starting material is used up." if told
                                                               else "whether a starting material is used up cannot be told."))
        else:
            call = "nothing"
            why = "No component is tied to its starting materials beyond what the reactions share" + (f"; {used}." if used else
                  "; no starting material is used up." if told else ".")
        metal = fact["catalyst"][0]
        if metal in catalyst and index not in catalyst[metal]["present"]:
            why += f" The {fact['catalyst'][1]} cation ({_label(catalyst[metal]['strongest'])}) is not seen in this reaction."
        if untold:
            why += (f" Whether {_and(untold)} {_is(untold)} used up cannot be told here: its UV peak is not matched by time "
                    "or spectrum, and nothing else of its own is measured.")
        found_new = [line["name"] for line in lines if line["kind"] == "new"]
        if found_new:
            why += f" NMR calls {_and(found_new)} found, which alone does not make a hit."
        summary.append({"reaction": fact["name"], "call": call, "why": why,
                        "new_masses": list(dict.fromkeys(   # one main ion named once
                            str(round(part["mass_from"][0]["mz"])) if part.get("mass_from") else f"UV {part['retention_time_min']:.2f} min"
                            for part in (feature["members"][index] for feature in (weighty or new)))),
                        "consumed": consumed, "new": found_new})
        note = short = ""
        if not fact["standard"]:
            note, short = "No internal standard is chosen, so no amount is given against one.", "No standard chosen"
        elif std_ratio is None:
            note = f"{fact['standard_name']} has no amount in this reaction's spectrum, so nothing is measured against it."
            short = f"No amount of {fact['standard_name']} here"
        elif not amount:
            note = f"Give the amount of {fact['standard_name']} for amounts in mmol and yields."
            short = f"Needs the amount of {fact['standard_name']}"
            if "standard_amount" not in needs:
                needs.append("standard_amount")
        elif not loading:
            note = "The conditions give no loading (\"0.1 mmol of each substrate\"), so no yield is given."
            short = "No loading in the conditions"
        yields.append({"reaction": fact["name"], "standard": fact["standard_name"], "standard_mmol": amount,
                       "loading_mmol": loading, "rows": lines if std_ratio else [], "note": note, "short_note": short})
    keep_shared(facts, rows, summary, layout)
    return {"ions": {"rows": [row for row in rows if not row["background"]], "background": [row for row in rows if row["background"]]},
            "summary": summary, "yields": yields, "needs": needs, "design": layout}


def _consumption(feature, index, others, facts, name, mass):
    """Whether a starting material is used up in reaction ``index``, from its own evidence against the other
    reactions that hold it: "" when it is not, a sentence when it is, None when its UV peak and ion cannot tell.

    Its UV peak is compared by absolute area on the channel all its runs share. Where no peak stands at its time,
    the run's UV peaks within ``SEARCH_MIN`` are searched for its UV spectrum (a peak that moved, or one picked at
    another time, is still the compound); without diode-array spectra its [M+H]+ or [M+Na]+ trace is compared instead.
    A missing match by retention time alone is never consumption."""
    shared = set.intersection(*(set(part["uv_area"]) for part in feature["members"].values() if part["uv_area"]))
    channel = max(shared, key=lambda key: sum(_area(feature, other, key) for other in feature["present"]), default=None)
    seen = sorted(_area(feature, other, channel) for other in others if other in feature["present"]) if channel else []
    if not seen or not seen[len(seen) // 2]:
        return None
    middle = seen[len(seen) // 2]
    when = feature["strongest"]["retention_time_min"]

    def judged(area, where=""):
        if area < CONSUMED_SHARE * middle:
            return (f"{name} is mostly used up (its UV peak{where} is {100 * area / middle:.0f} % of that in the other "
                    f"reactions with {name})")
        return ""
    if index in feature["present"]:
        return judged(_area(feature, index, channel))
    source = next(other for other, part in feature["members"].items() if part is feature["strongest"])
    reference = _peak_spectrum(facts[source]["run"], _run_peak(facts[source]["run"], feature["strongest"]))
    found = _by_spectrum(facts[index]["run"], reference, when)
    if found == "unknown":      # no diode-array spectra: its ion trace
        mine = _ion_height(facts[index]["run"], mass, when)
        theirs = sorted(height for height in (_ion_height(facts[other]["run"], mass, when) for other in others) if height)
        if mine is None or not theirs:
            return None
        if mine < CONSUMED_SHARE * theirs[len(theirs) // 2]:
            return f"{name} is used up (its ion near {when:.2f} min, which the other reactions with {name} show, is under a quarter of theirs)"
        return ""
    if found is None:
        return (f"{name} is used up (no UV peak within {SEARCH_MIN:.1f} min of {when:.2f} min has its UV spectrum, which the "
                f"other reactions with {name} show)")
    return judged(_areas(found).get(channel, 0.), f", found by its UV spectrum at {found['retention_time_min']:.2f} min,")


SHARED = "batch-shared"     # the record kind; one record (this id) per experiment, replaced at each comparison


def keep_shared(facts, rows, summary, layout=None) -> None:
    """Keep on each reaction's own experiment what the batch found about it (``SHARED``), so that what reads one
    experiment (the consultation, the evidence table) can tell a mass every reaction shares from one of its own.

    ``{"id": "batch-shared", "compared_at", "reactions": [names of the batch], "reaction", "screen", "call", "why", "consumed", "portions",
    "shared": [component], "catalyst": [component], "tied": [component], "known": [component]}``, a component being
    ``{"label", "rt", "mz", "ions", "masses", "uv_share", "reactions", "tied_to", "exactly", "known"}`` (``ions``: the
    main ion of each run's member, ``masses``: their neutral masses). ``shared`` is the background (in most reactions);
    ``catalyst`` the compounds of the catalyst the conditions name; ``tied`` and ``known`` those of this reaction's run
    tied to its starting materials or naming a listed compound. ``screen``: whether the batch is a screen this
    reaction belongs to (``layout``, the design: some reaction combines starting materials that others hold alone, and
    this one is a control or a combination); only then is ``call`` kept (the fractions of one reaction, or single
    substrates with no combination, have no cross product to call). ``portions``: {canonical SMILES: 2} for a starting
    material the design reads as two portions in this reaction (``tubes.with_portions`` reads the loading per it);
    ``levels``: {canonical SMILES: {"name", "ratio"}} for one between ``MAY_PORTIONS`` and ``TWO_PORTIONS`` times the
    median of the other vials, said as measured.
    Written with ``Store.put`` only: no revision is bumped and no comparison input changes, so nothing is compared
    again and no word moves."""
    from .store import Store
    keys = ("label", "rt", "mz", "ions", "masses", "uv_share", "reactions", "tied_to", "exactly", "known")
    pick = lambda row: {key: row[key] for key in keys}  # noqa: E731
    shared = [pick(row) for row in rows if row["background"]]
    catalyst = [pick(row) for row in rows if row["catalyst"]]
    batch = [fact["name"] for fact in facts]
    combined = any(entry["role"] == "combination" for entry in layout or [])
    for index, fact in enumerate(facts):
        line = summary[index]
        entry = (layout or [{}] * len(facts))[index]
        screened = combined and entry.get("role") in ("control", "combination")
        own = [row for row in rows if index in row["indices"] and not row["background"] and not row["catalyst"]]
        record = {"id": SHARED, "compared_at": timestamp(), "reactions": batch, "reaction": fact["name"], "screen": screened,
                  "call": line["call"] if screened else "", "why": line["why"] if screened else "", "consumed": line["consumed"],
                  "portions": dict(entry.get("portions_by_smiles") or {}), "levels": dict(entry.get("levels") or {}),
                  "shared": shared, "catalyst": catalyst,
                  "tied": [pick(row) for row in own if row["tied_to"] and not row["known"]],
                  "known": [pick(row) for row in own if row["known"]]}
        try:
            with Store(Path(fact["experiment"])) as store:
                store.put(SHARED, record)
                if record["portions"] or record["levels"]:   # its balance was taken against one portion at Analyze
                    from .headless import keep_balance
                    keep_balance(store, say=lambda sentence: None)
        except OSError:     # an experiment moved or locked: the comparison itself still stands
            traceback.print_exc()
        except Exception:   # a balance that cannot be worked out again leaves the comparison standing
            traceback.print_exc()


def _new_words(features, index, fact, names) -> str:
    """A reaction's new components in a phrase, weightiest first, grouped by what they are tied to: the pair (seen in
    no other reaction) or one starting material alone."""
    groups, labels = {}, set()
    for feature in features:
        label = _label(feature["members"][index])
        if label in labels:     # two components with one main ion (isomers, or one compound split): named once
            continue
        labels.add(label)
        groups.setdefault(tuple(feature["tied"]), []).append(feature)
        if len(labels) == MOST_MASSES:
            break
    phrases = []
    for tied, group in groups.items():
        listed = _and([_label(feature["members"][index]) + (f" ({weight})" if (weight := _weight(feature["members"][index])) else "")
                       for feature in group])
        tied_names = _and([names.get(smiles, smiles) for smiles in tied])
        if len(tied) > 1 or len(fact["starting"]) == 1:
            where = f"tied to {tied_names}" + (" and seen in no other reaction" if group[0]["present"] == {index} else "")
        else:
            where = f"tied to {tied_names} alone, not to the pair"
        phrases.append(f"{listed} {'is' if len(group) == 1 else 'are'} {where}")
    return "; ".join(phrases)


def _first(text):
    """A phrase as the start of a sentence: capitalized, except "m/z"."""
    return text if text.startswith("m/z") else text[:1].upper() + text[1:]


def _is(names):
    return "is" if len(names) == 1 else "are"


def _and(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---- the batch -----------------------------------------------------------------------------------------------------

def memory_gb() -> float:
    """This computer's memory in GB (0 when it cannot be read)."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                            ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                            ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]
            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (OSError, ValueError, AttributeError):
        return 0.


def default_at_once() -> int:
    """How many analyses to run at once here: as many as memory and cores allow (``PER_REACTION_GB``,
    ``CORES_PER_REACTION``), at least 1 and at most ``MOST_AT_ONCE``."""
    by_memory = int(memory_gb() * .75 // PER_REACTION_GB) or 1
    by_cores = max(1, (os.cpu_count() or 2) // CORES_PER_REACTION)
    return max(1, min(by_memory, by_cores, MOST_AT_ONCE))


def _same_place(path) -> str:
    """A path as one key, whatever its case or form on Windows."""
    return os.path.normcase(os.path.abspath(str(path)))


class Batch:
    """A batch of reactions kept in ``folder`` (made when missing). ``report(reaction_id, kind, *values)`` is called
    from worker threads: ``("state", row)`` when a reaction's row changes, ``("progress", sentence, fraction)``
    while it is analyzed, and ``(None, "finished")`` when the batch has nothing left to run."""

    def __init__(self, folder, report=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.report = report or (lambda *values: None)
        self._lock = threading.RLock()
        self._runners = {}
        self._stopped_early = set()   # reactions stopped while a worker was still opening them: their runner never runs
        self._cancelled = threading.Event()
        self._thread = None
        state = self.folder / STATE_FILE
        saved = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}
        self._rows = saved.get("reactions", [])
        self.standard_amount = saved.get("standard_mmol")   # the internal standard's amount (mmol), asked once per batch
        for row in self._rows:   # stopped with the app half way: run again (its predictions are kept)
            if row["state"] == "running":
                row.update(state="waiting", progress="")
        self._save()

    # ---- reads
    def compare(self) -> dict | None:
        """``compare`` over the finished reactions, with the standard's amount the chemist gave; None before two are
        done (one reaction has nothing to be compared with)."""
        done = [row for row in self.reactions() if row["state"] == "done" and row["experiment"]]
        return compare(done, self.standard_amount) if len(done) >= 2 else None

    def set_standard_amount(self, mmol: float | None) -> None:
        with self._lock:
            self.standard_amount = mmol
            self._save()

    def reactions(self) -> list[dict]:
        """``[{id, name, bundle, experiment, state, progress, fraction, minutes, summary, notes, error}]`` in the order
        added. ``state`` is one of ``STATES``; ``experiment`` the reaction's experiment folder, which the window can
        open; ``summary`` is ``summarize``'s dict once done, else None; ``minutes`` the analysis's wall time."""
        with self._lock:
            return [dict(row) for row in self._rows]

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def estimate(self, reaction_ids=None, at_once=None, with_key=False) -> dict:
        """Before "Process all": ``{"low", "high", "words", "reactions", "minutes"}``. The first four are what
        consulting on the waiting reactions would cost, summed from ``consult.analysis_estimate`` (shown when the
        consultation route is chosen); ``minutes`` how long the waiting ones would take, ``at_once`` at a time.

        Per reaction: the mean of this batch's finished reactions; before any has finished, the larger of
        ``MINUTES_PER_REACTION`` and the window's last whole analysis (``last_analysis_minutes``), plus
        ``CONSULT_SECONDS`` for each of up to 2 calls when ``with_key`` (the consultation route is the key). An
        assumption, not measured: reactions analyzed at the same time take as long as one alone; with four at once
        sharing the cores each probably takes longer."""
        from . import consult
        low = high = 0.
        counted = 0
        rows = self.reactions()
        took = [row["minutes"] for row in rows if row["state"] == "done" and row["minutes"]]
        each = (sum(took) / len(took) if took else
                max(MINUTES_PER_REACTION, last_analysis_minutes() or 0.) + (2 * CONSULT_SECONDS / 60 if with_key else 0.))
        waiting = sum(row["state"] == "waiting" and (reaction_ids is None or row["id"] in reaction_ids) for row in rows)
        minutes = round(each * -(-waiting // (at_once or default_at_once())), 1)
        for row in self.reactions():
            if row["state"] != "waiting" or (reaction_ids is not None and row["id"] not in reaction_ids):
                continue
            try:
                cost = consult.analysis_estimate(Path(row["experiment"]))
            except (FileNotFoundError, OSError, ValueError):
                continue
            if cost["low"] is None:   # a model the app has no prices for
                continue
            low, high, counted = low + cost["low"], high + cost["high"], counted + 1
        return {"low": low, "high": high, "words": consult.money_range(low, high) if counted else "nothing", "reactions": counted,
                "minutes": minutes}

    # ---- writes
    def already_added(self, paths) -> list[str]:
        """The names of the reactions of this batch that were read from one of ``paths`` before."""
        wanted = {_same_place(path) for path in paths}
        return [row["name"] for row in self.reactions() if row.get("bundle") and _same_place(row["bundle"]) in wanted]

    def add(self, paths, again="keep") -> list[dict]:
        """Read bundles (folders or zips) into new experiments, one after another; returns their rows. Slow for large
        spectra: call it off the window's thread. A bundle that cannot be read at all gives a row in state "failed".
        ``again``: for a bundle this batch read before, "replace" removes the earlier reaction and its experiment;
        "keep" (the default) keeps both, the new one named with today's date."""
        from datetime import date
        added = []
        for path in paths:
            path = Path(path)
            earlier = [row for row in self.reactions() if row.get("bundle") and _same_place(row["bundle"]) == _same_place(path)]
            if earlier and again == "replace":
                for row in earlier:
                    self.remove(row["id"], delete_experiment=True)
            dated = bool(earlier) and again != "replace"
            row = {"id": new_id(), "name": path.stem, "bundle": str(path), "experiment": "", "state": "waiting",
                   "progress": "", "fraction": 0., "minutes": None, "summary": None, "notes": [], "error": "",
                   "added_at": timestamp()}
            experiment = self.folder / f"{_safe(path.stem)}-{row['id'][:6]}.rnmr"
            try:
                read = read_bundle(path, experiment)
                row.update(name=read["name"], experiment=str(experiment), notes=read["notes"],
                           standard_choices=read["standard_choices"], state="waiting" if read["ready"] else "not ready")
                if dated:
                    row["name"] = f"{row['name']} ({date.today():%d %b %Y})"
            except Exception as error:   # one bundle never stops the others
                traceback.print_exc()
                row.update(state="failed", error=f"The bundle could not be read ({type(error).__name__}: {error}).")
                shutil.rmtree(experiment, ignore_errors=True)
            with self._lock:
                self._rows.append(row)
                self._save()
            self.report(row["id"], "state", dict(row))
            added.append(row)
        return added

    def remove(self, reaction_id: str, delete_experiment: bool = False) -> None:
        """Take a reaction out of the batch (not while it runs); its experiment folder stays unless asked."""
        with self._lock:
            row = next(row for row in self._rows if row["id"] == reaction_id)
            if row["state"] == "running":
                raise ValueError("Stop this reaction's analysis before removing it.")
            self._rows.remove(row)
            self._save()
        if delete_experiment and row["experiment"]:
            shutil.rmtree(row["experiment"], ignore_errors=True)

    def set_scheme(self, reaction_id: str, text: str) -> dict:
        """The chemist's corrected ``scheme.txt`` for one reaction (not while it runs): its bundle is read again into a
        fresh experiment with this text; returns the row (its notes say what of the text could not be read)."""
        with self._lock:
            row = next(row for row in self._rows if row["id"] == reaction_id)
            if row["state"] == "running":
                raise ValueError("Stop this reaction's analysis before changing its scheme.")
        if row["experiment"]:
            shutil.rmtree(row["experiment"], ignore_errors=True)
        experiment = self.folder / f"{_safe(Path(row['bundle']).stem)}-{row['id'][:6]}.rnmr"
        read = read_bundle(Path(row["bundle"]), experiment, scheme_text=text)
        self._update(reaction_id, name=read["name"], experiment=str(experiment), notes=read["notes"], scheme_text=text,
                     standard_choices=read["standard_choices"], state="waiting" if read["ready"] else "not ready",
                     summary=None, minutes=None, error="")
        return next(row for row in self.reactions() if row["id"] == reaction_id)

    def set_standard(self, reaction_id: str, choice: dict | None) -> None:
        """The chemist's answer to which compound is the internal standard (``{"name", "smiles"}``, or None for none of
        the ones offered); the question is then not asked again."""
        from .analysis import AnalysisController
        from .store import Store
        row = next(row for row in self.reactions() if row["id"] == reaction_id)
        if choice and row["experiment"]:
            with Store(Path(row["experiment"])) as store:
                choose_standard(AnalysisController(store), choice["name"], choice["smiles"])
        self._update(reaction_id, standard_choices=[])

    def retry(self, reaction_id: str) -> None:
        """Put a failed or stopped reaction back in the queue."""
        self._update(reaction_id, state="waiting", error="", progress="", fraction=0.)

    def start(self, consult_key: str | None = None, limit: float = 0., at_once: int | None = None) -> None:
        """Analyze every waiting reaction in the background, ``at_once`` at a time (default ``default_at_once()``).

        ``consult_key``: the API key when the chemist's consultation route is "with the key" (None: without).
        ``limit``: the chemist's monthly limit in dollars (0: none); once this month's calls reach it, the next
        reactions are analyzed without the consultation and say so in their notes. Does nothing while running."""
        if self.running:
            return
        self._cancelled.clear()
        at_once = at_once or default_at_once()
        self._thread = threading.Thread(target=self._run, args=(consult_key, limit, at_once), name="batch", daemon=True)
        self._thread.start()

    def cancel(self, reaction_id: str | None = None) -> None:
        """Stop one reaction's analysis, or (None) the whole batch: waiting reactions stay waiting."""
        if reaction_id is None:
            self._cancelled.set()
        with self._lock:
            taken = {key: runner for key, runner in self._runners.items() if reaction_id in (None, key)}
            self._stopped_early.update(key for key, runner in taken.items() if runner is None)
        for runner in taken.values():
            if runner is not None:
                runner.cancel()

    def _begin(self, row, runner) -> bool:
        """Keep ``runner`` as the one analyzing ``row``, for ``cancel``. False when the reaction or the batch was
        stopped while the worker was opening it (``cancel`` had no runner to stop yet): the runner must not run."""
        with self._lock:
            self._runners[row["id"]] = runner
            return not (self._cancelled.is_set() or row["id"] in self._stopped_early)

    def _end(self, row, slots):
        with self._lock:
            self._runners.pop(row["id"], None)
            self._stopped_early.discard(row["id"])
        slots.release()

    def wait(self, seconds: float | None = None) -> bool:
        """Wait for the batch to end; whether it has."""
        if self._thread is not None:
            self._thread.join(seconds)
        return not self.running

    # ---- running
    def _run(self, consult_key, limit, at_once):
        """The reactions of one launch are analyzed together:
        first the app's own analysis of every waiting reaction, then Claude on each, when every sibling's
        spectra, signals and LC-MS run are there to compare with (the sheet's part 9 and the tools across vials). An
        independent analysis of a 16-vial screen settled its minor compounds by the duplicate and the single-substrate
        vials; a reaction asked about as soon as it was analyzed had none of them yet. One reaction, or no key: as before."""
        slots = threading.Semaphore(at_once)
        together = bool(consult_key) and sum(row["state"] == "waiting" for row in self.reactions()) > 1
        self._held, self._together = [], together

        def each(rows, work, *given):
            workers = []
            for row in rows:
                if self._cancelled.is_set():
                    break
                slots.acquire()
                if self._cancelled.is_set():
                    slots.release()
                    break
                with self._lock:
                    self._runners[row["id"]] = None   # taken
                worker = threading.Thread(target=work, args=(row, *given, slots), name="batch-reaction", daemon=True)
                worker.start()
                workers.append(worker)
            for worker in workers:
                worker.join()

        waiting = [row for row in self.reactions() if row["state"] == "waiting" and row["id"] not in self._runners]
        each(waiting, self._analyze, None if together else consult_key, limit)
        if together:
            held = set(self._held)
            if not self._cancelled.is_set():
                each([row for row in self.reactions() if row["id"] in held], self._consult, consult_key, limit)
            # stopped before its turn with the LLM: waiting again, as a reaction is when the app closes half way
            for row in self.reactions():
                if row["id"] in held and row["state"] == "running":
                    self._update(row["id"], state="waiting", progress="", fraction=0.)
        if not self._cancelled.is_set():
            self._pool_round()
        self.report(None, "finished")

    def _consult(self, row, consult_key, limit, slots):
        """The second round of a batch for one reaction: Claude's analysis of it (``consult.two_pass``), every other
        reaction of the batch analyzed and at hand; what it adds is compared as after any consultation."""
        from types import SimpleNamespace
        from . import consult
        from .analysis import AnalysisController
        from .headless import number_markers
        from .store import Store
        from .ui.workbench.runner import STOPPED, Consulting, Runner
        started, notes = time.monotonic(), list(row["notes"])
        try:
            if limit and consult.spent()["dollars"] >= limit:
                self._update(row["id"], state="done", progress="", fraction=1.,
                             notes=notes + ["Analyzed without the consultation: this month's calls reached the limit you set."])
                return
            self._update(row["id"], progress="Asking the LLM, with the other reactions of the batch at hand", fraction=.6)
            with Store(Path(row["experiment"])) as store:
                controller = AnalysisController(store)
                holder = SimpleNamespace(controller=controller)
                holder.add_structure = lambda text, name="", origin="drawn", note="": _add_structure(controller, text, name, origin, note)
                holder.add_structures = lambda items: [_or_none(controller, item) for item in items]
                ended = {}

                def heard(kind, *values):
                    if kind == "progress":
                        self._update(row["id"], progress=values[0], fraction=max(.6, values[1]), quiet=True)
                        self.report(row["id"], "progress", values[0], values[1])
                    else:
                        ended.update(kind=kind, values=values)

                runner = Runner(controller, heard, consultation=Consulting(holder, consult_key), analysed=True)
                if self._begin(row, runner):
                    runner.run()
                else:
                    ended.update(kind="failed", values=(STOPPED, []))
                number_markers(controller)
                remarks = list(ended.get("values", [[]])[-1])
                minutes = round((row.get("minutes") or 0.) + (time.monotonic() - started) / 60, 2)
                if ended.get("kind") == "finished":
                    self._update(row["id"], state="done", progress="", fraction=1., minutes=minutes, summary=summarize(store), notes=notes + remarks)
                else:
                    problem = ended.get("values", ["The analysis did not end."])[0]
                    self._update(row["id"], state="stopped" if problem == STOPPED else "failed", progress="", minutes=minutes,
                                 error=problem, notes=notes + remarks)
        except Exception as error:
            traceback.print_exc()
            self._update(row["id"], state="failed", progress="", error=f"The analysis failed ({type(error).__name__}: {error}).")
        finally:
            self._end(row, slots)

    def _pool_round(self):
        """Once every reaction is analyzed: list in each what the others found or were offered (``pool``) and compare
        again those that gained structures, without asking the model again."""
        from .analysis import AnalysisController
        from .headless import number_markers
        from .store import Store
        from .ui.workbench.runner import Cancelled, analyse
        done = [row for row in self.reactions() if row["state"] == "done" and row["experiment"]]
        if len(done) < 2:
            return
        try:
            added = pool(done)
        except Exception as error:   # pooling adds to the results; it never undoes them
            traceback.print_exc()
            self.report(None, "pooling failed", str(error))
            return
        for row in done:
            names = added.get(_reaction_facts(row, runs=False)["name"])
            if not names or self._cancelled.is_set():
                continue
            self._update(row["id"], state="running", progress="Comparing what the other reactions found", fraction=.9)
            remarks = []
            with Store(Path(row["experiment"])) as store:
                controller = AnalysisController(store)
                compared = " and compared."
                try:
                    problem = analyse(store, controller, progress=lambda sentence, fraction: None, cancelled=self._cancelled,
                                      say=remarks.append)
                except Cancelled:   # the reaction's own result stands: it was done before this round
                    problem, compared = None, "; the batch was stopped before they were compared."
                except Exception as error:   # the process's own error: this reaction's, the others go on
                    traceback.print_exc()
                    problem, compared = f"The analysis failed ({type(error).__name__}: {error}).", "."
                number_markers(controller)
                said = f"{len(names)} structure{'s' if len(names) != 1 else ''} from the other reactions of the batch listed{compared}"
                self._update(row["id"], state="done" if not problem else "failed", progress="", fraction=1.,
                             summary=summarize(store), notes=list(row["notes"]) + [said] + remarks, error=problem or "")

    def _analyze(self, row, consult_key, limit, slots):
        from types import SimpleNamespace
        from . import consult
        from .analysis import AnalysisController
        from .store import Store
        from .ui.workbench.runner import STOPPED, Consulting, Runner
        started, notes = time.monotonic(), list(row["notes"])
        try:
            self._update(row["id"], state="running", progress="Starting", fraction=0., error="")
            with Store(Path(row["experiment"])) as store:
                controller = AnalysisController(store)
                consultation = None
                if consult_key:
                    if limit and consult.spent()["dollars"] >= limit:
                        notes.append("Analyzed without the consultation: this month's calls reached the limit you set.")
                    else:
                        holder = SimpleNamespace(controller=controller)
                        holder.add_structure = lambda text, name="", origin="drawn", note="": _add_structure(controller, text, name, origin, note)
                        holder.add_structures = lambda items: [_or_none(controller, item) for item in items]
                        consultation = Consulting(holder, consult_key)
                ended = {}

                def heard(kind, *values):
                    if kind == "progress":
                        self._update(row["id"], progress=values[0], fraction=max(0., values[1]), quiet=True)
                        self.report(row["id"], "progress", values[0], values[1])
                    else:
                        ended.update(kind=kind, values=values)

                runner = Runner(controller, heard, consultation=consultation)
                if self._begin(row, runner):
                    runner.run()   # on this thread: the analysis itself runs in its own process
                else:
                    ended.update(kind="failed", values=(STOPPED, []))
                from .headless import number_markers
                number_markers(controller)   # the structures the analysis listed or suggests
                remarks = list(ended.get("values", [[]])[-1])
                minutes = round((time.monotonic() - started) / 60, 2)
                if ended.get("kind") == "finished" and consult_key is None and getattr(self, "_together", False):
                    # the first round of a batch analyzed together: it waits here for the others, then Claude is asked
                    self._held.append(row["id"])
                    self._update(row["id"], progress="Analyzed. Waiting for the other reactions of the batch", fraction=.5, minutes=minutes,
                                 summary=summarize(store), notes=notes + remarks)
                elif ended.get("kind") == "finished":
                    self._update(row["id"], state="done", progress="", fraction=1., minutes=minutes,
                                 summary=summarize(store), notes=notes + remarks)
                else:
                    problem = ended.get("values", ["The analysis did not end."])[0]
                    self._update(row["id"], state="stopped" if problem == STOPPED else "failed", progress="",
                                 minutes=minutes, error=problem, notes=notes + remarks)
        except Exception as error:
            traceback.print_exc()
            self._update(row["id"], state="failed", progress="", error=f"The analysis failed ({type(error).__name__}: {error}).")
        finally:
            self._end(row, slots)

    def _update(self, reaction_id, quiet=False, **changes):
        with self._lock:
            row = next((row for row in self._rows if row["id"] == reaction_id), None)
            if row is None:
                return
            row.update(changes)
            if not quiet:   # progress lines change many times a second: the file is written at state changes only
                self._save()
            copy = dict(row)
        if not quiet:
            self.report(reaction_id, "state", copy)

    def _save(self):
        with self._lock:
            path = self.folder / STATE_FILE
            spare = path.with_suffix(".json.new")
            spare.write_text(json.dumps({"reactions": self._rows, "standard_mmol": self.standard_amount}, indent=1),
                             encoding="utf-8")
            os.replace(spare, path)


def _add_structure(controller, text, name, origin, note):
    """``Session.add_structure`` without a window, for the consultation's suggestions."""
    candidate = controller.add_structure(text, name, "smiles", source=origin)
    changes = {"included": True, "origin": origin, **({"note": note} if note else {}), **({"name": name} if name else {})}
    controller.store.put("candidate", dict(candidate, **changes))
    return candidate["id"]


def _or_none(controller, item):
    """``Session.add_structures`` for one item without a window: its id, None when it cannot be read."""
    try:
        return _add_structure(controller, item["text"], item.get("name", ""), item.get("origin", "drawn"), item.get("note", ""))
    except ValueError:
        return None


def _safe(text):
    return re.sub(r"[^\w\- ]+", "_", text).strip()[:40] or "reaction"
