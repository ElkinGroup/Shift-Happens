"""Add files to an analysis, analyze it and export the report without a window.

``analyze`` is the whole chain of "Automatically analyze", used by the workbench (on a worker thread, through
``ui.workbench.runner``), by scripts and for checking an installed build end to end: list the reaction's likely
compounds, predict every listed compound, compare them with the spectra of every timepoint, measure the amounts,
and propose structures for what the list leaves unexplained.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

from . import compaction, machine


class Cancelled(Exception):
    """The chemist stopped the analysis; what was saved before stays saved."""


SOLVENT_PEAK = "solvent-peak"   # which peak a 1H spectrum was referenced to when several were possible, and who chose
LAST_SCREEN = "timepoint-screen"   # per timepoint (id = its sample_id): the comparison its last analysis saved
SOLVENT_ADVICE = "solvent-advice"  # id "last": the 1H shifts in other NMR solvents last predicted (on demand, not by Analyze)
SUGGESTION = "suggestion"          # a structure the analysis puts before the chemist without listing it


def pick_solvent_peaks(store, experiment_ids=None) -> list[str]:
    """Reference every 1H spectrum that waits for its residual-solvent peak to the offered peak nearest the
    literature shift, so that it is compared without a click; returns one sentence per spectrum saying which peak
    was taken. The peaks that were offered are kept (kind ``SOLVENT_PEAK``) so the chemist can choose another.
    """
    from .processed_spectra import choose_solvent_peak, solvent_peak_choices

    said = []
    for experiment in store.list("experiment"):
        if experiment_ids is not None and experiment["id"] not in experiment_ids:
            continue
        choices = solvent_peak_choices(store, experiment["id"])
        if not choices:
            continue
        taken = _on_solvent_carbon(store, experiment, choices) or choices[0]
        expected = taken["ppm"] + taken["offset_ppm"]
        # The record, then the referencing, each committed by itself: one transaction around both held the store's
        # lock while the referenced spectrum's arrays were written, and every read from the window's thread waited
        # for the disk (``AnalysisController._checked_experiment``). Stopped between the two, the spectrum still
        # waits for its peak, and both are done again.
        store.put(SOLVENT_PEAK, {"id": experiment["id"], "ppm": taken["ppm"], "by": "app", "expected_ppm": expected, "choices": choices})
        choose_solvent_peak(store, experiment["id"], taken["ppm"])
        others = (f" {len(choices) - 1} other peak{'s were' if len(choices) > 2 else ' was'} possible; choose another in the spectrum if this is not the solvent."
                  if len(choices) > 1 else " Choose another reference in the spectrum if this is not the solvent.")
        said.append(f"{experiment.get('name') or experiment['kind']}: the peak at {taken['ppm']:.3f} ppm was taken as the residual solvent "
                    f"signal and set to {expected:.2f} ppm.{others}")
    return said


def _on_solvent_carbon(store, experiment, choices):
    """Of several offered peaks, the one the tube's HSQC shows on the residual solvent's carbon, or None. The residual
    CHCl3 line may stand among aryl lines that are nearer 7.26 (in a Mitsunobu crude an aryl line stood at 7.255, and the
    CHCl3 line at 7.283 had the only cross-peak at 77.4). A cross-peak counts when it stands 5 times above its column's
    median over 30 ppm of carbon (t1 ridges of strong lines run along the column) and 3 times above any other choice's."""
    import numpy as np

    from .multispectral import hc_kind
    from .processing import RESIDUAL_13C, normalize_solvent

    solvent = normalize_solvent(experiment.get("solvent") or (experiment.get("metadata") or {}).get("solvent"))
    if len(choices) < 2 or solvent not in RESIDUAL_13C:
        return None
    for other in store.list("experiment"):
        if (other.get("sample_id") != experiment.get("sample_id") or other.get("dimension") != 2 or other.get("isotopes") != ["1H", "13C"]
                or hc_kind(other) not in ("HSQC", "HMQC")):
            continue
        proton, carbon = (np.asarray(store.read_array(axis["values_hash"]), dtype=float) for axis in other["axes"])
        values = np.abs(np.asarray(store.read_array(other["data_hash"]), dtype=float))
        rows = np.flatnonzero(np.abs(carbon - RESIDUAL_13C[solvent]) <= 1.)
        column = np.flatnonzero(np.abs(carbon - RESIDUAL_13C[solvent]) <= 15.)
        scored = []
        for choice in choices:
            cols = np.flatnonzero(np.abs(proton - choice["ppm"]) <= .012)
            if len(cols) and len(rows):
                level = float(np.median(values[np.ix_(column, cols)].max(axis=1))) or 1e-12
                scored.append((float(values[np.ix_(rows, cols)].max()) / level, choice))
        best = max(scored, key=lambda item: item[0], default=None)
        if best and best[0] >= 5 and all(score * 3 <= best[0] for score, choice in scored if choice is not best[1]):
            return best[1]
    return None


DRAWN = ("Starting material", "Intended product", "Unreacted reagent", "Reaction solvent")   # the checklist's roles for what the scheme draws

# What the chemist says the sample is, chosen before Analyze (setting "sample_type").
# A crude mixture when none is chosen.
# Worded "Sample: crude" so as not to read as a section of the timepoints.
SAMPLE_TYPES = {"crude": "crude", "pure": "purified", "fraction": "fraction", "isolation": "isolation"}


def sample_type(settings) -> str:
    chosen = settings.get("sample_type")
    return chosen if chosen in SAMPLE_TYPES else "crude"


# What a purified compound still often holds: the reagent's by-product, an isomer of the product, a workup residue.
SURVIVES_PURIFICATION = (*DRAWN, "Reagent by-product", "Possible stereoisomer", "Possible regioisomer", "Possible workup residue",
                         "Possible product of the conditions", "Co-product of a step")   # a column fraction can hold these
FOLLOWS_PARENT = "Other form of a drawn compound"   # survives when the compound it is a form of does


def for_sample(checklist, kind):
    """The reaction's checklist as the sample type wants it. A crude mixture or a column fraction: as it is. A pure
    compound: the side products of the reaction itself (oxidation, hydrolysis, a product of the reagent, a repeat)
    wait as suggestions unless their mass was seen; what often survives purification stays listed. An isolation
    mixture: what the scheme draws, and no side product at all."""
    if kind == "isolation":
        return dict(checklist, candidates=[item for item in checklist["candidates"] if item["role"] in DRAWN])
    if kind == "pure":
        by_smiles = {item.get("smiles"): item for item in checklist["candidates"]}

        def survives(item):
            if item["role"] == FOLLOWS_PARENT:   # a drawn compound not in the checklist is drawn: it survives
                parent = by_smiles.get(item.get("form_of"))
                return parent is None or parent is not item and survives(parent)
            return item["role"] in SURVIVES_PURIFICATION or item.get("mass_seen", False)

        return dict(checklist, candidates=[dict(item, suggested=item["suggested"] and survives(item)) for item in checklist["candidates"]])
    return checklist


def purity(store, amounts, sample_id) -> str | None:
    """For a pure compound or a column fraction: the main compound and its share of the listed compounds whose amounts
    the 1H spectrum measures, as one sentence; None when no compound is found with an amount.

    The main compound is the one the amounts are relative to when the app chose it: the intended product when found,
    else the largest found compound. Solvents and workup residues (``common_impurities``) are left out of the share,
    and so are signals no listed compound explains: it is a share of what is listed, not an assay."""
    from .common_impurities import name_of
    tube = next((tube for tube in (amounts or {}).get("tubes", []) if tube["sample_id"] == sample_id and tube.get("measured")), None)
    if tube is None or tube["reference"]["by"] not in ("intended product", "largest found compound"):
        return None
    smiles = {candidate["id"]: candidate.get("smiles") for candidate in store.list("candidate")}
    aside = {candidate["id"] for candidate in store.list("candidate") if candidate.get("background")}
    counted = {row["id"]: row["amount"] for row in tube["measured"]["rows"]
               if row["amount"] is not None and not name_of(smiles.get(row["id"]) or "") and row["id"] not in aside}
    main = tube["reference"]["id"]
    if main not in counted or not sum(counted.values()):
        return None
    share = 100 * counted[main] / sum(counted.values())
    others = len(counted) - 1
    return (f"{amounts['names'].get(main, 'The main compound')} is the main compound: {share:.0f} mol % of the "
            f"{others + 1} listed compound{'s' if others else ''} the ¹H spectrum measures (solvents and residues left out; "
            "signals no listed compound explains are not counted).")


def bank_numbers(store) -> dict:
    """``{record id: number}`` for every listed structure and waiting suggestion: the number the structure bank shows
    ("(3)") and every question to a model labels it by ("C3"). Numbered in the order of addition,
    never reused, so that the same number means the same compound in old answers. A record keeps its stored
    ``number``; one without (``number_markers`` stores them) takes the next past every number given in the
    experiment, the scheme's compounds first."""
    from .tubes import _canonical
    reaction = (store.list("reaction") or [{}])[-1]
    schemed = {_canonical(smiles) for key in ("reactants", "reagents", "products", "solvents") for smiles in reaction.get(key) or []}
    every = [*store.list("candidate"), *store.list(SUGGESTION)]
    listed = ([record for record in store.list("candidate") if record.get("included", True)]
              + [record for record in store.list(SUGGESTION) if record.get("state") == "waiting"])
    numbers, waiting = {}, []
    for record in listed:
        number = record.get("number")
        if isinstance(number, int) and number not in numbers.values():
            numbers[record["id"]] = number
        else:
            waiting.append(record)
    following = max((record["number"] for record in every if isinstance(record.get("number"), int)), default=0)
    for record in sorted(waiting, key=lambda record: _canonical(record.get("smiles")) not in schemed):
        following += 1
        numbers[record["id"]] = following
    return numbers


def number_markers(controller) -> None:
    """Give every listed structure and waiting suggestion that has none the lowest marker number not in use (the
    number ``ui.theme.marker`` turns into a shape and colour), and store each one's bank number (``bank_numbers``). A
    marker stays with its structure for the life of the experiment; the scheme's compounds are numbered first."""
    from .tubes import _canonical
    store = controller.store
    reaction = (store.list("reaction") or [{}])[-1]
    schemed = {_canonical(smiles) for key in ("reactants", "reagents", "products", "solvents") for smiles in reaction.get(key) or []}
    listed = ([("candidate", record) for record in store.list("candidate") if record.get("included", True)]
              + [(SUGGESTION, record) for record in store.list(SUGGESTION) if record.get("state") == "waiting"])
    numbers = bank_numbers(store)
    unnumbered = [(kind, record) for kind, record in listed if record.get("number") != numbers[record["id"]]]
    if unnumbered:
        with controller.lock, store.transaction():
            for kind, record in unnumbered:
                store.put(kind, dict(record, number=numbers[record["id"]]))
        listed = ([("candidate", record) for record in store.list("candidate") if record.get("included", True)]
                  + [(SUGGESTION, record) for record in store.list(SUGGESTION) if record.get("state") == "waiting"])
    taken, waiting = set(), []
    for kind, record in listed:
        number = record.get("marker")
        if isinstance(number, int) and number not in taken:
            taken.add(number)
        else:   # none yet, or one that another structure took while this one was off the list
            waiting.append((kind, record))
    if not waiting:
        return
    waiting.sort(key=lambda item: _canonical(item[1].get("smiles")) not in schemed)
    with controller.lock, store.transaction():
        for kind, record in waiting:
            number = next(index for index in range(len(listed) + 1) if index not in taken)
            taken.add(number)
            store.put(kind, dict(record, marker=number))


def list_drawn_compounds(controller) -> list[str]:
    """List the compounds the scheme itself draws (those of them the checklist would list at Analyze), so they can be
    seen and assigned before any analysis; returns their ids. A scheme with a structure that cannot be read raises ``ValueError``."""
    from .reaction_candidates import reaction_checklist, register_checklist

    reactions = controller.store.list("reaction")
    if not reactions:
        return []
    drawn = [item["smiles"] for item in reaction_checklist(reactions[-1])["candidates"] if item["role"] in DRAWN and item["suggested"]]
    return list(register_checklist(controller, reactions[-1], drawn)["registered_candidate_ids"]) if drawn else []


def suggest_structures(controller, screen, checklist=None, pool=True) -> tuple[int, int]:
    """Put before the chemist the structures the analysis found worth a look but did not list: the candidate pool's
    proposals for what the list leaves unexplained, then the checklist's less likely side products. Returns how
    many of each are waiting.

    A suggestion is not on the compound list: it is not predicted in full, not compared and changes no result
    until the chemist keeps it. One the chemist dismissed is not suggested again; the others are replaced by each
    analysis. Each holds ``{id, smiles, name, note, source, state, molblock, svg}``; ``state`` is "waiting",
    "dismissed" or "kept".
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from . import candidate_pool
    from .adapters.structures import normalize_structure
    from .models import new_id, timestamp
    from .tubes import _canonical

    store = controller.store
    wanted = []   # (canonical SMILES, name, note, source), the pool's first
    for item in candidate_pool.proposals(candidate_pool.current(store, screen)) if pool else ():
        ions = f" Fits as {', '.join(item['ions'])}." if item.get("ions") else ""
        wanted.append((item["smiles"], "", f"{item['reason']} Proposed for: {item['group']}.{ions} {candidate_pool._nmr_text(item)}",
                       "candidate pool"))
    for item in (checklist or {}).get("candidates", []):
        if not item["suggested"]:
            wanted.append((item["smiles"], item["name"], item["reason"], "checklist"))
    listed = _listed_keys(store)
    counts = {"candidate pool": 0, "checklist": 0}
    with controller.lock, store.transaction():
        settled = set()
        for record in store.list(SUGGESTION):
            if record["state"] == "waiting":
                store.delete(SUGGESTION, record["id"])
            else:
                settled.add(record["smiles"])
        for smiles, name, note, source in wanted:
            canonical = _canonical(smiles)
            if canonical is None or canonical in listed or canonical in settled:
                continue
            settled.add(canonical)
            try:
                drawn = normalize_structure(canonical).to_dict()
            except ValueError:
                continue
            formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(canonical), separateIsotopes=True)
            store.put(SUGGESTION, {"id": new_id(), "smiles": canonical, "name": name or formula, "note": note, "source": source,
                                   "state": "waiting", "molblock": drawn["molblock"], "svg": drawn.get("svg") or "",
                                   "created_at": timestamp()})
            counts[source] += 1
    return counts["candidate pool"], counts["checklist"]


def _listed_keys(store) -> set:
    """The listed structures' canonical SMILES, with each listed diastereomer's mirror image (the same compound to NMR)."""
    from .diastereomers import _mirror
    from .tubes import _canonical
    listed = {_canonical(candidate.get("smiles")) for candidate in store.list("candidate") if candidate.get("included", True)}
    return listed | {_mirror(key) for key in list(listed) if key and "@" in key}


def drop_listed_suggestions(controller) -> None:
    """Take out the waiting suggestions whose structure is listed now (a reply listed it in its own words)."""
    from .tubes import _canonical
    store = controller.store
    listed = _listed_keys(store)
    with controller.lock, store.transaction():
        for record in store.list(SUGGESTION, state="waiting"):
            if _canonical(record.get("smiles")) in listed:
                store.delete(SUGGESTION, record["id"])


LCMS_EVIDENCE = "lcms-evidence"   # per timepoint (id = its sample_id): what its LC-MS run says of each listed compound
# The words of an analysis from LC-MS alone; each keeps the state key of the NMR word
# it stands nearest, so lists, filters and groupings work unchanged. None says "Found": a mass is not a structure.
MASS_WORDS = {"seen": ("Mass seen", "tentative"), "same": ("Same mass as", "apart"), "not_seen": ("Mass not seen", "not_checked")}
LCMS_ONLY_NOTE = "Analyzed from LC-MS only."
NMR_FOR_MASS = ("A rule, with no prediction behind it: this analysis used the LC-MS run alone, so no shifts were predicted. "
                "Add an NMR spectrum and analyze again to see which signals would decide.")


RUN_FIELDS = ("lcms_source", "lcms_trace", "lcms_peaks", "lcms_traces", "observed_mz", "ms_polarity")   # what one timepoint's run holds


def run_settings(store, sample_id, settings) -> dict | None:
    """The settings an analysis of one timepoint's LC-MS run reads: the project's matching settings with that
    timepoint's run (the reaction timepoint's in the settings record, or in an ``lcms-run`` as a batch writes it; any
    other's in its ``lcms-run``), or
    None when the timepoint has no run and no typed masses."""
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    if sample_id == own and (settings.get("lcms_peaks") or settings.get("observed_mz")):
        return settings
    record = (store.list("lcms-run", sample_id=sample_id) or [None])[-1]   # a batch keeps even the reaction's run there
    if record is None:
        return None
    return dict(settings, **{key: record.get(key) for key in RUN_FIELDS if key != "ms_polarity"},
                ms_polarity=record.get("ms_polarity") or settings.get("ms_polarity", "+"))


RUN_SUFFIX = re.compile(r"[-_ ]?(c13|13c|f19|19f|h1|1h|p31|31p|hsqc|hmbc|cosy|noesy|dept\w*)$", re.I)   # one tube, another experiment


def _sample_key(name) -> str:
    """A sample's name as runs and NMR folders are compared: lower case, letters and digits only, an experiment
    suffix ("-C13", "-F19") taken off, so "XY-2-5B-C13" is the sample "XY-2-5B"."""
    return re.sub(r"[^a-z0-9]", "", RUN_SUFFIX.sub("", str(name or "").strip()).lower())


def run_owner(store, sample_id) -> dict:
    """Whether a timepoint's LC-MS run is of that timepoint's NMR sample: ``{"own": True | False | None, "why",
    "identity"}``. The run's sample name (``lcms.run_identity``) is compared with the sample folders its
    NMR spectra came from; ``own`` is None when either has no name (nothing to compare) or the timepoint has no NMR
    spectrum (the run is the sample). A run of another sample (in the study two fractions carried the wash's run, and one
    fraction the reaction mixture's, five days older) shows its ions as clues and lifts no verdict."""
    from .lcms import run_identity
    from .providers import load_settings
    settings = load_settings(store)
    run = run_settings(store, sample_id, settings)
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    record = (store.list("lcms-run", sample_id=sample_id) or [None])[-1] or (settings if sample_id == own else {})
    identity = run_identity(record or {})
    if run is None:
        return {"own": None, "why": "", "identity": identity}
    folders = {}
    for experiment in store.list("experiment"):
        if experiment.get("sample_id", own) == sample_id and experiment.get("role") == "target":
            folder = str(experiment.get("source_name") or experiment.get("name") or "").split("/")[0].strip()
            folders.setdefault(_sample_key(folder), folder)
    if not identity["sample"] or not folders or "" in folders:
        return {"own": None, "why": "", "identity": identity}
    if _sample_key(identity["sample"]) in folders:
        return {"own": True, "why": "", "identity": identity}
    when = f", injected {identity['injected_at'][:10]}" if identity["injected_at"] else ""
    return {"own": False, "identity": identity,
            "why": f"The LC-MS run is of the sample {identity['sample']}{when}, not of this timepoint's NMR sample "
                   f"({', '.join(sorted(folders.values()))}): its ions are shown as clues and lift no verdict."}


def lcms_timepoints(store, settings, experiments) -> list[tuple[str, str, dict]]:
    """``(sample_id, name, run settings)`` of every timepoint with an LC-MS run (or typed masses) and no NMR spectrum,
    the reaction timepoint first: each is analyzed from its run alone. A reference
    tube's run is not (``tubes.REFERENCE_ROLE``)."""
    from .tubes import REFERENCE_ROLE
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    with_nmr = {experiment.get("sample_id", own) for experiment in experiments}
    names = {record["sample_id"]: record.get("name") for record in store.list("tube")}
    aside = {record["sample_id"] for record in store.list("tube") if record.get("role") == REFERENCE_ROLE}
    samples = list(dict.fromkeys([own] + [record["sample_id"] for record in store.list("lcms-run") if record["sample_id"] not in aside]))
    found = []
    for sample_id in samples:
        run = run_settings(store, sample_id, settings)
        if run is not None and sample_id not in with_nmr:
            found.append((sample_id, names.get(sample_id) or ("Reaction mixture" if sample_id == own else sample_id), run))
    return found


def lcms_key(store, settings) -> str:
    """What an analysis from LC-MS alone depends on: the listed compounds, the run and the matching settings."""
    from .ions import polarity_setting
    from .models import input_hash
    listed = sorted((compound["id"], compound.get("smiles") or "") for compound in store.list("candidate") if compound.get("included", True))
    return input_hash({"method": "lcms-only-v1", "listed": listed, "run": settings.get("lcms_source") or "",
                       "peaks": len(settings.get("lcms_peaks") or ()), "typed": list(settings.get("observed_mz") or ()),
                       "tolerance": settings.get("mz_tolerance_da", .3), "polarity": str(polarity_setting(settings))})


def analyse_lcms(store, sample_id, settings, alone=True) -> dict:
    """What one timepoint's LC-MS run says of each listed compound, matched with ``lcms.combine`` (the rule the window
    uses): "Mass seen", "Same mass as ..." (another listed compound has its mass within the tolerance, so the run cannot
    tell them apart) or "Mass not seen", with the ions, and where the mass sits on a UV peak that peak's share of the
    UV area, as a share, not a mole ratio. Saved as ``LCMS_EVIDENCE`` for the timepoint and returned.

    The same step whether or not the timepoint has NMR spectra.
    ``alone``: it has none, so this is its whole result: each reason says so, and the advice names the
    NMR experiment that would separate what the masses cannot. Beside an NMR comparison it is that verdict's LC-MS
    evidence and changes no verdict."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .ions import polarity_setting
    from .lcms import combine, parent_ion, run_detectors
    from .models import timestamp

    listed = [compound for compound in store.list("candidate") if compound.get("included", True)]
    names = {compound["id"]: compound.get("name") or compound.get("smiles") or compound["id"] for compound in listed}
    tolerance, peaks = float(settings.get("mz_tolerance_da", .3)), settings.get("lcms_peaks") or ()
    from .consult import _drawn_elements
    from .ions import group_losses, preformed
    ionization = ((settings.get("lcms_run") or {}).get("facts") or {}).get("ionization")
    drawn = [compound.get("smiles") or "" for compound in listed]
    combined = combine([(compound["id"], names[compound["id"]], compound.get("smiles")) for compound in listed], {},
                       settings.get("observed_mz") or (), tolerance, peaks, polarity_setting(settings),
                       elements=_drawn_elements(store) or None, preformed=preformed(drawn), losses=group_losses(drawn),
                       detectors=run_detectors(store, settings.get("lcms_traces")),
                       ionization=ionization)   # the components the Chromatography tab shows
    masses = {}
    for compound in listed:
        mol = Chem.MolFromSmiles(compound.get("smiles") or "")
        if mol is not None:
            masses[compound["id"]] = ExactMolWt(mol)
    places = {}   # the one place combine gives each compound's mass (its tallest parent ion): (place, the run peak there)
    for identifier, entry in combined["tiers"].items():
        best = next((item for item in entry["seen"] if item["mass"] and item.get("chosen", True)), None)
        if best is not None:
            places[identifier] = (best, next((peak for peak in peaks if best["retention_time_min"] is not None
                                              and peak.get("retention_time_min") == best["retention_time_min"]), None))
    from .ions import family
    from .lcms import _background
    background = set(_background(peaks, (), run_detectors(store, settings.get("lcms_traces")))[0]) if peaks else set()
    # compounds whose own parent ion ([M+H]+, [M-H]-, a cation's own) has major peaks in the run (S/N SNR_PARENT, within
    # the tolerance) that the background test takes out of every component: an ion of that nominal mass in the background
    # alone says nothing of a compound that gives no ion (mesitylene, the alkene dimers)
    from .lcms import SNR_PARENT
    raw = [(ion["mz"], ion.get("polarity") or "+") for peak in peaks for ion in peak.get("ions") or [] if (ion.get("snr") or 0) >= SNR_PARENT]
    buried = {}
    for compound in listed:
        for ion in family(compound.get("smiles") or "") if compound.get("smiles") and background else ():
            if (ion["ion"] in ("[M+H]+", "[M-H]-", "M+", "M-") and (round(ion["mz"]), ion["polarity"]) in background
                    and any(abs(mz - ion["mz"]) <= tolerance and mode == ion["polarity"] for mz, mode in raw)):
                buried.setdefault(compound["id"], round(ion["mz"]))
    results, groups = {}, []
    for identifier in names:
        same = [other for other in names if other != identifier and identifier in masses and other in masses
                and abs(masses[other] - masses[identifier]) <= tolerance]
        best, peak = places.get(identifier, (None, None))
        evidence, uv = [], None
        if best is not None:
            good = [match for match in best["matches"] if match["isotopes"] is None or match["isotopes"]["agrees"]]
            fragment = best.get("fragment")   # seen through an in-source fragment of a group it has (lcms.in_source_fragment)
            ions = (f"as the fragment {fragment['adduct']} m/z {fragment['mz']:.1f} at S/N {fragment['snr']:.0f}, no parent ion at "
                    f"S/N {SNR_PARENT:g}" if fragment else
                    ", ".join(sorted({f"{match['adduct']} m/z {match['mz']:.1f}" for match in good if parent_ion(match["adduct"])})))
            pieces = ", ".join(sorted({f"{match['mz']:.1f} ({match['adduct']})" for match in good
                                       if not parent_ion(match["adduct"]) and "2M" not in match["adduct"]
                                       and not (fragment and match["adduct"] == fragment["adduct"] and match["mz"] == fragment["mz"])}))
            when = f" at {best['retention_time_min']:.2f} min" if best["retention_time_min"] is not None else ""
            evidence.append({"kind": "LC-MS", "text": f"Its mass is seen{when}: {ions or 'no parent ion'} ({best['together']} ion"
                                                      f"{'s' if best['together'] != 1 else ''} of it peak together there)."
                                                      + (f" Fragments seen there: {pieces}." if pieces else "")})
            seen_at = [item for item in combined["tiers"][identifier]["seen"] if item["mass"]]
            tied = [item["retention_time_min"] for item in seen_at if item.get("tied") and item is not best]
            if tied:   # near-equal evidence: shown at both, and said
                evidence.append({"kind": "LC-MS", "text": "It cannot be told which peak it is: as strong at "
                                                          + ", ".join(f"{when:.2f}" for when in tied) + " min."})
            left = [item["retention_time_min"] for item in seen_at if not item.get("chosen", True)
                    and item["retention_time_min"] is not None]
            if left:   # one peak per compound: the others stay open
                evidence.append({"kind": "LC-MS", "text": "Its mass is also at " + ", ".join(f"{when:.2f}" for when in left)
                                                          + " min, weaker: left open (an isomer, or another compound of this mass)."})
            if peak is not None and peak.get("area_fraction") is not None:
                sharing = sorted(other for other, (place, _) in places.items() if other != identifier
                                 and place["retention_time_min"] == best["retention_time_min"])
                uv = {"share": float(peak["area_fraction"]), "trace": settings.get("lcms_trace") or "UV",
                      "time_min": best["retention_time_min"], "shared_with": sharing}
                evidence.append({"kind": "UV", "text": uv_text(uv, names)})
        if best is not None and best.get("alternative") and identifier in masses:   # two readings of one pair of ions
            from .lcms import undecided_word
            kind = "same"
            word, reason = undecided_word(best["alternative"], masses[identifier],
                                          [(names[other], compound.get("smiles"), masses[other]) for other in names if other in masses
                                           for compound in listed if compound["id"] == other])
            if same:   # an isomer listed too: both said
                word = f"Same mass as {', '.join(names[other] for other in same)} and as M{word.split(' as M', 1)[1]}"
                reason += f" {', '.join(names[other] for other in same)} {'has' if len(same) == 1 else 'have'} its mass as well."
                groups.append({identifier, *same})
        elif best is not None and same:
            kind = "same"
            word = f"Same mass as {', '.join(names[other] for other in same)}"
            reason = (f"Its mass is seen, and {', '.join(names[other] for other in same)} "
                      f"{'has' if len(same) == 1 else 'have'} the same mass, so the run cannot tell them apart: "
                      "a mass supports a formula, not one isomer.")
            groups.append({identifier, *same})
        elif best is not None and best.get("fragment"):
            kind, word = "seen", f"{MASS_WORDS['seen'][0]} as a fragment"
            reason = (f"Its mass is seen in the run as the fragment {best['fragment']['adduct']}: a group of it falls off in the "
                      "source. A mass supports a formula, not a structure.")
        elif best is not None:
            kind, word = "seen", MASS_WORDS["seen"][0]
            reason = "Its mass is seen in the run. A mass supports a formula, not a structure."
        elif identifier in buried:   # its parent ion is one the run carries all along: no peak of its own can show
            kind, word = "not_seen", "Mass in the background only"
            reason = (f"Its ion m/z {buried[identifier]} is in the run's background (it stands all along the run, as in the LC-MS "
                      "tab), so a peak of its own cannot be told from it.")
        else:
            kind, word = "not_seen", MASS_WORDS["not_seen"][0]
            reason = "None of its ions has a peak in the run: it may not ionize, or not be there."
        results[identifier] = {"word": word, "state": MASS_WORDS[kind][1], "kind": kind,
                               "reason": f"{reason} {LCMS_ONLY_NOTE}" if alone else reason,
                               "evidence": evidence, "uv": uv, "same_as": same}
    merged = []
    for group in groups:
        for other in [other for other in merged if other & group]:
            group |= other
            merged.remove(other)
        merged.append(group)
    advice = []
    for group in merged if alone else ():
        members = sorted(group, key=lambda identifier: names[identifier])
        listed_names = ", ".join(names[identifier] for identifier in members)
        advice.append({"kind": "experiment", "run": "¹H NMR, then HSQC or HMBC", "time": "minutes, then tens of minutes",
                       "sentence": f"{listed_names} have the same mass, so the LC-MS run cannot tell them apart. Their ¹H "
                                   "spectra differ in most cases; an HSQC or HMBC settles isomers whose ¹H signals coincide.",
                       "details": [], "open": f"{listed_names} have the same mass.", "open_ids": members, "compound_ids": members,
                       "signals": [], "checked": NMR_FOR_MASS})
    seen = [identifier for identifier, result in results.items() if result["kind"] == "seen"]
    if seen and alone:
        listed_names = ", ".join(names[identifier] for identifier in seen)
        advice.append({"kind": "experiment", "run": "¹H NMR", "time": "minutes",
                       "sentence": f"A mass supports a formula only: a ¹H spectrum would confirm {listed_names}.",
                       "details": [], "open": f"{listed_names}: mass seen, structure not checked.", "open_ids": seen,
                       "compound_ids": seen, "signals": [], "checked": NMR_FOR_MASS})
    record = {"id": sample_id, "input_hash": lcms_key(store, settings), "alone": alone, "results": results, "advice": advice,
              "unassigned": len(combined["unassigned"]), "open_peaks": open_peaks(store, sample_id, settings, combined),
              "created_at": timestamp()}
    with store.transaction():
        store.put(LCMS_EVIDENCE, record)
    return record


def open_peaks(store, sample_id, settings, combined) -> list[dict]:
    """The run's peaks that no listed compound's mass explains, outside the injection and wash zones, each
    ``{"time_min", "mz"`` (its tallest ions, at most three), ``"uv_share"`` (None without a UV peak), ``"new"}``.

    A peak gets no structure for being new or the largest (not "assigning any obvious new peak
    observed in the reaction as product"): it stays open, for the chemist and the consultation. ``new`` says whether
    it is absent from the run of a starting-material timepoint (no peak within 0.05 min there with one of its ions);
    None when no such run exists."""
    tolerance = float(settings.get("mz_tolerance_da", .3))
    starting = [record["sample_id"] for record in store.list("tube") if record.get("role") == "starting material"
                and record["sample_id"] != sample_id]
    before = [peak for start in starting for peak in (run_settings(store, start, settings) or {}).get("lcms_peaks") or ()]
    found = []
    for group in combined["unassigned"]:
        if group.get("zone") or group["retention_time_min"] is None:
            continue
        tallest = [mz for _, mz in sorted(zip([height or 0. for height in group["heights"]], group["mz"]), reverse=True)][:3]
        new = None if not starting else not any(
            abs((peak.get("retention_time_min") or -9) - group["retention_time_min"]) <= .05
            and any(abs(ion["mz"] - mz) <= tolerance for ion in peak.get("ions", []) for mz in tallest) for peak in before)
        found.append({"time_min": group["retention_time_min"], "mz": tallest, "uv_share": group.get("area_fraction"), "new": new,
                      "main_ion": group.get("main_ion_open")})
    return found


def open_peak_text(peak) -> str:
    """One open peak in words: "new peak, not assigned: 4.47 min, m/z 349.1, 427.1, 30% of the UV area", or, where a
    compound's mass is placed at the peak and its tallest ion is not that compound's, "main ion not explained: m/z
    412.2 at 3.10 min"."""
    uv = f", {100 * peak['uv_share']:.0f}% of the UV area" if peak.get("uv_share") is not None else ""
    if peak.get("main_ion") is not None:
        return f"main ion not explained: m/z {peak['main_ion']:.1f} at {peak['time_min']:.2f} min{uv}"
    return (f"{'new peak' if peak.get('new') else 'peak'}, not assigned: {peak['time_min']:.2f} min, "
            f"m/z {', '.join(f'{mz:.1f}' for mz in peak['mz'])}{uv}")


def uv_text(uv, names) -> str:
    """A compound's UV share in words, labelled as what it is."""
    shared = f", shared with {', '.join(names.get(other, other) for other in uv['shared_with'])}" if uv["shared_with"] else ""
    return (f"UV: {100 * uv['share']:.0f}% of the {uv['trace']} peak area, at {uv['time_min']:.2f} min{shared}. "
            "A share of UV absorbance, not a mole ratio.")


def lcms_summary(record) -> str:
    """The one remark an analysis from LC-MS alone ends with."""
    kinds = [result["kind"] for result in record["results"].values()]
    return (f"Analyzed from LC-MS only: no NMR spectrum, so no shifts were predicted and no compound can be found. "
            f"Mass seen for {kinds.count('seen') + kinds.count('same')} of {len(kinds)} listed compounds"
            + (f", {kinds.count('same')} sharing a mass with another" if kinds.count("same") else "")
            + (f"; {record['unassigned']} peak{'s' if record['unassigned'] != 1 else ''} with ions no listed compound explains"
               if record["unassigned"] else "") + "."
            + "".join(f" {open_peak_text(peak)[:1].upper() + open_peak_text(peak)[1:]}." for peak in record.get("open_peaks", [])
                      if peak.get("new") or (peak.get("uv_share") or 0) >= .1))


def advise_solvents(store, compared, cancelled, progress=None):
    """Predict the listed compounds' 1H shifts in every NMR solvent that has a model, when a compared timepoint leaves
    compounds open, so that the solvents predicted to pull their signals apart can be listed. Not part of Analyze:
    the workbench asks for it when the chemist opens the app's general advice (``Session.predict_solvents``).

    ``compared`` holds each timepoint's ``(captured, screen)``. Returns the saved ``solvent_shifts`` record, or None
    when nothing is open or the solvent models are not installed. About half a minute, whatever the number of
    compounds.
    """
    from . import next_experiment
    from .adapters.csp5 import LocalCSP5Adapter
    from .processing import normalize_solvent

    records = [next_experiment.current(store, screen) for _, screen in compared]
    if not any(record and record["cases"] for record in records):
        return None
    installed, runtime = next_experiment.installed_solvents()
    if not runtime:
        return None
    samples = []
    for captured, _ in compared:   # the sample's own solvent is predicted the same way, so two solvents differ by the model alone
        spectra = captured["experiments"]
        chosen = next((item for item in spectra if item.get("isotopes") == ["1H"]), spectra[0] if spectra else {})
        samples.append(normalize_solvent(chosen.get("solvent") or chosen.get("metadata", {}).get("solvent")))
    solvents = list(dict.fromkeys([solvent for solvent in samples if solvent] + installed))
    adapter = LocalCSP5Adapter()
    shifts = next_experiment.solvent_shifts(store, solvents, lambda smiles, solvent: adapter.predict_many(smiles, solvent, cancelled),
                                            runtime, progress=progress)
    with store.transaction():
        store.put(SOLVENT_ADVICE, {"id": "last", "shifts_id": shifts["id"]})
    return shifts


SECOND_PASS_S = 60.      # wall time the second pass may take (Analyze: 3 to 8 min on a laptop)
SECOND_PASS_MOST = 20    # structures it may list for the sample: each is predicted and compared once more
OPEN_SNR = 25.           # an open LC-MS component counts when its mass rests on an ion at least this far above the noise
FRAGMENT = "signal-fragment"   # record kind: a fragment of the open signals, per timepoint
OPEN_MASSES = "open-masses"    # record kind, per timepoint (id = its sample_id): what the second pass made of each open mass
SAME_PEAK_MIN = .05            # an LC-MS peak and a component this close in time are the same compound


def open_masses(store, screen) -> list[float]:
    """The neutral masses of ``open_components``, largest first."""
    return [item["mass"] for item in open_components(store, screen)]


def open_components(store, screen) -> list[dict]:
    """The reaction timepoint's real LC-MS components that no listed compound explains, largest first, each ``{"mass"``
    (neutral)``, "minutes"`` (None for a typed mass)``}``: a compound ``lcms.components`` lists (a UV peak, or two ions
    agreeing), not background or a known contaminant, its mass resting on an ion of S/N ``OPEN_SNR`` or more, and no
    listed compound's component mass (``reaction_candidates.component_mass``) within the run's tolerance. Without a
    saved run, the typed masses the candidate pool looks for (``candidate_pool.inputs``)."""
    from . import candidate_pool, lcms
    from .batch import _saved_run
    from .ions import PROTON
    from .providers import load_settings
    from .reaction_candidates import component_mass
    tolerance = float(load_settings(store).get("mz_tolerance_da", .3))
    run = _saved_run(store)
    if run is None:
        given = candidate_pool.inputs(store, screen) or {}
        modes = given.get("modes") or {}
        return [{"mass": float(mz) + (PROTON if modes.get(mz) == "-" else -PROTON), "minutes": None} for mz in given.get("unexplained_mz") or []]
    listed = [mass for mass in (component_mass(item.get("smiles")) for item in store.list("candidate") if item.get("included", True)) if mass]
    found = []
    for component in lcms.components(run):
        mass, snr = component.get("neutral_mass"), max((ion.get("snr") or 0. for ion in component.get("mass_from") or []), default=0.)
        if (not component.get("listed") or component.get("background") or component.get("contaminant") or not mass
                or snr < OPEN_SNR or any(abs(mass - other) <= tolerance for other in listed)):
            continue
        found.append((-((component.get("uv") or {}).get("share") or 0.), -snr, float(mass), component.get("retention_time_min")))
    return [{"mass": mass, "minutes": minutes} for *_, mass, minutes in sorted(found, key=lambda item: item[:3])]


def open_mass_text(entry: dict) -> str:
    """What the second pass made of one open mass (an entry of the ``OPEN_MASSES`` record), in words: "fits two units
    of the alcohol less 2 H (C24H28N2O6); no structure reached by the app's steps"."""
    made = entry.get("compositions") or []
    if not made:
        return "no sum of the flask's compounds gives this mass"
    first = made[0]
    said = f"fits {first['words']} ({first['formula']})" + (f", or {len(made) - 1} other sum{'' if len(made) == 2 else 's'}" if len(made) > 1 else "")
    reached = sum(item["reached"] for item in made)
    if reached:
        return f"{said}; {reached} structure{'' if reached == 1 else 's'} reached by the app's steps and listed"
    return said + ("; not searched for structures, as the second pass had reached its limit" if not entry.get("searched")
                   else "; no structure reached by the app's steps")


def open_mass_words(store, sample_id, minutes=None, mass=None, tolerance: float = .3) -> str:
    """``open_mass_text`` of the open mass of a timepoint that elutes at ``minutes`` (within ``SAME_PEAK_MIN``) or has
    the neutral ``mass`` (within ``tolerance``); "" when the second pass kept none such."""
    kept = store.list(OPEN_MASSES, id=sample_id) if sample_id else []
    for entry in (kept[-1]["masses"] if kept else []):
        if (minutes is not None and entry.get("minutes") is not None and abs(entry["minutes"] - minutes) <= SAME_PEAK_MIN
                or mass is not None and abs(entry["mass"] - mass) <= tolerance):
            return open_mass_text(entry)
    return ""


def second_pass(store, controller, screen, say) -> list[dict]:
    """The second pass inside Analyze, on the reaction timepoint after its first comparison. For each
    LC-MS component no listed compound explains (``open_masses``), its neutral mass is written as the flask's
    units (``candidate_pool.compositions``) and each composition's structures that elementary steps reach are listed
    (``candidate_pool.explain``: origin "by mechanism", with its ``steps``). The open signals' fragments
    (``fragments.open_fragments``) that a SMARTS names are handed to the search. At most ``SECOND_PASS_MOST`` structures within ``SECOND_PASS_S``; when a cap ends the pass early it is said.
    The flask's units include the scheme's products and the compounds this comparison found. What each open mass came
    to (its compositions, and how many structures each reached) is kept as the timepoint's ``OPEN_MASSES`` record, so
    the LC-MS table and the flask's Open list can say it in words. Returns the candidates listed."""
    from . import candidate_pool, result_text
    from .providers import load_settings
    sample_id = store.list("analysis")[-1]["sample_id"]
    found = []
    try:   # the open signals' fragments, handed to the search (kept after the amounts, by keep_fragments)
        from . import fragments
        found = fragments.open_fragments(store, sample_id, screen=screen) or []
    except Exception as error:
        say(f"The open signals could not be read as fragments ({type(error).__name__}: {error}).")
    pieces = [fragment["smarts"] for fragment in found if fragment.get("smarts")]
    smiles = {item["id"]: item.get("smiles") for item in store.list("candidate")}
    found = [smiles.get(row["candidate_id"]) for row in (screen or {}).get("results", [])
             if result_text.result(row, None, (screen or {}).get("fragments"))[0] == "found"]
    flask = candidate_pool.flask(store, found, named=True) if store.list("reaction") else None
    tolerance = float(load_settings(store).get("mz_tolerance_da", .3))
    masses = open_components(store, screen) if flask and hasattr(candidate_pool, "explain") else []
    if not masses:
        return []
    deadline, listed, seen, bound, kept = time.monotonic() + SECOND_PASS_S, [], set(), None, []
    have = {item.get("smiles") for item in store.list("candidate")}
    for opened in masses:
        neutral = opened["mass"]
        kept.append(dict(opened, compositions=[], searched=not bound))
        if bound:   # past the limit a mass keeps its compositions, which cost nothing, and is not searched
            kept[-1]["compositions"] = [{"text": item["text"], "words": candidate_pool.in_words(item), "formula": item["formula"], "reached": 0}
                                        for item in candidate_pool.compositions(neutral, flask, tolerance)]
            continue
        try:
            for composition in candidate_pool.compositions(neutral, flask, tolerance):
                kept[-1]["compositions"].append({"text": composition["text"], "words": candidate_pool.in_words(composition),
                                                 "formula": composition["formula"], "reached": 0})
                for entry in candidate_pool.explain(composition, flask, pieces):
                    if len(listed) >= SECOND_PASS_MOST:
                        bound = f"{SECOND_PASS_MOST} structures"
                        break
                    if entry.get("smiles"):
                        kept[-1]["compositions"][-1]["reached"] += 1
                    if not entry.get("smiles") or entry["smiles"] in have | seen:
                        continue
                    seen.add(entry["smiles"])
                    try:
                        record = controller.add_structure(entry["smiles"], entry.get("name") or "", "smiles",
                                                          source=f"by mechanism for M {neutral:.1f} ({composition['text']})")
                    except Exception:   # a structure the bridge cannot read is not listed
                        continue
                    listed.append(store.put("candidate", dict(record, included=True, origin="by mechanism",
                                                              steps=list(entry.get("steps") or []))))
                if bound or time.monotonic() > deadline:
                    break
        except Exception as error:
            say(f"No mechanism could be found for M {neutral:.1f} ({type(error).__name__}: {error}).")
        if bound or time.monotonic() > deadline:
            bound = bound or f"{SECOND_PASS_S:.0f} s"
    with store.transaction():
        store.put(OPEN_MASSES, {"id": sample_id, "masses": kept})
    if listed:
        say(f"{len(listed)} structure{'s' if len(listed) != 1 else ''} proposed by mechanism for LC-MS masses the first "
            "comparison left open, and compared." + (f" The search stopped at its limit of {bound}; masses after that were "
                                                    "not searched." if bound else ""))
    return listed


def keep_fragments(store, screen, say) -> None:
    """The open signals' fragments of the reaction timepoint (``fragments.open_fragments``, after the amounts, so each
    has its amount per standard), kept as records ``FRAGMENT`` in place of the last analysis's; the last may be the
    one-line count of groups too crowded to read ("S0")."""
    from . import fragments
    sample_id = store.list("analysis")[-1]["sample_id"]
    try:
        found = fragments.open_fragments(store, sample_id, screen=screen) or []
    except Exception as error:
        say(f"The open signals could not be read as fragments ({type(error).__name__}: {error}).")
        return
    with store.transaction():
        for record in store.list(FRAGMENT, sample_id=sample_id):
            store.delete(FRAGMENT, record["id"])
        for fragment in found:
            store.put(FRAGMENT, dict(fragment, id=f"{sample_id}:{fragment['id']}", fragment_id=fragment["id"], sample_id=sample_id))


def uv_rows(store, amounts, settings, say) -> None:
    """UV amounts calibrated on compounds NMR counted (``lcms.uv_amounts``), written into the reaction
    timepoint's amount rows as ``"uv"``; a listed compound with a UV peak and no NMR amount gets a row with ``"uv"``
    only. A compound's retention time is that of the UV peak its mass stands on (the saved LC-MS evidence); the
    standard's is not needed (within one run its area cancels). Skipped while
    ``lcms.uv_amounts`` is not merged."""
    from . import lcms
    from .batch import _saved_run
    if not hasattr(lcms, "uv_amounts") or not amounts:
        return
    own = store.list("analysis")[-1]["sample_id"]
    tube = next((tube for tube in amounts.get("tubes", []) if tube["sample_id"] == own and tube.get("measured")), None)
    run = _saved_run(store) if tube is not None else None
    if run is None:
        return
    measured = tube["measured"]
    evidence = ((store.list(LCMS_EVIDENCE, id=own) or [{}])[-1]).get("results") or {}

    def when(identifier):
        return ((evidence.get(identifier) or {}).get("uv") or {}).get("time_min")

    candidates = {item["id"]: item for item in store.list("candidate") if item.get("included", True)}
    nmr = {row["id"]: row.get("amount") for row in measured["rows"]}
    asked = {identifier: {"retention_time_min": when(identifier), "per_standard": nmr.get(identifier),
                          "smiles": item.get("smiles"), "name": item.get("name")}
             for identifier, item in candidates.items() if when(identifier) is not None and identifier != measured.get("standard")}
    # a compound with no NMR amount whose mass stands on the UV peak of one the NMR counted has no UV peak of its own:
    # read from that peak it took the calibrant's amount (a screen vial: an alkene cleavage product, 0.66 per standard,
    # on 1,4-dicyanobenzene's peak at 2.28 min)
    counted = [entry["retention_time_min"] for entry in asked.values() if entry["per_standard"] is not None]
    asked = {key: entry for key, entry in asked.items()
             if entry["per_standard"] is not None or not any(abs(entry["retention_time_min"] - time) <= .02 for time in counted)}
    if not asked:
        return
    try:
        found = lcms.uv_amounts(run, asked) or {}
    except Exception as error:
        say(f"UV amounts could not be calibrated ({type(error).__name__}: {error}).")
        return
    rows = {row["id"]: row for row in measured["rows"]}
    for key, uv in found.items():
        if key in rows:
            rows[key]["uv"] = uv
        elif uv.get("per_standard") is not None:
            measured["rows"].append({"id": key, "amount": None, "signals": [], "uv": uv})
    with store.transaction():
        store.put("tube-amounts", amounts)


def keep_balance(store, say=print) -> None:
    """The balance per group of each reaction timepoint (``tubes.balance``), kept as its ``batch.BALANCE`` record:
    the sentences of the groups that do not close, and ``doubt``, the compounds an "over" group rests on. The standard's
    mmol as the conditions give it, else as the amounts worked it out (the solvent ratio). After Analyze, and again when
    a screen's comparison finds two portions in a vial (``batch.keep_shared``)."""
    from . import tubes
    from .batch import BALANCE, loading_mmol, standard_mmol
    own = store.list("analysis")[-1]["sample_id"]
    reactions = store.list("reaction")
    conditions = (reactions[-1].get("conditions") or "") if reactions else ""
    stated = next((tube.get("stated") for tube in (tubes.current(store) or {}).get("tubes", [])
                   if tube["sample_id"] == own and tube.get("stated")), None) or {}
    for tube in tubes.balance(store, standard_mmol(conditions) or stated.get("standard_mmol"), loading_mmol(conditions)):
        kept = []
        for line in tube["groups"]:
            if line["flag"]:
                say(f"{tube['name']}: {line['sentence']}")
                kept.append(line["sentence"])
        with store.transaction():   # the summary's story reads it, so it never measures again
            store.put(BALANCE, {"id": tube["sample_id"], "lines": kept,   # and the compounds an "over" group rests on
                                "doubt": [{"smiles": line["suspect"], "group": line["group"], "alone": line["alone"],
                                           "held": line["in_solution"], "put": line["reference"]}
                                          for line in tube["groups"] if line.get("suspect")]})


def _measure_alone(store, captured, cancelled, say) -> int:
    """Measure the multiplets of a timepoint's compared 1D 1H spectra when it has no 2D and no 13C spectrum, where the
    1H spectrum alone gives each compound's word and the resolved-multiplet rule (Found for scheme
    compounds) needs them; nothing is measured where another spectrum decides. How many were measured."""
    from .experimental_splitting import measure_for_verdict
    experiments = captured["experiments"]
    if any(experiment["dimension"] == 2 or experiment["isotopes"] == ["13C"] for experiment in experiments):
        return 0
    return measure_for_verdict(store, [experiment["id"] for experiment in experiments
                                       if experiment["dimension"] == 1 and experiment["isotopes"] == ["1H"]], cancelled, say)


def analyse(store, controller, wait_seconds=3600, progress=None, cancelled=None, say=print, ready=None, again=False,
            pool=True, prepared=None, settled=None):
    """List, predict, compare, measure and propose; returns a sentence when the analysis could not be done, else None.

    ``progress(sentence, fraction)`` is called at each stage and while compounds are predicted. ``cancelled`` is a
    ``threading.Event``: once set, the chain stops at its next step by raising ``Cancelled``. ``say`` receives the
    remarks a chemist should see afterwards (a residue that was listed, a spectrum that was left out).

    ``ready()`` is called once the comparison, amounts, balance and quality are saved, before what to run next and the
    search for structures that explain what is left (192 s of 546 on a real crude): Claude's analysis
    starts on them while those run. ``again``: the list changed after a whole analysis (structures a reply added, a
    proposal taken out): what has no prediction is predicted and everything is compared and measured again, but
    nothing is listed or proposed; the app's suggestions stay those of the whole analysis.

    ``pool`` False leaves out the search for structures that explain what is left and the suggestions (``propose``):
    an Analyze with Claude runs them after its result (``pool_job``).

    ``prepared({"unsettled": [experiment ids]})``, given, makes a data-first stage while the prediction workers start
    (``_prepare``) and is called at its end: each compared tube's scale moved on the compounds known to be in it, the
    medium's fits and the maps' scans kept, each compared timepoint's signal table saved, with nothing predicted or
    compared yet; the Analysis can start on it. ``unsettled``: the spectra whose scale a
    move from the found compounds' predictions can still change. ``settled({"moved": [those it moved]})`` is called
    after the chain's last comparison, when no scale moves any more. Neither with ``again``.
    """
    from . import common_impurities, tubes
    from .adapters.combined import combined_runtime_status
    from .ions import polarity_setting
    from .jobs import JobCoordinator
    from .processed_spectra import effective_experiment, ensure_processing
    from .processing import normalize_solvent
    from .providers import ProviderWorkflow, load_settings
    from .reaction_candidates import reaction_checklist, register_checklist, register_standard
    from .screening_workflow import capture_screen_inputs, compute_screen, re_reference

    cancelled = cancelled or threading.Event()

    def stage(sentence, fraction):
        if cancelled.is_set():
            raise Cancelled()
        if progress:
            progress(sentence, fraction)

    stage("Listing the compounds this reaction can give", 0.)
    settings = load_settings(store)
    from .adapters.combined import warm
    if any(exp.get("role") == "target" and exp.get("dimension") for exp in store.list("experiment")):
        warm(settings.get("nmr_solvent"), cancelled)   # the predictors start while the compounds are listed and the spectra referenced
    kind = sample_type(settings)
    reactions = store.list("reaction")
    checklist = None
    if not again:   # a re-run after the list changed lists nothing from the scheme, the conditions or the spectra
        if reactions and "solvents" not in reactions[-1]:   # a scheme read before solvents had a role of their own
            from .common_impurities import mark_solvents
            with controller.lock, store.transaction():
                reactions[-1] = store.put("reaction", mark_solvents(reactions[-1]))
        if reactions and not reactions[-1].get("solvents"):   # solvents written only in the conditions ("MeCN:H2O 4:1"): the medium's
            from .flask_balance import fill_solvents
            with controller.lock:
                written = fill_solvents(store)
            if written:
                reactions = store.list("reaction")
                say(f"Reaction solvents read from the conditions: {reactions[-1].get('solvents_from')}.")
        if reactions:
            try:
                checklist = reaction_checklist(reactions[-1], settings.get("observed_mz", ()), settings.get("mz_tolerance_da", 0.3),
                                               polarity_setting(settings), settings.get("lcms_peaks", ()))
            except ValueError as error:   # a scheme whose structures cannot be read
                return str(error)
            checklist = for_sample(checklist, kind)
            register_checklist(controller, reactions[-1], [item["smiles"] for item in checklist["candidates"] if item["suggested"]])
        register_standard(controller)
        from .batch import list_catalysts
        for name in list_catalysts(controller):   # a catalyst written only in the conditions text is a compound in the tube
            say(f"{name}, named in the conditions, is listed.")
        residues = common_impurities.list_seen(controller)
        if residues:
            say(f"{len(residues)} solvent or workup residue{'s' if len(residues) != 1 else ''} listed: every measured signal is in the spectra.")
    from .diastereomers import expand   # a compound drawn flat stands for its diastereomers: each listed, centres marked
    expand(controller, say)
    experiments = [experiment for experiment in store.list("experiment") if experiment.get("role") == "target"]
    compounds = [compound for compound in store.list("candidate") if compound.get("included", True)]
    by_mass = lcms_timepoints(store, settings, experiments)   # timepoints with a run and no NMR spectrum
    if not by_mass and not experiments and settings.get("observed_mz"):
        by_mass = [(controller.analysis["sample_id"], "Reaction", settings)]
    if compounds and not experiments and by_mass:
        stage("Matching the compounds' masses to the chromatography/MS run", .5)   # no NMR spectrum: nothing to predict or compare
        if prepared:
            prepared({"unsettled": []})
        records = []
        for sample_id, name, run in by_mass:
            rec = analyse_lcms(store, sample_id, run)
            records.append((sample_id, name, run, rec))
            say((f"{name}: " if len(by_mass) > 1 else "") + lcms_summary(rec))
        if pool and not again and store.list("reaction") and any(rec.get("open_peaks") for *_, rec in records):
            try:
                added_ms = second_pass(store, controller, None, say)
                if added_ms:
                    for sample_id, name, run, _ in records:
                        analyse_lcms(store, sample_id, run)
            except Exception as error:
                say(f"Open-mass mechanism search did not complete ({error}).")
        if ready:
            ready()
        if settled:
            settled({"moved": []})
        try:
            unlikely = 0 if again else suggest_structures(controller, None, checklist, pool=False)[1]
        except Exception as error:
            unlikely = 0
            say(f"No structures could be suggested ({error}).")
        if unlikely:
            say(f"{unlikely} less likely compound{'s' if unlikely != 1 else ''} from the reaction's checklist "
                f"{'are' if unlikely != 1 else 'is'} suggested. A suggestion is compared with the run once you keep it.")
        stage("Done", 1.)
        return None
    if not compounds or not experiments:
        return "Nothing to analyze: add the reaction or a compound, and a spectrum."
    status = combined_runtime_status(dict(settings, project_root=str(store.path)))
    if not status["available"]:
        return "Shift prediction is not set up on this computer. " + status["reason"]

    stage("Referencing the spectra", .04)
    solvents = []   # every NMR solvent of the experiment's spectra: a compound is predicted in each
    for remark in pick_solvent_peaks(store):
        say(remark)
    for experiment in experiments:
        ensure_processing(store, experiment["id"])
        shown = effective_experiment(store, experiment)
        solvent = shown.get("solvent") or shown.get("metadata", {}).get("solvent")
        if solvent and normalize_solvent(solvent) not in [normalize_solvent(known) for known in solvents]:
            solvents.append(solvent)
    if not solvents:
        return "The NMR solvent of the spectrum is not known. Open the analysis and choose it."
    if not again:   # the last analysis's suggestions go now, not at its end: Claude may read the sheet before then
        with controller.lock, store.transaction():
            for record in store.list(SUGGESTION, state="waiting"):
                store.delete(SUGGESTION, record["id"])

    def predict(group, first, span, meanwhile=None):
        """Predict ``group`` in every NMR solvent of the spectra; a sentence when nothing could be predicted, else None.
        ``meanwhile()`` runs once the jobs are handed to their workers, before they are waited for."""
        from . import consult
        from .knowns import KNOWN_ONLY
        from .processing import normalize_solvent
        group = [compound for compound in group if compound.get("background") not in KNOWN_ONLY]   # named by the knowns, not predicted
        # Reuse any CSP5 predictions already computed during Quick/Full analysis.
        consult.persist_cached_predictions(store, [c["id"] for c in group], solvents)

        def _done_pairs():
            pairs = set()
            for p in store.list("prediction", status="completed"):
                solv = normalize_solvent(p.get("solvent") or (p.get("bundle") or {}).get("solvent") or "")
                if p.get("candidate_id") and solv:
                    pairs.add((p["candidate_id"], solv))
            return pairs

        done_pairs = _done_pairs()
        missing = [(solvent, compound) for solvent in solvents for compound in group
                   if (compound["id"], normalize_solvent(solvent)) not in done_pairs]
        # On a re-run (again=True), batch-predict any remaining non-boron additions in one CSP5 call
        # instead of spawning CombinedAdapter + Java nmrshiftdb2 per structure.
        if again and missing:
            predictor = consult._predictor()
            if predictor is not None:
                by_solv = {}
                for solvent, compound in missing:
                    smiles = compound.get("smiles") or ""
                    if smiles and not consult._wants_nmrnet(smiles):
                        by_solv.setdefault(normalize_solvent(solvent), []).append(smiles)
                for solv, smiles_batch in by_solv.items():
                    try:
                        predictor(list(dict.fromkeys(smiles_batch)), solv)
                    except Exception:
                        pass
                consult.persist_cached_predictions(store, [c["id"] for c in group], solvents)
                done_pairs = _done_pairs()
                missing = [(solvent, compound) for solvent in solvents for compound in group
                           if (compound["id"], normalize_solvent(solvent)) not in done_pairs]
        if not missing:
            if meanwhile:
                meanwhile()
            return None

        # Where the predictors take turns (a small computer), every compound waits at its main predictor before any
        # goes on to nmrshiftdb2, so that each predictor is loaded once: a thread for every job, which only waits.
        coordinator = JobCoordinator(store, max_workers=min(max(4, len(missing)), 64) if machine.predictors_by_turns() else 4)
        try:
            workflow = ProviderWorkflow(controller, coordinator)
            jobs = [(compound, workflow.combined_predict(compound["id"], solvent=solvent)["id"]) for solvent, compound in missing]
            wanted = [identifier for _, identifier in jobs]
            if meanwhile:
                meanwhile()
            deadline = time.monotonic() + wait_seconds
            while True:
                states = [store.get("job", identifier).get("state") for identifier in wanted]
                waiting = sum(1 for state in states if state in ("queued", "running"))
                if not waiting:
                    break
                if cancelled.is_set():
                    for identifier in wanted:
                        coordinator.cancel(identifier)
                    raise Cancelled()
                if time.monotonic() > deadline:
                    return f"The predictions did not finish within {wait_seconds} s."
                done = len(wanted) - waiting
                stage(f"Predicting shifts: {done} of {len(wanted)} done", first + span * done / len(wanted))
                time.sleep(.05)
        finally:
            coordinator.shutdown(wait=True)
        predicted = {record["candidate_id"] for record in store.list("prediction", status="completed")}
        if not predicted:
            # why each of this analysis's jobs ended without a prediction: a compound the predictors refuse, or a failure
            reasons = [(store.get("job", identifier).get("error") or {}).get("message", "") for identifier in wanted]
            reason_text = " ".join(dict.fromkeys(filter(None, reasons)))[:600]
            # Organometallic / multi-fragment salt schemes where no local shift predictor covers any compound:
            # warn and continue data-first analysis (signal table, 2D scans, LC-MS) instead of aborting.
            if any(tok in reason_text.lower() for tok in ("element", "connected structure", "counter-ion", "unsupported")):
                say(f"No compound could be shift-predicted locally ({reason_text}); continuing with measured NMR and LC-MS data.")
                return None
            return "No compound could be predicted. " + reason_text
        for compound, identifier in jobs:   # a compound without a prediction is left out alone; the chemist is told which and why
            if compound["id"] not in predicted and compound["id"] not in said:
                said.add(compound["id"])
                reason = (store.get("job", identifier).get("error") or {}).get("message") or "its prediction could not be read"
                say(f"Not checked: {compound.get('name') or compound.get('smiles') or 'a listed compound'}. "
                    f"Its prediction could not be completed ({reason.rstrip('.')}).")
        return None

    def compare_all(first, span):
        """Compare every timepoint (clean starting materials first); returns ``(screen, captured, compared)`` of the
        reaction timepoint's comparison and every reaction timepoint's (inputs, comparison)."""
        tubes.forget_references(store)
        screen = captured = None
        compared = []
        for place, tube in enumerate(timepoints):
            stage(f"Comparing the compounds with the spectra of {tube['name']}" if samples else "Comparing the compounds with the spectra",
                  first + span * place / (len(samples) + 1))
            captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
            if _measure_alone(store, captured, cancelled, say):   # a 1H spectrum alone gives the word: its multiplets
                captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
            for record in captured["coverage"]:   # a spectrum of this timepoint that is not compared is never left out silently
                if record["status"] == "Excluded" and record["name"] not in excluded:
                    excluded.add(record["name"])
                    say(f"{record['name']} was not compared: {record['reason'].rstrip('.')}.")
            screen = compute_screen(store, captured)
            moved = re_reference(store, screen)
            if moved:   # a solvent moved every signal: compare again on the corrected scale
                for sentence in moved:
                    say(sentence)
                captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
                if _measure_alone(store, captured, cancelled, say):   # on the corrected scale
                    captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
                screen = compute_screen(store, captured)
            with store.transaction():
                store.put("spectral-screen", screen)
                store.put(LAST_SCREEN, {"id": tube["sample_id"], "screen_id": screen["id"]})
                compaction.drop_replaced(store, tube["sample_id"])   # megabytes each, and never read again
            if tube["role"] == "starting material":
                remark = tubes.keep_reference(controller, tube, captured, screen)
                if remark:
                    say(remark)
            else:
                compared.append((captured, screen))
                screens[tube["sample_id"]] = screen
        return screen, captured, compared

    def lcms_step():
        for sample_id, name, run in by_mass:   # a timepoint with an LC-MS run and no NMR spectrum is analyzed from its run
            say(f"{name}: " + lcms_summary(analyse_lcms(store, sample_id, run)))
        for tube in timepoints:   # one compared by NMR that has a run: the same LC-MS step, as evidence beside its verdicts
            run = run_settings(store, tube["sample_id"], settings)
            if run is not None:
                analyse_lcms(store, tube["sample_id"], run, alone=False)
                owner = run_owner(store, tube["sample_id"])
                if owner["own"] is False and tube["sample_id"] not in owners:   # another sample's run: said once
                    owners.add(tube["sample_id"])
                    say((f"{tube['name']}: " if len(timepoints) > 1 else "") + owner["why"])

    said, excluded, owners, screens = set(), set(), set(), {}
    own = controller.analysis["sample_id"]
    samples = [tube for tube in tubes.tubes(store) if tube["sample_id"] != own]
    # Clean starting materials first: what they measure is used when the other timepoints are compared.
    samples.sort(key=lambda tube: tube["role"] != "starting material")
    timepoints = [*samples] + ([] if own in {sample_id for sample_id, _, _ in by_mass} else
                               [{"sample_id": own, "name": "the reaction mixture", "role": "reaction"}])
    unsettled = []   # what the data-first stage left movable (``prepared``)
    first = None if again else lambda: fit_aside(store)
    if prepared and not again:
        def first():   # the data-first stage while the predictions run, then the other tubes' line fits on the final scale
            unsettled.extend(_prepare(store, timepoints, say, cancelled))
            prepared({"unsettled": list(unsettled)})
            fit_aside(store)
    stage(f"Predicting the shifts of {len(compounds)} compound{'' if len(compounds) == 1 else 's'}", .08)

    problem = predict(compounds, .08, .5, first)
    if problem:
        return problem

    screen, captured, compared = compare_all(.6, .15)
    try:   # does the tube hold this reaction at all? said without asking a model, and kept for the scheme it was made for
        from .models import input_hash as _hash
        # after a reply the whole analysis's check stands for the same scheme: it feeds no word or amount, and a reply's
        # proposals count only through a starting material's own atoms (``tubes.scheme_check``); 25 to 32 s on a real crude
        scheme = _hash({key: (reactions or [{}])[-1].get(key) for key in ("reactants", "products")})
        check = None if again else tubes.scheme_check(store)
        kept = store.list(tubes.SCHEME_CHECK, id=controller.analysis["sample_id"])
        if check:
            with store.transaction():
                store.put(tubes.SCHEME_CHECK, dict(check, id=controller.analysis["sample_id"], scheme=scheme))
        elif kept and kept[-1].get("scheme") != scheme:   # the scheme was corrected: the old finding no longer holds
            with store.transaction():
                store.delete(tubes.SCHEME_CHECK, controller.analysis["sample_id"])
        check = check or next((record for record in kept if record.get("scheme") == scheme), None)
        if check:
            say(check["sentence"])
    except Exception as error:
        say(f"Whether the tube matches its scheme could not be checked ({error}).")
    lcms_step()

    # A small molecule the knowns found explaining a signal (acetone, acetic acid, methanol) is a listed compound from
    # here on, a residue with a word and an amount (contaminants are listed, with where they come from).
    small = [] if again else [store.get("candidate", identifier)
                              for identifier in common_impurities.list_explained(controller, [tube["sample_id"] for tube in timepoints])]
    if small:
        say(f"{', '.join(item['name'] for item in small)} listed: {'its signal is' if len(small) == 1 else 'their signals are'} in the spectra.")
    # Data first (steps 2 and 5): each timepoint's signals as typed items, the ones no compound claims grouped and looked
    # up; a lookup hit is listed as a proposal and compared below like any other compound
    from . import signal_table
    looked_up = []
    for sample_id, compared_screen in screens.items():
        try:
            signal_table.build_table(store, sample_id, compared_screen)
            signal_table.build_groups(store, sample_id, compared_screen)
            if sample_id == own and not again:
                looked_up = signal_table.propose(store, controller, sample_id)
        except Exception as error:   # a reading beside the comparison, never a reason for it to stop
            say(f"The signals of {sample_id} could not be grouped and looked up ({type(error).__name__}: {error}).")
    if looked_up:
        say(f"{', '.join(item.get('name') or item.get('smiles') for item in looked_up)} listed: looked up for signals no listed compound explains.")
    small = small + looked_up
    if not again:
        common_impurities.list_background(controller, [tube["sample_id"] for tube in timepoints])   # shown, never compared
    # The second pass: what the comparison leaves open goes to the fragment assembler and the mechanism
    # search; their structures are predicted and compared like any candidate, once, within SECOND_PASS_S.
    if not again and (kind != "isolation" or small):
        stage("Proposing structures for what is still open", .76)
        added = small + (second_pass(store, controller, screen, say) if kind != "isolation" else [])
        if added:
            problem = predict(added, .77, .02)
            if problem:
                say(f"The structures proposed for what is open were not predicted ({problem})")
            else:
                screen, captured, compared = compare_all(.79, .01)
                lcms_step()
                # Prune rejected second_pass proposals (by mechanism / assembled) that came back not_found with no LC-MS support
                # so failed hypothetical guesses do not clutter the chemist's compound list as Possibly.
                from . import result_text
                sp_origins = {"by mechanism", "assembled from signals"}
                sp_ids = {c["id"] for c in added if c and c.get("origin") in sp_origins}
                if sp_ids and screen:
                    drop_ids = []
                    for row in screen.get("results") or []:
                        cid = row.get("candidate_id")
                        if cid in sp_ids and not row.get("lcms_seen") and result_text._result(row, None, screen.get("fragments"))[0] == "not_found":
                            drop_ids.append(cid)
                    if drop_ids:
                        with controller.lock, store.transaction():
                            for cid in drop_ids:
                                rec = store.get("candidate", cid)
                                if rec:
                                    store.put("candidate", dict(rec, included=False))
                        screen, captured, compared = compare_all(.795, .005)
    if settled and prepared and not again:   # the last comparison is made: no scale moves after it
        from .processed_spectra import current_processing
        settled({"moved": [eid for eid in unsettled
                           if ((current_processing(store, eid) or {}).get("provenance") or {}).get("user_options", {}).get("solvent_shift")]})
    from .knowns import mark_background
    mark_background(store)   # the tube's solvents, residues and standard, for the bank's chip and the readers below
    from .knowns import KNOWN_ONLY
    listed = [compound for compound in store.list("candidate") if compound.get("included", True) and compound.get("background") not in KNOWN_ONLY]
    predicted = {record["candidate_id"] for record in store.list("prediction", status="completed")} & {item["id"] for item in listed}
    say(f"{len(predicted)} of {len(listed)} compounds predicted; "
        f"{sum(1 for row in screen['results'] if row.get('eligible'))} compared with the spectra.")

    # The comparison stands whether or not the steps below succeed: each reports its own failure and stops nothing.
    stage("Measuring the amounts", .8)
    try:
        amounts = tubes.compute(store)
        uv_rows(store, amounts, settings, say)
        keep_fragments(store, screen, say)
        if kind in ("pure", "fraction"):
            said = purity(store, amounts, own)
            say(f"Sample ({SAMPLE_TYPES[kind]}): " + (said or "no listed compound is found with an amount, so no main compound is named."))
    except Exception as error:
        say(f"The amounts could not be measured ({error}).")
    try:   # the balance per group of each timepoint: a balance that closes says nothing, one that does not is a finding
        keep_balance(store, say)
    except Exception as error:
        say(f"The balance per group could not be worked out ({error}).")
    try:   # the balance per input and per region of the reaction timepoint, In the flask's main result (data-first step 4)
        from . import flask_balance
        flask_balance.compute(store, own)
    except Exception as error:
        say(f"The balance per input could not be worked out ({error}).")
    try:   # what each spectrum and run can be trusted for, one line each, from what the steps above measured
        from . import quality
        quality.keep(store, screen, say)
    except Exception as error:
        say(f"The quality of the spectra could not be summed up ({error}).")
    if ready:
        ready()
    try:
        from .next_experiment import compute
        for read, found in compared:   # what to run next is worked out for each timepoint from its own comparison
            compute(store, read, found)
    except Exception as error:
        say(f"What to run next could not be worked out ({error}).")
    if again:   # the suggestions stay those of the whole analysis, less any the list now holds
        drop_listed_suggestions(controller)
        stage("Done", 1.)
        return None
    if pool:
        propose(store, controller, screen, captured, checklist, stage, cancelled, say)
    stage("Done", 1.)
    return None


def propose(store, controller, screen, captured, checklist, stage, cancelled, say) -> None:
    """The end of a whole analysis: the search for structures that explain what is left (``candidate_pool``) and the
    suggestions, those of the pool and the checklist's less likely compounds. An Analyze with Claude runs it after its
    result is shown (``pool_job``)."""
    from . import candidate_pool
    from .adapters.csp5 import CSP5Cancelled, LocalCSP5Adapter
    from .providers import load_settings
    stage("Looking for structures that explain what is left", .9)
    pool = sample_type(load_settings(store)) != "isolation"   # the pool builds on the reaction, which an isolation mixture does not have
    if pool and candidate_pool.inputs(store, screen) and not candidate_pool.current(store, screen):
        try:
            adapter = LocalCSP5Adapter()
            candidate_pool.compute(store, captured, screen, lambda smiles, solvent: adapter.predict_many(
                smiles, solvent, cancelled, progress=lambda sentence: stage(sentence, -1.)))
        except CSP5Cancelled:
            raise Cancelled() from None
        except Cancelled:
            raise
        except Exception as error:   # no prediction, no proposals; the comparison does not depend on them
            say(f"No structures were proposed ({error}).")
    try:
        proposed, unlikely = suggest_structures(controller, screen, checklist, pool)
    except Exception as error:
        proposed = unlikely = 0
        say(f"No structures could be suggested ({error}).")
    if proposed:
        say(f"{proposed} structure{'s are' if proposed != 1 else ' is'} suggested for what the list leaves unexplained.")
    if unlikely:
        say(f"{unlikely} less likely compound{'s' if unlikely != 1 else ''} from the reaction's checklist "
            f"{'are' if unlikely != 1 else 'is'} suggested. A suggestion is compared with the spectra once you keep it.")


# processes a reference tube's medium fits run in at once (one spectrum each: 35 to 120 s on a real crude's aliquot
# and sibling runs, against 0.1 to 10 s for the compared tubes'): up to 4, by the computer's processors
# and memory
FIT_PROCESSES = machine.fit_processes()


def _one_d(experiments) -> list[str]:
    return [experiment["id"] for experiment in experiments if experiment["dimension"] == 1 and experiment["isotopes"] in (["1H"], ["13C"])]


MOVABLE = ("HSQC", "HMQC")   # the maps a move from the found compounds' predictions can shift (``common_offsets``), with 1D 1H and 13C


def _prepare(store, timepoints, say, cancelled) -> list[str]:
    """The headless chain's data-first stage (``prepared``), for each timepoint it compares: its spectra's scans with no
    prediction (``screening_workflow.screen_scans``), the scale moves the compounds known to be in the tube ask for
    (``re_reference(knowns_only=True)``; 59 of 154 compared spectra in 27 of 37 reactions were moved so), and
    on the final scale the medium's fits and the maps' scans the comparison reads again, and the typed signal table
    (``signal_table.build_table``, on those scans) of each timepoint that is not a clean starting material. Returns the compared 1H,
    13C, HSQC and HMQC spectra no known moved: a move from predictions (``common_offsets``) can still shift those."""
    from . import signal_table
    from .multispectral import hc_kind
    from .processed_spectra import current_processing
    from .screening_workflow import capture_screen_inputs, re_reference, screen_scans

    unsettled = []
    for tube in timepoints:
        if cancelled.is_set():
            raise Cancelled()
        captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
        scans = screen_scans(store, captured)
        moved = re_reference(store, {"scans": scans}, knowns_only=True)
        for sentence in moved:
            say(sentence)
        if moved:   # the comparison reads the scale moved: fit and scan on it now
            captured = capture_screen_inputs(store, sample_id=tube["sample_id"])
            scans = screen_scans(store, captured)
        if tube["role"] != "starting material":   # its maps as the comparison reads them: its tolerances, artefacts marked
            signal_table.build_table(store, tube["sample_id"], {"scans": scans}, scans_only=True)
        for experiment in captured["experiments"]:
            processing = current_processing(store, experiment["id"]) or {}
            if ((experiment["dimension"] == 1 and experiment["isotopes"][0] in ("1H", "13C") or hc_kind(experiment) in MOVABLE)
                    and not ((processing.get("provenance") or {}).get("user_options") or {}).get("solvent_shift")):
                unsettled.append(experiment["id"])
    return unsettled


def fit_aside(store) -> None:
    """Start, in up to ``FIT_PROCESSES`` processes of their own, the fits of the tubes other than the reaction mixture,
    and return at once (``python -m reactionnmr.headless fit <experiment folder> <experiment ids>``): first the line fits
    of their 1H spectra (``fragments.line_fit``, seconds each: the multiplets Claude's first sheet reads of starting
    materials and reference tubes, 38 s one after the other on a real crude), then the medium fits of the reference
    tubes' 1D 1H and 13C spectra (``knowns.conditioned``, minutes). Each is saved when done. A reference tube is never
    compared, so no analysis waited for its medium fits; the Analysis's first look and Claude's second pass read them
    (on a real crude the Analysis fitted them itself, part of its 421 s). The spectra are processed here first, so the
    processes only read them and write their fits."""
    import os
    import subprocess
    from . import tubes
    from .processed_spectra import effective_experiment
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    lines = [f"lines:{identifier}" for tube in tubes.tubes(store) + tubes.reference_tubes(store) if tube["sample_id"] != own
             for identifier in _one_d(tube["experiments"]) if store.get("experiment", identifier)["isotopes"] == ["1H"]]
    spectra = lines + _one_d(experiment for tube in tubes.reference_tubes(store) for experiment in tube["experiments"])
    for identifier in spectra:
        effective_experiment(store, store.get("experiment", identifier.removeprefix("lines:")))
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
               "env": dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                                                   *filter(None, [os.environ.get("PYTHONPATH")])]))}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    for share in (spectra[place::FIT_PROCESSES] for place in range(min(FIT_PROCESSES, len(spectra)))):
        try:
            subprocess.Popen([sys.executable, "-m", __name__, "fit", str(store.path), *share], **options)
        except OSError:   # no process could start: a reader that needs a fit makes it then
            return


def _fit_main(argv) -> int:
    """The process ``fit_aside`` starts: ``fit <experiment folder> <experiment id>...``, an id written "lines:<id>" for
    its line fit, the others for their medium fit, in the order given. Its line fits run here, in no processes of their
    own: ``fit_aside`` started up to ``FIT_PROCESSES`` of these, and four more each would crowd the processor."""
    from . import deconvolution, fragments, knowns
    from .processed_spectra import effective_experiment
    from .store import Store
    deconvolution.FIT_PROCESSES = 1
    with Store(Path(argv[0])) as store:
        for identifier in argv[1:]:
            try:
                experiment = effective_experiment(store, store.get("experiment", identifier.removeprefix("lines:")))
                fragments.line_fit(store, experiment) if identifier.startswith("lines:") else knowns.conditioned(store, experiment)
            except Exception:   # a reader that needs it fits it then
                continue
    return 0


def up_to_date(store) -> bool:
    """Whether the app's own analysis covers the experiment as it is now (the window's ``Session.out_of_date``, read in
    a process of its own): every timepoint with an NMR spectrum has a comparison made with its present inputs. An
    experiment with nothing to analyze yet (no compound or no NMR spectrum) counts as up to date: the analysis that
    runs by itself waits for both."""
    from .screening_workflow import covered
    from .tubes import REFERENCE_ROLE
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    aside = {record["sample_id"] for record in store.list("tube") if record.get("role") == REFERENCE_ROLE}
    samples = {experiment.get("sample_id", own) for experiment in store.list("experiment")
               if experiment.get("role") == "target" and experiment.get("dimension")} - aside
    if not any(compound.get("included", True) for compound in store.list("candidate")):
        return True
    if not samples:
        from .providers import load_settings
        settings = load_settings(store)
        by_mass = lcms_timepoints(store, settings, [])
        if not by_mass and settings.get("observed_mz"):
            by_mass = [(own, "Reaction", settings)]
        if not by_mass:
            return True
        return all(bool(store.list(LCMS_EVIDENCE, id=sid)) for sid, _, _ in by_mass)
    if not store.has("spectral-screen"):
        return False
    return all(covered(store, sample) for sample in samples)


def pool_job(store, controller, progress=None, cancelled=None, say=print) -> None:
    """``propose`` on its own, after an Analyze with Claude showed its result (result first, then
    pool): on the reaction timepoint's saved comparison, with the reaction's checklist as the analysis made it."""
    from .ions import polarity_setting
    from .providers import load_settings
    from .reaction_candidates import reaction_checklist
    from .screening_workflow import capture_screen_inputs, saved_screen
    cancelled = cancelled or threading.Event()

    def stage(sentence, fraction):
        if cancelled.is_set():
            raise Cancelled()
        if progress:
            progress(sentence, fraction)

    settings, reactions = load_settings(store), store.list("reaction")
    checklist = None
    if reactions:
        try:
            checklist = for_sample(reaction_checklist(reactions[-1], settings.get("observed_mz", ()), settings.get("mz_tolerance_da", 0.3),
                                                      polarity_setting(settings), settings.get("lcms_peaks", ())), sample_type(settings))
        except ValueError:   # a scheme whose structures cannot be read: the analysis said so
            checklist = None
    captured = capture_screen_inputs(store, sample_id=controller.analysis["sample_id"])
    screen = saved_screen(store, controller.analysis["sample_id"], captured["key"])
    if screen is not None:   # no NMR comparison (an analysis from LC-MS alone): nothing to search from
        propose(store, controller, screen, captured, checklist, stage, cancelled, say)


def run(project: Path, add=(), do_analyse=False, export: Path | None = None) -> int:
    from .analysis import AnalysisController, BridgeError
    from .exports import export_data
    from .store import Store

    with Store(project) as store:
        controller = AnalysisController(store)
        try:
            for path in add:
                for note in controller.import_path(Path(path)).get("notes", []):
                    print(note)
            if do_analyse:
                problem = analyse(store, controller)
                if problem:
                    print(problem, file=sys.stderr)
                    return 1
            written = export_data(store, export) if export else None
        except (BridgeError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
    if written:   # the report itself, once the store above is closed: the report page's own pages as a PDF
        from .ui.workbench.report_document import export_pdf
        written["pdf"] = str(Path(written["json"]).with_suffix(".pdf"))
        export_pdf(project, written["pdf"])
        print(json.dumps(written, indent=2))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"]:
        raise SystemExit(_fit_main(sys.argv[2:]))
