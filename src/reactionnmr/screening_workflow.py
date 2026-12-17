"""Cache a read-only spectral screen separately from reviewed/native evidence."""
from __future__ import annotations

from copy import deepcopy
import re

from . import joint_fit, knowns
from .models import input_hash
from .processing import (
    RESIDUAL_1H, RESIDUAL_13C, SOLVENT_13C, SOLVENT_13C_HALF_WIDTH_PPM, SOLVENT_SOURCE, normalize_solvent,
    prediction_solvent_status, solvent_metadata_status,
)


EXCLUSION_POLICY = "referenced-residual-solvent-1h-window-v1"


def _source_solvent(source):
    bundle = source.get("bundle", source)
    raw = bundle.get("raw_response", {})
    return (bundle.get("accepted_solvent") or bundle.get("solvent")
            or bundle.get("source", {}).get("solvent")
            or raw.get("csp5", {}).get("sample_solvent")
            or raw.get("nmrnet", {}).get("requested_solvent"))


def residual_solvent_exclusion(experiment, processing=None):
    """Declare an explicit non-diagnostic 1H solvent window after referencing.

    The region is unsuitable for candidate ranking whether its visible signal
    is solvent, a coincident analyte or both. Exclusion makes no peak assignment
    and omits expected regions from the denominator rather than declaring them
    absent. Water/HDO and unverified solvents are never inferred references.
    """
    isotope = experiment.get("isotopes", [None])[0]
    solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
    result = {"policy": EXCLUSION_POLICY, "windows_ppm": [], "solvent": solvent,
              "isotope": isotope, "excludes_expected_regions": True}
    if isotope != "1H" or solvent not in RESIDUAL_1H:
        return result
    processing = processing or {}
    confirmed = processing.get("provenance", {}).get("user_options", {}).get("solvent_confirmed")
    metadata = dict(experiment.get("metadata", {}), name=experiment.get("name", ""))
    if not confirmed and solvent_metadata_status(solvent, metadata)["status"] == "conflict":
        return result
    convention = str(experiment.get("axes", [{}])[0].get("reference_convention", ""))
    referenced = (processing.get("alignment_status") in {"aligned", "reviewed"}
                  or bool(re.match(r"^TMS(?:\b|\s*=)", convention, re.IGNORECASE)))
    if not referenced or processing.get("alignment_status") == "conflict":
        return result
    center = RESIDUAL_1H[solvent]
    result.update(windows_ppm=[[center - .035, center + .035]], expected_ppm=center,
                  reference_source=deepcopy(SOLVENT_SOURCE),
                  note="Residual-solvent region is excluded from tentative ranking; coincident analyte peaks are uninformative here.")
    return result


def expected_sources(candidates, predictions, references, experiment=None):
    sources = {}
    for candidate in candidates:
        completed = [p for p in predictions if p.get("candidate_id") == candidate["id"]
                     and p.get("status") == "completed"]
        if experiment:
            solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
            nucleus = experiment.get("isotopes", [None])[0]
            covering = [p for p in completed if p.get("bundle", {}).get("resonances", {}).get(nucleus)]
            completed = [p for p in covering if solvent and normalize_solvent(_source_solvent(p)) == solvent]
            # A prediction that names no solvent (nmrshiftdb2's pooled references) is used when none in the
            # spectrum's solvent exists; the comparison then warns that solvent compatibility is unqualified.
            completed = completed or [p for p in covering if not _source_solvent(p)]
        literature = [r for r in references if r.get("candidate_id") == candidate["id"]
                      and r.get("active", True)]
        if experiment:
            literature = [r for r in literature if solvent and normalize_solvent(_source_solvent(r)) == solvent
                and r.get("resonances", {}).get(nucleus)]
        # shifts a consultation stated, preferred only where its prediction fit nothing open and they did (consult.weigh)
        preferred = [r for r in literature if r.get("origin") == "consultation" and r.get("prefer")]
        if completed and not preferred:
            sources[candidate["id"]] = completed[-1]
            continue
        literature = preferred or literature
        if literature:
            reference = literature[-1]
            # An inspection wrapper, never persisted as an ML prediction.
            sources[candidate["id"]] = {
                "id": reference["id"], "candidate_id": candidate["id"],
                "source_kind": "literature-reference",
                "provider": "Consultation" if reference.get("origin") == "consultation" else "Published reference",
                "origin": reference.get("origin", "literature"), "note": reference.get("note", ""),
                "status": "completed", "bundle": dict(reference, source_kind="literature-reference"),
            }
    return sources


def _sources_for_experiment(candidates, predictions, references, experiment):
    if experiment.get("dimension") != 2:
        return expected_sources(candidates, predictions, references, experiment)
    if experiment["isotopes"] == ["1H", "1H"]:   # COSY needs proton shifts only
        return expected_sources(candidates, predictions, references, dict(experiment, dimension=1, isotopes=["1H"]))
    # A combined receipt may contain both nuclei; retain separate source IDs if
    # the provider calculated H and C in separate requests.
    channels = [expected_sources(candidates, predictions, references,
                 dict(experiment, dimension=1, isotopes=[nucleus])) for nucleus in ("1H", "13C")]
    sources = {}
    for candidate in candidates:
        identifier = candidate["id"]
        if not all(identifier in channel for channel in channels):
            continue
        h, c = (channel[identifier] for channel in channels)
        if any(value.get("molecule_id") not in (None, candidate.get("molecule_id")) for value in (h, c)):
            continue
        if h["id"] == c["id"]:
            sources[identifier] = h
        else:
            source = deepcopy(h)
            source.update(id=h["id"] + ":" + c["id"], channel_source_ids=[h["id"], c["id"]])
            source["bundle"]["resonances"] = {
                "1H": deepcopy(h["bundle"]["resonances"]["1H"]),
                "13C": deepcopy(c["bundle"]["resonances"]["13C"])}
            source["channel_methods"] = [_source_signature(value) for value in (h, c)]
            sources[identifier] = source
    return sources


def _source_signature(source):
    bundle = source.get("bundle", {})
    return {"provider": source.get("provider"), "model": bundle.get("model"),
            "workflow": bundle.get("workflow"), "model_revision": bundle.get("model_revision"),
            "source_kind": source.get("source_kind", "model-prediction"),
            "solvent": normalize_solvent(_source_solvent(source))}


def screen_key(store, sample_id=None) -> str:
    """``capture_screen_inputs(store, sample_id=sample_id)["key"]``, without copying what was read: finding the saved
    comparison of the present inputs needs the key alone, and the copies are most of the capture's time."""
    return _capture(store, None, None, sample_id, whole=False)["key"]


def capture_screen_inputs(store, experiment_id=None, library=None, sample_id=None):
    """Everything a screen depends on, read in one transaction. ``library``: the measured-compound entries to use
    (default: this computer's). ``sample_id``: the tube whose spectra are compared (default: the analysis's own);
    what the experiment's clean starting-material tubes measured is used for every other tube."""
    return _capture(store, experiment_id, library, sample_id, whole=True)


def _capture(store, experiment_id, library, sample_id, whole):
    from . import conditioning, evidence, measured_library, tubes
    from .spectral_screen import DEFAULT_TOLERANCES
    from .multispectral import METHOD, hc_kind
    from .processed_spectra import effective_experiment
    from .experimental_splitting import current_result, current_verdict, expected_patterns, SUPPORT_POLICY

    with store.reading():   # read only: waits for no write the analysis child holds
        # one entry per compound; the rows for what the knowns name (residual, water, grease) are not compared
        shown = {c.get("molecule_id") for c in store.list("candidate") if c.get("background") in knowns.KNOWN_ONLY}
        candidates = evidence.stereo_duplicates([c for c in store.list("candidate") if c.get("background") not in knowns.KNOWN_ONLY])
        predictions = store.list("prediction", status="completed")
        references = store.list("literature-reference")
        molecules = {m["id"]: m for m in store.list("molecule")}
        analysis = (store.list("analysis") or [{}])[-1]
        reaction = (store.list("reaction") or [{}])[-1]
        targets = [e for e in store.list("experiment") if e.get("role") == "target"
                   and (experiment_id is None or e["id"] == experiment_id)]
        own = analysis.get("sample_id")
        compared = own if sample_id is None else sample_id
        # A tube's comparison reads that tube's spectra only, so adding or changing another tube leaves it valid.
        targets = [e for e in targets if e.get("sample_id", own) == compared]
        if compared != own:
            analysis = dict(analysis, sample_id=compared)
            targets = [tubes.as_compared(e) for e in targets]
        library = (measured_library.read() if library is None else list(library)) + tubes.references(store, analysis.get("sample_id"))
        experiments, coverage, processing, duplicates = [], [], {}, {}
        for original in targets:
            e = effective_experiment(store, original)
            record = {"experiment_id": e["id"], "name": e.get("name", e["kind"]), "kind": e["kind"],
                      "status": "Pending", "reason": "", "solvent": normalize_solvent(e.get("solvent"))}
            coverage.append(record)
            if e.get("processing_id"):
                processing[e["id"]] = store.get("spectrum-processing", e["processing_id"])
            confirmed = processing.get(e["id"], {}).get("provenance", {}).get("user_options", {}).get("solvent_confirmed")
            conflict = solvent_metadata_status(e.get("solvent") or e.get("metadata", {}).get("solvent"),
                       dict(e.get("metadata", {}), name=e.get("name", "")))["status"] == "conflict"
            compatible_kind = (e["dimension"] == 1 and e["isotopes"][0] in ("1H", "13C") or
                               e["dimension"] == 2 and set(e["isotopes"]) == {"1H", "13C"} and hc_kind(e) or
                               e["dimension"] == 2 and e["isotopes"] == ["1H", "1H"] and "COSY" in str(e["kind"]).upper())
            reason = ("Different sample or preparation; annotation only." if
                      e.get("sample_relation", "same_sample") != "same_sample" or
                      e.get("sample_id", analysis.get("sample_id")) != analysis.get("sample_id") or
                      e.get("sample_state", analysis.get("sample_state")) != analysis.get("sample_state") else
                      "Confirm conflicting solvent metadata before ranking." if conflict and not confirmed else
                      e.get("eligibility_reason") or "Referencing must be established before ranking." if e.get("eligibility") != "scoring" else
                      "This experiment type is viewable but has no qualified screening method." if not compatible_kind else "")
            if reason and e["dimension"] == 1 and e["isotopes"] in (["19F"], ["31P"]) and not reason.startswith("Different sample"):
                record.update(status="Used", reason="Each fluorine of a listed compound is looked for in the range of its type."
                              if e["isotopes"] == ["19F"] else "Each phosphorus of a listed compound is looked for in the typical range "
                              "of its type, as evidence; no 31P shift is predicted.")
                continue   # read by fluorine_evidence, on the file's own scale: not among the spectra compared by predicted shift
            if reason:
                record.update(status="Excluded", reason=reason)
                continue
            fingerprint = input_hash({"data": original["data_hash"],
                                      "axes": [(a["values_hash"], a["isotope"], a.get("frequency_mhz")) for a in original["axes"]],
                                      "kind": e["kind"], "solvent": normalize_solvent(e.get("solvent")),
                                      "sample_id": e.get("sample_id"), "sample_state": e.get("sample_state")})
            keys = [fingerprint]
            native = original.get("native_parameters", {})
            # Mnova can put the same acquisition on a standalone and stacked
            # page with different processed arrays. Its acquisition receipt,
            # never the displayed filename alone, establishes that dependence.
            if (original.get("source_document_hash") and native.get("Data File Name") and native.get("Acquisition Date")):
                keys.append(input_hash({"document": original["source_document_hash"],
                    "fid": native["Data File Name"], "acquired": native["Acquisition Date"],
                    "frequency": native.get("Spectrometer Frequency"), "size": native.get("Acquired Size"),
                    "kind": e["kind"], "sample": e.get("sample_id"), "state": e.get("sample_state")}))
            duplicate = next((duplicates[key] for key in keys if key in duplicates), None)
            if duplicate:
                record.update(status="Duplicate", reason="Same acquired arrays or recorded native acquisition already included; dependent view.",
                              duplicate_of=duplicate)
                continue
            for key in keys:
                duplicates[key] = e["id"]
            experiments.append(e)
        settings = store.list("settings")
        in_tube = knowns.tube_knowns(store)
        ranks = evidence.ranks([c for c in candidates if c.get("included", True)], in_tube)   # who owns a shared signal first
        families = evidence.families([c for c in candidates if c.get("included", True)])   # a compound and its forms
        forms = sorted(c["id"] for c in candidates if c.get("included", True) and c.get("form_of"))
        formulas = evidence.formulas([c for c in candidates if c.get("included", True)])   # isomer twins: one formula
        drawn = sorted(c["id"] for c in candidates if c.get("included", True) and evidence.origin(c, in_tube) in ("medium", "scheme"))
        medium = sorted(c["id"] for c in candidates if c.get("included", True) and c.get("smiles")
                        and knowns._canonical(c["smiles"]) in set(in_tube["solvents"]))
        known = set(in_tube["standards"]) | set(in_tube["solvents"])   # compared through their measured shifts
        conditions = {e["id"]: conditioning.inputs(store, e) for e in experiments if e["dimension"] == 1}   # the medium taken away first
        mixed = conditioning.mixed_medium(store, experiments, conditions)
        sources_by_experiment = {}
        for e in experiments:   # a compound in the library is compared through its measured shifts in this solvent
            solvent = normalize_solvent(e.get("solvent") or e.get("metadata", {}).get("solvent"))
            sources_by_experiment[e["id"]] = knowns.with_measured(measured_library.with_library(
                _sources_for_experiment(candidates, predictions, references, e), candidates, molecules, solvent,
                measured_library.carried_solvent(reaction, solvent), library, measured_library.MIXED_WIDTH_PPM if mixed else None),
                candidates, solvent, known)   # and the tube's solvent and standard through their table's
        # Compatibility with existing display/report callers. Computation always
        # selects independently for every acquired channel and solvent.
        sources = {identifier: source for values in sources_by_experiment.values() for identifier, source in values.items()}
        settings = settings[-1] if settings else {}
        tolerances = dict(DEFAULT_TOLERANCES, **settings.get("screening_tolerances", {}))
        exclusions = {e["id"]: residual_solvent_exclusion(e, processing.get(e["id"])) for e in experiments if e["dimension"] == 1}
        added = {e["id"]: chemist_peaks(store, e) for e in experiments}
        added = {eid: peaks for eid, peaks in added.items() if peaks}
        focused = {e["id"]: picks for e in targets if (picks := focus(store, e)) is not None}   # 19F spectra too
        # the experiments where the chemist said Yes to looking further for each compound's signals
        wider = sorted(record["id"] for record in store.list(WIDER) if record.get("answer") and record["id"] in {e["id"] for e in experiments})
        checks, measured, patterns, verdict, verdict_patterns = {}, {}, {}, {}, {}
        for experiment in experiments:
            eid = experiment["id"]
            for identifier, source in sources_by_experiment[eid].items():
                checks.setdefault(identifier, {})[eid] = prediction_solvent_status(
                    source, experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"),
                    experiment["isotopes"][0])
            if experiment["isotopes"] != ["1H"]:
                continue
            measurement = current_result(store, eid)
            own = None if measurement else current_verdict(store, eid)   # Analyze's, for the resolved-multiplet rule only
            if measurement or own:
                (measured if measurement else verdict)[eid] = measurement or own
                for identifier, source in sources_by_experiment[eid].items():
                    # a first-order pattern comes from the structure: for Analyze's own measurement any prediction the
                    # comparison uses will do, its solvent unrecorded too (both enaminones of a 1H-only crude had none)
                    if checks[identifier][eid]["status"] == "compatible" or not measurement and checks[identifier][eid]["status"] == "unknown":
                        (patterns if measurement else verdict_patterns).setdefault(identifier, {})[eid] = expected_patterns(store, identifier, source, experiment)
    from . import fluorine_evidence
    from .fragments import METHOD as FRAGMENT_METHOD
    run = _run_for(store, compared)
    from .multispectral import SCAN_METHOD
    from .spectral_screen import METHOD as PEAK_METHOD
    from .claims import METHOD as CLAIMS_METHOD   # the claims are part of the comparison: a change of their rules makes it again
    consumed = {"method": METHOD, "claims_method": CLAIMS_METHOD, "splitting_policy": SUPPORT_POLICY, "fragment_method": FRAGMENT_METHOD,
                "scan_method": SCAN_METHOD, "peak_method": PEAK_METHOD, "fluorine": fluorine_evidence.inputs(store),
        "mixture_fit_method": joint_fit.METHOD, "pattern_method": "pattern-match-v4", "distinct_method": DISTINCT_METHOD, "seen_units": SEEN_UNITS,
        "experimental_splitting": measured, "splitting_patterns": patterns,
        "exclusion_policy": EXCLUSION_POLICY, "exclusions": exclusions, "conditioning": conditions, "mixed_medium": mixed,
        "solvent_checks": checks,
        "candidates": [{"id": c["id"], "included": c.get("included", True), "molecule_id": c.get("molecule_id")} for c in candidates],
        "sources_by_experiment": sources_by_experiment,
        "sources": list({source["id"]: {"id": source["id"], "candidate_id": identifier,
                        **_source_signature(source), "resonances": source.get("bundle", {}).get("resonances", {})}
                         for values in sources_by_experiment.values() for identifier, source in values.items()}.values()),
        "molecules": {key: {field: value.get(field) for field in ("id", "molblock", "atom_ids", "identity_key")}
                      for key, value in molecules.items() if key not in shown},   # the knowns' rows, added later, are not compared
        "experiments": experiments, "coverage": coverage, "tolerances": tolerances, "wider": wider, "wider_factor": WIDER_FACTOR,
        "ranks": ranks, "families": families, "forms": forms, "drawn": drawn, "formulas": formulas,
        **({"chemist_peaks": added} if added else {}),   # only when there are any: saved comparisons without them stay valid
        **({"focus": focused} if focused else {}),
        **({"verdict_splitting": verdict, "verdict_patterns": verdict_patterns} if verdict else {}),
        **({"lcms": input_hash(run)} if run else {})}   # the run's hash: the comparison is made again when it changes
    if not whole:
        return {"key": input_hash(consumed)}
    return {"key": input_hash(consumed), "consumed_inputs": consumed, "wider": wider, "chemist_peaks": added, "focus": focused,
            "lcms": run, "ranks": ranks,
            "families": families, "forms": forms, "drawn": drawn, "formulas": formulas,
            "medium": medium,
            "candidates": deepcopy(candidates), "sources": deepcopy(sources), "reaction": deepcopy(reaction),
            "sources_by_experiment": deepcopy(sources_by_experiment), "molecules": deepcopy(molecules),
            "experiments": deepcopy(experiments), "coverage": coverage, "tolerances": tolerances,
            "exclusions": exclusions, "conditioning": conditions, "solvent_checks": checks,
            "experimental_splitting": measured, "splitting_patterns": patterns,
            "verdict_splitting": verdict, "verdict_patterns": verdict_patterns}


def _run_for(store, sample_id) -> dict | None:
    """The LC-MS run of one timepoint as the comparison reads it (its peaks and the matching settings), or None. A
    run of another sample (``headless.run_owner`` says ``own`` False) is None: its ions are clues, never a word
    (the fractions of a work-up carried the wash's run)."""
    from .headless import run_owner, run_settings
    from .ions import polarity_setting
    from .providers import load_settings
    run = run_settings(store, sample_id, load_settings(store))
    if run is None or not run.get("lcms_peaks"):   # typed masses carry no S/N, so they can make no strong case
        return None
    owner = run_owner(store, sample_id)
    sibling = None
    if owner["own"] is False:
        sibling = _sibling(store, sample_id, owner["identity"].get("sample"))
        if sibling is None:
            return None
    return {"peaks": run.get("lcms_peaks") or [], "observed_mz": list(run.get("observed_mz") or ()), "traces": run.get("lcms_traces"),
            "tolerance": float(run.get("mz_tolerance_da", .3)), "polarity": polarity_setting(run), "sibling": sibling}


def _sibling(store, sample_id, run_sample) -> str | None:
    """The run's sample name when it is a sibling of this timepoint's NMR sample: the two names share the reaction's
    code and differ only in their last part (a fraction or work-up suffix: "-NaOHwash" against "-RP1"); else
    None. The rule: a sibling's mass may confirm a compound this sample's NMR shows by a
    signal of its own, never give one a word by itself."""
    import re

    def code(name):
        parts = [part for part in re.split(r"[-_ ]+", str(name or "").strip()) if part]
        return [part.lower() for part in parts[:-1]] if len(parts) > 2 else None
    theirs = code(run_sample)
    if not theirs:
        return None
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    folders = {str(e.get("source_name") or e.get("name") or "").split("/")[0].strip() for e in store.list("experiment")
               if e.get("sample_id", own) == sample_id and e.get("role") == "target"}
    return run_sample if tuple(theirs) in {tuple(code(folder)) for folder in folders if code(folder)} else None


# A missing NMR signal below its spectrum's floor is silent (_floors); the mass then carries the word only with a UV peak
# at its place or this many agreeing ions: two ions and no UV were the slip agents and plasticizers of the LC system
# (oleamide, stearamides) and a void-volume ion in a photoredox screen, none of them in the flask.
SILENT_IONS = 3
# ... or a parent ion with a major extracted-ion peak (a mass counts only when its ion can be extracted as a
# major peak), S/N at least lcms.SNR_PARENT, unless the compound is one of the LC system's own slip agents and
# plasticizers. The default for M 213 / M 188 in a photoredox screen. The guard is by structure,
# not mass: M 213's [M+H]+ (214.10) lies on N-butylbenzenesulfonamide's (214.09) at unit resolution. Batch background
# is not known to one analysis.
SLIP_AND_PLASTICIZERS = ("CCCCCCCCC=CCCCCCCCC(N)=O", "CCCCCCCCCCCCCCCCCC(N)=O", "CCCCCCCCCCCCCCCC(N)=O",
                         "CCCCCCCCCCCCCCCCCC(=O)NCCO", "CCCCCCCCC=CCCCCCCCCCCCC(N)=O", "CCCCOC(=O)c1ccccc1C(=O)OCCCC",
                         "CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC", "CCCCNS(=O)(=O)c1ccccc1")


ADDUCT_SHIFTS = (1.00728, 22.98922, 18.03383, 38.96316, -1.00728)   # [M+H]+, [M+Na]+, [M+NH4]+, [M+K]+, [M-H]-


def _adduct_of_other(case, identifier, masses, tolerance) -> bool:
    """Whether the parent ion of a compound's case reads as a common adduct of another listed compound's mass: then
    the ion is not this compound's own (the doubtful adduct of a photoredox screen)."""
    mz = case.get("parent_mz")
    return mz is not None and any(other != identifier and abs(mass + shift - mz) <= tolerance
                                  for other, mass in masses.items() for shift in ADDUCT_SHIFTS)


def _contaminant(smiles) -> bool:
    """Whether a listed structure is a slip agent or plasticizer of the LC system (``SLIP_AND_PLASTICIZERS``; double
    bond geometry ignored)."""
    from rdkit import Chem

    def key(text):
        mol = Chem.MolFromSmiles(text or "")
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)
    return smiles is not None and key(smiles) in {key(text) for text in SLIP_AND_PLASTICIZERS}
# LC-MS, an equal partner of the NMR verdict ("Equal partner"): a compound whose LC-MS case is strong
# (lcms.strong_case) counts that case as much as one NMR signal set. Among compounds of one mass only NMR decides.
def _lcms_partner(rows, captured, store=None):
    """Apply a strong LC-MS case to each compound's verdict, in three ways:

    - the NMR comparison leaves it "unclear" (a signal of its own seen or near) or "indistinguishable": it is found
      (``row["distinct"]["mass_partner"]``; an HSQC, 13C or COSY must have judged it: a 1H spectrum alone never gives found);
    - the NMR spectra are silent on it (no signal of its own seen, near or missing, under 5 % of the 1H fit, or not
      comparable): its word is "Seen by LC-MS" (``row["lcms_seen"]``);
    - an NMR signal of its own is missing, or 19F rules it out: Not found stays, and says its mass is seen
      (``row["lcms_overruled"]``).
    "Mass not seen" changes nothing: a compound may not ionize."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .lcms import SNR_PARENT, case_clues, combine, run_detectors, strong_case
    run = captured.get("lcms")
    if not run or not (run["peaks"] or run["observed_mz"]):
        return
    listed = [c for c in captured["candidates"] if c.get("included", True)]
    by_id = {row["candidate_id"]: row for row in rows}
    family = _twins(rows, captured)   # a compound's forms and isomer twins share its mass without being its rivals
    # the void volume, as far as one run says: twice the end of its injection zone (the unretained ions of a crude)
    void = 2 * max((peak["retention_time_min"] for peak in run["peaks"] if peak.get("zone") == "injection"), default=0.)
    smiles_of = {c["id"]: c.get("smiles") for c in listed}
    combined = combine([(c["id"], c.get("name") or c["id"], c.get("smiles")) for c in listed], {}, run["observed_mz"],
                       run["tolerance"], run["peaks"], run["polarity"],
                       detectors=run_detectors(store, run.get("traces")) if store is not None else ())   # as the LC-MS tab reads it
    masses = {}
    for candidate in listed:
        mol = Chem.MolFromSmiles(candidate.get("smiles") or "")
        if mol is not None:
            masses[candidate["id"]] = ExactMolWt(mol)
    for row in rows:
        identifier = row["candidate_id"]
        same = identifier not in masses or any(other != identifier and family.get(other, other) != family.get(identifier, identifier)
                                               and abs(mass - masses[identifier]) <= run["tolerance"]
                                               for other, mass in masses.items())
        case = strong_case(combined["tiers"].get(identifier), same)
        if case is None:
            continue
        row["lcms_case"] = case   # read by _cap_stated: a strong mass backs shifts a consultation stated
        when = f" at {case['retention_time_min']:.2f} min" if case.get("retention_time_min") is not None else ""
        if run.get("sibling"):   # another sample's run, of the same reaction: it may only confirm what this NMR shows
            when += f" in the sibling sample {run['sibling']}"
        clues = case_clues(case)
        distinct, fit = row.get("distinct"), row.get("mixture_fit") or {}
        status = (distinct or {}).get("status")
        fluorine = row.get("fluorine") or {}
        owned = any((by_id.get(other) or {}).get("distinct", {}).get("status") == "found"
                    or ((by_id.get(other) or {}).get("fluorine") or {}).get("found") for other in fluorine.get("shares_with") or [])
        if run.get("sibling") and not (status in ("unclear", "indistinguishable") and distinct.get("seen")):
            continue   # a sibling's mass confirms an own NMR signal here, nothing else
        if (fluorine.get("fitting") and not fluorine.get("found") and not owned and status not in ("found", "not_found")
                and fit.get("call") != "absent"):
            # its whole 19F set fits, shared with listed compounds, and its mass is seen: the two together
            # (a basic wash with 19F and LC-MS only: two starting materials together fitted the amide's set)
            first = fluorine["text"].split(". ")[0].rstrip(".")
            row["fluorine_and_mass"] = dict(case, sentence=f"¹⁹F and LC-MS together: {first[0].lower()}{first[1:]}, and its mass is "
                                                           f"seen{when} ({clues}); the other listed compounds those ¹⁹F signals fit "
                                                           "have another mass.")
        elif status == "indistinguishable" and not run.get("sibling"):
            # its NMR signals all sit on peaks of compounds as well or better established: the NMR adds nothing, so the
            # mass speaks alone, and says which structures it cannot be told from
            alike = ", ".join(distinct.get("shares_with_names", [])[:3]) or "the other listed compounds"
            row["lcms_seen"] = dict(case, sentence=f"Seen by LC-MS: its mass{when}, {clues}. The NMR spectra cannot show this "
                                                   f"structure apart from {alike}: its signals sit on their peaks. It is a "
                                                   "candidate structure for that mass, not an identified compound.")
        elif status in ("unclear", "indistinguishable") and (status == "indistinguishable" or distinct["seen"] or distinct["near"]):
            distinct["mass_partner"] = dict(case, was=status, sibling=run.get("sibling"))
            distinct["status"] = "found"
            distinct["shares_with"], distinct["shares_with_names"] = [], []
        elif (status == "not_found" and distinct.get("silent") and not distinct.get("fluorine")
              and (case["uv"] or case["together"] >= SILENT_IONS
                   or (case.get("snr") or 0) >= SNR_PARENT and not _contaminant(smiles_of.get(identifier))
                   and (case.get("retention_time_min") or 0) > void and not _adduct_of_other(case, identifier, masses, run["tolerance"]))):
            row["lcms_seen"] = dict(case, sentence=f"Seen by LC-MS: its mass{when}, {clues}. The NMR spectra cannot show it at the "
                                                   "most the 1H spectrum allows of it: its missing signals would stand below their "
                                                   f"spectra's floor. {distinct['floor']['sentence']}")
        elif status == "not_found" and (distinct.get("missing") or distinct.get("fluorine")):
            floor = (distinct.get("floor") or {}).get("sentence")
            row["lcms_overruled"] = dict(case, sentence=f"Its mass is seen in the LC-MS run{when} ({clues}), but an NMR signal of its "
                                                        "own is missing" + (f" ({floor[:-1].replace('This', 'the', 1)}): it is there "
                                                                            "below that amount, or not at all." if floor else "."))
        elif (status == "not_found" and not distinct.get("seen") or not distinct and fit.get("call") in ("absent", None)
              or not row.get("eligible", True)):
            row["lcms_seen"] = dict(case, sentence=f"Seen by LC-MS: its mass{when}, {clues}. The NMR spectra cannot show it at the "
                                                   "amount present: no signal of its own is seen there, and none is missing.")


RESOLVED_FEWEST = 2      # own resolved multiplets a compound needs in a sample with no HSQC, 13C or COSY spectrum
RESOLVED_RATIO = .2      # how far each multiplet's integral per hydrogen may lie from their median


def verdict_support(rows, captured) -> dict:
    """``{candidate id: matches}`` of Analyze's own multiplet measurement (``captured["verdict_splitting"]``), matched
    as ``experimental_splitting.apply_support`` matches the chemist's; kept off the rows' scores and fragments, which
    the consultation's question reads."""
    from .experimental_splitting import support_for_candidate
    found = {}
    for row in rows:
        if not row.get("eligible"):
            continue
        for experiment_id, measurement in (captured.get("verdict_splitting") or {}).items():
            patterns = (captured.get("verdict_patterns") or {}).get(row["candidate_id"], {}).get(experiment_id)
            if patterns:
                matches, _ = support_for_candidate(patterns, measurement, captured["tolerances"]["1H"],
                                                   captured.get("exclusions", {}).get(experiment_id, {}).get("windows_ppm", []))
                found.setdefault(row["candidate_id"], []).extend(matches)
    return found


def resolved_multiplets(row, rows, captured, own_measured=None) -> dict:
    """Whether a 1H spectrum alone shows the compound by multiplets of its own:
    ``{"passed", "multiplets": [{"ppm", "category", "couplings_hz", "hydrogens", "integral"}], "why"}``. A multiplet
    counts when ``experimental_splitting`` matched it to one of the compound's predicted ones (shift within the 1H
    tolerance, as many couplings, each J within the line spacing) and no other listed compound, other than its own forms,
    matched it too. It passes with ``RESOLVED_FEWEST`` such multiplets whose integrals stand in the ratio of their
    hydrogen counts (each within ``RESOLVED_RATIO`` of the median per hydrogen): styrene's vinyl dd, d and d in a DMA
    crude. ``"drawn"``: the compound is the standard, the reaction solvent or what the scheme draws or the chemist drew
    (``evidence.origin``); ``result_text`` gives those Found, every other Tentative.
    ``own_measured``: ``verdict_support``'s matches of Analyze's own measurement, counted as the chemist's are."""
    families = captured.get("families") or {}
    mine = families.get(row["candidate_id"], row["candidate_id"])

    def matches_of(other):
        return (other.get("splitting_support") or {}).get("matches", []) + (own_measured or {}).get(other["candidate_id"], [])
    taken = {}
    for other in rows:
        for match in matches_of(other):
            taken.setdefault(match["multiplet_id"], set()).add(families.get(other["candidate_id"], other["candidate_id"]))
    measured = {multiplet["id"]: multiplet for kind in ("experimental_splitting", "verdict_splitting")
                for measurement in (captured.get(kind) or {}).values() for multiplet in measurement.get("bundle", {}).get("multiplets", [])}
    own = []
    for match in matches_of(row):
        observed = measured.get(match["multiplet_id"]) or {}
        if taken.get(match["multiplet_id"], set()) <= {mine} and observed.get("integral", 0) > 0 and match.get("atom_ids"):
            own.append({"ppm": match["observed_ppm"], "category": match["category"], "couplings_hz": match["measured_couplings_hz"],
                        "hydrogens": match.get("hydrogens") or len(match["atom_ids"]), "integral": observed["integral"]})
    if len(own) < RESOLVED_FEWEST:
        return {"passed": False, "multiplets": own, "why": f"{len(own)} resolved multiplet(s) of its own"}
    per = [item["integral"] / item["hydrogens"] for item in own]
    middle = sorted(per)[len(per) // 2]
    agree = [item for item, value in zip(own, per) if abs(value - middle) <= RESOLVED_RATIO * middle]
    return {"passed": len(agree) >= RESOLVED_FEWEST, "multiplets": agree if len(agree) >= RESOLVED_FEWEST else own,
            "why": "" if len(agree) >= RESOLVED_FEWEST else "their integrals are not in the ratio of their hydrogens"}


def _twins(rows, captured) -> dict:
    """``captured["families"]`` with isomer twins joined: two listed compounds of one formula
    whose predicted HSQC / HMQC / 13C signals each lie within ``UNIQUE_UNITS`` of one of the other's in every spectrum
    are one family. Stereoisomers the predictor separates (geraniol and nerol, several ppm apart in their methyl and
    CH2 carbons) are ordinary rivals: the data decide. The spectra cannot tell them apart, so they are one row with one
    word (``_fold_families``), not two rivals that push each other to "Cannot tell apart" (the cis and trans
    diphenylcyclobutanes of a photoredox screen, both present)."""
    import numpy as np

    families = dict(captured.get("families") or {})
    formulas = captured.get("formulas") or {}
    units = {"HSQC": (.15, 1.), "HMQC": (.15, 1.), "13C": (1.,)}

    def pattern(row):
        found = {}
        for eid, match in (row.get("patterns") or {}).items():
            if match.get("kind") in units:
                found[eid] = (match["kind"], [list(s) for s, _ in match["assignments"]] + [list(s) for s in match["missing"]])
        return found

    def covers(mine, theirs):
        return all(any(np.sqrt((((np.asarray(a[:len(units[kind])], dtype=float) - np.asarray(b[:len(units[kind])], dtype=float))
                                 / np.asarray(units[kind])) ** 2).sum()) <= UNIQUE_UNITS for b in theirs[eid][1])
                   for eid, (kind, signals) in mine.items() if eid in theirs for a in signals)

    listed = [row for row in rows if row["candidate_id"] in formulas]
    patterns = {row["candidate_id"]: pattern(row) for row in listed}
    for index, row in enumerate(listed):
        for other in listed[index + 1:]:
            a, b = row["candidate_id"], other["candidate_id"]
            if formulas[a]["formula"] != formulas[b]["formula"] or families.get(a, a) == families.get(b, b):
                continue
            same = (patterns[a] and set(patterns[a]) == set(patterns[b]) and covers(patterns[a], patterns[b])
                    and covers(patterns[b], patterns[a]))
            if same:
                old, new = families.get(b, b), families.get(a, a)
                for key, value in list(families.items()):
                    if value == old:
                        families[key] = new
                families.setdefault(a, new)
                families[b] = new
                captured.setdefault("twins", set()).update((a, b))
    return families


def _fold_families(rows, captured):
    """One compound, one word. A compound and its forms (``form_of``): the compound's row takes
    the best word any of them earns, and says which form earned it. Isomer twins (``_twins``): every member takes the
    group's best word and says that the spectra cannot tell them apart. ``row["family"]`` holds that word and its
    sentence; ``result_text.result`` reads it first."""
    from . import result_text

    families = _twins(rows, captured)
    forms, twins = set(captured.get("forms") or ()), captured.get("twins") or set()
    names = {candidate["id"]: candidate.get("name") or candidate["id"] for candidate in captured["candidates"]}
    groups = {}
    for row in rows:
        if row["candidate_id"] in families:
            groups.setdefault(families[row["candidate_id"]], []).append(row)
    for members in groups.values():
        if len(members) < 2:
            continue
        said = {row["candidate_id"]: result_text.result(row, names, None) for row in members}
        best = min(members, key=lambda row: result_text.ORDER.index(said[row["candidate_id"]][0]) if said[row["candidate_id"]][0] in result_text.ORDER else 9)
        state, reason = said[best["candidate_id"]]
        for row in members:
            identifier = row["candidate_id"]
            own = said[identifier][0]
            if row is best or own in result_text.ORDER and result_text.ORDER.index(own) <= result_text.ORDER.index(state):
                continue
            if identifier in twins and best["candidate_id"] in twins:
                # one of the two is there; which, these spectra cannot tell: the other is not Found by it (an absent
                # geraniol read Found beside its present nerol on the terpene sets)
                if (result_text.ORDER.index(own) if own in result_text.ORDER else 9) > result_text.ORDER.index("apart"):
                    row["family"] = {"state": "apart", "reason": f"{names[identifier]} or {names[best['candidate_id']]}: one of them is there "
                                                                 f"({reason[0].lower()}{reason[1:].rstrip('.')}); these spectra cannot tell which."}
            elif identifier not in forms and best["candidate_id"] in forms:
                if _in_equilibrium(best["candidate_id"], identifier, captured):
                    row["family"] = {"state": state, "reason": f"Seen as its form {names[best['candidate_id']]}: {reason[0].lower()}{reason[1:]}"}
                elif state == "found":   # information only: the parent keeps its own word
                    row["family"] = {"state": own, "reason": f"{said[identifier][1].rstrip()} Present as its form "
                                                             f"{names[best['candidate_id']]} (Found)."}


def _in_equilibrium(form, parent, captured) -> bool:
    """Whether a form is the same compound in equilibrium in the tube: a boronic acid's
    boroxine and boronates (the parent holds boron), a hydrate or an anhydride (the form is whole parents plus or minus
    water). A conjugate acid, a Lewis adduct (pyridine-BF3) or an O-bound cation is a compound of its own: the parent
    keeps its own word (pyridinium Found, free pyridine absent, in nitrosation tubes)."""
    from collections import Counter

    from rdkit import Chem

    smiles = {candidate["id"]: candidate.get("smiles") for candidate in captured["candidates"]}
    mols = [Chem.MolFromSmiles(smiles.get(identifier) or "") for identifier in (form, parent)]
    if None in mols:
        return False
    if any(atom.GetSymbol() == "B" for atom in mols[1].GetAtoms()):
        return True
    counts = [Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms()) for mol in mols]
    if any(Chem.GetFormalCharge(mol) for mol in mols):
        return False
    for copies in (1, 2, 3):
        rest = Counter(counts[0])
        rest.subtract({element: copies * number for element, number in counts[1].items()})
        rest = {element: number for element, number in rest.items() if number}
        if set(rest) <= {"H", "O"} and rest.get("H", 0) == 2 * rest.get("O", 0):
            return True
    return False


def _cap_stated(rows, captured):
    """A compound found on shifts a consultation stated (no prediction fits it; ``expected_sources`` takes the reply's
    shifts, ``origin`` "consultation") is held at "unclear", Tentative, with ``distinct["stated"]``: the reply read
    those shifts off the same peak list, so their agreement is not independent evidence.
    Unless something else backs it: shifts measured in an earlier analysis, a strong LC-MS case, or a 19F set it
    alone explains."""
    for row in rows:
        distinct = row.get("distinct") or {}
        if (distinct.get("status") != "found" or distinct.get("mass_partner") or (distinct.get("fit") or {}).get("measured")
                or row.get("lcms_case") or (distinct.get("fluorine") or {}).get("status") == "found"):
            continue
        if any((sources.get(row["candidate_id"]) or {}).get("origin") == "consultation" for sources in captured["sources_by_experiment"].values()):
            distinct.update(status="unclear", stated=True)


def chemist_peaks(store, experiment, records=None) -> list[dict]:
    """Peaks the chemist added to a spectrum (kind ``picked-peak``: picked by hand, or found by searching at a shift),
    on the spectrum's current scale: ``[{"id", "positions" (ppm, and the second axis on a map), "height", "snr",
    "searched"}]``. A record that says the scale it was picked on (``peak["reference_ppm"]``, the referencing offsets
    then) is moved with any later re-referencing; one that does not is taken as on the current scale. ``records``:
    the picks to read (``Session.peaks``, which holds those still being written), else the store's."""
    from .processed_spectra import current_processing

    processing = current_processing(store, experiment["id"]) or {}
    now = [float(processing.get("alignment_ppm") or 0.), float(processing.get("carbon_alignment_ppm") or 0.)]
    found = []
    for record in store.list("picked-peak", experiment_id=experiment["id"]) if records is None else records:
        peak = record["peak"]
        values = [peak.get("ppm")] + ([peak.get("ppm2")] if experiment.get("dimension") == 2 else [])
        if any(not isinstance(value, (int, float)) for value in values):
            continue
        then = peak.get("reference_ppm") or now
        found.append({"id": record["id"], "positions": [value - old + new for value, old, new in zip(values, then, now)],
                      "height": peak.get("height"), "snr": peak.get("snr"), "searched": bool(peak.get("searched"))})
    return found


PEAKS_CLEARED = "peaks-cleared"   # id: a spectrum whose app-picked peaks the chemist cleared ("Clear all peaks")
PICK_REACH_PPM = .008   # a multiplet or signal holds a pick this far outside its range (a scan's default peak separation)


def focus(store, experiment) -> list[dict] | None:
    """The chemist's peaks (``chemist_peaks``) of a spectrum whose app peaks the chemist cleared: every analysis reads
    those there and none of the app's. None for a spectrum not cleared."""
    if not store.list(PEAKS_CLEARED, id=experiment["id"]):
        return None
    return chemist_peaks(store, experiment)


def holding_picks(rows, picks) -> list[dict]:
    """The rows (multiplets, 19F signals: each with ``range_ppm``) that hold one of the chemist's ``picks`` (``focus``):
    those whose range holds a pick, else the one nearest it within ``PICK_REACH_PPM`` of its range."""
    def apart(row, ppm):
        return max(min(row["range_ppm"]) - ppm, ppm - max(row["range_ppm"]), 0.)
    kept = set()
    for pick in picks:
        ppm = pick["positions"][0]
        inside = [place for place, row in enumerate(rows) if apart(row, ppm) == 0.]
        near = min(range(len(rows)), key=lambda place: apart(rows[place], ppm), default=None)
        kept.update(inside or ([near] if near is not None and apart(rows[near], ppm) <= PICK_REACH_PPM else []))
    return [row for place, row in enumerate(rows) if place in kept]


def keep_picks(scan, picks) -> None:
    """Make a scan's peaks the chemist's ``picks`` alone (``focus``): each pick joins (``_add_chemist_peaks``), then an
    app peak goes unless a pick fell on it. The medium's lines (``subtracted``: the NMR solvent, water, the standard,
    which conditioning takes away before peaks are picked) stay, so those compounds are still recognized."""
    _add_chemist_peaks(scan, picks)
    scan["peaks"] = [peak for peak in scan["peaks"] if peak.get("by_chemist") or peak.get("subtracted")]


def _add_chemist_peaks(scan, added):
    """Put the chemist's peaks among a scan's peaks: one within the scan's peak separation of a picked peak is that
    peak (marked as the chemist's too); the others join the list. They are exempt from the noise threshold: the
    chemist looked at them."""
    one = scan.get("dimension") != 2
    reach = scan.get("parameters", {}).get("peak_separation_ppm", .008) if one else None
    for item in added:
        if one:
            same = next((peak for peak in scan["peaks"] if abs(peak["ppm"] - item["positions"][0]) <= reach), None)
            if same:
                same["by_chemist"] = item["id"]
                continue
            height = max(float(item["height"] or 0.), scan["prominence_threshold"])
            scan["peaks"].append({"id": "chemist-" + item["id"], "source_index": None, "ppm": item["positions"][0], "intensity": height,
                                  "baseline_corrected_intensity": height, "prominence": height, "prominence_snr": item["snr"],
                                  "by_chemist": item["id"], "searched": item["searched"]})
        else:
            scan["peaks"].append({"id": "chemist-" + item["id"], "positions": list(item["positions"]), "intensity": item["height"] or 0.,
                                  "magnitude": item["height"] or 0., "by_chemist": item["id"], "searched": item["searched"]})
    if one:
        scan["peaks"].sort(key=lambda peak: peak["ppm"])


IMPORTED_SCREEN = "imported-screen"   # id: a timepoint's inputs' key where the experiment was imported (``sharing``)


def covered(store, sample_id, captured=None) -> bool:
    """Whether the timepoint's saved comparison covers what it reads now (``captured``: its ``capture_screen_inputs``,
    read here when not given): made from the present inputs, or from them less the rows ``list_background`` listed
    after it (the knowns' residual, water, grease, TMS). Those are the analysis's own output, not an edit: on a 2D crude
    the analysis left its own comparison stale, so every Analysis and Quick analysis ran it again. A compound, spectrum,
    peak or setting changed since still makes it uncovered. The comparison itself and its ``stale`` mark are unchanged."""
    from .common_impurities import BACKGROUND_SOURCE
    from .headless import LAST_SCREEN
    captured = captured or capture_screen_inputs(store, sample_id=sample_id)
    if current_screen(store, captured["key"]):
        return True
    last = (store.list(LAST_SCREEN, id=sample_id) or [None])[-1]
    screen = store.last("spectral-screen", id=last["screen_id"]) if last else None
    if not screen or not screen.get("consumed_inputs"):
        return False
    compared = {candidate["id"] for candidate in screen["consumed_inputs"].get("candidates") or []}
    later = {candidate["id"] for candidate in store.list("candidate")
             if candidate["id"] not in compared and str(candidate.get("source") or "").startswith(BACKGROUND_SOURCE)}
    if not later:
        return False
    consumed = dict(captured["consumed_inputs"])
    consumed["candidates"] = [candidate for candidate in consumed.get("candidates") or [] if candidate["id"] not in later]
    for name in ("families", "formulas", "ranks"):
        if isinstance(consumed.get(name), dict):
            consumed[name] = {key: value for key, value in consumed[name].items() if key not in later}
    if isinstance(consumed.get("molecules"), dict):
        held = {candidate.get("molecule_id") for candidate in consumed["candidates"]}
        consumed["molecules"] = {key: value for key, value in consumed["molecules"].items() if key in held}
    return input_hash(consumed) == screen.get("input_hash")


def current_screen(store, key):
    """The comparison made from the inputs whose key is ``key``, or None. In an experiment imported from an exported
    file, the comparison that was current when it was exported: the export takes the exporting computer's paths out of
    the records, so the inputs' key changed though nothing the comparison reads did (``sharing.import_experiment``
    keeps, under the key the inputs have after the import, which comparison that was)."""
    saved = store.last("spectral-screen", input_hash=key)
    if saved is None:
        pointer = store.last(IMPORTED_SCREEN, id=key)
        saved = store.last("spectral-screen", id=pointer["screen_id"]) if pointer else None
    return saved


def saved_screen(store, sample_id=None, key=None):
    """The saved comparison of one timepoint's spectra (default: the analysis's own), or None before analysis.

    The one whose inputs are the present ones (``key``: ``capture_screen_inputs(...)["key"]``, computed when not
    given) comes with ``stale`` False. When a compound or a spectrum changed since, the timepoint's last comparison
    comes with ``stale`` True, so what the window shows and what the amounts measure stay the same until the next
    analysis. An experiment analyzed before the workbench records no last comparison: the newest saved one that read
    this timepoint's spectra and no other is taken.
    """
    from .headless import LAST_SCREEN
    own = store.list("analysis")[-1]["sample_id"]
    sample_id = sample_id or own
    if key is None:
        key = screen_key(store, sample_id=sample_id)
    saved = current_screen(store, key)
    if saved:
        return dict(saved, stale=False)
    for last in store.list(LAST_SCREEN, id=sample_id):
        earlier = store.last("spectral-screen", id=last["screen_id"])
        if earlier:
            return dict(earlier, stale=True)
    held = {record["id"] for record in store.list("experiment")
            if record.get("role") == "target" and record.get("sample_id", own) == sample_id}
    earlier = next((screen for screen in store.newest("spectral-screen")
                    if screen.get("scans") and all(scan.get("experiment_id") in held for scan in screen["scans"])), None)
    return dict(earlier, stale=True) if earlier else None


def _molecule(record):
    from rdkit import Chem
    mol = Chem.MolFromMolBlock((record or {}).get("molblock") or "", removeHs=False)
    return mol, (record or {}).get("atom_ids") or []


PARITY_UNIT = .2   # a DEPTQ line's class (1: CH or CH3, 0: CH2 or C) counted in this unit: the wrong class is 5 units away, beyond any reach


def is_deptq(experiment) -> bool:
    """Whether a 1D 13C experiment is a DEPTQ: every carbon shows, CH and CH3 with one sign, CH2 and C with the other.
    (DEPT-135, DEPT-90 and APT are not used: a missing or one-sign class would read as missing carbons.)"""
    programs = " ".join(str((experiment.get(key) or {}).get("pulse_program", "")) for key in ("acquisition", "processing"))
    return str(experiment.get("kind", "")).upper() == "DEPT" and "deptq" in programs.lower()


def _both_signs(up, down):
    """One scan of a spectrum with lines of both signs (a DEPTQ) from the scans of it and of its negative: each peak
    with its ``sign``, the negative ones with their own ids; the threshold is the higher of the two."""
    for peak in up["peaks"]:
        peak["sign"] = 1
    for peak in down["peaks"]:
        peak.update(sign=-1, id=peak["id"] + "-negative", intensity=-peak["intensity"])
    return dict(up, peaks=sorted(up["peaks"] + down["peaks"], key=lambda peak: peak["ppm"]),
                excluded_peaks=up["excluded_peaks"] + down["excluded_peaks"], signed=True,
                prominence_threshold=max(up["prominence_threshold"], down["prominence_threshold"]))


def _carbon_peaks(captured, scans):
    """Detected peaks of the sample's proton-decoupled 13C spectrum (or, without one, its DEPTQ), without the solvent's
    own signals.

    Returns (peaks for joint_fit.fit_mixture, the experiment, a test of whether a shift can be checked);
    (None, None, None) when the sample has no such spectrum. For a DEPTQ the peaks also hold ``"class"``: 1 for a
    line of the sign CH and CH3 have, 0 for CH2 and C, read from the solvent's line (a carbon without hydrogen, so
    of the C sign); None when no solvent line shows the sign, and then position alone is compared.
    """
    ones = [e for e in captured["experiments"] if e["dimension"] == 1 and e["isotopes"] == ["13C"]]
    experiment = next((e for e in ones if str(e.get("kind", "")).upper() == "13C"), None) or next((e for e in ones if is_deptq(e)), None)
    scan = next((s for s in scans if experiment and s.get("experiment_id") == experiment["id"]), None)
    if not scan or not scan["peaks"]:
        return None, None, None
    solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
    windows = [(ppm - SOLVENT_13C_HALF_WIDTH_PPM, ppm + SOLVENT_13C_HALF_WIDTH_PPM) for ppm in SOLVENT_13C.get(solvent, ())]
    low, high = sorted(scan["range_ppm"])

    def checkable(ppm):
        return low <= ppm <= high and not any(start <= ppm <= stop for start, stop in windows)

    peaks = [peak for peak in scan["peaks"] if checkable(peak["ppm"])]
    found = {"ppm": [peak["ppm"] for peak in peaks], "height": [peak["prominence"] for peak in peaks],
             "threshold": scan["prominence_threshold"]}
    if is_deptq(experiment):
        lines = [peak for peak in scan["peaks"] if not checkable(peak["ppm"]) and low <= peak["ppm"] <= high and peak.get("sign")]
        quaternary = max(lines, key=lambda peak: peak["prominence"])["sign"] if lines else None
        found["class"] = None if quaternary is None else [int(peak.get("sign", quaternary) != quaternary) for peak in peaks]
    return found, experiment, checkable


def pattern_spectra(captured, scans):
    """The sample's spectra that are compared by pattern: (order, experiment, kind, detected peaks, units) each.

    Kinds are HSQC or HMQC, 13C, COSY and HMBC; the peaks of an HSQC leave out the residual-solvent cross-peak.
    """
    from .multispectral import PATTERN_UNITS, hc_kind

    by_scan = {scan.get("experiment_id"): scan for scan in scans}
    spectra = []
    for experiment in captured["experiments"]:
        artifacts = set(by_scan.get(experiment["id"], {}).get("artifacts") or ())   # map_artifacts: weak copies of a far stronger peak
        peaks = ([peak["positions"] for peak in by_scan.get(experiment["id"], {}).get("peaks", []) if peak.get("id") not in artifacts]
                 if experiment["dimension"] == 2 else [])
        if peaks and hc_kind(experiment) in ("HSQC", "HMQC"):
            solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
            residual = [(RESIDUAL_1H[solvent], RESIDUAL_13C[solvent])] if solvent in RESIDUAL_13C else []
            peaks = [peak for peak in peaks if not any(abs(peak[0] - h) <= 0.06 and abs(peak[1] - c) <= 1.0 for h, c in residual)]
            spectra.append((0, experiment, hc_kind(experiment), peaks, (PATTERN_UNITS["1H"], PATTERN_UNITS["13C"])))
        elif peaks and hc_kind(experiment) == "HMBC":
            spectra.append((3, experiment, "HMBC", peaks, (PATTERN_UNITS["1H"], PATTERN_UNITS["13C"])))
        elif peaks and experiment["isotopes"] == ["1H", "1H"]:
            spectra.append((2, experiment, "COSY", peaks, (PATTERN_UNITS["1H"], PATTERN_UNITS["1H"])))
    carbon, experiment, _ = _carbon_peaks(captured, scans)
    if carbon and carbon.get("class") is not None:   # a DEPTQ whose sign is known: a CH2 signal cannot take a CH line
        spectra.append((1, experiment, "13C", [[ppm, line] for ppm, line in zip(carbon["ppm"], carbon["class"])],
                        (PATTERN_UNITS["13C"], PARITY_UNIT)))
    elif carbon:
        spectra.append((1, experiment, "13C", [[ppm] for ppm in carbon["ppm"]], (PATTERN_UNITS["13C"],)))
    return sorted(spectra, key=lambda item: item[0])


def predicted_signals(kind, record, source, parity=False):
    """A compound's predicted signals in a spectrum of this kind, from its molecule record and prediction source.

    ``parity``: for a DEPTQ, each 13C signal also gets its class (1: CH or CH3, 0: CH2); carbons predicted together
    take the class most of them have, CH and CH3 on a tie (a DEPTQ then shows a line of that class there)."""
    from .multispectral import cosy_signals, hc_signals, hmbc_carbon_signals

    if kind == "13C":
        mol, atom_ids = _molecule(record)
        hydrogens = {} if mol is None else {
            atom_id: atom.GetTotalNumHs(includeNeighbors=True) for atom, atom_id in zip(mol.GetAtoms(), atom_ids)
            if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs(includeNeighbors=True)
            and not any(neighbour.GetAtomicNum() == 5 for neighbour in atom.GetNeighbors())}
        signals = [signal for signal in joint_fit.carbon_signals(
            source.get("bundle", {}).get("resonances", {}).get("13C", []), set(hydrogens)) if signal["required"]]
        if not parity:
            return [[signal["ppm"]] for signal in signals]
        odd = [[hydrogens[atom] % 2 for atom in signal["atom_ids"] if atom in hydrogens] for signal in signals]
        return [[signal["ppm"], int(2 * sum(classes) >= len(classes))] for signal, classes in zip(signals, odd)]
    return (cosy_signals if kind == "COSY" else hmbc_carbon_signals if kind == "HMBC" else hc_signals)(record, source)


def hmbc_takes(record, source):
    """Every position at which an HMBC can show this compound: its cross-peaks to carbons with and without hydrogens."""
    from .multispectral import expected_hc
    return [pair["positions"] for bonds in ("HMBC", "HSQC") for pair in expected_hc(record, source, bonds)[0]]


def _best_isomers(captured, spectra, by_id) -> dict:
    """``{candidate id: {"index", "smiles", "isomers"}}`` for the listed compounds whose stereo is not drawn
    and was predicted as each stereoisomer (``adapters.combined.stereo_envelope``): the isomer whose predicted
    patterns sit closest to the peaks over the HSQC, 13C and COSY (the summed ``pattern_match`` score), which the
    comparison then judges with its own shifts and uncertainties. An envelope's widened width had let one compound
    take a cross-peak of another (a cinnamyl amide, E or Z, on styrene's vinyl COSY peak). The choice stays internal:
    on 13C an enaminone trans by its 12.5 Hz J fit its Z drawing better, so no result line names it."""
    from .multispectral import pattern_match

    found = {}
    for candidate in captured["candidates"]:
        if not candidate.get("included", True) or not by_id.get(candidate["id"], {}).get("eligible"):
            continue
        record = captured["molecules"].get(candidate.get("molecule_id"))
        totals = None
        for _, experiment, kind, peaks, units in spectra:
            source = captured["sources_by_experiment"][experiment["id"]].get(candidate["id"])
            envelope = ((source or {}).get("bundle") or {}).get("stereo_envelope") or {}
            if kind == "HMBC" or not envelope.get("results"):
                continue
            scores = []
            for result in envelope["results"]:
                match = pattern_match(predicted_signals(kind, record, dict(source, bundle=result),
                                                        parity=kind == "13C" and len(units) == 2), peaks, units)
                scores.append(match["score"] * match["total"] if match else 0.)
            totals = scores if totals is None else [a + b for a, b in zip(totals, scores)]
            isomers = envelope["isomers"]
        if totals:
            index = min(range(len(totals)), key=lambda i: (totals[i], i))
            found[candidate["id"]] = {"index": index, "smiles": isomers[index], "isomers": list(isomers)}
    return found


def _absent_solvents(captured, scans) -> dict:
    """``{candidate id: knowns._solvent_state}`` of the scheme's reaction solvents that the sample's HSQC or 13C shows
    absent (an evaporated crude): they take no peak and read not found, with that sentence and the HSQC's floor."""
    from . import knowns

    candidates = {candidate["id"]: candidate for candidate in captured["candidates"]}
    keys = {identifier: knowns._canonical(candidates[identifier].get("smiles")) for identifier in captured.get("medium") or ()
            if identifier in candidates}
    if not keys:
        return {}
    solvent = next((normalize_solvent(e.get("solvent")) for e in captured["experiments"] if e["dimension"] == 1 and e.get("solvent")), "")
    states = knowns.solvent_states(captured["experiments"], {scan.get("experiment_id"): scan for scan in scans}, solvent, set(keys.values()))
    return {identifier: states[key] for identifier, key in keys.items() if (states.get(key) or {}).get("state") == "absent"}


def _pattern_ranking(captured, scans, rows, aside=(), absent=None):
    """Match each candidate's predicted pattern to the sample's HSQC, 13C and COSY spectra, and rank by the first of them.

    These spectra spread signals over far more room than a 1H spectrum does, so position alone
    orders candidates well there. Each candidate keeps its match to every such spectrum
    (``patterns``) for the overlay; the first in the order HSQC, 13C, COSY replaces the screening
    score's rank, and candidates without usable predictions for it keep their place after the ranked ones.
    The compounds in ``aside`` (ruled out by the ¹⁹F spectrum) take no part in the found / not-found judgement; the
    reaction solvents in ``absent`` (``_absent_solvents``) take no peak and are not found.
    """
    from .multispectral import PATTERN_METHOD, pattern_match

    spectra = pattern_spectra(captured, scans)
    by_id = {row["candidate_id"]: row for row in rows}
    chosen = _best_isomers(captured, spectra, by_id)
    ranking, widths = None, {}
    for _, experiment, kind, peaks, units in spectra:
        sources = captured["sources_by_experiment"][experiment["id"]]
        matched = []
        for candidate in captured["candidates"]:
            source, row = sources.get(candidate["id"]), by_id.get(candidate["id"], {})
            record = captured["molecules"].get(candidate.get("molecule_id"))
            if not candidate.get("included", True) or not source or not row.get("eligible"):
                continue
            if candidate["id"] in chosen:   # its stereo is not drawn: compared as the stereoisomer that fits best
                index = chosen[candidate["id"]]["index"]
                source = dict(source, bundle=source["bundle"]["stereo_envelope"]["results"][index])
            signals = predicted_signals(kind, record, source, parity=kind == "13C" and len(units) == 2)
            match = pattern_match(signals, peaks, units)
            own = _signal_widths(kind, source, signals)
            if experiment["id"] in captured.get("wider", ()):   # the chemist said Yes: look further for every predicted signal
                own = {signal: value if signal == MEASURED or signal in own.get(MEASURED, ()) else tuple(WIDER_FACTOR * width for width in value)
                       for signal, value in own.items()}
            widths.setdefault(candidate["id"], {})[experiment["id"]] = own
            if source.get("library_entry"):   # which earlier analysis its shifts were measured in, for the result line
                row["library"] = source["library_entry"]
            bundle = sources[candidate["id"]].get("bundle") or {}
            if (bundle.get("combined_prediction") or {}).get("primary_provider") == "nmrshiftdb2":
                row["fallback_only"] = True   # reference environments alone, no model: a missing peak says nothing
            if candidate["id"] in chosen:
                row["stereo_isomers"] = chosen[candidate["id"]]
            if not match:
                continue
            match.update(kind=kind, experiment_id=experiment["id"])
            row.setdefault("patterns", {})[experiment["id"]] = match
            matched.append((row, match))
            if kind == "COSY":   # the Support score does not read a COSY, so say here that it was used
                for entry in row.get("spectrum_coverage", []):
                    if entry["experiment_id"] == experiment["id"]:
                        entry.update(status="Used", reason="Compared by cross-peak pattern.")
        if matched and ranking is None and kind != "HMBC":   # absent HMBC peaks say nothing, so an HMBC never ranks
            for row, match in matched:
                row.update(pattern=match, comparison_group="pattern:" + experiment["id"], comparison_group_size=len(matched),
                           screening_rank=1 + sum(other["score"] < match["score"] - 1e-12 for _, other in matched))
            ranking = {"method": PATTERN_METHOD, "kind": kind, "experiment_id": experiment["id"],
                       "experiment_name": experiment.get("name"), "peaks": len(peaks), "candidates": len(matched)}
    charged, also_takes = ions_and_hmbc_positions(captured, spectra)
    # An ion with measured shifts needs no wider reach: the reach makes up for a prediction that is about 2 ppm off.
    charged -= {identifier for identifier, found in widths.items() if any(MEASURED in own for own in found.values())}
    _judge_all(rows, spectra, {candidate["id"]: candidate.get("name", "") for candidate in captured["candidates"]},
               charged, also_takes, widths, aside, ranks=captured.get("ranks"), families=_twins(rows, captured), forms=captured.get("forms") or (),
               scans={scan.get("experiment_id"): scan for scan in scans}, absent=absent)
    return ranking


def _judge_all(rows, spectra, names, charged=(), also_takes=None, widths=None, aside=(), ranks=None, families=None, scans=None, forms=(),
               absent=None):
    """``_judge`` over the pattern spectra (``pattern_spectra``'s tuples), with the HSQC's rule-outs standing against a
    DEPTQ (``_hsqc_rule_outs``) and the absent reaction solvents (``_absent_solvents``) never accepted and not found."""
    judged = {experiment["id"]: {"kind": kind, "units": units, "peaks": peaks, "shifts": 1 if kind == "13C" else len(units),
                                 "scan": (scans or {}).get(experiment["id"])}
              for _, experiment, kind, peaks, units in spectra}
    absent = absent or {}
    held = _hsqc_rule_outs(rows, spectra, judged, names, charged, also_takes, widths, aside, ranks, families, forms)
    _judge(rows, judged, names, charged, also_takes, widths, aside, never=set(held) | set(absent), ranks=ranks, families=families, forms=forms)
    for row in rows:
        if row["candidate_id"] in held:
            row["distinct"] = held[row["candidate_id"]]
        if row["candidate_id"] in absent:
            state = absent[row["candidate_id"]]
            row["distinct"] = {"method": DISTINCT_METHOD, "status": "not_found", "seen": [], "near": [], "missing": state["missing"],
                               "shares_with": [], "shares_with_names": [], "assigned": [], "solvent_check": state["sentence"]}


def _hsqc_rule_outs(rows, spectra, judged, names, charged, also_takes, widths, aside, ranks=None, families=None, forms=()):
    """The compounds the HSQC (or HMQC) rules out when a DEPTQ is compared too: ``{id: their verdict without the
    DEPTQ}``. They stay "not found" whatever the DEPTQ shows and take no peak (the HSQC rule-out
    stands); otherwise the rule is unchanged: they stay every other compound's rival, as a compound found not to be
    there always does, and the DEPTQ counts for and against every other compound. On the Swertia M18 fraction the
    DEPTQ's carbon lines near two such compounds' carbons had made them unclear. Empty without both."""
    deptq = {experiment["id"] for _, experiment, kind, _, _ in spectra if kind == "13C" and is_deptq(experiment)}
    if not deptq or not any(kind in ("HSQC", "HMQC") for _, _, kind, _, _ in spectra):
        return {}
    alone = [{"candidate_id": row["candidate_id"], "patterns": row.get("patterns")} for row in rows]
    _judge(alone, {eid: spectrum for eid, spectrum in judged.items() if eid not in deptq}, names, charged, also_takes, widths, aside,
           ranks=ranks, families=families, forms=forms)
    return {row["candidate_id"]: dict(row["distinct"], hsqc_rule_out=True) for row in alone
            if (row.get("distinct") or {}).get("status") == "not_found"}


def ions_and_hmbc_positions(captured, spectra):
    """What `_judge` needs of the listed compounds besides their patterns: which are ions, and where an HMBC shows each."""
    from rdkit import Chem

    charged, also_takes = set(), {}
    for candidate in captured["candidates"]:
        record = captured["molecules"].get(candidate.get("molecule_id"))
        mol, _ = _molecule(record)
        if mol is not None and Chem.GetFormalCharge(mol):
            charged.add(candidate["id"])
        for _, experiment, kind, _, _ in spectra:   # an HMBC also shows a found compound's cross-peaks to carbons that bear hydrogens
            source = captured["sources_by_experiment"][experiment["id"]].get(candidate["id"])
            if kind == "HMBC" and source:
                also_takes.setdefault(candidate["id"], {})[experiment["id"]] = hmbc_takes(record, source)
    return charged, also_takes


DISTINCT_METHOD = "joint-claim-v9"   # v9: ridge widths and giant-peak tails are silent; flagged map artifacts are not peaks
GIANT_TIMES = 300.    # a picked H-C peak this many times the map's picking floor is a giant (a medium's methyl: 560-810x)
TAIL_H_PPM = .05      # its F1 tail hides a cross-peak within this of its 1H shift ...
TAIL_C_PPM = 6.       # ... and within this of its 13C shift (an NMe2 at 40.7 beside DMA's 38.0 / 35.1)
CARBON_SAME_PPM = .05   # an HSQC signal and a 13C line of one prediction are the same carbon when their shifts agree this well
UNIQUE_UNITS = 2.     # two predicted signals closer than this many nominal prediction errors cannot be told apart
SEEN_UNITS = 1.5      # a predicted signal is seen when a peak nobody has taken lies this close to it
REACH_UNITS = 3.      # a found compound takes its peaks up to this far; an ion's signals are looked for this far
ACCEPT_SHARE = .75    # share of a compound's HSQC, 13C and COSY signals that must be seen for it to count as found
OPEN_SHARE = .5       # below this share of its remaining signals within reach, a compound is ruled out
OWN_SEEN = 2          # this many seen signals that no other listed compound predicts also count as found
ION_SEEN_UNITS = REACH_UNITS  # an ion's signal counts as seen this far out when the ion is accepted: its carbons are predicted about 2 ppm low
POSITIVE_ONLY = ("HMBC", "COSY")   # a cross-peak missing from these says nothing: they can show a compound, never rule one out
LIBRARY_SHARE = .5    # a compound measured before is there when at least this share of its measured HSQC and 13C signals are seen
LIBRARY_FEWEST = 2    # and at least this many of them: one coincident peak is not a compound
MEASURED = "measured"  # key of a compound's widths under which its measured signals are listed


WIDER = "wider-tolerance"   # the chemist's answer, per experiment (id = experiment id), to looking further for each signal
WIDER_FACTOR = 1.5          # how much further: each predicted signal's width (measured shifts excepted) and a 1D spectrum's tolerance times this
OFFSET_FEWEST = 6           # signals of found compounds needed before their common offset is believed
OFFSET_FLOOR = {"1H": .03, "13C": .3}   # smaller offsets are within what referencing to the solvent signal leaves
OFFSET_SAME_SIGN = .75      # share of those signals off in the same direction
OFFSET_SURE = 3.            # the median offset must be this many of its standard errors from zero
OFFSET_REACH = {"1H": .25, "13C": 2.5}   # how far a found compounds' pattern is slid over an HSQC or 13C spectrum
OFFSET_GAIN = .25           # share of that pattern's signals that must land on a peak at the offset and not at none


def _slid(signals, peaks, units, reach):
    """The offset (per axis, ppm) at which most of ``signals`` land within half a unit of a peak, searched over
    ``reach`` ppm each way in tenth-unit steps and then taken as the median displacement of the signals landed there:
    (offset, signals landed there, signals landed at no offset)."""
    import itertools

    import numpy as np

    signals, peaks, units = (np.asarray(value, dtype=float) for value in (signals, peaks, units))
    grids = [np.arange(-span, span + unit / 20, unit / 10) for span, unit in zip(reach, units)]

    def landed(offset):
        apart = ((signals[:, None, :] + offset - peaks[None, :, :]) / units) ** 2
        return int((apart.sum(axis=2).min(axis=1) <= .25).sum())

    scored = [(landed(np.asarray(offset)), -float(np.sum((np.asarray(offset) / units) ** 2)), offset)
              for offset in itertools.product(*grids)]
    best = max(scored)
    # the count is flat over about half a unit: the landed signals' own displacements say where in it the offset lies
    offset = np.asarray(best[2], dtype=float)
    for _ in range(5):   # re-centred each time, so the window does not cut off the far side of the displacements
        apart = (((signals[:, None, :] + offset - peaks[None, :, :]) / units) ** 2).sum(axis=2)
        near = apart.argmin(axis=1)
        hit = apart[np.arange(len(signals)), near] <= .25
        offset = np.median(peaks[near[hit]] - signals[hit], axis=0)
    return [float(value) for value in offset], best[0], landed(np.zeros(len(units)))


def common_offsets(screen) -> dict:
    """The offset every signal of the found compounds shares, per spectrum: ``{experiment id: {"ppm": [per axis],
    "signals": count, "nuclei": [per axis], "landed": [at no offset, at the offset]}}`` for spectra where it is believed.

    An HSQC or 13C spectrum: the found compounds' predicted pattern is slid over the spectrum's peaks (``_slid``,
    ``OFFSET_REACH``), and the offset where most of its signals land on a peak is taken when it lands
    ``OFFSET_GAIN`` more of them than no offset does (at least 3). Matched pairs alone mislead there: in a crowded map
    each predicted signal takes its nearest peak, which pulls the estimate toward zero (a made-up move of
    +0.08 / +0.8 ppm read as +0.03 / +0.72). A 1D 1H spectrum: the median of the found compounds' (and of those the
    1H fit calls present) matched peak minus prediction, believed beyond ``OFFSET_SURE`` standard errors with
    ``OFFSET_SAME_SIGN`` of them on one side; in a crowded 1H spectrum this reads about zero and moves nothing.
    Either way at least ``OFFSET_FEWEST`` signals, and only an axis moved beyond ``OFFSET_FLOOR``. Causes seen: a scale
    the spectrometer left unreferenced (raw JEOL 13C about 1.3 ppm low), and a large amount of another solvent, which
    moves every signal and the residual solvent line with them; the note names neither.
    """
    import numpy as np

    from .multispectral import PATTERN_UNITS

    patterns, pairs = {}, {}
    for row in (screen or {}).get("results", []):
        found = (row.get("distinct") or {}).get("status") == "found"
        if found:
            for eid, match in (row.get("patterns") or {}).items():
                if match.get("kind") in ("HSQC", "HMQC", "13C"):
                    shifts = 1 if match["kind"] == "13C" else 2
                    patterns.setdefault((eid, match["kind"]), []).extend(
                        [list(signal)[:shifts] for signal, _ in match["assignments"]] + [list(signal)[:shifts] for signal in match["missing"]])
        if not found and (row.get("mixture_fit") or {}).get("call") != "present":   # with a 1H spectrum alone nothing is found
            continue
        for match in row.get("matches", []):
            if match.get("isotope") == "1H" and match.get("independent_support") and match.get("predicted_ppm") is not None:
                pairs.setdefault(match["experiment_id"], []).append(match["delta_ppm"])
    scans = {scan.get("experiment_id"): scan for scan in (screen or {}).get("scans", [])}
    found = {}
    for (eid, kind), signals in patterns.items():
        peaks = [peak["positions"] if "positions" in peak else [peak["ppm"]] for peak in scans.get(eid, {}).get("peaks", [])]
        if len(signals) < OFFSET_FEWEST or not peaks:
            continue
        nuclei = ("13C",) if kind == "13C" else ("1H", "13C")
        offset, best, still = _slid(signals, peaks, [PATTERN_UNITS[n] for n in nuclei], [OFFSET_REACH[n] for n in nuclei])
        offset = [value if abs(value) >= OFFSET_FLOOR[n] else 0. for value, n in zip(offset, nuclei)]
        if any(offset) and best - still >= max(3, OFFSET_GAIN * len(signals)):
            found[eid] = {"ppm": offset, "signals": len(signals), "nuclei": list(nuclei), "landed": [still, best]}
    for eid, values in pairs.items():
        values = np.asarray(values, dtype=float)
        if len(values) < OFFSET_FEWEST or eid in found:
            continue
        median, spread = float(np.median(values)), float(1.4826 * np.median(np.abs(values - np.median(values))))
        if (abs(median) >= max(OFFSET_FLOOR["1H"], OFFSET_SURE * 1.2533 * spread / np.sqrt(len(values)))
                and max((values > 0).mean(), (values < 0).mean()) >= OFFSET_SAME_SIGN):
            found[eid] = {"ppm": [median], "signals": len(values), "nuclei": ["1H"]}
    return found


def re_reference(store, screen, knowns_only=False) -> list[str]:
    """Move the scale of each spectrum back by the offset its known compounds show, and say so: one sentence per
    spectrum moved, empty when none is. The caller compares again.

    The offset comes first from compounds known to be in the tube, read against their measured shifts
    (``knowns.shifts``: the internal standard, then the reaction solvent; reference on the
    standard); where none is seen, from the found compounds' signals sharing one offset from their predictions
    (``common_offsets``). A spectrum is moved once: one the app moved before keeps its scale. The chemist's own
    reference peak takes the move off (``processed_spectra.choose_solvent_peak``).

    ``knowns_only``: the knowns' moves alone, on a ``screen`` that holds only the spectra's scans (``screen_scans``,
    before any prediction: the headless chain's data-first stage); a refused move is left for the comparison to
    say, as it says it today."""
    from .processed_spectra import current_processing, shift_reference, tube_offsets

    said = []
    anchored = knowns.shifts(store, screen)
    common = {} if knowns_only else common_offsets(screen)
    offsets = {**{eid: offset for eid, offset in common.items() if eid not in anchored},
               **{eid: dict(move, ppm=[-value for value in move["ppm"]]) for eid, move in anchored.items()}}
    for eid, offset in offsets.items():
        processing = current_processing(store, eid) or {}
        if processing.get("provenance", {}).get("user_options", {}).get("solvent_shift"):
            continue
        experiment = store.get("experiment", eid)
        if offset.get("refused"):
            if not knowns_only:
                said.append(f"{experiment.get('name') or experiment['kind']}: {offset['refused']}")
            continue
        if "anchor" not in offset and experiment.get("dimension") == 2 and "1H" in tube_offsets(store, experiment):
            # the tube's 1D 1H spectrum, referenced on its own solvent line, sets the tube's 1H scale (one lock): a slide of
            # predicted patterns, which carries the predictions' own bias (a diazonium and a pyridinium in one tube moved an
            # HSQC +0.07 ppm off its solvent reference, against -0.02 for its 1D), does not move a map's 1H axis
            offset = dict(offset, ppm=[0. if nucleus == "1H" else value for value, nucleus in zip(offset["ppm"], offset["nuclei"])])
        moves = ", ".join(f"{-value:+.2f} ppm ({'¹H' if nucleus == '1H' else '¹³C'})"
                          for value, nucleus in zip(offset["ppm"], offset["nuclei"]) if value)
        if not moves:
            continue
        reason = (f"The spectrum's chemical-shift scale was re-referenced by {moves} on {offset['anchor']}, known to be in the "
                  "tube, at its measured shifts." if "anchor" in offset else
                  f"The spectrum's chemical-shift scale appears offset: the {offset['signals']} signals of the compounds found "
                  f"lay off their predicted places by one amount, so it was re-referenced by {moves}.")
        shift_reference(store, eid, [-value for value in offset["ppm"]], reason)
        said.append(f"{experiment.get('name') or experiment['kind']}: {reason}")
    return said


def tolerance_question(store, screen) -> dict | None:
    """The question to put to the chemist after a spectrum was re-referenced (``re_reference``) and compounds are
    still neither found nor ruled out: ``{"experiment_ids", "text"}``, None when there is nothing to ask or it was
    answered. A solvent moves signals unevenly, so some lie further from their predicted places than the usual
    distance; looking further finds them but also lets absent compounds find stray peaks, so it is the chemist's call
    ("widen error only after asking chemist")."""
    from .processed_spectra import current_processing

    moved = [eid for eid in {scan.get("experiment_id") for scan in (screen or {}).get("scans", [])} if eid
             and (current_processing(store, eid) or {}).get("provenance", {}).get("user_options", {}).get("solvent_shift")]
    asked = {record["id"] for record in store.list(WIDER)}
    moved = sorted(eid for eid in moved if eid not in asked)
    near = sum(1 for row in screen.get("results", []) if (row.get("distinct") or {}).get("status") == "unclear") if moved else 0
    if not moved or not near:
        return None
    return {"experiment_ids": moved,
            "text": (f"This tube's chemical-shift scale was re-referenced, and {near} compound{'s are' if near > 1 else ' is'} still "
                     f"neither found nor ruled out. Look for each compound's signals {WIDER_FACTOR:g} times further from where they "
                     "are predicted? That can find signals moved unevenly (by a co-solvent or the concentration, for example), "
                     "but also lets compounds that are not there match stray peaks.")}


def answer_tolerance(store, experiment_ids, yes: bool, question: str) -> None:
    """Keep the chemist's answer with each experiment; the next comparison uses it (it is part of the screen's key)."""
    from .models import timestamp

    with store.transaction():
        for eid in experiment_ids:
            store.put(WIDER, {"id": eid, "answer": bool(yes), "question": question, "answered_at": timestamp()})


def _signal_widths(kind, source, signals):
    """The error width of each predicted signal: the model's own uncertainty for its atoms, never below the nominal error.

    CSP5 states an uncertainty per atom, and it is larger where the model is less sure: 1.2 to 1.7 ppm for the ring
    carbons of pyridinium against the nominal 1.0 ppm. Each coordinate of a signal takes the uncertainty of the
    predicted atom nearest to it in shift. A source without uncertainties (a published reference) keeps the nominal
    widths. A shift measured for the compound in an earlier analysis (``measured_library``) keeps its own, smaller
    width: it is looked for where it was seen. Returns ``{signal as a tuple: widths}``; when some signals have every
    shift measured, the set of them is under the key ``MEASURED``, which is how ``_judge`` knows them.
    """
    from .multispectral import PATTERN_UNITS

    nuclei = {"13C": ("13C",), "COSY": ("1H", "1H")}.get(kind, ("1H", "13C"))
    resonances = (source or {}).get("bundle", {}).get("resonances", {})
    stated = {nucleus: [(row["shift_ppm"], row["uncertainty_ppm"], bool(row.get("measured"))) for row in resonances.get(nucleus, [])
                        if isinstance(row.get("shift_ppm"), (int, float)) and isinstance(row.get("uncertainty_ppm"), (int, float))]
              for nucleus in set(nuclei)}
    widths, measured = {}, set()
    for signal in signals:
        width, known = [], []
        for value, nucleus in zip(signal, nuclei):
            nearest = min(stated[nucleus], key=lambda item: abs(item[0] - value), default=None)
            width.append(PATTERN_UNITS[nucleus] if not nearest else nearest[1] if nearest[2] else max(PATTERN_UNITS[nucleus], nearest[1]))
            known.append(bool(nearest and nearest[2]))
        width += [PARITY_UNIT] * (len(signal) - len(nuclei))   # a DEPTQ signal's class
        widths[tuple(float(value) for value in signal)] = tuple(width)
        if all(known):
            measured.add(tuple(float(value) for value in signal))
    if measured:
        widths[MEASURED] = measured
    return widths


def _judge(rows, spectra, names, charged=(), also_takes=None, widths=None, aside=(), never=(), ranks=None, families=None, forms=()):
    """Say for each compound whether the spectra show it, judging the compounds together (``row["distinct"]``).

    Judged one at a time, a compound "finds" any peak near one of its signals: on real mixtures the peaks of a
    present compound whose prediction was a few errors off were credited to absent look-alikes, and a listed
    compound that was not there kept a present one from having a signal of its own. So the compounds are taken
    best fit first. One with at least ``ACCEPT_SHARE`` of its HSQC and 13C signals seen (a free peak within
    ``SEEN_UNITS``; within ``ION_SEEN_UNITS`` for an ion) is accepted, and its peaks within ``REACH_UNITS`` are taken off every spectrum, with the HMBC
    peaks its hydrogens can give (``also_takes``). The rest are judged on what is left:

    - "found": accepted, and for every other compound still in play it has a seen signal that compound lacks;
      or ``OWN_SEEN`` signals that no other listed compound predicts are seen (one such peak can be a coincidence:
      that is how absent compounds were called found); or its remaining signals are all in the HMBC or COSY and one
      that no other listed compound predicts is seen.
    - "indistinguishable": every signal it could still show is also predicted for ``shares_with``.
    - "unclear": at least ``OPEN_SHARE`` of its remaining HSQC and 13C signals have a free peak within reach
      (``SEEN_UNITS``; ``REACH_UNITS`` for an ion, whose predictions are often 2 to 3 errors off), or a signal no
      other listed compound predicts is seen in any spectrum: neither counted as found nor ruled out.
    - "not_found": neither.
    A cross-peak missing from an HMBC or a COSY never counts against a compound (``POSITIVE_ONLY``): on real tubes
    present compounds often show none of their predicted COSY cross-peaks.

    How far a peak is from a predicted signal is counted in that signal's own error width (``widths``, from
    ``_signal_widths``: the model's stated uncertainty, never below the nominal error), so a signal the model is
    less sure of is looked for further away. Whether two predictions coincide is still counted in nominal errors.

    A compound in the library (its signals whose shifts were measured in an earlier analysis, listed in ``widths``) is judged
    before the others, on those signals alone: it is accepted when at least ``LIBRARY_SHARE`` of them, and at least
    ``LIBRARY_FEWEST``, have a free peak within ``SEEN_UNITS`` of the small width of a measured shift. On real tubes
    a measured cross-peak of an absent compound found a peak by chance in 4 to 9% of cases, a predicted one in 23 to
    42%, while a present compound's were seen about nine times in ten either way;
    so known compounds are taken off the map first and with little risk. One that falls short is never counted as
    found on two stray peaks of its own: where its signals are is known. A measured signal, once seen, is the
    compound's own: a second compound that is only predicted to lie there, within the error of its prediction, does
    not make the two indistinguishable. The second compound still cannot claim that peak.

    ``row["distinct"]["assigned"]`` lists the peak given to each seen signal, which is what the library stores.

    ``spectra`` maps experiment id to ``{"kind", "units", "peaks"}``; ``charged`` holds the ids of ions;
    ``widths`` maps compound id and experiment id to ``{signal: widths}`` (nominal where absent), with the compound's
    measured signals under ``MEASURED`` (``_signal_widths``); the compounds in ``aside`` are left out altogether: they
    take no peak and are nobody's rival (``_fluorine``). The compounds in ``never`` are never accepted, so they take no
    peak, but stay every other compound's rival (``_hsqc_rule_outs``).

    ``ranks`` (``evidence.ranks``: medium and standard 0, scheme 1, rules 2, consultation 3) give a shared signal one
    owner ("one measured signal, one owner"): the better-established of two ready
    compounds is accepted first; a signal counts as a compound's own when no listed compound as well or better
    established predicts it (a proposal's look-alike signal no longer makes a scheme compound's signal shared); only
    compounds as well or better established are an accepted compound's rivals, and a less established one that shares
    every signal of it is its alternative (``alternative_of``). "unclear" needs a signal of its own seen, or one within
    reach in an HSQC, HMQC or 13C spectrum: peaks that only better-established compounds' signals explain make a
    compound "indistinguishable" from them, and a cross-peak merely near in an HMBC or COSY, where a missing one says
    nothing, carries nothing either. Without ``ranks`` every compound ranks alike. ``families`` (``evidence.families``)
    make a compound and its other forms one: each ranks as the family's best, and a form is never another form's or
    the parent's owner, rival or look-alike.
    """
    import numpy as np
    from .multispectral import pattern_match

    listed = [row for row in rows if row.get("patterns") and row["candidate_id"] not in aside]
    signals = {row["candidate_id"]: {eid: [list(s) for s, _ in match["assignments"]] + [list(s) for s in match["missing"]]
                                     for eid, match in row["patterns"].items() if eid in spectra} for row in listed}
    left = {eid: [list(peak) for peak in spectrum["peaks"]] for eid, spectrum in spectra.items()}
    deciding = {eid for eid, spectrum in spectra.items() if spectrum["kind"] not in POSITIVE_ONLY}

    def apart(eid, a, b):
        return float(np.sqrt((((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) / np.asarray(spectra[eid]["units"], dtype=float)) ** 2).sum()))

    def matched(eid, wanted, identifier):
        """[(signal, peak, distance)] for the signals that get a free peak, each peak used once; distances in each signal's own width."""
        own = (widths or {}).get(identifier, {}).get(eid, {})
        scale = [own.get(tuple(signal), spectra[eid]["units"]) for signal in wanted]
        match = pattern_match(wanted, left[eid], scale) if wanted else None
        return [] if not match else [
            (signal, peak, float(np.sqrt((((np.asarray(signal, dtype=float) - np.asarray(peak, dtype=float))
                                           / np.asarray(own.get(tuple(signal), spectra[eid]["units"]), dtype=float)) ** 2).sum())))
            for signal, peak in match["assignments"]]

    # every compound's signals per spectrum in units of that spectrum's errors, once: the candidate pool judges hundreds
    # of structures, and asking signal by signal who predicts it was most of an analysis's time
    scaled, stacked = {}, {}
    for eid in spectra:
        units = np.asarray(spectra[eid]["units"], dtype=float)
        owners, rows_of = [], []
        for identifier in signals:
            wanted = signals[identifier].get(eid) or []
            if wanted:
                scaled[(identifier, eid)] = np.asarray(wanted, dtype=float).reshape(len(wanted), -1) / units
                owners += [identifier] * len(wanted)
                rows_of.append(scaled[(identifier, eid)])
        stacked[eid] = (np.vstack(rows_of) if rows_of else np.empty((0, len(units))), np.asarray(owners, dtype=object))

    def predicts(identifier, eid, signal):
        mine = scaled.get((identifier, eid))
        if mine is None:
            return False
        here = np.asarray(signal, dtype=float) / np.asarray(spectra[eid]["units"], dtype=float)
        return bool((((mine - here) ** 2).sum(axis=1) <= UNIQUE_UNITS ** 2).any())

    def predicted_by(eid, signal):
        """Every compound with a signal within ``UNIQUE_UNITS`` of this one, in one step."""
        everyone, owners = stacked[eid]
        here = np.asarray(signal, dtype=float) / np.asarray(spectra[eid]["units"], dtype=float)
        return set(owners[((everyone - here) ** 2).sum(axis=1) <= UNIQUE_UNITS ** 2]) if len(everyone) else set()

    def holds(other, eid, peak):
        """Whether ``other`` predicts a signal within ``REACH_UNITS`` of this peak (it would take it)."""
        mine = scaled.get((other, eid))
        if mine is None:
            return False
        here = np.asarray(peak, dtype=float) / np.asarray(spectra[eid]["units"], dtype=float)
        return bool((((mine - here) ** 2).sum(axis=1) <= REACH_UNITS ** 2).any())

    def is_measured(identifier, eid, signal):
        return tuple(float(value) for value in signal) in (widths or {}).get(identifier, {}).get(eid, {}).get(MEASURED, ())

    def shared(identifier, other, eid, signal):
        """Whether ``other`` could explain this seen signal of ``identifier`` as well: it has a signal there, and that
        signal is measured too when this one is."""
        return any(apart(eid, signal, rival) <= UNIQUE_UNITS and (not is_measured(identifier, eid, signal) or is_measured(other, eid, rival))
                   for rival in signals[other].get(eid, []))

    def item(eid, signal):   # a DEPTQ signal's class is left out: what is kept and shown are shifts
        return {"kind": spectra[eid]["kind"], "position": list(signal)[:spectra[eid].get("shifts", len(signal))]}

    def at(eid, peak):
        return list(peak)[:spectra[eid].get("shifts", len(peak))]

    accepted, seen_by, fit, given, by_library = [], {}, {}, {}, set()
    waiting = set(signals)
    family = {identifier: (families or {}).get(identifier, identifier) for identifier in signals}
    best = {}
    for identifier in signals:
        best[family[identifier]] = min(best.get(family[identifier], 9), (ranks or {}).get(identifier, 0))
    rank = {identifier: best[family[identifier]] for identifier in signals}

    # in a tie of origin, a by-form of a drawn compound is the weaker (acetanilide's O-bound
    # cation, now predicted, had made a present N-nitroso amide "Cannot tell apart")
    weaker = {identifier: int(identifier in forms) for identifier in signals}

    def as_good(other, identifier):   # ``other`` is as well or better established than ``identifier``, and not its form
        return family[other] != family[identifier] and (rank[other] < rank[identifier] or rank[other] == rank[identifier]
                                                         and weaker[other] <= weaker[identifier])

    def hsqc_carbons(identifier):
        """Carbon shifts of the compound's HSQC (HMQC) signals that have a free peak: their 1D 13C lines may be missing
        (one absent 13C line, the least sensitive spectrum, overruled the HSQC)."""
        return [signal[1] for eid in signals[identifier] if spectra[eid]["kind"] in ("HSQC", "HMQC")
                for signal, _, distance in matched(eid, signals[identifier][eid], identifier) if distance <= SEEN_UNITS]

    giants = {eid: [peak["positions"] for peak in ((spectrum.get("scan") or {}).get("peaks") or [])
                    if peak.get("magnitude") and ((spectrum.get("scan") or {}).get("parameters") or {}).get("floor")
                    and abs(peak["magnitude"]) >= GIANT_TIMES * spectrum["scan"]["parameters"]["floor"]]
              for eid, spectrum in spectra.items() if spectrum["kind"] in ("HSQC", "HMQC")}

    def quiet(eid, signal, carbons, identifier=None):
        """Whether a missing signal here says nothing: a 13C line of a carbon the HSQC shows; an H-C cross-peak outside
        the map's window, on the 1H stretch a dominant line's ridge hides within its own 1H width
        (``multispectral.in_window``, ``parameters["ridges"]``), or on the F1 tail of a giant peak at its 1H
        shift (``GIANT_TIMES``: dimethylaniline's NMe2 beside DMA's)."""
        if spectra[eid]["kind"] == "13C":   # or inside a stretch the medium's lines hide (conditioning's hidden regions)
            hidden = (spectra[eid].get("scan") or {}).get("hidden_regions") or []
            return (any(abs(float(signal[0]) - carbon) <= CARBON_SAME_PPM for carbon in carbons)
                    or any(min(region[0], region[1]) <= float(signal[0]) <= max(region[0], region[1]) for region in hidden))
        scan = spectra[eid].get("scan")
        if not scan or spectra[eid]["kind"] not in ("HSQC", "HMQC") or not scan.get("ranges_ppm"):
            return False
        from .multispectral import in_window
        h, c = float(signal[0]), float(signal[1])
        width = ((widths or {}).get(identifier, {}).get(eid, {}).get(tuple(signal)) or spectra[eid]["units"])[0]
        return (not in_window(scan, h, c)
                or any(min(ridge["band_ppm"]) - width <= h <= max(ridge["band_ppm"]) + width
                       for ridge in (scan.get("parameters") or {}).get("ridges", []) if ridge.get("band_ppm"))
                or any(abs(h - giant[0]) <= TAIL_H_PPM and 0 < abs(c - giant[1]) <= TAIL_C_PPM for giant in giants.get(eid, ())))

    def accept(best, counts):
        """Give ``best`` the peaks of its seen signals, take its peaks off every spectrum and move it to the accepted."""
        fit[best] = counts
        seen_by[best] = []
        for eid in signals[best]:
            pairs = matched(eid, signals[best][eid], best)
            close = [(signal, peak) for signal, peak, distance in pairs if distance <= (ION_SEEN_UNITS if best in charged else SEEN_UNITS)]
            seen_by[best] += [(eid, signal) for signal, _ in close]
            given.setdefault(best, []).extend({**item(eid, signal), "experiment_id": eid, "peak": at(eid, peak)} for signal, peak in close)
            taken = [peak for _, peak, distance in pairs if distance <= REACH_UNITS]
            taken += [peak for peak in left[eid] if any(apart(eid, peak, position) <= SEEN_UNITS
                                                        for position in (also_takes or {}).get(best, {}).get(eid, []))]
            left[eid] = [peak for peak in left[eid] if peak not in taken]
        accepted.append(best)
        waiting.discard(best)

    known ={identifier: {eid: [signal for signal in signals[identifier][eid] if is_measured(identifier, eid, signal)]
                          for eid in signals[identifier] if eid in deciding} for identifier in signals}
    while True:   # compounds measured before, the most completely seen first
        ready = {}
        for identifier in waiting - set(never):
            total = sum(len(wanted) for wanted in known[identifier].values())
            close = sum(distance <= SEEN_UNITS for eid, wanted in known[identifier].items() for _, _, distance in matched(eid, wanted, identifier))
            if close >= LIBRARY_FEWEST and close >= LIBRARY_SHARE * total:
                ready[identifier] = (close, total)
        if not ready:
            break
        best = min(ready, key=lambda identifier: (rank[identifier], identifier in forms, -ready[identifier][0] / ready[identifier][1], identifier))
        by_library.add(best)
        accept(best, ready[best])
    while waiting:
        fits = {}
        for identifier in waiting:
            limit = ION_SEEN_UNITS if identifier in charged else SEEN_UNITS
            carbons, pairs, total = hsqc_carbons(identifier), [], 0
            for eid in signals[identifier]:
                if eid not in deciding:
                    continue
                mine = signals[identifier][eid]
                got = matched(eid, mine, identifier)
                close_by = {tuple(signal) for signal, _, distance in got if distance <= limit}
                total += sum(tuple(signal) in close_by or not quiet(eid, signal, carbons, identifier) for signal in mine)
                pairs += [(eid, pair) for pair in got if pair[2] <= limit or not quiet(eid, pair[0], carbons, identifier)]
            if total:
                close = sum(distance <= limit for _, (_, _, distance) in pairs)
                cost = (sum(min(distance, 3.) ** 2 for _, (_, _, distance) in pairs) + 9. * (total - len(pairs))) / total
                fits[identifier] = (close, total, cost)
        ready = [identifier for identifier, (close, total, _) in fits.items() if close / total >= ACCEPT_SHARE and identifier not in never]
        if not ready:
            break
        # within a family the compound itself before its forms: a boroxine accepted first took the boronic acid's para CH
        best = min(ready, key=lambda identifier: (rank[identifier], identifier in forms, fits[identifier][2], identifier))
        accept(best, fits[best][:2])

    result = {}
    for identifier in waiting:
        covering = sorted({other for other in accepted for eid in signals[identifier] for signal in signals[identifier][eid]
                           if family[other] != family[identifier] and predicts(other, eid, signal)})
        seen, near, missing, within, free_deciding, own_seen, own_within, explained_by = [], [], [], 0, 0, 0, 0, set()
        own_lines = within_lines = 0   # own signals seen, or within reach, only as a 1D 13C line
        own_positive = 0   # own signals seen only in a spectrum where a missing peak says nothing (COSY, HMBC)
        reach = REACH_UNITS if identifier in charged else SEEN_UNITS
        carbons = hsqc_carbons(identifier)
        for eid in signals[identifier]:
            free = [signal for signal in signals[identifier][eid] if not any(predicts(other, eid, signal) for other in accepted)]
            pairs = {tuple(signal): (peak, distance) for signal, peak, distance in matched(eid, free, identifier)}
            for signal in free:
                peak, distance = pairs.get(tuple(signal), (None, None))
                if (distance is None or distance > reach) and quiet(eid, signal, carbons, identifier):
                    continue   # the HSQC shows this carbon; its 1D line is below the 13C spectrum's reach
                owners = {other for other in predicted_by(eid, signal) if other != identifier and as_good(other, identifier)}
                if peak is not None and distance > SEEN_UNITS:   # merely near: a peak an accepted compound predicts is its
                    owners |= {other for other in accepted if family[other] != family[identifier] and holds(other, eid, peak)}
                own = not owners
                if eid in deciding:
                    free_deciding += 1
                    within += distance is not None and distance <= reach
                    own_within += own and distance is not None and distance <= reach
                    within_lines += own and distance is not None and distance <= reach and spectra[eid]["kind"] == "13C"
                    if distance is not None and distance <= reach:
                        explained_by |= owners
                if distance is not None and distance <= SEEN_UNITS and (eid in deciding or own):
                    seen.append(item(eid, signal))
                    given.setdefault(identifier, []).append({**item(eid, signal), "experiment_id": eid, "peak": at(eid, peak)})
                    own_seen += own
                    own_lines += own and spectra[eid]["kind"] == "13C"
                    own_positive += own and eid not in deciding
                elif distance is not None and distance <= REACH_UNITS:
                    near.append(item(eid, signal))
                elif eid in deciding:
                    missing.append(item(eid, signal))
        stored = sum(len(wanted) for wanted in known[identifier].values()) >= LIBRARY_FEWEST   # it had its turn above
        basis = None
        if own_seen >= OWN_SEEN and not stored:
            status = "found"
        elif free_deciding:
            # one 1D 13C line, a single shift in a crowded crude, is not a signal of its own: a 2D one or two lines are
            # a COSY or HMBC cross-peak of its own gives Tentative only when its deciding signals are not mostly missing
            # (a bis-amide, all six 13C lines missing, was Tentative on one COSY peak)
            share = within / free_deciding
            # which evidence makes it unclear, for the word scale (Likely is one kind of evidence of
            # its own, Possibly a fit whose signals are only near or shared)
            basis = ("own 2D" if own_seen - own_lines - own_positive else "own 13C lines" if own_lines >= OWN_SEEN else
                     "COSY or HMBC" if own_positive and share >= OPEN_SHARE else
                     "near" if (own_within - within_lines or within_lines >= OWN_SEEN) and share >= OPEN_SHARE else None)
            status = "unclear" if basis else "indistinguishable" if explained_by and share >= OPEN_SHARE else "not_found"
            if status == "indistinguishable":   # its peaks are those of compounds as well or better established
                covering = sorted(set(covering) | explained_by)
        elif any(entry["kind"] in POSITIVE_ONLY for entry in seen):
            status = "found"
        else:   # its free signals are all HMBC or COSY cross-peaks: one merely near says nothing
            status = "indistinguishable"
        result[identifier] = {"status": status, "seen": seen, "near": near, "missing": missing, "shares_with": covering if status == "indistinguishable" else [],
                              **({"basis": basis} if status == "unclear" else {})}
    in_play = [identifier for identifier in waiting if result[identifier]["status"] != "not_found" and identifier not in never]
    for identifier in accepted:
        alike = [other for other in in_play if family[other] != family[identifier]
                 and not any(not shared(identifier, other, eid, signal) for eid, signal in seen_by[identifier])]
        rivals = sorted(other for other in alike if as_good(other, identifier))
        for other in alike:   # a less established compound that shares every signal of it is its alternative
            if other not in rivals and result[other]["status"] == "indistinguishable":
                result[other].setdefault("alternative_of", identifier)
        # the fewest seen signals that between them tell it from every compound as well established still in play
        own, untold = [], {other for other in in_play if as_good(other, identifier)}
        while untold:
            tells = [{other for other in untold if not shared(identifier, other, eid, signal)} for eid, signal in seen_by[identifier]]
            most = max(range(len(tells)), key=lambda index: (len(tells[index]), -index), default=None)
            if most is None or not tells[most]:
                break
            own.append(item(*seen_by[identifier][most]))
            untold -= tells[most]
        result[identifier] = {"status": "indistinguishable" if rivals else "found", "shares_with": rivals, "near": [], "missing": [],
                              "seen": own or [item(eid, signal) for eid, signal in seen_by[identifier][:3]],
                              "fit": {"seen": fit[identifier][0], "signals": fit[identifier][1], **({"measured": True} if identifier in by_library else {})}}
        better = [other for other in rivals if rank[other] < rank[identifier]]
        if better:   # a better-established compound shares every signal it was accepted on: its alternative
            result[identifier]["alternative_of"] = min(better, key=lambda other: (rank[other], other))
        for other in rivals:
            if result[other]["status"] == "indistinguishable" and identifier not in result[other]["shares_with"]:
                result[other]["shares_with"] = sorted(result[other]["shares_with"] + [identifier])
    for identifier in waiting:   # one better-established compound in play predicts every signal of it that has a peak: its alternative
        peaked = [(eid, signal) for eid in signals[identifier] for signal, _, distance in matched(eid, signals[identifier][eid], identifier)
                  if distance <= REACH_UNITS] + [(eid, signal) for eid in signals[identifier] for signal in signals[identifier][eid]
                                                  if any(predicts(other, eid, signal) for other in accepted)]   # taken: they had a peak
        better = [other for other in result[identifier]["shares_with"] if rank[other] < rank[identifier]
                  and (other in accepted or result[other]["status"] != "not_found")
                  and all(predicts(other, eid, signal) for eid, signal in peaked)]
        if result[identifier]["status"] == "indistinguishable" and better and peaked and "alternative_of" not in result[identifier]:
            result[identifier]["alternative_of"] = min(better, key=lambda other: (rank[other], other))
        if result[identifier]["status"] == "indistinguishable" and any(rank[other] < rank[identifier] for other in result[identifier]["shares_with"]):
            result[identifier]["outranked"] = True   # its shared signals are a better-established compound's: not integrated for it
    for row in listed:
        verdict = result[row["candidate_id"]]
        # a seen signal names the peak it was given, so a sentence quotes what was observed, not what was predicted
        peaks = {(entry["kind"], tuple(entry["position"])): entry["peak"] for entry in given.get(row["candidate_id"], [])}
        verdict["seen"] = [dict(entry, peak=peaks[(entry["kind"], tuple(entry["position"]))])
                           if (entry["kind"], tuple(entry["position"])) in peaks else entry for entry in verdict["seen"]]
        row["distinct"] = {"method": DISTINCT_METHOD, **verdict, "assigned": given.get(row["candidate_id"], []),
                           "shares_with_names": sorted(names.get(identifier) or identifier for identifier in verdict["shares_with"])}


def _fragments(captured, scans):
    """Fragments the sample's spectra establish, and which listed compounds hold them (``fragments.observe``, ``explain``).

    A compound is checked with its prediction for the HSQC or HMQC, else for the 1H spectrum, else any.
    """
    from .fragments import explain, observe
    from .multispectral import hc_kind

    multiplets = [row for record in captured.get("experimental_splitting", {}).values()
                  for row in record.get("bundle", {}).get("multiplets", [])]
    hc = next((e for e in captured["experiments"] if e["dimension"] == 2 and hc_kind(e) in ("HSQC", "HMQC")), None)
    solvent = normalize_solvent((hc or {}).get("solvent") or (hc or {}).get("metadata", {}).get("solvent"))
    observed = observe(scans, multiplets, (RESIDUAL_1H[solvent], RESIDUAL_13C[solvent]) if solvent in RESIDUAL_13C else None)
    preference = sorted(captured["experiments"], key=lambda e: (e is not hc, e["isotopes"] != ["1H"]))
    sources = {}
    for experiment in preference:
        for identifier, source in captured["sources_by_experiment"].get(experiment["id"], {}).items():
            sources.setdefault(identifier, source)
    return {**observed, **explain(observed, captured["candidates"], sources, captured["molecules"])}


def pattern_position(kind, position):
    """A pattern position as text: 1H to 0.01 ppm, 13C to 0.1 ppm."""
    carbon = [True] if kind == "13C" else [False, kind != "COSY"]
    return " / ".join(f"{value:.1f}" if is_carbon else f"{value:.2f}" for value, is_carbon in zip(position, carbon))


def pattern_text(row):
    """(short label, full sentence) for a screening row's pattern match; empty strings when there is none."""
    pattern = row.get("pattern")
    if not pattern:
        return "", ""
    kind = pattern["kind"]
    name, what = ("¹³C", "protonated carbons") if kind == "13C" else (kind, "cross-peaks")
    errors = [value for value in pattern["mean_error_ppm"] if value is not None]
    short = f"{name} {pattern['matched']}/{pattern['total']} found"   # short enough for one line of the compound list
    full = (f"Rank {row.get('screening_rank')} of {row.get('comparison_group_size')} by {name} pattern: "
            f"{pattern['matched']} of {pattern['total']} predicted {what} have their own peak nearby")
    if errors:
        if kind == "13C":
            off, away = f"{errors[0]:.1f} ppm", f"{errors[0]:.1f} ppm"
        elif kind == "COSY":
            off = away = f"{sum(errors) / len(errors):.2f} ppm"
        else:
            off, away = f"{errors[0]:.2f} / {errors[1]:.1f} ppm", f"{errors[0]:.2f} ppm (¹H) and {errors[1]:.1f} ppm (¹³C)"
        short += f" · {off} off"
        full += f", on average {away} away"
    full += "."
    if pattern["missing"]:
        full += " None near " + ", ".join(pattern_position(kind, position) for position in pattern["missing"][:4]) + " ppm."
    distinct = row.get("distinct")
    if distinct:
        def places(items):
            return ", ".join(f"{item['kind']} {pattern_position(item['kind'], item['position'])}" for item in items[:3]) + " ppm"
        others = ", ".join(distinct["shares_with_names"][:3]) + (" and others" if len(distinct["shares_with_names"]) > 3 else "")
        if distinct["status"] == "found":
            fit = distinct.get("fit")
            full += ((f" Counted as found: {fit['seen']} of its {fit['signals']} signals measured in an earlier analysis have a peak at their place"
                      if fit and fit.get("measured") else
                      f" Counted as found: {fit['seen']} of its {fit['signals']} predicted signals have a peak of their own close by"
                      if fit else " Counted as found: a signal no other listed compound predicts is seen")
                     + f" ({places(distinct['seen'])}).")
        elif distinct["status"] == "unclear":
            short += " · own signal unclear"
            full += (f" Peaks lie near signals that would show it ({places(distinct['near'] or distinct['seen'])}), but too few of them "
                     "or not close enough, so it is neither counted as found nor ruled out.")
        elif distinct["status"] == "not_found":
            short += " · own signal missing"
            full += (f" The signals that would show it ({places(distinct['missing'])}) have no peak left once the compounds found "
                     "are accounted for, so it is not counted as found.")
        else:
            short += " · not distinct"
            full += f" Every signal it predicts is also predicted for {others}, so these spectra cannot tell them apart."
    return short, full


def fit_inputs(store, captured, experiment, scans=(), aside=()) -> dict | None:
    """What the 1H fit of one spectrum takes: ``{"components", "spectrum", "carbon", "carbon_experiment",
    "families"}``, None when no candidate has usable proton shifts. Every included candidate is fitted from its
    predicted (or kept measured) shifts, except those in ``aside``; the spectrum is integrated after the medium's
    fitted lines are taken away."""
    carbon, carbon_experiment, checkable = _carbon_peaks(captured, scans)
    carbon_sources = captured["sources_by_experiment"][carbon_experiment["id"]] if carbon else {}
    eid = experiment["id"]
    windows = captured.get("exclusions", {}).get(eid, {}).get("windows_ppm", [])
    sources = captured["sources_by_experiment"][eid]
    components = []
    for candidate in captured["candidates"]:
        if not candidate.get("included", True) or candidate["id"] in aside:
            continue
        mol, atom_ids = _molecule(captured["molecules"].get(candidate.get("molecule_id")))
        carbons = []
        if carbon and mol is not None:
            required = {atom_id for atom, atom_id in zip(mol.GetAtoms(), atom_ids)
                        if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs(includeNeighbors=True)
                        and not any(neighbour.GetAtomicNum() == 5 for neighbour in atom.GetNeighbors())}
            carbons = joint_fit.carbon_signals((carbon_sources.get(candidate["id"]) or {}).get("bundle", {})
                                               .get("resonances", {}).get("13C", []), required)
            for signal in carbons:   # a carbon under the solvent's signal or outside the spectrum cannot be checked
                signal["required"] = signal["required"] and checkable(signal["ppm"])
        source = sources.get(candidate["id"]) or {}
        labile = [] if mol is None else [atom_id for atom, atom_id in zip(mol.GetAtoms(), atom_ids)
                                         if atom.GetAtomicNum() in (7, 8, 16)]
        groups = joint_fit.proton_groups(source.get("bundle", {}).get("resonances", {}).get("1H", []), labile_parents=labile)
        if groups:
            components.append({"id": candidate["id"], "groups": groups, "carbons": carbons})
    if not components:
        return None
    axis, data = store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"])
    # the medium's fitted lines taken away first (conditioning), as before picking: in a CH3CN tube acetic acid's predicted
    # methyl took the solvent line's area, 99 % of the fit, and every other compound fell under the cutoff as "absent"
    from . import conditioning
    given = captured.get("conditioning", {}).get(eid) or conditioning.inputs(store, experiment)
    data = conditioning.condition_spectrum(store, axis, data, experiment, given)["residual"]
    spectrum = joint_fit.integrate_spectrum(axis, data, excluded_windows=windows)
    fitted = {component["id"] for component in components}
    grouped = {}   # a compound and its forms (``form_of``) are one compound for the call
    for identifier, family in (captured.get("families") or {}).items():
        if identifier in fitted:
            grouped.setdefault(family, set()).add(identifier)
    families = [members for members in grouped.values() if len(members) > 1]
    return {"components": components, "spectrum": spectrum, "carbon": carbon, "carbon_experiment": carbon_experiment, "families": families}


def _mixture_fit(store, captured, experiment, rows, scans=(), aside=(), own=(), grouped=False):
    """Fit all candidates with usable proton shifts to one 1H spectrum (``fit_inputs``) and annotate their rows.

    When the sample also has a 13C spectrum, a candidate whose protonated carbons (those not on boron) are not all
    found is capped; see joint_fit. The fit sits beside the screening score; it replaces nothing.
    """
    given = fit_inputs(store, captured, experiment, scans, aside)
    if given is None:
        return None
    components, spectrum, carbon, carbon_experiment, families = (given[key] for key in ("components", "spectrum", "carbon", "carbon_experiment", "families"))
    eid = experiment["id"]
    fit = _without_medium(joint_fit.fit_mixture(components, spectrum, carbon=carbon, families=families), captured.get("medium", ()))
    clusters, groups = _groups(fit, captured, own) if grouped else [], []
    if clusters:   # each set's summed share, solved once more without the compounds' own ranges
        shares = joint_fit.fit_mixture(components, spectrum, carbon=carbon, families=families, ranges=False,
                                       share_groups=[cluster["members"] for cluster in clusters])["group_shares"]
        rest = 1. - fit.get("medium_share", 0.)
        for number, (cluster, bounds) in enumerate(zip(clusters, shares), 1):
            if bounds is not None:
                low, high = min(1., bounds[0] / rest), min(1., bounds[1] / rest)
                groups.append({"id": f"group-{number}", "members": cluster["members"], "product": cluster["product"], "low": low, "high": high,
                               "call": "present" if low >= MIXTURE_CUTOFF else "absent" if high < MIXTURE_CUTOFF else "undetermined"})
    member_of = {member: group["id"] for group in groups for member in group["members"]}
    checks = fit.get("carbon", {}).get("checks", {})
    for row in rows:
        identifier = row["candidate_id"]
        if identifier in fit["fractions"]:
            row["mixture_fit"] = {
                "experiment_id": eid, "call": fit["calls"][identifier], "fraction": fit["fractions"][identifier],
                "low": fit["low"][identifier], "high": fit["high"][identifier], "trades_with": fit["trades_with"][identifier],
                **({"family_share": fit["family_share"][identifier]} if identifier in (fit.get("family_share") or {}) else {}),
                **({"group": member_of[identifier]} if identifier in member_of else {}),
                "signals": fit["matches"][identifier], **({"carbon": checks[identifier]} if identifier in checks else {})}
    return {"method": joint_fit.METHOD, "experiment_id": eid, "experiment_name": experiment.get("name"),
            "carbon": None if not carbon else {
                "experiment_id": carbon_experiment["id"], "experiment_name": carbon_experiment.get("name"),
                "peaks": len(carbon["ppm"]), "candidates_checked": len(checks),
                "visible_fraction": fit.get("carbon", {}).get("visible_fraction")},
            "status": fit["status"], "explained_area": fit["explained_area"], "peaks": fit["peaks"], "groups": groups,
            "candidates": len(components),
            "limitation": "Fractions are shares of the fitted candidates only. Close isomers are not separated "
                          "at the accuracy of current shift predictions."}


MIXTURE_CUTOFF = .05   # joint_fit.fit_mixture's share below which a compound is "absent", above which "present"


def _groups(fit, captured, own=()):
    """The look-alike sets of a 1H fit: compounds it calls undetermined, joined wherever one trades share with another,
    less those with evidence of their own (the fit calls them present, or ``own``: a resolved multiplet or a fragment
    of their own), which keep their own word. One set per connected cluster, two members or more, each in order: the
    intended product first, then by share (a group carries one word in place of "Cannot tell
    apart", and overlapping groups are one)."""
    from .knowns import _canonical
    products = {_canonical(text) for text in (captured.get("reaction") or {}).get("products", []) if text}
    product = {candidate["id"] for candidate in captured["candidates"] if candidate.get("smiles") and _canonical(candidate["smiles"]) in products}
    open_ = {identifier for identifier, call in fit.get("calls", {}).items() if call == "undetermined" and identifier not in own}
    cluster = {identifier: {identifier} for identifier in open_}
    for identifier in sorted(open_):
        for other in fit["trades_with"].get(identifier, []):
            if other in open_ and cluster[other] is not cluster[identifier]:
                joined = cluster[identifier] | cluster[other]
                for member in joined:
                    cluster[member] = joined
    found = {id(members): members for members in cluster.values() if len(members) > 1}
    def order(other):
        return other not in product, -fit["fractions"].get(other, 0.), other

    return [{"members": members, "product": members[0] in product}
            for members in sorted((sorted(members, key=order) for members in found.values()), key=lambda members: order(members[0]))]


def _without_medium(fit, medium):
    """The 1H fit with the reaction's solvents left out of the shares of the other compounds (in a
    DMA crude DMA carried 425 of 450 H, so styrene at 1.6 per mesitylene was "under 5 %" and not found). Each share,
    with its low and high, is divided by what the solvents leave of the mixture at the best fit, and the calls are
    made again on those shares; the solvents keep theirs."""
    rest = 1. - sum(fit.get("fractions", {}).get(identifier, 0.) for identifier in medium)
    if not medium or not fit.get("calls") or not 0. < rest < 1.:
        return fit
    for key in ("fractions", "low", "high"):
        fit[key] = {identifier: share if identifier in medium else min(1., share / rest) for identifier, share in fit[key].items()}
    fit["family_share"] = {identifier: span if identifier in medium else [min(1., share / rest) for share in span]
                           for identifier, span in (fit.get("family_share") or {}).items()}
    again = joint_fit.calls_of(fit["low"], fit["high"], fit["family_share"], list(fit["calls"]), MIXTURE_CUTOFF)
    fit["calls"] = {identifier: call if identifier in medium else again[identifier] for identifier, call in fit["calls"].items()}
    fit["medium_share"] = 1. - rest
    return fit


def _floors(store, captured, scans, rows):
    """What each spectrum could have shown of every compound not found: ``distinct
    ["floor"]`` names the most sensitive spectrum where a signal of its own is missing, with ``detection_reach``'s
    sentence; ``distinct["silent"]`` is True when every missing signal would stand below its spectrum's floor at the
    largest amount the 1H fit allows the compound (its ``high`` share over that of the spectrum's reference
    compound): the spectra then say nothing against it, and a strong LC-MS case gives it "Seen by LC-MS"."""
    from . import detection_reach
    from .multispectral import hc_kind

    draft = {"scans": scans, "consumed_inputs": captured["consumed_inputs"], "results": rows}
    wanted = {"HSQC" if item["kind"] == "HMQC" else item["kind"] for row in rows if (row.get("distinct") or {}).get("status") == "not_found"
              for item in row["distinct"].get("missing") or []}
    by_kind = {}
    for experiment in captured["experiments"]:
        kind = (experiment["isotopes"][0] if experiment["dimension"] == 1 else
                "COSY" if experiment["isotopes"] == ["1H", "1H"] else hc_kind(experiment))
        found = detection_reach.reach(store, experiment["id"], draft) if ("HSQC" if kind == "HMQC" else kind) in wanted - {"COSY", "HMBC"} else None
        if found and found.get("least_fraction") and (kind not in by_kind or found["least_fraction"] < by_kind[kind][1]["least_fraction"]):
            by_kind[kind] = (experiment, found)
    if not by_kind:
        return
    by_id = {row["candidate_id"]: row for row in rows}
    candidates = {candidate["id"]: candidate for candidate in captured["candidates"]}
    for row in rows:
        distinct = row.get("distinct") or {}
        if distinct.get("status") != "not_found" or not distinct.get("missing"):
            continue
        floors, quiet = [], []
        for item in distinct["missing"]:
            kind = "HSQC" if item["kind"] == "HMQC" else item["kind"]
            if kind not in by_kind:
                quiet.append(False)
                continue
            experiment, spectrum = by_kind[kind]
            floors.append(spectrum)
            nuclei = 1.
            if kind != "13C":
                source = captured["sources_by_experiment"].get(experiment["id"], {}).get(row["candidate_id"])
                molecule = captured["molecules"].get(candidates.get(row["candidate_id"], {}).get("molecule_id"))
                near = [(position, count) for position, count in (detection_reach._signals_2d(kind, molecule, source) if source and molecule else [])
                        if all(abs(a - b) <= .01 for a, b in zip(position, item["position"]))]
                nuclei = max((count for _, count in near), default=1.)
            against = (by_id.get(spectrum["against"]) or {}).get("mixture_fit") or {}
            high = (row.get("mixture_fit") or {}).get("high")
            at_most = high / against["fraction"] if high is not None and against.get("fraction") else None
            quiet.append(detection_reach.silent(nuclei, spectrum, at_most))
        if floors:
            best = min(floors, key=lambda spectrum: spectrum["least_fraction"])
            name = candidates.get(best["against"], {}).get("name") or best["against"]
            distinct["floor"] = {"kind": best["kind"], "least_fraction": best["least_fraction"], "against": best["against"],
                                 "sentence": detection_reach.sentence(best["kind"], best["least_fraction"], name)}
        if quiet and all(quiet):
            distinct["silent"] = True


def mixture_fit_text(row, names=None):
    """(short label, full sentence) for a screening row's mixture fit; empty strings when there is none."""
    fit = row.get("mixture_fit")
    if not fit:
        return "", ""
    span = f"{100 * fit['low']:.0f}–{100 * fit['high']:.0f}%"
    short = {"present": f"Fit: present, {span}", "undetermined": f"Fit: undetermined, {span}",
             "absent": "Fit: below 5%"}[fit["call"]]
    full = (f"Mixture fit from predicted shifts: {100 * fit['fraction']:.0f}% of the fitted candidates, and {span} "
            "among fits that explain the spectrum almost as well. This is a share of the listed candidates, not a yield.")
    carbon = fit.get("carbon")
    if carbon and carbon["required"]:
        if carbon["found"] == carbon["required"]:
            full += f" ¹³C: all {carbon['required']} protonated carbon signals found."
        else:
            full += (f" ¹³C: {carbon['found']} of {carbon['required']} protonated carbon signals found; none near "
                     + ", ".join(f"{ppm:.1f}" for ppm in carbon["missing"][:4]) + " ppm."
                     + (" Its amount is capped at the share where its carbons would be visible." if carbon["capped"]
                        else " The ¹³C spectrum is too weak for that to limit its amount."))
    if fit["call"] == "undetermined":
        partners = [(names or {}).get(identifier, identifier) for identifier in fit["trades_with"]]
        full += (" This spectrum cannot separate it from " + ", ".join(partners) + "." if partners
                 else " This spectrum does not settle whether it is there.")
        ranked_by = (row.get("pattern") or {}).get("kind")   # suggest only a spectrum the sample does not have yet
        if ranked_by in (None, "13C"):
            full += " An HSQC spectrum would help." if carbon or ranked_by else " An HSQC or ¹³C spectrum would help."
    return short, full


def _medium_taken(rows, captured, scans):
    """A reaction solvent whose lines the conditioning took away as the medium before the comparison is found, with
    that reason (``row["medium_taken"]``, read first by ``result_text``): with its lines gone the comparison could only
    call it not found (acetonitrile at 4.8e5 times the noise read Not found in a crude)."""
    from . import knowns

    medium = set(captured.get("medium") or ())
    solvent = next((normalize_solvent(e.get("solvent")) for e in captured["experiments"] if e["dimension"] == 1 and e.get("solvent")), "")
    taken = {}
    for scan in scans:
        for peak in scan.get("peaks") or []:
            if peak.get("subtracted") and peak.get("owner") and "ppm" in peak:
                taken.setdefault(peak["owner"], []).append(peak["ppm"])
    candidates = {candidate["id"]: candidate for candidate in captured["candidates"]}
    for row in rows:
        checked = (row.get("distinct") or {}).get("solvent_check")
        if checked:   # the sample's HSQC or 13C shows it absent (_absent_solvents): that sentence with the spectrum's floor
            floor = row["distinct"].get("floor")
            row["medium_taken"] = {"state": "not_found", "sentence": checked + (
                f" {floor['sentence']} At most about that much of it is there." if floor else "")}
            continue
        candidate = candidates.get(row["candidate_id"])
        lines = knowns.measured_lines(candidate.get("smiles") or "", solvent) if candidate and row["candidate_id"] in medium else None
        places = sorted({round(ppm, 2) for ppm in taken.get((lines or {}).get("name"), [])}, reverse=True)
        if places:
            row["medium_taken"] = {"sentence": "Taken away as the medium before the comparison: its lines ("
                                   + ", ".join(f"{ppm:.2f}" for ppm in places[:3]) + " ppm) stand far above everything near "
                                   "them, so they were fitted and removed before the other compounds were compared."}
        elif lines and lines.get("1H") and not row.get("eligible"):   # looked for at its own lines and not seen there
            at = ", ".join(f"{ppm:.2f}" for ppm in sorted({round(line[0], 2) for line in lines["1H"]}, reverse=True)[:3])
            row["medium_taken"] = {"state": "not_found", "sentence": f"Looked for as the medium at its lines ({at} ppm): no line "
                                   "there stands far enough above its neighbours to be its own."}


def _fluorine(store, captured, rows, aside):
    """Let the sample's ¹⁹F spectrum decide what it may and mark its peaks.

    ``aside`` is ``fluorine_evidence.rule_out``: compounds one of whose fluorine types has no signal in its range,
    already left out of the joint judgement and the ¹H fit; they become "not found". A compound that alone explains a
    set of ¹⁹F signals (``fluorine_evidence.judge``) becomes "found", or "unclear" where its HSQC / ¹³C signals said
    "not found"; it takes no HSQC or ¹³C peak ("19F-only finds keep the map"). The decision is kept in
    ``row["distinct"]["fluorine"]`` with the verdict the other spectra gave (``before``). Each compound's ¹⁹F signals
    join ``row["matches"]``, so the spectrum shows its marker on them as on ¹H peaks. Returns the record of the
    spectra for the panel and the report, None without a ¹⁹F spectrum.
    """
    from . import fluorine_evidence

    record, verdicts = fluorine_evidence.judge(store, captured, rows)
    if record is None:
        return None
    empty = {"method": DISTINCT_METHOD, "seen": [], "near": [], "missing": [], "shares_with": [], "shares_with_names": [], "assigned": []}
    for row in rows:
        identifier, before = row["candidate_id"], row.get("distinct")
        if identifier in aside:
            row["distinct"] = dict(empty, status="not_found", fluorine={"status": "not_found", "reason": aside[identifier]["reason"], "before": None})
            continue
        if (verdicts.get(identifier) or {}).get("found"):
            status = "unclear" if before and before["status"] == "not_found" else "found"
            row["distinct"] = dict(before or empty, status=status, fluorine={
                "status": "found", "reason": verdicts[identifier]["reason"], "before": before and before["status"]})
    _mark_signals(record, rows, "19F")
    return record


def _phosphorus(store, captured, rows):
    """What the sample's ³¹P spectrum says of each listed compound that holds phosphorus (``fluorine_evidence.judge``
    against the typical ranges of ``phosphorus_types``), as evidence only: ``row["phosphorus"]`` (status, sentence,
    signals) and its signals marked on the spectrum. No state changes: the ranges are written by hand from reference
    tables, not measured as the 19F ones were, so the ³¹P spectrum neither rules a compound out nor finds one here;
    Claude's analyses weigh it. The record for the report, None without a
    ³¹P spectrum."""
    from . import fluorine_evidence

    record, _ = fluorine_evidence.judge(store, captured, rows, "31P")
    if record is not None:
        _mark_signals(record, rows, "31P")
    return record


def _mark_signals(record, rows, isotope):
    """Each compound's 19F or 31P signals join ``row["matches"]``, so the spectrum shows its marker on them as on ¹H peaks."""
    signals = {signal["id"]: signal for reading in record["spectra"] if reading["experiment_id"] == record["judged"]
               for signal in reading["signals"]}
    for row in rows:
        verdict = record["compounds"].get(row["candidate_id"]) or {}
        for environment, signal, kept in zip(verdict.get("environments", []), verdict.get("assigned", []), verdict.get("claims", [])):
            if kept:
                row.setdefault("matches", []).append({
                    "experiment_id": record["judged"], "isotope": isotope, "observed_ppm": signals[signal]["ppm"],
                    "observed_peak_id": signal, "atom_ids": environment["atoms"], "predicted_ppm": environment.get("predicted_ppm")})


def _scan(store, captured, experiment) -> dict:
    """One spectrum's scan as the comparison reads it: a COSY's or an H-C map's cross-peaks (with its artefacts), a 1D
    spectrum's peaks after the medium's lines are taken off. Needs no prediction: only the spectrum and the comparison's
    inputs that concern it (tolerances, exclusions, the medium, the chemist's own peaks)."""
    from . import conditioning, map_artifacts
    from .multispectral import scan_cosy, scan_hc
    from .spectral_screen import scan_spectrum

    eid = experiment["id"]
    data = store.read_array(experiment["data_hash"])
    axes = [store.read_array(a["values_hash"]) for a in experiment["axes"]]
    if experiment["dimension"] == 2 and experiment["isotopes"] == ["1H", "1H"]:
        scan = scan_cosy(experiment, axes, data)   # compared by pattern only; it adds nothing to the Support score
        _with_picks(scan, captured, eid)
    elif experiment["dimension"] == 2:
        scan = scan_hc(experiment, axes, data, captured["tolerances"])
        _with_picks(scan, captured, eid)
        scan["artifacts"] = [hit["peak_id"] for hit in map_artifacts.of_scan(scan, store.read_array)]
    else:
        isotope = experiment["isotopes"][0]
        scan = conditioning.pick(axes[0], conditioning.condition_spectrum(store, axes[0], data, experiment, captured["conditioning"][eid]), isotope,
            experiment_id=eid, data_hash=experiment["data_hash"],
            axis_hash=experiment["axes"][0]["values_hash"], tolerance_ppm=captured["tolerances"][isotope] * (WIDER_FACTOR if eid in captured.get("wider", ()) else 1.),
            excluded_windows=captured.get("exclusions", {}).get(eid, {}).get("windows_ppm", []))
        if is_deptq(experiment):   # CH2 and C point the other way: pick those lines too
            scan = _both_signs(scan, scan_spectrum(axes[0], -data, isotope, experiment_id=eid, data_hash=experiment["data_hash"],
                               axis_hash=experiment["axes"][0]["values_hash"], tolerance_ppm=scan["tolerance_ppm"],
                               excluded_windows=captured.get("exclusions", {}).get(eid, {}).get("windows_ppm", [])))
        _with_picks(scan, captured, eid)
        scan["solvent"] = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
        scan["exclusion_policy"] = deepcopy(captured.get("exclusions", {}).get(eid, {}))
        scan["processing_warnings"] = list(experiment.get("processing_warnings", []))
    return scan


def _with_picks(scan, captured, eid) -> None:
    """The chemist's peaks put into one spectrum's scan: in place of the app's where the chemist cleared them (``focus``)."""
    if eid in captured.get("focus", {}):
        keep_picks(scan, captured["focus"][eid])
    else:
        _add_chemist_peaks(scan, captured.get("chemist_peaks", {}).get(eid, []))


def screen_scans(store, captured) -> list[dict]:
    """Every compared spectrum's scan (``_scan``) with no comparison made: what the knowns' scale moves read
    (``re_reference(..., knowns_only=True)``), before the listed compounds are predicted. The medium's fits it makes
    are kept, and a map's scan is kept on disk, so the comparison that follows reads them again instead of making them."""
    return [_scan(store, captured, experiment) for experiment in captured["experiments"]]


def compute_screen(store, captured):
    from .spectral_screen import screen_candidates
    from .multispectral import screen_hc, aggregate, rank_and_grade
    from .experimental_splitting import apply_support

    cached = store.last("spectral-screen", input_hash=captured["key"])
    if cached:
        return cached
    scans, per_experiment, hc_results = [], {}, {}
    for experiment in (captured["experiments"] if captured["sources"] else []):
        eid = experiment["id"]
        sources = deepcopy(captured["sources_by_experiment"][eid])
        for source in sources.values():
            source["bundle"]["accepted_solvent"] = normalize_solvent(_source_solvent(source))
        scan = _scan(store, captured, experiment)
        if experiment["dimension"] == 2 and experiment["isotopes"] != ["1H", "1H"]:
            hc_results[eid] = screen_hc(captured["candidates"], sources, captured["molecules"], scan)
            for identifier, result in hc_results[eid].items():
                result["source_method"] = None
                if identifier in sources:
                    source = sources[identifier]
                    result["source_method"] = source.get("channel_methods") or [_source_signature(source)] * 2
        elif experiment["dimension"] == 1:
            rows = screen_candidates(captured["candidates"], list(sources.values()), [scan])
            per_experiment[eid] = {row["candidate_id"]: row for row in rows}
        scans.append(scan)
    rows = aggregate(captured["candidates"], per_experiment, hc_results, captured["coverage"])
    apply_support(rows, captured)
    rank_and_grade(rows)
    from .fluorine_evidence import rule_out
    aside = rule_out(store, captured)   # the 19F spectrum needs no predicted shifts
    absent = _absent_solvents(captured, scans)
    pattern = _pattern_ranking(captured, scans, rows, aside, absent) if captured["sources"] else None
    fluorine = _fluorine(store, captured, rows, aside)
    phosphorus = _phosphorus(store, captured, rows)
    mixed_solvents = len({normalize_solvent(e.get("solvent")) for e in captured["experiments"]}) > 1
    for row in rows:
        checks = captured.get("solvent_checks", {}).get(row["candidate_id"], {})
        warnings = row.setdefault("warnings", [])
        for scan in scans:
            check = checks.get(scan["experiment_id"], {})
            if check.get("status") != "compatible":
                continue
            warnings.extend(check.get("warnings", []))
            warnings.extend(scan.get("processing_warnings", []))
            if scan.get("excluded_windows"):
                warnings.append("Residual-solvent region excluded from ranking; overlapping candidate signals are uninformative.")
        if mixed_solvents:
            warnings.append("This overview contains different NMR solvents; each spectrum uses its own compatible predictions.")
        row["warnings"] = list(dict.fromkeys(warnings))
    if captured["sources"] and not pattern:   # a 1H spectrum is all there is: resolved multiplets of its own
        own_measured = verdict_support(rows, captured)
        for row in rows:
            if row.get("eligible"):
                row["resolved_multiplets"] = dict(resolved_multiplets(row, rows, captured, own_measured),
                                                  drawn=row["candidate_id"] in set(captured.get("drawn") or ()))
    type_claims = None
    if captured["sources"] and not pattern:   # step 3 of the data-first flow: claims by signal type and shift (claims)
        from . import claims
        try:
            type_claims = claims.build(store, captured, rows, [e for e in captured["experiments"] if e["dimension"] == 1 and e["isotopes"] == ["1H"]])
        except Exception as error:   # the screen must still be shown if the claims cannot be made
            type_claims = {"method": claims.METHOD, "status": f"failed: {error}", "compounds": [], "claimed": {}}
        by = {entry["candidate_id"]: entry for entry in (type_claims or {}).get("compounds", [])}
        for row in rows:
            if row["candidate_id"] in by:
                row["claims"] = by[row["candidate_id"]]
    fragments = _fragments(captured, scans)
    # evidence of its own takes a compound out of any look-alike group: a resolved multiplet or a fragment only it holds
    own = {row["candidate_id"] for row in rows if (row.get("resolved_multiplets") or {}).get("multiplets")} | {
        holders[0] for holders in (fragments or {}).get("by_fragment", {}).values() if len(holders) == 1} | {
        row["candidate_id"] for row in rows if (row.get("claims") or {}).get("basis", "").startswith("own type")}
    proton = next((e for e in captured["experiments"] if e["dimension"] == 1 and e["isotopes"] == ["1H"]), None)
    mixture_fit = None
    if proton and captured["sources"]:
        try:
            mixture_fit = _mixture_fit(store, captured, proton, rows, scans, aside, own, grouped=not pattern)
        except Exception as error:   # the screen must still be shown if the fit cannot run
            mixture_fit = {"method": joint_fit.METHOD, "experiment_id": proton["id"], "status": f"failed: {error}"}
    if pattern:   # what each spectrum could have shown of the compounds not found, and where it is silent
        _floors(store, captured, scans, rows)
    # LC-MS, an equal partner of the NMR verdict: after the 19F evidence, the 1H fit and the floors, which say whether
    # NMR is silent on a compound or speaks for it
    _lcms_partner(rows, captured, store)
    _cap_stated(rows, captured)
    _fold_families(rows, captured)
    _medium_taken(rows, captured, scans)
    return {"id": "screen-" + captured["key"], "input_hash": captured["key"], "mixture_fit": mixture_fit, "pattern": pattern,
            "fragments": fragments, "claims": type_claims,
            "method": captured["consumed_inputs"]["method"], "screening_only": True,
            "probability_calibrated": False, "consumed_inputs": captured["consumed_inputs"], "fluorine": fluorine, "phosphorus": phosphorus,
            "coverage": captured["coverage"], "scans": scans, "results": rows}
