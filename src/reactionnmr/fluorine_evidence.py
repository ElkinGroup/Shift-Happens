"""The 19F and 31P spectra of an analysis as evidence: every signal with what it could be, and what that says of each listed compound.

The found / not-found rule calls this module twice for 19F:
``rule_out`` before its joint judgement, for the compounds whose fluorine type has no
signal in its range, and ``judge`` after it, for the compounds the spectrum supports. Both return verdicts with a
sentence; the rule writes the compound's state. ``judge`` also reads the sample's spectrum into a record for the
report and puts a sentence on every row of a compound that holds the nucleus (``row["fluorine"]``,
``row["phosphorus"]``). A spectrum of the starting tube gives the charged compounds' measured shifts, which are then
looked for in the mixture.

Every function takes the nucleus (``NUCLEI``); 31P is judged the same way, against the hand-made ranges of
``phosphorus_types``, and the rule reads its verdicts as evidence only (``screening_workflow._phosphorus``).
"""
from __future__ import annotations

from html import escape

import numpy as np

from . import fluorine, fluorine_types, phosphorus_types
from .fluorine_types import MATCH_METHOD, MEASURED_PPM, match

METHOD = "fluorine-evidence-v1"
NUCLEI = {
    "19F": {"element": 9, "key": "fluorine", "label": "¹⁹F", "word": "fluorine", "words": "fluorines", "group": "fluorinated group",
            "expected": fluorine_types.expected, "table": None, "types_method": MATCH_METHOD,
            "atom": "a {type} fluorine",
            "wrong": "About 1 in 20 to 30 such rule-outs is wrong: 3 to 5 % of measured shifts lie outside the range of their type.",
            "unknown": "no measured shifts of a {type} fluorine are known",
            "about": "A fluorine is looked for in the range of measured shifts of its type (public nmrshiftdb2 spectra; 97 of 100 "
                     "measured shifts lie inside the range of their type), and a signal is put down to the listed compound whose nearest "
                     "known environment lies closest (right for 3 of 4 public signals among five candidates). Two compounds with the "
                     "same fluorinated group fit the same signal, so position can rule a compound out but cannot prove one.",
            "share": "A share is a signal's part of all fluorine seen, not of the compounds: a CF₃ group counts three times a single fluorine. "},
    "31P": {"element": 15, "key": "phosphorus", "label": "³¹P", "word": "phosphorus", "words": "phosphorus atoms", "group": "phosphorus group",
            "expected": phosphorus_types.expected, "table": phosphorus_types.RANGES, "types_method": phosphorus_types.METHOD,
            "atom": "a {type}",
            "wrong": "The ranges are typical ones from reference tables, not measured on a public set: how often such a rule-out is wrong is not known.",
            "unknown": "no typical range of a {type} is listed",
            "about": "A phosphorus is looked for in the typical range of its type (phosphine, phosphine oxide, phosphonate, ...; from "
                     "reference tables of 31P shifts, not measured here). No 31P shift is predicted, so every signal in that range fits "
                     "equally well: position can rule a compound out but cannot prove one.",
            "share": "A share is a signal's part of all phosphorus seen; integrals of a 1H-decoupled spectrum are not quantitative. "},
}


def _of(record) -> dict:
    """The nucleus settings of an evidence record (a record saved before 31P was read is a 19F one)."""
    return NUCLEI[record.get("nucleus", "19F")]


def _mol(record):
    from rdkit import Chem

    return Chem.MolFromMolBlock((record or {}).get("molblock") or "", removeHs=False)


def _canonical(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(mol) if mol is not None else None


def read(store, experiment) -> dict:
    """One stored 19F or 31P experiment as signals: ``fluorine.signals`` with the experiment's name, window and
    integral cautions. On a spectrum whose app peaks the chemist cleared, only the signals that hold one of the
    chemist's picks (``screening_workflow.focus``)."""
    from .screening_workflow import focus, holding_picks
    nucleus = experiment["isotopes"][0]
    axis = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
    data = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
    imaginary = store.read_array(experiment["imaginary_hash"]) if experiment.get("imaginary_hash") else None
    frequency = experiment["axes"][0].get("frequency_mhz")
    reading = fluorine.signals(axis, data, imaginary, frequency, nucleus)
    reading.pop("phased")
    picks = focus(store, experiment)
    if picks is not None:
        reading["signals"] = holding_picks(reading["signals"], picks)
    own = [signal["ppm"] for signal in reading["signals"] if not signal["satellite_of"]]
    acquisition = experiment.get("acquisition") or {}
    return {**reading, "experiment_id": experiment["id"], "name": experiment.get("name", nucleus), "sample_id": experiment.get("sample_id"),
            "window_ppm": [float(axis.max()), float(axis.min())], "proton_decoupled": acquisition.get("proton_decoupled"),
            "cautions": fluorine.integral_cautions(acquisition, frequency, own, nucleus)}


def phased(store, experiment):
    """(ppm axis, spectrum phased from its own lines with the baseline removed) for the spectrum view."""
    axis = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
    imaginary = store.read_array(experiment["imaginary_hash"]) if experiment.get("imaginary_hash") else None
    return axis, fluorine.signals(axis, store.read_array(experiment["data_hash"]), imaginary, experiment["axes"][0].get("frequency_mhz"),
                                  experiment["isotopes"][0])["phased"]


def _measured(start, compounds, charged):
    """Shifts of the charged compounds' atoms of the nucleus as the starting tube shows them: ``{id: [shift per environment]}``.

    Each environment of a charged compound takes the largest signal of the starting tube inside its type's range
    that no other environment has taken; a compound is kept only when every environment found one.
    """
    left = sorted((signal for signal in start["signals"] if not signal["satellite_of"]), key=lambda signal: -signal["share"])
    measured = {}
    for identifier in charged:
        shifts = []
        for environment in compounds[identifier]:
            span = environment["range"]
            signal = next((item for item in left if span and span["low"] <= item["ppm"] <= span["high"]), None)
            if signal is None:
                break
            left.remove(signal)
            shifts.append(signal["ppm"])
        if len(shifts) == len(compounds[identifier]):
            measured[identifier] = shifts
    return measured


def inputs(store) -> dict:
    """What the 19F and 31P evidence depends on besides the listed compounds: the methods, the spectra and which tube is the start.

    For the key under which a screen is saved, so that a saved screen is not reused after such a spectrum is added
    or a tube is marked as the starting one.
    """
    spectra = sorted((experiment["isotopes"][0], experiment.get("sample_id") or "", experiment["data_hash"],
                      experiment["axes"][0]["values_hash"], experiment.get("imaginary_hash") or "") for experiment in store.list("experiment")
                     if experiment.get("dimension") == 1 and experiment.get("isotopes") in (["19F"], ["31P"]))
    # the 31P ranges count only where there is a 31P spectrum: an analysis without one keeps its key
    methods = [METHOD, MATCH_METHOD, fluorine.METHOD] + [phosphorus_types.METHOD] * any(entry[0] == "31P" for entry in spectra)
    return {"methods": methods, "spectra": [entry[1:] for entry in spectra],
            "start": sorted(record["sample_id"] for record in store.list("tube") if record.get("start"))}


def _gather(store, captured, nucleus, with_measured=True):
    """(readings, the judged reading, {id: environments}, names, measured shifts, where they were measured), or None
    without a spectrum of the nucleus."""
    from .processing import normalize_solvent

    setting = NUCLEI[nucleus]
    analysis = (store.list("analysis") or [{}])[-1]
    tubes = {record["sample_id"]: record for record in store.list("tube")}
    spectra = [experiment for experiment in store.list("experiment") if experiment.get("role") == "target"
               and experiment.get("dimension") == 1 and experiment.get("isotopes") == [nucleus]]
    own = [experiment for experiment in spectra if experiment.get("sample_id", analysis.get("sample_id")) == analysis.get("sample_id")]
    if not own:
        return None
    readings = [read(store, experiment) for experiment in own]
    judged = max(readings, key=lambda reading: max((signal["height_sn"] for signal in reading["signals"]), default=0.))
    solvent = normalize_solvent(next(e for e in own if e["id"] == judged["experiment_id"]).get("solvent"))
    compounds, names = {}, {}
    for candidate in captured["candidates"]:   # the listed compounds only: a pool structure is never a rival here
        mol = _mol(captured["molecules"].get(candidate.get("molecule_id"))) if candidate.get("included", True) else None
        if mol is not None and any(atom.GetAtomicNum() == setting["element"] for atom in mol.GetAtoms()):
            compounds[candidate["id"]] = setting["expected"](mol)
            names[candidate["id"]] = candidate.get("name") or candidate["id"]
    measured, measured_from = {}, {}
    reaction = captured.get("reaction") or {}
    charged_smiles = {_canonical(text) for key in ("reactants", "reagents") for text in reaction.get(key, [])}
    charged = [candidate["id"] for candidate in captured["candidates"]
               if candidate["id"] in compounds and _canonical(candidate.get("smiles")) in charged_smiles]
    for experiment in spectra if with_measured else ():
        tube = tubes.get(experiment.get("sample_id"), {})
        if experiment in own or not tube.get("start") or normalize_solvent(experiment.get("solvent")) != solvent:
            continue
        start = read(store, experiment)
        readings.append(dict(start, start=True, tube=tube.get("name") or "starting tube"))
        for identifier, shifts in _measured(start, compounds, [identifier for identifier in charged if identifier not in measured]).items():
            measured[identifier] = shifts
            measured_from[identifier] = {"tube": tube.get("name") or "starting tube", "shifts": shifts}
    return readings, judged, compounds, names, measured, measured_from


def rule_out(store, captured, rows=None, nucleus="19F") -> dict:
    """The listed compounds the sample's 19F (or 31P) spectrum rules out, for the rule to set aside before its joint judgement.

    ``{candidate id: {"reason": sentence, "missing": [type, ...]}}``: compounds one of whose types of the nucleus
    has no signal anywhere in the range of that type, in a spectrum that covers the range. Only the type's range
    counts here, never a shift measured in another tube. The reason says how often such a rule-out is wrong.
    Empty when the sample has no spectrum of the nucleus. ``rows`` is not read.
    """
    gathered = _gather(store, captured, nucleus, with_measured=False)
    if not gathered:
        return {}
    _, judged, compounds, names, _, _ = gathered
    result = match(compounds, judged, judged["window_ppm"], decoupled=judged["proton_decoupled"], ratio_tolerance=judged["cautions"]["tolerance"],
                   table=NUCLEI[nucleus]["table"])
    record = {"nucleus": nucleus, "compounds": result["compounds"], "spectra": [judged], "judged": judged["experiment_id"], "names": names,
              "measured_from": {}}
    return {identifier: {"reason": compound_text(record, identifier),
                         "missing": [row["type"] for row in verdict["environments"] if row["range_ppm"] and not row["signals"]]}
            for identifier, verdict in result["compounds"].items() if verdict["status"] == "ruled_out"}


def _alone(identifier, result, ranks=None, families=None) -> bool:
    """Whether no other listed compound still in play, as well or better established (``ranks``, ``evidence.ranks``:
    a proposal's look-alike group does not take a scheme compound's signals), has a fluorine whose range holds one of
    this compound's signals."""
    own = set(result["compounds"][identifier]["assigned"]) | set(result["compounds"][identifier].get("alternatives", []))
    rank, family = (ranks or {}).get(identifier, 0), (families or {}).get(identifier, identifier)
    return not any(other != identifier and result["compounds"][other]["status"] != "ruled_out" and (ranks or {}).get(other, 0) <= rank
                   and (families or {}).get(other, other) != family   # its own forms do not compete with it
                   for entry in result["signals"] if entry["id"] in own for other, _ in entry["in_range_of"])


def _holds(verdict, found_set, by_id) -> list | None:
    """The set's signals in the order of the compound's fluorine types when they fit it: as many types as signals,
    each type's fluorine count the signal's, each signal inside its type's range; else None."""
    from itertools import permutations

    rows = verdict["environments"]
    if len(rows) != len(found_set["signals"]) or any(not row.get("range_ppm") for row in rows):
        return None
    for order in permutations(range(len(rows))):
        if all(rows[k]["fluorines"] == found_set["fluorines"][i] and rows[k]["range_ppm"][0] <= by_id[found_set["signals"][i]]["ppm"] <= rows[k]["range_ppm"][1]
               for i, k in enumerate(order)):
            placed = [None] * len(rows)
            for i, k in enumerate(order):
                placed[k] = found_set["signals"][i]
            return placed
    return None


def _sets(record, result, judged, rows, families=None, forms=()):
    """Sets of 19F signals (``fluorine.signal_sets``: a CF3 with its aryl F, 3 : 1) as a listed compound's own.
    A set means nothing without a structure ("never on area ratio alone": on made-up unrelated
    signals one appears in 96 % of tubes), so a set no Found compound holds counts only for a listed compound whose
    fluorine types it fits, count for count and range for range, and only when that is the one such compound another
    spectrum keeps in play (Found, Tentative or Cannot tell apart): it becomes Found by that set (``by_set``).
    Several compounds in play for one set leave it unassigned: which is whose, position cannot tell. A compound and its
    forms (``families``) are one compound here, the compound itself taking the set: a product's O-bound cation,
    predicted closely enough to read "Cannot tell apart" beside it, had left the product's own set unassigned."""
    from .fluorine import signal_sets

    by_id = {signal["id"]: signal for signal in judged["signals"]}
    taken = {signal for identifier in record["found"] for signal in result["compounds"][identifier]["assigned"]}
    status = {row["candidate_id"]: (row.get("distinct") or {}).get("status") for row in rows}
    record["by_set"] = {}
    for found_set in signal_sets(judged["signals"]):
        if set(found_set["signals"]) & taken or len(found_set["signals"]) < 2:
            continue
        fits = {identifier: placed for identifier, verdict in result["compounds"].items()
                if identifier not in record["found"] and verdict["status"] in ("fits", "measured")
                for placed in [_holds(verdict, found_set, by_id)] if placed}
        in_play = [identifier for identifier in fits if status.get(identifier) in ("found", "unclear", "indistinguishable")]
        if len({(families or {}).get(identifier, identifier) for identifier in in_play}) != 1:
            continue
        identifier = min(in_play, key=lambda candidate: (candidate in forms, candidate))   # the compound before its forms
        verdict = result["compounds"][identifier]
        verdict.update(assigned=fits[identifier], claims=[True] * len(fits[identifier]), alternatives=[], areas_fit=True,
                       shares_with=sorted(set(fits) - {identifier}))
        record["found"].append(identifier)
        record["by_set"][identifier] = found_set["signals"]
        taken |= set(found_set["signals"])


def judge(store, captured, rows, nucleus="19F") -> tuple[dict | None, dict]:
    """Read the analysis's 19F (or 31P) spectra and match the listed compounds: ``(record, verdicts)``; (None, {})
    without a spectrum of the nucleus.

    ``captured`` is ``screening_workflow.capture_screen_inputs(store)``; the experiments are read from the store
    itself, since they take no part in the comparison of predicted shifts. The sample's own spectrum is the one
    judged; a spectrum of the starting tube in the same solvent gives measured shifts for the compounds the
    scheme says were charged. Every row of a compound that holds the nucleus gets ``row["fluorine"]`` (or
    ``row["phosphorus"]``: status, sentence, signals).

    ``verdicts``: ``{candidate id: {"found": bool, "reason": sentence}}`` for every listed fluorine-bearing compound
    the spectrum does not rule out. ``found`` is the rule "Also 'Found' when it alone explains a
    set of signals": every fluorine type of the compound has a signal, the areas stand in the ratio of its fluorine
    counts, no signal contradicts a hydrogen on the fluorine's carbon, and no other listed compound still in play
    has a fluorine whose range holds one of those signals, unless it is a less established one (``evidence.ranks``:
    scheme and standard before rules before consultation). The rule decides what a verdict does to the compound's
    state.
    """
    gathered = _gather(store, captured, nucleus)
    if not gathered:
        return None, {}
    readings, judged, compounds, names, measured, measured_from = gathered
    setting = NUCLEI[nucleus]
    result = match(compounds, judged, judged["window_ppm"], decoupled=judged["proton_decoupled"], measured=measured,
                   ratio_tolerance=judged["cautions"]["tolerance"], table=setting["table"])
    record = {"nucleus": nucleus, "method": METHOD, "match_method": MATCH_METHOD, "types_method": setting["types_method"],
              "signal_method": fluorine.METHOD, "judged": judged["experiment_id"],
              "spectra": readings, "compounds": result["compounds"], "signals": result["signals"], "sets": result["sets"], "names": names,
              "measured_from": measured_from, "measured_ppm": MEASURED_PPM, "found": []}
    verdicts = {}
    fitting = {}
    for identifier, verdict in result["compounds"].items():
        if verdict["status"] not in ("fits", "measured"):
            continue
        whole = all(verdict["claims"]) and (verdict["areas_fit"] or len(verdict["environments"]) == 1)
        fitting[identifier] = whole and not any(row.get("pattern_conflict") for row in verdict["environments"])
        if fitting[identifier] and _alone(identifier, result, captured.get("ranks"), captured.get("families")):
            record["found"].append(identifier)
    _sets(record, result, judged, rows, captured.get("families"), set(captured.get("forms") or ()))
    for identifier, verdict in result["compounds"].items():
        if verdict["status"] in ("fits", "measured"):
            verdicts[identifier] = {"found": identifier in record["found"], "reason": compound_text(record, identifier)}
    for row in rows:
        verdict = result["compounds"].get(row["candidate_id"])
        if verdict:
            row[setting["key"]] = {"status": verdict["status"], "found": row["candidate_id"] in record["found"],
                               # a set of two or more types, every one seen, in the ratio of their counts
                               "fitting": fitting.get(row["candidate_id"], False) and len(verdict["environments"]) > 1
                               and verdict["areas_fit"],
                               "text": compound_text(record, row["candidate_id"]),
                               "signals": [signal for signal, kept in zip(verdict["assigned"], verdict.get("claims", [])) if kept]
                               + verdict.get("alternatives", []), "most_share": verdict["most_share"],
                               "shares_with": verdict["shares_with"]}
    return record, verdicts


def current(store, screen, nucleus="19F") -> dict | None:
    """The 19F (or 31P) evidence of a screen: as saved with it, else read afresh from the spectra (a tenth of a second; no fit)."""
    from copy import deepcopy

    from .screening_workflow import capture_screen_inputs

    key = NUCLEI[nucleus]["key"]
    if not screen:
        return None
    if key in screen:
        return screen[key]
    return judge(store, capture_screen_inputs(store), deepcopy(screen.get("results", [])), nucleus)[0]


def _pattern(signal) -> str:
    js = sorted({round(abs(j), 1) for j in signal.get("couplings_hz") or []}, reverse=True)
    if js:
        return f"{signal['pattern']}, J = {', '.join(f'{j:.1f}' for j in js)} Hz"
    if signal.get("pattern") == "m" and signal.get("width_hz"):
        return f"m, {signal['width_hz']:.0f} Hz wide"
    return signal.get("pattern") or ""


def _span(row) -> str:
    low, high = row["range_ppm"]
    return f"{high:.1f} to {low:.1f} ppm" if not row.get("measured_ppm") else f"{row['measured_ppm']:.2f} ppm"


def _ratio(shares, counts, words="fluorines") -> str:
    """Areas of a compound's signals beside its atom counts: "areas 3.2 : 1.1 : 1 for 3 : 1 : 1 fluorines"."""
    least = min(shares)
    return (f"areas {' : '.join(f'{share / least:.1f}'.rstrip('0').rstrip('.') for share in shares)} for "
            f"{' : '.join(str(count) for count in counts)} {words}")


def compound_text(record, candidate_id) -> str:
    """One or two sentences on what the 19F (or 31P) spectrum says of a listed compound; empty for a compound without the nucleus."""
    verdict = record["compounds"].get(candidate_id)
    if not verdict:
        return ""
    setting = _of(record)
    label, word, group = setting["label"], setting["word"], setting["group"]

    def atom(row):
        return setting["atom"].format(type=row["type"])

    names, by_id = record["names"], {signal["id"]: signal for signal in _judged(record)["signals"]}
    rows = verdict["environments"]
    if verdict["status"] == "ruled_out":
        gone = next(row for row in rows if row["range_ppm"] and not row["signals"])
        limit = _judged(record).get("detection_limit_share")
        return (f"No {label} signal at {_span(gone)}, where it was measured in {record['measured_from'][candidate_id]['tube']}."
                if gone.get("measured_ppm") is not None else
                f"No {label} signal between {_span(gone)}, where {atom(gone)} lies"
                + (f" (a signal above {limit:.2%} of the {word} seen would show). " if limit else ". ") + setting["wrong"])
    if verdict["status"] == "unknown":
        blind = next(row for row in rows if not row["signals"])
        return (f"{label} cannot judge it: {setting['unknown'].format(type=blind['type'])}." if not blind["range_ppm"] else
                f"{label} cannot judge it: the spectrum does not cover {_span(blind)}, where {atom(blind)} lies.")
    taken = [by_id[signal] for signal in verdict["assigned"]]
    if not all(verdict["claims"]):
        number = verdict["claims"].index(False)
        row, signal = rows[number], taken[number]
        return (f"{label}: the nearest signal in the range of its {row['type']} {word}, at {signal['ppm']:.2f} ppm, lies "
                f"{abs(signal['ppm'] - row['predicted_ppm']):.0f} ppm from where such a {word} is known ({row['predicted_ppm']:.1f} ppm) "
                "and is better explained by another listed compound. Probably not there; position cannot rule it out.")
    if len(set(verdict["assigned"])) < len(verdict["assigned"]):   # its groups would have to share a signal (fluorine_types._assign)
        places = ", ".join(f"{by_id[signal]['ppm']:.2f}" for signal in dict.fromkeys(verdict["assigned"]))
        return (f"{label}: its {len(rows)} {word} types would have to share the signal{'s' if len(set(verdict['assigned'])) > 1 else ''} "
                f"at {places} ppm, as two groups whose shifts coincide do; the spectrum shows fewer signals than it needs. "
                "Position alone does not prove a compound.")
    places = ", ".join(f"{signal['ppm']:.2f}" for signal in taken)
    if verdict["alternatives"]:
        places += " or " + " or ".join(f"{by_id[signal]['ppm']:.2f}" for signal in verdict["alternatives"])
    repeats = [item["signals"] for item in record.get("sets", []) if candidate_id in [item["like"], *item.get("also_like", [])]]
    others = sorted(names.get(other, other) for other in verdict["shares_with"])
    also = (f" {', '.join(others[:2])}{f' and {len(others) - 2} more' if len(others) > 2 else ''} would fit "
            f"{'them' if len(taken) > 1 else 'it'} as well." if others else "")
    if verdict["status"] == "measured":
        return (f"Its {label} signal{'s are' if len(rows) > 1 else ' is'} where measured in {record['measured_from'][candidate_id]['tube']}: {places} ppm."
                + (" It alone among the listed compounds explains them; a compound that is not listed and carries the same "
                   f"{group} would lie there too." if candidate_id in record.get("found", ()) else also))
    areas = ""
    if len(rows) > 1:
        ratio = _ratio([signal["share"] for signal in taken], [row["fluorines"] for row in rows], setting["words"])
        areas = f" ({ratio})" if verdict["areas_fit"] else f", but their {ratio}, so another compound lies under one of them or it is not there"
    odd = [row["type"] for row in rows if row.get("pattern_conflict")]
    again = ""
    if repeats:
        listed = "; ".join(" and ".join(f"{by_id[signal]['ppm']:.2f}" for signal in group) for group in repeats)
        again = (f" {len(repeats)} more set{'s' if len(repeats) > 1 else ''} of signals repeat{'' if len(repeats) > 1 else 's'} this pattern "
                 f"({listed} ppm): which set is this compound cannot be told from position.")
    if candidate_id in record.get("found", ()):
        return (f"{label}: it alone among the listed compounds explains the signal{'s' if len(taken) > 1 or verdict['alternatives'] else ''} "
                f"at {places} ppm{areas}." + again + f" A compound that is not listed and carries the same {group} would give the same signals.")
    return (f"{label} best fits the signal{'s' if len(taken) > 1 or verdict['alternatives'] else ''} at {places} ppm{areas}."
            + (also or f" Another listed compound has a {word} type whose range reaches there.") + again + " Position alone does not prove a compound."
            + (f" No signal is split as a {odd[0]} fluorine should be (45 to 60 Hz by the hydrogen on its carbon)." if odd else ""))


def _judged(record):
    return next(reading for reading in record["spectra"] if reading["experiment_id"] == record["judged"])


def signal_rows(record, reading=None) -> list[dict]:
    """Each signal of a 19F or 31P spectrum with what it is put down to: ``{"id", "ppm", "share", "pattern", "label", "state"}``.

    ``state`` is "assigned" (one listed compound best fits), "shared" (several do), "analogue" (it repeats a listed
    compound's pattern of the nucleus beside that compound's own signals), "unassigned" or "satellite". Only the judged
    spectrum has assignments; another tube's signals are listed without.
    """
    reading = reading or _judged(record)
    fits = {entry["id"]: entry for entry in record["signals"]} if reading["experiment_id"] == record["judged"] else {}
    names, rows = record["names"], []
    for signal in reading["signals"]:
        entry = fits.get(signal["id"], {})
        owners = sorted({names.get(identifier, identifier) for identifier, _ in entry.get("fits", [])})
        if signal["satellite_of"]:
            state, label = "satellite", f"¹³C satellite of {signal['satellite_of']}"
        elif len(owners) == 1:
            state, label = "assigned", owners[0]
        elif owners:
            state, label = "shared", " or ".join(owners[:3]) + (f" or {len(owners) - 3} more" if len(owners) > 3 else "")
        elif entry.get("like"):
            state, label = "analogue", f"another compound with the {_of(record)['group']} of {names.get(entry['like'], entry['like'])}"
        else:
            kinds = entry.get("kinds") or []
            state, label = "unassigned", "no listed compound" + (f" ({', '.join(kinds[:4])} by position)" if kinds else "")
        rows.append({"id": signal["id"], "ppm": signal["ppm"], "share": signal["share"], "pattern": _pattern(signal),
                     "height_sn": signal["height_sn"], "label": label, "state": state})
    return rows


def headline(record) -> str:
    """One line for the sample: how many signals of the nucleus, how many no listed compound explains."""
    setting = _of(record)
    rows = [row for row in signal_rows(record) if row["state"] != "satellite"]
    if not rows:
        return f"The {setting['label']} spectrum shows no signal."
    free = sum(1 for row in rows if row["state"] in ("unassigned", "analogue"))
    largest = max(rows, key=lambda row: row["share"])
    sets = len(record.get("sets", []))
    return (f"{setting['label']}: {len(rows)} signal{'' if len(rows) == 1 else 's'}"
            + (f", {free} that no listed compound explains" if free else ", each fitting a listed compound")
            + (f" ({sets} further compound{'' if sets == 1 else 's'} with a listed compound's {setting['group']})" if sets else "")
            + f". The largest, at {largest['ppm']:.1f} ppm, holds {largest['share']:.0%} of the {setting['word']} seen.")


def report_html(record) -> str:
    """The 19F or 31P evidence as HTML for the report: signals, cautions, and each listed compound that holds the nucleus."""
    if not record:
        return ""
    setting = _of(record)
    html = [f"<p>{escape(headline(record))}</p>"]
    for reading in record["spectra"]:
        title = reading["name"] + (f" ({reading['tube']}, used for measured shifts)" if reading.get("start") else "")
        html.append(f"<h3>{escape(title)}</h3><table><tr><th>Signal</th><th>ppm</th><th>Share of {setting['word']}</th><th>Lines</th>"
                    "<th>Put down to</th></tr>")
        for row in signal_rows(record, reading):
            share = "" if row["state"] == "satellite" else f"{row['share']:.1%}" if row["share"] >= .001 else "under 0.1%"
            html.append(f"<tr><td>{escape(row['id'])}</td><td>{row['ppm']:.2f}</td><td>{share}</td><td>{escape(row['pattern'])}</td>"
                        f"<td>{escape(row['label'] if reading['experiment_id'] == record['judged'] or row['state'] == 'satellite' else '')}</td></tr>")
        html.append("</table>")
        phase = reading["phase"]
        turned = phase.get("regions_turned")
        html.append(f"<p><i>Phased here from {phase['lines_used']} of its own lines"
                    + (f", and {turned} weak region{'' if turned == 1 else 's'} far from them each on its own" if turned else "")
                    + ". " + setting["share"] + escape(" ".join(reading["cautions"]["text"])) + "</i></p>")
    if record["compounds"]:
        html.append(f"<h3>Listed compounds that hold {setting['word']}</h3><ul>")
        for identifier in record["compounds"]:
            html.append(f"<li><b>{escape(record['names'].get(identifier, identifier))}</b>: {escape(compound_text(record, identifier))}</li>")
        html.append(f"</ul><p><i>{setting['about']}</i></p>")
    return "".join(html)
