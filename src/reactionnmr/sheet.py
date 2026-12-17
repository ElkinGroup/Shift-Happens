"""The sheet: the app's own reading of one sample, made with no model, as both Claude modes are given it.

The sheet follows the order in which independent analysts worked the same samples: account for the mass that
went in, then look for whatever is missing. It is the first half of that workflow, done before any model is
asked: what each spectrum can be trusted for; the balance per input and region; every signal above the noise
with who has it; the
listed compounds with their amounts, families and the tests between look-alikes; the groups nothing claims with
their lookup hits; the LC-MS components; and the measurements every analysis asked for first (what the standard
windows could hide, a multiplet fit where an isomer test did not decide).

Each part is read from the record its owner keeps (``quality``, ``flask_balance``, ``signal_table``, ``claims``,
``tubes``); only the last part is measured here, once per analysis (kind ``KIND``). ``data`` gives the parts, ``text``
says them. Analyze with Claude and the Detailed analysis open on the same text.
"""
from __future__ import annotations

import re
from pathlib import Path

KIND = "sheet-measurements"    # the measurements of the last part, kept per sample with the revision they were made at
BOUND_WINDOWS = ((7.0, 5.4, "alkene CH"), (10.5, 9.0, "aldehyde CH"), (4.3, 3.3, "CH on oxygen"))   # what the analysts ruled out first
MOST_SIGNALS = 150             # signal lines said; the smallest beyond are counted
MOST_GROUPS = 12
MOST_ROWS = 25                 # suggestions said; the rest are counted
SUGGESTION_CHARS = 110         # of one suggestion's line: label, name, SMILES and the start of why it was proposed
# a standard window's bound (``consult_tools.upper_bound``) in one short sentence on the sheet, every number kept
BOUND_SAID = re.compile(r"the tallest line stands at (?P<ppm>[\d.]+) ppm, (?P<snr>[\d.]+) times the noise above the window's level\. Upper bound "
                        r"for a compound that would show a singlet of n hydrogens in this window: (?P<bound>\S+) / n of the unit \(from the tallest "
                        r"line, were it that singlet\)\. A signal split into k lines of equal height: k times that\. What the noise alone hides: "
                        r"(?P<noise>\S+) per hydrogen\.")
BOUND_SHORT = (r"tallest line \g<ppm> ppm, \g<snr> x noise: a singlet of n H here is at most \g<bound>/n of the unit (k equal lines: k times); "
               r"the noise alone hides \g<noise> per H.")
LCMS_CHARS = 2500              # the LC-MS part's lines: the two-call mode's second pass has about ten seconds to spare
MOST_TESTS = 12                # tests between look-alikes said of each kind (undecided, settled); the rest are counted
MOST_FITS = 2                  # undecided isomer tests whose multiplet is fitted for the sheet
FIT_SECONDS = 8.               # for each of them
MOST_ACROSS, MOST_ACROSS_IONS, MOST_VIALS = 10, 6, 24   # open 1H signals and LC-MS components looked up in the batch's other reactions; reactions named
ACROSS_PPM, ACROSS_MIN = .01, .06   # the same signal in another vial (C-H shifts agreed within 0.005 across a real screen); the same peak of an ion
TIES_CHARS = 1200              # the pieces of the main compound's bond cleavages, as said on the sheet (partners_of gives them whole)
MOST_REFERENCE = 12            # signals of one reference spectrum said, the largest
SAME_CARBON_PPM = .25          # HMBC carbons of one row this close are one carbon read twice (an HMBC's 13C axis is coarse)
REFERENCE_PPM = .02            # a signal of the sample this close to one of a clean sample's is at that measured shift (``assignments.SAME_PEAK_PPM``)
SAME_MIN = .05                 # a chemist's LC annotation this close in time to a component is on it (``assignments.same_peak``)
SETTINGS_RUN = "lcms"          # the id the workbench gives the reaction timepoint's run, kept in the settings (``session.LCMS_ID``)
THEIRS = ("THE CHEMIST'S OWN DATA AND ANNOTATIONS (reference tubes; LC peaks the chemist assigned or integrated) are marked as the "
          "chemist's below: information, not constraints; where the data disagree with one, say so with the evidence.")
BATCH_HEAD = "9. ACROSS THE BATCH"   # part 9, only in a batch
NO_LCMS = "no LC-MS run"       # part 6 of a sheet without one; the Analysis leaves its LC-MS instructions out on it (detailed.method)
OPEN_STATUS = ("short", "over", "not found", "seen, no amount", "no structure", "no charge")   # an input's states that leave work, in the order they are said
BASIS = {"own type": "has signals of its own type", "shared": "every signal it claims is shared", "none": "claims no signal"}


def labels(store) -> dict:
    """``{candidate id: "C1", ...}`` as every question to a model names the listed compounds (``consult.packet``)."""
    from .headless import bank_numbers
    numbers = bank_numbers(store)
    return {candidate["id"]: f"C{numbers[candidate['id']]}" for candidate in store.list("candidate") if candidate.get("included", True)}


def _earlier(store) -> dict | None:
    """The newest result of an analysis with Claude on this experiment: a consultation (the two-call Quick analysis, or
    a one-call record from before it) or an Analysis. The window calls an experiment reviewed by the same records."""
    found = list(store.list("consultation")) + list(store.list("detailed-analysis"))
    return max(found, key=lambda record: record.get("created_at") or "") if found else None


def new_information(store) -> dict:
    """``{"since": record id or None, "added": [{"kind", "name", "timepoint", "experiment_id"}]}``: the spectra and
    LC-MS runs added to the experiment after its newest analysis by a model: an analysis of a reviewed
    experiment that got spectra added starts from the earlier results and continues from there. ``since`` None and nothing added when no such analysis was made; ``added`` [] when nothing came after it.
    ``kind`` is "1H", "13C", "HSQC", ... or "LC-MS"; an LC-MS run has no ``experiment_id``.

    The reaction timepoint's own LC-MS run is kept in the settings and carries no time: it is dated by the file of its
    traces (``lcms_traces``), which the store stamps when the run is first read into the experiment. Reading the same
    run again writes no new file, so it is not new; a run kept without traces (a list of ions, typed masses) has no
    date and is not counted."""
    from . import knowns
    from .providers import load_settings

    earlier = _earlier(store)
    if earlier is None:
        return {"since": None, "added": []}
    when = earlier.get("created_at") or ""
    tubes = {tube.get("sample_id") or tube["id"]: tube.get("name") or "" for tube in store.list("tube")}
    added = []
    for experiment in store.list("experiment"):
        if experiment.get("role") == "target" and (experiment.get("created_at") or "") > when:
            try:
                kind = knowns._kind(experiment)
            except Exception:
                kind = "/".join(experiment.get("isotopes") or []) or "spectrum"
            added.append({"kind": kind, "name": experiment.get("name") or "", "timepoint": tubes.get(experiment.get("sample_id"), ""),
                          "experiment_id": experiment["id"]})
    settings = load_settings(store)
    if settings.get("lcms_source") and settings.get("lcms_traces"):
        try:
            read_at = store._artifact_row(settings["lcms_traces"])["created_at"]
        except (KeyError, ValueError):
            read_at = ""
        if read_at > when:
            own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
            added.append({"kind": "LC-MS", "name": Path(str(settings.get("lcms_path") or settings["lcms_source"])).name,
                          "timepoint": tubes.get(own, ""), "experiment_id": None})
    for run in store.list("lcms-run"):
        if (run.get("created_at") or "") > when:
            added.append({"kind": "LC-MS", "name": Path(str(run.get("lcms_path") or run.get("lcms_source") or "LC-MS run")).name,
                          "timepoint": tubes.get(run.get("sample_id"), ""), "experiment_id": None})
    return {"since": earlier["id"], "added": added}


def _continued_lines(store, found, info) -> list[str]:
    """The two parts a sheet opens with when spectra were added after an analysis with Claude: what that analysis
    concluded (each compound's word and amount, what it left unexplained, the experiment it asked for), and what was
    added since, with what the new spectra show at the places of the compounds it left undecided (the evidence
    table's entries of the added kinds). Compact: it replaces nothing below."""
    earlier = next((record for record in list(store.list("consultation")) + list(store.list("detailed-analysis")) if record["id"] == info["since"]),
                   None) or _earlier(store) or {}   # a caller's own record of what is new may name no record of the store
    name = found["labels"]
    lines = [f"EARLIER CONCLUSIONS (the LLM's analysis of {(earlier.get('created_at') or '')[:10]}; they stand unless the new data contradict one)"]
    undecided = []
    if "report" not in earlier:   # a consultation: the compounds it judged, and its second pass's ledger where it had one
        two = earlier.get("two_pass") or {}
        for item in earlier.get("judged") or []:
            label = name.get(item.get("candidate_id"), "?")
            lines.append(f"  {label}: {item.get('word')}" + (f", {item['amount']:g}" if isinstance(item.get("amount"), (int, float)) else ""))
            undecided += [item.get("candidate_id")] if item.get("word") not in ("Found", "Not found") else []
        open_signals = [str(entry if isinstance(entry, str) else " ".join(str(value) for value in entry.values())) for entry in two.get("ledger") or []
                        if "unexplained" in str(entry).lower()]
        asked = two.get("next_experiment") or ""
    else:
        report, placed = earlier.get("report") or {}, {compound["smiles"]: key for key, compound in (earlier.get("by_candidate") or {}).items()}
        for compound in report.get("compounds") or []:
            lines.append(f"  {name.get(placed.get(compound['smiles']), compound['name'])}: {compound['confidence']}" + (f", {compound['amount']}" if compound.get("amount") else ""))
            undecided += [placed.get(compound["smiles"])] if compound["confidence"] != "certain" else []
        open_signals = [f"{entry['technique']} {entry['position']}" for entry in report.get("unexplained") or []]
        asked = "; ".join(entry["text"] for entry in (report.get("notes") or {}).get("next experiment") or [])
    lines = lines[:1 + MOST_ROWS]
    if open_signals:
        lines.append("  Left unexplained: " + "; ".join(open_signals[:12]) + (f"; and {len(open_signals) - 12} more" if len(open_signals) > 12 else ""))
    if asked:
        lines.append(f"  Experiment asked for: {asked}"[:400])
    lines += ["", "NEW SINCE THEN: " + "; ".join(str(item.get("kind") or "spectrum") + (f" ({item['name']}" + (f", {item['timepoint']}" if item.get("timepoint") else "") + ")"
                                                                                         if item.get("name") else "") for item in info["added"])]
    kinds = {item.get("kind") for item in info["added"]}
    for key in dict.fromkeys(key for key in undecided if key in found["evidence"]):
        block = found["evidence"][key]
        shows = [f"{entry.get('kind')} {_said(entry.get('observed') or entry.get('predicted'))} seen ({entry.get('how') or ''})" for entry in block.get("seen") or []
                 if isinstance(entry, dict) and entry.get("kind") in kinds]
        shows += [f"{entry.get('kind')} {_said(entry.get('predicted'))} not seen" + (f" (limit {entry['limit']})" if entry.get("limit") else "")
                  for entry in block.get("not_seen") or [] if isinstance(entry, dict) and entry.get("kind") in kinds]
        if shows:
            lines.append(f"  {name.get(key, '?')}, undecided before: " + "; ".join(shows[:6]))
    return lines + [""]


def suggestions(store) -> list[dict]:
    """The structures the app's last analysis suggests without listing them, each with the label a model keeps it by:
    ``[{"label": "K1", "id", "name", "smiles", "note", "source"}]``, in the store's order. A suggestion is not
    predicted in full and not compared until it is kept."""
    from .headless import SUGGESTION
    waiting = [record for record in store.list(SUGGESTION) if record.get("state") == "waiting"]
    return [{"label": f"K{number}", "id": record["id"], "name": record.get("name") or "", "smiles": record.get("smiles") or "",
             "note": record.get("note") or "", "source": record.get("source") or ""} for number, record in enumerate(waiting, 1)]


def suggestion_lines(items) -> list[str]:
    """The suggestions as a question lists them, one line each, at most ``MOST_ROWS`` and the rest counted."""
    return ([f"  {item['label']} {item['name']}, {item['smiles']}: {item['note'] or item['source']}"[:SUGGESTION_CHARS] for item in items[:MOST_ROWS]]
            + ([f"  and {len(items) - MOST_ROWS} more"] if len(items) > MOST_ROWS else []))


def keep_suggestions(controller, labels, session=None, shown=None) -> dict:
    """Keep the suggestions a model named by label: ``{label: the listed compound's id}``. Every label is resolved
    against ``shown`` (``suggestions`` as the question listed them), by default the list as it stands before any is
    kept (keeping one shortens it); a label that names no suggestion still waiting is left out. With ``session`` (the
    window's) each is kept as the chemist keeps one (``Session.keep_structure``); without one the same is done on the
    store. A kept structure is compared at the next analysis."""
    from .headless import SUGGESTION

    store = controller.store
    still = {item["id"] for item in suggestions(store)}
    waiting = {item["label"]: item for item in (suggestions(store) if shown is None else shown) if item["id"] in still}
    kept = {}
    for label in dict.fromkeys(str(label).strip().upper() for label in labels or []):
        item = waiting.get(label)
        if item is None:
            continue
        if session is not None:
            kept[label] = session.keep_structure(item["id"])
            continue
        with controller.lock, store.transaction():
            record = store.list(SUGGESTION, id=item["id"])[-1]
            candidate = controller.add_structure(record["smiles"], record["name"], source="suggested by the app")
            store.put("candidate", dict(candidate, included=True, origin="suggested by the app", kept=True, note=record["note"], marker=record.get("marker")))
            store.put(SUGGESTION, dict(record, state="kept"))
            kept[label] = candidate["id"]
    return kept


def _said(value, most: int = 6) -> str:
    """A part of another owner's record in a few words, whatever its shape: a sentence as it is, a list joined, a
    record as its fields."""
    if value is None or value == "" or value == [] or value == {}:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return f"{value:.3g}"
    if isinstance(value, dict):
        return value.get("text") or value.get("line") or value.get("sentence") or ", ".join(
            f"{key} {_said(item)}" for key, item in value.items() if _said(item) and key not in ("id", "candidate_id", "experiment_id", "atom_ids"))
    if isinstance(value, (list, tuple)):
        return "; ".join(_said(item) for item in value[:most] if _said(item)) + (f"; and {len(value) - most} more" if len(value) > most else "")
    return str(value)


def data(store, sample_id, packet=None) -> dict:
    """The sheet's parts for one sample: ``{"labels", "quality": [str], "balance": record or None, "table": record or
    None, "claims": record or None, "groups": [group], "amounts": {candidate id: row}, "families": [{"id", "name",
    "members": [candidate ids]}], "components": [str], "measured": [str], "evidence": {candidate id: block}
    (``evidence_table.table``), "lcms": ``lcms_table.table``'s, "suggestions": ``suggestions``'s, "references":
    ``references``'s, "annotations": ``lc_annotations``'s}``. ``packet``: the experiment's consultation
    packet when the caller has one (it is built here otherwise: the LC-MS components and the last part need it)."""
    from . import claims, consult, flask_balance, quality, signal_table

    packet = packet or consult.packet(store)
    found = {"labels": labels(store), "balance": flask_balance.read(store, sample_id), "table": signal_table.table(store, sample_id),
             "claims": claims.claims(store, sample_id), "groups": (signal_table.groups(store, sample_id) or {}).get("groups") or []}
    found["quality"] = [record["line"] for record in store.list(quality.KIND)
                        if record.get("sample_id") == sample_id and record.get("line")]
    # two tables of other owners, read where their modules are in the build: each listed compound's evidence, the LC-MS run by component
    found["evidence"] = consult._produced("evidence_table", "table", store, sample_id) or {}
    found["lcms"] = consult._produced("lcms_table", "table", store, sample_id) or {}
    found["suggestions"] = packet["suggestions"] if "suggestions" in packet else suggestions(store)   # as a question listed them
    found["references"], found["annotations"] = references(store, sample_id, packet, found["table"]), lc_annotations(store, sample_id)
    found["names"] = {candidate["id"]: candidate.get("name") or candidate.get("smiles") or "" for candidate in store.list("candidate")}
    record = consult._produced("tubes", "current", store) or {}
    tube = next((tube for tube in record.get("tubes", []) if tube.get("measured") and tube.get("sample_id") == sample_id), None)
    found["amounts"] = {row["id"]: row for row in (tube or {}).get("measured", {}).get("rows", [])}
    found["families"] = [{"id": candidate["id"], "name": candidate.get("name") or candidate.get("smiles"), "members": list(candidate.get("members") or [])}
                         for candidate in store.list("candidate") if candidate.get("family")]
    found["components"] = []
    for run in packet.get("lcms") or []:
        try:
            from . import consult_tools
            found["components"] += consult_tools.list_components(store, packet, run["timepoint"]).splitlines()
        except Exception as error:   # a run kept without its traces: said, and the rest of the sheet stands
            found["components"].append(f"{run.get('timepoint')}: its components could not be read ({error})")
    try:   # the C-H table of the 2D maps and the claims it contradicts
        from . import connectivity
        found["connectivity"] = connectivity.read(store, sample_id, packet, found["labels"])
    except Exception as error:   # a map that cannot be read leaves the rest of the sheet as it is
        found["connectivity"] = {"error": f"{type(error).__name__}: {error}"}
    found["measured"] = _measured(store, sample_id, packet, found)
    found["ties"] = _ties(store, packet, found)
    try:
        found["batch"] = _across(store, packet, found)
    except Exception:   # a sibling that cannot be read leaves the sheet as it is
        found["batch"] = []
    return found


def _across(store, packet, found) -> list[str]:
    """This reaction beside the other reactions of its batch (``consult_tools._siblings``; [] outside a batch), made
    with no model: each other reaction's starting materials, then for the largest open 1H signals and LC-MS components
    of this one, in which of the others the same signal (within ``ACROSS_PPM``, the same pattern) or the same ion
    (within ``ACROSS_MIN`` of its time, in the raw trace) stands. A signal that is there only where two starting
    materials meet is their product's; one in every vial is the medium's or the catalyst's. Sizes are not compared:
    each vial has its own unit."""
    from . import consult, consult_tools
    from .batch import _saved_run
    from .knowns import _canonical
    from .lcms import ion_trace
    from .providers import load_settings
    from .store import Store

    others = consult_tools._siblings(store)
    if not others:
        return []
    mine = sorted(((group, float(ppm), kind) for group in found.get("groups") or [] for ppm, kind in zip(group.get("ppm") or [], group.get("multiplicity") or [])),
                  key=lambda entry: -(entry[0].get("size") if entry[0].get("size") is not None else entry[0].get("relative") or 0.))[:MOST_ACROSS]
    masses = [mass for item in packet["listed"] for mass in consult._masses(item["smiles"])]
    ions = []
    for run in consult._components(store, packet) if packet.get("lcms") else []:
        for part in run["components"]:
            first = next(iter(part.get("mass_from") or []), None)
            if (part.get("neutral_mass") is None or part.get("background") or part.get("contaminant") or first is None
                    or any(abs(mass - part["neutral_mass"]) <= run["tolerance_da"] for mass in masses)):
                continue
            ions.append((-((part.get("uv") or {}).get("share") or 0.), -(first.get("snr") or 0.), part["retention_time_min"], first["mz"], first.get("polarity") or "+"))
    ions = sorted(ions)[:MOST_ACROSS_IONS]
    seen_signal, seen_ion, inputs = {index: [] for index in range(len(mine))}, {index: [] for index in range(len(ions))}, []
    for name, folder in others.items():
        with Store(folder) as vial:
            names = {_canonical(item.get("smiles")): item.get("name") or item.get("smiles") for item in vial.list("candidate")}
            reaction = (vial.list("reaction") or [{}])[-1]
            inputs.append(f"{name}: " + (" + ".join(str(names.get(_canonical(text), text))[:28] for text in reaction.get("reactants") or []) or "no scheme"))
            sample = (vial.list("analysis") or [{}])[-1].get("sample_id")
            theirs = [(item["ppm"], item.get("multiplicity")) for spectrum in (consult._produced("signal_table", "table", vial, sample) or {}).get("spectra") or []
                      for item in spectrum.get("items") or []]
            for index, (_, ppm, kind) in enumerate(mine):
                if any(abs(other - ppm) <= ACROSS_PPM and (pattern == kind or "m" in (pattern, kind)) for other, pattern in theirs):
                    seen_signal[index].append(name)
            run = _saved_run(vial) if ions else None
            tolerance = float(load_settings(vial).get("mz_tolerance_da", .3)) if run else .3
            for index, (_, _, minutes, mz, polarity) in enumerate(ions):
                for detector in (run or {}).get("detectors", []):
                    if detector["kind"] == "MS" and detector.get("polarity") in (None, polarity) and any(
                            abs(when - minutes) <= ACROSS_MIN for when, _, _ in consult_tools._trace_peaks(*ion_trace(detector, float(mz), tolerance))):
                        seen_ion[index].append(name)
                        break

    def where(names):
        rest = len(others) - len(names)
        return ("in none of the others" if not names else "in every other reaction" if not rest else
                f"also in {', '.join(names)}; not in the other {rest}")
    lines = [f"The batch: {len(others)} other reaction{'' if len(others) == 1 else 's'}, each with its starting materials: " + "; ".join(inputs[:MOST_VIALS])
             + (f"; and {len(inputs) - MOST_VIALS} more" if len(inputs) > MOST_VIALS else "") + "."]
    lines += [f"  1H {ppm:.3f} ({kind}): {where(seen_signal[index])}" for index, (_, ppm, kind) in enumerate(mine)]
    lines += [f"  m/z {mz:.1f}{polarity} at {minutes:.2f} min: {where(seen_ion[index])}" for index, (_, _, minutes, mz, polarity) in enumerate(ions)]
    return lines


def _ties(store, packet, found) -> list[str]:
    """What ties compounds together, made with no model: what the HSQC can show in hydrogens
    (``consult_tools.map_limit``); the units of each starting material in what the app measured and what the steps
    released (``ledger_lines``, the app's own amounts); and the two pieces of each bond cleavage of the main compound
    made in the reaction, each checked against the unclaimed signals and the map (``partners_of``). An independent
    analysis reached two by-products a run had missed by exactly these: they were the two halves of one cleavage of
    the product, in like amounts. Each part is left out where it cannot be made; none stops the sheet."""
    from . import consult, consult_tools
    lines = []
    try:
        limit = consult_tools.map_limit(store, packet)
        if limit:
            lines.append(limit)
    except Exception:
        pass
    try:
        entries = [(item["label"], item["smiles"], (found["amounts"].get(item["id"]) or {}).get("amount")) for item in packet["listed"]]
        ledger = consult_tools.ledger_lines(store, packet, entries)
        if ledger:
            lines += ["Units of each starting material in what the app measured (its own amounts, in the unit of part 2):"] + ["  " + line for line in ledger]
    except Exception:
        pass
    try:
        main = _main_made(store, packet, found)
        if main is not None and consult._predictor() is not None:
            said = consult_tools.partners_of(store, packet, main["label"])
            # each piece by its counts: the shift-by-shift pairs and the cross-peak list behind them are partners_of's
            said = re.sub(r"Predicted C-H pairs in \S+ HSQC \([^)]*\): .*?\. (?=\d+ of \d+ at)", "", re.sub(r" \([^()]*->[^()]*\)", "", said))
            lines += ["  " + line if number else line for number, line in enumerate(said[:TIES_CHARS].splitlines())]
            if len(said) > TIES_CHARS:
                lines.append(f"  (partners_of({main['label']}) gives the rest)")
    except Exception:
        pass
    return lines


def _main_made(store, packet, found) -> dict | None:
    """The listed compound the reaction made that the pieces are worked out for: no starting material, not the medium,
    not one the app calls Not found. A product drawn in the scheme first; then one the app calls Found or Likely, or
    measured an amount of; then the one that joins the most starting materials (a screen draws no product, and the
    coupling product of two substrates stood on its list without a word); the larger amount among equals."""
    from rdkit import Chem

    from . import consult_tools
    from .knowns import _canonical
    reaction = (store.list("reaction") or [{}])[-1]
    inputs = [text for text in dict.fromkeys(reaction.get("reactants") or []) if text and Chem.MolFromSmiles(text) is not None]
    given = {_canonical(text) for text in (reaction.get("reactants") or []) + (reaction.get("reagents") or [])}
    drawn = {_canonical(text) for text in reaction.get("products") or []}

    def amount(item):
        return (found["amounts"].get(item["id"]) or {}).get("amount") or 0.

    def there(item):
        return str(item.get("word") or "").lower() in ("found", "likely")

    def joins(item):
        try:
            return sum(bool(consult_tools._units_held(substrate, item["smiles"], inputs)) for substrate in inputs)
        except Exception:
            return 0
    made = [item for item in packet["listed"] if _canonical(item["smiles"]) not in given and not item.get("background")
            and str(item.get("word") or "").lower() != "not found" and not (found["amounts"].get(item["id"]) or {}).get("medium")
            and Chem.MolFromSmiles(item["smiles"] or "") is not None]
    ranked = sorted(((_canonical(item["smiles"]) not in drawn, not (there(item) or amount(item) > 0), -joins(item), -amount(item)), number, item)
                    for number, item in enumerate(made))
    best = ranked[0] if ranked else None
    # nothing drawn, found or measured: only a compound that joins two starting materials is worth the pieces
    return None if best is None or (best[0][0] and best[0][1] and best[0][2] > -2) else best[2]


def references(store, sample_id, packet=None, table=None) -> list[dict]:
    """The clean samples the chemist measured beside the reaction (timepoints whose role is "starting material") and
    the reference tubes (role "reference": a sibling run's aliquot, an isolated compound; read, never compared), for
    the sheet of another timepoint: ``[{"timepoint" (as the question labels its spectra), "name", "sample_id", "role",
    "candidate_id" (None: not known), "chosen" (the chemist named the compound), "used" (its measured C-H shifts stand
    in for predicted ones in the comparison, ``tubes.references``), "solvent", "same_solvent", "signals": [{"ppm",
    "multiplicity", "couplings_hz", "relative" (area over the largest), "here": [ids of this sample's signals within
    ``REFERENCE_PPM``, same solvent only]}], "count"}]``. Signals are the reference tube's typed 1H items without the
    solvent's, the largest ``MOST_REFERENCE``. Nothing is judged here: both are measurements, shown side by side."""
    from . import signal_table, tubes
    from .processed_spectra import effective_experiment
    from .processing import normalize_solvent

    every = tubes.tubes(store) + tubes.reference_tubes(store)
    roles = {tube["sample_id"]: tube["role"] for tube in every}
    if roles.get(sample_id) == "starting material":
        return []
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    experiments = {experiment["id"]: experiment for experiment in store.list("experiment")}
    spoken = {}
    for spectrum in (packet or {}).get("spectra") or []:
        if spectrum.get("experiment_id") in experiments:
            spoken.setdefault(experiments[spectrum["experiment_id"]].get("sample_id", own), spectrum.get("timepoint"))
    kept = {record["sample_id"]: record for record in store.list(tubes.REFERENCE)}
    mine = ((table or {}).get("spectra") or [{}])[0]
    found = []
    for tube in every:
        if tube["role"] not in ("starting material", tubes.REFERENCE_ROLE) or tube["sample_id"] == sample_id:
            continue
        saved = ((signal_table.table(store, tube["sample_id"]) or {}).get("spectra") or [None])[0]
        try:
            if saved is not None:
                items, solvent = [item for item in saved["items"] if not item.get("owner")], saved.get("solvent")
            else:   # a tube the analysis made no table of: its 1H spectrum typed here, less the solvent's windows
                proton = next((effective_experiment(store, experiment) for experiment in tube["experiments"]
                               if experiment["dimension"] == 1 and experiment["isotopes"] == ["1H"]), None)
                if proton is None:
                    continue
                solvent = normalize_solvent(proton.get("solvent") or proton.get("metadata", {}).get("solvent"))
                windows = tubes.known_windows(solvent, (store.list("reaction") or [{}])[-1])
                items = [item for item in signal_table.items_of(store, proton)[0] if not any(low <= item["ppm"] <= high for low, high in windows)]
        except Exception:   # a reading beside the sheet: a spectrum that cannot be typed is left out, the rest stands
            continue
        largest = max((item.get("area") or 0. for item in items), default=0.) or 1.
        same = not solvent or not mine.get("solvent") or solvent == mine.get("solvent")
        shown = sorted(sorted(items, key=lambda item: -(item.get("area") or 0.))[:MOST_REFERENCE], key=lambda item: -item["ppm"])
        found.append({"timepoint": spoken.get(tube["sample_id"]) or tube["role"], "name": tube["name"], "sample_id": tube["sample_id"], "role": tube["role"],
                      "candidate_id": (kept.get(tube["sample_id"]) or {}).get("candidate_id") or tube.get("compound_id"),
                      "chosen": bool(tube.get("compound_id")), "used": tube["sample_id"] in kept, "solvent": solvent, "same_solvent": same,
                      "count": len(items),
                      "signals": [{"ppm": item["ppm"], "multiplicity": item.get("multiplicity"), "couplings_hz": item.get("couplings_hz") or [],
                                   "relative": round((item.get("area") or 0.) / largest, 2),
                                   "here": [other["id"] for other in mine.get("items") or [] if abs(other["ppm"] - item["ppm"]) <= REFERENCE_PPM] if same else []}
                                  for item in shown]})
    return found


def _reference_lines(found) -> list[str]:
    """Each reference spectrum in one line: whose sample it is, how many signals it has, which of this sample's
    signals stand at the shifts of its largest, and at which of those this sample has none. Its patterns and areas are
    left to stack_1h and list_peaks: with seven tubes they were the sheet's largest part, and no reply cited one."""
    name, lines = found["labels"], []
    candidates = found["names"]
    for entry in found["references"]:
        key = entry["candidate_id"]
        whose = ("" if entry.get("role") == "reference" else
                 f", sample of {name.get(key, '')} {candidates.get(key, '')}".rstrip() + (" (the chemist's choice)" if entry["chosen"] else " (as the app read the tube)")
                 if key else "")   # a tube the app did not tie to a listed compound: its name says what it is
        # the timepoint's own label holds the tube's name where the question gives it so ("T8 (reference: ..., not compared)")
        said = f"  {entry['timepoint']}" + ("" if entry["name"] in str(entry["timepoint"]) else f" \"{entry['name']}\"") + f"{whose}, {entry['count']} signals"
        if not entry["same_solvent"]:
            said += f", in {entry['solvent'] or 'a solvent not named'}, another solvent than this sample: not compared"
        elif entry["signals"]:   # the patterns and areas name the compound (a tert-butyl singlet beside a para doublet pair)
            said += ": " + "; ".join(f"{signal['ppm']:.3f} {signal['multiplicity'] or '?'} {signal['relative']:.2g} "
                                     + ("/".join(signal["here"]) if signal["here"] else "-") for signal in entry["signals"])
        if entry["used"] and key:
            said += f"; its measured C-H shifts replace predicted ones for {name.get(key, 'that compound')}"
        lines.append(said)
    return lines


def lc_annotations(store, sample_id) -> dict:
    """What the chemist marked on the timepoint's LC-MS run in the LC viewer: ``{"assigned": [{"minutes", "mz",
    "candidate_id"}], "integrated": [{"channel" ("254 nm"), "apex", "start", "end", "area" (mAU x s), "share" (of the
    peak areas outside the zones; None inside one), "by"}]}``: the peaks a point of the chemist's bounds (the others of a
    saved integration are the app's own and are left out). An assignment is the ``assignment`` record on the run (a compound given to an LC peak); the
    integrated peaks are those of each trace's saved ``lc-integration``. Read as they are: nothing here changes a
    word or an amount of the app."""
    from . import lc_integration, lc_table, lcms
    from .providers import load_settings

    settings = load_settings(store)
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    runs = [(SETTINGS_RUN, settings)] if sample_id == own and settings.get("lcms_source") else []
    runs += [(record["id"], record) for record in store.list("lcms-run", sample_id=sample_id)]
    found = {"assigned": [], "integrated": []}
    for run_id, saved in runs:
        for item in store.list("assignment", experiment_id=run_id):
            if "minutes" in (item.get("peak") or {}):
                found["assigned"].append({"minutes": float(item["peak"]["minutes"]), "mz": item["peak"].get("mz"), "candidate_id": item["candidate_id"]})
        states = store.list("lc-integration", experiment_id=run_id)
        if not states:
            continue
        try:
            run = lcms.saved_run(saved, store.read_artifact(saved["lcms_traces"]) if saved.get("lcms_traces") else None)
            named = dict(lc_table.choices(run))
        except Exception:   # a run kept without its traces: its integration cannot be measured again, the assignments stand
            continue
        for state in states:
            try:
                time, signal, _ = lc_table.trace_of(run, state["channel"])
                peaks = lc_integration.peaks(time, signal, state["value"], run["run"].get("zones"))
            except Exception:
                continue
            found["integrated"] += [{"channel": named.get(state["channel"]) or str(state["channel"]).replace("array ", ""), "apex": float(peak["apex"]),
                                     "start": float(peak["start"]), "end": float(peak["end"]), "area": float(peak["area"]), "share": peak["share"],
                                     "by": peak["by"]} for peak in peaks if peak["by"] == "chemist"]   # the others of that trace are the app's own
    return found


def _measured(store, sample_id, packet, found) -> list[str]:
    """The measurements every analysis asks for first, made once per analysis (``KIND``, by the store's revision): what
    each standard window could hide (``consult_tools.upper_bound``), and for each isomer test that did not decide, the
    multiplet at its place fitted with two to four couplings (``consult_tools.fit_multiplet``, ``FIT_SECONDS`` each)."""
    from . import consult_tools

    kept = (store.list(KIND, id=sample_id) or [None])[-1]
    if kept and kept.get("revision") == store.revision:
        return kept["lines"]
    proton = next((spectrum for spectrum in packet["spectra"] if spectrum["isotopes"] == ["1H"]), None)
    lines = []
    if proton is not None:
        for high, low, what in BOUND_WINDOWS:
            try:
                said = consult_tools.upper_bound(store, packet, proton["label"], low, high).splitlines()
                lines.append(f"{high:g} to {low:g} ppm ({what}): {said[0].split(': ', 1)[1]} {said[2]}")
            except ValueError as error:   # no amounts in this spectrum, or the window lies outside it
                lines.append(f"{high:g} to {low:g} ppm ({what}): not measured ({error})")
        items = {item["id"]: item for spectrum in (found["table"] or {}).get("spectra", []) for item in spectrum.get("items", [])}
        tests = {(str(test.get("place")), str(test.get("item"))): test for compound in (found["claims"] or {}).get("compounds", [])
                 for test in compound.get("tests") or [] if test.get("outcome") is None and test.get("item") in items}
        for test in list(tests.values())[:MOST_FITS]:
            low, high = sorted(items[test["item"]]["range_ppm"])
            try:
                said = consult_tools.fit_multiplet(store, packet, proton["label"], low - .01, high + .01, 1, 2, 4, seconds=FIT_SECONDS).splitlines()
                lines += [f"Multiplet {test['item']} at {items[test['item']]['ppm']:.3f} ppm (the test that did not decide: {test.get('text') or test.get('place')}), "
                          "fitted as one first-order multiplet:"] + [f"  {line}" for line in said[1:]]
            except ValueError as error:
                lines.append(f"Multiplet {test['item']}: not fitted ({error})")
    store.put(KIND, {"id": sample_id, "revision": store.revision, "lines": lines})
    return lines


def _id_runs(ids) -> str:
    """Row ids (H35, H36, ...) with three or more consecutive numbers written as a run (H35-H41), then the other ids as
    given: rows are numbered by shift, so a crowded region's partners are runs."""
    numbers = sorted({int(given[1:]) for given in ids if re.fullmatch(r"H\d+", given)})
    runs, start = [], None
    for at, number in enumerate(numbers):
        start = number if start is None else start
        if at + 1 == len(numbers) or numbers[at + 1] != number + 1:
            runs += [f"H{start}-H{number}"] if number - start >= 2 else [f"H{value}" for value in range(start, number + 1)]
            start = None
    return ", ".join(runs + [given for given in ids if not re.fullmatch(r"H\d+", given)])


def _ch_lines(found, links) -> list[str]:
    """Part 3b, the C-H table, shorter than ``connectivity.lines`` (map_table gives that whole): a row only compounds
    the app decided claim, with no claim contradicted, is one entry on its compound's line (row, 1H / 13C); every
    other row is whole: every COSY partner, by id, runs of rows as ranges (``_id_runs``); its HMBC carbons once each (a
    carbon read again within ``SAME_CARBON_PPM`` of the last is the same one); a contradicted claim marked, its reason
    in part 1b."""
    if not links:
        return ["No HSQC for this sample: no C-H table."]
    name = found["labels"]
    decided = {name[key] for key, block in (found["evidence"] or {}).items() if key in name and block and not block.get("undecided")}
    against = {(entry["row"], entry["label"]) for entry in links.get("contradictions") or []}
    settled, lines = {}, []
    for row in sorted(links["rows"], key=lambda row: -row["h"]):
        place = f"{row['h']:.2f} / {row['c']:.1f}"
        if row["claimed"] and set(row["claimed"]) <= decided and not any((row["id"], label) in against for label in row["claimed"]):
            settled.setdefault(row["claimed"][0], []).append(f"{row['id']} {place}")
            continue
        claimed = [label + (" (CONTRADICTED, part 1b)" if (row["id"], label) in against else "") for label in row["claimed"]]
        cosy = list(dict.fromkeys(partner.split()[0] for partner in row["cosy"]))   # a signal's id once (part 3 has its shift)
        carbons = []
        for carbon in row["hmbc"]:
            if not carbons or abs(carbon - carbons[-1]) > SAME_CARBON_PPM:
                carbons.append(carbon)
        lines.append(f"  {row['id']} {place} {row['kind'].replace('CH or CH3', 'CH/CH3')}"
                     + (f" on {row['signal']} ({row['size']})" if row["signal"] else " on no 1H signal")
                     + (f"; COSY {_id_runs(cosy)}" if cosy else "")
                     + (f"; HMBC {', '.join(f'{c:g}' for c in carbons)}" if carbons else "")
                     + (f"; sign ambiguous (lobe of {row['twin']})" if row.get("twin") else "")
                     + ("; claimed by " + "; ".join(claimed) if claimed else "; unclaimed")
                     + (f"; residue table: {row['residue']}" if row.get("residue") and not claimed else ""))
    return lines + [f"  {label} {found['names'].get(next((key for key, given in name.items() if given == label), ''), '')} (decided by the app): "
                    + "; ".join(rows) for label, rows in settled.items()]


def _balance_lines(record: dict | None) -> list[str]:
    """The balance record in the sheet's lines: the unit and whether amounts are more than ratios, each region's
    hydrogens, and each input with what was charged and found, those that do not close first and the largest shortfall
    first among them."""
    if not record:
        return ["The app kept no balance for this sample (it needs a 1H spectrum and a compound to count against): make one first."]
    unit = record.get("unit") or {}
    lines = [f"Unit: one H of {unit.get('name') or 'the unit compound'} = 1 ({unit.get('by') or 'chosen by the app'}); "
             + (f"its amount is known ({unit.get('mmol_text') or unit.get('mmol')}), so amounts are absolute." if record.get("absolute") else
                "its amount is not known, so every amount is a ratio to it and no input can be said to be used up in mmol.")]
    regions = record.get("hydrogen") or []
    if regions:
        lines.append("Hydrogens by region (measured against what the listed compounds claim there):")
        lines += ["  " + (entry.get("sentence") or f"{max(entry['region']):.1f} to {min(entry['region']):.1f} ppm ({entry.get('label') or 'region'}): "
                          f"measured {entry['measured']:.3g} H, claimed {entry['claimed']:.3g} H: {entry['status']}") for entry in regions]
    inputs = record.get("inputs") or []
    if inputs:
        rank = lambda entry: (entry["status"] == "closes", OPEN_STATUS.index(entry["status"]) if entry["status"] in OPEN_STATUS else 0,   # noqa: E731
                              -abs(entry.get("shortfall") or 0.))
        lines.append("Inputs (each thing charged against what is found of it and of what was made from it), those that do not close first:")
        notes, unknown = {}, []
        for entry in sorted(inputs, key=rank):
            if entry["status"] == "no structure":   # nothing to follow: named once, together
                unknown.append(entry["name"].strip())
                continue
            said = entry.get("sentence")
            if not said:
                charged = (entry.get("charged") or {}).get("text") or "no amount given"
                said = (f"charged {charged}; found {entry['found']:.3g}" if entry.get("found") is not None else f"charged {charged}") \
                    + (f"; short by {entry['shortfall']:.3g} ± {entry.get('error') or 0.:.2g} ({entry.get('basis')})" if entry.get("shortfall") else "")
            # a caveat the balance repeats on every input it touches is said once, below, and marked by its number
            for note in re.findall(r" ?\((?:Against|Its total)[^()]*(?:\([^()]*\)[^()]*)*\)", said):
                said = said.replace(note, f" [{notes.setdefault(note.strip(), len(notes) + 1)}]")
            prefix = f"{entry['name']}: "
            lines.append(f"  {entry['name']} ({entry['role']}): {entry['status']}. {said[len(prefix):] if said.startswith(prefix) else said}")
        if unknown:
            lines.append(f"  No structure known, so not followed: {'; '.join(unknown)}")
        lines += [f"  [{number}] {note.strip('()')}" for note, number in notes.items()]
    return lines


def _signal_lines(found) -> list[str]:
    """Every signal of the typed table as one line: id, shift, pattern with couplings, hydrogens, and who has it (a
    known owner, the listed compounds that claim it and how, or the group of unclaimed signals it stands in)."""
    name = found["labels"]
    claimed = {}
    for compound in (found["claims"] or {}).get("compounds", []):
        for item in compound.get("items") or []:
            claimed.setdefault(item["item"], []).append(f"{name.get(compound['candidate_id'], '?')} ({item.get('how')}{'' if item.get('own') else ', shared'})")
    grouped = {item: group["id"] for group in found["groups"] for item in group.get("items") or []}
    lines = []
    for spectrum in (found["table"] or {}).get("spectra", []):
        items = sorted(spectrum.get("items") or [], key=lambda item: -item["ppm"])
        lines.append(f"{len(items)} signals of the 1H spectrum ({spectrum.get('solvent') or 'solvent not named'}, {spectrum.get('frequency_mhz') or '?'} MHz): "
                     "id, shift, pattern (J in Hz), size (hydrogens in the unit, or % of the largest signal no known owns), then who has it (open: no listed compound claims it; G: its group in part 5); "
                     "signals a known owns (solvent, water, a satellite or foot) are listed by owner at the end")
        shown = sorted(sorted(items, key=lambda item: -(item.get("area") or 0.))[:MOST_SIGNALS], key=lambda item: -item["ppm"])
        owned = {}
        for item in shown:
            js = ", ".join(f"{j:.1f}" for j in item.get("couplings_hz") or [])
            size = f"{item['hydrogens']:.3g} H" if item.get("hydrogens") is not None else f"{max(100 * (item.get('relative') or 0.), .01):.2g} %"
            owner = item.get("owner")
            if owner:   # explained already: said by owner, each signal by id and shift (every signal ends explained, none dropped)
                owned.setdefault(f"{owner['kind']}: {owner['name']}", []).append(f"{item['id']} {item['ppm']:.3f} ({size})")
                continue
            who = ("claimed by " + ", ".join(claimed[item["id"]]) if item["id"] in claimed
                   else f"open ({grouped[item['id']]})" if item["id"] in grouped else "open")
            lines.append(f"  {item['id']} {item['ppm']:.3f} {item.get('multiplicity') or '?'}" + (f" ({js})" if js else "") + f"; {size}: {who}")
        lines += [f"  {who}: {', '.join(said)}" for who, said in owned.items()]
        if len(items) > len(shown):
            lines.append(f"  and {len(items) - len(shown)} smaller signals (list_peaks and read_trace show them)")
    return lines or ["The app kept no table of signals for this sample."]


def _labelled(text: str, found) -> str:
    """``text`` with each listed compound's name given by its label (C4), where the sheet defines the label on the
    compound's own line: in a crude's evidence and balance lines the names ran to 40 characters and recurred dozens of
    times. Names under eight characters stay, the longest are replaced first (one may hold another)."""
    if "_names" not in found:
        found["_names"] = [(re.compile(re.escape(full) + r"(?![\w-])"), found["labels"][key])
                           for key, full in sorted(((key, full) for key, full in (found.get("names") or {}).items() if key in found["labels"] and len(full or "") >= 8),
                                                   key=lambda entry: -len(entry[1]))]
    for pattern, label in found["_names"]:
        text = pattern.sub(label, text)
    return text


def _compound_lines(store, found) -> list[str]:
    """The listed compounds with the app's word and amount, their families, and the tests between look-alikes: those
    that did not decide first (work to do), then those that did (settled)."""
    from . import consult
    from .tubes import amount_text

    name, words = found["labels"], consult._words(store)
    candidates = {candidate["id"]: candidate for candidate in store.list("candidate")}
    basis = {compound["candidate_id"]: compound for compound in (found["claims"] or {}).get("compounds", [])}
    lines = []
    from .result_text import WORDS
    def undecided(key):   # what a model is to judge stands first: the evidence table's own flag, else the word
        block = found["evidence"].get(key)
        return 0 if (block["undecided"] if block and "undecided" in block else
                     (words.get(key) or "") in (WORDS["tentative"], WORDS["apart"], WORDS["lcms"], "")) else 1

    for key, label in sorted(name.items(), key=lambda entry: (undecided(entry[0]), int(entry[1][1:]))):
        row, held = found["amounts"].get(key), basis.get(key) or {}
        areas = (held.get("areas") or {}).get("agree")
        block = found["evidence"].get(key)
        if block and not block.get("undecided"):   # decided by the app (Found, Not found): its word and its amount or bound, no more
            amount = block.get("amount") or {}
            lines.append(f"  {label} {candidates[key].get('name') or ''}: {block['word']}" + _labelled(
                (f"; amount {amount['value']:g}" + (f" per {amount['against']}" if amount.get("against") else "") if amount.get("value") is not None else "")
                + (f"; {block['bound']}" if block.get("bound") else ""), found))
            continue
        # its evidence in the lines its owner writes (word and why, seen and not seen with limits, bound and amount): not said again here
        said = consult._produced("evidence_table", "lines", block) if block else None
        lines.append(f"  {label} {candidates[key].get('name') or ''} ({candidates[key].get('smiles') or 'no structure'})" + ("" if said else (
            f": {words.get(key) or 'not compared'}" + (f"; amount {amount_text(row)}" if row and row.get("amount") else "")))
            + (f"; {BASIS.get(held.get('basis'), held.get('basis'))}" if held.get("basis") else "")
            + (", areas per hydrogen agree" if areas else ", areas per hydrogen disagree" if areas is False else ""))
        given = candidates[key].get("name") or ""   # the block's first line names the compound again: said once, on the line above
        said = [text[len(given) + 2:] if given and text.startswith(given + ": ") else text for text in said or []]
        if said and "shared with" in said[0]:   # its first line says with whom already
            said = [said[0]] + [re.sub(r"(?: \| )?shares signals with [^|]*$", "", text).strip(" |") for text in said[1:]]
        lines += [f"    {_labelled(text, found)}" for text in said if text]
    for family in found["families"]:
        row = found["amounts"].get(family["id"])
        lines.append(f"  Family {family['name']}: its members {', '.join(name.get(member, '?') for member in family['members'])} are one compound drawn flat"
                     + (f"; together {amount_text(row)}" if row and row.get("amount") else ""))
    js = lambda values: ", ".join(f"{j:.1f}" for j in values or []) or "none read"   # noqa: E731
    for family in (found["claims"] or {}).get("families") or []:   # the coupling sets of a diastereomer family, side by side
        held = family.get("couplings")
        if not held:
            continue
        lines.append(f"  Couplings of {held.get('proton') or 'the diagnostic hydrogen'}, {held.get('outcome') or 'not assigned'}: {held.get('text') or ''}".rstrip(": "))
        lines.append("    predicted for each member: " + "; ".join(
            f"{name.get(member, '?')}{' (' + entry['label'] + ')' if entry.get('label') else ''} J {js(entry.get('j_hz'))} Hz, {entry.get('large', '?')} large"
            for member, entry in (held.get("predicted") or {}).items()))
        lines.append("    measured for each signal set: " + "; ".join(
            f"{entry.get('item') or key} J {js(entry.get('j_hz'))} Hz, {entry.get('large', '?')} large" for key, entry in (held.get("measured") or {}).items()))
        rms, measured = held.get("rms") or {}, held.get("measured") or {}
        if rms.get("best") is not None:
            pairs = ", ".join(f"{(measured.get(key) or {}).get('item') or key} as {name.get(member, '?')}" for key, member in (held.get("pairing") or {}).items())
            lines.append(f"    the best pairing ({pairs}) leaves {rms['best']:.2g} Hz, the swapped one {rms.get('swapped', float('nan')):.2g} Hz: a margin of "
                         f"{held.get('margin', float('nan')):.2g} Hz against the method's error of {held.get('error', float('nan')):.2g} Hz. Judge the pairing yourself.")
    tests = {}
    for compound in basis.values():
        for test in compound.get("tests") or []:
            tests.setdefault((frozenset(test.get("members") or []), str(test.get("place")), str(test.get("item"))), test)   # said once, not per member
    for decided in (False, True):
        said = []
        for test in tests.values():
            if (test.get("outcome") is not None) == decided:
                among = ", ".join(sorted(name.get(member, "?") for member in test.get("members") or []))
                said.append(f"  {'Settled, not to be asked again' if decided else 'To do: this test did not decide'} ({among}): {test.get('text') or test.get('place')}"
                            + (" → " + (", ".join(name.get(key, "?") for key in ([test["outcome"]] if isinstance(test["outcome"], str) else test["outcome"]))
                                        or "neither") if decided else ""))
        lines += said[:MOST_TESTS] + ([f"  and {len(said) - MOST_TESTS} more tests {'settled' if decided else 'that did not decide'}"] if len(said) > MOST_TESTS else [])
    return lines


def _group_lines(found) -> list[str]:
    size = lambda group: group.get("size") if group.get("size") is not None else group.get("relative") or 0.   # noqa: E731
    lines = []
    for group in sorted(found["groups"], key=lambda group: -size(group))[:MOST_GROUPS]:
        places = ", ".join(f"{ppm:.3f} ({kind})" for ppm, kind in zip(group.get("ppm") or [], group.get("multiplicity") or []))
        hits = "; ".join(f"{hit['name']} ({hit['source']}, score {hit['score']:.2g}, shifts {hit['agrees']['shifts']})" for hit in (group.get("lookup") or [])[:2])
        lines.append(f"  {group['id']}: {places}" + (f"; hydrogens {group['ratio']}" if group.get("ratio") else "")
                     + (f"; {group['size']:.3g} per hydrogen in the unit" if group.get("size") is not None else "")
                     + (f"; lookup: {hits}" if hits else ""))
    if len(found["groups"]) > MOST_GROUPS:
        lines.append(f"  and {len(found['groups']) - MOST_GROUPS} smaller groups")
    return lines


def _chemist_notes(annotations, minutes, name, taken=None) -> str:
    """What the chemist marked at one retention time, as the end of that component's line: " · assigned by the
    chemist: C3 · integrated by the chemist: 254 nm, 23 % of the peak areas". ``taken`` collects what was said."""
    said = []
    for item in annotations.get("assigned") or []:
        if abs(item["minutes"] - minutes) <= SAME_MIN:
            said.append(f"assigned by the chemist: {name.get(item['candidate_id'], 'a structure no longer listed')}" + (f" (at m/z {item['mz']:.1f})" if item.get("mz") else ""))
            if taken is not None:
                taken.append(id(item))
    for peak in annotations.get("integrated") or []:
        if abs(peak["apex"] - minutes) <= SAME_MIN:
            size = f"{100 * peak['share']:.3g} % of the peak areas" if peak.get("share") is not None else "inside the injection or wash zone"
            said.append(f"integrated by the chemist: {peak['channel']}, {size} ({peak['area']:.4g} mAU·s, {peak['start']:.2f} to {peak['end']:.2f} min)")
            if taken is not None:
                taken.append(id(peak))
    return "".join(f" · {part}" for part in said)


def _lcms_lines(table: dict, annotations=None, name=None) -> list[str]:
    """The LC-MS table inside ``LCMS_CHARS``: the components with a listed compound's ion or a UV peak (those the app
    calls seen first, then by UV share), then the major ions nothing matches, the largest first (by UV share, then as
    the table orders them), each in its owner's line; and one line saying what was left out and where it is. Whole,
    the table was longer than the rest of the sheet on a run of thirty components.

    A component the chemist assigned or integrated (``lc_annotations``) carries that at the end of its line, beside the
    app's own match, and stands first: the budget never drops it. An annotation at a time where the table has no
    component is a line of its own."""
    share = lambda entry: entry.get("uv_share") or 0.   # noqa: E731
    annotations, name, taken = annotations or {}, name or {}, []
    marked = {id(part): _chemist_notes(annotations, part["minutes"], name, taken) for part in table.get("components") or []}
    wanted = [part for part in table.get("components") or [] if part.get("listed") or share(part) or marked[id(part)]]
    wanted.sort(key=lambda part: (not marked[id(part)], not any(match.get("seen") for match in part.get("listed") or []), -share(part)))
    open_ions = sorted(table.get("unmatched") or [], key=lambda entry: -share(entry))
    lines, used, shown = [], 0, [0, 0]
    loose = [item for item in (annotations.get("assigned") or []) + (annotations.get("integrated") or []) if id(item) not in taken]
    for minutes in sorted({round(item.get("minutes", item.get("apex")), 2) for item in loose}):
        lines.append(f"  {minutes:.2f} min · no component of the app's table here{_chemist_notes(annotations, minutes, name)}")
        used += len(lines[-1])
    for place, entries, head in ((0, wanted, ""), (1, open_ions, "  Major ions no listed compound matches (a real peak in the ion's own trace):")):
        for entry in entries:
            said = f"  {'  ' if place else ''}{entry.get('line') or _said(entry)}{marked.get(id(entry), '')}"
            if not marked.get(id(entry)) and used + len(said) > LCMS_CHARS * (.6 if place == 0 and open_ions else 1.):   # the unmatched ions keep their share of the room
                break
            lines += ([head] if place and not shown[1] else []) + [said]
            used += len(said)
            shown[place] += 1
    left = len(table.get("components") or []) - shown[0], len(open_ions) - shown[1]
    if left[0] or left[1]:
        lines.append(f"  Not shown here: {left[0]} component{'' if left[0] == 1 else 's'} (those without a listed compound's ion or a UV peak, and the "
                     f"smallest) and {left[1]} unmatched ion{'' if left[1] == 1 else 's'}; list_components, extract_ion_trace and mass_spectrum give them.")
    return lines


def text(store, sample_id, packet=None) -> str:
    """The sheet as both Claude modes are given it, after the comparison."""
    found = data(store, sample_id, packet)
    lines = ["THE SHEET (the app's own reading of this sample, made with no model, in the order the work goes. Its words and amounts are a "
             "starting point to check, not evidence. Balance each input and region and hunt down what is missing, the largest first; a line "
             "that closes and a test that is settled are not worked again.)", ""]
    info = new_information(store)
    if info["added"]:   # spectra came after an analysis with Claude: what it concluded, then what is new
        lines += _continued_lines(store, found, info)
    notes = found["annotations"]
    if found["references"] or notes["assigned"] or notes["integrated"]:
        lines += [THEIRS, ""]
    lines += ["1. QUALITY AND NOISE (what each spectrum can be trusted for)"] + (found["quality"] or ["no quality record: the sample was analyzed before the check existed"])
    from . import connectivity
    links = found.get("connectivity") or {}
    against = connectivity.contradiction_lines(links)
    if against:
        lines += ["", "1b. CLAIMS THE DATA CONTRADICT (the edited HSQC's sign rules out these cross-peaks the comparison credited: each "
                      "says only that this cross-peak is not that compound's; whether the compound stands is judged on the rest, and "
                      "an axis referenced on it is suspect)"] + against
        named = {entry["name"].lower() for entry in links["contradictions"]}
        resting = [line.split(":")[0] for line in found["quality"] if "referenced on" in line.lower() and any(name in line.lower() for name in named)]
        if resting:   # part 1 gives each line in full
            lines.append(f"  The referencing of {', '.join(resting)} (part 1) rests on a compound above.")
    balance = _balance_lines(found["balance"])   # its first line names the unit compound in full
    lines += ["", "2. BALANCE"] + balance[:1] + [_labelled(line, found) for line in balance[1:]]
    lines += ["", "3. EVERY SIGNAL ABOVE THE NOISE"] + _signal_lines(found)
    if links.get("error"):
        lines += ["", f"3b. C-H TABLE FROM THE 2D MAPS: could not be made ({links['error']})"]
    elif links:
        lines += ["", "3b. C-H TABLE FROM THE 2D MAPS (every HSQC cross-peak: 1H / 13C, CH/CH3 against CH2 by the edited map's sign, "
                      "the 1H signal it stands on, its COSY partners (rows, H35-H38 a run of rows, then signals with no carbon), "
                      "its HMBC carbons, and who claims it; the rows of decided compounds at the end. "
                      "Follow an unclaimed row through its partners: a set of rows nobody claims is a compound nobody drew. "
                      f"Maps read: {', '.join(links['maps'])})"] + _ch_lines(found, links)
    if found["references"]:
        lines += ["", f"REFERENCE SPECTRA, MEASURED BY THE CHEMIST ON CLEAN SAMPLES AND REFERENCE TUBES (1H; each tube's largest signals: "
                      f"shift, pattern, area over its largest, and this sample's signals within {REFERENCE_PPM:g} ppm by id, - for none; a "
                      "reference tube holds what its name says, never compared; what a shared shift means is yours to judge)"] + _reference_lines(found)
    lines += ["", "4. LISTED COMPOUNDS, FAMILIES AND TESTS (undecided ones first, with their evidence: yours to judge; a decided one in a line, "
                  "its word and amount or bound; a test tells compounds apart where their predicted signals differ)"]
    from .shift_error import SHEET_NOTE
    lines += ["  " + SHEET_NOTE] + _compound_lines(store, found)
    if found["groups"]:
        lines += ["", f"5. SIGNALS NO LISTED COMPOUND CLAIMS, GROUPED, THE LARGEST FIRST ({len(found['groups'])} groups: equal areas per hydrogen and a shared "
                      "coupling make a group; a lookup hit is a proposal to test, never a result)"] + _group_lines(found)
    else:
        lines += ["", "5. SIGNALS NO LISTED COMPOUND CLAIMS: none grouped"]
    if found["suggestions"]:
        lines += ["", "SUGGESTED BY THE APP, NOT LISTED (not compared with the spectra until kept; keep one by naming its label)"]
        lines += suggestion_lines(found["suggestions"])
    table = found["lcms"]
    if table.get("components") or table.get("unmatched"):   # the run by component, with the listed compounds each ion matches
        lines += ["", "6. LC-MS, BY COMPONENT (retention time, UV, ions, and the listed compounds its ions match with the adduct: \"seen\" is the "
                      "app's rule for a mass (a parent ion, or with none a group's in-source fragment at S/N 25: \"seen as the fragment\"), "
                      "\"a clue only\" a weak or shared fragment or a lone adduct. Formulas use the flask's elements alone and do not use the "
                      "isotope pattern of Cl or Br: a count of fitting formulas is no evidence.)"] + _lcms_lines(table, notes, found["labels"])
    else:
        lines += ["", "6. LC-MS COMPONENTS"] + (found["components"] or [NO_LCMS]) + _lcms_lines({}, notes, found["labels"])
    lines += ["", "7. MEASURED ALREADY (what a careful analysis asks first; in the unit above)"] + (
        [BOUND_SAID.sub(BOUND_SHORT, line) for line in found["measured"]] or ["nothing: no 1H spectrum"])
    if found.get("ties"):
        lines += ["", "8. WHAT TIES COMPOUNDS TOGETHER (bookkeeping, no evidence by itself: one bond cleavage makes its two pieces in "
                      "equal amounts; a starting material's units add up to what was charged)"] + found["ties"]
    if found.get("batch"):
        lines += ["", BATCH_HEAD + " (this reaction's open signals and ions in the other reactions analyzed with it: what is there only "
                      "where two starting materials meet is their product's; what is in every vial belongs to the medium or the catalyst. "
                      "signal_across_vials and ion_across_vials measure any one of them)"] + found["batch"]
    return "\n".join(lines)
