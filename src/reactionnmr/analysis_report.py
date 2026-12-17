"""The Analysis's one report: what Claude submits once at the end of its work, in the form the independent analysts
wrote (``report.json``) with sets and absent compounds as lists of their own, and how the app keeps it.

The report is the result: the model writes one structured report, the app's rows are built from it, and the rule's
word is shown beside it as a second opinion that never overrides it. The app then checks the report against the
signal ledger, and the run goes on while signals stay open (``closing``).

Why: compounds a report recorded (water, residual chloroform, acetone, ethyl acetate, dichloromethane, an internal
standard) never became rows while solvents and standards were recorded and not listed.

``SUBMIT_TOOL`` is the tool the model calls; ``keep`` checks a submitted report and saves it as the record the window
reads (``detailed.KIND``), lists every compound it records that is not listed yet (solvents, water and the standard
included) and so makes the report's word and amount lead in every row (``detailed.reading`` and
``detailed.lead_result`` read it). The word of each compound and set is the app's, by one rule from the kinds of
evidence it rests on and the report's assignments (``rule_word``); Claude's own word is kept beside it. ``read_entry``
checks one entry, ``_read`` the whole report.
"""
from __future__ import annotations

import re

from . import detailed

CONFIDENCES = detailed.CONFIDENCES + ("absent",)
OWNER_KINDS = ("solvent", "residue", "13C satellite", "artifact", "unexplained")   # an owner that is no compound of the report
EXPLAINED, UNEXPLAINED, CONTESTED = "explained", "unexplained", "contested"   # how a ledger row ended (``detailed.still_open`` reads "explained")
# The kinds of evidence a compound or set rests on, the fixed list ``rule_word`` reads.
KINDS = ("own_1h_multiplets", "h_ratio", "hsqc", "hmbc_or_cosy", "roesy_or_noesy", "c13_lines", "f19_or_p31", "mass_major_ion",
         "second_tube_same_ratio", "reference_spectrum")
# Kinds that are one family for "two independent kinds": HSQC counts as 1H: a compound's own
# multiplets, their hydrogen ratio, the HSQC carbons under them and the same signals in a second tube are one kind.
ONE_H = ("own_1h_multiplets", "h_ratio", "hsqc", "second_tube_same_ratio")
# A name that says its structure is not established: such an entry is an unknown, not a compound drawn as a stand-in
# (5 of 37 entries of the two newest runs; 3 were compounds the analyst showed absent). Grease has no one structure and
# is drawn as one by the app itself (``common_impurities``), so a name with "grease" stays a compound.
NOT_ESTABLISHED = re.compile(r"drawn as|unnamed|unassigned|no structure|candidate for", re.IGNORECASE)
EDIT_REPORT = ("Change report.json with run_python and submit it again by name (submit_report with file \"report.json\"); "
               "do not type the report into submit_report.")   # ends every reply to a report (plan 1.1)

_TEXT = {"type": "string"}
_CONFIDENCE = {"type": "string", "enum": list(detailed.CONFIDENCES),
               "description": "Your word for it. The word shown is the app's, from rests_on and the assignments; yours is kept "
                              "beside it."}
_RESTS_ON = {"type": "array", "items": {"type": "string", "enum": list(KINDS)},
             "description": "The kinds of evidence that agree with this structure ([] for none): own_1h_multiplets (its own 1H "
                            "multiplets, multiplicities and couplings as the structure requires), h_ratio (areas of two or more "
                            "own signals in its hydrogen ratio, within 15 %), hsqc, hmbc_or_cosy, roesy_or_noesy (through-space "
                            "ROE or NOE cross-peaks fitting its 3D geometry), c13_lines, f19_or_p31, "
                            "mass_major_ion (a mass with a major ion peak: a parent ion, or a group's in-source fragment where no parent ion "
                            "is clear), second_tube_same_ratio (the same signals in another "
                            "tube, in the same ratio), reference_spectrum (a stored reference spectrum). The app's word: certain "
                            "on the full 1H pattern (every non-exchangeable hydrogen assigned to a signal no other entry claims, "
                            "with h_ratio where there are two or more environments; one singlet suffices for a compound whose "
                            "whole pattern it is) or on two independent kinds (own_1h_multiplets, h_ratio, hsqc and "
                            "second_tube_same_ratio count as one); probable on one kind; possible where every signal is shared "
                            "or on a mass alone."}
_AMOUNT = {"type": "string", "description": "Moles per mole of the unit, the number or range first: 0.26, or 0.2 to 0.3; as "
                                            "accurate as the data allow; \"\" when none was measured."}
_BASIS = {"type": "string", "description": "The signals integrated and the hydrogens each was counted as."}
_SIGNALS = {"type": "array", "items": {"type": "string"}, "description": "The typed table's ids of the 1H signals it owns (M3)."}
_SMILES = {"type": "string", "description": "One complete structure, no wildcard or R group. Without stereochemistry where its "
                                            "stereoisomers are not told apart: it then stands for each listed stereoisomer."}
_FORMS = {"type": "string", "description": "One short sentence: how it could form here; \"\" for solvents, the standard and what "
                                           "was charged."}
_ASSIGNMENTS = {"type": "array", "description": "For certain or probable: the full assignment, every hydrogen-bearing position "
                                                "seen and every carbon the 13C or 2D spectra give. For possible: the signals it "
                                                "rests on.",
                "items": {"type": "object", "properties": {
                    "atoms": {"type": "string", "description": "Which hydrogens or carbon: OCH3, H-2/H-6, C=O."},
                    "nucleus": {"type": "string", "description": "1H, 13C, 19F, 31P, LC-MS, GC-MS, MS or UV."},
                    "shift": {"type": "string", "description": "ppm with multiplicity, J in Hz and hydrogens: 3.80 s, 3 H."},
                    "signal": {"type": "string", "description": "The typed table's id of a 1H signal (M3), where it has one."},
                    "shared": {"type": "boolean", "description": "true where another compound's signal lies in this one too, "
                                                                 "also one the report does not list."}},
                    "required": ["atoms", "nucleus", "shift"]}}
_UNKNOWN = {"type": "object", "properties": {
    "name": {"type": "string", "description": "A short label: Unknown A."},
    "fragment": {"type": "string", "description": "What is established, with its signals: a tert-butyl ether, 1.32 s 9 H, HSQC 28.4, "
                                                  "HMBC to 77.0."},
    "signals": _SIGNALS, "assignments": _ASSIGNMENTS,
    "amount": {"type": "string", "description": "Moles per mole of the unit for the hydrogens assumed, the number or range first; \"\" "
                                                "when none was measured."},
    "amount_basis": {"type": "string", "description": "The signals integrated and the hydrogens assumed for each."},
    "candidates": {"type": "array", "description": "Up to three structures it could be, each with what would settle it.",
                   "items": {"type": "object", "properties": {
                       "smiles": _SMILES, "settles": {"type": "string", "description": "The measurement that would tell."}},
                       "required": ["smiles", "settles"]}},
    "tried": {"type": "string", "description": "What was tried, and what it ruled out."},
    "named_by": {"type": ["integer", "null"], "description": "The number (1, 2 or 3) of the entry of next_experiments that would "
                                                             "name it; null for none."}},
    "required": ["name", "fragment", "amount", "amount_basis", "tried"]}
MOST_CANDIDATES = 3
# The report holds what a chemist acts on and nothing else: full assignments of what is found or
# likely, how each product could form, at most three next experiments, one comment on the mass balance, amounts as
# accurate as possible, absent compounds, the sample and axis note, and sets, each told apart by one of the
# experiments. Reasons, evidence lists, unexplained signals, owners, verdicts, decisions and the summary went, and the
# follow-up turn with them.
SUBMIT_TOOL = {
    "name": "submit_report",
    "description": (
        "Submit the report of this experiment: the result the app shows. Its rows are built from it: each compound you record "
        "becomes a row with your word (certain Found, probable Likely, possible Possibly) and its amount, reaction solvents and "
        "the standard included; a set becomes one row with the set's word and sum; what you record absent reads Not found. The "
        "app keeps rows of its own, with its word, for the NMR solvent's residual line, water, TMS and grease: you need not list "
        "them, and one you list takes your word in place of the app's. Aim "
        "for the largest number of structures, each at the highest confidence the data allow; what no complete structure can be "
        "written for goes under unknowns, never drawn as a stand-in compound. Before submitting: assign for each "
        "structure, app.coverage of the report's file, and app.open_pass() for the signals still without a compound and those of each "
        "compound held possible (every map's maxima in their columns, the other tubes at their shifts). The report is the file "
        "report.json in the workspace: write it with run_python and submit it by name. The app checks it and says what it cannot "
        "read or what is still open; change report.json with run_python and submit it by name again. "
        "To save time, build and check report.json in run_python with app.compile_report(...) and then call submit_report(file='report.json')."),
    "input_schema": {"type": "object", "properties": {
        "file": {"type": "string", "description": "In place of every other field: the name of a JSON file in the workspace that "
                                                  "holds them, written with run_python (report.json). The report is then written "
                                                  "once: build it there, print app.coverage of it, put right what it shows, and "
                                                  "submit it by name; every correction is an edit of that file."},
        "sample": {"type": "string", "description": "One line: the reaction and timepoint, the spectra and runs it has, the NMR "
                                                    "solvent and field."},
        "axis_note": {"type": "string", "description": "One line: how each spectrum's shift axis was checked and any offset found, "
                                                       "such as \"1H 0.07 ppm low (CHCl3 at 7.19); shifts here as recorded\"; \"\" "
                                                       "when none."},
        "unit": {"type": "string", "description": "The name, as in compounds, of the compound every amount is moles per mole of "
                                                  "(its own amount 1): the internal standard the scheme declares (scheme.json, internal_standard) "
                                                  "whenever it is in the sample, never another compound in its place."},
        "compounds": {"type": "array", "description": "Every compound present, most abundant first, reaction solvents, the standard "
                                                      "and contaminants included. Compounds told apart only as a group go under "
                                                      "sets, what is absent under absent, a structure not established under unknowns.",
                      "items": {"type": "object", "properties": {
                          "name": _TEXT, "smiles": _SMILES, "role": {"type": "string", "enum": list(detailed.ROLES)},
                          "confidence": _CONFIDENCE, "rests_on": _RESTS_ON, "amount": _AMOUNT, "amount_basis": _BASIS,
                          "at_most": {"type": ["number", "null"],
                                      "description": "Where no amount was measured: the most there can be, in moles per mole of "
                                                     "the unit; null otherwise."},
                          "configuration": {"type": "string", "enum": list(detailed.CONFIGURATIONS),
                                            "description": "Only for a compound with a stereocentre, or a double bond that has two "
                                                           "forms; apart from confidence. assigned: the data show everything "
                                                           "drawn in smiles. relative: they show the relative configuration, and "
                                                           "the enantiomer drawn is a choice. open: they do not show it, and "
                                                           "smiles leaves it undrawn."},
                          "configuration_basis": {"type": "string", "description": "What the configuration rests on, in one "
                                                                                   "sentence: the NOE contacts, the couplings, a "
                                                                                   "reported spectrum."},
                          "forms_by": _FORMS, "signals": _SIGNALS, "assignments": _ASSIGNMENTS},
                          "required": ["name", "smiles", "role", "confidence", "rests_on", "amount", "amount_basis"]}},
        "sets": {"type": "array", "description": "Two or three structures no signal tells apart, so that only their sum is measured, "
                                                 "as one entry each; its members are not entered under compounds. [] when there is none.",
                 "items": {"type": "object", "properties": {
                     "name": {"type": "string", "description": "One short name for the set."},
                     "members": {"type": "array", "items": {"type": "object", "properties": {
                         "name": _TEXT, "smiles": _SMILES, "role": {"type": "string", "enum": list(detailed.ROLES)}},
                         "required": ["name", "smiles", "role"]}},
                     "confidence": dict(_CONFIDENCE, description="For the set as a whole, that its members are there, by the "
                                                                 "rule for a compound. " + _CONFIDENCE["description"]),
                     "rests_on": _RESTS_ON,
                     "amount": dict(_AMOUNT, description="Their sum. " + _AMOUNT["description"]), "amount_basis": _BASIS,
                     "forms_by": _FORMS, "signals": _SIGNALS, "assignments": _ASSIGNMENTS,
                     "told_apart_by": {"type": "integer", "description": "The number (1, 2 or 3) of the entry of next_experiments "
                                                                         "that would tell its members apart: one must."}},
                     "required": ["name", "members", "confidence", "rests_on", "amount", "amount_basis", "told_apart_by"]}},
        "unknowns": {"type": "array", "description": "Signal groups no complete structure can be written for, each by what is "
                                                     "established: shown as \"Unknown: <fragment>\" with its amount and no "
                                                     "structure. [] when there is none.", "items": _UNKNOWN},
        "absent": {"type": "array", "description": "Compounds of the scheme, and by-products the chemistry makes likely, looked for "
                                                   "where the data could show them and not found.",
                   "items": {"type": "object", "properties": {
                       "name": _TEXT, "smiles": _SMILES,
                       "at_most": {"type": ["number", "null"],
                                   "description": "The most there can be, in moles per mole of the unit, from the clear region its "
                                                  "own signal would stand in; null where no bound can be given."},
                       "amount_basis": {"type": "string", "description": "What the bound rests on: the region and its noise."}},
                       "required": ["name", "smiles", "at_most", "amount_basis"]}},
        "owners": {"type": "object", "description": "Signals that are no compound's: {key: owner}, the key a signal id (M12), a 1H "
                                                    "shift (\"1.315\") or an id the app's checks print in brackets (\"unused 1.315\", "
                                                    "\"hsqc 3.27/35.5\"); the owner one of " + ", ".join(OWNER_KINDS[:-1]) + ".",
                   "additionalProperties": {"type": "string", "enum": list(OWNER_KINDS[:-1])}},
        "next_experiments": {"type": "array", "description": "At most three, the most helpful first.",
                             "items": {"type": "object", "properties": {
                                 "experiment": _TEXT, "settles": {"type": "string", "description": "What it would decide."}},
                                 "required": ["experiment", "settles"]}},
        "isomer_ratios": {"type": "array", "description": "Each ratio of isomers the data give (a dr, E to Z, regioisomers), "
                                                           "whether or not each isomer's configuration is assigned.",
                          "items": {"type": "object", "properties": {
                              "isomers": {"type": "string", "description": "Their names, as in compounds or sets, in the order of the ratio."},
                              "ratio": {"type": "string", "description": "As measured, such as \"3.1 : 1\"."},
                              "read_from": {"type": "string", "description": "The signals it was read from, with their shifts."}},
                              "required": ["isomers", "ratio", "read_from"]}},
        "mass_balance": {"type": "string", "description": "The summary the chemist reads first, as short labeled lines (the method's "
                                                          "passage on writing gives their order): the conclusion, the main and minor "
                                                          "compounds with amounts, where the material went, whether the integrals add "
                                                          "up, what stays unexplained, what was not assigned."}},
        "required": []}}   # the file, or each of the fields: ``_read`` says what a report lacks
MOST_EXPERIMENTS = 3


def _table(store) -> dict:
    """The typed signal table of the analyzed timepoint, ``{"spectra": [], "no_nmr": True}`` when the experiment has
    no target NMR spectra (chromatography/MS-only), or ``{}`` when there is no table yet."""
    from . import signal_table
    if not any(exp.get("role") == "target" and exp.get("dimension") for exp in store.list("experiment")):
        return {"spectra": [], "no_nmr": True}
    sample = (store.list("analysis") or [{}])[-1].get("sample_id")
    return (signal_table.table(store, sample) if sample else None) or {}


def _owners(report: dict) -> dict:
    """``{signal id: owner}`` of a report: its ``owners``, and for an id they leave out, the compound or set that lists
    it in its ``signals`` (the first one)."""
    found = {str(key).strip().upper(): str(value).strip() for key, value in (report.get("owners") or {}).items()}
    for compound in (report.get("compounds") or []) + (report.get("sets") or []):
        for key in compound.get("signals") or []:
            found.setdefault(str(key).strip().upper(), str(compound.get("name") or "").strip())
    return found


SHIFT_PPM = .01   # a 1H shift given without its signal's id is the table entry whose range holds it, else the nearest this close


def _span(text) -> tuple[float, float] | None:
    """(low, high) ppm of a shift as written ("1.99-2.21 m" or "3.80 s, 3 H"), None without a number."""
    found = re.match(r"\s*(-?\d+(?:\.\d+)?)(?:\s*(?:-|to|\u2013)\s*(-?\d+(?:\.\d+)?))?", str(text or ""))
    if not found:
        return None
    low, high = float(found.group(1)), float(found.group(2) or found.group(1))
    return min(low, high), max(low, high)


def _by_shift(table: dict, entries: list[dict]) -> dict:
    """``{signal id: entry name}`` for the 1H assignments of ``entries`` (record form, ``evidence``; or the submitted
    form, ``assignments``) that give a shift: a range takes every table entry centered in it, one shift the entry
    whose range holds it, else the nearest within ``SHIFT_PPM``. An assignment by shift alone left its signal open in
    the ledger, as only the id was read."""
    items = [item for spectrum in table.get("spectra") or [] for item in spectrum.get("items") or [] if item.get("range_ppm")]
    found = {}
    for entry in entries:
        given = [(str(one.get("technique") or ""), one.get("observed")) for one in entry.get("evidence") or []] + [
            (str(one.get("nucleus") or ""), one.get("shift")) for one in entry.get("assignments") or [] if isinstance(one, dict)]
        for nucleus, shift in given:
            span = _span(shift) if nucleus.strip() == "1H" else None
            if span is None:
                continue
            low, high = span
            if high > low:
                hit = [item for item in items if low <= item["ppm"] <= high]
            else:
                hit = [item for item in items if item["range_ppm"][0] <= low <= item["range_ppm"][1]] or [
                    item for item in items if abs(item["ppm"] - low) <= SHIFT_PPM]
                hit = sorted(hit, key=lambda item: abs(item["ppm"] - low))[:1]
            for item in hit:
                found.setdefault(item["id"], entry["name"])
    return found


def _size(item) -> str:
    return f"{item['hydrogens']:.3g} H" if item.get("hydrogens") is not None else f"{max(100 * (item.get('relative') or 0.), .01):.2g} % of the largest"


def _ledger(table: dict, report: dict) -> list[dict]:
    """Every 1H signal of the table with how it ended (``{"id", "ppm", "pattern", "size", "state", "by", "note"}``, by
    shift from the highest), from the report's owners, by id and by assigned shift (``_by_shift``): a compound owns it
    (explained; a possible compound closes no signal, and a signal over what the compound's amount allows is contested,
    ``detailed._credit_limits``), a set (as a compound, by the set's confidence), a kind of owner (explained, with the
    app's owner where it named one), an unknown (unexplained, with its fragment), or no owner (unexplained, or the
    app's own owner said as the app's)."""
    owners = dict(_by_shift(table, report["compounds"] + report.get("sets", [])), **_owners(report))
    names = {compound["name"].lower(): compound for compound in report["compounds"] + report.get("sets", [])}
    unknowns = report.get("unknowns") or []
    unknown = dict(_by_shift(table, unknowns), **{key: entry["name"] for entry in unknowns for key in entry["signals"]})
    fragments = {entry["name"]: entry["fragment"] for entry in unknowns}
    rows = []
    for spectrum in table.get("spectra") or []:
        for item in spectrum.get("items") or []:
            row = {"id": item["id"], "ppm": item["ppm"], "pattern": item.get("multiplicity") or "", "size": _size(item)}
            owner, app = owners.get(item["id"], ""), item.get("owner")
            said = f"{app['kind']}: {app['name']}" if app else ""
            if owner.lower() in names:
                row.update(state=EXPLAINED, by=names[owner.lower()]["name"], note="recorded by the run")
            elif owner in OWNER_KINDS[:-1]:
                row.update(state=EXPLAINED, by=owner + (f" ({said})" if said else ""), note="owned by the report")
            elif item["id"] in unknown:
                row.update(state=UNEXPLAINED, by="", note=f"Unknown: {fragments.get(unknown[item['id']]) or unknown[item['id']]}")
            elif app:
                row.update(state=EXPLAINED, by=said, note="by the app's rule; the report gave it no owner")
            else:
                row.update(state=UNEXPLAINED, by="", note="the report gave it no owner")
            rows.append(row)
    limits = detailed._credit_limits(report, rows)
    for row in rows:
        if row["note"] != "recorded by the run":
            continue
        held = detailed._hydrogens_of(row)
        if names[row["by"].lower()]["confidence"] == "possible":
            row.update(state=CONTESTED, note=f"credited to {row['by']}, which the report holds only possible: the signal stays open")
        elif held is not None and row["by"] in limits and held > limits[row["by"]][0]:
            most, amount = limits[row["by"]]
            row.update(state=CONTESTED, note=f"credited to {row['by']}, but it holds {held:.2g} H where the recorded amount "
                                                            f"({amount}) allows about {most / detailed.CREDIT_TIMES:.2g} H in one signal")
    return sorted(rows, key=lambda row: -row["ppm"])


def _items(report: dict, key: str) -> list[dict]:
    return [item if isinstance(item, dict) else {} for item in report.get(key) or []]


def _evidence(given: dict) -> list[dict]:
    """A compound's assignments as the record keeps them: ``technique`` the nucleus (or a 2D map's kind), ``observed``
    the shift, ``shows`` the atoms; where the analysis numbered the atoms (``detailed.ASSIGN_METHOD``) also ``atom_numbers`` and
    ``atoms_in``, the SMILES those numbers count in."""
    return [dict({"technique": str(entry.get("nucleus") or "").strip(), "observed": str(entry.get("shift") or "").strip(),
                  "shows": str(entry.get("atoms") or "").strip()},
                 **{key: entry[key] for key in ("atom_numbers", "atoms_in") if entry.get(key)})
            for entry in given.get("assignments") or [] if isinstance(entry, dict)]


def _signals(given: dict) -> list[str]:
    """The typed table's signals a compound lists and its assignments name."""
    named = [entry.get("signal") for entry in given.get("assignments") or [] if isinstance(entry, dict)]
    listed = given.get("signals") if isinstance(given.get("signals"), list) else []
    return list(dict.fromkeys(str(key).strip().upper() for key in listed + named if str(key or "").strip()))


def _text(value) -> str:
    return str(value or "").strip()


def _assignments(given: dict) -> list[dict]:
    """An entry's assignments with their text fields stripped, ``signal`` (upper case) and ``shared`` only where given;
    ``atom_numbers`` (whole numbers from 1) with ``atoms_in``, the entry's SMILES as written, which they count in."""
    made = []
    for one in given.get("assignments") or []:
        if isinstance(one, dict):
            numbers = [number for number in one.get("atom_numbers") or [] if isinstance(number, int) and not isinstance(number, bool) and number > 0] \
                if isinstance(one.get("atom_numbers"), list) else []
            made.append(dict({key: _text(one.get(key)) for key in ("atoms", "nucleus", "shift")},
                             **({"atom_numbers": numbers, "atoms_in": _text(given.get("smiles"))} if numbers and _text(given.get("smiles")) else {}),
                             **({"signal": _text(one["signal"]).upper()} if _text(one.get("signal")) else {}),
                             **({"shared": True} if one.get("shared") is True else {})))
    return made


def read_entry(entry: dict, kind: str) -> tuple[dict | None, str]:
    """One entry of a report checked alone, ``kind`` "compound", "set", "unknown" or "absent": (the entry in the
    submitted form, cleaned: text stripped, SMILES canonical, signal ids in upper case; None, one sentence naming each
    fault) or (that entry, ""). What only the whole report can say (a structure recorded twice, the unit, a signal id
    the table lacks, an experiment number past the list) is ``_read``'s. Compounds and sets carry ``rests_on``, the
    kinds of evidence ``rule_word`` reads; a compound or set whose name says its structure is not established is
    refused, pointing to unknowns."""
    given, problems = entry if isinstance(entry, dict) else {}, []
    name = _text(given.get("name"))
    label = name or _text(given.get("fragment")) or f"a {kind} entry"

    def smiles_of(item, called, needed=True):
        smiles = detailed._canonical(item.get("smiles"))
        if smiles is None and needed:
            problems.append(f"{called}: {item.get('smiles')!r} is not one complete structure the app can read; give its SMILES again")
        return smiles if smiles is not None else _text(item.get("smiles"))

    def bound_of(item):
        bound = item.get("at_most")
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, (int, float))):
            problems.append(f"{label}: at_most is a number of moles per mole of the unit, or null")
            return None
        return None if bound is None else float(bound)

    def amount_of():
        amount, basis = _text(given.get("amount")), _text(given.get("amount_basis"))
        if amount and not basis:
            problems.append(f"{label}: an amount needs its basis, the signals integrated and the hydrogens each counts")
        return amount, basis

    def role_of(item, called):
        if item.get("role") not in detailed.ROLES:
            problems.append(f"{called}: role is one of {'; '.join(detailed.ROLES)}")
        return item.get("role")

    def rests_on():
        kinds = given.get("rests_on")
        if not isinstance(kinds, list) or any(kind not in KINDS for kind in kinds):
            problems.append(f"{label}: rests_on lists the kinds of evidence that agree with it, each one of {', '.join(KINDS)} ([] for none)")
            return []
        return list(dict.fromkeys(kinds))

    def established(called):
        if NOT_ESTABLISHED.search(called) and "grease" not in called.lower():
            problems.append(f"{called}: the name says its structure is not established; record it under unknowns, by its fragment, "
                            "signals and amount, with up to three candidate structures")

    def number_of(key, needed):
        value = given.get(key)
        if value is None and not needed:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MOST_EXPERIMENTS:
            problems.append(f"{label}: {key} is the number of the entry of next_experiments that would "
                            + ("tell its members apart" if key == "told_apart_by" else "name it, or null"))
            return None
        return value

    if not name and kind != "unknown":
        problems.append(f"{label} has no name")
    if kind == "compound":
        established(name)
        confidence = given.get("confidence")
        if confidence not in CONFIDENCES:   # "absent" here too: as the analysts wrote it
            problems.append(f"{label}: confidence is one of {', '.join(CONFIDENCES)}")
        amount, basis = amount_of()
        made = {"name": name, "smiles": smiles_of(given, label, confidence != "absent"), "role": role_of(given, label),
                "confidence": confidence, "rests_on": rests_on() if confidence != "absent" else [], "amount": amount,
                "amount_basis": basis, "at_most": bound_of(given), "forms_by": _text(given.get("forms_by")),
                "configuration": _text(given.get("configuration")), "configuration_basis": _text(given.get("configuration_basis")),
                "signals": _signals(given), "assignments": _assignments(given)}
        if made["configuration"] and made["configuration"] not in detailed.CONFIGURATIONS:
            problems.append(f"{label}: configuration is one of {', '.join(detailed.CONFIGURATIONS)}, or left out")
    elif kind == "set":
        established(name)
        if given.get("confidence") not in detailed.CONFIDENCES:
            problems.append(f"{label}: confidence is one of {', '.join(detailed.CONFIDENCES)}")
        amount, basis = amount_of()
        members = [item if isinstance(item, dict) else {} for item in given.get("members") or []]
        if len(members) < 2:
            problems.append(f"{label}: a set has two members or more; record one compound under compounds")
        listed = []
        for place, member in enumerate(members, 1):
            called = _text(member.get("name")) or f"member {place} of {label}"
            established(called)
            listed.append({"name": called, "smiles": smiles_of(member, called), "role": role_of(member, called)})
        made = {"name": name, "members": listed, "confidence": given.get("confidence"), "rests_on": rests_on(), "amount": amount,
                "amount_basis": basis, "forms_by": _text(given.get("forms_by")), "signals": _signals(given),
                "assignments": _assignments(given), "told_apart_by": number_of("told_apart_by", True)}
    elif kind == "unknown":
        fragment = _text(given.get("fragment"))
        if not fragment:
            problems.append(f"{label}: an unknown needs its fragment, what is established, with its signals")
        amount, basis = amount_of()
        candidates = [item if isinstance(item, dict) else {} for item in given.get("candidates") or []]
        if len(candidates) > MOST_CANDIDATES:
            problems.append(f"{label}: candidates holds at most {MOST_CANDIDATES} structures, the likeliest first")
        made = {"name": name or fragment, "fragment": fragment, "signals": _signals(given), "assignments": _assignments(given),
                "amount": amount, "amount_basis": basis, "tried": _text(given.get("tried")),
                "candidates": [{"smiles": smiles_of(item, f"candidate {place} of {label}"), "settles": _text(item.get("settles"))}
                               for place, item in enumerate(candidates, 1)],
                "named_by": number_of("named_by", False)}
    elif kind == "absent":
        made = {"name": name, "smiles": smiles_of(given, label, False), "at_most": bound_of(given),
                "amount_basis": _text(given.get("amount_basis"))}
    else:
        raise ValueError(f"no kind of entry {kind!r}")
    return (None, "; ".join(problems)) if problems else (made, "")


REACH_PPM = {"1H": SHIFT_PPM, "13C": .1, "LC-MS": .03, "GC-MS": .03, "UV": .03, "HPLC": .03, "GC": .03, "MS": .3, "HRMS": .02}   # two assignments of one nucleus without ids this close are one signal; others .05
EXCHANGEABLE = re.compile(r"\b(?:[NOS]H\d?|CO2H|COOH)\b")   # an assignment's atoms that are no part of the 1H pattern


def _places(entry: dict, table: dict | None = None) -> list[dict]:
    """The signals an entry (submitted form) cites: each assignment, and each listed signal no assignment names, as
    ``{"nucleus", "span", "signal", "shared", "hydrogens", "exchangeable"}``. With the typed signal ``table``, a 1H
    assignment by shift alone takes its table entry's id (``_by_shift``) and a listed id its entry's range, so that
    one signal cited both ways is one place and is matched against another entry's by id (a listed
    id and the same signal's shift would count as two own signals). Without the table, listed ids are left out
    where a 1H assignment gives no id: they may be the same signals."""
    items = {item["id"]: item for spectrum in (table or {}).get("spectra") or [] for item in spectrum.get("items") or [] if item.get("range_ppm")}
    places, named = [], set()
    for one in _assignments(entry):
        hydrogens = re.findall(r"(\d+(?:\.\d+)?)\s*H\b", one["shift"])
        signal = one.get("signal", "")
        if not signal and items and one["nucleus"] == "1H":
            signal = next(iter(_by_shift(table, [{"name": "", "assignments": [one]}])), "")
        places.append({"nucleus": one["nucleus"], "span": _span(one["shift"]), "signal": signal,
                       "shared": one.get("shared", False), "hydrogens": float(hydrogens[-1]) if hydrogens else None,
                       "exchangeable": bool(EXCHANGEABLE.search(one["atoms"]))})
        named.add(signal)
    if not items and any(place["nucleus"] == "1H" and not place["signal"] for place in places):
        return places
    places += [{"nucleus": "1H", "span": tuple(sorted(items[key]["range_ppm"])) if key in items else None, "signal": key, "shared": False,
                "hydrogens": None, "exchangeable": False} for key in _signals(entry) if key not in named]
    return places


def _claimed(place: dict, entry: dict, report: dict, table: dict | None = None) -> bool:
    """Whether another entry of the report (a compound, set or unknown) cites this signal too: by id, or where either
    gives no id, by shift within ``REACH_PPM``; or the entry says it is shared."""
    if place["shared"]:
        return True
    for other in _items(report, "compounds") + _items(report, "sets") + _items(report, "unknowns"):
        same = other is entry or (bool(_text(entry.get("name"))) and _text(other.get("name")).lower() == _text(entry.get("name")).lower())
        if same or other.get("confidence") == "absent":
            continue
        for theirs in _places(other, table):
            if place["signal"] and theirs["signal"]:
                if place["signal"] == theirs["signal"]:
                    return True
            elif place["span"] and theirs["span"] and place["nucleus"] == theirs["nucleus"]:
                reach = REACH_PPM.get(place["nucleus"], .05)
                if place["span"][0] - reach <= theirs["span"][1] and theirs["span"][0] - reach <= place["span"][1]:
                    return True
    return False


def _environments(smiles) -> tuple[int, int]:
    """(hydrogen environments, hydrogens) of a structure, non-exchangeable protium (1H) only (none on O, N or S, and
    excluding deuterium 2H / tritium 3H; every protium where it has no other, as water): RDKit's symmetry classes
    (``equivalence.ranks``), (0, 0) for one that cannot be read."""
    from rdkit import Chem

    from . import equivalence
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(str(smiles or ""), params)
    if molecule is None:
        return 0, 0
    ranks = equivalence.ranks(molecule)

    def _protium_count(atom) -> int:
        if atom.GetAtomicNum() == 1:
            return 0
        return atom.GetNumImplicitHs() + sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1 and nb.GetIsotope() not in (2, 3))

    def counted(exchangeable):
        counts = {}
        for atom, rank in zip(molecule.GetAtoms(), ranks):
            nh = _protium_count(atom)
            if nh and (exchangeable or atom.GetSymbol() not in ("O", "N", "S")):
                counts[rank] = counts.get(rank, 0) + nh
        return counts

    counts = counted(False) or counted(True)   # water: its one singlet is its pattern
    return len(counts), sum(counts.values())


def _only_exchangeable(smiles) -> bool:
    """Whether a structure's only protium (1H) atoms are on O, N, or S (e.g. water, NH3, HONO)."""
    from rdkit import Chem
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(str(smiles or ""), params)
    if mol is None:
        return False
    has_non_ex = False
    has_ex = False
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        nh = atom.GetNumImplicitHs() + sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1 and nb.GetIsotope() not in (2, 3))
        if nh:
            if atom.GetSymbol() in ("O", "N", "S"):
                has_ex = True
            else:
                has_non_ex = True
    return has_ex and not has_non_ex


def rule_word(entry: dict, report: dict, table: dict | None = None) -> str:
    """The word the app gives a compound or set (submitted form) from the kinds of evidence it rests on and the
    report's assignments (a full 1H pattern is enough for certain): certain, probable,
    possible or absent.

    - absent: recorded absent (looked for where the data could show it, with its bound).
    - possible: it cites signals and every one is shared (another entry cites it, by id or shift, or it is marked
      ``shared``), or it rests on a mass alone or on nothing.
    - certain: the full 1H pattern, own_1h_multiplets with every non-exchangeable hydrogen environment of the
      structure (``_environments``; for a set, its member with fewest) on an own signal (the own 1H assignments' stated
      hydrogens add up to the structure's, or where one states none, there are as many as environments) and, with two
      environments or more, h_ratio (areas in hydrogen ratio within 15 %): one singlet is enough for a compound whose
      whole pattern it is. Or two independent kinds (``ONE_H`` counts as one kind).
    - probable: one kind.
    own_1h_multiplets counts only with an own 1H signal, h_ratio only with two; an entry that cites no signal at all is
    possible whatever it rests on. ``table``: the typed
    signal table, where the caller has it (``_places``)."""
    if entry.get("confidence") == "absent" or any(entry is item for item in _items(report, "absent")):
        return "absent"
    kinds = {kind for kind in entry.get("rests_on") or [] if kind in KINDS}
    places = _places(entry, table)
    own = [place for place in places if not _claimed(place, entry, report, table)]
    if not own:
        return "possible"
    structures = [item.get("smiles") for item in entry.get("members") or [] if isinstance(item, dict)] or [entry.get("smiles")]
    only_ex = all(_only_exchangeable(smiles) for smiles in structures if smiles)
    protons = [place for place in own if place["nucleus"] == "1H" and (only_ex or not place["exchangeable"])]
    if len(protons) < 2:
        kinds.discard("h_ratio")
    if not protons:
        kinds.discard("own_1h_multiplets")
    families = {"1H" if kind in ONE_H else kind for kind in kinds}
    no_nmr = bool((table or {}).get("no_nmr"))
    if no_nmr and "mass_major_ion" in kinds:
        if "reference_spectrum" in kinds or len(families) >= 2:
            return "certain"
        return "probable"
    if families <= {"mass_major_ion"}:
        return "possible"
    environments, hydrogens = min(_environments(smiles) for smiles in structures)
    stated = [place["hydrogens"] for place in protons]
    covered = (sum(stated) >= hydrogens - .5 if hydrogens and None not in stated else len(protons) >= environments)
    full = "own_1h_multiplets" in kinds and environments > 0 and covered and (environments == 1 or "h_ratio" in kinds) and not only_ex
    if full or len(families) >= 2:
        return "certain"
    # On 1H-only evidence, a multi-environment structure resting on fewer than 2 own proton signals is only possible,
    # never probable (prevents 1D false positives from single-peak coincidences).
    if families == {"1H"} and environments >= 3 and len(protons) < 2:
        return "possible"
    return "probable"


def _read(report, table: dict, labels: dict) -> tuple[dict, list[str]]:
    """(the report in the record's form, what cannot be read in it). Each entry is checked by ``read_entry``.
    Compounds in the record's form (SMILES canonical) with ``at_most``, ``signals`` and ``rests_on`` beside, their
    ``confidence`` the app's word (``rule_word``) and ``claude_confidence`` the report's; the absent ones apart, under
    ``absent`` (as a compound recorded absent: no role, reason or evidence); each set's members among the compounds,
    each ``possible`` with the set's name, sum and word (``set``, ``set_amount``, ``set_confidence``), and the sets
    themselves under ``sets``; the unknowns under ``unknowns`` as submitted."""
    problems = []
    if not isinstance(report, dict) or not isinstance(report.get("compounds"), list):
        return {}, ["give the report as one object with compounds as a list"]
    experiments = [{"text": f"{_text(item.get('experiment'))}: {_text(item.get('settles'))}".strip(": "), "settle_by": ""}
                   for item in _items(report, "next_experiments")]
    if len(experiments) > MOST_EXPERIMENTS:
        problems.append(f"next_experiments holds at most {MOST_EXPERIMENTS}, the most helpful first")
    read = {}
    for key, kind in (("compounds", "compound"), ("absent", "absent"), ("sets", "set"), ("unknowns", "unknown")):
        read[key] = []
        for given in _items(report, key):
            entry, refusal = read_entry(given, kind)
            if entry is None:
                problems.append(refusal)
            else:
                read[key].append(entry)
    seen = {}
    for smiles, label in [(item["smiles"], item["name"]) for item in read["compounds"] if item["confidence"] != "absent"] + [
            (member["smiles"], member["name"]) for item in read["sets"] for member in item["members"]]:
        if smiles in seen:
            problems.append(f"{label} and {seen[smiles]} are one structure; record it once")
        seen.setdefault(smiles, label)
    for given, key in [(item, "told_apart_by") for item in _items(report, "sets")] + [(item, "named_by") for item in _items(report, "unknowns")]:
        number = given.get(key)   # read_entry checks it is 1 to 3; only the whole report says how many experiments there are
        if isinstance(number, int) and not isinstance(number, bool) and len(experiments) < number <= MOST_EXPERIMENTS:
            problems.append(f"{_text(given.get('name')) or _text(given.get('fragment'))}: {key} is the number of the entry of "
                            f"next_experiments, which holds {len(experiments)}")

    present, absent, sets = [], [], []
    for given in read["compounds"]:
        word = rule_word(given, read, table)
        entry = _entry(given["name"], given["smiles"], given["role"], word, given["amount"], given["amount_basis"], "", given["at_most"],
                       given["signals"], _evidence(given), forms_by=given["forms_by"], rests_on=given["rests_on"],
                       configuration=given["configuration"], configuration_basis=given["configuration_basis"],
                       claude_confidence=given["confidence"])
        (absent if word == "absent" else present).append(entry)
    for given in read["absent"]:
        absent.append(_entry(given["name"], given["smiles"], "", "absent", basis=given["amount_basis"], bound=given["at_most"]))
    for given in read["sets"]:
        word = rule_word(given, read, table)
        sets.append({"name": given["name"], "confidence": word, "claude_confidence": given["confidence"], "rests_on": given["rests_on"],
                     "amount": given["amount"], "amount_basis": given["amount_basis"], "reason": "", "forms_by": given["forms_by"],
                     "signals": given["signals"], "evidence": _evidence(given), "members": [member["name"] for member in given["members"]],
                     "told_apart_by": _experiment(experiments, given["told_apart_by"])})
        for member in given["members"]:
            present.append(_entry(member["name"], member["smiles"], member["role"], "possible",
                                  reason=f"One of {given['name']}, which no signal tells apart: only their sum is measured.",
                                  set=given["name"], set_amount=given["amount"], set_confidence=word))
    unit = _text(report.get("unit"))
    names = {item["name"].lower(): item for item in present}
    if unit and unit.lower() not in names:
        problems.append(f"unit names {unit!r}, which is no compound recorded present in this report")
    elif unit and not names[unit.lower()]["amount"]:
        names[unit.lower()]["amount"] = "1"
    known = {item["id"] for spectrum in table.get("spectra") or [] for item in spectrum.get("items") or []}
    known |= {item["id"] for spectrum in table.get("other_spectra") or [] for item in spectrum.get("items") or []}
    owners = _owners({"owners": _submitted_owners(report, table, problems), "compounds": present, "sets": sets})
    cited = {key for name in ("compounds", "sets", "unknowns") for given in _items(report, name) for key in _signals(given)}
    strange = sorted(key for key in cited if table and key not in known)   # of every entry, also one refused for another fault
    if strange:
        problems.append(f"the typed signal table has no signal {', '.join(strange)}")
    balance = _text(report.get("mass_balance"))
    notes = {section: [] for section in detailed.SECTIONS}
    notes["sample and amount basis"] = [{"text": text, "settle_by": ""} for text in (
        _text(report.get("sample")), _text(report.get("axis_note")), f"Amounts are moles per mole of {unit}." if unit else "") if text]
    notes["mass balance"] = [{"text": balance, "settle_by": ""}] if balance else []
    notes["isomer ratios"] = [{"text": f"{_text(item.get('isomers'))}: {_text(item.get('ratio'))}"
                                       + (f", read from {_text(item.get('read_from'))}" if _text(item.get("read_from")) else ""), "settle_by": ""}
                              for item in _items(report, "isomer_ratios") if _text(item.get("isomers")) and _text(item.get("ratio"))]
    notes["next experiment"] = experiments
    for item in read["unknowns"]:
        item["named_by"] = _experiment(experiments, item["named_by"])
    # the window's one line of text over the flask is the comment on the mass balance: the report has no other summary
    return {"compounds": present, "absent": absent, "sets": sets, "unknowns": read["unknowns"], "retracted": [], "unexplained": [],
            "notes": notes, "items": [], "dropped": [], "verdicts": {}, "keep": [], "summary": balance, "sample": _text(report.get("sample")),
            "axis_note": _text(report.get("axis_note")), "unit": unit, "decisions": [], "mass_balance": balance, "owners": owners}, problems


def _experiment(experiments: list[dict], number) -> str:
    """The text of entry ``number`` (1 up) of next_experiments, "" for none or one past the list (its problem is said
    apart)."""
    return experiments[number - 1]["text"] if isinstance(number, int) and 1 <= number <= len(experiments) else ""


def _submitted_owners(report: dict, table: dict, problems: list[str]) -> dict:
    """``{signal id: owner}`` of the report's ``owners`` (without them the ledger leaves the
    signals the model closed this way unexplained): a key that names ids, or a 1H shift (also
    inside a checks item's id, "unused 1.315") resolved to its table entry as an assigned shift is (``_by_shift``). A
    cross-peak's key ("hsqc 3.27/35.5") is the checks', not the ledger's; an owner of another word is a problem."""
    given = report.get("owners") if isinstance(report.get("owners"), dict) else {}
    found = {}
    for key, value in given.items():
        key, word = str(key), _text(value)
        if re.search(r"\d\s*[/|]\s*\d", key):
            continue
        if word not in OWNER_KINDS[:-1]:
            problems.append(f"owners: {key!r} is owned by one of {', '.join(OWNER_KINDS[:-1])}, not {word!r}")
            continue
        ids = re.findall(r"(?<![\w:])M\d+\b", key.upper())
        number = re.search(r"\d+\.\d+|\d+", key) if not ids else None
        if number:
            ids = list(_by_shift(table, [{"name": word, "assignments": [{"nucleus": "1H", "shift": number.group()}]}]))
        found.update({identifier: word for identifier in ids})
    return found


def _entry(name, smiles, role, confidence, amount="", basis="", reason="", bound=None, signals=(), evidence=(), **more) -> dict:
    """A compound in the record's form; ``source`` "report", or "app" for a row the app keeps of its own (``_owned``)."""
    return dict({"name": name, "smiles": smiles, "role": role, "amount": amount, "amount_basis": basis, "confidence": confidence,
                 "reason": reason, "forms_by": "", "set": "", "set_amount": "", "set_confidence": "", "at_most": bound,
                 "signals": [str(key).strip().upper() for key in signals], "evidence": list(evidence), "source": "report"}, **more)


RUN_FIELDS = ("status", "message", "model", "seconds", "turns", "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens",
              "request_id", "fallback", "timing", "error", "dollars", "submissions", "workspace", "delegations",
              "early", "small_crude_entries", "first_pass")   # of the run, kept in its record


def _empty() -> dict:
    """The report of a run that submitted none: what the window reads, empty."""
    return {"compounds": [], "absent": [], "sets": [], "unknowns": [], "retracted": [], "unexplained": [], "notes": {section: [] for section in detailed.SECTIONS},
            "items": [], "dropped": [], "verdicts": {}, "keep": [], "summary": "", "ledger": [], "sample": "", "axis_note": "", "unit": "",
            "decisions": [], "mass_balance": "", "owners": {}}


def keep(controller, report: dict, list_structures=None) -> dict:
    """Check a submitted report (``SUBMIT_TOOL``'s input, with the run under ``"run"``: ``RUN_FIELDS``, ``requests``,
    ``calls``, ``run_id`` and ``ended``) and save it as the experiment's newest Analysis; returns ``{"record_id",
    "added", "refused", "compounds", "unexplained"}`` as ``detailed.run`` does. Each call of one run (its ``run_id``:
    at each submit_report and once more when the run ends) replaces that run's record, under the same record id; another
    run makes a record of its own. The run's cost goes into this computer's ledger of calls once, when ``ended``.

    A report the app cannot read is not saved: ``ValueError`` naming each fault and ending with ``EDIT_REPORT``, for
    the model to put right in report.json and submit again. Saved, it is a record of kind ``detailed.KIND`` whose
    ``report`` holds what the window reads (``compounds``, the absent ones under ``absent``, ``unknowns``, ``notes``, ``verdicts`` for every listed
    compound by label, ``summary``, ``ledger`` built from the owners) and the report's own fields beside them
    (``sample``, ``axis_note``, ``unit``, ``decisions``, ``mass_balance``, ``owners``). Every compound it records present
    that is not listed is listed as ``detailed.ORIGIN`` (solvents, water and the standard too: they were the compounds
    that never became rows), through ``list_structures`` (the workbench session's ``add_structures``) or the
    controller; ``refused`` names those the structure reader would not take. The rows then take the report's word and
    amount (``detailed.reading``). The rows the app keeps of its own (residual NMR solvent, water, TMS, grease) stay
    rows with the app's word where the report leaves them out (``_owned``).

    Called with the run alone (no ``compounds``): the run's earlier report stands with the run's fields brought up to
    date; a run that submitted none is saved with an empty report and lists nothing, as a failed or cancelled run's
    record was; one that sent nothing (no turns) saves nothing (``record_id`` None)."""
    from . import consult, sheet
    from .models import new_id, timestamp

    store = controller.store
    run = report.get("run") or {}
    earlier = next((item for item in store.list(detailed.KIND) if run.get("run_id") and item.get("run_id") == run["run_id"]), None)
    if "compounds" in report:
        labels = sheet.labels(store)   # as the model was given them: before anything is listed here
        saved, problems = _read(report, _table(store), labels)
        if problems:
            raise ValueError("The report was not saved: " + "; ".join(problems) + ". " + EDIT_REPORT)
        _owned(store, saved)
        saved["ledger"] = _ledger(_table(store), saved)
        made = _listed(controller, saved, labels, list_structures)
        made["added"] = list(dict.fromkeys((earlier or {}).get("added", []) + made["added"]))   # what an earlier submit listed stays listed
    elif earlier is None and not run.get("turns"):   # nothing was sent: no record
        return {"record_id": None, "added": [], "refused": [], "compounds": 0, "unexplained": 0}
    else:
        made = {key: (earlier or {}).get(key, value) for key, value in (("report", _empty()), ("by_candidate", {}), ("added", []), ("refused", []))}
    record = {"id": earlier["id"] if earlier else new_id(), "created_at": timestamp(), "kind": detailed.COST_KIND, "run_id": run.get("run_id"),
              "requests": run.get("requests") or [], "calls": run.get("calls") or [],
              "cost": consult._record_cost(run, "", detailed.COST_KIND) if run.get("ended") else None,
              **{key: run.get(key) for key in RUN_FIELDS}, **made}
    with controller.lock, store.transaction():
        store.put(detailed.KIND, record)
    if record["added"]:
        consult.persist_cached_predictions(store, record["added"])
    return {"record_id": record["id"], "added": record["added"], "refused": record["refused"], "compounds": len(record["report"]["compounds"]),
            "unexplained": len(record["report"]["unexplained"])}


OWNED_WORDS = {"found": "certain", "tentative": "possible"}   # the knowns' word of a row of the app's own, on the report's scale


def _bare(smiles):
    """A structure without isotopes or stereochemistry, for telling whether the report records one of the app's rows
    (a run may write chloroform as CDCl3 or water as HOD)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetIsotope(0)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _owned(store, saved: dict) -> None:
    """Add to the report's compounds a row, with the app's word and reason, for each row the app keeps of its own
    (``common_impurities.list_background``: the NMR solvent's residual line, water, TMS, grease) that the report does
    not record, present or absent; one the report records keeps the report's word. On a nitrosation crude the run's
    report left out the residual chloroform the app had named, and its row went with it. Grease has no one structure:
    any compound the report names grease is the app's grease.

    The NMR solvent's residual always reads Found: recorded by the
    report it is certain whatever the report's word, recorded absent it is the app's row; where the app found its line
    hidden under other signals (``known_word["hidden"]``) it carries no amount."""
    from .common_impurities import BACKGROUND_SOURCE
    owned = [candidate for candidate in store.list("candidate") if str(candidate.get("source") or "").startswith(BACKGROUND_SOURCE)
             and candidate.get("known_word") and candidate.get("included", True)]
    drawn = {key: detailed._canonical(candidate.get("smiles")) for candidate in owned if (key := _bare(candidate.get("smiles")))}
    residual = {_bare(candidate["smiles"]): candidate["known_word"] for candidate in owned if str(candidate.get("source")).endswith("nmr solvent")}
    saved["absent"] = [item for item in saved["absent"] if _bare(item["smiles"]) not in residual]
    for item in saved["compounds"]:
        word = residual.get(_bare(item["smiles"]))
        if word is not None:
            item.update(confidence="certain", **({"amount": "", "at_most": None, "reason": word["reason"]} if word.get("hidden") else {}))
    recorded = saved["compounds"] + saved["absent"]
    for item in recorded:   # the report's D2O or CDCl3 is the app's water or residual row: that row takes the report's word
        item["smiles"] = drawn.get(_bare(item["smiles"])) or item["smiles"]
    structures = {_bare(item["smiles"]) for item in recorded}
    grease = any("grease" in item["name"].lower() for item in recorded)
    for candidate in owned:
        word, source = candidate["known_word"], str(candidate.get("source") or "")
        if _bare(candidate.get("smiles")) in structures or grease and source.endswith("grease"):
            continue
        saved["compounds"].append(_entry(candidate.get("name") or candidate["smiles"], detailed._canonical(candidate["smiles"]) or candidate["smiles"],
                                         detailed.MEDIUM_ROLE, OWNED_WORDS.get(word.get("state"), "possible"), reason=word.get("reason") or "",
                                         source="app"))


def _listed(controller, saved: dict, labels: dict, list_structures) -> dict:
    """List the report's compounds that are not listed yet and file a verdict for every listed compound by label (the
    report's, else from what it recorded of that structure); ``{"report", "by_candidate", "added", "refused"}``."""
    store = controller.store
    candidates = [item for item in store.list("candidate") if item.get("included", True)]
    listed = {detailed._canonical(item.get("smiles")): item["id"] for item in candidates if item.get("smiles")}
    # a compound recorded with more or less stereochemistry than a listed drawing of it is that listed compound
    # (``detailed.recorded_for``): not listed again
    home = {item["smiles"]: detailed.recorded_for(listed, item["smiles"]) for item in saved["compounds"]}
    new = [item for item in saved["compounds"] if home[item["smiles"]] is None]
    ids = (list_structures or (lambda items: detailed._list(controller, items)))(
        [{"text": item["smiles"], "name": item["name"], "origin": detailed.ORIGIN,
          "note": f"{item['confidence'].capitalize()} by the full analysis. {item['reason']}".strip()} for item in new]) if new else []
    placed = dict({smiles: identifier for smiles, identifier in home.items() if identifier},
                  **{item["smiles"]: identifier for item, identifier in zip(new, ids) if identifier})
    recorded ={**{item["smiles"]: (detailed.VERDICTS[1], item) for item in saved["absent"]},
                **{item["smiles"]: (detailed.VERDICTS[0], item) for item in saved["compounds"]}}
    verdicts = {}
    for candidate in candidates:
        label = labels.get(candidate["id"])
        if label is None:
            continue
        smiles = detailed._canonical(candidate.get("smiles"))
        verdict, compound = detailed.recorded_for(recorded, smiles) or (detailed.VERDICTS[2], None)
        # a listed compound the report records takes its verdict from that entry (the report gives
        # verdicts only for the others)
        filed = ("the report recorded no compound of this structure and gave it no verdict" if compound is None else
                 f"the app's word, as the report left it out: {compound['reason']}" if compound["source"] == "app" else
                 compound["amount_basis"] or compound["reason"] if verdict == detailed.VERDICTS[1] else
                 f"recorded by the report in {compound['set']}: {compound['set_confidence']}"
                 + (f", {compound['set_amount']} together" if compound["set_amount"] else "") if compound["set"] else
                 f"recorded by the report: {compound['confidence']}" + (f", {compound['amount']}" if compound["amount"] else ""))
        entry = saved["verdicts"].get(label) or {"verdict": verdict, "basis": filed}
        verdicts[label] = dict(entry, name=candidate.get("name") or candidate.get("smiles") or "", candidate_id=candidate["id"])
    saved["verdicts"] = verdicts
    return {"report": saved, "by_candidate": {placed[item["smiles"]]: item for item in saved["compounds"] if item["smiles"] in placed},
            "added": [identifier for identifier in ids if identifier], "refused": [item["name"] for item in new if item["smiles"] not in placed]}
