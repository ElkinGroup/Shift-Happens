"""Consultation of Claude Fable on one analysis: what is sent, the question, the call and the reply. No Qt.

Three routes share everything here but the transport. With the chemist's own API key, ``begin`` sends the question
and ``Consultation.result`` returns what came back. With copy and paste, the window shows ``question`` as text and
``read`` reads the reply the chemist pastes. With neither, nothing here runs.

What is sent is ``packet``: the reaction as drawn with its conditions, work-up and the chemist's notes, the listed
structures with their names, typed masses and the peak tables. Compounds are labeled C1, C2, ... and spectra S1, S2,
...; no spectrum file or file path is in the text. A reference tube is named with the chemist's words for it, and an
LC-MS run that belongs to another sample with its instrument sample name and injection time.

The question asks for answers only: a prompt that asked the model to write out its reasoning was often stopped by
its safeguards, and the wording used here was not. A consultation that
is declined, cut off, too slow or fails is reported in one sentence and never sent again in other words.

An analysis asks at most twice: once as it starts (``begin``), and once more after everything was compared, only
when something is still open or undecided and only about that (``follow_up``); the second look also proposes the
experiments that would settle what the comparison could not. Every question leads with what no listed compound
explains (``_lead``), and only proposals that explain something distinctive of it by the app's own checks are
listed, best first (``weigh``). ``explain`` is a question of its own, asked when the
chemist wants to know how one listed structure could form.
"""
from __future__ import annotations

from . import equivalence
from . import ai_services
from . import reported

import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

MODEL = "claude-fable-5-2"
# Quick analysis (``two_pass``, the key route): on four reactions Opus 5.5 found as many reference compounds as
# Fable 5.2, at under half the cost
QUICK_MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 32000       # thinking counts toward it; a reply of 15 structures is under 2,000
TIME_LIMIT_S = 240
SECOND_LIMIT_S = 240     # the second look runs after the comparison, so all of its time is added to the analysis; at
                         # 120 s a real second look was cut part-way
MOST = 25               # structures one reply may propose
MOST_EXPERIMENTS = 5
ORIGIN = "suggested by the consultation"
PROVIDER = "anthropic"   # the name Anthropic's API key is kept under in the credential store (ai_services.key_name)
SMALLEST_AREA = .05      # a 1H multiplet or a peak under this, with the largest at 100, is not listed; the text says how many

FIELDS = ("explains", "forms_by", "confirm_by", "shifts")   # one short phrase each, kept with a suggested structure
MOST_LC_PEAKS = 4        # LC-MS peaks one structure may claim
WILDCARD = "the structure has a wildcard or R group"   # a * or query atom: no compound the app can predict or add
NOT_ADDED = "the app could not take it as a complete structure"
PROTON = 1.007276        # as ions.PROTON: an [M+H]+ ion's m/z less this is the neutral molecule's mass
SAME_TIME_MIN = .006    # a claimed retention time names the peak it is within this of: the question gives two decimals

# A reply asked for a COSY
# the chemist had run (its cross-peak was in the data, too weak for the map's peak list) and for an LC-MS ion the run
# already showed: every question now says the evidence comes from the spectra already measured first.
MEASURED_FIRST = """\
Read the spectra already measured first: their peaks are below (SPECTRA ALREADY MEASURED lists them), and a signal \
asked about carries its COSY, HSQC and HMBC partners and what the spectrum shows at its place. A confirm_by names \
what a measured spectrum or LC-MS run already shows (its label and the peak, cross-peak or ion), or else a \
measurement not yet made; never one already listed as measured, except to see what these data cannot show (an \
expanded region, another solvent, the ion mode a run did not record).
"""
# More hypotheses from the model (no new reagent rule): a compound formed from a reagent the scheme lacks is
# missed otherwise.
WIDELY = """\
The scheme as drawn may be incomplete: a reagent written only as text, or one used in an earlier step in the same \
flask, may be missing from it. Start from WHAT NO LISTED COMPOUND EXPLAINS, given first below: for each distinctive \
item there, such as a multiplet with its couplings, two signals that share a coupling, a 13C, 19F or 31P signal, or an \
LC-MS ion with its isotope pattern and the formulas it allows, propose at least one compound that would give it, and \
name that item in its explains. Then propose anything else that could be present. Give different explanations \
rather than many variants of one. \
""" + MEASURED_FIRST
FIRST_LOOK = """\
A chemist is identifying the compounds in a crude reaction mixture from its NMR and LC-MS data. Below are the \
reaction as drawn, the compounds already listed, and the measured signals. A signal followed by "-> C2" is already \
assigned to that listed compound; every other signal is unassigned.

Propose compounds that could be present and are not listed yet. Consider widely: side products, intermediates, \
isomers of the intended product, products of the reagents with each other, with the starting materials or with the \
solvent, products the reagents form on their own, products of other steps of the same sequence, products of the \
work-up and the column, and common contaminants.
""" + WIDELY + """Most likely first, at most {most}.
"""
STRUCTURE = '{"smiles": "...", "name": "...", "explains": "...", "forms_by": "...", "confirm_by": "...", "shifts": "..."'
FORM = '"structures": [' + STRUCTURE + '}]'
PHRASES = """\
- scheme_differs: leave it empty unless the measured signals fit a different starting material or reagent than the \
one drawn, or a reagent that is not drawn; then say which, in one sentence (for example "the data fit a different \
starting material: the aldehyde carries a bromine on its ring").
- smiles: one complete molecule as valid SMILES, every atom written out: no *, R group, attachment point or \
abbreviation. A salt or ion pair: the organic ion alone, with its charge (a diazonium, a pyridinium, a metal complex \
cation), without its counter-ion.
- name: a short name, at most six words.
- explains: the measured signals or masses below that this compound would account for, as one short phrase \
(for example "1H 5.82 dd and 13C 128.4; m/z 301.1").
- forms_by: how it could form in this reaction or its work-up, as one short phrase (for example "hydrolysis of the \
ester during the aqueous work-up"); for a contaminant, or a species from a reagent or catalyst rather than the \
reaction, where it comes from, as "comes from ..." (for example "comes from plasticware (slip agent)", "comes from \
vacuum grease", "carried over from an earlier run on the instrument", "comes from the catalyst").
- confirm_by: what confirms it or rules it out, as one short phrase: what a measured spectrum or run already shows \
(for example "S3 COSY cross-peak 6.22 / 6.38" or "T1 run, 9.04 min, m/z 265.2 as [M+H]+"), or else the one \
measurement not yet made that would (for example "HMBC from 9.24 to a carbonyl").
- shifts: the measured shifts you assign to it, as "1H / 13C" pairs for each CH, CH2 or CH3 and single shifts with \
their nucleus (for example "6.37 / 104.6, 3.47 / 58.3, 0.73 / 15.8, 13C 201.7, 1H 11.72"); "" when you assign none. \
The app tests these where it cannot predict the structure's shifts.
"""
LC_FORM = ', "lc_peaks": [{"timepoint": "T1", "retention_time": 1.02, "mz": 181.1, "adduct": "[M+H]+", "why": "..."}]'
LC_PHRASES = """\
- lc_peaks: the peaks of the LC-MS runs below that this compound accounts for; an empty list when it accounts for \
none. timepoint and retention_time: as the run gives them. mz: the measured ion of that peak, as given. adduct: which \
ion of this compound it is, such as [M+H]+, [M+Na]+, [M+NH4]+, [M+2H]2+, [2M+H]+, [M+H-H2O]+, [M+H-C4H8]+, [M-H]-, \
[M-H-CO2]- or [M+HCOO]-. \
why: one short phrase.
"""
EXPERIMENTS = """\
- experiments: for the listed compounds the comparison calls {apart} or {tentative}, the experiments that \
would settle them, most decisive first, at most {most}, each one a single measurement the chemist can run and has not run yet (none listed under SPECTRA ALREADY MEASURED, unless to see what those data cannot show); an empty \
list when nothing is undecided. experiment: its name (for example "selective 1D NOESY", "selective 1D TOCSY", \
"HMBC", "HSQC", "19F", "DEPT-135", "D2O shake", "spike with authentic material", "LC-MS"). setting: the setting that \
matters or what to look for (for example "irradiate 6.44 ppm" or "a correlation 3.79 / 167.4"). settles: the labels \
of the listed compounds it decides between. shows: for each of those labels, what would be seen if that compound is \
present, as one short phrase.
"""
FINDINGS_WORDS = (150, 220)   # the account's length, read in full in the bottom band; it holds
FINDINGS_CHARS = 1900         # the stage and the balance; the reader keeps this many characters
FINDINGS = f"""\
- findings: an account of what happened in these samples that a chemist can act on, in plain sentences, \
{FINDINGS_WORDS[0]} to {FINDINGS_WORDS[1]} words, in this order: (1) what became of each starting material; (2) the \
main product and how sure the data make it; (3) each by-product with the step that makes it, in one clause of \
mechanism naming the reagent, solvent or base it comes from; (4) which steps of the stated conditions the \
data show were carried out (a step is not assumed because it is drawn); (5) the balance: for each input, what was \
charged, what accounts for it and what is missing and where it most likely went, and anything that cannot be right; \
(6) what is still unexplained, and the single most useful next experiment; (7) only when it applies, that the tube does not match the scheme as drawn. Leave out a part the data say nothing of. Each \
sentence that speaks of a listed compound names it by a short chemical name with its label in brackets, such as \
"methyl cinnamate (C3)"; a compound not listed by its short name alone.
"""
ANSWERS_ONLY = "Do not write out your reasoning or any text outside the JSON."
CONDITIONS = """\
The reaction ran under these conditions, as the chemist wrote them: {conditions}. A species named there (a catalyst, \
a base, an additive, a standard) is in the flask: an ion or signal it accounts for needs no new structure; say so in \
findings instead of proposing it.
"""
ELEMENTS = """\
The compounds drawn in the scheme contain only these elements: {elements}. A compound that holds any other element \
is unlikely, because nothing in the flask is known to contain it. Propose one only when a measurement below demands \
it, such as a mass with that element's isotope pattern or a shift that nothing else explains; then name that \
measurement in its explains, and say in scheme_differs which starting material or reagent must then differ from the \
one drawn.
"""
HOW_IT_FORMS = """\
A chemist is identifying the compounds in a crude reaction mixture from its NMR and LC-MS data. Below are the \
reaction as drawn, the compounds listed, and the measured signals. One listed compound, named at the end, was \
proposed as present. State how it could form from what is in the flask.

Reply with JSON and nothing else, in exactly this form:
{"formation": {"from": ["..."], "steps": ["..."], "supports": ["..."], "refutes": ["..."]}}
- from: the species it forms from: the label of a listed compound (C1), or a species by name such as "water", \
"air" or "the silica of the column".
- steps: the steps of the reaction that gives it, in order, each as one short sentence naming the kind of step, at \
most five.
- supports: the measured signals or masses below that fit it, one short phrase each, at most five.
- refutes: what would rule it out, such as a signal it must give that is not there, or a measurement that would \
show it is absent, one short phrase each, at most five.
State the chemistry of the reaction only. """ + ANSWERS_ONLY + """ If nothing in the flask can give it, reply \
{"formation": {"from": [], "steps": [], "supports": [], "refutes": []}}.
"""


def _reply(second_look: bool, lc: bool = False) -> str:
    """The part of a question that fixes the form of the answer; ``lc``: a run with peaks is sent, so each structure
    is asked which of its peaks it accounts for."""
    more = ', "experiments": [{"experiment": "...", "setting": "...", "settles": ["C2", "C3"], "shows": {"C2": "...", "C3": "..."}}]'
    start = '{"scheme_differs": "", ' + ('"findings": "...", ' if second_look else "")
    nothing = start + '"structures": []' + (', "experiments": []}' if second_look else "}")
    form = FORM.replace('"}]', '"' + LC_FORM + "}]") if lc else FORM
    return ("Reply with JSON and nothing else, in exactly this form:\n"
            + start + form + (more if second_look else "") + "}\n" + (FINDINGS if second_look else "") + PHRASES
            + (LC_PHRASES if lc else "")
            + (_experiments() if second_look else "")
            + f"{ANSWERS_ONLY} If no further compound fits, reply {nothing}.\n")


# ---- what is sent ----------------------------------------------------------------------------------------------

def _canonical(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(mol) if mol is not None else None


def packet(store, known=None, credits: bool = False, unexplained: bool = True) -> dict:
    """What the consultation is told about one analysis, as plain data. ``credits``: count the signals an earlier reply
    gave to listed compounds as theirs (``credit``), as the one look does; others (a question about signals, the
    detailed analysis) see the app's own assignments only.

    ``{"reaction", "listed": [{id, label, smiles, role, word, with}], "masses": {mz, polarity, tolerance_da} or None,
    "spectra": [{label, experiment_id, kind, isotopes, solvent, frequency_mhz, timepoint, columns, peaks: [{ppm, ppm2,
    text, assigned: [labels]}]}], "lcms": [{timepoint, lines, sample_id, peaks: [{retention_time_min, zone, ions: [{mz,
    polarity}]}], tolerance_da, polarity}], "open": {fragments: [text], masses: [m/z]}}``; a run's ``peaks`` are what
    a structure's claimed LC-MS peaks are checked against (``read``), empty for a run read as one spectrum. Peaks are
    picked with the functions the app's own comparison uses. A peak is assigned when the chemist assigned it, or
    when the app's current comparison matched it to a compound it calls Found or Tentative. ``word`` is that
    comparison's word for a compound ("" before it was compared) and ``with`` the labels of the compounds it could
    not separate it from. ``open`` is what the app's own records leave
    unexplained: the fragments no listed compound holds (the comparison's ``fragments``) and the masses the
    candidate pool looks for a structure for (``candidate_pool.inputs``). ``known``: ``{experiment id: [ppm]}`` of
    the signals known compounds account for (``knowns.explained``); see ``_unexplained``. ``unexplained`` False: nothing is said open (``_unexplained`` not made, 16 s on that
    crude): the sheet and the tools never read it, only the one look's question does.
    """
    from . import assignments, candidate_pool, result_text
    from .headless import bank_numbers
    from .ions import polarity_setting
    from .providers import load_settings
    from .screening_workflow import saved_screen
    from .adapters.structures import isotope_labels
    from .tubes import REFERENCE_ROLE, sections

    reaction = dict((store.list("reaction") or [{}])[-1])
    reaction["conditions"] = _conditions(store)
    settings = load_settings(store)
    roles = {_canonical(smiles): role for key, role in (("products", "product"), ("reagents", "reagent"),
                                                        ("reactants", "starting material"))
             for smiles in reaction.get(key) or []}
    screen = assignments.current_screen(store) or {}
    states = {row["candidate_id"]: result_text.result(row, None, screen.get("fragments"))[0] for row in screen.get("results", [])}
    numbers = bank_numbers(store)   # C3 is the structure bank's (3): the same number in every question and on the screen
    listed = [{"id": candidate["id"], "label": f"C{numbers[candidate['id']]}", "smiles": candidate.get("smiles") or "",
               "name": result_text.label(candidate), "number": numbers[candidate["id"]],
               "role": ", ".join(filter(None, (roles.get(_canonical(candidate.get("smiles")), ""), isotope_labels(candidate.get("smiles"))))),
               # listed because another reaction of the batch found or was offered it (batch.pooled), or by mechanism
               "origin": (candidate.get("source") or "pooled from another reaction of the batch") if candidate.get("origin") == "pooled"
               else "by mechanism" if candidate.get("origin") == "by mechanism" else "",
               "word": result_text.WORDS.get(states.get(candidate["id"]) or (candidate.get("known_word") or {}).get("state"), ""),
               "background": candidate.get("background")}
              for candidate in store.list("candidate") if candidate.get("included", True)]
    labels = {item["id"]: item["label"] for item in listed}
    rows = {row["candidate_id"]: row for row in screen.get("results", [])}
    for item in listed:   # as the comparison records it: shared signals, or shares the 1H fit cannot separate
        row = rows.get(item["id"]) or {}
        partners = (row.get("distinct") or {}).get("shares_with") or (row.get("mixture_fit") or {}).get("trades_with") or []
        item["with"] = [labels[partner] for partner in partners if partner in labels and partner != item["id"]]
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    tubes = {record["sample_id"]: record for record in store.list("tube")}
    # each timepoint's spectra take the matches of its own comparison (with the reaction timepoint's alone, a second tube's
    # ethyl acetate kept all three of its lines open): a peak is assigned to a compound that comparison calls Found or
    # Tentative, or that the reaction timepoint does and that is matched there; a peak look-alikes (Cannot tell apart)
    # share is explained, named to none of them (``alike``). A look-alike alone on a peak leaves it open: it is that
    # compound's, with no word that it is there (a ring-nitration isomer took an unknown's triplet 0.19 ppm off)
    others = {e.get("sample_id") for e in store.list("experiment") if e.get("role") == "target" and e.get("sample_id")} - {own}
    screens = [screen] + [record for sample in (sorted(others) if own else []) for record in [saved_screen(store, sample)] if record]
    assigned, alike = [item for item in assignments.listing(store, screen={}) if item["by"] == "chemist"], []
    for record in screens:
        words = {row["candidate_id"]: result_text.result(row, None, record.get("fragments"))[0] for row in record.get("results", [])}
        app = [item for item in assignments.from_screen(store, record) if words.get(item["candidate_id"]) in ("found", "tentative", "apart")]
        claims = {}
        for item in app:
            claims.setdefault((item["experiment_id"], round(item["peak"]["ppm"], 4), item["peak"]["ppm2"]), set()).add(item["candidate_id"])
        for item in app:
            if words[item["candidate_id"]] != "apart" or states.get(item["candidate_id"]) in ("found", "tentative"):
                assigned.append(item)
            elif len(claims[(item["experiment_id"], round(item["peak"]["ppm"], 4), item["peak"]["ppm2"])]) > 1:
                alike.append(item)
    assigned += [{"experiment_id": item["place"]["experiment_id"], "candidate_id": item["candidate_id"], "by": "consultation",
                  "peak": dict(item["place"]["signal"], range=item["place"].get("range"))}
                 for item in (_credited(store) if credits else []) if item["place"].get("range")]   # the model's (``credit``)
    spectra, timepoints = [], {}
    # a reference tube (an aliquot of a sibling run, an isolated compound) is read, never compared: its spectra come
    # last, named with the chemist's words for the tube, and none of their signals is open (``_unexplained``)
    aside = {sample for sample, record in tubes.items() if record.get("role") == REFERENCE_ROLE}
    filed = sections(store)   # the section each timepoint is filed in: "Crude", "Clean reference", "Column fraction group 1"

    def timepoint(sample):
        record = tubes.get(sample, {})
        named = record.get("role") if sample in aside else filed.get(sample, "Crude")
        return timepoints.setdefault(sample, f"T{len(timepoints) + 1} ({named}"
                                     + (f": {record.get('name') or sample}, not compared" if sample in aside else "") + ")")

    _pick_maps(store, settings)
    read_only = set()
    for experiment in sorted(store.list("experiment"), key=lambda item: item.get("sample_id", own) in aside):
        if experiment.get("role") != "target":
            continue
        if experiment.get("sample_id", own) in aside:
            read_only.add(experiment["id"])
        table = _table(store, experiment, settings)
        if table is None:
            continue
        _mark(table, [item for item in assigned if item["experiment_id"] == experiment["id"]], labels,
              [item for item in alike if item["experiment_id"] == experiment["id"]])
        spectra.append(dict(table, label=f"S{len(spectra) + 1}", timepoint=timepoint(experiment.get("sample_id", own)),
                            experiment_id=experiment["id"]))
    polarity, tolerance = polarity_setting(settings), settings.get("mz_tolerance_da", .3)
    lcms = []   # the reaction timepoint's run is kept in the settings, another timepoint's as an ``lcms-run`` record
    for sample, run in [(own, settings)] + [(record["sample_id"], record) for record in store.list("lcms-run")]:
        mode, peaks = polarity_setting(run) if run.get("ms_polarity") else polarity, []
        if run.get("lcms_peaks"):
            from .lcms import peak_lines
            # one line per peak, the same peaks in both: a peak with neither ions nor a UV share is in neither (a run
            # holding one put every later line one place off, and a chosen LC-MS peak past the last line failed)
            shown = [peak for peak in run["lcms_peaks"] if peak["ions"] or peak.get("area_fraction") is not None]
            lines = peak_lines({"peaks": shown, "trace": run.get("lcms_trace")},
                               [(item["label"], item["smiles"]) for item in listed], tolerance, mode)
            peaks = [{"retention_time_min": peak["retention_time_min"], "zone": peak.get("zone"),
                      "ions": [{"mz": ion["mz"], "polarity": ion.get("polarity")} for ion in peak["ions"]]} for peak in shown]
        elif run is not settings and run.get("observed_mz"):   # a run read as one summed spectrum
            lines = ["ions of the whole run: " + ", ".join(f"m/z {mz:g}" for mz in run["observed_mz"])]
        else:
            continue
        lcms.append({"timepoint": timepoint(sample), "lines": lines, "sample_id": sample, "peaks": peaks,
                     "tolerance_da": tolerance, "polarity": mode, "raw": list(run.get("lcms_peaks") or []),
                     "unexplained": _unexplained_ions(run.get("lcms_peaks") or [], listed, tolerance, mode)})
    shared = _batch_shared(store)
    for run in lcms:   # what the reactions of a compared batch share, beside each run its claims are checked against
        run["shared"] = shared
    masses = None
    if settings.get("observed_mz") and not settings.get("lcms_peaks"):
        masses = {"mz": list(settings["observed_mz"]), "polarity": polarity, "tolerance_da": tolerance,
                  "typed": not settings.get("lcms_source")}
    fragments = screen.get("fragments") or {}
    left = candidate_pool.inputs(store, screen) or {}
    elements = _drawn_elements(store)
    if masses:   # a typed mass has no isotope peaks: every formula of the scheme's elements is given
        masses["unexplained"] = [{"mz": float(mz), "polarity": polarity, "halogens": None, "pattern": None}
                                 for mz in masses["mz"] if not any(_fits(item["smiles"], mz, tolerance, polarity, typed=masses["typed"])
                                                                   for item in listed)]
    return {"reaction": {key: reaction.get(key) or [] for key in ("reactants", "reagents", "products")}
            | {key: str(reaction.get(key) or "").strip() for key in ("conditions", "reaction_solvent", "workup")}
            # the chemist's notes in the scheme panel (sent with the scheme)
            | {"notes": str(settings.get("notes") or "").strip()},
            "listed": listed, "masses": masses, "spectra": spectra, "lcms": lcms, "elements": elements,
            "reported": reported.for_listed([candidate for candidate in store.list("candidate") if candidate.get("included", True)], labels),
            # with no NMR spectrum (an analysis from LC-MS alone) the masses are judged by mass alone: what they leave is known
            "unexplained": {"compared": False, "spectra": []} if not unexplained else
            _unexplained(store, [spectrum for spectrum in spectra if spectrum["experiment_id"] not in read_only],
                         reaction, labels, compared=any(item["word"] for item in listed)
                         or (not spectra and any(run.get("unexplained") for run in lcms)), known=known),
            "open": {"fragments": [item["text"] for item in fragments.get("fragments", [])
                                   if item["id"] in fragments.get("unexplained", [])],
                     "masses": list(left.get("unexplained_mz", []))}}


def undecided(data: dict) -> list[str]:
    """Labels of the listed compounds the comparison calls Tentative or Cannot tell apart: what an experiment could
    settle. A scheme reagent's ion, its counter-ion and the same species uncharged are left out (``_reagent_ions``)."""
    ions = _reagent_ions(data)
    return [item["label"] for item in data["listed"] if item["word"] in (_word("tentative"), _word("apart")) and item["label"] not in ions]


def _reagent_ions(data: dict) -> set:
    """Labels of the scheme's reagent ions (acetate and sodium from sodium acetate) and of listed compounds that are
    the same species uncharged (acetic acid), as the app's own advice leaves them out (``next_experiment.reagent_ions``):
    on a real crude all three replies spent their experiments on acetate against acetic acid."""
    from .next_experiment import reagent_ions
    return reagent_ions([{"id": item["label"], "smiles": item["smiles"], "source": item["role"]} for item in data["listed"]])


def _about(spectrum) -> str:
    said = [spectrum["kind"]]
    if spectrum["frequency_mhz"]:
        said.append(f"{spectrum['frequency_mhz']:.0f} MHz")
    if spectrum["solvent"]:
        said.append(str(spectrum["solvent"]))
    if spectrum.get("picture"):
        said.append("read by a model from a picture of the spectrum, not measured here")
    return ", ".join(said + [f"timepoint {spectrum['timepoint']}"])


N15_SAID = (" The 1H-15N map is the direct test of where a group sits on nitrogen: an N-CH shows a cross-peak to the "
            "nitrogen, an O-CH does not (read_map, map_partners).")   # never opened in a run that had to tell N- from O-alkylation


def sections_said(data) -> str:
    """The method of the sections the spectra are filed in, when one is not the crude: "" otherwise."""
    named = {str(item["timepoint"]).partition("(")[2].rstrip(")") for item in data["spectra"] + data.get("lcms", [])}
    if all(name == "Crude" or name.startswith("reference") for name in named):   # a reference tube says what it is itself
        return ""
    return (" Each timepoint names its section: a Clean reference is a pure compound's spectrum, evidence of that compound's "
            "shifts and not of what the crude holds; a Column fraction group holds a subset of the crude's compounds, "
            "concentrated so that minor ones show, and every compound in it was in the crude; Crude 2 and on are later "
            "timepoints of the same reaction.")


def spectra_said(data) -> str:
    """The spectra by the labels the tools take, for the first text of both Claude modes, with what a 1H-15N map
    answers where one was measured."""
    spectra = data["spectra"]
    solvents = {spectrum["solvent"] for spectrum in spectra}
    one = len(solvents) == 1 and None not in solvents   # said once for all
    groups = {}
    for spectrum in spectra:   # by timepoint: a reference tube's long name was said with each of its spectra
        said = [spectrum["label"], spectrum["kind"]] + ([f"{spectrum['frequency_mhz']:.0f} MHz"] if spectrum["frequency_mhz"] else [])
        said += ([] if one or not spectrum["solvent"] else [str(spectrum["solvent"])]) + (["read by a model from a picture, not measured"] if spectrum.get("picture") else [])
        groups.setdefault(str(spectrum["timepoint"]), []).append(" ".join(said))
    text = "; ".join(f"{timepoint}: {', '.join(said)}" for timepoint, said in groups.items()) or "no spectrum"
    return (text + (f"; all in {next(iter(solvents))}" if one and spectra else "") + "." + sections_said(data)
            + (N15_SAID if any("15N" in str(spectrum["kind"]) for spectrum in spectra) else ""))




def _table(store, original, settings):
    """The picked peaks of one spectrum, or None for a kind of spectrum the app does not pick peaks in."""
    from .processed_spectra import effective_experiment
    from .screening_workflow import focus

    experiment = effective_experiment(store, original)
    isotopes, kind = experiment["isotopes"], str(experiment["kind"])
    table = {"kind": kind, "isotopes": isotopes, "frequency_mhz": experiment["axes"][0].get("frequency_mhz"),
             "solvent": experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"),
             "picture": bool(original.get("from_picture"))}   # its peaks were read from a picture, not measured here
    try:
        if experiment["dimension"] == 1 and isotopes[0] in ("19F", "31P"):
            columns, peaks = _heteronucleus(store, experiment)
        elif experiment["dimension"] == 1 and isotopes[0] in ("1H", "13C"):
            columns, peaks = _one_dimension(store, experiment)
        elif experiment["dimension"] == 2:
            columns, peaks = _two_dimensions(store, experiment, settings)
        else:
            return None
    except (KeyError, ValueError) as error:   # one unreadable spectrum must not keep the rest from being sent
        columns, peaks = f"its peaks could not be read ({error})", []
    if columns is None:
        return None
    picks = focus(store, experiment)
    if picks is not None:
        columns, peaks = _picked_only(experiment, columns, peaks, picks)
    return dict(table, columns=columns, peaks=peaks)


def _picked_only(experiment, columns, peaks, picks):
    """A spectrum's table where the chemist cleared the app's peaks (``screening_workflow.focus``): its 1D rows already
    hold the chemist's picks alone (``knowns.conditioned``, the measured multiplets); a pick no row holds is added, and
    a map's cross-peaks are the picks themselves. Said in the columns, so that both Claude modes read these alone."""
    from .screening_workflow import PICK_REACH_PPM

    def held(pick):
        return any(min(peak.get("range") or [peak["ppm"]]) - PICK_REACH_PPM <= pick["positions"][0]
                   <= max(peak.get("range") or [peak["ppm"]]) + PICK_REACH_PPM for peak in peaks)
    if experiment["dimension"] == 2:
        places = 1 if "13C" in experiment["isotopes"] else 2
        peaks = [{"ppm": pick["positions"][0], "ppm2": pick["positions"][1],
                  "text": f"{pick['positions'][0]:.2f} / {pick['positions'][1]:.{places}f}"}
                 for pick in sorted(picks, key=lambda pick: -pick["positions"][0])]
    else:
        peaks = sorted(peaks + [{"ppm": pick["positions"][0], "ppm2": None, "text": f"{pick['positions'][0]:.3f} (picked by the chemist)"}
                                for pick in picks if not held(pick)], key=lambda peak: -peak["ppm"])
    medium = "" if experiment["dimension"] == 2 else ", with the lines the app takes away as the medium (NMR solvent, water, standard)"
    return (columns + f"; ONLY THE {len(picks)} PEAK{'' if len(picks) == 1 else 'S'} THE CHEMIST PICKED{medium}: the chemist "
            "cleared the app's peaks on this spectrum and asked that only these be analyzed"), peaks


def _one_dimension(store, experiment):
    from .experimental_splitting import current_result
    from .knowns import conditioned

    isotope = experiment["isotopes"][0]
    measured = current_result(store, experiment["id"]) if isotope == "1H" else None
    if measured:
        rows = measured["bundle"]["multiplets"]
        largest = max((row.get("integral") or 0. for row in rows), default=0.) or 1.
        areas = {row["id"]: 100 * (row.get("integral") or 0.) / largest for row in rows}
        return (f"multiplets: shift in ppm (pattern, J in Hz, relative area with the largest = 100); the "
                f"{sum(area < SMALLEST_AREA for area in areas.values())} with an area under {SMALLEST_AREA:g} are left out",
                [{"ppm": row["ppm"], "ppm2": None, "range": sorted(row["range_ppm"]), "size": areas[row["id"]],
                  "text": f"{row['ppm']:.2f} ({row['category']}" + _couplings(row.get("couplings_hz")) + f", {areas[row['id']]:.1f})"}
                 for row in sorted(rows, key=lambda row: -row["ppm"]) if areas[row["id"]] >= SMALLEST_AREA])
    scan = conditioned(store, experiment)
    tallest = max((peak["baseline_corrected_intensity"] for peak in scan["peaks"]), default=0.) or 1.
    heights = [(peak, 100 * peak["baseline_corrected_intensity"] / tallest) for peak in scan["peaks"]]
    small = sum(height < SMALLEST_AREA for _, height in heights)
    # 1H to 0.001 ppm (0.4 Hz at 400 MHz), so that a coupling can be read from the lines of a multiplet; at 0.01 ppm
    # a 12.3 Hz doublet at 500 MHz read as 10 Hz.
    places = 3 if isotope == "1H" else 1
    return (f"peaks: shift in ppm (relative height with the tallest = 100); the {small} with a height under "
            f"{SMALLEST_AREA:g} are left out",
            [{"ppm": peak["ppm"], "ppm2": None, "size": height, "text": f"{peak['ppm']:.{places}f} ({height:.1f})"}
             for peak, height in sorted(heights, key=lambda item: -item[0]["ppm"]) if height >= SMALLEST_AREA])


def _couplings(values):
    """", J = 7.1, 16.0": each different coupling once (a quartet's J is stored three times)."""
    different = list(dict.fromkeys(f"{value:.1f}" for value in values or []))
    return ", J = " + ", ".join(different) if different else ""


# The peaks of each 2D map as the question gives them, by what was picked (``_map_key``). Picking a map is pure Python
# and takes seconds a map: on a chemist's experiment with HSQC, HMBC and COSY the question took 29 s, run in the
# window's process up to three times an analysis (the first look, the second, and the cost estimate after every
# change), and those threads held the interpreter so long that the window stalled for 1.5-3 s at a time and once for
# 14 s ("window strobing" during the consultation). Now a process of its own picks them, once a map.
_MAPS: dict[str, tuple] = {}
_MAPS_LOCK = threading.Lock()
MAPS_TIME_LIMIT_S = 900


def _map_key(experiment, settings) -> str:
    return json.dumps([experiment["data_hash"], [axis["values_hash"] for axis in experiment["axes"]], experiment["isotopes"],
                       str(experiment["kind"]), settings.get("screening_tolerances", {})], sort_keys=True)


def _window_process() -> bool:
    """Whether this process shows the app's window (a Qt application runs in it)."""
    import sys
    widgets = sys.modules.get("PySide6.QtWidgets")
    return widgets is not None and widgets.QApplication.instance() is not None


def _pick_maps(store, settings) -> None:
    """Have the 2D maps of ``store`` that are not picked yet picked in a process of its own, and keep their peaks.

    The thread that waits holds nothing the window needs. When the process cannot run, the maps are picked here, as
    before (``_two_dimensions``). A process with no window (the analysis's own) picks them here too: it scanned the
    same maps for the comparison already (``multispectral._kept_scan``), and a second process scanned them again
    (2.3 s of a crude's analysis)."""
    from .processed_spectra import effective_experiment

    if not _window_process():
        return

    wanted = {}
    for original in store.list("experiment"):
        if original.get("role") == "target" and original.get("dimension") == 2:
            try:
                key = _map_key(effective_experiment(store, original), settings)
            except (KeyError, ValueError, OSError):
                continue
            if key not in _MAPS:
                wanted[original["id"]] = key
    if not wanted:
        return
    with _MAPS_LOCK:   # a second caller (the estimate beside the first look) waits for these rather than repeat them
        wanted = {identifier: key for identifier, key in wanted.items() if key not in _MAPS}
        if not wanted:
            return
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory(prefix="shift-happens-maps-") as folder:
            out = Path(folder) / "maps.json"
            options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                       "timeout": MAPS_TIME_LIMIT_S}
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NO_WINDOW
            source = str(Path(__file__).resolve().parents[1])
            options["env"] = dict(os.environ, PYTHONPATH=os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])]))
            try:
                subprocess.run([sys.executable, "-m", __name__, "maps", str(store.path), str(out), *wanted], **options)
                picked = json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
        for identifier, key in wanted.items():
            if identifier in picked:
                _MAPS[key] = tuple(picked[identifier])


def pick_maps_beside(path) -> threading.Thread:
    """``_pick_maps`` of the experiment in ``path`` on a thread of its own (its own connection to the store), started
    now: a caller that asks for the maps later waits for that process rather than start one (``_MAPS_LOCK``)."""
    def pick():
        from .providers import load_settings
        from .store import Store
        try:
            with Store(Path(path)) as store:
                _pick_maps(store, load_settings(store))
        except Exception:   # the caller that needs them picks them itself
            pass

    thread = threading.Thread(target=pick, name="pick maps", daemon=True)
    thread.start()
    return thread


def _maps_main(argv) -> int:
    """The process that picks maps: ``maps <experiment folder> <output json> <experiment id>...``."""
    from .processed_spectra import effective_experiment
    from .providers import load_settings
    from .store import Store

    folder, out, identifiers = argv[0], Path(argv[1]), argv[2:]
    picked = {}
    with Store(Path(folder)) as store:
        settings = load_settings(store)
        for identifier in identifiers:
            try:
                picked[identifier] = list(_two_dimensions(store, effective_experiment(store, store.get("experiment", identifier)),
                                                          settings))
            except (KeyError, ValueError):
                continue
    out.write_text(json.dumps(picked), encoding="utf-8")
    return 0


def _two_dimensions(store, experiment, settings):
    key = _map_key(experiment, settings)
    if key not in _MAPS:
        _MAPS[key] = _pick_map(store, experiment, settings)
    columns, peaks = _MAPS[key]
    return columns, [dict(peak) for peak in peaks]   # the caller marks the peaks it is given


def _diagonal_sign(axes, data) -> int:
    """+1 or -1, the sign of a phase-sensitive 1H / 1H map's diagonal (its strongest hundredth of diagonal points), or 0
    when they disagree (a magnitude or badly phased map): what a ROESY's or NOESY's cross-peaks are read against."""
    import numpy as np

    x, y = (np.asarray(axis, dtype=float) for axis in axes)
    z = np.asarray(data, dtype=float)
    sample = z.ravel()[::max(1, z.size // 200_000)]
    z = z - np.median(sample)
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
    if min(z.max(), -z.min()) <= 10 * noise:   # one sign above the noise: a magnitude map, whose signs say nothing
        return 0
    inside = (x >= min(y[0], y[-1])) & (x <= max(y[0], y[-1]))
    rows = np.clip(np.round((x[inside] - y[0]) / (y[-1] - y[0]) * (len(y) - 1)).astype(int), 0, len(y) - 1)
    on = z[rows, np.flatnonzero(inside)]
    if not on.size:
        return 0
    top = on[np.argsort(np.abs(on))[-max(1, on.size // 100):]]
    return int(np.sign(top.sum())) if abs(top.sum()) > .5 * np.abs(top).sum() else 0


def _pick_map(store, experiment, settings):
    from .multispectral import hc_kind, scan_cosy, scan_hc
    from .spectral_screen import DEFAULT_TOLERANCES

    axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
    data = store.read_array(experiment["data_hash"])
    if experiment["isotopes"] == ["1H", "1H"]:   # COSY, TOCSY, ROESY, NOESY: cross-peaks on both sides of the diagonal
        peaks = scan_cosy(experiment, axes, data)["peaks"]
        kind = str(experiment["kind"]).upper()
        diagonal = _diagonal_sign(axes, data) if ("ROESY" in kind or "NOESY" in kind) else 0
        if not diagonal:
            return ("cross-peaks: 1H / 1H in ppm",
                    [{"ppm": peak["positions"][0], "ppm2": peak["positions"][1],
                      "text": f"{peak['positions'][0]:.2f} / {peak['positions'][1]:.2f}"} for peak in peaks])
        return ("cross-peaks: 1H / 1H in ppm, each with its sign against the diagonal's: opposite is through space (an "
                + ("ROE" if "ROESY" in kind else "NOE") + "); same is chemical exchange between the two shifts"
                + (" or a TOCSY transfer" if "ROESY" in kind else " (or the NOE of a slowly tumbling molecule)"),
                [{"ppm": peak["positions"][0], "ppm2": peak["positions"][1],
                  "text": f"{peak['positions'][0]:.2f} / {peak['positions'][1]:.2f} "
                          + ("(same)" if (peak["intensity"] > 0) == (diagonal > 0) else "(opposite)")} for peak in peaks])
    if set(experiment["isotopes"]) == {"1H", "13C"} and hc_kind(experiment):
        scan = scan_hc(experiment, axes, data, dict(DEFAULT_TOLERANCES, **settings.get("screening_tolerances", {})))
        peaks = scan["peaks"]
        # an edited map: CH and CH3 against CH2; no sign where it cannot be read (magnitude, or out of phase)
        signed = scan.get("signs_usable", True) and len({peak["intensity"] > 0 for peak in peaks}) == 2
        return ("cross-peaks: 1H / 13C in ppm" + (" (+ or -: the sign of the peak in an edited map)" if signed else ""),
                [{"ppm": peak["positions"][0], "ppm2": peak["positions"][1],
                  "text": f"{peak['positions'][0]:.2f} / {peak['positions'][1]:.1f}"
                          + ((" (+)" if peak["intensity"] > 0 else " (-)") if signed else "")}
                 for peak in sorted(peaks, key=lambda peak: -peak["positions"][0])])
    if experiment["isotopes"] == ["1H", "15N"]:
        # Listed, never picked: no 15N shift is predicted, so nothing is compared with it; and on a real crude's magnitude
        # 1H-15N HMBC the t1 noise of strong lines gave 993 maxima that stand out of their row and column, two of them the
        # one cross-peak an analyst used (1.455 / 175.8). map_partners flags those ridges at a chosen 1H signal.
        return ("1H / 15N map, not compared with any compound (no 15N shift is predicted) and its cross-peaks not picked (the t1 "
                "noise of strong lines leaves hundreds of maxima): read it at a 1H signal with map_partners, which marks t1-noise "
                "ridges, or with read_map and view"), []
    return None, []


def _heteronucleus(store, experiment):
    """A 19F or 31P spectrum's signals (``fluorine_evidence.read``), its 13C satellites left out."""
    from .fluorine_evidence import read

    signals = [signal for signal in read(store, experiment)["signals"] if not signal["satellite_of"]]
    return (f"signals: shift in ppm (pattern, J in Hz, share of the {experiment['isotopes'][0]} area in %)",
            [{"ppm": signal["ppm"], "ppm2": None, "size": 100 * signal["share"],
              "text": f"{signal['ppm']:.2f} ({signal['pattern']}" + _couplings(signal["couplings_hz"])
                      + f", {100 * signal['share']:.1f})"} for signal in signals])


def _mark(table, assigned, labels, alike=()):
    """Write on each peak the listed compounds it is assigned to; a place only the chemist picked is added as a peak.
    A peak of ``alike`` (look-alikes share it) is marked ``alike``: explained, named to none."""
    from .assignments import same_peak

    for peak in table["peaks"]:
        peak["assigned"] = []
        peak["alike"] = any(same_peak(record["peak"], peak, table["isotopes"]) for record in alike)
    for record in assigned:
        label, place = labels.get(record["candidate_id"]), record["peak"]
        if label is None or place.get("ppm") is None:
            continue
        if record["by"] == "consultation":   # the model gave the whole multiplet: every peak inside its range
            if table["isotopes"] != ["1H"]:
                continue
            low, high = place["range"]
            hits = [peak for peak in table["peaks"] if low <= peak["ppm"] <= high]
        else:
            hits = [peak for peak in table["peaks"] if same_peak(place, peak, table["isotopes"])]
        # a place only the chemist picked, or a multiplet a reply credited with no picked peak inside (the typed table reads
        # multiplets from 5 times the noise, the comparison's picker from 6), is added as a peak
        if not hits and record["by"] in ("chemist", "consultation"):
            at = [place["ppm"]] + ([place["ppm2"]] if place.get("ppm2") is not None else [])
            hits = [{"ppm": place["ppm"], "ppm2": place.get("ppm2"), "assigned": [],
                     "text": " / ".join(f"{value:.2f}" for value in at)
                             + (" (picked by the chemist)" if record["by"] == "chemist" else " (credited by an earlier reply)")}]
            table["peaks"] += hits
        for peak in hits:
            if label not in peak["assigned"]:
                peak["assigned"].append(label)


# ---- what no listed compound explains ---------------------------------------------------------------------------
# A smarter question to the model: on a column fraction the model proposed 21 structures and missed
# the one that mattered, while a chemist reading the same data started from what nothing explained: two doublets
# sharing a 12.5 Hz coupling (a trans CH=CH-N) and an ion with the isotope pattern of two chlorines. The question now
# leads with that, grouped as a chemist reads it: multiplets with their couplings and partners, 13C and 19F signals,
# and ions with their isotope patterns and the formulas they allow.
SHARED_J = (.6, .05)      # two multiplets share a coupling when their J agree within 0.6 Hz or 5 %
SMALLEST_SHARED_J = 3.    # couplings under this are too common to pair two signals by
REACH_1H = .02            # ppm past a multiplet's range in which a cross-peak's 1H is taken as that multiplet's
MOST_UNEXPLAINED = 30     # multiplets, peaks or ions of one spectrum or run given in the lead
MOST_FORMULAS = 8
MOST_IONS = 8             # unexplained LC-MS ions of one run given in the lead, the tallest (a crude run holds dozens)
MOST_WITH = 12            # co-eluting ions given with an unexplained ion, the tallest
SAME_ION_MIN = .3         # an ion this close in time to a taller one of the same m/z and mode is the same compound's
RATIOS = {"N": 1.3, "O": 1.2, "F": 6., "Cl": .8, "Br": .8, "S": .8, "P": .3, "Si": .5}   # most atoms per carbon (golden rules)
SOLVENT_13C_PPM = 1.      # 13C peaks this close to the residual solvent's shift are its own multiplet
MOST_ATOMS = {"N": 6, "O": 8, "F": 9, "S": 3, "P": 2, "Si": 2, "B": 2, "Cl": 4, "Br": 4, "I": 2}   # per formula
VALENCE = {"C": 4, "Si": 4, "N": 3, "P": 3, "B": 3, "O": 2, "S": 2, "H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1}
_FITS: dict = {}          # 1H multiplets of a spectrum fitted here, by its data: fitting takes seconds


def _fits(smiles, mz, tolerance, polarity, typed=False) -> bool:
    """Whether an ion of this structure (or, for a typed mass, the molecule itself) is at ``mz``."""
    from .ions import matches
    try:
        return bool(smiles and matches(smiles, [mz], tolerance_da=tolerance, polarity=polarity, neutral=typed))
    except Exception:   # a structure the ion table cannot read explains nothing here
        return False


def _unexplained_ions(peaks, listed, tolerance, polarity) -> list[dict]:
    """The ions of a run that no listed compound fits, one per peak and mode (the tallest), with its isotope pattern:
    ``[{retention_time_min, mz, polarity, halogens, pattern: [M+2, M+4] or None}]``; peaks too small to look for a
    structure for (``lcms.combine``'s ``hand_on``) and the injection and wash zones are left out."""
    from .ions import observed_pattern
    from .lcms import combine

    if not peaks:
        return []
    left = combine([(item["id"], item["label"], item["smiles"]) for item in listed], {}, [], tolerance, peaks, polarity)["unassigned"]
    found = []
    for group in left:
        if not group.get("hand_on") or group.get("zone"):
            continue
        peak = next((peak for peak in peaks if peak["retention_time_min"] == group["retention_time_min"]), {})
        for mode in dict.fromkeys(group["polarity"]):
            height, mz = max((height or 0., mz) for mz, height, own in zip(group["mz"], group["heights"], group["polarity"]) if own == mode)
            ion = next((ion for ion in peak.get("ions", []) if ion["mz"] == mz), {})
            spectrum = (peak.get("spectra") or {}).get(ion.get("signal"))
            # a mass counts only with a clear peak in its extracted trace, but fragments are clues
            # even when weak: every other ion with a real trace peak at this time, in this mode, goes with it
            others = sorted(((float(other_mz), float(other_height)) for other_mz, other_height, _, other_mode in peak.get("all_ions") or []
                             if (other_mode or mode) == mode and abs(other_mz - mz) > tolerance), key=lambda pair: -pair[1])
            found.append({"retention_time_min": group["retention_time_min"], "mz": float(mz), "polarity": mode, "height": height,
                          "halogens": group["halogens"][group["mz"].index(mz)], "snr": ion.get("snr"),
                          "with": [(other_mz, other_height / height) for other_mz, other_height in others[:MOST_WITH]] if height else [],
                          "pattern": observed_pattern(spectrum, mz, 1, tolerance) if spectrum else None})
    merged = []   # one compound eluting over a broad peak is picked as several peaks: one line, with its time span
    for item in sorted(found, key=lambda item: -item["height"]):
        same = next((other for other in merged if other["polarity"] == item["polarity"] and abs(other["mz"] - item["mz"]) <= tolerance
                     and other["span"][0] - SAME_ION_MIN <= item["retention_time_min"] <= other["span"][1] + SAME_ION_MIN), None)
        if same:
            same["span"] = [min(same["span"][0], item["retention_time_min"]), max(same["span"][1], item["retention_time_min"])]
        else:
            merged.append(dict(item, span=[item["retention_time_min"]] * 2))
    return merged[:MOST_IONS]


def formulas(mass: float, elements, tolerance: float = .3, fixed: dict | None = None, ion: bool = False) -> list[tuple[str, float]]:
    """Neutral formulas of ``elements`` (C and H always) whose monoisotopic mass is within ``tolerance`` of ``mass``:
    ``[(formula in Hill order, mass)]``, closest first. Only formulas of a closed-shell molecule are kept (a whole,
    non-negative count of rings and double bonds) whose element ratios lie within Kind and Fiehn's "seven golden
    rules" (BMC Bioinformatics 2007, 8:105: H/C 0.2-3.1 and the heteroatom/C limits in ``RATIOS``), with at most
    ``MOST_ATOMS`` of each other element; ``fixed`` sets the count of an element ({"Cl": 2, "Br": 0}, as an isotope
    pattern says). With ``ion`` (the mass is that of a molecule seen as [M+H]+ or [M-H]-) a formula needs an N or O,
    the site electrospray protonates or deprotonates."""
    from itertools import product
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    weight = {element: table.GetMostCommonIsotopeMass(element) for element in VALENCE}
    others = [element for element in sorted(set(elements) - {"C", "H"}) if element in VALENCE]
    fixed = {element: count for element, count in (fixed or {}).items() if element in others or count == 0}
    spans = [[fixed[element]] if element in fixed else range(MOST_ATOMS.get(element, 2) + 1) for element in others]
    found = []
    for counts in product(*spans):
        rest = mass - sum(weight[element] * count for element, count in zip(others, counts))
        for carbons in range(1, int((rest + tolerance) // 12) + 1):
            left = rest - 12. * carbons
            low, high = max(0, int(-(-(left - tolerance) // weight["H"]))), int((left + tolerance) // weight["H"])
            for hydrogens in range(low, high + 1):
                composition = dict(zip(others, counts), C=carbons, H=hydrogens)
                bonds = sum(count * (VALENCE[element] - 2) for element, count in composition.items())
                if bonds < -2 or bonds % 2:   # rings + double bonds = bonds / 2 + 1 must be whole and not negative
                    continue
                exact = sum(weight[element] * count for element, count in composition.items())
                if abs(exact - mass) <= tolerance and .2 <= hydrogens / carbons <= 3.1 and (
                        not ion or composition.get("N", 0) + composition.get("O", 0)) and all(
                        composition.get(element, 0) <= limit * carbons for element, limit in RATIOS.items()):
                    order = ["C", "H"] + others
                    found.append(("".join(f"{element}{count if count > 1 else ''}" for element in order
                                          if (count := composition.get(element, 0))), exact))
    return sorted(found, key=lambda item: (abs(item[1] - mass), item[0]))


def _formula_words(mass: float, elements, tolerance: float, halogens=None, pattern=None, ion: bool = True) -> str:
    """"formulas of C, H, Cl, N, O within 0.05 with two Cl: C15H19Cl2NO (299.084), ..." for one neutral mass, or, when
    more than ``MOST_FORMULAS`` fit, only how many: at unit resolution hundreds fit a mass near 300, and no order of
    them is reliable (in two real cases the right one was 3rd of 472 and 220th of 2,121)."""
    fixed = {}
    if halogens:   # the isotope pattern names the chlorines and bromines
        fixed = {"Cl": 0, "Br": 0} | {element: {"one": 1, "two": 2}[word] for word, element in re.findall(r"(one|two) (Cl|Br)", halogens)}
        if "Br and Cl" in halogens:
            fixed = {"Cl": 1, "Br": 1}
    elif pattern is not None and pattern[0] < .2:   # no M+2 worth a chlorine or bromine
        fixed = {"Cl": 0, "Br": 0}
    found = formulas(mass, elements, tolerance, fixed, ion)
    which = f"of {', '.join(elements)} within {tolerance:g}" + (f" with {halogens}" if halogens else "")
    if not found:
        return f"no formula {which}"
    if len(found) > MOST_FORMULAS:
        return f"{len(found)} formulas {which} fit at this resolution, too many to name"
    return f"formulas {which}: " + ", ".join(f"{formula} ({exact:.3f})" for formula, exact in found)


def _multiplets(store, experiment) -> list[dict]:
    """The 1H multiplets of one spectrum: those measured for it (Mnova or the app's line fitting), else fitted here by
    the same line fitting and kept for the process. Each ``{ppm, range_ppm, category, couplings_hz}``. Fitted on the
    raw spectrum: on it with the medium's pedestal taken off, the rise of a solvent line's base within 20-90 Hz of it
    (steeper than the pedestal's 50 Hz scale follows) was fitted as small multiplets no trace showed (``_hydrogens``
    reads their hydrogens over the pedestal instead). On a spectrum whose app peaks the chemist cleared, those that
    hold one of the chemist's picks (``screening_workflow.focus``)."""
    from .experimental_splitting import current_result
    from .screening_workflow import focus, holding_picks

    measured = current_result(store, experiment["id"])
    if measured:
        return measured["bundle"]["multiplets"]
    picks = focus(store, experiment)
    frequency = experiment["axes"][0].get("frequency_mhz")
    key = (experiment["data_hash"], experiment["axes"][0]["values_hash"])
    if key not in _FITS and frequency:
        from .fragments import line_fit
        from .multiplets import measure
        # the line fit the signal table reads too (``fragments.line_fit``, saved with the experiment): the same fit of the
        # same arrays, made once (each took 6 s on a crude's 1H)
        fit = line_fit(store, experiment)
        try:
            _FITS[key] = measure(store.read_array(key[1]), store.read_array(key[0]), frequency, fit=fit)["multiplets"] if fit else []
        except (ValueError, RuntimeError):   # a spectrum the line fitting cannot read gives no multiplets
            _FITS[key] = []
    return _FITS.get(key, []) if picks is None else holding_picks(_FITS.get(key, []), picks)


def _hydrogens(store, experiment, labels):
    """(hydrogens in a ppm range, words for the unit) from the amounts the analysis measured in this spectrum:
    hydrogens of one equivalent of the compound set to 1; None when no amounts were measured."""
    from . import amounts, tubes

    try:
        record = tubes.current(store)
    except Exception:   # amounts are a help here, never a reason for the question to fail
        return None
    ids = {experiment["id"], experiment.get("source_experiment_id")}
    tube = next((tube for tube in (record or {}).get("tubes", []) if tube.get("measured") and tube.get("experiment_id") in ids), None)
    if tube is None or not tube["measured"].get("unit_area"):
        return None
    axis, data = store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"])
    x, flat, _ = amounts.baseline(axis, data - tubes._pedestal_of(store, experiment, axis, data))   # read over the medium's base
    unit, label = tube["measured"]["unit_area"], labels.get(tube["reference"]["id"], "the reference compound")
    return (lambda low, high: amounts.integral(x, flat, low, high) / unit), f"hydrogens, with one H of {label} = 1"


def _unexplained(store, spectra, reaction, labels, compared: bool, known=None) -> dict:
    """What no listed compound explains in the NMR spectra: ``{"compared", "spectra": [{label, about, kind, unit,
    items: [{ppm, range, text, ...}], shown, of}]}``. A 1H multiplet is unexplained when no peak inside it is
    assigned (``_mark``) and it lies outside the residual-solvent windows; each carries its pattern, couplings,
    hydrogens, the unexplained multiplets it shares a coupling with or has a COSY cross-peak to, and the carbons of
    unassigned HSQC cross-peaks at its shift. Before the comparison (``compared`` False) only the chemist's
    assignments explain anything.

    With ``known`` (``{experiment id: [ppm]}`` from ``knowns.explained``) a multiplet with a known's line inside its
    range, or a 13C peak within ``knowns.MATCH_PPM`` of one, is explained too. No size cut applies anywhere: every
    multiplet read (its tallest line 5 times the noise, ``fragments.multiplets_of``) and every picked 13C peak is an
    item (a peak is cut by the noise alone, never by the size of another peak); ``MOST_UNEXPLAINED`` caps what the lead shows, and ``of`` says how many there are."""
    from .processed_spectra import effective_experiment
    from .processing import RESIDUAL_13C, normalize_solvent
    from .knowns import MATCH_PPM, conditioned
    from .spectral_screen import FOOT_PPM, FOOT_SHARE
    from .tubes import known_windows

    found, left = [], []
    cosy = [peak for spectrum in spectra if "COSY" in spectrum["kind"].upper() for peak in spectrum["peaks"]]
    maps = [spectrum for spectrum in spectra if set(spectrum["isotopes"]) == {"1H", "13C"} and len(spectrum["isotopes"]) == 2]
    hsqc = [peak for spectrum in maps if "HMBC" not in spectrum["kind"].upper() for peak in spectrum["peaks"] if not (peak["assigned"] or peak.get("alike"))]
    hmbc = [peak for spectrum in maps if "HMBC" in spectrum["kind"].upper() for peak in spectrum["peaks"] if not (peak["assigned"] or peak.get("alike"))]
    for spectrum in spectra:
        isotopes = spectrum["isotopes"]
        if isotopes == ["1H"]:
            experiment = effective_experiment(store, store.get("experiment", spectrum["experiment_id"]))
            windows = known_windows(normalize_solvent(spectrum["solvent"]), reaction)

            def explained(row):   # most of what was picked inside it is assigned (a broad "m" often holds several compounds)
                low, high = sorted(row["range_ppm"])
                inside = [peak for peak in spectrum["peaks"] if low <= peak["ppm"] <= high]
                return sum(peak.get("size", 1.) for peak in inside if peak["assigned"] or peak.get("alike")) > .5 * sum(peak.get("size", 1.) for peak in inside)

            def foot(row):   # every line picked inside it is a taller line's foot or truncation ripple (spectral_screen._foot)
                low, high = sorted(row["range_ppm"])
                inside = [peak for peak in spectrum["peaks"] if low <= peak["ppm"] <= high]
                return bool(inside) and all(any(abs(other["ppm"] - peak["ppm"]) <= FOOT_PPM and peak.get("size", 0.) < FOOT_SHARE * other.get("size", 0.)
                                                for other in spectrum["peaks"]) for peak in inside)

            theirs = (known or {}).get(spectrum["experiment_id"], [])
            medium = [peak["ppm"] for peak in conditioned(store, experiment).get("peaks", []) if peak.get("subtracted")]

            def holds(row, values):
                return any(min(row["range_ppm"]) - .005 <= value <= max(row["range_ppm"]) + .005 for value in values)

            # the spectrum's multiplets outside the medium, open or credited (to a listed compound, a known, water, a
            # residue): the cut is against the largest of them, so explaining a line never lowers it. Against the
            # largest open one, crediting water or ethyl acetate let lines under 1 % of them in (one at -2.889 ppm)
            every = _multiplets(store, experiment)
            pool = [row for row in every
                    if not foot(row) and not any(low <= row["ppm"] <= high for low, high in windows) and not holds(row, medium)]
            counted = _hydrogens(store, experiment, labels)
            if counted:
                measure, unit = counted
                size_of = lambda row: measure(*sorted(row["range_ppm"]))  # noqa: E731
                sizes = [size_of(row) for row in pool]
            else:
                largest = max((row.get("integral") or row.get("fitted_area") or 0. for row in pool), default=0.) or 1.
                size_of = lambda row: 100 * (row.get("integral") or row.get("fitted_area") or 0.) / largest  # noqa: E731
                sizes = [size_of(row) for row in pool]
                unit = "relative area, the largest multiplet outside the medium = 100"
            sided = {round(value, 6): (kind, parent) for value, kind, parent in ((known or {}).get("sides") or {}).get(spectrum["experiment_id"], [])}

            def knows(row):   # the known line inside it that explains it; a satellite, foot or wing only as one (``_side_holds``)
                low, high = sorted(row["range_ppm"])
                return next((value for value in theirs if low - .005 <= value <= high + .005 and (
                    round(value, 6) not in sided or _side_holds(row, every, value, *sided[round(value, 6)]))), None)

            kept = [(row, size) for row, size in zip(pool, sizes) if not explained(row) and knows(row) is None]
            items = [{"ppm": row["ppm"], "range": sorted(row["range_ppm"]), "category": row["category"],
                      "couplings": [abs(j) for j in row.get("couplings_hz") or []], "size": size}
                     for row, size in kept]   # every multiplet read (its tallest line 5 times the noise): no size cut

            def taken(row):   # why a multiplet outside the medium that no listed compound explains is not open ({}: it is)
                low, high = sorted(row["range_ppm"])
                if foot(row):
                    return {"why": "the foot of a taller line"}
                window = next(([w_low, w_high] for w_low, w_high in windows if w_low <= row["ppm"] <= w_high), None)
                if window:
                    return {"why": f"inside the window {window[0]:.2f} to {window[1]:.2f} kept for a solvent"}
                hit = knows(row)
                return {} if hit is None else {"known_at": hit}
            # taken out by a rule for knowns, windows or feet, not given to a listed compound and not the medium: shown
            # apart, on the open items' scale and cut, so that no measured multiplet is invisible (a 1H-only amide
            # coupling: an enaminone's 5.748 d taken as a 13C satellite of dichloromethane placed at 5.57)
            orphans = [dict(why, ppm=row["ppm"], range=sorted(row["range_ppm"]), category=row["category"],
                            couplings=[abs(j) for j in row.get("couplings_hz") or []], size=size_of(row))
                       for row in every if not holds(row, medium) and not explained(row)
                       for why in [taken(row)] if why]
            # resolved patterns first, then the largest: a small doublet says more than a large broad hump
            kept = sorted(items, key=lambda item: (item["category"] in ("s", "m"), -item["size"]))[:MOST_UNEXPLAINED]
            items_shown = sorted(kept, key=lambda item: -item["ppm"])
            lines = _lines(store, experiment, spectrum["peaks"])
            for item in items_shown:
                _describe(item, items_shown, cosy, hsqc, counted is not None, lines, experiment["axes"][0].get("frequency_mhz"), hmbc)
            found.append({"label": spectrum["label"], "about": _about(spectrum), "kind": "1H", "unit": unit,
                          "items": items_shown, "of": len(items), "experiment_id": spectrum["experiment_id"]})
            if orphans:
                left.append({"label": spectrum["label"], "unit": unit, "experiment_id": spectrum["experiment_id"], "items": orphans})
        elif len(isotopes) == 1 and isotopes[0] in ("13C", "19F", "31P"):
            # the deuterated solvent's own 13C multiplet (CDCl3 77.0-77.4, referenced or not) is no compound's
            solvent = RESIDUAL_13C.get(normalize_solvent(spectrum["solvent"])) if isotopes[0] == "13C" else None
            theirs = (known or {}).get(spectrum["experiment_id"], [])
            items = [peak for peak in spectrum["peaks"] if not (peak["assigned"] or peak.get("alike"))
                     and not (solvent is not None and abs(peak["ppm"] - solvent) <= SOLVENT_13C_PPM)
                     and not any(abs(peak["ppm"] - value) <= MATCH_PPM.get(isotopes[0], .4) for value in theirs)]
            kept = sorted(sorted(items, key=lambda peak: -peak.get("size", 0.))[:MOST_UNEXPLAINED], key=lambda peak: -peak["ppm"])
            found.append({"label": spectrum["label"], "about": _about(spectrum), "kind": isotopes[0],
                          "unit": spectrum["columns"].split(";")[0], "items": [dict(peak) for peak in kept], "of": len(items),
                          "experiment_id": spectrum["experiment_id"]})
    return {"compared": compared, "spectra": [item for item in found if item["items"]], "orphans": left}


SIDE_SHARE, FOOT_MOST = (.002, .012), .03   # a satellite or wing is 0.2-1.2 % of its parent's area; a foot under 3 %
SIDE_PLAIN = ("s", "m", "br s", "br")   # patterns that hold no J of their own


def _side_holds(row, rows, value, kind, parent) -> bool:
    """Whether a 13C satellite, foot or wing the knowns placed at ``value`` (its parent line at ``parent``) explains the
    multiplet ``row`` of ``rows``: the parent's own multiplet always; a satellite or wing at ``SIDE_SHARE`` of the parent
    multiplet's area with the parent's pattern (or none of its own), a satellite also with its mirror place seen or under
    a taller multiplet; a foot under ``FOOT_MOST`` of the parent with no resolved J. In 32 such multiplets of 26 crudes,
    26 failed the size test (an enaminone's 5.748 d at 265 % of the line it was called a satellite of; ethyl acetate's
    quartet at 4.12 as one of THF's) and 9 were resolved multiplets with a J of their own."""
    def area(item):
        return item.get("integral") or item.get("fitted_area") or 0.

    def covers(item, ppm):
        return min(item["range_ppm"]) - .005 <= ppm <= max(item["range_ppm"]) + .005

    parents = [item for item in rows if covers(item, parent)]
    if any(item is row for item in parents):
        return True
    if not parents:
        return False
    top = max(parents, key=area)
    share = area(row) / (area(top) or 1e-12)
    resolved = row.get("category") not in SIDE_PLAIN and bool(row.get("couplings_hz"))
    if kind == "foot":
        return not resolved and share < FOOT_MOST
    if not SIDE_SHARE[0] <= share <= SIDE_SHARE[1] or (resolved and row.get("category") != top.get("category")):
        return False
    if kind != "satellite":
        return True
    mirror = [item for item in rows if item is not row and covers(item, 2 * parent - value)]
    return any(SIDE_SHARE[0] <= area(item) / (area(top) or 1e-12) <= SIDE_SHARE[1] or area(item) > 3 * area(row) for item in mirror)


def _lines(store, experiment, peaks) -> list[dict]:
    """The picked lines of a 1H spectrum, highest shift first: ``[{ppm, height (tallest = 100), assigned: [labels]}]``;
    a line is assigned as the packet's peak (or multiplet) it lies in."""
    from .knowns import conditioned

    scan = conditioned(store, experiment)["peaks"]
    tallest = max((peak["baseline_corrected_intensity"] for peak in scan), default=0.) or 1.
    found = []
    for peak in scan:
        owners = [other for other in peaks if (other["range"][0] <= peak["ppm"] <= other["range"][1] if other.get("range")
                                               else abs(other["ppm"] - peak["ppm"]) < .0005)]
        found.append({"ppm": peak["ppm"], "height": 100 * peak["baseline_corrected_intensity"] / tallest,
                      "assigned": sorted({label for other in owners for label in other["assigned"]}, key=lambda label: int(label[1:]))})
    return sorted(found, key=lambda line: -line["ppm"])


PAIR_HEIGHTS = 3.   # two lines elsewhere are a doublet's partner only when one is at most this many times the other
MOST_PAIRS = 2      # such line pairs given for each coupling, the closest spacing first


def _describe(item, items, cosy, hsqc, counted, lines=(), frequency=None, hmbc=()):
    """Write a 1H multiplet's line of the lead: its shift, pattern, couplings and size, then its partners: the other
    unexplained multiplets that share a coupling with it, COSY cross-peaks to them, and, since the line fitting can
    hide a doublet inside a broad multiplet, two neighbouring lines anywhere in the spectrum as far apart as one of
    its couplings (assigned or not); then the carbons the HSQC puts on it (``item["carbons"]``) and those the HMBC
    reaches from it."""
    def near(ppm, other):
        low, high = other["range"]
        return low - REACH_1H <= ppm <= high + REACH_1H

    def same(j, k):
        return abs(j - k) <= max(SHARED_J[0], SHARED_J[1] * j)

    # under 0.1 H (the digest gives these: a product beside a reference that is the reaction solvent) two figures
    two = float(f"{item['size']:.2g}")
    size = (f"{item['size']:.2f} H" if item["size"] >= .1 else f"{two:.8f}".rstrip("0") + " H") if counted else f"{item['size']:.1f}"
    said = [f"{item['ppm']:.3f} ({item['category']}" + _couplings(item["couplings"]) + f"; {size})"]
    partners, sharing = [], []
    for other in items:
        if other is item:
            continue
        shared = [j for j in item["couplings"] if j >= SMALLEST_SHARED_J and any(same(j, k) for k in other["couplings"])]
        if shared:
            partners.append(f"shares J = {shared[0]:.1f} with {other['ppm']:.3f}")
            sharing.append(other)
        if any((near(peak["ppm"], item) and near(peak["ppm2"], other)) or (near(peak["ppm2"], item) and near(peak["ppm"], other))
               for peak in cosy):
            partners.append(f"COSY to {other['ppm']:.3f}")
    for j in dict.fromkeys(round(j, 1) for j in item["couplings"] if j >= SMALLEST_SHARED_J) if frequency else ():
        pairs = []
        for a, b in zip(lines, lines[1:]):
            heights = sorted((a["height"], b["height"]))
            apart = (a["ppm"] - b["ppm"]) * frequency
            if (same(j, apart) and heights[0] > 0 and heights[1] <= PAIR_HEIGHTS * heights[0]
                    and not near(a["ppm"], item) and not near(b["ppm"], item)
                    and not any(near(a["ppm"], other) and near(b["ppm"], other) for other in sharing)):
                pairs.append((abs(apart - j), a, b, apart))
        for _, a, b, apart in sorted(pairs, key=lambda pair: pair[0])[:MOST_PAIRS]:
            owners = sorted(set(a["assigned"]) | set(b["assigned"]), key=lambda label: int(label[1:]))
            partners.append(f"lines {a['ppm']:.3f} and {b['ppm']:.3f} are {apart:.1f} Hz apart"
                            + (f" (assigned to {', '.join(owners)})" if owners else ""))
    carbons = sorted({round(peak["ppm2"], 1) for peak in hsqc if near(peak["ppm"], item)})
    if carbons:
        partners.append("HSQC carbon " + ", ".join(f"{carbon:.1f}" for carbon in carbons))
    reached = sorted({round(peak["ppm2"], 1) for peak in hmbc if near(peak["ppm"], item)})
    if reached:
        partners.append("HMBC carbon " + ", ".join(f"{carbon:.1f}" for carbon in reached))
    item["carbons"] = carbons
    item["text"] = said[0] + (": " + "; ".join(partners) if partners else "")
    item["sharing"] = [other["ppm"] for other in sharing]


def _lead(data: dict) -> list[str]:
    """The first lines of the packet: what no listed compound explains, as ``_unexplained`` and the LC-MS reading
    found it, with the formulas each unexplained ion allows of the scheme's elements."""
    elements = data.get("elements") or ["C", "H", "N", "O"]
    unexplained = data.get("unexplained") or {"compared": False, "spectra": []}
    lines = []
    for spectrum in unexplained["spectra"]:
        cut = f"; the {len(spectrum['items'])} given of {spectrum['of']}" if spectrum["of"] > len(spectrum["items"]) else ""
        if spectrum["kind"] == "1H":
            lines += ["", f"1H multiplets of {spectrum['label']} ({spectrum['about']}): shift in ppm (pattern, J in Hz; "
                          f"{spectrum['unit']}), then the other unexplained multiplets it shares a coupling with, COSY "
                          f"cross-peaks between them, and the carbons the HSQC puts on it and the HMBC reaches from it{cut}"]
            lines += [item["text"] for item in spectrum["items"]]
        else:
            lines += ["", f"{spectrum['kind']} signals of {spectrum['label']} ({spectrum['about']}): {spectrum['unit']}{cut}",
                      "; ".join(item["text"] for item in spectrum["items"])]
    for run in data["lcms"]:
        ions = run.get("unexplained") or []
        if ions:
            lines += ["", f"LC-MS ions of timepoint {run['timepoint']} that no listed compound fits: retention time, the tallest "
                          f"ion of the peak, its M+2 and M+4 heights against it, and the formulas of the neutral molecule if "
                          f"the ion is [M+H]+ (or [M-H]-)"]
            for ion in ions:
                lines.append(_ion_line(ion, elements, run["tolerance_da"]))
    masses = data.get("masses") or {}
    if masses.get("unexplained"):
        lines += ["", "Masses the chemist typed that no listed compound fits: the formulas of the molecule if the number is "
                      "its own mass, and if it is the ion [M+H]+ (or [M-H]-)"]
    for item in masses.get("unexplained") or []:
        mode = item["polarity"] or "+"
        neutral = item["mz"] - (PROTON if mode == "+" else -PROTON)
        lines.append(f"typed m/z {item['mz']:g}: as the molecule itself, {_formula_words(item['mz'], elements, masses['tolerance_da'], ion=False)}; "
                     f"as [M{'+' if mode == '+' else '-'}H]{mode}, {_formula_words(neutral, elements, masses['tolerance_da'])}")
    if not lines:
        return []
    head = ("WHAT NO LISTED COMPOUND EXPLAINS (explain these first; no NMR spectrum was measured, so these are the LC-MS ions "
            "no listed compound's mass fits)" if not data["spectra"] else
            "WHAT NO LISTED COMPOUND EXPLAINS (explain these first; a signal is explained when the comparison or the chemist "
            "assigned it to a listed compound)" if unexplained["compared"] else
            "WHAT NO LISTED COMPOUND EXPLAINS (explain these first; nothing has been compared with the spectra yet, so only "
            "the chemist's assignments explain a signal: these are the spectra's signals grouped)")
    return [head] + lines[1:] + [""]


def _ion_line(ion, elements, tolerance) -> str:
    mode = ion["polarity"] or "+"
    pattern = ion.get("pattern")
    seen = (f"M+2 {pattern[0]:.2f}, M+4 {pattern[1]:.2f}" if pattern else "no isotope peaks read") + (
        f" ({ion['halogens']})" if ion.get("halogens") else "")
    neutral = ion["mz"] - (PROTON if mode == "+" else -PROTON)
    low, high = ion.get("span") or [ion["retention_time_min"]] * 2
    when = f"{low:.2f}–{high:.2f} min" if high - low >= .005 else f"{ion['retention_time_min']:.2f} min"
    # its trace's signal-to-noise, when the run records it (lcms.combine's to expose)
    clear = f"trace S/N {ion['snr']:.0f}" if ion.get("snr") is not None else "trace S/N not recorded"
    eluting = ", ".join(f"{other_mz:.1f} ({_offset(other_mz - ion['mz'])}, {f'{100 * share:.0f}' if share >= .005 else '<1'} %)"
                        for other_mz, share in ion.get("with") or [])
    return (f"{when}, m/z {ion['mz']:.1f}{mode}, {clear}, {seen}; as [M{'+' if mode == '+' else '-'}H]{mode} "
            f"a molecule of {neutral:.2f}: {_formula_words(neutral, elements, tolerance, ion.get('halogens'), pattern)}"
            + (f"; ions eluting with it (offset, height against it): {eluting}" if eluting else ""))


def _offset(delta: float) -> str:
    """"M+2" for an isotope partner, else the mass difference with its sign: "-42.0"."""
    near = round(delta)
    return f"M{near:+d}" if near in (1, 2, 3, 4) and abs(delta - near) <= .3 else f"{delta:+.1f}"


ELEMENTS_OPEN = """\
The app's check of the tube says it may not match the scheme: {sentence} So the elements of the compounds drawn \
({elements}) are no constraint here: propose what the signals demand, and say in scheme_differs which starting \
material or reagent the data fit instead.
"""


def _given(data: dict, mismatch: dict | None = None) -> str:
    """What every question says after its opening: the elements the scheme and the conditions allow, and the
    conditions themselves. With ``mismatch`` (``tubes.scheme_check``: the tube may not match the scheme) the elements
    are given as no constraint (a 4-bromobenzoyl tube whose scheme drew an acetyl)."""
    elements, conditions = data.get("elements") or [], data["reaction"].get("conditions")
    told = (ELEMENTS_OPEN.format(sentence=mismatch["sentence"], elements=", ".join(elements)) if mismatch and mismatch.get("sentence")
            else ELEMENTS.format(elements=", ".join(elements)))
    return ((told if elements else "")
            + (CONDITIONS.format(conditions=conditions.rstrip(".")) if conditions else ""))


def question(data: dict) -> str:
    """The first question, for an experiment not compared yet (copy and paste only; once compared, the one look asks
    ``digest``): the question, then the packet. The same text is sent and shown for copying."""
    lc = any(run.get("peaks") for run in data["lcms"])
    return "\n".join([FIRST_LOOK.format(most=MOST) + _given(data) + "\n" + _reply(False, lc)] + _lead(data) + _told(data))


# Every structure of the bank is numbered, and a compound is named with its number in parentheses each time. A listed
# compound's label carries its bank number (C3 is (3)); one not listed yet is added
# to the bank when the reply gives its structure, and "(new)" after its name becomes its number (``numbered``).
NAMING = ("Each line: label = name (number in the chemist's structure bank): SMILES. In every phrase or sentence written "
          "for the chemist, name a compound by its name with its bank number in parentheses, as \"ethyl acetate (5)\", never "
          "by its label alone; name a compound that is not listed by its name followed by (new), as \"acetone (new)\", "
          "and give its structure, under that name, wherever the reply asks for structures. Fields that ask for labels take the labels.")


def numbered(text: str, numbers: dict) -> str:
    """``text`` with "(new)" after a compound's name replaced by its bank number, as ``NAMING`` asks: ``numbers`` is
    ``{name: number}`` of the compounds the reply proposed that are now in the bank. A name not given stays "(new)"."""
    for name in sorted(numbers, key=len, reverse=True):
        text = re.sub(rf"({re.escape(name)})\s*\(new\)", lambda match, name=name: f"{match.group(1)} ({numbers[name]})", text, flags=re.I)
    return text


REPORTED = ("REPORTED SHIFTS OF LISTED COMPOUNDS (measured spectra of nmrshiftdb2, another laboratory's sample, and data the "
            "chemist pasted from a paper: information, not constraints; where the spectra disagree with one, say so)")


def _named(item: dict) -> str:
    """A listed compound as ``NAMING`` gives it: "C3 = ethyl acetate (3)"; its label alone when the packet has no name."""
    return f"{item['label']} = {item['name']} ({item['number']})" if item.get("name") and item.get("number") is not None else item["label"]


def _told(data: dict, second_look: bool = False) -> list[str]:
    """The packet as lines of text: everything a question tells the model about the analysis."""
    reaction = data["reaction"]
    lines = ["REACTION",
             "Starting materials: " + (" . ".join(reaction["reactants"]) or "none drawn"),
             "Reagents: " + (" . ".join(reaction["reagents"]) or "none drawn"),
             "Intended products: " + (" . ".join(reaction["products"]) or "none drawn"),
             "Conditions: " + (reaction["conditions"] or "not given")]
    if reaction["reaction_solvent"]:
        lines.append("Reaction solvent (SMILES or name): " + reaction["reaction_solvent"])
    if reaction["workup"]:
        lines.append("Work-up: " + reaction["workup"])
    if reaction.get("notes"):
        lines.append("The chemist's notes on the reaction: " + reaction["notes"])
    lines += ["", "LISTED COMPOUNDS" + (" (and what the comparison with the spectra says of each)" if second_look else ""), NAMING]
    lines += [f"{_named(item)}: {item['smiles']}" + (f" ({item['role']})" if item["role"] else "")
              + (f" [{item['origin']}]" if item.get("origin") else "")
              + (f": {item['word'] or 'Not compared'}" + (" from " + ", ".join(item["with"]) if item["with"] and item["word"] == _word("apart") else "")
                 if second_look else "") for item in data["listed"] if not item.get("background")] or ["none"]
    from .adapters.structures import LABELED, isotope_labels
    if any(isotope_labels(item["smiles"]) for item in data["listed"]):
        lines.append(LABELED)
    background = [item for item in data["listed"] if item.get("background")]
    if background:   # the tube's solvents, water, grease, residues and standard: shown, not compounds to judge
        lines.append("Background, not compounds to judge: " + ", ".join(
            f"{_named(item)} {item['smiles'] or ''} ({item['background']}" + (f", {item['word']}" if item["word"] else "") + ")" for item in background))
    from .processing import normalize_solvent
    said = reported.lines(data.get("reported") or [], {normalize_solvent(spectrum.get("solvent")) for spectrum in data["spectra"]})
    if said:
        lines += ["", REPORTED] + said
    if data["spectra"] or data["lcms"]:
        modes = {"+": "positive mode only", "-": "negative mode only"}
        lines += ["", "SPECTRA ALREADY MEASURED"] + [f"{spectrum['label']}: {_about(spectrum)}" for spectrum in data["spectra"]] + [
            f"LC-MS run of timepoint {run['timepoint']}: {modes.get(run['polarity'], 'positive and negative mode')}" for run in data["lcms"]]
    if data["masses"] and not second_look:
        masses = data["masses"]
        mode = {"+": "positive mode", "-": "negative mode"}.get(masses["polarity"], "both modes")
        source = "THE CHEMIST TYPED" if masses["typed"] else "READ FROM THE LC-MS RUN"
        lines += ["", f"MASSES {source} ({mode}, read to {masses['tolerance_da']:g} Da)",
                  ", ".join(f"m/z {mz:g}" for mz in masses["mz"])]
    for spectrum in data["spectra"]:
        peaks = [peak for peak in spectrum["peaks"] if not (second_look and peak["assigned"])]
        if second_look and not peaks:
            continue
        lines += ["", f"SPECTRUM {spectrum['label']}: " + _about(spectrum) + "; " + spectrum["columns"]
                  + ("; only the unassigned are given" if second_look else "")]
        lines += [peak["text"] + (" -> " + ", ".join(peak["assigned"]) if peak["assigned"] else "")
                  for peak in peaks] or ["no peak picked"]
    for run in data["lcms"]:
        kept = [line for line in run["lines"] if not (second_look and " → fits " in line)]
        if kept:
            lines += ["", f"LC-MS RUN, timepoint {run['timepoint']}: retention time, share of the UV area, ions"
                          + ("; only the peaks no listed compound fits" if second_look else ", and the listed compounds an ion fits")] + kept
    if data["open"]["fragments"]:
        lines += ["", "FRAGMENTS THE SPECTRA ESTABLISH THAT NO LISTED COMPOUND HOLDS (shifts in ppm, 1H / 13C)"] + data["open"]["fragments"]
    if data["open"]["masses"]:
        lines += ["", "MASSES NO LISTED COMPOUND EXPLAINS", ", ".join(f"m/z {mz:g}" for mz in data["open"]["masses"])]
    return lines


def explain_question(store, candidate_id: str, smiles: str = "") -> str:
    """The text that asks how one structure could form; the same text is sent and shown for copying.

    The structure is a listed compound, named by its label, or with ``smiles`` a proposed one that is not on the
    list yet (a suggestion that waits to be kept), given by its structure alone.
    """
    data = packet(store)
    about = next((item for item in data["listed"] if item["id"] == candidate_id), None)
    if about is None and not _canonical(smiles):
        raise ValueError("Only a listed structure, or one given by its SMILES, can be asked about.")
    named = (f"{about['label']}: {about['smiles']}" if about else f"{_canonical(smiles)} (proposed; not among the listed compounds)")
    return "\n".join([HOW_IT_FORMS.replace("One listed compound", "One compound") if not about else HOW_IT_FORMS]
                     + _told(data) + ["", f"THE COMPOUND TO ACCOUNT FOR: {named}"])


# ---- the reply -------------------------------------------------------------------------------------------------

def _values(text: str) -> list:
    """Every JSON value in a reply, in order, whatever prose or fences surround them; a value cut off part-way is
    skipped and the complete values inside it are still found. A single backslash, as in a SMILES, is read as written."""
    decoder, found, index = json.JSONDecoder(), [], 0
    text = re.sub(r"\\(.)", lambda pair: pair.group(0) if pair.group(1) in '"\\/bfnrtu' else "\\" + pair.group(0), text or "")
    while True:
        starts = [position for position in (text.find("{", index), text.find("[", index)) if position != -1]
        if not starts:
            return found
        try:
            value, index = decoder.raw_decode(text, min(starts))
        except ValueError:
            index = min(starts) + 1
            continue
        found.append(value)


def entries(text: str) -> list[dict]:
    """Every JSON object in a reply that carries a ``smiles``, in order."""
    return [item for value in _values(text) for item in _flat(value)]


def _whole(text: str, key: str) -> dict:
    """The reply's own object: the first JSON object with this key; for a reply cut part-way (at the time or length
    limit), that object as far as it arrived (``_closed``); {} otherwise."""
    return next((value for value in _values(text) + _values(_closed(text)) if isinstance(value, dict) and key in value), {})


def _closed(text: str) -> str:
    """A reply cut inside its JSON, ended after its last complete value and closed: what arrived whole of it is then
    one object. "" when the reply has no open object."""
    start = (text or "").find("{")
    if start == -1:
        return ""
    open_, inside, escaped, cut = [], False, False, None
    for index in range(start, len(text)):
        char = text[index]
        if inside:
            escaped, inside = (False, True) if escaped else (char == "\\", char != '"')
        elif char == '"':
            inside = True
        elif char in "{[":
            open_.append("}" if char == "{" else "]")
        elif char in "}]" and open_:
            open_.pop()
            if not open_:
                return ""   # it closed: a whole reply, read by _values
            cut = (index + 1, list(open_))
        elif char == "," and open_:
            cut = (index, list(open_))
    return text[:cut[0]] + "".join(reversed(cut[1])) if cut else ""


def _phrase(value, most=300) -> str:
    return " ".join(str(value or "").split())[:most] if isinstance(value, (str, int, float)) else ""


def _flat(value):
    if isinstance(value, list):
        return [item for part in value for item in _flat(part)]
    if isinstance(value, dict):
        if isinstance(value.get("smiles"), str):
            return [value]
        return [item for part in value.values() if isinstance(part, (list, dict)) for item in _flat(part)]
    return []


def _number(value):
    """The number in a value as a reply gives it: 1.02, "1.02" or "1.02 min"; None when it holds none."""
    found = re.search(r"\d+(?:\.\d+)?", str(value)) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
    return float(found.group()) if found else None


def _ion_name(label) -> str:
    """An ion's label as it is compared: without spaces, brackets, words in parentheses or the charge's sign, so that
    "[M+H]+", "M+H+" and "M+H" are one ion. Which mode it is in is settled by the measured ion, not by the label."""
    return re.sub(r"\([^)]*\)|[\s\[\]]", "", str(label or "")).rstrip("+-")


def _lc_claim(claim: dict, smiles: str, runs: list) -> tuple[dict | None, str]:
    """One LC-MS peak a reply says a structure accounts for, checked against the runs that were sent: (the claim as
    kept, "") or (None, why it is not used). The retention time must name a peak of the run (of the timepoint given,
    when one is given), outside the injection and wash zones; the m/z must be one of that peak's ions within the
    run's tolerance; and the adduct must be an ion of this structure (``ions.family``, in that ion's mode) whose m/z
    is that ion's within the same tolerance."""
    from .ions import family

    named = re.match(r"T\d+", str(claim.get("timepoint") or "").strip())
    places = [run for run in runs if run["timepoint"].split()[0] == named.group()] if named else runs
    if not places:
        return None, f"no LC-MS run at timepoint {named.group()}"
    minutes, mz = _number(claim.get("retention_time")), _number(claim.get("mz"))
    if minutes is None or mz is None:
        return None, "no retention time or m/z given"
    hits = [(run, peak) for run in places for index, peak in enumerate(run["peaks"]) if _names_peak(minutes, peak, run, index)]
    if len(hits) > 1:   # inside two windows: the nearest apex names it
        nearest = min(abs(peak["retention_time_min"] - minutes) for _, peak in hits)
        hits = [(run, peak) for run, peak in hits if abs(peak["retention_time_min"] - minutes) == nearest]
    where = f" in {named.group()}" if named else ""
    if not hits:
        return None, f"no peak at {minutes:.2f} min{where}"
    if len({run["sample_id"] for run, _ in hits}) > 1:
        return None, f"peaks at {minutes:.2f} min in more than one run, and no timepoint named"
    if all(peak.get("zone") for _, peak in hits):
        return None, f"the peak at {minutes:.2f} min is in the {hits[0][1]['zone']} zone, where no mass is matched"
    ions = sorted(((run, peak, ion) for run, peak in hits if not peak.get("zone") for ion in peak["ions"]
                   if abs(ion["mz"] - mz) <= run["tolerance_da"]), key=lambda found: abs(found[2]["mz"] - mz))
    if not ions:
        return None, f"the peak at {minutes:.2f} min has no ion at m/z {mz:g}"
    wanted = _ion_name(claim.get("adduct"))
    for run, peak, ion in ions:
        mode = ion.get("polarity") or run["polarity"]
        for expected in family(smiles, mode):
            if _ion_name(expected["ion"]) == wanted and abs(expected["mz"] - ion["mz"]) <= run["tolerance_da"]:
                return {"sample_id": run["sample_id"], "timepoint": run["timepoint"].split()[0],
                        "retention_time_min": round(float(peak["retention_time_min"]), 4), "mz": round(float(ion["mz"]), 4),
                        "adduct": expected["ion"], "polarity": expected["polarity"], "why": _phrase(claim.get("why"), 160)}, ""
    known = [expected for expected in family(smiles) if _ion_name(expected["ion"]) == wanted]
    if known:
        return None, f"{known[0]['ion']} of this structure is m/z {known[0]['mz']:.1f}, not {mz:g}"
    return None, f"{_phrase(claim.get('adduct'), 30) or 'no adduct'} is not an ion this structure gives"


def _names_peak(minutes: float, peak: dict, run: dict, index: int) -> bool:
    """Whether a claimed retention time names this peak: within ``SAME_TIME_MIN`` of its apex, or inside its own
    window (``lcms.peak_stretch``: a UV peak's bounds, or half an ion peak's width) when the run keeps its full peak
    list: a reply may give the apex of the compound's ion, a few hundredths of a minute from the UV peak's."""
    from .lcms import peak_stretch
    if abs(peak["retention_time_min"] - minutes) <= SAME_TIME_MIN:
        return True
    raw = run.get("raw") or []
    if len(raw) != len(run["peaks"]) or peak.get("zone"):
        return False
    try:
        start, end = peak_stretch(raw[index])
    except (KeyError, TypeError):
        return False
    return start <= minutes <= end


def _one_peak(claim: dict, smiles: str, runs: list) -> str:
    """Why a claim of this structure's own mass (a parent ion, not a fragment) at an LC-MS peak is not kept, by
    ``lcms.combine``'s rules, "" when it is: its mass must be seen there (a parent ion with a trace S/N of
    ``lcms.SNR_PARENT`` or more, or none recorded), and that peak must be the one combine chose for the structure, or
    a near tie: a mass counts only where it can be extracted and has a major peak, and a structure is not given
    two peaks when it is clearly, or even probably, one of them. The
    intended product is held to the same rule: a new or large peak is not its mass for being new or large. A fragment
    claim is a clue and is kept; so is any claim on a run kept without its full peak list."""
    from .lcms import SNR_PARENT, combine, parent_ion

    run = next((run for run in runs if run["sample_id"] == claim["sample_id"]), None)
    if not parent_ion(claim["adduct"]) or not run or not run.get("raw"):
        return ""
    seen = combine([("x", "x", smiles)], {}, [], run["tolerance_da"], run["raw"], run["polarity"])["tiers"]["x"]["seen"]
    place = next((item for item in seen if item["retention_time_min"] is not None
                  and abs(item["retention_time_min"] - claim["retention_time_min"]) <= SAME_TIME_MIN), None)
    if place is None or place["mass"] != "seen":
        return f"its mass has no clear trace peak at {claim['retention_time_min']:.2f} min (parent-ion S/N under {SNR_PARENT:g})"
    if not place.get("chosen", True):
        return "its mass is clearer at another peak, which takes it: one peak per structure"
    return ""


def _lc_claims(given, smiles: str, runs: list, name: str) -> tuple[list, list]:
    """(the claims kept, [{structure, claim, why}] of those not used) for one structure's ``lc_peaks``."""
    kept, dropped = [], []
    for claim in (given if isinstance(given, list) else [])[:MOST_LC_PEAKS]:
        if not isinstance(claim, dict):
            continue
        found, why = _lc_claim(claim, smiles, runs) if runs else (None, "no LC-MS run with peaks was sent")
        if found and any((found["sample_id"], found["retention_time_min"], found["adduct"])
                         == (other["sample_id"], other["retention_time_min"], other["adduct"]) for other in kept):
            continue
        if found:
            why = _one_peak(found, smiles, runs)
            found = None if why else found
        if found:
            kept.append(found)
        else:
            dropped.append({"structure": name, "why": why,
                            "claim": ", ".join(f"{key} {_phrase(claim.get(key), 30)}" for key in ("timepoint", "retention_time", "mz", "adduct")
                                               if _phrase(claim.get(key)))})
    return kept, dropped


# a structure the reply itself calls a contaminant (by its name or how it forms): plasticware amides, phthalates,
# system carry-over; on a real batch these became listed structures with cards
BACKGROUND_WORDS = re.compile(r"contamina|plasticis|plasticiz|slip.agent|leached|carr(?:y|ied).?over|column bleed|grease|^comes from",
                              re.I | re.M)   # ^: the start of the name or of forms_by, given on lines of their own
# a contaminant is characterized when the reply gives it NMR evidence of its own, or an LC-MS peak the run bears out
NMR_EVIDENCE = re.compile(r"\b(?:1H|13C|19F|31P|HSQC|COSY|HMBC|ppm)\b", re.I)
MOST_NOTES = 12


def _batch_shared(store) -> dict:
    """The ions and neutral masses of the components most reactions of a compared batch share (``batch.SHARED``,
    its "shared": background, not a listed compound or the catalyst): ``{"ions": [m/z], "masses": [neutral]}``,
    empty for an experiment never compared in a batch. A shared compound's mass differs from run to run, so every
    run's value is kept."""
    from .batch import SHARED
    try:
        record = store.get(SHARED, SHARED)
    except KeyError:
        return {"ions": [], "masses": []}
    parts = record.get("shared") or []
    return {"ions": sorted({float(mz) for part in parts for mz in part.get("ions") or [] if mz is not None}),
            "masses": sorted({float(mass) for part in parts for mass in part.get("masses") or [] if mass is not None})}


def _masses(smiles: str) -> list[float]:
    """The masses a component may give this compound: its exact mass, and as the component table gives a pre-formed
    ion read as [M+H]+ (``reaction_candidates.component_mass``: M+ at m/z 769.29 is "768.28"). With the flask's
    pre-formed ions passed to ``lcms.components`` a cation's component mass is its own; a run read without them, or
    a batch's shared record, may give either."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .reaction_candidates import component_mass

    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or not mol.GetNumAtoms():
        return []
    return sorted({float(ExactMolWt(mol))} | ({component_mass(smiles)} - {None}))


def _shared_by_batch(mol, runs: list) -> bool:
    """Whether a structure's mass is one most reactions of its batch share: its neutral mass among the shared
    masses, or its [M+H]+ or [M-H]- among the shared ions, within the run's tolerance."""
    from rdkit import Chem
    masses = _masses(Chem.MolToSmiles(mol))
    for run in runs:
        shared, tolerance = run.get("shared") or {}, run.get("tolerance_da", .3)
        if any(abs(mass - value) <= tolerance for mass in masses for value in shared.get("masses") or []) or any(
                abs(mass + sign * PROTON - value) <= tolerance for mass in masses for value in shared.get("ions") or []
                for sign in (1, -1)):
            return True
    return False


def _uv_share(claim: dict, runs: list) -> bool:
    """Whether the LC-MS peak a kept claim names has a UV share: an amount, as an ion alone does not give."""
    for run in runs:
        if run["sample_id"] == claim.get("sample_id"):
            return any(peak.get("area_fraction") and abs(peak["retention_time_min"] - claim["retention_time_min"]) <= SAME_TIME_MIN
                       for peak in run.get("raw") or [])
    return False


# counter-ions a salt is drawn with; the organic ion is kept as the structure (on the 22-reaction study a diazonium
# tetrafluoroborate drawn three times, a boronate's sodium salt and alkylated catalyst cations were refused)
COUNTER_IONS = ("[Na+]", "[K+]", "[Li+]", "[Cs+]", "[NH4+]", "F[B-](F)(F)F", "F[P-](F)(F)(F)(F)F", "O=S(=O)([O-])C(F)(F)F",
                "[F-]", "[Cl-]", "[Br-]", "[I-]", "[O-][Cl+3]([O-])([O-])[O-]", "O=Cl(=O)(=O)[O-]", "O=S(=O)([O-])O", "O=[N+]([O-])[O-]")
SHIFT = r"(\d{1,3}\.\d{1,3})"


def _organic_ion(mol):
    """The one fragment of a salt that is not a common counter-ion, or None (several organic parts, or none)."""
    from rdkit import Chem
    counter = {Chem.CanonSmiles(smiles) for smiles in COUNTER_IONS}
    kept = [fragment for fragment in Chem.GetMolFrags(mol, asMols=True) if Chem.MolToSmiles(fragment) not in counter]
    return kept[0] if len(kept) == 1 else None


def stated_shifts(text: str) -> dict:
    """The shifts a reply assigns to a structure, read from its words: ``{"pairs": [(1H, 13C)], "1H": [...],
    "13C": [...]}``. A pair (a proton on its carbon) is "6.37 / 104.6", "6.37 d (C 104.6)", "6.372 d J 2.2 (104.6)",
    "6.372 d (2.6) / 13C 104.6", "6.372 s on carbon 104.6" or "HSQC 6.37/104.6"; a folded carbon given as "31.5 =
    folded 191.5" is read unfolded. An HMBC cross-peak gives its proton and a carbon two or three bonds away, so both
    count as single shifts. Single shifts also follow "1H" or "13C". A coupling, an m/z, a retention time and a
    percentage are not shifts; a bare carbon in brackets counts only from 20 ppm, so that it cannot be a coupling."""
    text = str(text or "")
    pairs, protons, carbons, taken = [], [], [], []
    multiplet = r"(?:\s*[dtqsmbr]{1,4}\b(?:\s*\(\s*\d{1,2}(?:\.\d)?\s*(?:Hz)?\s*\))?)?(?:\s*J\s*=?\s*\d{1,2}(?:\.\d)?(?:\s*Hz)?)?"
    number = r"\d{1,3}\.\d{1,3}"
    pair = re.compile(rf"(?P<h>{number})" + multiplet + r"\s*(?P<sep>/\s*(?:13C\s*)?|\(\s*(?P<label>C|13C|HSQC carbon)?\s*|on carbon\s*)"
                      + rf"(?P<c>{number})(?:\s*=\s*folded\s*(?P<f>{number}))?")
    position = 0
    while (match := pair.search(text, position)) is not None:
        position = match.end()
        h, c = float(match.group("h")), float(match.group("f") or match.group("c"))
        before = text[max(0, match.start() - 14):match.start()]
        bare = match.group("sep").startswith("(") and not match.group("label")
        if c < 14. and abs(c - h) < 2.:   # two protons ("7.491/7.55"): the second starts the next pair
            position = match.start("c")
            continue
        if h > 14. or not 5. <= c <= 240. or (bare and c < 20.) or re.search(r"(m/z|COSY)\s*$", before):
            continue
        taken.append(match.span())
        if re.search(r"HMBC\s*(?:to\s*)?$", before) or "HMBC" in match.group(0):
            protons.append(h)
            carbons.append(c)
        else:
            pairs.append((h, c))
    for clause in re.finditer(r"HMBC to\s+((?:" + SHIFT + r"(?:\s*,\s*|\s+and\s+|\s*))+)", text):   # carbons a proton sees
        carbons += [float(value) for value in re.findall(SHIFT, clause.group(1)) if 5. <= float(value) <= 240.]
        taken.append(clause.span(1))
    for nucleus, out, low, high in (("1H", protons, 0., 14.), ("13C", carbons, 5., 240.)):
        for clause in re.finditer(nucleus + r"\s+((?:" + SHIFT + r"(?:\s*[dtqsmbr]{1,4}\b)?(?:\s*,\s*|\s+and\s+|\s*))+)", text):
            for value in re.finditer(SHIFT, clause.group(1)):
                at = clause.start(1) + value.start()
                if any(start <= at < end for start, end in taken):
                    continue
                if low <= float(value.group(1)) <= high:
                    out.append(float(value.group(1)))
    return {"pairs": pairs, "1H": sorted(set(protons) - {h for h, _ in pairs}), "13C": sorted(set(carbons) - {c for _, c in pairs})}


def read(text: str, listed=(), labels=(), runs=()) -> dict:
    """What a reply holds: ``{"structures": [{smiles, name, explains, forms_by, confirm_by, lc_peaks}], "rejected":
    [{text, why}], "lc_dropped": [{structure, claim, why}], "scheme_differs": sentence or "", "findings": text or "",
    "experiments": [{experiment, setting, settles: [labels], shows: {label: phrase}}]}``; a phrase the reply does
    not give is "".

    A structure is kept when its SMILES is one complete molecule RDKit can read (no * or other query atom) and it is
    neither listed already (``listed``: SMILES) nor given twice. A salt is kept as its organic ion (``_organic_ion``:
    Na+, BF4-, PF6-, TfO-, halides and other common counter-ions dropped; ``salt`` keeps what was written), and the
    shifts the reply assigns to a structure are kept as ``stated`` (``stated_shifts``). One the reply calls a contaminant (``BACKGROUND_WORDS``
    in its name or how it forms) is kept, marked ``impurity``, when it is characterized, with an amount that can be measured: NMR evidence in its explains
    (``NMR_EVIDENCE``) or an LC-MS claim the run bears out at a peak with a UV share (``_uv_share``: an ion alone gives
    no amount); otherwise, or when its mass is one most reactions of its batch share (``_shared_by_batch``, from the
    runs' ``shared``), it goes to ``notes`` as background. One written
    as several molecules (a catalyst with its counter-ion, a salt) goes to ``notes`` as a reagent. A note is
    ``{kind: "background" | "reagent", name, smiles, explains}``, at most ``MOST_NOTES``. At most ``MOST`` are kept, in the order given. Its ``lc_peaks`` are the LC-MS peaks it
    accounts for that pass ``_lc_claim`` against ``runs`` (the packet's ``lcms``): ``{sample_id, timepoint,
    retention_time_min, mz, adduct, polarity, why}``, with the run's own retention time and m/z and the app's label
    of the ion. A claim that fails is not kept; ``lc_dropped`` says why. An experiment is kept when it names an
    experiment; with ``labels`` (those of the listed compounds) it must also decide between labels among them. At
    most ``MOST_EXPERIMENTS`` are kept. ``scheme_differs`` and the experiments are read from a reply that arrived whole.
    """
    from rdkit import Chem, rdBase

    timed = [run for run in runs if run.get("peaks")]
    with rdBase.BlockLogs():   # a SMILES that cannot be read is reported below, not printed by RDKit
        seen = {_canonical(smiles) for smiles in listed}
        kept, rejected, lc_dropped, notes, restated = [], [], [], [], []
        for item in entries(text):
            written = item["smiles"].replace("\n", "\\n").replace("\b", "\\b").strip()   # \n and \b were bonds, not escapes
            mol = Chem.MolFromSmiles(written) if written else None
            why = ("RDKit cannot read this SMILES" if mol is None or not mol.GetNumAtoms()
                   else WILDCARD if any(atom.GetAtomicNum() == 0 or atom.HasQuery() for atom in mol.GetAtoms())
                   else "reagent" if len(Chem.GetMolFrags(mol)) > 1 and _organic_ion(mol) is None
                   else "already listed" if Chem.MolToSmiles(_organic_ion(mol) or mol) in seen
                   else f"more than {MOST} structures" if len(kept) >= MOST else None)
            name = " ".join(str(item.get("name") or "").split())[:60] or (f"Suggested structure {len(kept) + 1}" if why != "reagent" else written[:60])

            def note(kind):
                if len(notes) < MOST_NOTES and name not in {entry["name"] for entry in notes}:
                    notes.append({"kind": kind, "name": name, "smiles": Chem.MolToSmiles(mol), "explains": _phrase(item.get("explains"))})

            if why == "reagent":
                note("reagent")
                continue
            if why == "already listed":   # the shifts it states for a listed compound may still be tested (``restate``)
                again = stated_shifts(item.get("shifts") or f"{item.get('explains') or ''}; {item.get('confirm_by') or ''}")
                if any(again.values()):
                    restated.append({"smiles": Chem.MolToSmiles(_organic_ion(mol) or mol), "name": name, "stated": again})
            if why:
                rejected.append({"text": written[:120], "why": why})
                continue
            salt = written if len(Chem.GetMolFrags(mol)) > 1 else ""
            mol = _organic_ion(mol) if salt else mol   # a salt keeps its organic ion
            claims, dropped = _lc_claims(item.get("lc_peaks"), Chem.MolToSmiles(mol), timed, name)
            impurity = bool(BACKGROUND_WORDS.search(f"{item.get('name') or ''}\n{item.get('forms_by') or ''}"))
            if impurity and (_shared_by_batch(mol, runs) or (not NMR_EVIDENCE.search(str(item.get("explains") or ""))
                                                              and not any(_uv_share(claim, timed) for claim in claims))):
                note("background")   # shared by most reactions of the batch, or an ion alone with no amount: no card
                continue
            seen.add(Chem.MolToSmiles(mol))
            lc_dropped += dropped
            # the shifts it assigns: its shifts field, else what its explains and confirm_by name
            stated = stated_shifts(item.get("shifts") or f"{item.get('explains') or ''}; {item.get('confirm_by') or ''}")
            kept.append({"smiles": Chem.MolToSmiles(mol), "name": name, "impurity": impurity,
                         **{field: _phrase(item.get(field)) for field in FIELDS}, "lc_peaks": claims,
                         **({"salt": salt} if salt else {}), **({"stated": stated} if any(stated.values()) else {})})
    whole, experiments = _whole(text, "structures") or _whole(text, "signals"), []   # a look, or a focused look
    for item in whole.get("experiments") if isinstance(whole.get("experiments"), list) else []:
        if not isinstance(item, dict) or not _phrase(item.get("experiment")):
            continue
        shows = item.get("shows") if isinstance(item.get("shows"), dict) else {}
        settles = [label for label in (item.get("settles") if isinstance(item.get("settles"), list) else list(shows))
                   if isinstance(label, str) and (not labels or label in labels)]
        if labels and not settles:
            continue
        experiments.append({"experiment": _phrase(item["experiment"], 80), "setting": _phrase(item.get("setting")), "settles": settles,
                            "shows": {label: _phrase(shows.get(label)) for label in settles if _phrase(shows.get(label))}})
    return {"structures": kept, "rejected": rejected, "lc_dropped": lc_dropped, "notes": notes, "restated": restated,
            "scheme_differs": _phrase(whole.get("scheme_differs")),
            "findings": _phrase(whole.get("findings"), FINDINGS_CHARS),
            "experiments": experiments[:MOST_EXPERIMENTS], "judged": read_judged(text, labels)}


JUDGED_WORDS = ("Found", "Likely", "Possibly", "Not found")   # the one scale, for the reply's reading
# Which word leads where a compound's word is shown: the rule's Found and Not found stand; for
# every compound the rule leaves undecided, the latest reply's judged word leads, with the rule's word beside it.
SOURCE_REPLY, SOURCE_RULE = "the LLM's reading", "from the spectra alone"
SOURCE_ANALYSIS = "the Analysis"   # a word and amount the Analysis gave: they lead wherever it judged (detailed.lead_result)
# the result state a judged word takes, for what the states decide (in the flask, the order of the list): the rename of
# result_text (found / likely / possibly / not_found) is read when it is there, "tentative" before it
JUDGED_STATES = {"Found": ("found",), "Likely": ("likely", "tentative"), "Possibly": ("possibly", "tentative"), "Not found": ("not_found",)}


CHANGES = ("unchanged", "changed")   # a continuation's mark on each word, against the earlier conclusions


def read_judged(text: str, labels=()) -> list[dict]:
    """The reply's word for each listed compound it was asked to judge (``listed_judged``), read strictly: ``[{label,
    word, amount, why}]``. A line is kept only when its label is a listed compound's (``labels``), its word one of
    ``JUDGED_WORDS``, its amount a number of at least 0 or null (moles per mole of the intended product), and its why a
    phrase; each label once (its first line). A line that fails any of these is left out, never guessed at."""
    import math

    whole = _whole(text, "listed_judged")
    lines = whole.get("listed_judged") if isinstance(whole.get("listed_judged"), list) else []
    found, seen = [], set()
    for item in lines:
        if not isinstance(item, dict):
            continue
        label, word, amount, why = item.get("label"), item.get("word"), item.get("amount"), _phrase(item.get("why"))
        number = amount is None or (isinstance(amount, (int, float)) and not isinstance(amount, bool) and math.isfinite(amount) and amount >= 0)
        members = label.split("/") if isinstance(label, str) else []
        # what the amount is relative to (a listed compound's label) and the signal it was read from, where the reply says
        per = item.get("per") if isinstance(item.get("per"), str) and item.get("per") in labels else None
        said = {**({"per": per} if per else {}), **({"from": _phrase(item["from"], 80)} if isinstance(item.get("from"), str) and item["from"].strip() else {}),
                **({"change": item["change"]} if item.get("change") in CHANGES else {})}
        if len(members) > 1 and all(member in labels for member in members) and word in JUDGED_WORDS and why and number:
            # isomers no signal tells apart: one word for each, the set's amount said, not given to either;
            # the set's amount is counted once, on its first member's row (``lead_result``)
            together = f"together with {', '.join(members)}" + (f": {float(amount):.2g} for the set" if amount is not None else "")
            for member in members:
                if member not in seen:
                    seen.add(member)
                    found.append({"label": member, "word": word, "amount": None, "why": f"{why} ({together})",
                                  "not_its_own": [], "set": members, "set_amount": None if amount is None else float(amount), **said})
            continue
        if not isinstance(label, str) or label not in labels or label in seen or word not in JUDGED_WORDS or not why or not number:
            continue
        seen.add(label)
        # the signals given to it that the reply says are another compound's (a 1H-only amide coupling: "the 7.603 signal given to
        # the enaminone is not its own"): numbers only; anything else in the list is left out, the line kept
        given = item.get("not_its_own") if isinstance(item.get("not_its_own"), list) else []
        contested = [float(value) for value in given if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
        # the most there can be, where the reply gives no amount, same unit
        bound = item.get("at_most")
        bound = float(bound) if amount is None and isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(bound) and bound >= 0 else None
        found.append({"label": label, "word": word, "amount": None if amount is None else float(amount), "why": why,
                      "not_its_own": contested, **({"at_most": bound} if bound is not None else {}), **said})
    return found


def read_formation(text: str) -> dict:
    """How a structure could form, from a reply: ``{"from": [...], "steps": [...], "supports": [...], "refutes":
    [...]}``, each a list of at most five short phrases; all empty when the reply gives no way or cannot be read."""
    given = _whole(text, "formation").get("formation")
    given = given if isinstance(given, dict) else {}
    return {key: [phrase for phrase in (_phrase(item) for item in (given.get(key) if isinstance(given.get(key), list) else []))
                  if phrase][:5] for key in ("from", "steps", "supports", "refutes")}


def summary(found: dict, said_none: bool = False) -> str:
    """What a reply held, in a sentence or two; what the model says of a differing scheme is quoted at its end, so
    that it reaches the chemist with the analysis's other remarks. A question answered in words without a structure
    says nothing of structures: "No structure could be read" reads as a failure beside a full answer."""
    kept, rejected = len(found["structures"]), len(found["rejected"])
    if not kept and not rejected:
        said = ("" if found.get("answer") else "The reply suggested no further structures." if said_none
                else "No structure could be read from the reply.")
    else:
        said = f"{kept} structure{'' if kept == 1 else 's'} suggested."
        if rejected:
            reasons = sorted({item["why"] for item in found["rejected"]})
            said += f" {rejected} more {'was' if rejected == 1 else 'were'} not used ({'; '.join(reasons)})."
    others = len(found.get("alternatives") or [])
    if others:   # consolidation: only a signal's best explanation, and a second where the data cannot decide
        said += f" {others} more {'was' if others == 1 else 'were'} set aside: no signal had {'it' if others == 1 else 'them'} among its best explanations."
    claimed, dropped = sum(len(item.get("lc_peaks") or []) for item in found["structures"]), found.get("lc_dropped") or []
    if claimed:
        said += f" {claimed} LC-MS peak{'' if claimed == 1 else 's'} assigned to them."
    if dropped:
        said += (f" {len(dropped)} LC-MS peak{' was' if len(dropped) == 1 else 's were'} not assigned, as the run does not bear "
                 f"{'it' if len(dropped) == 1 else 'them'} out ({'; '.join(sorted({item['why'] for item in dropped})[:3])}).")
    for kind, words in (("background", "Named as background, not listed"), ("reagent", "Written as a salt or complex, not listed")):
        names = [note["name"] for note in found.get("notes") or [] if note["kind"] == kind]
        if names:
            said += f" {words}: {', '.join(names)}."
    proposed = len(found.get("experiments") or [])
    if proposed:
        said += f" {proposed} experiment{'' if proposed == 1 else 's'} proposed."
    if found.get("scheme_differs"):
        said += f" It adds: {found['scheme_differs'].rstrip('.')}."
    return said


# ---- the call --------------------------------------------------------------------------------------------------

class Consultation:
    """One question on its way to Claude Fable: one streamed request, started at once in a thread of its own.

    ``result`` waits for it, at most until ``time_limit`` seconds after the start, and returns
    ``{"status", "message", "structures", "rejected", "lc_dropped", "scheme_differs", "findings", "experiments", "text", "seconds",
    "first_seconds", "input_tokens", "output_tokens", "request_id", "model", "look", "labels"}``; ``first_seconds``
    is when the reply's text began (the model thinks before it, unseen); ``status`` is "answered", "declined", "cut
    off", "timed out", "cancelled" or "failed". A question about how one structure forms (``about``: its candidate
    id) gives ``"about"`` and ``"formation"`` in place of the structures. Nothing is raised for a call that goes
    wrong and nothing is sent a second time. The key is used for the request and kept nowhere. ``ready`` says
    without waiting whether ``result`` would return at once, for a window that must not block.
    """

    def __init__(self, text, key, listed=(), time_limit=TIME_LIMIT_S, client=None, look=1, labels=None, about=None,
                 smiles="", runs=(), signals=None, messages=None, effort=EFFORT, model=MODEL):
        self.question = text
        # Quick analysis asks QUICK_MODEL's role, every other question MODEL's: its equal on this key, or the chemist's
        # own model and effort for that role (ai_services.pick)
        self._chosen = ai_services.current()
        picked = ai_services.pick("quick" if model == QUICK_MODEL else "ask", effort, self._chosen)
        self._model, self._name = picked["model"], ai_services.name(self._chosen, picked["model"])
        # a conversation's earlier turns, ending with ``text`` (the two-pass analysis's second call), and the thinking
        # it may spend
        self._messages, self._effort = messages or [{"role": "user", "content": text}], picked["effort"]
        self._listed, self._limit, self.look = list(listed), time_limit, look
        # the labels (Q1, Q2) of the signals a question asks about; [] for a question with no signal chosen (its reply is
        # still read as a question's, with its answer), None for a consultation that is no question
        self.signals = None if signals is None else list(signals)
        self._runs = list(runs)   # the packet's LC-MS runs, which claimed peaks are checked against
        self._labels, self.about = dict(labels or {}), about   # label -> candidate id, as the question named them
        self._smiles = smiles                                   # of the structure asked about, for the record
        self._parts, self._final, self._error, self._stream, self._outcome = [], None, None, None, None
        self._request_id = self._first = None
        self._done, self._cancel = threading.Event(), threading.Event()
        self._started = self._ended = time.monotonic()
        threading.Thread(target=self._send, args=(key, client), name="consultation", daemon=True).start()

    def _send(self, key, client):
        try:
            is_live = client is None
            if client is None:
                if not key:
                    raise ai_services.Missing("no key")
                client = ai_services.client(key, self._limit, chosen=self._chosen, model_=self._model)
            import httpx2 as httpx
            retry_delays = (2.0, 5.0, 10.0, 20.0) if is_live else (2.0, 5.0)
            for attempt in range(len(retry_delays) + 1):
                try:
                    self._parts.clear()
                    self._first = None
                    with client.messages.stream(model=self._model, max_tokens=MAX_TOKENS, output_config={"effort": self._effort},
                                                messages=self._messages) as stream:
                        self._stream, self._request_id = stream, stream.request_id
                        for piece in stream.text_stream:
                            self._first = self._first or time.monotonic()
                            self._parts.append(piece)
                        self._final = stream.get_final_message()
                    break
                except Exception as err:
                    status_code = getattr(err, "status_code", None) or getattr(err, "status", None)
                    err_low = str(err).lower()
                    transient = (isinstance(err, httpx.HTTPError)
                                 or (isinstance(err, ai_services.ProviderError) and (
                                     err.status is None or err.timed_out
                                     or any(k in err_low for k in ("incomplete chunked", "peer closed", "connection", "timed out", "overloaded"))))
                                 or type(err).__name__ in ("APIConnectionError", "APITimeoutError", "RemoteProtocolError", "ReadError")
                                 or any(k in err_low for k in ("incomplete chunked", "peer closed connection"))
                                 or status_code in (408, 429, 500, 502, 503, 504, 529))
                    if not (is_live and transient and attempt < len(retry_delays) and not self._cancel.is_set()):
                        raise
                    time.sleep(retry_delays[attempt])
        except Exception as error:   # said in one sentence by result(); a consultation never stops an analysis
            self._error = error
        finally:
            self._ended = time.monotonic()
            self._done.set()

    def cancel(self):
        self._cancel.set()

    def ready(self) -> bool:
        return self._done.is_set() or self._cancel.is_set() or time.monotonic() - self._started > self._limit

    def result(self, cancelled=lambda: False) -> dict:
        if self._outcome is None:
            stopped = None
            while not self._done.wait(.1):
                stopped = ("cancelled" if self._cancel.is_set() or cancelled()
                           else "timed out" if time.monotonic() - self._started > self._limit else None)
                if stopped:
                    self._ended = time.monotonic()
                    try:   # ends the request; the thread that reads it then finishes on its own
                        self._stream.close()
                    except Exception:
                        pass
                    break
            self._outcome = self._read(stopped)
        return self._outcome

    def _read(self, stopped):
        final, text = None if stopped else self._final, "".join(list(self._parts))
        usage = getattr(final, "usage", None)
        outcome = {"status": stopped, "text": text, "structures": [], "rejected": [], "lc_dropped": [], "scheme_differs": "", "experiments": [],
                   "findings": "",
                   "labels": self._labels, "seconds": self._ended - self._started,
                   "first_seconds": self._first and self._first - self._started,
                   "input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None),
                   "cache_write": getattr(usage, "cache_creation_input_tokens", None) or 0,
                   "cache_read": getattr(usage, "cache_read_input_tokens", None) or 0,
                   # the hidden thinking within output_tokens, where the API counts it apart
                   "thinking_tokens": getattr(getattr(usage, "output_tokens_details", None), "thinking_tokens", None),
                   "effort": self._effort,
                   "request_id": self._request_id, "model": getattr(final, "model", None) or self._model, "look": self.look}
        if self.about:
            outcome.update(about=self.about, smiles=self._smiles, formation=read_formation(""))
        if self.signals is not None:
            outcome.update(signals=read_signals("", self.signals)["signals"], answer="")
        if stopped == "cancelled":
            return dict(outcome, message="The consultation was cancelled.")
        if not stopped and (self._error is not None or final is None):
            return dict(outcome, status="failed", message=_failure(self._error, self._name, self._chosen["name"])
                        + ("" if self.about else " The analysis continues without it."))
        reason = None if stopped else getattr(final, "stop_reason", None)
        if reason == "refusal":   # whatever had arrived is not a finished answer and is not used
            category = getattr(getattr(final, "stop_details", None), "category", None)
            return dict(outcome, status="declined", message=f"{ai_services.first(self._name)} declined this consultation"
                        + (f" (its safeguards named: {category})" if category else "")
                        + ". The question is not sent again in other words"
                        + ("." if self.about else "; the analysis continues without it."))
        status = stopped or ("cut off" if reason == "max_tokens" else "answered")
        if self.about:
            formation = read_formation(text)
            said = (f"{ai_services.first(self._name)} answered in {outcome['seconds']:.0f} s." if status == "answered" else
                    "The reply was cut off at its length limit." if status == "cut off" else
                    f"The question was stopped at its time limit of {self._limit:.0f} s.")
            return dict(outcome, status=status, formation=formation, message=said + (
                "" if formation["steps"] else " It gave no way for this structure to form." if status == "answered" else " Nothing could be read."))
        found = (read_signals(text, self.signals, self._listed, list(self._labels), self._runs) if self.signals is not None
                 else read(text, self._listed, list(self._labels), self._runs))
        said_none = not stopped and reason != "max_tokens" and bool(re.search(r'"structures"\s*:\s*\[\s*\]', text))
        again = " on a second look" if self.look == 2 else ""
        start = {"answered": f"{ai_services.first(self._name)} answered{again} in {outcome['seconds']:.0f} s.",
                 "cut off": "The reply was cut off at its length limit.",
                 "timed out": f"The consultation was stopped at its time limit of {self._limit:.0f} s."}[status]
        return dict(outcome, **found, status=status, message=f"{start} {summary(found, said_none)}".strip())


def _failure(error, name: str = ai_services.LLM, service: str = "Anthropic") -> str:
    """One sentence for a request to the model ``name`` at ``service`` that did not come back; no response text and no
    key is in it."""
    if isinstance(error, ai_services.Missing):   # only the app's own lack is said as a missing setting
        return ("No address is set for the AI service." if str(error) == "no address"
                else "No API key is stored for the consultation.")
    if isinstance(error, ImportError):   # any package the request's code path needs, not only anthropic
        missing = (error.name or "").split(".")[0]
        return (f"This installation lacks the {missing} package (reinstall or update the app)." if missing
                else f"This installation lacks a package ({error}); reinstall or update the app.")
    if isinstance(error, ai_services.ProviderError):
        return ai_services.failure(error, name)
    import anthropic

    said = str(getattr(error, "message", "") or "").lower()
    if isinstance(error, anthropic.AuthenticationError):
        return f"{service} did not accept the API key (it may be mistyped, disabled or expired)."
    if isinstance(error, anthropic.APIStatusError) and "credit balance" in said:
        return f"The {service} account of this key has no API credits left."
    if isinstance(error, anthropic.BadRequestError) and "workspace" in said:
        return "This API key is not tied to a workspace; create a key with a workspace selected."
    if isinstance(error, anthropic.PermissionDeniedError):
        return f"This API key may not use {name}."
    if isinstance(error, anthropic.NotFoundError):
        return f"{ai_services.first(name)} is not available to this API key."
    if isinstance(error, anthropic.RateLimitError):
        return f"{service}'s rate limit for this key was reached."
    if isinstance(error, anthropic.APIStatusError):
        busy = error.status_code >= 500
        return f"{service}'s service {'is busy or unavailable' if busy else 'rejected the request'} (HTTP {error.status_code})."
    if isinstance(error, anthropic.APITimeoutError):
        return f"{service} did not answer in time."
    if isinstance(error, anthropic.APIConnectionError):
        return f"{service} could not be reached; check the internet connection."
    if isinstance(error, anthropic.APIError):
        return f"The consultation failed ({type(error).__name__})."
    if isinstance(error, OSError):   # the connection broke off mid-reply
        return f"The connection to {service} broke off ({type(error).__name__}: {str(error)[:200]})."
    # anything else came up while reading the reply (an IndexError on a service's stream, for one): named plainly, with
    # what Python said for whoever helps
    return f"{service} sent a reply the app could not read ({type(error).__name__}: {str(error)[:200]})."


def follow_up(controller, key, time_limit=SECOND_LIMIT_S, client=None):
    """Start the one look, once everything listed was compared (``digest_parts``): the open signals labeled and asked
    in one question (``Focused``), or, with none open, the experiments that would settle the compounds the comparison
    calls Tentative or Cannot tell apart (``undecided``). None, and nothing sent, when neither is left."""
    store = controller.store
    text, data, signals = digest_parts(store)
    if signals:
        return Focused(store, data, key, time_limit, client, parts=(text, signals))
    if not undecided(data):
        return None
    return Consultation(text, key, [item["smiles"] for item in data["listed"]], time_limit, client, look=2,
                        labels={item["label"]: item["id"] for item in data["listed"]}, runs=data["lcms"])


def explain(controller, candidate_id: str, key, time_limit=SECOND_LIMIT_S, client=None, smiles: str = "") -> Consultation:
    """Ask how one structure could form from what is in the flask; returns at once. ``candidate_id`` is a listed
    compound's id, or, with ``smiles``, the id of a proposed structure that is not on the list yet.

    The outcome's ``formation`` is ``{"from", "steps", "supports", "refutes"}`` (``read_formation``); keep it with
    ``keep_formation``. It asks for the chemistry of a reaction and, like every question here, for answers only.
    """
    listed = {item["id"]: item["smiles"] for item in packet(controller.store)["listed"]}
    return Consultation(explain_question(controller.store, candidate_id, smiles), key, (), time_limit, client,
                        about=candidate_id, smiles=_canonical(listed.get(candidate_id) or smiles) or "")


def ask(text, key, cancelled=lambda: False, listed=(), time_limit=TIME_LIMIT_S, client=None) -> dict:
    """Send one question and wait for its outcome (see ``Consultation``)."""
    return Consultation(text, key, listed, time_limit, client).result(cancelled)


def pasted(text: str, listed=(), labels=None, look=1, runs=()) -> dict:
    """The outcome of a reply the chemist pasted, in the form ``Consultation.result`` gives. ``labels`` maps the
    question's labels (C1, C2, ...) to candidate ids, so that proposed experiments name their compounds; ``runs``
    are the packet's LC-MS runs, which claimed peaks are checked against."""
    found = read(text, listed, list(labels or {}), runs)
    said_none = bool(re.search(r'"structures"\s*:\s*\[\s*\]', text or ""))
    return dict(found, status="answered", message=summary(found, said_none), text=text, seconds=None, first_seconds=None,
                look=look, labels=dict(labels or {}), input_tokens=None, output_tokens=None, request_id=None, model=None)


def pasted_formation(text: str, candidate_id: str, smiles: str = "") -> dict:
    """The outcome of a pasted reply to ``explain_question``, in the form ``Consultation.result`` gives."""
    formation = read_formation(text)
    return {"status": "answered", "about": candidate_id, "smiles": _canonical(smiles) or "", "formation": formation, "text": text, "seconds": None,
            "first_seconds": None, "input_tokens": None, "output_tokens": None, "request_id": None, "model": None,
            "message": "" if formation["steps"] else "No way for this structure to form could be read from the reply."}


# ---- which proposals explain what is open ------------------------------------------------------------------------
# Several looks, ranked by evidence: keep only the proposals that explain an unexplained signal
# or mass, ranked by how much they explain by the app's own checks; drop the rest and count them.
REACH_PROTON = .2     # ppm past an unexplained multiplet's range a predicted 1H may lie (the comparison's 1H tolerance)
REACH_CARBON = 2.     # ppm from an unexplained 13C peak (the comparison's 13C tolerance)
REACH_FLUORINE = 10.  # ppm from a fluorine's estimated shift (the shift table's estimates are rough); else its type's range
                      # (a phosphorus has no estimate: its type's typical range, ``phosphorus_types``)


def open_items(data: dict, signals=None) -> list[dict]:
    """What a proposal can explain, from a packet: the distinctive items of the lead, each ``{kind ("1H", "13C", "19F",
    "31P", "mass"), words, ...}``: its resolved 1H multiplets (a pattern other than s or m), its 13C, 19F and 31P signals, and
    the ions and typed masses no listed compound fits. A singlet or a broad multiplet is left out: on a crude
    spectrum nearly every proposal has a predicted proton near one (distinctive evidence only).
    ``signals``: the one look's open signals (``digest_parts``); then the ions are those of its open LC-MS
    components, as the question asked them, not the raw peak list's."""
    items = []
    for spectrum in (data.get("unexplained") or {}).get("spectra", []):
        for item in spectrum["items"]:
            if spectrum["kind"] == "1H" and item["category"] in ("s", "m"):
                continue
            if spectrum["kind"] == "1H":
                items.append({"kind": "1H", "range": item["range"], "size": item["size"], "words": f"1H {item['ppm']:.2f}"})
            else:
                items.append({"kind": spectrum["kind"], "ppm": item["ppm"], "words": f"{spectrum['kind']} {item['ppm']:.1f}"})
    if signals is not None:   # the open components the one look asked about (a component's parent ion)
        items += [{"kind": "mass", "mz": entry["signal"]["mz"], "polarity": entry["polarity"], "pattern": None,
                   "tolerance": entry["tolerance"], "typed": False, "words": f"m/z {entry['signal']['mz']:.1f}"}
                  for entry in signals if entry.get("polarity") and entry["signal"].get("mz") is not None]
    for run in data["lcms"] if signals is None else []:
        items += [{"kind": "mass", "mz": ion["mz"], "polarity": ion["polarity"], "pattern": ion["pattern"],
                   "tolerance": run["tolerance_da"], "typed": False, "words": f"m/z {ion['mz']:.1f}"} for ion in run.get("unexplained") or []]
    masses = data.get("masses") or {}
    items += [{"kind": "mass", "mz": item["mz"], "polarity": item["polarity"], "pattern": None, "tolerance": masses["tolerance_da"],
               "typed": masses["typed"], "words": f"m/z {item['mz']:g}"} for item in masses.get("unexplained") or []]
    return items


def _explains(smiles: str, items: list[dict], shifts: dict | None) -> list[dict]:
    """The open items one structure accounts for by the app's own checks: an ion of its family at an unexplained m/z
    whose isotope pattern does not contradict its formula; a fluorine whose estimated shift (or type's range) holds an
    unexplained 19F signal, a phosphorus whose type's range holds an unexplained 31P signal; a predicted 1H shift in or
    near an unexplained multiplet; a predicted 13C shift near an unexplained 13C peak. ``shifts`` (``{"1H": [...], "13C": [...]}``) None: its NMR shifts could not be predicted."""
    from rdkit import Chem
    from .fluorine_types import expected as fluorines
    from .ions import agrees, family, pattern
    from .phosphorus_types import expected as phosphorus

    found, environments = [], {}
    for item in items:
        if item["kind"] == "mass":
            for ion in family(smiles, item["polarity"], neutral=item["typed"]):
                if abs(ion["mz"] - item["mz"]) <= item["tolerance"]:
                    wanted = pattern(ion["composition"])
                    seen = item["pattern"]
                    if seen is None or wanted is None or max(seen[0], wanted[0]) < .2 or agrees(wanted, seen):
                        found.append(item)
                        break
        elif item["kind"] in ("19F", "31P"):
            if item["kind"] not in environments:
                mol = Chem.MolFromSmiles(smiles)
                environments[item["kind"]] = (fluorines if item["kind"] == "19F" else phosphorus)(mol) if mol is not None else []
            for environment in environments[item["kind"]]:
                estimate, span = environment.get("predicted"), environment.get("range")
                if (estimate and abs(estimate["ppm"] - item["ppm"]) <= REACH_FLUORINE) or (
                        not estimate and span and span["low"] <= item["ppm"] <= span["high"]):
                    found.append(item)
                    break
        elif shifts is not None and item["kind"] == "1H":
            low, high = item["range"]
            if any(low - REACH_PROTON <= ppm <= high + REACH_PROTON for ppm in shifts.get("1H", [])):
                found.append(item)
        elif shifts is not None and item["kind"] == "13C":
            if any(abs(ppm - item["ppm"]) <= REACH_CARBON for ppm in shifts.get("13C", [])):
                found.append(item)
    return found


STATED_HSQC = (.04, .8)   # a stated CH pair matches an unassigned HSQC cross-peak this close (1H, 13C ppm)
STATED_ORIGIN = "consultation"
STATED_NOTE = "shifts as assigned by the consultation"


def _stated_found(smiles: str, given: dict, items: list, data: dict) -> list[dict]:
    """The open items the shifts a reply states account for: its 1H and 13C against the open signals, its CH pairs
    against the HSQC's unassigned cross-peaks."""
    flat = {"1H": [h for h, _ in given.get("pairs", [])] + list(given.get("1H", [])),
            "13C": [c for _, c in given.get("pairs", [])] + list(given.get("13C", []))}
    return [item for item in _explains(smiles, items, flat) if item["kind"] != "mass"] + _stated_hsqc(given.get("pairs", []), data)


def _off_note(given: dict, predicted: dict | None) -> str:
    """How far the prediction was from what the reply assigned, at the first stated CH pair: "predicted 5.97 / 53.8,
    assigned 6.87 / 46.6"."""
    pairs = given.get("pairs") or []
    if not pairs or not predicted or not predicted.get("1H") or not predicted.get("13C"):
        return STATED_NOTE
    h, c = pairs[0]
    near_h = min(predicted["1H"], key=lambda ppm: abs(ppm - h))
    near_c = min(predicted["13C"], key=lambda ppm: abs(ppm - c))
    return f"predicted {near_h:.2f} / {near_c:.1f}, assigned {h:.2f} / {c:.1f}"


def _stated_rows(molecule: dict, given: dict, predicted_rows: dict | None = None) -> dict | None:
    """The stated shifts as resonance rows on the structure's atoms, as the comparison needs them (atom ids): each CH
    pair on one carbon class and its hydrogens, a single 13C on a carbon class, a single 1H on a class bearing
    hydrogens. A class is a set of symmetry-equivalent atoms. With a prediction, a shift goes to the class whose
    predicted shift is nearest; without one, to the first free class of the right kind (aromatic above 95 ppm in 13C
    or 5.5 ppm in 1H). Which class takes which shift matters only for COSY and HMBC, not for the 1D or HSQC test.
    None when the structure's atoms cannot be mapped."""
    from .multispectral import _expanded

    expanded, lookup = _expanded(molecule)
    if expanded is None:
        return None
    names = {index: identifier for identifier, index in lookup.items()}
    ranks = list(equivalence.ranks(expanded))
    classes = {}
    for atom in expanded.GetAtoms():
        if atom.GetAtomicNum() > 1:
            classes.setdefault(ranks[atom.GetIdx()], []).append(atom.GetIdx())

    def hydrogens(members):
        return [n.GetIdx() for member in members for n in expanded.GetAtomWithIdx(member).GetNeighbors() if n.GetAtomicNum() == 1]

    predicted_at = {}   # class -> {"1H": ppm, "13C": ppm} from the prediction's own atom ids
    for isotope, rows in (predicted_rows or {}).items():
        for row in rows:
            for identifier in row.get("atom_ids", []):
                heavy = identifier.split(":generated-H-")[0]
                if heavy in lookup:
                    predicted_at.setdefault(ranks[lookup[heavy]], {})[isotope] = row["shift_ppm"]
    used, rows = set(), {"1H": [], "13C": []}

    def pick(ppm, isotope, carbon, with_h):
        free = [rank for rank, members in classes.items() if rank not in used
                and (expanded.GetAtomWithIdx(members[0]).GetAtomicNum() == 6) == carbon
                and bool(hydrogens(members)) == with_h if with_h or carbon]
        if not free:
            return None
        if predicted_at:
            known = [rank for rank in free if isotope in predicted_at.get(rank, {})]
            if known:
                return min(known, key=lambda rank: abs(predicted_at[rank][isotope] - ppm))
        aromatic = ppm > (95. if isotope == "13C" else 5.5)
        fitting = [rank for rank in free if expanded.GetAtomWithIdx(classes[rank][0]).GetIsAromatic() == aromatic]
        return (fitting or free)[0]

    for h, c in given.get("pairs", []):
        rank = pick(c, "13C", True, True)
        if rank is None:
            continue
        used.add(rank)
        rows["13C"].append({"shift_ppm": c, "atom_ids": [names[i] for i in classes[rank]], "origin": STATED_ORIGIN})
        rows["1H"].append({"shift_ppm": h, "atom_ids": [names[i] for i in hydrogens(classes[rank])], "origin": STATED_ORIGIN})
    for c in given.get("13C", []):
        rank = pick(c, "13C", True, False) or pick(c, "13C", True, True)
        if rank is not None:
            used.add(rank)
            rows["13C"].append({"shift_ppm": c, "atom_ids": [names[i] for i in classes[rank]], "origin": STATED_ORIGIN})
    for h in given.get("1H", []):
        rank = pick(h, "1H", True, True) or pick(h, "1H", False, True)
        if rank is not None:
            used.add(rank)
            rows["1H"].append({"shift_ppm": h, "atom_ids": [names[i] for i in hydrogens(classes[rank])], "origin": STATED_ORIGIN})
    return rows if rows["1H"] or rows["13C"] else None


def keep_stated(store, candidate_id: str, given: dict, prefer: bool, note: str = STATED_NOTE) -> dict | None:
    """Keep a reply's stated shifts for a listed compound as a "literature-reference" record of origin "consultation",
    in each 1D spectrum's solvent: the comparison uses it where the compound has no completed prediction, and, with
    ``prefer`` (its prediction fit nothing open and the stated shifts did), in its place. ``note`` says why
    (``STATED_NOTE``, or how far off the prediction was). The record carries ``origin`` so that the word can say "shifts
    as assigned by the consultation". None when the structure's atoms cannot be mapped."""
    from .processing import normalize_solvent

    candidate = store.get("candidate", candidate_id)
    molecule = store.get("molecule", candidate["molecule_id"])
    completed = [item for item in store.list("prediction", candidate_id=candidate_id) if item.get("status") == "completed"]
    rows = _stated_rows(molecule, given, completed[-1]["bundle"].get("resonances") if completed else None)
    if rows is None:
        return None
    solvents = {normalize_solvent(experiment.get("solvent")) for experiment in store.list("experiment")
                if experiment.get("role") == "target" and experiment.get("solvent")}
    record = None
    for solvent in sorted(solvent for solvent in solvents if solvent):
        record = store.put("literature-reference", {
            "candidate_id": candidate_id, "molecule_id": molecule["id"], "identity_key": molecule.get("identity_key"),
            "accepted_solvent": solvent, "resonances": rows, "active": True, "origin": STATED_ORIGIN, "prefer": prefer,
            "note": note, "provider": "Consultation"})
    return record


def restate(store, restated: list, words: dict) -> list[dict]:
    """The reply's stated shifts for compounds already listed: kept (``keep_stated``, preferred over the prediction)
    for each compound not Found whose prediction fits none of its open items and whose stated shifts fit one. On the
    22-reaction study a diazo aldehyde and a diazonium ion were listed with predictions 0.9 and 0.3 ppm off and called
    not found though the replies had assigned their signals. Returns ``[{"id", "name", "note"}]`` of those kept."""
    if not restated:
        return []
    _, data, signals = digest_parts(store)
    items = open_items(data, signals)
    data = dict(data, offsets=_offsets(store))
    by_smiles = {_canonical(candidate.get("smiles")): candidate for candidate in store.list("candidate") if candidate.get("included", True)}
    kept = []
    for entry in restated:
        candidate = by_smiles.get(_canonical(entry["smiles"]))
        if candidate is None or words.get(candidate["id"]) == _word("found"):
            continue
        stated = _stated_found(entry["smiles"], entry["stated"], items, data)
        completed = [item for item in store.list("prediction", candidate_id=candidate["id"]) if item.get("status") == "completed"]
        predicted = ({isotope: [row["shift_ppm"] for row in rows] for isotope, rows in completed[-1]["bundle"].get("resonances", {}).items()}
                     if completed else None)
        if not stated or (predicted and any(item["kind"] != "mass" for item in _explains(entry["smiles"], items, predicted))):
            continue
        note = _off_note(entry["stated"], predicted)
        if keep_stated(store, candidate["id"], entry["stated"], prefer=bool(predicted), note=note):
            kept.append({"id": candidate["id"], "name": candidate.get("name") or entry["name"], "note": note})
    return kept


def _offsets(store) -> dict:
    """{experiment id: (1H offset, 13C offset)} of ``knowns.reference``: what puts a picked position on the measured
    scale of the known compounds. {} when none can be read."""
    from . import knowns
    try:
        found = knowns.reference(store, ((store.list("analysis") or [{}])[-1]).get("sample_id"))
    except Exception:   # nothing compared, or no spectrum: positions are matched as picked
        return {}
    return {experiment: ((entry.get("offset_ppm") or {}).get("1H") or 0., (entry.get("offset_ppm") or {}).get("13C") or 0.)
            for experiment, entry in found.items()}


def _stated_hsqc(pairs, data: dict) -> list[dict]:
    """The unassigned HSQC cross-peaks a reply's stated CH pairs fall on, as open items (``{"kind": "HSQC", "words"}``):
    on a real crude a boroxine's 8.01 / 134.7 (S/N 57) was its strongest evidence and no 1D item held it. A reply may
    give a cross-peak as picked or on the referenced scale (``data["offsets"]``, from ``_offsets``); both count: on that
    crude the two were 0.07 ppm apart in 1H."""
    found = []
    for spectrum in data["spectra"]:
        if spectrum["kind"].upper() != "HSQC":
            continue
        dh, dc = (data.get("offsets") or {}).get(spectrum["experiment_id"], (0., 0.))
        for peak in spectrum["peaks"]:
            if peak["assigned"] or peak.get("ppm2") is None:
                continue
            places = {(peak["ppm"], peak["ppm2"]), (peak["ppm"] + dh, peak["ppm2"] + dc)}
            if any(abs(x - h) <= STATED_HSQC[0] and abs(y - c) <= STATED_HSQC[1] for h, c in pairs for x, y in places):
                found.append({"kind": "HSQC", "words": f"HSQC {peak['ppm']:.2f}/{peak['ppm2']:.1f}"})
    return found


MOST_ISOMERS_TRIED = 8   # stereoisomers of a proposal looked through for one that can be built


def _one_isomer(smiles: str) -> str:
    """``smiles`` with any stereo it leaves open decided (the first stereoisomer RDKit gives), for a check of shift
    positions only: CSP5 refuses an alkene written without its geometry, as replies often write one, and E and Z
    differ by less than the check's reach in most protons."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    from .diastereomers import buildable
    # the first that can be built: a cage's first stereoisomer may be one no molecule can have, which CSP5 then refuses
    options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, tryEmbedding=False, maxIsomers=MOST_ISOMERS_TRIED)
    forms = [Chem.MolToSmiles(form) for form in EnumerateStereoisomers(mol, options=options)]
    if len(forms) < 2:
        return forms[0] if forms else smiles
    return next((form for form in forms if buildable(form)), forms[0])


UNBUILDABLE = "No molecule can have these stereocentres: a 3D structure of it cannot be built."
KEPT_PREDICTIONS = 400   # predictions kept while the app runs (a structure in a solvent: one worker run, not three)
_kept, _kept_lock = {}, threading.Lock()


def _predictor():
    """The app's CSP5 for many structures at once as ``predict(smiles, solvent)``; None where its models are missing.

    A structure is predicted once per solvent while the app runs (``_predict_once``): pass 1's structures were
    predicted for pass 2, again for the check of the proposals and again by check_candidate, each a worker started
    from nothing."""
    try:
        from .adapters.csp5 import LocalCSP5Adapter
        adapter = LocalCSP5Adapter()
        adapter.validate_assets(threading.Event())
    except Exception:   # no models here (a test, a build without them): only masses, 19F and 31P are checked
        return None
    return lambda smiles, solvent: _predict_once(adapter, smiles, solvent)


def _wants_nmrnet(smiles: str) -> bool:
    """Whether the app's normal choice of predictor for this structure is NMRNet: it holds boron."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles or ""))
    return mol is not None and any(atom.GetAtomicNum() == 5 for atom in mol.GetAtoms())


def _wants_shiftdb(smiles: str) -> bool:
    """Whether this structure holds an element CSP5 has no token for (e.g. transition/main-group metals) and not boron."""
    from rdkit import Chem
    from .adapters.csp5 import SUPPORTED_ATOMIC_NUMBERS
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        return False
    nums = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
    return 5 not in nums and bool(nums - SUPPORTED_ATOMIC_NUMBERS)


def _shiftdb_entry(smiles: str, solvent) -> dict:
    """One metal/organometallic structure looked up by nmrshiftdb2 HOSE reference, in ``predict_many``'s form."""
    import tempfile
    from rdkit import Chem
    from .adapters.shiftdb import ShiftdbAdapter
    from .adapters.structures import normalize_structure

    mol = Chem.MolFromSmiles(str(smiles or ""))
    target_smi = smiles
    if mol is not None and len(Chem.GetMolFrags(mol)) > 1:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        main = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), sum(a.GetAtomicNum() for a in m.GetAtoms())))
        target_smi = Chem.MolToSmiles(main)
    record = normalize_structure(target_smi, "smiles")
    adapter = ShiftdbAdapter()
    request, expected, _ = adapter.prepare({"molblock": record.molblock, "identity_key": record.identity_key, "atom_ids": list(record.atom_ids)},
                                           solvent or "chloroform")
    with tempfile.TemporaryDirectory(prefix="shift-happens-shiftdb-") as folder:
        result = adapter.run(request, expected, folder, threading.Event())
    ids = expected["atom_ids"]
    expanded = Chem.AddHs(Chem.MolFromMolBlock(record.molblock, removeHs=False))
    return {"molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(expanded), "atom_ids": ids},
            "source": {"id": "shiftdb-one:" + smiles, "molecule_id": smiles,
                       "bundle": {"resonances": {isotope: [{"shift_ppm": float(row["shift_ppm"]), "atom_ids": [ids[row["provider_indices"][0]]]}
                                                           for row in result["resonances"][isotope]] for isotope in ("1H", "13C")}}}}


def _nmrnet_entry(smiles: str, solvent) -> dict:
    """One structure predicted by NMRNet, in the form ``predict_many`` gives an answer (``{"molecule", "source"}``):
    the shift of every hydrogen and carbon, one row per atom. NMRNet applies no solvent correction; it takes one
    structure a run, in tens of seconds. Raises with the reason where NMRNet will not take the structure."""
    import tempfile

    from rdkit import Chem

    from .adapters.nmrnet import NMRNetAdapter
    from .adapters.structures import normalize_structure

    record = normalize_structure(smiles, "smiles")
    adapter = NMRNetAdapter()
    request, expected, _ = adapter.prepare({"molblock": record.molblock, "identity_key": record.identity_key, "atom_ids": list(record.atom_ids)},
                                           solvent or "chloroform")
    with tempfile.TemporaryDirectory(prefix="shift-happens-nmrnet-") as folder:
        result = adapter.run(request, expected, folder, threading.Event())
    ids = expected["atom_ids"]
    expanded = Chem.AddHs(Chem.MolFromMolBlock(record.molblock, removeHs=False))   # the atoms in the order of ``ids``
    return {"molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(expanded), "atom_ids": ids},
            "source": {"id": "nmrnet-one:" + smiles, "molecule_id": smiles,
                       "bundle": {"resonances": {isotope: [{"shift_ppm": float(row["shift_ppm"]), "atom_ids": [ids[row["provider_indices"][0]]]}
                                                           for row in result["resonances"][isotope]] for isotope in ("1H", "13C")}}}}


def _predict_once(adapter, smiles, solvent) -> dict:
    """``adapter.predict_many`` for the structures nobody asked for yet, in one request; the others are read from what
    was kept, or waited for while another call is having them predicted. A structure the predictor refused is kept
    with its reason; a worker that failed as a whole is not kept, and everyone waiting for it is told."""
    from concurrent.futures import Future
    from .diastereomers import buildable
    where = (str(getattr(adapter, "root", "")), solvent or "")
    mine, waits = [], {}
    with _kept_lock:
        if len(_kept) > KEPT_PREDICTIONS:
            _kept.clear()
        for text in dict.fromkeys(smiles):
            if (where, text) not in _kept:
                _kept[where, text] = Future()
                mine.append(text)
            waits[text] = _kept[where, text]
    # A structure no molecule can have (a cage's bridgeheads marked the other way) is not sent: the predictor tried to
    # build the impossible photodimer for 315 s and the trans endoperoxide for 68 s, one request at a time, and every
    # other prediction of the analysis waited behind it. That, not the length of the window, lost 12 of 13.
    cannot = [text for text in mine if not buildable(text)]
    for text in cannot:
        waits[text].set_result(("failed", UNBUILDABLE, None))
    mine = [text for text in mine if text not in cannot]
    # A structure the app's own pipeline predicts with NMRNet (one with boron: ``adapters.combined.preferred_provider``)
    # goes there here too. Three candidate checks of two borylation runs came back "CSP5 has no trained element token
    # for: B" while the listed boron compounds of the same experiments had their NMRNet predictions.
    other = [text for text in mine if _wants_nmrnet(text)]
    for text in other:
        try:
            waits[text].set_result(("predicted", _nmrnet_entry(text, solvent), "NMRNet"))
        except Exception as error:   # refused or failed: said for this structure, the others go on
            waits[text].set_result(("failed", str(error)[:300], "NMRNet"))
    mine = [text for text in mine if text not in other]
    # Metal complexes and organometallics (outside CSP5's element set) fall back to nmrshiftdb2 HOSE lookup,
    # matching CombinedAdapter's fallback for listed catalysts and organometallic species.
    metals = [text for text in mine if _wants_shiftdb(text)]
    for text in metals:
        try:
            waits[text].set_result(("predicted", _shiftdb_entry(text, solvent), "nmrshiftdb2"))
        except Exception as error:
            waits[text].set_result(("failed", str(error)[:300], "nmrshiftdb2"))
    mine = [text for text in mine if text not in metals]
    if mine:
        try:
            answer = adapter.predict_many(mine, solvent, threading.Event())
        except Exception as error:
            with _kept_lock:
                for text in mine:
                    _kept.pop((where, text), None)
            for text in mine:
                waits[text].set_exception(error)
            raise
        for text in mine:
            entry = (answer.get("predicted") or {}).get(text)
            waits[text].set_result(("predicted", entry, answer.get("model")) if entry is not None else
                                   ("failed", str((answer.get("failed") or {}).get(text) or ""), answer.get("model")))
    predicted, failed, model = {}, {}, None
    for text, future in waits.items():
        kind, value, ran = future.result()
        (predicted if kind == "predicted" else failed)[text] = value
        model = model or ran
    return {"predicted": predicted, "failed": failed, "model": model}


def predict_ahead(data: dict, structures, wait: bool = False) -> None:
    """Start predicting ``structures`` (SMILES) now, all in one request, and return at once (or wait when
    ``wait=True``): whoever asks for one of them later (predict_shifts, check_candidate, ``weigh``) waits for
    this run or reads what it kept. ``data``: the packet, for the solvent those ask in."""
    from .processing import normalize_solvent
    wanted = [text for text in dict.fromkeys(structures) if isinstance(text, str) and _canonical(text)]
    predict = _predictor() if wanted else None
    if predict is None:
        return
    wanted = list(dict.fromkeys(wanted + [_one_isomer(text) for text in wanted]))   # ``weigh`` asks with the stereo decided
    spectra = data.get("spectra") or []
    proton = next((item["solvent"] for item in spectra if (item.get("isotopes") or [None])[0] == "1H"), None)
    solvents = {normalize_solvent(next((item["solvent"] for item in spectra), "chloroform"))} | ({normalize_solvent(proton)} if proton else set())

    def run(solvent):
        try:
            predict(wanted, solvent)
        except Exception:   # said by whoever asks for the structure
            pass
    threads = []
    for solvent in solvents:
        thread = threading.Thread(target=run, args=(solvent,), name="prediction ahead", daemon=True)
        thread.start()
        threads.append(thread)
    if wait:
        for thread in threads:
            thread.join(timeout=REQUEST_TIME_S)


def persist_cached_predictions(store, candidate_ids=None, solvents=None) -> int:
    """Persist already-computed in-memory predictions from ``_kept`` into ``store`` as completed ``prediction``
    records so a follow-up re-run does not re-run CombinedAdapter from scratch. Each is recorded under the predictor
    that made it: "csp5", or NMRNet or nmrshiftdb2 for a structure CSP5 does not take (``_predict_once``).
    Returns the number of prediction records written."""
    from .models import new_id, timestamp
    from .processing import normalize_solvent

    if solvents is None:
        said = [exp.get("solvent") or (exp.get("metadata") or {}).get("solvent")
                for exp in store.list("experiment") if exp.get("role") == "target"]
        solvents = sorted({normalize_solvent(s) for s in said if s})
    else:
        solvents = sorted({normalize_solvent(s) for s in solvents if s})
    if not solvents:
        return 0

    wanted_ids = set(candidate_ids) if candidate_ids is not None else None
    candidates = [c for c in store.list("candidate")
                  if c.get("included", True) and c.get("smiles") and (wanted_ids is None or c["id"] in wanted_ids)]
    if not candidates:
        return 0

    existing = set()
    for p in store.list("prediction", status="completed"):
        solv = normalize_solvent(p.get("solvent") or (p.get("bundle") or {}).get("solvent") or "")
        if p.get("candidate_id") and solv:
            existing.add((p["candidate_id"], solv))

    with _kept_lock:
        snapshot = [(where, text, fut) for (where, text), fut in _kept.items() if fut.done() and not fut.cancelled()]

    by_solvent_smiles = {}
    for (_, solv), text, fut in snapshot:
        try:
            kind, value, ran = fut.result()
        except Exception:
            continue
        if kind == "predicted" and isinstance(value, dict) and value.get("source"):
            norm_s = normalize_solvent(solv)
            made = (value, ran if ran in ("NMRNet", "nmrshiftdb2") else "csp5")
            by_solvent_smiles[(norm_s, text)] = made
            canon = _canonical(text)
            if canon:
                by_solvent_smiles.setdefault((norm_s, canon), made)

    if not by_solvent_smiles:
        return 0

    written = 0
    with store.transaction():
        for cand in candidates:
            smiles = cand["smiles"]
            canon = _canonical(smiles) or smiles
            iso = _one_isomer(smiles)
            cand_mol = store.get("molecule", cand.get("molecule_id")) if cand.get("molecule_id") else None
            cand_ids = (cand_mol or {}).get("atom_ids") or []
            for solv in solvents:
                if (cand["id"], solv) in existing:
                    continue
                made = (by_solvent_smiles.get((solv, smiles))
                        or by_solvent_smiles.get((solv, canon))
                        or (by_solvent_smiles.get((solv, iso)) if iso else None))
                if not made:
                    continue
                entry, provider = made
                resonances = ((entry.get("source") or {}).get("bundle") or {}).get("resonances") or {}
                if not resonances:
                    continue
                entry_ids = (entry.get("molecule") or {}).get("atom_ids") or []
                id_map = {}
                if cand_mol and entry_ids:
                    from rdkit import Chem
                    from .multispectral import _expanded
                    target_exp, lookup = _expanded(cand_mol)
                    target_ids = list(lookup.keys())
                    entry_mol = Chem.MolFromMolBlock((entry.get("molecule") or {}).get("molblock") or "", removeHs=False)
                    if (target_exp is not None and entry_mol is not None
                            and len(entry_ids) == entry_mol.GetNumAtoms() == target_exp.GetNumAtoms()):
                        match = (target_exp.GetSubstructMatch(entry_mol, useChirality=True)
                                 or target_exp.GetSubstructMatch(entry_mol, useChirality=False))
                        if len(match) == len(entry_ids):
                            id_map = {entry_ids[i]: target_ids[match[i]] for i in range(len(entry_ids))}
                    if not id_map and cand_ids and len(cand_ids) <= len(entry_ids):
                        heavy_map = dict(zip(entry_ids[:len(cand_ids)], cand_ids))
                        for eid in entry_ids:
                            base, sep, tail = eid.partition(":generated-H-")
                            if base in heavy_map:
                                id_map[eid] = heavy_map[base] + (sep + tail if sep else "")
                if id_map:
                    mapped = {}
                    for nuc, rows in resonances.items():
                        mapped[nuc] = [dict(row, atom_ids=[id_map.get(a, a) for a in (row.get("atom_ids") or [])])
                                       for row in rows]
                    resonances = mapped
                store.put("prediction", {
                    "id": new_id(),
                    "candidate_id": cand["id"],
                    "molecule_id": cand.get("molecule_id"),
                    "provider": provider,
                    "status": "completed",
                    "solvent": solv,
                    "created_at": timestamp(),
                    "bundle": {
                        "provider": provider,
                        "solvent": solv,
                        "resonances": resonances,
                    },
                })
                existing.add((cand["id"], solv))
                written += 1
    return written


WEIGH_S = 180   # the proposals' check waits this long for their predicted shifts: far past any real prediction


def weigh(store, structures, predict=None) -> dict:
    """Which proposed structures explain something no listed compound does, best first: ``{"kept": [structure with
    "evidence"], "dropped": [...], "checked": bool, "why": sentence}``. ``evidence`` is ``{"explains": [words of the
    open items it accounts for], "masses", "signals", "size" (of the 1H multiplets it accounts for: hydrogens of the reference compound when the amounts were measured, else relative area), "predicted"}``.

    The open items are those the one look asks about (``digest_parts``, ``open_items``), as the comparison leaves
    them now. A structure is kept only when it accounts for at least one (``_explains``); one whose NMR shifts could
    not be predicted can still be kept for a mass or a 19F or 31P signal, and ``unpredicted`` counts those dropped without a
    check of their shifts. Kept structures are ranked by masses explained, then signals, then the size of its 1H
    multiplets. Before any comparison, with nothing open, or when no prediction can be made here at all (the models
    missing, the predictor failing as a whole), all are kept as given (``checked`` False). ``predict(smiles, solvent)`` is CSP5's
    ``predict_many`` (``_predictor``) unless given; it only reads the store, so a window may run this on a worker thread.
    """
    from .processing import normalize_solvent

    structures = list(structures)
    _, data, signals = digest_parts(store, text=False)   # judged against what the one look asked (distinctive evidence only)
    items = open_items(data, signals)
    data = dict(data, offsets=_offsets(store))   # a stated cross-peak may be on either scale
    if not structures or not data["unexplained"]["compared"] or not items:
        return {"kept": structures, "dropped": [], "checked": False,
                "why": "" if not structures else "Nothing was compared with the spectra yet, so the proposals were not checked against them."
                if not data["unexplained"]["compared"] else "Nothing is left unexplained, so the proposals were not checked."}
    nmr, shifts = any(item["kind"] in ("1H", "13C") for item in items), {}
    if nmr:
        predict = predict or _predictor()
        solvent = next((spectrum["solvent"] for spectrum in data["spectra"] if spectrum["isotopes"][0] == "1H"), None)
        asked = {}   # the structure predicted -> the proposals it stands for (an alkene written with and without its geometry)
        for item in structures:
            asked.setdefault(_one_isomer(item["smiles"]), []).append(item["smiles"])
        late = False
        try:
            # A limit against a prediction that hangs, not against a slow one: a real structure takes seconds, and one
            # run waited ten minutes here behind predictions nobody was waiting for any more.
            from concurrent.futures import ThreadPoolExecutor
            from concurrent.futures import TimeoutError as Late
            pool = ThreadPoolExecutor(1)
            try:
                answer = pool.submit(predict, list(asked), normalize_solvent(solvent)).result(WEIGH_S) if predict else None
            except Late:
                answer, late = None, True
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        except Exception:   # the predictor failed as a whole
            answer = None
        if answer is None:   # no prediction here at all is the app's fault, not evidence: nothing is dropped for it
            return {"kept": structures, "dropped": [], "checked": False,
                    "why": (f"The shift prediction was not back within {WEIGH_S // 60} minutes, so the proposals were listed without the "
                            "check against the spectra." if late else
                            "No shift prediction is available here, so the proposals were listed without the check against the spectra.")}
        for smiles, entry in (answer.get("predicted") or {}).items():
            resonances = entry["source"]["bundle"]["resonances"]
            for original in asked.get(smiles, [smiles]):
                shifts[original] = {isotope: [row["shift_ppm"] for row in resonances.get(isotope, [])] for isotope in ("1H", "13C")}
    kept, dropped = [], []
    for structure in structures:
        predicted = structure["smiles"] in shifts
        given = structure.get("stated") or {}
        found = _explains(structure["smiles"], items, shifts.get(structure["smiles"])) if predicted else []
        # no prediction (a boron species, a Lewis adduct, a metal complex), or one that fits nothing open: the shifts
        # the reply assigns are tested; with a prediction they count only where it fits nothing and they do
        stated = None
        if any(given.values()) and not (predicted and any(item["kind"] != "mass" for item in found)):
            stated = _stated_found(structure["smiles"], given, items, data)
            if predicted and not any(item["kind"] != "mass" for item in stated):
                stated = None
            elif stated:
                found = [item for item in found if item["kind"] == "mass"] + stated
        if not predicted and stated is None:
            found = _explains(structure["smiles"], items, None)
        evidence = {"explains": [item["words"] for item in found], "masses": sum(item["kind"] == "mass" for item in found),
                    "signals": sum(item["kind"] != "mass" for item in found),
                    "size": round(sum(item.get("size", 0.) for item in found if item["kind"] == "1H"), 2), "predicted": predicted,
                    **({"stated": True} if stated is not None or (not predicted and any(given.values())) else {}),
                    **({"prefer_stated": True, "note": _off_note(given, shifts.get(structure["smiles"]))} if predicted and stated else {})}
        (kept if found else dropped).append(dict(structure, evidence=evidence))
    kept.sort(key=lambda item: (-item["evidence"]["masses"], -item["evidence"]["signals"], -item["evidence"]["size"]))
    unpredicted = sum(nmr and not item["evidence"]["predicted"] and not item["evidence"].get("stated") for item in dropped)
    return {"kept": kept, "dropped": dropped, "checked": True,
            "why": (f"Of those, {unpredicted} could not be predicted and the reply stated no shifts for "
                    f"{'it' if unpredicted == 1 else 'them'}, so only a mass or a 19F or 31P signal could have kept "
                    f"{'it' if unpredicted == 1 else 'them'}." if unpredicted else "")}


def suggest(session, outcome: dict, asked: str = "", predict=None, weighed: dict | None = None) -> list[str]:
    """List an outcome's structures as "suggested by the consultation" and keep a record of the consultation.

    Only the structures that explain something distinctive no listed compound does are listed, best first (``weigh``; pass
    ``weighed`` when it was worked out already, as a window does on a worker thread); those that explain nothing
    are not listed, and the record and ``outcome["message"]`` count them.

    Returns the new candidate ids. A structure the app listed itself while the question was out keeps the app as
    its origin and is not counted. The structures are listed together (``session.add_structures``): one the app
    cannot take (its structure reader refuses it) is left out, added to ``outcome["rejected"]`` with the reason and counted at the end of
    ``outcome["message"]``, and the rest are kept. The record (kind ``consultation``) holds the question as sent,
    the reply, the model, the seconds and the tokens, and under ``by_candidate`` what was said of each structure it
    added (``said`` reads that); it never holds the key.
    """
    from .models import new_id, timestamp

    controller = session.controller
    # the comparison's words before anything is listed: once they are, the comparison is no longer current
    words = _words(controller.store)
    before = {identifier: word for identifier, word in words.items() if word in (_word("found"), _word("tentative"))}
    listed = {_canonical(candidate.get("smiles")) for candidate in controller.store.list("candidate")
              if candidate.get("included", True)}
    weighed = weighed or weigh(controller.store, [item for item in outcome["structures"] if item["smiles"] not in listed], predict)
    new = [dict(item, new_elements=new_elements(controller.store, item["smiles"])) for item in weighed["kept"]
           if item["smiles"] not in listed]   # listed by the app while the question was out
    new.sort(key=lambda item: bool(item["new_elements"]))   # a structure with an element the flask lacks comes last
    # what each structure was proposed for: the kinds of the signals it stands under (``places``), so that one made for
    # an LC-MS mass alone can be folded once the comparison reads it Not found (lookalikes.no_evidence)
    where, made = outcome.get("places") or {}, {}
    for signal in outcome.get("signals") or []:
        kind = (where.get(signal.get("signal")) or {}).get("kind")
        for smiles in signal.get("smiles") or []:
            if kind:
                made.setdefault(smiles, set()).add(kind)
    new = [dict(item, made_for=sorted(made.get(item["smiles"], ()))) for item in new]
    if weighed["dropped"] or weighed["why"]:
        gone = len(weighed["dropped"])
        outcome["message"] = (f"{outcome.get('message') or ''}"
                              + (f" {gone} proposal{' explains' if gone == 1 else 's explain'} nothing distinctive the listed "
                                 f"compounds leave open (a resolved multiplet, a 13C, 19F or 31P signal, or a mass), by the app's checks "
                                 f"of shifts and masses, and {'is' if gone == 1 else 'are'} not listed."
                                 if gone else "") + (f" {weighed['why']}" if weighed["why"] else "")).strip()
    added, taken, refused = [], [], []
    # All listed with one change, so the window re-reads the comparison once (one per structure held it 2.7 s); one
    # structure the app cannot take comes back as None and must not lose the others (a tester's reply did).
    # an impurity's card says where it comes from
    ids = session.add_structures([{"text": item["smiles"], "name": item["name"], "origin": ORIGIN,
                                   "note": item["forms_by"] if item.get("impurity") and item.get("forms_by") else item["explains"]}
                                  for item in new])
    for item, identifier in zip(new, ids):
        if identifier is None:
            refused.append({"text": item["smiles"][:120], "why": NOT_ADDED})
        else:
            added.append(identifier)
            taken.append(item)
    new = taken
    if refused:
        outcome["rejected"] = list(outcome.get("rejected") or []) + refused
        one = len(refused) == 1
        outcome["message"] = (f"{outcome.get('message') or ''} {len(refused)} more {'was' if one else 'were'} left out, as the app "
                              f"could not take {'it as a complete structure' if one else 'them as complete structures'}.").strip()
    named = outcome.get("labels") or {}   # the question's labels; an experiment is kept by the ids of its compounds
    experiments = [dict(item, settles=[named.get(label, label) for label in item["settles"]],
                        shows={named.get(label, label): phrase for label, phrase in item["shows"].items()})
                   for item in outcome.get("experiments") or []]
    stated_kept = []   # the stated shifts of what was listed (no prediction, or one that fits nothing) and of listed compounds
    for item, identifier in zip(new, added):
        evidence = item.get("evidence") or {}
        if evidence.get("stated") and item.get("stated"):
            if keep_stated(controller.store, identifier, item["stated"], prefer=bool(evidence.get("prefer_stated")),
                           note=evidence.get("note") or STATED_NOTE):
                stated_kept.append({"id": identifier, "name": item["name"], "note": evidence.get("note") or STATED_NOTE})
    stated_kept += restate(controller.store, outcome.get("restated") or [], before)
    record_id = new_id()
    credited = credit(controller.store, outcome, record_id)
    contest(controller.store, outcome, record_id)
    with controller.lock, controller.store.transaction():
        controller.store.put("consultation", {
            "id": record_id, "created_at": timestamp(), "question": asked, "reply": outcome["text"],
            "kind": "second look" if outcome.get("look", 1) == 2 else "first look", "cost": _record_cost(outcome, asked),
            "candidate_ids": added, "structures": outcome["structures"], "rejected": outcome["rejected"],
            "notes": outcome.get("notes") or [],
            "by_candidate": dict(zip(added, new)), "look": outcome.get("look", 1),
            "scheme_differs": outcome.get("scheme_differs") or "", "experiments": experiments,
            "findings": outcome.get("findings") or "", "lc_dropped": outcome.get("lc_dropped") or [],
            "listed_meanwhile": [item["smiles"] for item in outcome["structures"] if item["smiles"] in listed],
            # what the comparison said before these were listed, for ``guard`` once they are compared
            "before": before if added else {},
            "dropped": weighed["dropped"], "checked": weighed["checked"], "calls": outcome.get("calls") or [],
            "requests": outcome.get("requests") or [],   # what the model asked for with tools (consult_tools)
            "stated": stated_kept,   # stated shifts kept for the comparison ("shifts as assigned by the consultation")
            "credited": credited,     # signals the reply gave to listed compounds (``credit``)
            # the two-pass analysis: its requests and their results, what was ruled out, the ledger
            **({"two_pass": outcome["two_pass"]} if outcome.get("two_pass") else {}),
            "places": outcome.get("places") or {},   # where each asked signal was (``places``)
            "signals": outcome.get("signals") or [], "labels": named,
            # the reply's word and amount for each listed compound it judged, beside the comparison's word then (``reading``)
            # (``not_its_own``: the signals given to it that the reply contests; an earlier reply's credit there is marked)
            "judged": [dict(item, candidate_id=named[item["label"]], rule=words.get(named[item["label"]], ""), **({"per_id": named[item["per"]]} if item.get("per") in named else {}))
                       for item in outcome.get("judged") or [] if item["label"] in named],
            **{key: outcome.get(key) for key in ("status", "message", "model", "seconds", "first_seconds", "input_tokens",
                                             "output_tokens", "request_id")}})
    if added:
        persist_cached_predictions(controller.store, added)
    return added


CREDIT_KIND = "consultation-credit"


def credit(store, outcome: dict, consultation_id: str = "") -> list[dict]:
    """Keep what a reply said a signal is when it named listed compounds for it and proposed nothing new (not "cannot
    tell"): one ``CREDIT_KIND`` record per (experiment, listed compound, signal; each multiplet of a coupled set, which
    is credited only when one compound is named for it), the model's assignment, in the shape of
    the chemist's ``assignment`` record so that the verdict rule can read both: ``experiment_id``,
    ``candidate_id``, for NMR ``acquired`` (``positions_ppm`` and the multiplet's ``range`` before the referencing
    offsets, so a re-referenced analysis still finds it) and ``source_data_hash`` (reprocessing makes it stale), for
    LC-MS ``peak`` (``minutes``, ``mz``); ``by`` "model", ``atom_ids`` (none: the question numbers no atoms), and
    where it came from (``consultation_id``, ``model``, ``created_at``, ``likely``). A later reply that gives the signal to
    the compound again replaces it; one that speaks of the signal without that compound removes it. The packet then
    counts the signal as theirs for the one look (``packet(credits=True)``), which says so (``digest_parts``): on
    six real reactions the focused looks asked again what the one look had just given to a listed compound and
    were told the same. Returns the records kept."""
    from .assignments import _offsets
    from .models import timestamp

    where, named = outcome.get("places") or {}, outcome.get("labels") or {}
    listed = {candidate["id"] for candidate in store.list("candidate")}
    now, model = timestamp(), outcome.get("model") or "a pasted reply"
    previous = store.list(CREDIT_KIND)
    kept, gone = [], []
    for item in outcome.get("signals") or []:
        place = where.get(item.get("signal"))
        if not place or not (item.get("likely") or item.get("listed") or item.get("smiles")):
            continue   # a signal the reply said nothing of changes nothing
        # a coupled set: one record per multiplet, each with its own range (the chemist's record is one multiplet; the
        # set's span would hold other compounds' lines)
        anchors = [_credit_anchor(store, dict(place, signal={"ppm": member["ppm"], "ppm2": None}, range=member["range"]), _offsets)
                   for member in place["members"]] if place.get("members") else [_credit_anchor(store, place, _offsets)]
        if None in anchors:
            continue
        ids = [] if item.get("smiles") or str(item.get("likely") or "").lower().startswith("cannot tell") else [
            named[label] for label in item.get("listed") or [] if label in named and named[label] in listed]
        if place.get("members") and len(ids) > 1:
            ids = []   # a set split between compounds: which multiplet is whose is not said (a nitration tube: the product and 1-pentanol on one set)
        for anchor in anchors:
            for record in previous:   # this signal's earlier credits: replaced, or taken back when the compound is not named now
                if _same_anchor(record, anchor):
                    (gone if record["candidate_id"] not in ids else []).append(record["id"])
            for identifier in ids:
                same = next((record for record in previous if record["candidate_id"] == identifier and _same_anchor(record, anchor)), None)
                kept.append(dict(anchor, id=same["id"] if same else _credit_id(), created_at=same["created_at"] if same else now,
                                 updated_at=now, candidate_id=identifier, by="model", atom_ids=[], signal=item["signal"],
                                 likely=item.get("likely") or "", consultation_id=consultation_id, model=model))
    with store.transaction():
        for identifier in gone:
            store.delete(CREDIT_KIND, identifier)
        for record in kept:
            store.put(CREDIT_KIND, record)
    return kept


def contest(store, outcome: dict, consultation_id: str = "") -> list[dict]:
    """Mark as contested an earlier reply's credit that this reply says is not that compound's (``not_its_own`` of its
    judged line): the record stays, with ``contested_by`` (this consultation) and ``contested_at``, and no longer
    explains the signal (``_credited``). A signal the comparison or the sole-owner rule gave is only recorded as
    contested on the judged line: those still decide the rule's word (``lead_result``). Returns the records
    marked."""
    from .assignments import _offsets
    from .models import timestamp

    named = outcome.get("labels") or {}
    marked = []
    for item in outcome.get("judged") or []:
        identifier = named.get(item["label"])
        for record in (store.list(CREDIT_KIND) if identifier and item.get("not_its_own") else []):
            if record.get("candidate_id") != identifier or "acquired" not in record:
                continue
            experiment = store.list("experiment", id=record["experiment_id"])
            offset = _offsets(store, experiment[-1])[0] if experiment else 0.
            low, high = [edge + offset for edge in (record["acquired"].get("range") or record["acquired"]["positions_ppm"][:1] * 2)]
            if any(low - .005 <= value <= high + .005 for value in item["not_its_own"]):
                marked.append(dict(record, contested_by=consultation_id, contested_at=timestamp()))
    with store.transaction():
        for record in marked:
            store.put(CREDIT_KIND, record)
    return marked


def _credit_id() -> str:
    from .models import new_id
    return new_id()


def _credit_anchor(store, place: dict, offsets) -> dict | None:
    """Where a credited signal is, as the chemist's assignment records it: NMR on the acquired axis with the data hash,
    LC-MS by minutes and m/z on the run's experiment. None when its experiment cannot be found."""
    signal = place.get("signal") or {}
    if signal.get("minutes") is not None:
        experiment = next((item for item in store.list("experiment") if "LC" in str(item.get("kind") or "").upper()
                           and (place.get("experiment_id") in (None, "", item["id"]))
                           and (not place.get("sample_id") or item.get("sample_id") == place.get("sample_id"))), None)
        if experiment is None:
            return None
        return {"experiment_id": experiment["id"], "peak": {"minutes": float(signal["minutes"]),
                                                             "mz": None if signal.get("mz") is None else float(signal["mz"])}}
    found = store.list("experiment", id=place.get("experiment_id") or "")
    if not found or signal.get("ppm") is None:
        return None
    experiment = found[-1]
    offset = offsets(store, experiment)[0]
    acquired = {"positions_ppm": [float(signal["ppm"]) - offset]}
    if place.get("range"):
        acquired["range"] = sorted(float(edge) - offset for edge in place["range"])
    return {"experiment_id": experiment["id"], "acquired": acquired, "source_data_hash": experiment.get("data_hash")}


def _same_anchor(record: dict, anchor: dict) -> bool:
    if record.get("experiment_id") != anchor["experiment_id"]:
        return False
    if "peak" in anchor:
        return "peak" in record and abs(record["peak"]["minutes"] - anchor["peak"]["minutes"]) <= .02
    return "acquired" in record and abs(record["acquired"]["positions_ppm"][0] - anchor["acquired"]["positions_ppm"][0]) <= .005


def _credited(store) -> list[dict]:
    """The live credits of listed compounds, as the one look reads them: ``[{candidate_id, place, likely, model}]``,
    ``place`` in the spectrum's current referencing (``places``' form). A credit on data reprocessed since
    (``source_data_hash``) is stale and left out."""
    from .assignments import _offsets
    listed = {candidate["id"] for candidate in store.list("candidate") if candidate.get("included", True)}
    experiments = {experiment["id"]: experiment for experiment in store.list("experiment")}
    found = []
    for record in store.list(CREDIT_KIND):
        experiment = experiments.get(record.get("experiment_id"))
        if record.get("candidate_id") not in listed or experiment is None or record.get("contested_by"):   # taken back (``contest``)
            continue
        if "peak" in record:
            place = {"kind": "ion", "experiment_id": experiment["id"], "signal": dict(record["peak"])}
        else:
            if record.get("source_data_hash") != experiment.get("data_hash"):
                continue
            offset = _offsets(store, experiment)[0]
            place = {"kind": "1H", "experiment_id": experiment["id"],
                     "signal": {"ppm": record["acquired"]["positions_ppm"][0] + offset, "ppm2": None}}
            if record["acquired"].get("range"):
                place["range"] = [edge + offset for edge in record["acquired"]["range"]]
        found.append({"candidate_id": record["candidate_id"], "place": place, "likely": record.get("likely") or "",
                      "model": record.get("model") or ""})
    return found


def judged_line(store, candidate_id: str) -> dict | None:
    """The latest consultation's judged line for a compound (``{word, amount, why, rule, not_its_own, ...}``), None
    when no reply judged it."""
    return next((item for record in sorted(store.list("consultation"), key=lambda record: record.get("created_at") or "", reverse=True)
                 for item in record.get("judged") or [] if item.get("candidate_id") == candidate_id and item.get("word") in JUDGED_WORDS), None)


def judged_state(word: str) -> str:
    """The result state a judged word stands for (``JUDGED_STATES``), in the table result_text has now."""
    from .result_text import WORDS
    return next(state for state in JUDGED_STATES[word] if state in WORDS)


def reply_ratio(store, line: dict, unit: dict | None, products=()) -> float | None:
    """A judged line's amount in the unit the table shows (``unit``: ``{"id", "by"}``, the compound that is 1), None
    when the line gives none or it cannot be converted. The reply's amounts are per mole of the compound it names
    (``per_id``), else of the intended product (``products``: candidate ids). The same compound as the table's: the
    amount as given. Another: divided by the reply's own amount of the table's unit compound, where it gave one."""
    amount = line.get("amount")
    if amount is None or not unit or not unit.get("id"):
        return None
    per = line.get("per_id") or (unit["id"] if unit.get("by") == "intended product" or unit["id"] in products else
                                 products[0] if len(products) == 1 else None)
    if per is None:
        return None
    if per == unit["id"]:
        return float(amount)
    other = judged_line(store, unit["id"])
    scale = other.get("amount") if other and (other.get("per_id") or per) == per else None
    return float(amount) / scale if scale else None


def reply_unit(store, unit: dict | None, products=()) -> dict | None:
    """The compound a table's amounts are per mole of once a reply gave amounts. ``unit`` (the table's own,
    ``{"id", "by"}``) wherever one of the reply's amounts converts into it (``reply_ratio``), and always when the
    chemist chose it. Else the compound the reply's amounts are per mole of, ``{"id", "by": "reply"}``: the table had
    no unit compound, or one the reply gave no amount for, and every amount of the reply was dropped (on ten virtual
    crudes 8 of the 29 compounds a Quick analysis called Found or Likely showed no amount, though the
    reply had given each one). ``unit`` again when no reply gave an amount or its amounts name no one compound."""
    if unit and unit.get("by") == "chosen":
        return unit
    given, seen = [], set()
    for record in sorted(store.list("consultation"), key=lambda record: record.get("created_at") or "", reverse=True):
        for item in record.get("judged") or []:
            if item.get("word") in JUDGED_WORDS and item.get("candidate_id") not in seen:   # each compound's latest line, as judged_line
                seen.add(item.get("candidate_id"))
                amount = item.get("amount", item.get("set_amount"))
                if amount is not None:
                    given.append(dict(item, amount=amount))
    if not given or (unit and unit.get("id") and any(reply_ratio(store, line, unit, products) is not None
                                                     for line in given if line.get("candidate_id") != unit["id"])):
        return unit
    per = {line.get("per_id") or (products[0] if len(products) == 1 else None) for line in given}
    return {"id": per.pop(), "by": "reply"} if len(per) == 1 and None not in per else unit


def in_reply_unit(result: dict | None, base: float | None, unit: dict, name: str) -> dict | None:
    """The app's own amount of a compound per mole of the reply's unit compound (``reply_unit``, by "reply"), so that one
    table holds one unit: divided by the app's own amount of that compound (``base``). No amount where the app
    measured none of it; the app's own is then kept as ``rule_ratio`` and said."""
    if result is None or result.get("ratio") is None:
        return result
    if not base:
        return dict(result, rule_ratio=result["ratio"], ratio=None, low=None, high=None, ratio_signals=[],
                    ratio_text=f"The app measured this compound but not {name}, the compound the amounts here are per mole of.")
    return dict(result, **{key: None if result.get(key) is None else result[key] / base for key in ("ratio", "low", "high")},
                ratio_reference=dict(unit),
                ratio_text=f"{result.get('ratio_text') or ''} Shown per mole of {name}, by the app's own measurement of it.".strip())


def _set_carrier(store, line: dict) -> str | None:
    """The candidate id of the set member whose row carries a set's amount: the member the reply named first, from the
    same consultation's judged lines (``judged_line``)."""
    return next((item.get("candidate_id") for record in sorted(store.list("consultation"), key=lambda record: record.get("created_at") or "", reverse=True)
                 for item in record.get("judged") or [] if item.get("set") == line["set"] and item.get("label") == line["set"][0]), None)


def lead_result(store, candidate_id: str, result: dict | None, unit: dict | None = None, products=(), names: dict | None = None) -> dict | None:
    """A compound's result as the screens show it: where a reply judged the compound, its word, state and reason are the
    reply's, marked ``source`` SOURCE_REPLY, with the rule's word and reason kept (``rule_word``, ``rule_state``,
    ``rule_reason``). As for the Analysis, the model judges
    every listed compound and its word leads, the rule's on hover (the rule had called oxanthrone Found where the reply
    doubted it). No reply line, no change.

    The amount too is the reply's where it gave one, in the table's unit
    (``reply_ratio``; ``unit`` the compound that is 1, ``products`` the intended products' ids): the ratio is Claude's,
    ``ratio_by`` "reply", and the app's own is kept as ``rule_ratio`` and said in ``ratio_text``. A benzaldehyde the app
    measured on a weak line at 0.03 stood in the table while the reply's 5.8, read on the aldehyde singlet, was one
    hover away. Where the reply gave none, or it cannot be converted, the app's amount stays, unless the reply gave the
    most there can be (``at_most``; after a carbamate the reply put under 0.07 showed the app's 0.83):
    then the row shows no amount but that bound (``at_most``, ``ratio_by`` "reply bound").

    A set the reply judged together (isomers no signal tells apart, ``read_judged``'s ``set``) is one family: its amount
    is counted once, on the row of the member the reply named first, as the set's (a family carries
    the summed amount, the split only where data decide it); the other members show none and say where it is."""
    line = judged_line(store, candidate_id)
    if line is None:
        return result
    if result is None:
        result = {"word": "Not checked", "state": "not_checked", "reason": "", "ratio": None, "low": None, "high": None,
                  "ratio_signals": [], "ratio_text": "", "ratio_reference": None, "evidence": [], "stale": False,
                  "keepable": False, "kept_shifts": []}
    marks = {"rule_word": result["word"], "rule_state": result["state"], "rule_reason": result.get("reason", ""),
             "reply_word": line["word"], "judged_amount": line.get("amount", line.get("set_amount")), "judged_why": line.get("why", ""),
             "contested": list(line.get("not_its_own") or [])}
    members = line.get("set") or []
    carrier = _set_carrier(store, line) if members else candidate_id
    shown = (reply_ratio(store, dict(line, amount=line.get("set_amount")) if members else line, unit, products)
             if unit and candidate_id != unit.get("id") and carrier == candidate_id else None)
    bound = (reply_ratio(store, dict(line, amount=line["at_most"]), unit, products)
             if shown is None and line.get("at_most") is not None and unit and candidate_id != unit.get("id") else None)
    if members and carrier != candidate_id and line.get("set_amount") is not None:
        held = (names or {}).get(carrier, members[0])
        marks.update(rule_ratio=result.get("ratio"), ratio=None, low=None, high=None, ratio_signals=[],
                     ratio_text=f"{ai_services.first(SOURCE_REPLY)}: judged in one set with {held}, whose row carries the set's amount; the data do not split it.")
    elif unit and unit.get("by") == "reply" and candidate_id == unit.get("id"):   # the reply's own unit compound (reply_unit)
        marks.update(rule_ratio=result.get("ratio"), ratio=1.0, low=1.0, high=1.0, ratio_signals=[], ratio_reference=dict(unit), ratio_by="reply",
                     ratio_text=f"{ai_services.first(SOURCE_REPLY)}: its amounts are per mole of this compound.")
    elif shown is not None or bound is not None:
        name = (names or {}).get(unit["id"], "the reference compound")
        own = result.get("ratio")
        together = f" for the set {' / '.join(members)} together (the data do not split it)" if members else ""
        said = (f"{shown:.2g} per mole of {name}{together}" if shown is not None else f"below {bound:.2g} per mole of {name}") + (
            f", read from {line['from']}" if line.get("from") else "")
        marks.update(rule_ratio=own, ratio=shown, low=shown, high=shown if shown is not None else bound, ratio_signals=[], ratio_reference=dict(unit),
                     ratio_by="reply" if shown is not None else "reply bound", **({"at_most": bound} if shown is None else {}),
                     ratio_text=f"{ai_services.first(SOURCE_REPLY)}: {said}" + ("." if own is None else f". The app's own measurement: {own:.2g}"
                                                            + (f" ({result['ratio_text'].rstrip('.')})." if result.get("ratio_text") else ".")))
    elif judged_state(line["word"]) == "not_found" and result.get("ratio") is not None:
        # no amount beside Not found: the app's own (0.99 of an acid the reply found no signal of) is kept for the hover
        marks.update(rule_ratio=result["ratio"], ratio=None, low=None, high=None, ratio_signals=[])
    return dict(result, **marks, source=SOURCE_REPLY, word=line["word"], state=judged_state(line["word"]),
                reason=f"{ai_services.first(SOURCE_REPLY)}: {line.get('why', '')}. {SOURCE_RULE[:1].upper() + SOURCE_RULE[1:]}: "
                       f"{result['word']}" + (f", {result['reason']}" if result.get("reason") else "."))


def source_note(result: dict | None) -> str:
    """Where a shown word comes from, and the other word, for a hover (each screen says whose word it is):
    "The LLM's reading (its 3.64 triplet). From the spectra alone: Cannot tell apart." or "From the spectra alone.
    The LLM's reading: Likely, 0.45 per mole of product."; "" when no reply judged the compound."""
    if not result or not result.get("source"):
        return ""
    if result["source"] == SOURCE_ANALYSIS:
        return result.get("analysis_note", "")
    amount = "" if result.get("judged_amount") is None else f", {result['judged_amount']:.2g} per mole of product"
    if result["source"] == SOURCE_REPLY:
        return (f"{ai_services.first(SOURCE_REPLY)}{amount}" + (f" ({result['judged_why']})" if result.get("judged_why") else "")
                + f". {SOURCE_RULE[:1].upper()}{SOURCE_RULE[1:]}: {result['rule_word']}.")
    return f"{SOURCE_RULE[:1].upper()}{SOURCE_RULE[1:]}. {ai_services.first(SOURCE_REPLY)}: {result['reply_word']}{amount}."


def reading(store, candidate_id: str) -> dict:
    """A compound's two words: ``{"rule": the current comparison's word ("" before one), "reply": the latest
    consultation's word for it (None when no reply judged it), "amount": that reply's amount per mole of the intended
    product or None, "why": its phrase, "lead": "reply" or "rule", "word": the word that leads, "source"}``, by the
    rule of ``lead_result``."""
    from . import assignments, result_text
    line = judged_line(store, candidate_id)
    screen = assignments.current_screen(store) or {}
    row = next((row for row in screen.get("results", []) if row["candidate_id"] == candidate_id), None)
    state = result_text.result(row, None, screen.get("fragments"))[0] if row else None
    rule = result_text.WORDS.get(state, "") if state else ""
    leads = line is not None and state is not None
    return {"rule": rule, "reply": line["word"] if line else None, "amount": line.get("amount") if line else None,
            "why": line.get("why", "") if line else "", "lead": "reply" if leads else "rule",
            "word": line["word"] if leads else rule, "source": SOURCE_REPLY if leads else SOURCE_RULE}


def reading_lines(store, names: dict) -> list[str]:
    """The latest reply's reading of the listed compounds, one line each, for the consultation's panel ("Claude's
    reading": the model's words, beside the app's own): "<name>: Likely, 0.45 per mole of product (<why>)"."""
    latest = next((record for record in sorted(store.list("consultation"), key=lambda record: record.get("created_at") or "", reverse=True)
                   if record.get("judged")), None)
    lines = []
    for item in (latest or {}).get("judged") or []:
        amount = "" if item["amount"] is None else f", {item['amount']:.2g} per mole of product"
        lines.append(f"{names.get(item['candidate_id'], item['label'])}: {item['word']}{amount} ({item['why']})")
    return [f"{READING_TITLE}:"] + lines if lines else []


READING_TITLE = "The LLM's reading of the listed compounds"


def said(store) -> dict:
    """What the consultations said of each structure they added: ``{candidate id: {explains, forms_by, confirm_by,
    lc_peaks, lc_text, new_elements, look, model, at}}``. ``explains``: the signals it would account for; ``forms_by``:
    how it could form; ``confirm_by``: the one measurement that would confirm it or rule it out; each a short phrase
    or "". ``lc_peaks``: the LC-MS peaks it accounts for, as ``read`` kept them after checking them against the run
    (``{sample_id, timepoint, retention_time_min, mz, adduct, polarity, why}``); ``lc_text`` the same in words, ""
    for none. ``new_elements``: the elements in it that no compound drawn in the scheme holds (["Br"]), which the
    chemist should be shown. ``look`` is 1 or 2, ``model`` None for a pasted reply, ``at`` when the reply was read.
    """
    found = {}
    for record in store.list("consultation") + store.list(SIGNALS_KIND):
        for identifier, item in (record.get("by_candidate") or {}).items():
            claims = list(item.get("lc_peaks") or [])
            found[identifier] = {**{field: item.get(field, "") for field in FIELDS}, "lc_peaks": claims,
                                 "lc_text": "; ".join(lc_words(claim) for claim in claims),
                                 "new_elements": list(item.get("new_elements") or []), "look": record.get("look", 1),
                                 "model": record.get("model"), "at": record.get("created_at")}
    return found


def lc_words(claim: dict) -> str:
    """One claimed LC-MS peak in words: "1.02 min (T1), m/z 181.1 as [M+H]+"."""
    return f"{claim['retention_time_min']:.2f} min ({claim['timepoint']}), m/z {claim['mz']:.1f} as {claim['adduct']}"


def _elements(smiles) -> set:
    from rdkit import Chem

    from .common_impurities import smiles_of
    mol = Chem.MolFromSmiles(smiles_of(smiles) or "")   # a solvent may be given by its name
    return {atom.GetSymbol() for atom in mol.GetAtoms()} if mol is not None else set()


def _scheme_elements(store) -> set:
    """The elements of the compounds drawn in the scheme (and of its solvent when given as a structure) and those the
    conditions name (``conditions_elements``); empty without a scheme. Worked out once per state of the store: the
    structure list asks it for every row it draws, each time it is drawn (every selection)."""
    memo = getattr(store, "memo", None)
    return memo("scheme_elements", lambda: _read_scheme_elements(store)) if memo else _read_scheme_elements(store)


def _read_scheme_elements(store) -> set:
    reaction = (store.list("reaction") or [{}])[-1]
    drawn = [smiles for key in ("reactants", "reagents", "products") for smiles in reaction.get(key) or []]
    return (set().union(*(_elements(smiles) for smiles in drawn + [reaction.get("reaction_solvent")]))
            | conditions_elements(_conditions(store))) if drawn else set()


def _conditions(store) -> str:
    """The reaction's conditions as written: the scheme's own, else those a batch kept with the analysis."""
    reaction, analysis = (store.list("reaction") or [{}])[-1], (store.list("analysis") or [{}])[-1]
    return " ".join(str(reaction.get("conditions") or analysis.get("conditions") or "").split())


COMMON_ELEMENTS = set("H Li B C N O F Na Mg Al Si P S Cl K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Rb Sr Y Zr Nb Mo "
                      "Ru Rh Pd Ag Cd In Sn Sb Te I Cs Ba La Ce Sm Yb Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi".split())
ABBREVIATIONS = {"Ac", "Ph", "Me", "Et", "Pr", "Bu", "Bn", "Bz", "Ts", "Tf", "Ms", "Py", "Cy", "Ar", "Boc", "Cbz"}


def conditions_elements(text: str) -> set:
    """The elements conditions name, by element name ("iridium") or in a formula ("PF6", "Ir(ppy)2(dtbbpy)PF6",
    "K2CO3"): a word counts as a formula when it is made of element symbols and common abbreviations (Ph, Ac, Me...)
    with at least two symbols, a digit, or one two-letter symbol, so that "blue LED", "298 K" and "I" add nothing."""
    from rdkit import Chem

    table, found = Chem.GetPeriodicTable(), set()
    names = {table.GetElementName(number).lower(): table.GetElementSymbol(number) for number in range(1, 104)}
    for word in re.split(r"[^A-Za-z0-9]+", text or ""):
        if word.lower() in names and names[word.lower()] in COMMON_ELEMENTS and word.lower() != "lead":
            found.add(names[word.lower()])
            continue
        parts = re.findall(r"([A-Z][a-z]{0,2})(\d*)", word)
        if not parts or "".join(symbol + digits for symbol, digits in parts) != word:
            continue
        symbols = [symbol for symbol, _ in parts if symbol not in ABBREVIATIONS]
        if any(symbol not in COMMON_ELEMENTS for symbol in symbols):
            continue
        if len(parts) >= 2 or any(digits for _, digits in parts) or (symbols and len(symbols[0]) == 2):
            found |= set(symbols)
    return found


def _drawn_elements(store) -> list[str]:
    """The elements of the drawn compounds, hydrogen included when carbon is there, in Hill order; [] without a scheme."""
    found = set(_scheme_elements(store))   # a copy: the store keeps the set it worked out
    if "C" in found:
        found.add("H")
    return sorted(found, key=lambda element: ({"C": 0, "H": 1}.get(element, 2), element))


def new_elements(store, smiles: str) -> list[str]:
    """The elements of a structure that no compound drawn in the scheme holds (["Br"]); [] when none or without a
    scheme. For any listed structure, whoever suggested it; ``said`` gives the same for the consultation's own."""
    drawn = _scheme_elements(store)
    return sorted(_elements(smiles) - drawn) if drawn else []


def advice(store) -> dict:
    """What the consultations of the latest analysis said beyond structures: ``{"scheme_differs": sentence or "",
    "findings": text or "", "experiments": [{experiment, setting, settles: [candidate ids], shows: {candidate id:
    phrase}}], "why_none": sentence or "", "model", "at"}``.

    ``scheme_differs``: the model's sentence when the data fit a different starting material or reagent than the
    one drawn. ``findings``: its account of what happened in the samples (``FINDINGS``: starting materials, product,
    by-products with their step, amounts, what is open and the next experiment, a mismatch with the scheme), given
    with the second look. ``experiments``: the experiments it proposes to settle the compounds the comparison left undecided,
    most decisive first. Both are the model's words, not results of the app. ``why_none`` says in one sentence
    why there are no experiments (and no findings), as far as the records show it: no consultation was made, the second look (which
    proposes them) was not made, a call was declined or failed, or the model proposed none. The latest analysis
    runs from the last first look on.
    """
    records = [record for record in store.list("consultation") if "formation" not in record]
    first = max((index for index, record in enumerate(records) if record.get("look", 1) == 1), default=0)
    latest = records[first:]
    differs = next((record for record in reversed(latest) if record.get("scheme_differs")), {})
    summed = next((record for record in reversed(latest) if record.get("findings")), {})
    proposed = next((record for record in reversed(latest) if record.get("experiments")), {})
    newest = proposed or differs
    second = next((record for record in reversed(latest) if record.get("look", 1) == 2), None)
    last = second or (latest[-1] if latest else None)
    why = ("" if proposed else
           "No consultation has been made for this experiment yet; it proposes experiments after an analysis." if last is None else
           f"No experiments: {last.get('message') or 'the consultation did not answer.'}" if last.get("status") != "answered" else
           "The consultation proposed no experiment." if second else
           "The consultation's second look, which proposes the experiments, has not been made for this analysis.")
    return {"scheme_differs": differs.get("scheme_differs", ""), "findings": summed.get("findings", ""),
            "experiments": list(proposed.get("experiments") or []),
            "why_none": why, "model": newest.get("model"), "at": newest.get("created_at")}


def proposals_line(store, route: str) -> str:
    """One sentence on whether a language model proposed any of the listed structures, and why not when none did:
    for the window at the end of an analysis and for the report, so that a list made by the app's own rules alone
    is never taken for one a model also looked at.

    ``route`` is what an analysis does now: "key" (a key is chosen and stored), "paste", or "no key" (the
    key route is chosen and no key is stored). A consultation's own sentence says why it brought nothing (declined,
    failed, stopped at its time limit)."""
    proposed = sum(candidate.get("origin") == ORIGIN for candidate in store.list("candidate") if candidate.get("included", True))
    looks = [record for record in store.list("consultation") if "formation" not in record]
    last = looks[-1] if looks else None
    if proposed:
        said = (f"{proposed} listed structure{' was' if proposed == 1 else 's were'} proposed by an LLM, "
                f"marked “{ORIGIN}”.")
        if last and last.get("status") != "answered":
            said += f" The latest consultation brought nothing: {last.get('message') or 'it did not answer.'}"
        return said
    none = "No language model proposed structures"   # the list is the scheme, the app's rules and the chemist's own
    if last is not None:
        if last.get("status") != "answered":
            return f"{none}: {last.get('message') or 'the consultation did not answer.'}"
        return f"{none} beyond the list: the consultation answered with nothing new."
    why = {"no key": "no API key is stored for the consultation",
           "paste": "the copy-and-paste consultation (Consult) was not used",
           "key": "no consultation was made for this experiment yet"}[route]
    return f"{none}: {why}."


def keep_formation(controller, outcome: dict, asked: str = "") -> None:
    """Keep the answer to ``explain`` with the experiment (kind ``consultation``, with ``formation``); never the key."""
    from .models import new_id, timestamp

    with controller.lock, controller.store.transaction():
        controller.store.put("consultation", {
            "id": new_id(), "created_at": timestamp(), "question": asked, "reply": outcome.get("text") or "",
            "about": outcome["about"], "smiles": outcome.get("smiles") or "", "formation": outcome["formation"],
            "kind": "explanation", "cost": _record_cost(outcome, asked, "explanation"),
            **{key: outcome.get(key) for key in ("status", "message", "model", "seconds", "first_seconds", "input_tokens",
                                                 "output_tokens", "request_id")}})


def formations(store) -> dict:
    """How each structure that was asked about could form, by the latest answer: ``{candidate id: {"from", "steps",
    "supports", "refutes", "smiles", "status", "message", "model", "at"}}``. ``smiles`` is the structure that was
    asked about, so an account asked for a waiting suggestion can be found again after it was kept under a new id.
    The four lists are the model's short phrases
    (the species it forms from, the steps in order, what in the data fits, what would rule it out); all empty when
    the model gave no way or the question was declined or failed, which ``status`` and ``message`` then say.
    """
    return {record["about"]: {**record["formation"], "smiles": record.get("smiles") or "", "status": record.get("status"),
                              "message": record.get("message") or "",
                              "model": record.get("model"), "at": record.get("created_at")}
            for record in store.list("consultation") if "formation" in record}


# ---- asking about signals the chemist chose ---------------------------------------------------------------------
# The chemist picks
# peaks, regions, cross-peaks or LC peaks in the viewers, may type a question, and the same model and routes as the
# consultation answer for each signal: what it likely is, structures that would give it, and how to confirm it.

SIGNALS_KIND = "signal-question"   # the record kind: kept apart from the looks, which say what an analysis proposed
MOST_PER_SIGNAL = 2                # structures for one signal: the best, and a second only where the data cannot decide
REFUSED_WORDS = {"RDKit cannot read this SMILES": "the structure it wrote could not be read",
                 WILDCARD: "the structure it wrote has an unspecified atom (a wildcard or R group)",
                 "reagent": "written as several molecules: taken as a reagent, not a product",
                 "background": "seen in most reactions of the batch: taken as background, not listed"}   # why, in the dialog
MOST_SIGNALS = 8                   # signals one question may ask about
MOST_ASKED = 500                   # characters of the chemist's own question that are sent
SIGNAL_REACH = {"1H": .02, "13C": .3, "19F": .1, "31P": .1}   # ppm: a picked peak this close to a clicked shift is that signal
NEARBY = {"1H": .3, "13C": 5., "19F": 5., "31P": 5.}          # ppm either side in which unassigned signals are named as nearby
MOST_NEARBY = 6
LC_REACH_MIN = .05                                 # minutes: an LC-MS peak this close to a clicked time is that peak
SIGNALS_ASK = """\
A chemist is identifying the compounds in a crude reaction mixture from its NMR and LC-MS data and asks about \
particular signals, labeled Q1, Q2 and so on at the end, each with what the app knows of it. Before them are the \
reaction as drawn, the compounds already listed, and all the measured signals and masses; a signal followed by \
"-> C2" is assigned to that listed compound, by the chemist or by the app's comparison.

For each signal asked about, say what it most likely is, which listed compounds could give it, which compounds not \
listed yet would give it, and the one measurement that would show what it is. An assignment may be wrong: say so \
when the signal does not fit the compound it is assigned to. The scheme as drawn may be incomplete: a reagent \
written only as text, or one used in an earlier step in the same flask, may be missing from it. Give each signal \
one best explanation, and a second structure only where the measured data cannot decide between the two; never a \
structure you would yourself call a poor or rough fit. When the data fix a fragment but not the whole molecule, say \
so in likely (the fragment, and what stays open) and give at most two structures that complete it.
""" + MEASURED_FIRST
SIGNAL_PHRASES = """\
- signals: one entry for each signal asked about, in the order given.
- signal: its label, such as Q1.
- likely: what the signal most likely is: the fragment or chemical environment that gives it, as one short phrase \
(for example "the OCH2 of an ethyl ester, q J 7.1" or "residual CHCl3").
- listed: the labels of the listed compounds that could give this signal; an empty list when none could.
- confirm_by (of a signal): what shows what it is, as one short phrase: what a measured spectrum already shows (its \
label and the peak or cross-peak), or else the one measurement not yet made that would.
- structures: compounds not listed yet that would give this signal: the best explanation first, then a second only \
where the measured data cannot decide between the two, at most {most}, none you would rate a poor or rough fit; an \
empty list when a listed compound or an artifact accounts for it. A solvent, known impurity or contaminant you name for a signal and that is not listed is given as a structure too, \
with where it comes from in forms_by (for example "comes from the wash solvent"). Each \
field of a structure as follows.
"""
SIGNAL_ANSWER = """\
- answer: the answer to the chemist's question, in at most three sentences of plain chemist's language.
"""


def signal_name(store, experiment_id: str, signal: dict) -> str:
    """A chosen signal in a few words, for a list: "1H 8.08 ppm", "HSQC 4.11 / 60.5 ppm", "LC-MS 1.02 min, m/z 181.1"."""
    found = store.list("experiment", id=experiment_id) if experiment_id else []
    kind = str(found[-1].get("kind") or "") if found else ""
    if signal.get("minutes") is not None:
        return f"LC-MS {signal['minutes']:.2f} min" + (f", m/z {signal['mz']:g}" if signal.get("mz") is not None else "")
    places = [3 if not found or "1H" == (found[-1].get("isotopes") or ["1H"])[0] else 1, 1]
    at = " / ".join(f"{signal[key]:.{place}f}" for key, place in zip(("ppm", "ppm2"), places) if signal.get(key) is not None)
    return f"{kind or 'NMR'} {at} ppm".strip()


def _reaches(peak: dict, signal: dict, isotopes) -> bool:
    """Whether a picked peak of the packet is (part of) a signal the chemist chose: inside the chosen range, or
    within ``SIGNAL_REACH`` of the chosen shift, on every axis; a multiplet counts when its own range meets it."""
    def on(order):
        for axis, isotope in enumerate(isotopes[:2]):
            key, span = ("ppm", "ppm2")[axis], ("range", "range2")[axis]
            at, chosen = peak.get(order[axis]), signal.get(key)
            if at is None or chosen is None:
                return False
            reach = SIGNAL_REACH.get(isotope, .3)
            low, high = sorted(signal[span]) if signal.get(span) else (chosen - reach, chosen + reach)
            own = sorted(peak[span]) if axis == 0 and peak.get(span) else (at, at)
            if own[1] < low or own[0] > high:
                return False
        return True
    like = len(isotopes) == 2 and isotopes[0] == isotopes[1]   # a COSY cross-peak may be kept either way round
    return on(("ppm", "ppm2")) or (like and on(("ppm2", "ppm")))


def _integral(store, experiment_id: str, ppm: float) -> float | None:
    """The chemist's integral that holds ``ppm``, in H against the one they set (as the viewer shows it); None when none does."""
    import numpy as np
    from .processed_spectra import effective_experiment

    kept = store.list("nmr-integration", id=experiment_id)   # the viewer's integrals (session.NMR_INTEGRATION)
    value = kept[-1]["value"] if kept else {}
    regions = value.get("regions") or []
    region = next((item for item in regions if item["low"] <= ppm <= item["high"]), None)
    if region is None:
        return None
    experiment = effective_experiment(store, store.list("experiment", id=experiment_id)[-1])
    x = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
    y = np.real(np.asarray(store.read_array(experiment["data_hash"])))
    order = np.argsort(x)
    x, y = x[order], y[order]

    def area(part):
        first, last = np.searchsorted(x, [part["low"], part["high"]])
        return float(np.trapezoid(y[first:last], x[first:last])) if last - first > 1 else 0.

    reference = regions[min(int(value.get("reference", 0)), len(regions) - 1)]
    return area(region) / area(reference) * float(value.get("value", 1.)) if area(reference) else None


PARTNER_SNR = 10.        # a point of a map or spectrum this many times its noise at a signal's place is read as a signal there
PARTNER_OVER = 5.        # and, in an HSQC or HMBC, this many times the noise above its surroundings (consult_tools.MAP_SNR)
PARTNER_REACH = {"1H": .015, "13C": .3}   # ppm either side of a chosen shift the maps are read at
DIAGONAL_PPM = .1         # a COSY point this close to the diagonal is the signal itself
MOST_PARTNERS = 4         # partners given from one map, the strongest
TYPED_REACH = {"1H": .15, "13C": 3.}      # ppm either side of a shift the chemist typed in which the spectrum's signals are given
_ARRAYS: dict = {}        # a spectrum's arrays and noise, by its data, while the process lives


def _arrays(store, experiment_id: str):
    """(axes, data, noise) of a spectrum as compared (``effective_experiment``): axes [x] or [x, y], data indexed
    data[y, x] for a map; noise is 1.4826 times the median absolute deviation of the whole spectrum or map."""
    import numpy as np
    from .processed_spectra import effective_experiment

    experiment = effective_experiment(store, store.list("experiment", id=experiment_id)[-1])
    key = (experiment["data_hash"], tuple(axis["values_hash"] for axis in experiment["axes"]))
    if key not in _ARRAYS:
        axes = [np.asarray(store.read_array(axis["values_hash"]), dtype=float) for axis in experiment["axes"]]
        data = np.real(np.asarray(store.read_array(experiment["data_hash"])))
        level = np.abs(data) if data.ndim == 2 else data
        noise = 1.4826 * float(np.median(np.abs(level - np.median(level)))) or 1.
        if len(_ARRAYS) >= 6:   # the spectra and maps of one experiment are enough
            _ARRAYS.clear()
        _ARRAYS[key] = (axes, data, noise)
    return _ARRAYS[key]


def _maxima(axis, profile, threshold: float, merge: float) -> list[tuple[float, float]]:
    """(position, value) of the local maxima of a profile at or above ``threshold``, the strongest first, one per
    ``merge`` ppm."""
    import numpy as np
    order = np.argsort(axis)
    x, y = np.asarray(axis)[order], np.asarray(profile)[order]
    tops = [index for index in range(1, len(y) - 1) if y[index] >= threshold and y[index] >= y[index - 1] and y[index] >= y[index + 1]]
    found = []
    for index in sorted(tops, key=lambda index: -y[index]):
        if all(abs(x[index] - other) > merge for other, _ in found):
            found.append((float(x[index]), float(y[index])))
    return found


def _over_surroundings(magnitude, noise, places, band) -> tuple[list, set]:
    """An HSQC or HMBC partner's height as the other map tools give it (``map_artifacts.above_surroundings``): for
    each ``(position, row, column)`` (one of the two None: the tallest point of ``band`` is taken there),
    ``[(position, height above its surroundings)]`` and the positions that stand under ``PARTNER_OVER`` times the
    noise above them: the foot of a taller peak. A methyl read "S/N 33" here and 9 by a lookup at the same place."""
    import numpy as np
    from .map_artifacts import above_surroundings
    found, feet = [], set()
    for position, row, column in places:
        if row is None:
            row = int(band[np.argmax(magnitude[band, column])])
        else:
            column = int(band[np.argmax(magnitude[row, band])])
        over = above_surroundings(magnitude, row, column)
        found.append((position, max(over, 0.)))
        if over < PARTNER_OVER * noise:
            feet.add(position)
    return found, feet


def map_partners(axes, data, noise, ppm: float, isotope: str, cosy: bool) -> list[tuple[float, float, bool]]:
    """What a 2D map shows at one shift: ``[(partner shift, signal-to-noise, on a ridge)]``, the strongest first. For
    a COSY (``cosy``), the cross-peaks at the 1H shift ``ppm`` on both sides of the diagonal (the weaker side counts),
    away from the diagonal; for an HSQC or HMBC (x 1H, y 13C), the carbons at a 1H shift or the protons at a 13C
    shift (``isotope``). A point counts from ``PARTNER_SNR`` times the map's noise.

    A strong signal's t1 noise runs through its row and column, unevenly: on a real COSY the reaction solvent's 2.96
    singlet stood 250 to 800 times the noise across most of the map, and a symmetrised map shows it on both sides, so
    it gave every aromatic proton a "partner" at 2.96. Each point is therefore taken above its row's and column's
    ``map_artifacts.RIDGE_PERCENTILE`` level (about the noise in an ordinary row), and a partner in a row or column whose level is
    ``map_artifacts.RIDGE_LEVEL`` times the noise or more is flagged, unless it stands ``map_artifacts.STANDS_OUT``
    times above that level: a ridge raises its whole row, and a real cross-peak in the solvent's row stands far above it."""
    import numpy as np
    from .map_artifacts import STANDS_OUT, map_levels, on_ridge
    x, y = axes
    column_level, row_level = map_levels(data)

    def above(rows, columns):   # the map above its row's and column's level, in the rows and columns read (not the whole map)
        return np.clip(np.abs(data[np.ix_(rows, columns)]) - np.maximum(column_level[columns][None, :], row_level[rows][:, None]), 0., None)

    every_row, every_column = np.arange(len(y)), np.arange(len(x))
    reach = PARTNER_REACH[isotope]
    heights = {}   # position -> height above the level, of the maxima found below

    def ridge(levels, axis, position):
        if not on_ridge(levels, axis, position, noise):
            return False
        level = float(levels[int(np.argmin(np.abs(np.asarray(axis) - position)))])
        return heights.get(position, 0.) + level < STANDS_OUT * level   # on a ridge and no taller than it

    if cosy:
        column = above(every_row, np.flatnonzero(np.abs(x - ppm) <= reach)).max(axis=1) if (np.abs(x - ppm) <= reach).any() else np.zeros(len(y))
        row = above(np.flatnonzero(np.abs(y - ppm) <= reach), every_column).max(axis=0) if (np.abs(y - ppm) <= reach).any() else np.zeros(len(x))
        order = np.argsort(x)
        both = np.minimum(column, np.interp(y, x[order], row[order]))   # a cross-peak is on both sides of the diagonal
        both[np.abs(y - ppm) <= DIAGONAL_PPM] = 0.
        found = _maxima(y, both, PARTNER_SNR * noise, .03)
        heights.update(found)
        flags = [ridge(row_level, y, position) or ridge(column_level, x, position) for position, _ in found]
    elif isotope == "1H":
        inside = np.abs(x - ppm) <= reach
        found = _maxima(y, above(every_row, np.flatnonzero(inside)).max(axis=1) if inside.any() else np.zeros(len(y)), PARTNER_SNR * noise, .5)
        heights.update(found)
        columns = np.flatnonzero(inside)
        found, feet = _over_surroundings(np.abs(data), noise, [(position, int(np.argmin(np.abs(y - position))), None) for position, _ in found], columns)
        flags = [ridge(row_level, y, position) or position in feet for position, _ in found]
    else:
        inside = np.abs(y - ppm) <= reach
        found = _maxima(x, above(np.flatnonzero(inside), every_column).max(axis=0) if inside.any() else np.zeros(len(x)), PARTNER_SNR * noise, .03)
        heights.update(found)
        rows = np.flatnonzero(inside)
        found, feet = _over_surroundings(np.abs(data), noise, [(position, None, int(np.argmin(np.abs(x - position)))) for position, _ in found], rows)
        flags = [ridge(column_level, x, position) or position in feet for position, _ in found]
    clear = [(position, value / noise, False) for (position, value), flag in zip(found, flags) if not flag]
    ridged = [(position, value / noise, True) for (position, value), flag in zip(found, flags) if flag]
    return clear[:MOST_PARTNERS] + ridged[:MOST_PARTNERS]


def _measured_there(store, data: dict, spectrum: dict, ppm: float) -> tuple[list[str], list[str]]:
    """What the measured spectra show at a chosen 1D signal: ([what the spectrum itself shows there], [its partners in
    every COSY, HSQC and HMBC of the same timepoint, or that a map shows none])."""
    import numpy as np
    isotope, own, said = spectrum["isotopes"][0], [], []
    if isotope not in PARTNER_REACH:
        return own, said
    try:
        (axis,), values, noise = _arrays(store, spectrum["experiment_id"])
        inside = np.abs(axis - ppm) <= PARTNER_REACH[isotope]
        if inside.any():
            top = float(np.max(values[inside]))
            tallest = float(np.max(values)) or 1.
            where = float(axis[inside][int(np.argmax(values[inside]))])
            own.append(f"the spectrum there: a maximum at {where:.3f} ppm, S/N {top / noise:.0f}, height {100 * top / tallest:.2f} "
                        "with the tallest = 100")
    except (KeyError, ValueError, IndexError):
        pass
    for other in data["spectra"]:
        if len(other["isotopes"]) != 2 or other["timepoint"] != spectrum["timepoint"] or isotope not in other["isotopes"]:
            continue
        cosy = other["isotopes"] == ["1H", "1H"]
        try:
            axes, values, noise = _arrays(store, other["experiment_id"])
            found = map_partners(axes, values, noise, ppm, isotope, cosy)
        except (KeyError, ValueError, IndexError):
            continue
        kind, places = other["kind"], 1 if (not cosy and isotope == "1H") else 2
        clear = [(position, snr) for position, snr, ridged in found if not ridged]
        ridged = [position for position, _, ridged in found if ridged]
        partner = {"13C": "carbons ", "15N": "nitrogens "}.get(other["isotopes"][1], "protons ")
        words = (("cross-peaks to " if cosy else partner if isotope == "1H" else "protons ")
                 + ", ".join(f"{position:.{places}f} (S/N {snr:.0f})" for position, snr in clear)) if clear else \
            f"nothing above S/N {PARTNER_SNR:g} at {ppm:.3f}"
        if ridged:
            words += ("; at " + ", ".join(f"{position:.{places}f}" for position in ridged)
                      + " it cannot tell, as a strong signal's t1-noise ridge runs there")
        said.append(f"{other['label']} {kind}: {words}")
    return own, said


def typed_shifts(asked: str) -> list[float]:
    """The shifts a chemist's question names: "ppm8", "8 ppm", "at 7.70 ppm" give 8.0 and 7.7."""
    import re
    found = re.findall(r"ppm\s*~?\s*(\d{1,3}(?:\.\d+)?)|(\d{1,3}(?:\.\d+)?)\s*ppm", asked or "")
    return list(dict.fromkeys(float(first or second) for first, second in found))


def _near_typed(store, data: dict, shift: float) -> list[str]:
    """The signals of each 1D spectrum near a shift the chemist typed, from the spectrum itself (a weak one the picked
    list left out included), with their COSY, HSQC and HMBC partners."""
    import numpy as np
    lines = []
    for spectrum in data["spectra"]:
        isotope = spectrum["isotopes"][0] if len(spectrum["isotopes"]) == 1 else None
        if isotope not in TYPED_REACH or not (RANGES_TYPED[isotope][0] <= shift <= RANGES_TYPED[isotope][1]):
            continue
        try:
            (axis,), values, noise = _arrays(store, spectrum["experiment_id"])
        except (KeyError, ValueError, IndexError):
            continue
        inside = np.abs(axis - shift) <= TYPED_REACH[isotope]
        found = _maxima(axis[inside], values[inside], PARTNER_SNR * noise, .01 if isotope == "1H" else .2)[:MOST_NEARBY]
        if not found:
            lines.append(f"near {shift:g} ppm in {spectrum['label']} ({spectrum['kind']}): nothing above S/N {PARTNER_SNR:g}")
        for position, value in sorted(found, key=lambda item: -item[0]):
            places = 3 if isotope == "1H" else 1
            _, more = _measured_there(store, data, spectrum, position)   # its partners; its own maximum is the line itself
            lines.append(f"near {shift:g} ppm in {spectrum['label']} ({spectrum['kind']}): {position:.{places}f}, S/N {value / noise:.0f}"
                         + ("; " + "; ".join(more) if more else ""))
    return lines


RANGES_TYPED = {"1H": (-1., 14.), "13C": (14.1, 230.)}   # a typed shift up to 14 is a proton's, above it a carbon's


def _nmr_line(store, spectrum: dict, signal: dict, data: dict | None = None) -> str:
    isotopes = spectrum["isotopes"]
    places = [3 if isotope == "1H" else 1 for isotope in isotopes]
    at = " / ".join(f"{signal[key]:.{place}f}" for key, place in zip(("ppm", "ppm2"), places) if signal.get(key) is not None)
    said = [f"spectrum {spectrum['label']} ({_about(spectrum)}), at {at} ppm"]
    if signal.get("range"):
        span = [sorted(signal[key]) for key in ("range", "range2") if signal.get(key)]
        said.append("the chemist selected " + " by ".join(f"{low:.{place}f} to {high:.{place}f}" for (low, high), place in zip(span, places)) + " ppm")
    hits = [peak for peak in spectrum["peaks"] if _reaches(peak, signal, isotopes)]
    said.append(("picked there: " + "; ".join(peak["text"] for peak in hits)) if hits else "not among the picked peaks")
    assigned = sorted({label for peak in hits for label in peak["assigned"]}, key=lambda label: int(label[1:]))
    said.append(f"assigned to {', '.join(assigned)}" if assigned else "assigned to no listed compound")
    if len(isotopes) == 1 and signal.get("ppm") is not None and spectrum.get("experiment_id"):
        protons = _integral(store, spectrum["experiment_id"], signal["ppm"])
        if protons is not None:
            said.append(f"the chemist's integral there: {protons:.2f} H")
    near = []
    for peak in spectrum["peaks"]:
        if peak in hits or peak["assigned"]:
            continue
        apart = [abs(peak[key] - signal[key]) / NEARBY.get(isotope, 5.) for key, isotope in zip(("ppm", "ppm2"), isotopes)
                 if peak.get(key) is not None and signal.get(key) is not None]
        if apart and max(apart) <= 1:
            near.append((max(apart), peak["text"]))
    if near:
        said.append("unassigned nearby: " + "; ".join(text for _, text in sorted(near)[:MOST_NEARBY]))
    if data is not None and len(isotopes) == 1 and signal.get("ppm") is not None and spectrum.get("experiment_id"):
        own, partners = _measured_there(store, data, spectrum, float(signal["ppm"]))
        said += (own if not hits else []) + partners   # its own maximum only when the picked list missed it
    return ", ".join(said[:1]) + ": " + "; ".join(said[1:])


def _lc_line(store, data: dict, experiment_id: str, signal: dict) -> str:
    found = store.list("experiment", id=experiment_id) if experiment_id else []
    sample = found[-1].get("sample_id") if found else None
    run = next((item for item in data["lcms"] if item["sample_id"] == sample), data["lcms"][0] if len(data["lcms"]) == 1 else None)
    minutes = float(signal["minutes"])
    words = f"{minutes:.2f} min" + (f", ion m/z {signal['mz']:g}" if signal.get("mz") is not None else "")
    if run and run["peaks"]:
        reach = max(LC_REACH_MIN, abs(float(signal.get("end") or minutes) - float(signal.get("start") or minutes)) / 2)
        apart = [abs(peak["retention_time_min"] - minutes) for peak in run["peaks"]]
        index = min(range(len(apart)), key=apart.__getitem__)
        if apart[index] <= reach:
            return f"LC-MS run, timepoint {run['timepoint']}, the peak the chemist chose at {words}: {run['lines'][index]}"
    where = f", timepoint {run['timepoint']}" if run else ""
    return f"LC-MS run{where}, at {words}: no listed peak there"


def signal_lines(store, data: dict, chosen) -> list[str]:
    """What the app knows of each chosen signal, one line each, labeled Q1, Q2: for an NMR signal its spectrum, the
    picked peaks there with their pattern, couplings and size, the listed compounds they are assigned to, the
    chemist's integral and the unassigned signals nearby; for an LC-MS peak its line of the run (time, UV share,
    ions and the listed compounds an ion fits). ``chosen``: ``[{"experiment_id", "signal"}]``, ``signal`` as the
    viewers select it (``{ppm, ppm2, range?, range2?}`` or ``{minutes, mz, start?, end?}``)."""
    spectra = {spectrum["experiment_id"]: spectrum for spectrum in data["spectra"]}
    lines = []
    for number, item in enumerate(chosen, 1):
        signal, experiment_id = item["signal"], item.get("experiment_id") or ""
        if signal.get("minutes") is not None:
            text = _lc_line(store, data, experiment_id, signal)
        elif experiment_id in spectra:
            text = _nmr_line(store, spectra[experiment_id], signal, data)
        else:
            text = f"{signal_name(store, experiment_id, signal)}, in a spectrum the app does not pick peaks in"
        lines.append(f"Q{number}: {text}")
    return lines


def _signals_reply(asked: bool, lc: bool) -> str:
    structure = STRUCTURE + (LC_FORM if lc else "") + "}"
    start = '{"scheme_differs": "", ' + ('"answer": "...", ' if asked else "")
    form = start + '"signals": [{"signal": "Q1", "likely": "...", "listed": ["C2"], "confirm_by": "...", "structures": [' + structure + "]}]}"
    return ("Reply with JSON and nothing else, in exactly this form:\n" + form + "\n" + (SIGNAL_ANSWER if asked else "")
            + SIGNAL_PHRASES.format(most=MOST_PER_SIGNAL) + PHRASES + (LC_PHRASES if lc else "") + ANSWERS_ONLY + "\n")


def signals_question(store, chosen, asked: str = "", about: str = "") -> tuple[str, dict]:
    """The text of a question about chosen signals (``signal_lines``) with the chemist's own question ``asked``, if
    any, and the packet it was built from. The same text is sent and shown for copying. ``about`` is what the
    question was asked from when it was not a signal (a compound's card, a proposed experiment, the summary), in the
    app's words; with no signal chosen the question is the chemist's alone."""
    chosen = list(chosen)[:MOST_SIGNALS]
    data, asked = packet(store), " ".join((asked or "").split())[:MOST_ASKED]
    lc = any(run.get("peaks") for run in data["lcms"])
    return "\n".join([SIGNALS_ASK + _given(data) + "\n"
                      + _signals_reply(bool(asked), lc)] + _told(data)
                     + (["", "THE SIGNALS ASKED ABOUT"] + signal_lines(store, data, chosen) if chosen else
                        ["", "NO SIGNAL WAS CHOSEN: answer the chemist's question; \"signals\" is []."])
                     + (["", "THE QUESTION IS ABOUT", about.strip()] if about.strip() else [])
                     + (["", "THE CHEMIST ASKS", asked] if asked else [])
                     + [line for shift in typed_shifts(asked) for line in _near_typed(store, data, shift)]), data


def read_signals(text: str, asked=(), listed=(), labels=(), runs=()) -> dict:
    """What a reply to ``signals_question`` holds: what ``read`` gives (every structure checked once, as for a look:
    no wildcard, not listed, not twice, LC-MS claims checked, at most ``MOST``), and ``"answer"`` (to the chemist's
    question, "" when none) and ``"signals"``: one ``{signal, likely, listed: [labels], confirm_by, smiles: [the
    kept structures proposed for it], others: [...]}`` for each label in ``asked``, in that order, empty phrases where
    the reply says nothing of it. ``others`` is every other structure the reply wrote for that signal and why it has
    no Keep there (a proposal named with nothing to keep and no reason): ``{"kind": "listed", "label", "smiles"}``
    (already listed as that compound), ``{"kind": "alternative", "smiles", "name"}`` (beyond the two shown: kept among
    ``alternatives``, with Keep under "Other structures it proposed"), ``{"kind": "refused", "text", "why"}`` (the
    structure could not be used, in words)."""
    from rdkit import rdBase
    found, whole = read(text, listed, labels, runs), _whole(text, "signals")
    kept, by = {item["smiles"] for item in found["structures"]}, {}
    quiet = rdBase.BlockLogs()   # a structure that cannot be read is said in "others", not printed by RDKit
    as_listed = {_canonical(smiles): label for smiles, label in zip(listed, labels)} if labels else {}
    refused = {item["text"]: item["why"] for item in found["rejected"]}
    noted = {note["smiles"]: note["kind"] for note in found.get("notes") or []}

    def other(entry, shown):
        """Why one structure written for a signal has no Keep row under it (None: it has one)."""
        written = str(entry.get("smiles") or "").strip()
        smiles, name = _canonical(written), " ".join(str(entry.get("name") or "").split())[:60]
        if smiles and smiles in shown:
            return None
        if smiles and smiles in kept:
            return {"kind": "alternative", "smiles": smiles, "name": name}
        if smiles and smiles in as_listed:
            return {"kind": "listed", "label": as_listed[smiles], "smiles": smiles, "name": name}
        why = refused.get(written.replace(chr(10), chr(92) + "n").replace(chr(8), chr(92) + "b")[:120]) or ""   # as read() wrote it
        words = (REFUSED_WORDS.get(noted.get(smiles) or "") or REFUSED_WORDS.get(why)
                 or (f"beyond the {MOST} structures one reply may add" if why.startswith("more than") else "")
                 or ("the structure it wrote could not be read" if not smiles else "it was not kept"))
        return {"kind": "refused", "text": name or written[:60], "why": words}
    for item in whole.get("signals") if isinstance(whole.get("signals"), list) else []:
        label = str(item.get("signal") or "").strip() if isinstance(item, dict) else ""
        if label not in asked or label in by:
            continue
        given = item.get("structures") if isinstance(item.get("structures"), list) else []
        proposed = [_canonical(str(entry.get("smiles") or "").strip()) for entry in given if isinstance(entry, dict)]
        named = item.get("listed") if isinstance(item.get("listed"), list) else []
        by[label] = {"likely": _phrase(item.get("likely")), "confirm_by": _phrase(item.get("confirm_by")), "group": _phrase(item.get("group"), 20),
                     "listed": [name for name in named if isinstance(name, str) and (not labels or name in labels)],
                     # the best and at most one more: a longer list of unsure structures does not help the chemist
                     "smiles": list(dict.fromkeys(smiles for smiles in proposed if smiles in kept))[:MOST_PER_SIGNAL],
                     "others": [],
                     # the model's own first structure, even when it is a listed compound written out: its best explanation
                     "best": next((smiles for smiles in proposed if smiles), "")}
        shown, said = set(by[label]["smiles"]), set()
        for entry in given:
            if isinstance(entry, dict):
                why = other(entry, shown)
                if why and (why.get("smiles") or why.get("text")) not in said:
                    said.add(why.get("smiles") or why.get("text"))
                    by[label]["others"].append(why)
    del quiet
    empty = {"likely": "", "confirm_by": "", "listed": [], "smiles": [], "group": "", "best": "", "others": []}
    if by:   # a structure that is under no signal (or beyond a signal's two) is set aside, counted, not shown
        under = {smiles for item in by.values() for smiles in item["smiles"]}
        found = dict(found, structures=[item for item in found["structures"] if item["smiles"] in under],
                     alternatives=[item for item in found["structures"] if item["smiles"] not in under])
    return dict(found, scheme_differs=_phrase(whole.get("scheme_differs")) or found["scheme_differs"], answer=_phrase(whole.get("answer"), 700),
                signals=[dict(by.get(label, empty), signal=label) for label in asked])


def ask_signals(controller, chosen, asked: str = "", key=None, time_limit=TIME_LIMIT_S, client=None,
                built=None) -> Consultation:
    """Start a question about chosen signals; returns at once. The outcome (``Consultation.result``) holds
    ``read_signals``'s ``signals`` and ``answer`` besides the structures; keep it with ``keep_signals``. ``built``:
    what ``signals_question`` already returned for these signals, so that the packet is not built twice."""
    chosen = list(chosen)[:MOST_SIGNALS]
    text, data = built or signals_question(controller.store, chosen, asked)
    return Consultation(text, key, [item["smiles"] for item in data["listed"]], time_limit, client,
                        labels={item["label"]: item["id"] for item in data["listed"]}, runs=data["lcms"],
                        signals=[f"Q{number}" for number in range(1, len(chosen) + 1)])


def pasted_signals(text: str, chosen, listed=(), labels=None, runs=()) -> dict:
    """The outcome of a pasted reply to ``signals_question``, in the form ``Consultation.result`` gives."""
    asked = [f"Q{number}" for number in range(1, len(list(chosen)[:MOST_SIGNALS]) + 1)]
    found = read_signals(text, asked, listed, list(labels or {}), runs)
    said_none = bool(re.search(r'"structures"\s*:\s*\[\s*\]', text or ""))
    return dict(found, status="answered", message=summary(found, said_none), text=text, seconds=None, first_seconds=None, look=1,
                labels=dict(labels or {}), input_tokens=None, output_tokens=None, request_id=None, model=None)


def keep_signals(controller, outcome: dict, asked_text: str, chosen, typed: str = "", listed=(), route: str = "") -> str:
    """Keep a question about signals and its answer with the experiment (kind ``SIGNALS_KIND``) the moment the reply
    is read; returns the record's id. It holds the question as sent, the chemist's own words, the signals chosen
    (each with its label, experiment and place), the listed compounds' labels as the question gave them
    (``listed``: ``[{label, id}]``, so that a reopened answer names them), the reply, what was read from it (and
    the check's refusals), the route ("key" or "paste"), the comparison's inputs then (``question_basis``: the
    answer is stale once they change) and the call's cost; never the key. Nothing is listed: the chemist keeps
    structures one by one (``keep_signal_structure``)."""
    from .models import new_id, timestamp

    chosen = list(chosen)[:MOST_SIGNALS]
    record = {"id": new_id(), "created_at": timestamp(), "kind": "signal question", "question": asked_text,
              "listed": [{"label": item["label"], "id": item["id"]} for item in listed],
              "route": route or ("key" if outcome.get("model") else "paste"), "basis": question_basis(controller.store),
              "asked": " ".join((typed or "").split())[:MOST_ASKED], "reply": outcome.get("text") or "",
              "chosen": [{"label": f"Q{number}", "experiment_id": item.get("experiment_id") or "", "signal": dict(item["signal"])}
                         for number, item in enumerate(chosen, 1)],
              "cost": _record_cost(outcome, asked_text, "signal question"), "by_candidate": {},
              **{key: outcome.get(key) for key in ("signals", "answer", "structures", "alternatives", "rejected", "notes", "lc_dropped", "scheme_differs",
                                                   "status", "message", "model", "seconds", "first_seconds", "input_tokens",
                                                   "output_tokens", "request_id")}}
    with controller.lock, controller.store.transaction():
        controller.store.put(SIGNALS_KIND, record)
    return record["id"]


def question_basis(store) -> str:
    """What a kept question's answer rests on: the key of the comparison's inputs (the spectra and the listed
    structures, ``capture_screen_inputs``), so that it is marked stale, not deleted, once either changes. "" when the
    inputs cannot be read."""
    from .screening_workflow import screen_key
    try:
        return str(screen_key(store))
    except Exception:   # an experiment the comparison cannot read yet: no basis, never stale
        return ""


def questions_asked(store, basis=None) -> list[dict]:
    """The questions about signals kept with the experiment, newest first: ``{id, created_at, line, stale, route,
    chosen}``; ``line`` the signals and the chemist's words ("1H 3.970 ppm, 1H 2.450 ppm: what are these?");
    ``stale`` True when the spectra or the listed structures changed since it was answered. ``basis``:
    ``question_basis`` when the caller has it (it reads every comparison input: 1.7 s on a chemist's crude)."""
    records = sorted(reversed(store.list(SIGNALS_KIND)), key=lambda record: record.get("created_at") or "", reverse=True)
    if basis is None:
        basis = question_basis(store) if records else ""
    found = []
    for record in records:
        names = ", ".join(signal_name(store, item.get("experiment_id") or "", item["signal"]) for item in record.get("chosen") or [])
        found.append({"id": record["id"], "created_at": record.get("created_at") or "", "route": record.get("route") or "",
                      "line": names + (f": {record['asked']}" if record.get("asked") else ""),
                      "stale": bool(record.get("basis")) and record["basis"] != basis, "chosen": list(record.get("chosen") or [])})
    return found


def asked_marks(store, experiment_id: str, basis=None) -> list[dict]:
    """The NMR signals of this spectrum a kept question asked about, for a mark on the peak: ``{peak, record_id,
    text, stale}``; ``peak`` the signal as the viewer chose it (``{ppm, ppm2?, range?, range2?}``)."""
    return [{"peak": dict(item["signal"]), "record_id": asked["id"], "text": asked["line"], "stale": asked["stale"]}
            for asked in questions_asked(store, basis) for item in asked["chosen"]
            if item.get("experiment_id") == experiment_id and item["signal"].get("ppm") is not None]


def asked_peaks(store, experiment_id: str, basis=None) -> list[dict]:
    """The LC-MS peaks of this run a kept question asked about, for a mark on the peak's row: ``{minutes, record_id,
    text, stale}`` (LC peaks can be asked about too; the answer reopened from where it was asked)."""
    return [{"minutes": float(item["signal"]["minutes"]), "record_id": asked["id"], "text": asked["line"], "stale": asked["stale"]}
            for asked in questions_asked(store, basis) for item in asked["chosen"]
            if item.get("experiment_id") == experiment_id and item["signal"].get("minutes") is not None]


def asked_lines(store, names: dict) -> list[str]:
    """The questions about signals and their answers for the full report, newest first, the model's words: the
    question line with its date, the answer to the chemist's words, and what each signal likely is with the
    structures proposed for it. ``names``: candidate id -> name, for the listed compounds the reply named."""
    lines = []
    for asked in questions_asked(store):
        record = store.list(SIGNALS_KIND, id=asked["id"])[-1]
        labels = {item["label"]: names.get(item["id"], item["label"]) for item in record.get("listed") or []}
        smiles_names = {item["smiles"]: item.get("name") or item["smiles"] for item in record.get("structures") or []}
        lines.append(f"{asked['line']} (asked {asked['created_at'][:10]}"
                     + (", by copy and paste" if asked["route"] == "paste" else "")
                     + ("; the spectra or structures have changed since" if asked["stale"] else "") + ")")
        if record.get("answer"):
            lines.append(f"  Answer: {record['answer']}")
        for item in record.get("signals") or []:
            said = "; ".join(filter(None, [item.get("likely"), ", ".join(labels.get(label, label) for label in item.get("listed") or []),
                                           ", ".join(smiles_names.get(smiles, smiles) for smiles in item.get("smiles") or [])]))
            if said:
                lines.append(f"  {item['signal']}: {said}")
    return lines


def keep_signal_structure(session, record_id: str, smiles: str) -> str:
    """The chemist keeps one structure a question about signals proposed: it is listed as "suggested by the
    consultation", kept (``Session.keep_structure``), and what the reply said of it is shown with it like any
    consultation's (``said``). Returns its candidate id."""
    store = session.store
    record = store.list(SIGNALS_KIND, id=record_id)[-1]
    item = next(entry for entry in [*(record.get("structures") or []), *(record.get("alternatives") or [])] if entry["smiles"] == smiles)
    kept = session.keep_structure(session.add_structure(smiles, item["name"], origin=ORIGIN, note=item["explains"]))
    with session.controller.lock, store.transaction():
        record = store.list(SIGNALS_KIND, id=record_id)[-1]
        store.put(SIGNALS_KIND, dict(record, by_candidate=dict(record.get("by_candidate") or {},
                                                                **{kept: dict(item, new_elements=new_elements(store, smiles))})))
    return kept


def bank_signal_structures(session, record_id: str) -> dict:
    """What a reply references is added to the structure
    bank. Every structure a question about signals proposed (those shown under its signals and those set aside) is
    listed in the bank as "suggested by the consultation", not kept: Keep or Dismiss there, as for a Quick analysis's
    suggestions. One the app cannot take is left out. The record keeps ``banked`` ({SMILES: candidate id}) and what the
    reply said of each, and its basis is taken again, so that its own additions do not mark the answer stale.
    Returns ``banked``."""
    store = session.store
    record = store.list(SIGNALS_KIND, id=record_id)[-1]
    proposed = list({item["smiles"]: item for item in [*(record.get("structures") or []), *(record.get("alternatives") or [])]}.values())
    ids = session.add_structures([{"text": item["smiles"], "name": item["name"], "origin": ORIGIN, "note": item.get("explains") or ""}
                                  for item in proposed])
    banked = {item["smiles"]: identifier for item, identifier in zip(proposed, ids) if identifier}
    by_candidate = {identifier: dict(item, new_elements=new_elements(store, item["smiles"]))
                    for item, identifier in zip(proposed, ids) if identifier}
    with session.controller.lock, store.transaction():
        record = store.list(SIGNALS_KIND, id=record_id)[-1]
        store.put(SIGNALS_KIND, dict(record, banked=banked, basis=question_basis(store),
                                     by_candidate=dict(by_candidate, **(record.get("by_candidate") or {}))))
    return banked


# ---- the focused look: every distinctive signal explained ----------------------------------------------------------
# The prompt is specific to peaks and masses, because the model caught a compound when asked about its peak in the app,
# and it should try to explain each distinctive peak. The second look asks about every distinctive
# signal the comparison leaves unexplained, as "Ask about these signals" does, most distinctive first, in batches.
MOST_FOCUSED = 30        # signals the one focused question asks about, the most distinctive across all spectra
                         # (all the key peaks of the reaction's spectra are considered together);
                         # real cases held 10 to 20
LARGE_J_HZ = 10.         # a coupling this large (trans alkene, geminal) marks a multiplet as more distinctive
FOCUSED_PHRASES = """\
- signals: one entry for each signal asked about, in the order given.
- signal: its label, such as Q1.
- group: a label such as G1, the same for every signal you judge to come from one compound; a signal that belongs with \
no other has a group of its own.
- likely: the group's best explanation as one short phrase: the fragment or chemical environment, or "solvent", "known \
impurity", "artifact" or "cannot tell" followed by a few words saying which.
- listed: the labels of the listed compounds that are the best explanation; an empty list when none is.
- confirm_by (of a signal): what shows what it is, as one short phrase: what a measured spectrum already shows (its \
label and the peak or cross-peak), or else the one measurement not yet made that would.
- structures: the best explanation first, as a compound not listed yet, then a second only when these data cannot \
decide between the two; an empty list when a listed compound or an artifact explains it or nothing can be told. \
A solvent, known impurity or contaminant you name for a signal and that is not listed is given as a structure too, \
with where it comes from in forms_by (for example "comes from the wash solvent"). Every signal of one group has the same structures. Each field of a structure as follows.
"""


def _signal_order(entry) -> tuple:
    """How distinctive an unexplained signal is, most first: an ion with a chlorine or bromine pattern, a set of 1H
    multiplets that couple to each other or a multiplet with a large coupling, a 19F or 31P signal, another ion, another
    resolved multiplet, a 13C signal; then the larger first."""
    rank = {"ion-halogen": 0, "1H-set": 1, "19F": 2, "31P": 2, "ion": 3, "1H": 4, "1H-other": 5, "13C": 6}[entry["kind"]]
    return rank, -entry.get("size", 0.)


SOLE_OWNER_PPM = .15     # a listed compound's predicted 1H this far past a multiplet's range is at it (the comparison's
                         # 1H tolerance); on six real reactions 0.3 ppm already gave 2 to 9 owners per item


def _credited_mass(component: dict, credits: list[dict], labels: dict, run: dict) -> str:
    """The label of a listed compound an earlier reply gave this LC-MS component to (``credit``), "" for none: the
    component at the credited time and m/z."""
    for item in credits:
        signal = item["place"].get("signal") or {}
        if signal.get("minutes") is None or item["candidate_id"] not in labels:
            continue
        ions = [ion.get("mz") for ion in component.get("mass_from") or []]
        if (abs(component["retention_time_min"] - signal["minutes"]) <= .02
                and (signal.get("mz") is None or any(abs(mz - signal["mz"]) <= run["tolerance_da"] for mz in ions if mz is not None))):
            return labels[item["candidate_id"]]
    return ""


def _place_words(store, place: dict) -> str:
    """A credited signal in a few words: "1H 2.581 ppm (2.47 to 2.69)" or "LC-MS 4.72 min, m/z 373.2"."""
    words = signal_name(store, place.get("experiment_id") or "", place["signal"])
    return words + (f" ({place['range'][0]:.2f} to {place['range'][1]:.2f})" if place.get("range") else "")


def _sole_owners(store, data: dict) -> tuple[dict, list]:
    """``data`` without the singlets and broad multiplets only one listed compound is predicted at (within
    ``SOLE_OWNER_PPM`` of the multiplet's range), and those as ``[(spectrum, item, label)]``. Only a compound the
    comparison calls Found or Tentative owns one; two or more predicted there leave the multiplet open: on six real reactions
    the largest "open" items were a listed salt's or solvent's (tetrabutylammonium, ethyl acetate, one
    compound each), while the two that led to new compounds had four or five listed compounds predicted near them. A
    resolved multiplet stays open whoever is predicted near: nearness says nothing of its pattern (the example's
    2.168 dd, J 13.8 Hz, would have gone to ethyl acetate for its CH3 singlet predicted at 2.0)."""
    unexplained = data.get("unexplained") or {}
    if not unexplained.get("compared"):
        return data, []
    # only a compound the comparison calls Found or Tentative owns a signal: a lone look-alike (Cannot tell apart) leaves it
    # open, as the open list's own rule does (a ring-nitration isomer took an unknown's triplet)
    labels = {item["id"]: item["label"] for item in data["listed"] if item["word"] in (_word("found"), _word("tentative"))}
    predicted = {}
    for identifier in labels:
        done = [row for row in store.list("prediction", candidate_id=identifier) if row.get("status") == "completed"]
        if done:
            predicted[identifier] = [row["shift_ppm"] for row in done[-1]["bundle"].get("resonances", {}).get("1H", [])]
    owned, spectra = [], []
    for spectrum in unexplained.get("spectra", []):
        if spectrum["kind"] != "1H":
            spectra.append(spectrum)
            continue
        kept = []
        for item in spectrum["items"]:
            if item["category"] not in ("s", "m"):   # distinctive evidence: asked, whoever is predicted near
                kept.append(item)
                continue
            low, high = sorted(item.get("range") or (item["ppm"], item["ppm"]))
            near = [identifier for identifier, shifts in predicted.items()
                    if any(low - SOLE_OWNER_PPM <= shift <= high + SOLE_OWNER_PPM for shift in shifts)]
            if len(near) == 1:
                owned.append((spectrum, item, labels[near[0]]))
            else:
                kept.append(item)
        spectra.append(dict(spectrum, items=kept))
    return dict(data, unexplained=dict(unexplained, spectra=spectra)), owned


def distinctive(data: dict) -> list[dict]:
    """The distinctive signals the comparison leaves unexplained, most distinctive first (``_signal_order``):
    ``[{"kind", "text", "experiment_id", "signal", "size"}]``, ``signal`` as ``signal_lines`` takes it. 1H multiplets
    that share a coupling are one signal (a coupled set); singlets and broad multiplets are not distinctive. [] before
    the comparison: then nothing is known to be unexplained. A singlet or broad multiplet is given too, as "1H-other",
    after the resolved ones: a NMe or ArCH3 singlet, a lactol's CH2 or a para-aryl multiplet is often what names a
    by-product (compounds at 0.03 to 0.06 per standard were never asked about without them)."""
    unexplained = data.get("unexplained") or {}
    if not unexplained.get("compared"):
        return []
    found = []
    for spectrum in unexplained.get("spectra", []):
        if spectrum["kind"] == "1H":
            resolved = [item for item in spectrum["items"] if item["category"] not in ("s", "m")]
            groups = []
            for item in resolved:   # a coupled set: the multiplets that share a coupling, directly or through another
                joined = [group for group in groups if any(item["ppm"] in other.get("sharing", []) or other["ppm"] in item.get("sharing", [])
                                                           for other in group)]
                groups = [group for group in groups if group not in joined] + [sum(joined, []) + [item]]
            for group in groups:
                group.sort(key=lambda item: -item["ppm"])
                coupled = len(group) > 1 or any(j >= LARGE_J_HZ for item in group for j in item["couplings"])
                found.append({"kind": "1H-set" if coupled else "1H", "size": sum(item["size"] for item in group),
                              "experiment_id": spectrum["experiment_id"],
                              "range": [min(item["range"][0] for item in group), max(item["range"][1] for item in group)],
                              "members": [{"ppm": item["ppm"], "range": list(item["range"])} for item in group],
                              "carbons": [carbon for item in group for carbon in item.get("carbons") or []],
                              "signal": {"ppm": group[0]["ppm"], "ppm2": None},   # no range: that reads as the chemist's selection
                              "text": (f"1H multiplet{'s' if len(group) > 1 else ''} of {spectrum['label']} ({spectrum['unit']}): "
                                       + "; ".join(item["text"] for item in group))})
            for item in spectrum["items"]:
                if item["category"] in ("s", "m"):   # given in full in the list ahead of the signals
                    found.append({"kind": "1H-other", "size": item["size"], "experiment_id": spectrum["experiment_id"],
                                  "range": list(item["range"]),
                                  "signal": {"ppm": item["ppm"], "ppm2": None}, "carbons": list(item.get("carbons") or []),
                                  "text": f"1H multiplet of {spectrum['label']}: {item['text'].split(':')[0]}{IN_THE_LIST}"})
        else:
            for item in spectrum["items"]:
                found.append({"kind": spectrum["kind"], "size": item.get("size", 0.), "experiment_id": spectrum["experiment_id"],
                              "signal": {"ppm": item["ppm"], "ppm2": None},
                              "text": f"{spectrum['kind']} signal of {spectrum['label']}: {item['text']}"})
    elements = data.get("elements") or ["C", "H", "N", "O"]
    for run in data["lcms"]:
        for ion in run.get("unexplained") or []:
            found.append({"kind": "ion-halogen" if ion.get("halogens") else "ion", "size": ion["height"], "experiment_id": "",
                          "signal": {"minutes": ion["retention_time_min"], "mz": ion["mz"]},
                          "text": f"LC-MS ion of timepoint {run['timepoint']}: {_ion_line(ion, elements, run['tolerance_da'])}"})
    return sorted(found, key=_signal_order)


IN_THE_LIST = ", in the list above"   # a singlet or broad multiplet's Q line points to the list that leads the question
MOST_IONS_SHARE = .5     # LC-MS components take at most this share of the one look's places: on the screen's vials
                         # 20 of 23 went to them and no 1H singlet was asked
MOST_LONE_13C = 6        # lone 13C peaks asked about, only where no asked 1H multiplet carries the carbon: 28 of 30
                         # places went to aromatic CH peaks whose protons were not asked
CARRIED_13C = .5         # ppm: a 13C peak this near a carbon an asked multiplet's HSQC gives is carried by it


def _pick(signals: list[dict]) -> list[dict]:
    """The one look's ``MOST_FOCUSED`` places, in ``_signal_order``: every 1H, 19F and 31P signal first (resolved, then
    singlets and broad multiplets, the larger first), LC-MS components up to ``MOST_IONS_SHARE`` of the places
    (halogen patterns first), and lone 13C peaks only when no asked 1H multiplet carries the carbon (its HSQC
    carbons), at most ``MOST_LONE_13C``; places left over go to more components, then more 13C peaks."""
    nmr = [entry for entry in signals if entry["kind"] in ("1H-set", "1H", "19F", "31P", "1H-other")]
    ions = [entry for entry in signals if entry["kind"] in ("ion-halogen", "ion")]
    carbons = [entry for entry in signals if entry["kind"] == "13C"]
    ion_places = min(len(ions), int(MOST_FOCUSED * MOST_IONS_SHARE))
    chosen = nmr[:MOST_FOCUSED - ion_places - min(len(carbons), MOST_LONE_13C)]
    carried = {carbon for entry in chosen for carbon in entry.get("carbons") or []}
    lone = [entry for entry in carbons if not any(abs(entry["signal"]["ppm"] - carbon) <= CARRIED_13C for carbon in carried)]
    chosen += ions[:ion_places] + lone[:MOST_LONE_13C]
    for rest in (nmr, ions, lone, carbons):   # places left over
        chosen += [entry for entry in rest if entry not in chosen][:MOST_FOCUSED - len(chosen)]
    return sorted(chosen, key=_signal_order)


def _focused_lines(store, data: dict, signals: list[dict], first: int = 1) -> list[str]:
    """One line per signal, labeled Q<first>, Q<first + 1>...: what the app reads in it, then (for an NMR signal)
    what ``signal_lines`` says of the place (picked peaks, assignment, the chemist's integral, unassigned nearby)."""
    spectra = {spectrum["experiment_id"]: spectrum for spectrum in data["spectra"]}
    lines = []
    for number, entry in enumerate(signals, first):
        spectrum = spectra.get(entry["experiment_id"])
        place = (f"; in the spectrum: {_nmr_line(store, spectrum, entry['signal'])}"
                 if spectrum and entry["kind"] not in ("1H-set", "1H-other") else "")
        lines.append(f"Q{number}: {entry['text']}{place}")
    return lines


def focused_batches(store, data: dict | None = None) -> list[tuple[str, list[str]]]:
    """The one look's call: ``[(question text, [its signal labels])]``; [] when no distinctive signal is open."""
    text, _, signals = digest_parts(store, data)
    return [(text, [f"Q{number}" for number in range(1, len(signals) + 1)])] if signals else []


class Focused:
    """The focused look on its way: one ``Consultation`` per batch, all sent at once, read as one outcome with the
    signals of every batch in order (each ``{signal, likely, listed, confirm_by, smiles, text}``, ``text`` being what
    the question said of it), the structures of all replies (one given in two batches once), the first findings,
    experiments and scheme_differs given, and each call under ``calls`` for the cost record. ``question`` is all the
    texts sent, ``look`` 2; ``ready``, ``cancel`` and ``result`` are those of ``Consultation``."""

    def __init__(self, store, data, key, time_limit=SECOND_LIMIT_S, client=None, parts=None):
        listed = [item["smiles"] for item in data["listed"]]
        labels = {item["label"]: item["id"] for item in data["listed"]}
        text, signals = parts or digest_parts(store)[::2]
        self.batches = [(text, [f"Q{number}" for number in range(1, len(signals) + 1)])] if signals else []
        self.said = {f"Q{number}": entry["text"] for number, entry in enumerate(signals, 1)}
        self.where = places(signals)
        self.question, self.look, self._outcome = "\n\n".join(text for text, _ in self.batches), 2, None
        self.parts = [Consultation(text, key, listed, time_limit, client, look=2, labels=labels, runs=data["lcms"], signals=asked)
                      for text, asked in self.batches]

    def cancel(self):
        for part in self.parts:
            part.cancel()

    def ready(self) -> bool:
        return all(part.ready() for part in self.parts)

    def result(self, cancelled=lambda: False) -> dict:
        if self._outcome is None:
            outcomes = [part.result(cancelled) for part in self.parts]
            self._outcome = combine(outcomes, self.said, self.where)
        return self._outcome


def places(signals: list[dict]) -> dict:
    """Where each signal the one look asked is, by its label: ``{"Q1": {kind, experiment_id, signal, range?, members?}}``
    (``range`` of a 1H multiplet; ``members`` the multiplets of a coupled set, each ``{ppm, range}``), so that what the
    reply says of it can be kept (``credit``)."""
    return {f"Q{number}": {key: entry[key] for key in ("kind", "experiment_id", "sample_id", "signal", "range", "members") if key in entry}
            for number, entry in enumerate(signals, 1)}


def combine(outcomes: list[dict], said: dict, where: dict | None = None) -> dict:
    """One outcome of the focused look's calls (or of the replies pasted for them): see ``Focused``. It is answered
    when one call was; otherwise it is the first call's outcome, which says why."""
    answered = [outcome for outcome in outcomes if outcome["status"] in ("answered", "cut off")]
    calls = [{key: outcome.get(key) for key in ("status", "model", "input_tokens", "output_tokens", "request_id", "seconds")}
             for outcome in outcomes]
    if not answered:
        return dict(outcomes[0], calls=calls)
    structures, seen = [], set()
    for outcome in answered:
        for item in outcome["structures"]:
            if item["smiles"] not in seen:
                seen.add(item["smiles"])
                structures.append(item)
    signals = [dict(item, text=said.get(item["signal"], "")) for outcome in outcomes for item in outcome.get("signals") or []]
    # consolidation: only a structure that is some signal's best explanation (its first) is listed; the alternatives are
    # counted: a signal given to many unsure structures does not help the chemist
    best = {item["best"] for item in signals if item.get("best")}   # a listed compound may be a signal's best: nothing new then
    alternatives = [item for item in structures if best and item["smiles"] not in best]
    structures = [item for item in structures if not best or item["smiles"] in best]
    first = lambda key: next((outcome[key] for outcome in answered if outcome.get(key)), "" if key != "experiments" else [])  # noqa: E731
    counted = [outcome for outcome in outcomes if outcome.get("input_tokens") is not None]
    found = {"structures": structures, "rejected": sum((outcome["rejected"] for outcome in answered), []),
             "lc_dropped": sum((outcome.get("lc_dropped") or [] for outcome in answered), []),
             "notes": list({note["name"]: note for outcome in answered for note in outcome.get("notes") or []}.values()),
             "scheme_differs": first("scheme_differs"), "findings": first("findings"), "experiments": first("experiments"),
             "judged": next((outcome["judged"] for outcome in answered if outcome.get("judged")), []),
             "alternatives": alternatives, "places": dict(where or {})}
    seconds = max((outcome["seconds"] or 0. for outcome in answered), default=None) if answered[0]["seconds"] is not None else None
    explained = sum(bool(item.get("likely") or item.get("smiles") or item.get("listed")) for item in signals)
    start = ((f"The LLM looked at {len(signals)} signal{'' if len(signals) == 1 else 's'} in {len(outcomes)} "
              f"call{'' if len(outcomes) == 1 else 's'}" + (f" ({len(answered)} answered)" if len(answered) < len(outcomes) else "")
              + (f" in {seconds:.0f} s." if seconds is not None else ".")) if any(_sent(outcome) for outcome in outcomes)
             else f"The repl{'y explains' if len(outcomes) == 1 else 'ies explain'} {explained} signal{'' if explained == 1 else 's'}."
             if explained else "")
    return dict(answered[0], **found, signals=signals, status="answered", calls=calls, look=2, seconds=seconds,
                text="\n\n".join(outcome["text"] for outcome in answered),
                input_tokens=sum(outcome["input_tokens"] for outcome in counted) if counted else None,
                output_tokens=sum(outcome["output_tokens"] or 0 for outcome in counted) if counted else None,
                message=f"{start} {summary(found)}".strip())


def pasted_focused(text: str, batches, said: dict, listed=(), labels=None, runs=(), where=None) -> dict:
    """The outcome of the replies pasted for the focused look's questions (``focused_batches``), in the form
    ``Focused.result`` gives: each reply in the text is read with the labels of all the questions, and the replies
    are combined (``combine``)."""
    asked = [label for _, part in batches for label in part]
    replies = [value for value in _values(text) if isinstance(value, dict) and "signals" in value]
    if not replies and _whole(text, "structures"):   # a reply in the broad look's form is read as such
        return dict(pasted(text, listed, labels, 2, runs), signals=[])
    outcomes = []
    for reply in replies or [{}]:
        found = read_signals(json.dumps(reply), asked, listed, list(labels or {}), runs)
        found["signals"] = [item for item in found["signals"] if item["likely"] or item["smiles"] or item["listed"]]
        outcomes.append(dict(found, status="answered", text=json.dumps(reply), seconds=None, first_seconds=None, look=2,
                             labels=dict(labels or {}), input_tokens=None, output_tokens=None, request_id=None, model=None))
    combined = combine(outcomes, said, where)
    named = {item["signal"] for item in combined["signals"]}
    combined["signals"] += [{"signal": label, "likely": "", "listed": [], "confirm_by": "", "smiles": [], "text": said.get(label, "")}
                            for label in asked if label not in named]   # a question whose reply was not pasted
    combined["signals"].sort(key=lambda item: int(item["signal"][1:]))
    return combined


RANK = {"found": 3, "tentative": 2, "apart": 1}   # a state lower than another, for ``guard`` (by its word: ``_rank``)


def _word(state: str) -> str:
    """The comparison's word for a state, from the one table (``result_text.WORDS``): a word is renamed there alone."""
    from .result_text import WORDS
    return WORDS[state]


def _rank(word: str) -> int:
    from .result_text import WORDS
    return RANK.get(next((state for state, said in WORDS.items() if said == word), ""), 0)


def _experiments() -> str:
    return EXPERIMENTS.format(most=MOST_EXPERIMENTS, apart=_word("apart"), tentative=_word("tentative"))


def _rows(store) -> dict:
    from . import assignments
    return {row["candidate_id"]: row for row in (assignments.current_screen(store) or {}).get("results", [])}


def _states(store) -> dict:
    """{candidate id: the comparison's state} (a key of ``result_text.WORDS``) as the current comparison gives them.
    A rule asks the state, never the word: two states may share a word."""
    from . import assignments, result_text
    screen = assignments.current_screen(store) or {}
    return {row["candidate_id"]: result_text.result(row, None, screen.get("fragments"))[0] for row in screen.get("results", [])}


def _words(store) -> dict:
    """{candidate id: the comparison's word} as the current comparison gives them."""
    from . import result_text
    return {key: result_text.WORDS.get(state, "") for key, state in _states(store).items()}


def _own_signal(row) -> bool:
    """Whether a proposal may stay in the comparison beside a compound it lowered: the comparison finds it by signals
    of its own ("found"), or could not judge it by signals at all (no distinct-evidence row: a sample of 1H and 19F
    only, compared by the share of a whole-spectrum fit). Whether a proposal has a signal of its own cannot be told
    there, so nothing is taken out: counted as "no signal of its own", such a row had the guard take out a compound
    that was present."""
    distinct = (row or {}).get("distinct") or {}
    return not distinct.get("status") or distinct.get("status") == "found"


def guard(store) -> list[dict]:
    """After the comparison that follows a consultation: take out of it each proposal that lowered the word of a
    compound Found or Tentative without it, when the proposal has no NMR signal of its own (the comparison does not
    find it by its own signals). ``[{"id", "name", "of", "of_name"}]`` of those taken out, [] when none; the caller
    compares again so that the compound keeps its word. Each is kept as a candidate left out of the comparison
    (``included`` False) marked ``alternative_of`` that compound: an alternative that shares its signals, shown with
    whatever is its own (its LC-MS peaks, its mass). The same between two proposals: one the comparison can tell by
    no signal of its own ("indistinguishable") that shares the signals of another proposal it finds by a signal of
    its own is that one's alternative (on a real crude a triflyl enamine, carried by its mass alone, held an enaminone
    at Tentative). A proposal with an NMR signal of its own stays, whatever it shares besides. Each consultation is
    guarded once."""
    records = [record for record in store.list("consultation") if "before" in record and record.get("candidate_ids")
               and not record.get("guarded")]
    if not records or not _rows(store):
        return []
    record, rows, words = records[-1], _rows(store), _words(store)
    added, moved = set(record.get("candidate_ids") or []), []
    for identifier, before in record["before"].items():
        if _rank(words.get(identifier, "")) >= _rank(before):
            continue
        row = rows.get(identifier) or {}
        partners = (row.get("distinct") or {}).get("shares_with") or (row.get("mixture_fit") or {}).get("trades_with") or []
        for other in partners:
            own = _own_signal(rows.get(other))
            if other in added and not own and other not in {entry["id"] for entry in moved}:
                seen = (row.get("distinct") or {}).get("seen") or []   # the compound's signals, which the proposal shares
                moved.append({"id": other, "of": identifier, "shares": [
                    f"{entry['kind']} " + "/".join(f"{value:.2f}" for value in entry.get("position") or []) for entry in seen]})
    for identifier in sorted(added):   # between proposals: one with no signal of its own beside one with a signal of its own
        distinct = (rows.get(identifier) or {}).get("distinct") or {}
        if distinct.get("status") != "indistinguishable" or identifier in {entry["id"] for entry in moved}:
            continue
        for other in distinct.get("shares_with") or []:
            theirs = (rows.get(other) or {}).get("distinct") or {}
            if other in added and other != identifier and theirs.get("status") in ("found", "unclear") and theirs.get("seen"):
                moved.append({"id": identifier, "of": other, "shares": [
                    f"{entry['kind']} " + "/".join(f"{value:.2f}" for value in entry.get("position") or []) for entry in theirs["seen"]]})
                break
    # A proposal the reply itself judged present stays: Claude's word leads for what it judged, and on a real crude the
    # rule took out an N-propyl amide the reply called Found (traced through COSY and HMBC) as the "alternative" of a
    # compound the same reply called Not found.
    stands = lambda line: line is not None and line["word"] in ("Found", "Likely")   # noqa: E731
    moved = [entry for entry in moved if not stands(judged_line(store, entry["id"]))]
    if not moved:
        store.put("consultation", dict(record, guarded=True, alternatives=[]))
        return []
    with store.transaction():
        for entry in moved:
            candidate = store.get("candidate", entry["id"])
            entry.update(name=candidate.get("name") or candidate.get("smiles") or "", of_name=(store.get("candidate", entry["of"]).get("name") or ""))
            store.put("candidate", dict(candidate, included=False, alternative_of=entry["of"], shares=entry["shares"]))
        store.put("consultation", dict(record, guarded=True, alternatives=moved))
    return moved


def request_lines(store) -> list[str]:
    """What the model asked for while it answered and what the app gave it (the tool look, by key or by copy and
    paste), one line each, from the latest consultation that asked: "Asked: zoom_1h {...} -> S1 1H, 2.100 to 2.250 ppm:
    3 picked peaks". The chemist sees what the system used."""
    records = [record for record in store.list("consultation") if record.get("requests")]
    if not records:
        return []
    lines = []
    for item in records[-1]["requests"]:
        given = ", ".join(f"{key} {value}" for key, value in (item.get("input") or {}).items())
        answer = " ".join(str(item.get("answer") or "").split())[:200]
        lines.append(f"Asked: {item.get('name')} ({given}) -> " + (f"could not be answered: {answer}" if item.get("error") else answer))
    return lines


def alternatives(store) -> dict:
    """{listed compound id: [alternatives that share its signals]}: the proposals ``guard`` took out of the comparison.
    Each ``{"id" (its candidate, left out of the comparison: no card and no word of its own), "name", "smiles",
    "shares": [the compound's signals it shares, as "1H 2.55" or "HSQC 3.25/51.0"], "own": {"lcms": its LC-MS peaks as
    the reply gave them and the run bore out, "" when none, "mass": its monoisotopic mass}, "from": "consultation"}``."""
    from rdkit import Chem
    from .reaction_candidates import component_mass

    said, found = {}, {}
    for record in store.list("consultation"):
        said.update(record.get("by_candidate") or {})
    for candidate in store.list("candidate"):
        if not candidate.get("alternative_of") or candidate.get("included", True):
            continue
        peaks = (said.get(candidate["id"]) or {}).get("lc_peaks") or []
        mol = Chem.MolFromSmiles(candidate.get("smiles") or "")
        found.setdefault(candidate["alternative_of"], []).append({
            "id": candidate["id"], "name": candidate.get("name") or "", "smiles": candidate.get("smiles") or "",
            "shares": list(candidate.get("shares") or []), "from": "consultation",
            "own": {"lcms": "; ".join(f"m/z {peak['mz']:.1f} {peak.get('adduct', '')} at {peak['retention_time_min']:.2f} min".replace("  ", " ")
                                      for peak in peaks), "mass": round(component_mass(candidate.get("smiles")), 4) if mol is not None else None}})
    return found


def explained_lines(store, names: dict) -> list[str]:
    """``explained_signals`` as one line each, for a panel or the report: "1H multiplet of S1 ...: 5.748 (d, J = 12.4;
    0.29 H) → the trans CH=CH of ...; listed: Benzaldehyde; proposed and listed: Enaminone". ``names``: candidate id ->
    name. One line per signal the reply spoke of (an explanation, a listed compound or a structure); the signals it
    said nothing of are counted in one last line, so the chemist sees that none was skipped without a line each (the
    one look asks every singlet and broad multiplet too: nine lines of "no explanation" buried the answer)."""
    lines, silent = [], 0
    for item in explained_signals(store):
        if not (item["likely"] or item["listed"] or item["smiles"]):
            silent += 1
            continue
        said = item["likely"] or "no explanation in the reply"
        listed = [names.get(identifier, identifier) for identifier in item["listed"]]
        kept = [names.get(identifier, identifier) for identifier in item["kept"]]
        lines.append(f"{item['text']} → {said}" + (f"; listed: {', '.join(listed)}" if listed else "")
                     + (f"; proposed and listed: {', '.join(kept)}" if kept else "")
                     + (f"; {len(item['smiles']) - len(kept)} more proposed, not listed" if len(item["smiles"]) > len(kept) else ""))
    if silent:
        lines.append(f"{silent} {'more signal' if lines else 'signal'}{'' if silent == 1 else 's'} asked about: the reply said "
                     f"nothing of {'it' if silent == 1 else 'them'}.")
    return lines


def explained_signals(store) -> list[dict]:
    """What the latest focused look said of each distinctive signal, in order: ``[{signal, text, likely, listed:
    [candidate ids], confirm_by, smiles: [structures proposed for it], kept: [candidate ids listed from them]}]``; []
    when no focused look was made. For the window and the report, so the chemist sees that no distinctive signal
    was skipped and what each was taken for."""
    records = [record for record in store.list("consultation") if record.get("signals")]
    if not records:
        return []
    record = records[-1]
    named, kept = record.get("labels") or {}, {item["smiles"]: identifier for identifier, item in (record.get("by_candidate") or {}).items()}
    listed = {_canonical(candidate.get("smiles")): candidate["id"] for candidate in store.list("candidate") if candidate.get("included", True)}
    return [{"signal": item["signal"], "text": item.get("text", "").removesuffix(IN_THE_LIST), "likely": item.get("likely", ""),
             "listed": list(dict.fromkeys([named.get(label, label) for label in item.get("listed") or []]
                                          + ([listed[item["best"]]] if item.get("best") in listed and item.get("best") not in kept else []))),
             "confirm_by": item.get("confirm_by", ""),
             "smiles": list(item.get("smiles") or []), "group": item.get("group", ""),
             # each signal is credited to at most one structure the consultation listed: its best explanation, when listed
             "kept": [kept[item["best"]]] if item.get("best") in kept else []}
            for item in record["signals"]]


# ---- what the consultation costs -------------------------------------------------------------------------------
# Prices in US dollars per million tokens, as Anthropic's pricing page gave them on the date checked
# (platform.claude.com/docs/en/about-claude/pricing).
# Output tokens include the model's thinking, which is billed although it is not returned.
PRICES = {"claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_write": 10.00, "cache_read": 0.20, "checked": "2026-11-23"},
          # what a detailed analysis continues on when a request is declined (detailed.FALLBACKS)
          "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50, "checked": "2026-11-23"},
          "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50, "checked": "2026-11-23"},
          "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20,
                              "checked": "2026-11-30"},   # reads pictures of spectra and notebook pages
          # the other services' default models (ai_services.PRESETS) and Sonnet 5.5, at the list prices on MIT Parley's
          # cost guidance (parley-docs.mit.edu/cost-guidance, "no markup"; Parley writes Claude's cache for an hour, 2x
          # input); any other model's cost is unknown, never guessed
          "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 4.00, "cache_read": 0.20, "checked": "2026-11-30"},
          "gpt-5.5": {"input": 5.00, "output": 30.00, "cache_read": 0.50, "checked": "2026-11-30"},
          "gemini-3.1-pro": {"input": 2.00, "output": 12.00, "checked": "2026-11-30"},
          # the proposed equals (ai_services.EQUALS) at their makers' list prices as third-party listings gave them on
          # the date checked (OpenAI's and Google's own pages not read); Gemini 4 Carbon's price was not found
          "gpt-6.2-astra": {"input": 8.00, "output": 40.00, "cache_read": 0.40, "checked": "2026-12-03"},
          "gpt-6.2-sol": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "checked": "2026-12-03"},
          "gemini-4-neon": {"input": 3.00, "output": 15.00, "checked": "2026-12-03"}}
KINDS = ("first look", "second look", "explanation", "signal question", "picture", "detailed analysis", "chat")
# Before a call the input tokens are estimated from the question's length: the app's questions ran
# 1.81 to 1.92 characters per token. The API's own token count is not used, because it would send the question to
# Anthropic before the chemist chose to send it. The output tokens are taken from the replies recorded on this
# computer; until there are some, from calls measured before (explanations: none measured, a guess).
# The looks were measured when a reply could hold at most 15 structures (9 to 11 came, about 70 to 100 tokens each
# with the thinking); the top of each range is scaled to MOST. Recorded replies count only once they were asked for
# the same number (the ledger's "most").
CHARS_PER_TOKEN = (1.75, 1.95)
LOOKS = ("first look", "second look")
# A question about signals: not measured yet, a guess (a few structures for each of up to five signals).
OUTPUT_TOKENS = {"first look": (686, 2600), "second look": (1500, 4300), "explanation": (500, 2000),
                 "signal question": (800, 4000)}


def price(input_tokens, output_tokens, model: str = MODEL, cache_write: int = 0, cache_read: int = 0) -> float | None:
    """What a call cost in US dollars at the prices in ``PRICES``; None when a count is unknown. ``cache_write`` and
    ``cache_read``: input tokens written to or read from the prompt cache (a model without cache prices counts them
    as input)."""
    rates = PRICES.get(ai_services.base(model or MODEL))
    if rates is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * rates["input"] + output_tokens * rates["output"] + cache_write * rates.get("cache_write", rates["input"])
            + cache_read * rates.get("cache_read", rates["input"])) / 1e6


def money(dollars: float) -> str:
    """"4 cents" under a dollar, else "$1.12"."""
    cents = max(1, round(dollars * 100))   # under half a cent reads "1 cent"
    return f"{cents} cent{'' if cents == 1 else 's'}" if dollars < 1 else f"${dollars:.2f}"


def money_range(low: float, high: float) -> str:
    """"about 4–8 cents", or "about $0.95–1.40" once the top reaches a dollar."""
    if high < 1:
        low_cents, high_cents = max(1, round(low * 100)), max(1, round(high * 100))
        return f"about {low_cents} cent{'s' if high_cents > 1 else ''}" if low_cents == high_cents else f"about {low_cents}–{high_cents} cents"
    return f"about ${low:.2f}–{high:.2f}"


def ledger() -> Path:
    """This computer's record of the calls made and what they cost: one JSON line per call, never synced or sent."""
    chosen = os.environ.get("SHIFT_HAPPENS_COSTS")
    if chosen:
        return Path(chosen) / "consultation-costs.jsonl"
    from PySide6.QtCore import QStandardPaths   # the per-user data folder, as the measured-compound library uses
    from . import APP_NAME
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / APP_NAME / "consultation-costs.jsonl"


def calls(month: str | None = None) -> list[dict]:
    """The calls this computer made, oldest first: ``{at, month, kind, model, input_tokens, output_tokens, dollars,
    question_characters}``; of one month ("2026-11") when given. A line that cannot be read is skipped."""
    try:
        lines = ledger().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict) and (month is None or item.get("month") == month):
            found.append(item)
    return found


def _sent(outcome) -> bool:
    """Whether a request went to Anthropic: it has a request id or counted tokens (a pasted reply has neither)."""
    return outcome.get("request_id") is not None or outcome.get("input_tokens") is not None


def _record_cost(outcome, asked, kind=None) -> float | None:
    """The cost of the call behind an outcome, added to this computer's ledger; None for a pasted reply, when the
    response gave no counts (stopped, cancelled or failed after it was sent) or when the app has no prices for the
    model: the ledger then holds the call with no cost, which ``spent`` counts apart, never $0.00. An outcome that
    priced itself (``"dollars"``: a run whose requests more than one model served) is taken at that."""
    if not _sent(outcome):
        return None
    kind = kind or ("second look" if outcome.get("look", 1) == 2 else "first look")
    if PRICES.get(ai_services.base(outcome.get("model") or MODEL)) is None:
        dollars = None
    else:
        dollars = outcome["dollars"] if outcome.get("dollars") is not None else price(
            outcome.get("input_tokens"), outcome.get("output_tokens"), outcome.get("model"),
            outcome.get("cache_write") or 0, outcome.get("cache_read") or 0)
    now = datetime.now().astimezone()
    line = {"at": now.isoformat(timespec="seconds"), "month": now.strftime("%Y-%m"), "kind": kind,
            "model": outcome.get("model") or MODEL, "input_tokens": outcome.get("input_tokens"),
            "output_tokens": outcome.get("output_tokens"), "dollars": dollars, "question_characters": len(asked or "") or None,
            **({"most": MOST} if kind in LOOKS else {})}
    try:
        path = ledger()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
    except OSError:   # the total then misses this call; the experiment's own record still holds it
        pass
    return dollars


def estimate(text: str, kind: str = "first look", model: str | None = None) -> dict:
    """What sending ``text`` as a question of this kind would cost, as a range: ``{"low", "high", "words",
    "input_tokens": (low, high), "output_tokens": (low, high), "basis"}``. ``words`` is "about 4–8 cents"; ``basis``
    says what the range rests on. Nothing is sent: the input is estimated from the text's length."""
    model = model or ai_services.model(MODEL)   # the chosen service's model; an unknown one gives no prices
    recorded = calls()
    ratios = [item["question_characters"] / item["input_tokens"] for item in recorded
              if item.get("question_characters") and item.get("input_tokens")]
    per_token = (min(ratios) * .97, max(ratios) * 1.03) if len(ratios) >= 3 else CHARS_PER_TOKEN
    tokens_in = (round(len(text) / per_token[1]), round(len(text) / per_token[0]))
    outputs = [item["output_tokens"] for item in recorded if item.get("kind") == kind and item.get("output_tokens")
               and (kind not in LOOKS or item.get("most", 15) == MOST)]   # a reply asked for fewer is shorter
    tokens_out = (min(outputs), max(outputs)) if len(outputs) >= 2 else OUTPUT_TOKENS[kind]
    low, high = price(tokens_in[0], tokens_out[0], model), price(tokens_in[1], tokens_out[1], model)
    rates = PRICES.get(ai_services.base(model))   # a service's name for it ("openai/gpt-6.2-sol") at its maker's prices
    if rates is None:
        return {"low": None, "high": None, "words": "an unknown amount", "input_tokens": tokens_in, "output_tokens": tokens_out,
                "basis": f"The app has no prices for {model}; the service's own page says what it charges."}
    basis = (f"An estimate: about {tokens_in[0]:,}–{tokens_in[1]:,} tokens in, counted from the question's length, and "
             + (f"{tokens_out[0]:,}–{tokens_out[1]:,} out, as {len(outputs)} earlier {kind}s on this computer used"
                if len(outputs) >= 2 else f"{tokens_out[0]:,}–{tokens_out[1]:,} out, " + (
                    f"a guess, as no {kind} was measured yet" if kind not in LOOKS else
                    f"as measured on the example with at most 15 structures, the top scaled to {MOST}"))
             + f"; ${rates['input']:g} and ${rates['output']:g} per million tokens in and out (checked {rates['checked']}).")
    return {"low": low, "high": high, "words": money_range(low, high), "input_tokens": tokens_in,
            "output_tokens": tokens_out, "basis": basis}


def spent(month: str | None = None) -> dict:
    """What the calls of this computer cost in a month (default: this month): ``{"month", "calls", "dollars",
    "unknown", "by_kind": {kind: {"calls", "dollars"}}, "words"}``. ``unknown`` counts calls whose cost the
    response did not give; ``words`` is "This month: 23 calls, $1.12"."""
    month = month or datetime.now().astimezone().strftime("%Y-%m")
    made = calls(month)
    by_kind = {kind: {"calls": sum(item.get("kind") == kind for item in made),
                      "dollars": sum(item.get("dollars") or 0. for item in made if item.get("kind") == kind)} for kind in KINDS}
    dollars, unknown = sum(item.get("dollars") or 0. for item in made), sum(item.get("dollars") is None for item in made)
    this = month == datetime.now().astimezone().strftime("%Y-%m")
    words = (f"{'This month' if this else month}: {len(made)} call{'' if len(made) == 1 else 's'}, "
             + ("$0.00" if not made else money(dollars) if dollars >= 1 else f"${dollars:.2f}")
             + (f" ({unknown} without a known cost)" if unknown else ""))
    return {"month": month, "calls": len(made), "dollars": dollars, "unknown": unknown, "by_kind": by_kind, "words": words}


def spent_here(store) -> dict:
    """What the consultations of this experiment cost: ``{"calls", "dollars", "unknown", "by_kind"}``, from its own
    records; pasted replies are no calls."""
    made = [record for kind in ("consultation", SIGNALS_KIND, "detailed-analysis") for record in store.list(kind) if _sent(record)]
    return {"calls": len(made), "dollars": sum(record.get("cost") or 0. for record in made),
            "unknown": sum(record.get("cost") is None for record in made),
            "by_kind": {kind: sum(record.get("kind", "first look") == kind for record in made) for kind in KINDS}}


_ESTIMATES = {}   # (experiment folder, its revision, the ledger's size) -> analysis_estimate


def _picture_tokens(pictures) -> int:
    """The input tokens of the PNG pictures a question goes with, as Anthropic's models count them: one for each
    square of 28 pixels, the picture's size read from its header. The app's pictures are below the size from which
    a model scales a picture down. Another service may count a picture differently."""
    import math
    import struct
    sizes = [struct.unpack(">II", picture["bytes"][16:24]) for picture in pictures]
    return sum(math.ceil(width / 28) * math.ceil(height / 28) for width, height in sizes)


def analysis_estimate(folder) -> dict:
    """What "Automatically analyze" of the experiment in ``folder`` would cost in calls to the model, as for
    ``estimate``: the Quick analysis's one call, priced from the question it would send for the experiment as it is
    now (``quick_prepare``: its text and its pictures). ``{"low", "high", "words", "basis", "calls"}``.

    It opens a connection of its own to the experiment and only reads, so a window may run it on a worker thread
    while its own session works. Building the question draws the pictures (seconds), so the result is kept until
    the experiment's revision or this computer's record of calls changes; a repeated call for the same state returns
    at once. A folder that holds no experiment raises ``FileNotFoundError`` and is not made.
    """
    from . import workspace
    from .analysis import AnalysisController
    from .store import Store

    if not (Path(folder) / "analysis.sqlite").is_file():   # Store would make the folder: never recreate a deleted experiment
        raise FileNotFoundError(f"No experiment is kept in {folder}.")
    try:
        size = ledger().stat().st_size
    except OSError:
        size = 0
    with Store(folder) as store:
        key = (str(Path(store.path).resolve()), store.revision, size)
        if key not in _ESTIMATES:
            made = workspace.quick_ahead(store) or quick_prepare(AnalysisController(store))   # as two_pass takes it
            model = ai_services.model(QUICK_MODEL)
            one = estimate(made["text"], "second look", model)
            pictures = _picture_tokens(made["images"])
            one["input_tokens"] = tuple(tokens + pictures for tokens in one["input_tokens"])
            _ESTIMATES.clear()   # one experiment is open at a time: keep the latest only
            if one["low"] is None:
                _ESTIMATES[key] = dict(one, calls=1)
            else:
                low, high = (amount + price(pictures, 0, model) for amount in (one["low"], one["high"]))
                _ESTIMATES[key] = dict(one, low=low, high=high, words=money_range(low, high), calls=1, basis=(
                    "One multimodal call after the comparison (spectrum pictures and peak tables): "
                    + money_range(low, high) + ". " + one["basis"].split("; ")[-1]))
    return dict(_ESTIMATES[key])


# ---- the digest: one question after the comparison --------------------------------------------------------------

DIGEST_ASK = """\
A chemist is identifying the compounds in a crude reaction mixture from its NMR spectra and LC-MS run. The app has \
compared the listed compounds with the measurements and set aside every signal a known compound accounts for (the \
reaction solvent, the internal standard, the NMR solvent, water, 13C satellites, the wings of tall peaks and 2D \
artifacts). The signals below, labeled Q1, Q2 and so on, are the distinctive ones still open: NMR signals with \
their neighbors, and LC-MS components with the ions that agree on their mass. Explain each of them.

Work in two steps. First group the signals that come from one compound: 1H multiplets with equal couplings and \
integrals in a whole-number ratio, and an LC-MS component with the NMR signals of the same compound. Then give each \
group one best explanation: a compound, listed or not; or a solvent, a contaminant, a species the conditions name, \
or an artifact; or that it cannot be told from these data. Give a second explanation only where these data cannot \
decide between the two, and never a structure you would yourself call a poor or rough fit: the chemist needs a short \
list, not every possibility. A contaminant (plasticware amides, phthalates, the instrument's background) or a \
species the conditions name (a catalyst and its altered forms, a base, a standard) is no new structure: say which \
in likely. A component's mass counts only from an ion with a clear trace peak (S/N 25 or more, given): a parent ion, \
or where none is clear, an in-source fragment of a group the structure has (electrospray: a Boc or t-butyl group \
losing C4H8 or C5H8O2, an alcohol losing water to its cation, a silyl ether its silanol, an acetal its alcohol, an \
acid CO2 from [M-H]-); a compound seen only as such a fragment is Possibly on the mass alone. Weaker fragments are \
clues. Assign a structure to at most one LC-MS component, its best one. Do not take a large component for \
the intended product because it is large. For each open LC-MS component, consider every isomer the chemistry allows \
for its mass (regioisomers, which atom a group joined, which partner reacted): name them in likely, at most four, \
each with the NMR feature that tells it from the others (a ring's coupling pattern, an N-CH3 or O-CH3 singlet, a \
CH-CH3 doublet, a carbonyl's HMBC partner), and give in confirm_by the measured spectrum that shows that feature or \
the one measurement that would. Where a signal is below what a spectrum could show of a compound (given \
at the end) or nothing measured can decide, say "cannot tell". After the signals come the reaction, the listed \
compounds with what the comparison says of each, what the known compounds explain, the LC-MS run's other \
components, and how little of a compound each spectrum could show.
""" + MEASURED_FIRST
DIGEST_SNR = 25.          # an LC-MS component is asked about only from this parent-ion S/N (lcms.SNR_PARENT)
DIGEST_MASS_DA = .3       # a component whose neutral mass is a listed compound's within this is that compound's
NOT_ASKED = {"satellite": "13C satellites", "wing": "wings", "artifact": "2D artifacts", "foot": "the foot of the line"}


def _labelled(owner: str, names: dict) -> str:
    """An owner of ``knowns.explained`` in words: a listed compound's label (C3), "NMR solvent", "water",
    "13C satellites of C3"."""
    kind, _, of = owner.partition(" of ")
    if of and kind in NOT_ASKED:
        return f"{NOT_ASKED[kind]} of {names.get(of, of)}"
    return {"nmr solvent": "NMR solvent"}.get(owner, names.get(owner, owner))


def _known_lines(store, data: dict, explained: list) -> list[str]:
    """One line per spectrum: what each known accounts for there, as positions."""
    names = {item["id"]: item["label"] for item in data["listed"]}
    lines = []
    for spectrum in data["spectra"]:
        mine = [item for item in explained if item["experiment_id"] == spectrum["experiment_id"]]
        if not mine:
            continue
        places = 2 if spectrum["isotopes"][0] == "1H" else 1
        by = {}
        for item in mine:
            by.setdefault(_labelled(item["owner"], names), []).append(
                "/".join(f"{value:.{places}f}" for value in item["position"]))
        lines.append(f"{spectrum['label']} {spectrum['kind']}: " + "; ".join(
            f"{owner} {', '.join(dict.fromkeys(positions))}" for owner, positions in by.items()))
    return lines


def _component_signal(component: dict, run: dict, elements, unfound: str = "") -> dict:
    """An open LC-MS component as a signal to explain, in ``distinctive``'s form. ``unfound``: the label of a listed
    compound of that mass the comparison calls Not found, said in the text (the mass does not settle it)."""
    from .lcms import HALOGEN_PATTERNS
    halogen = (component.get("isotopes") or {}).get("pattern") in HALOGEN_PATTERNS
    ions = component.get("mass_from") or [{}]
    first = ions[0].get("ion") or ""
    return {"kind": "ion-halogen" if halogen else "ion", "experiment_id": "", "tolerance": run["tolerance_da"],
            "neutral_mass": component.get("neutral_mass"),
            "polarity": "-" if first.endswith("-") else "+" if first else None,
            "size": max((ion.get("snr") or 0. for ion in ions), default=0.),
            "signal": {"minutes": component["retention_time_min"], "mz": ions[0].get("mz")},
            "text": f"LC-MS component of timepoint {run['timepoint']}: {_component_line(component, elements, run['tolerance_da'])}"
                    + (f" · the mass of {unfound}, which the comparison calls Not found: another compound of this mass may give it"
                       if unfound else "")}


def _component_line(component: dict, elements, tolerance: float) -> str:
    """One LC-MS component in words: time, UV share, neutral mass and the ions that agree, isotopes, fragments."""
    text = f"{component['retention_time_min']:.2f} min"
    uv = component.get("uv")
    if uv and uv.get("share") is not None:
        text += f" · {100 * uv['share']:.0f}% of the UV area" + (f" (maximum {uv['lambda_max_nm']:.0f} nm)" if uv.get("lambda_max_nm") else "")
    else:
        text += " · no UV peak"
    if not component.get("ionizes"):
        return text + " · does not ionize (no ion at S/N 25 under the UV peak)"
    ions = component.get("mass_from") or []
    if component.get("neutral_mass") is not None:
        text += (f" · neutral mass {component['neutral_mass']:.1f} from {len(ions)} ion{'' if len(ions) == 1 else 's'} that agree: "
                 + ", ".join(f"{ion['ion']} {ion['mz']:.1f}" + (f" (S/N {ion['snr']:.0f})" if ion.get("snr") else "") for ion in ions))
        if component.get("alternative"):   # both readings of one pair of ions
            from .lcms import alternative_text
            text += " · " + alternative_text(component)
    if component.get("isotopes"):
        text += f" · isotope pattern: {component['isotopes'].get('pattern')}" + (f" ({component['isotopes']['note']})" if component["isotopes"].get("note") else "")
    fragments = component.get("fragments") or []
    if fragments:
        text += " · fragments " + ", ".join(f"{item['mz']:.1f}" + (f" (loss of {item['loss_formula'] or round(item['loss'], 1)})" if item.get("loss") else "")
                                            for item in fragments[:4])
    if component.get("saturated"):
        text += " · detector saturated"
    if component.get("neutral_mass") is not None and not component.get("isotopes"):
        words = _formula_words(component["neutral_mass"], elements, tolerance)
        if "too many" not in words:   # a count of hundreds of formulas tells the model nothing
            text += " · " + words
    return text


def _components(store, data: dict) -> list[dict]:
    """``lcms.components`` of each run the packet holds: ``[{timepoint, tolerance_da, components}]``."""
    from .ions import group_losses, preformed
    from .lcms import components, saved_run
    from .providers import load_settings

    settings, found = load_settings(store), []
    solvent = data["reaction"].get("reaction_solvent") or ""
    try:
        from rdkit import Chem
        from rdkit.Chem.Descriptors import ExactMolWt

        from .common_impurities import smiles_of
        mol = Chem.MolFromSmiles(smiles_of(solvent) or "")   # by name or SMILES: its adducts are read either way
    except Exception:
        mol = None
    solvents = [(solvent, ExactMolWt(mol))] if mol is not None else []
    runs = [settings] + store.list("lcms-run")
    for run in data["lcms"]:
        saved = next((record for record in runs if record.get("lcms_peaks") and list(record["lcms_peaks"]) == run["raw"]), None)
        if saved is None:
            continue
        traces = store.read_artifact(saved["lcms_traces"]) if saved.get("lcms_traces") else None
        try:
            # the flask's elements and the ions it holds as drawn: a pre-formed cation is read as M+
            parts = components(saved_run(saved, traces), solvents=solvents, elements=set(data.get("elements") or ()) or None,
                               preformed=preformed(item["smiles"] for item in data["listed"] if item["smiles"]),
                               losses=group_losses(item["smiles"] for item in data["listed"]))
        except Exception:   # a run kept without its traces, or an older form: the digest goes without its components
            continue
        found.append({"timepoint": run["timepoint"], "tolerance_da": run["tolerance_da"], "components": parts})
    return found


def _listed_mass(component: dict, listed: list) -> str:
    """The label of the listed compound whose neutral mass is the component's, or ""."""
    if component.get("neutral_mass") is None:
        return ""
    for item in listed:
        if any(abs(mass - component["neutral_mass"]) <= DIGEST_MASS_DA for mass in _masses(item["smiles"])):
            return item["label"]
    return ""


def _produced(module: str, name: str, *arguments):
    """What a producer gives, or None where it has not landed or fails: the question then
    goes without that section."""
    import importlib
    try:
        return getattr(importlib.import_module(f".{module}", __package__), name)(*arguments)
    except Exception:   # absent (AttributeError) or failing on this experiment: the section is left out
        return None


def _conditioning_lines(store, data: dict, sample) -> list[str]:
    """What the app did to the spectra and learned of the screen before comparing, from the
    producers: the offset of each spectrum and its anchor (``knowns.reference``); the medium,
    whose lines and 13C satellites were taken away before picking (``knowns.medium``), and the regions it hides with
    their floors (``knowns.conditioned``); the screen this reaction is one of, with the app's call on it (the
    ``batch-shared`` record ``batch.compare`` leaves); the balance per group (``tubes.balance``); and whose LC-MS run this
    is (``headless.run_owner``). Each section is left out where its producer gives nothing."""
    lines, labels = [], {spectrum["experiment_id"]: spectrum for spectrum in data["spectra"]}
    for experiment_id, found in (_produced("knowns", "reference", store, sample) or {}).items():
        spectrum = labels.get(experiment_id)
        offsets = {isotope: value for isotope, value in (found.get("offset_ppm") or {}).items() if value}
        if spectrum and offsets and found.get("anchor") not in (None, "", "none"):
            lines.append(f"{spectrum['label']} {spectrum['kind']}: shifts moved by "
                         + ", ".join(f"{value:+.3f} ppm ({isotope})" for isotope, value in offsets.items())
                         + f" to put {found['anchor']} on its measured shifts")
    medium = _produced("knowns", "medium", store, sample) or []
    if medium:
        lines.append("The medium, whose lines and 13C satellites were taken away before the peaks were picked: "
                     + ", ".join(f"{item.get('name') or item.get('smiles')}" + (f" ({item['role']})" if item.get("role") else "")
                                 for item in medium))
    for spectrum in data["spectra"]:
        if spectrum["isotopes"] not in (["1H"], ["13C"]):
            continue
        experiment = store.get("experiment", spectrum["experiment_id"])
        hidden = (_produced("knowns", "conditioned", store, experiment) or {}).get("hidden") or []   # floors in units of the noise
        if hidden:
            lines.append(f"{spectrum['label']} {spectrum['kind']}: hidden by the medium, where a compound shows only above the floor given: "
                         + "; ".join(f"{low:.2f} to {high:.2f} ppm (floor S/N {floor:g})" for low, high, floor in hidden))
    lines += _screen_lines(store)
    for entry in _produced("tubes", "balance", store) or []:
        said = [group["sentence"] for group in entry.get("groups") or [] if group.get("sentence")]
        if said:
            lines.append(f"Balance per group in {entry.get('name') or 'the tube'} (against {entry.get('basis') or 'the reference'}): "
                         + " ".join(said))
    for run in data["lcms"]:   # whose run it is (headless.run_owner, lcms.run_identity)
        owner = _produced("headless", "run_owner", store, run["sample_id"]) or {}
        if owner.get("own") is False:
            identity = owner.get("identity") or {}
            lines.append(f"The LC-MS run of {run['timepoint']} is of the sample {identity.get('sample') or 'another sample'}"
                         + (f", injected {identity['injected_at']}" if identity.get("injected_at") else "")
                         + ", not of this NMR sample: use its ions as clues only, not as evidence that a compound is in this tube"
                         + (f" ({owner['why']})" if owner.get("why") else "") + ".")
    return lines


def _screen_lines(store) -> list[str]:
    """The screen this reaction is one of, as ``batch.compare`` left it on the experiment (``batch.SHARED``): its
    reactions, the app's call on this one and why, what was consumed. [] for a reaction never compared in a batch."""
    from .batch import SHARED
    try:
        record = store.get(SHARED, SHARED)
    except KeyError:
        return []
    reactions = record.get("reactions") or []
    if not record.get("call"):   # a batch that is no screen for this reaction (fractions of one reaction, lone substrates)
        return [f"This reaction ({record.get('reaction')}) was compared in a batch of {len(reactions)}: {', '.join(reactions)}."]
    lines = [f"This reaction ({record.get('reaction')}) is one of a screen of {len(reactions)}: {', '.join(reactions)}. "
             f"Compared with the others the app calls it {record.get('call')}" + (f": {record['why']}" if record.get("why") else "") + "."]
    if record.get("consumed"):
        lines.append("Consumed: " + "; ".join(record["consumed"]) + ".")
    return lines


COMPOSITIONS_SHOWN = 2   # compositions given per open LC-MS component
MECHANISM_SHOWN = 2      # by-mechanism candidates given per composition


def _composition_lines(store, data: dict, open_components: list) -> list[str]:
    """For each open LC-MS component, its neutral mass written as a sum of the flask's units
    (``candidate_pool.compositions``, a lead and no evidence) and the structures those units reach by elementary steps,
    with the steps (``candidate_pool.explain``, "by mechanism")."""
    from . import candidate_pool
    flask = candidate_pool.flask(store, [item["smiles"] for item in data["listed"] if item["word"] == _word("found")])   # no names: this is sent
    lines = []
    for entry in open_components:
        mass, tolerance = entry.get("neutral_mass"), entry.get("tolerance") or .3
        if mass is None:
            continue
        found = (_produced("candidate_pool", "compositions", mass, flask, tolerance) or [])[:COMPOSITIONS_SHOWN]
        for composition in found:
            line = f"{entry['label']}: M {mass:.1f} = {composition['text']} ({composition.get('formula', '')})"
            reached = (_produced("candidate_pool", "explain", composition, flask) or [])[:MECHANISM_SHOWN]
            line += "".join(f"\n  by mechanism: {item['smiles']}: " + "; ".join(item.get("steps") or []) for item in reached)
            lines.append(line)
    return lines


def _told_head(data: dict) -> list[str]:
    """The packet's reaction, listed compounds (with the comparison's word) and spectra measured, without its tables."""
    lines = _told(data, second_look=True)
    stop = next((index for index, line in enumerate(lines)
                 if line.startswith(("MASSES ", "SPECTRUM ", "LC-MS RUN", "FRAGMENTS "))), len(lines))
    return lines[:stop]


def digest(store) -> str:
    """The one question after the comparison (``digest_parts``)."""
    return digest_parts(store)[0]


JUDGED_HEADING = "EVIDENCE FOR THE LISTED COMPOUNDS NOT YET DECIDED (the measured signals given to each; judge each one: listed_judged)"
JUDGED_FORM = '"listed_judged": [{"label": "C3", "word": "Likely", "amount": 0.25, "per": "C1", "from": "10.03 s (1 H)", "why": "...", "not_its_own": [7.603]}], '
JUDGED_PHRASE = ("- listed_judged: one entry for each compound under EVIDENCE FOR THE LISTED COMPOUNDS NOT YET DECIDED, in its "
                 "order. word: Found (its own signals are there, each fits in shift, pattern and coupling, and their areas agree "
                 "per H), Likely (most fit and nothing contradicts), Possibly (only signals other compounds could also make, or "
                 "a mass alone), Not found (a signal it must show is absent, or its signals are another compound's). amount: its "
                 "moles relative to the intended product (= 1), from the areas per H of signals no other compound shares; null "
                 "when no such signal can be integrated. why: the signals it rests on, one short phrase. not_its_own: the "
                 "shifts of the signals given to it above that are another compound's (say whose in why); [] when none.\n")
NEAR_PPM = .15   # another listed compound predicted this close to a multiplet is named beside it ("also predicted there")
ORPHAN_HEADING = ("MEASURED BUT NEITHER OPEN NOR GIVEN TO A LISTED COMPOUND (taken out by the app's rules for solvents, water, "
                  "13C satellites and the feet of taller lines; size on the scale of the open signals; say in findings, and "
                  "under its compound, if one is a compound's)")


def _known_why(explained: list, experiment_id: str, at: float) -> str:
    """The words of the known that took a multiplet (``knowns.explained``'s ``why``), "taken as ...", from the line at ``at``."""
    item = next((item for item in explained if item["experiment_id"] == experiment_id
                 and any(abs(value - at) < 1e-9 for value in list(item["position"][:1]) + list((item.get("corrected") or [])[:1]))), None)
    return f"taken as {item['why']}" if item else f"taken as a known compound's line at {at:.3f}"


def _judged_evidence(store, data: dict, owned: list) -> list[tuple[dict, list[str]]]:
    """For each listed compound the comparison leaves undecided (not Found or Not found, not a reagent's ion), the
    measured signals given to it, so that the reply can judge it (from the variant measured on
    a nitration tube and a 1H-only amide coupling: the evidence for the listed compounds was the part of the spectra the model was not
    shown). Given: what the comparison matched to it at any timepoint (``assignments.from_screen``), what an earlier
    reply credited (``_credited``), and what the sole-owner rule gave it (``owned``), the last with its full
    description, coupling partners included: the 1.005 triplet given to 1-pentanol in a nitration tube hid the propyl group it
    belonged to. A 1H line is shown as the multiplet it lies in, as the open signals are (shift, pattern, J, size on
    their scale); 13C, 19F and 31P as peaks. Each names the other listed compounds predicted within ``NEAR_PPM``.
    ``[(listed item, [line])]``."""
    from . import assignments
    from .processed_spectra import effective_experiment
    from .screening_workflow import saved_screen

    ions = _reagent_ions(data)
    undecided = [item for item in data["listed"] if item["word"] not in (_word("found"), _word("not_found")) and item["label"] not in ions]
    if not undecided:
        return []
    labels = {item["id"]: item["label"] for item in data["listed"]}
    tables = {spectrum["experiment_id"]: spectrum for spectrum in data["spectra"] if len(spectrum["isotopes"]) == 1}
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    others = {e.get("sample_id") for e in store.list("experiment") if e.get("role") == "target" and e.get("sample_id")} - {own}
    screens = [assignments.current_screen(store) or {}] + [saved_screen(store, sample) for sample in (sorted(others) if own else [])]   # as packet
    predicted = {}
    for identifier in labels:
        done = [row for row in store.list("prediction", candidate_id=identifier) if row.get("status") == "completed"]
        if done:
            predicted[identifier] = done[-1]["bundle"].get("resonances", {})
    hits = {}   # candidate id -> {(experiment id, peak index): how}

    def give(identifier, experiment_id, place, how):
        table = tables.get(experiment_id)
        for index, peak in enumerate((table or {}).get("peaks") or []):
            if (place["range"][0] <= peak["ppm"] <= place["range"][1]) if place.get("range") else assignments.same_peak(place, peak, table["isotopes"]):
                hits.setdefault(identifier, {}).setdefault((experiment_id, index), how)

    owned_text = {}
    for spectrum, item, label in owned:   # first: its mark and full text win over a plain match of the same multiplet
        identifier = next((key for key, value in labels.items() if value == label), None)
        if identifier:
            give(identifier, spectrum["experiment_id"], {"ppm": item["ppm"], "range": item.get("range")}, "owned")
            owned_text[(spectrum["experiment_id"], round(item["ppm"], 4))] = item["text"]
    for item in _credited(store):
        give(item["candidate_id"], item["place"]["experiment_id"], dict(item["place"]["signal"], range=item["place"].get("range")), "credited")
    for item in (match for record in screens if record for match in assignments.from_screen(store, record)):
        give(item["candidate_id"], item["experiment_id"], item["peak"], "")
    rows, scale = {}, {}
    for spectrum in (data.get("unexplained") or {}).get("spectra", []):
        stored = store.list("experiment", id=spectrum["experiment_id"])
        if spectrum["kind"] != "1H" or not stored:   # a packet built by hand may name no stored spectrum
            continue
        found = _multiplets(store, effective_experiment(store, stored[-1]))
        rows[spectrum["experiment_id"]] = found
        raw = {round(row["ppm"], 4): row.get("integral") or row.get("fitted_area") or 0. for row in found}
        shown = next((item for item in spectrum["items"] if raw.get(round(item["ppm"], 4))), None)
        scale[spectrum["experiment_id"]] = (spectrum["unit"], shown["size"] / raw[round(shown["ppm"], 4)] if shown else None)
    marks = {"owned": " (given by the app as the only listed compound predicted there)", "credited": " (given by an earlier reply)", "": ""}
    found = []
    for item in undecided:
        lines, seen = [], set()
        for (experiment_id, index), how in sorted(hits.get(item["id"], {}).items(),
                                                  key=lambda pair: (tables[pair[0][0]]["label"], -tables[pair[0][0]]["peaks"][pair[0][1]]["ppm"])):
            table = tables[experiment_id]
            peak, isotope = table["peaks"][index], table["isotopes"][0]
            text, low, high = peak["text"], *sorted(peak.get("range") or (peak["ppm"], peak["ppm"]))
            if isotope == "1H" and experiment_id in rows:
                row = next((row for row in rows[experiment_id] if min(row["range_ppm"]) <= peak["ppm"] <= max(row["range_ppm"])), None)
                if row is None or (experiment_id, row["ppm"]) in seen:
                    continue
                seen.add((experiment_id, row["ppm"]))
                low, high = sorted(row["range_ppm"])
                unit, factor = scale[experiment_id]
                area = (row.get("integral") or row.get("fitted_area") or 0.) * (factor or 0.)
                size = f"; {area:.1f}" if factor else ""
                text = (owned_text.get((experiment_id, round(row["ppm"], 4)))
                        or f"{row['ppm']:.3f} ({row['category']}{_couplings(row.get('couplings_hz'))}{size})")
            near = [labels[other] for other, shifts in predicted.items() if other != item["id"] and other in labels and
                    any(low - NEAR_PPM <= line["shift_ppm"] <= high + NEAR_PPM for line in shifts.get(isotope, []))]
            lines.append(f"{table['label']} {isotope} {text}{marks[how]}" + (f"; also predicted there: {', '.join(near)}" if near else ""))
        found.append((item, lines))
    return found


def digest_parts(store, data: dict | None = None, text: bool = True) -> tuple[str, dict, list[dict]]:
    """The one question after the comparison (a digest, not a dump), the packet it was built from
    (``packet(store, known)``) and the open signals it labels Q1, Q2... in order (``distinctive``'s form).

    The open signals: the distinctive NMR signals no listed or known compound explains (``distinctive`` of a packet
    without the signals ``knowns.explained`` accounts for), and each LC-MS component (``lcms.components``) that is
    not background, not a listed compound's mass, not a common contaminant and has an ion at ``DIGEST_SNR``; the most
    distinctive first, at most ``MOST_FOCUSED``. Then the reply form (the focused look's), the reaction, the listed
    compounds with the comparison's word and the spectra measured, what the knowns explain (one line per spectrum),
    the run's other components on one line each kind, typed masses no listed compound fits, and how little of a
    compound each spectrum could show (``knowns.reach``). ``data``: a packet already built with the knowns (then no
    knowns line is given). The same text is sent and shown for copying."""
    from . import knowns

    explained = []
    if data is None:
        sample = ((store.list("analysis") or [{}])[-1]).get("sample_id")
        try:
            explained = knowns.explained(store, sample)
        except Exception:   # nothing compared yet, or no spectrum: every signal stays open
            explained = []
        known, sides = {}, {}
        for item in explained:
            known.setdefault(item["experiment_id"], []).extend(list(item["position"][:1]) + list((item.get("corrected") or [])[:1]))
            if item.get("side"):   # a 13C satellite, foot or wing: it explains a multiplet only as one (``_side_holds``)
                sides.setdefault(item["experiment_id"], []).extend(
                    (value, item["side"], parent) for value, parent in zip(list(item["position"][:1]) + list((item.get("corrected") or [])[:1]), item["parent"]))
        known["sides"] = sides
        data = packet(store, known, credits=True)
        # without credits it is ``packet(store)`` but for ``unexplained``, which the scheme check does not read
    elements = data.get("elements") or ["C", "H", "N", "O"]
    runs, context, components = _components(store, data), [], []
    ids = {item["label"]: item["id"] for item in data["listed"]}
    labels = {item["id"]: item["label"] for item in data["listed"]}
    origins = {candidate["id"]: candidate.get("origin") for candidate in store.list("candidate")}
    credits = _credited(store)
    for run in runs:
        shown = [part for part in run["components"] if not part.get("background")]
        # a mass only a compound the comparison calls Not found would give is no explanation: that component stays open,
        # unless the consultation proposed that compound (for this mass): asked again, it named it again
        words = {item["label"]: item["word"] for item in data["listed"]}
        reopen = {label for label, word in words.items() if word == _word("not_found") and origins.get(ids.get(label)) != ORIGIN}
        listed = [(part, label if label not in reopen else "", label) for part, label in
                  ((part, _listed_mass(part, data["listed"]) or _credited_mass(part, credits, labels, run)) for part in shown)]
        accounted = [(part, label) for part, label, _ in listed if label]
        contaminants = [part for part, label, _ in listed if not label and part.get("contaminant")]
        weak = [part for part, label, _ in listed if not label and not part.get("contaminant") and part.get("ionizes")
                and max((ion.get("snr") or 0. for ion in part.get("mass_from") or []), default=0.) < DIGEST_SNR]
        components += [_component_signal(part, run, elements, unfound) for part, label, unfound in listed
                       if not label and not part.get("contaminant") and part not in weak and part.get("ionizes")]
        context += ["", f"LC-MS RUN, timepoint {run['timepoint']}: {len(shown)} components (ions that recur through the run "
                        f"are background and in none)"]
        if accounted:
            context.append("A listed compound's mass: " + "; ".join(f"{part['retention_time_min']:.2f} min {label}" for part, label in accounted))
        if contaminants:
            context.append("Common contaminants: " + "; ".join(f"{part['retention_time_min']:.2f} min {part['contaminant']}" for part in contaminants))
        if weak:
            context.append(f"{len(weak)} more with no ion at S/N {DIGEST_SNR:g} (not asked about)")
        quiet = [part for part, label, _ in listed if not label and not part.get("ionizes")]
        if quiet:
            context.append("Not ionized: " + "; ".join(_component_line(part, elements, run["tolerance_da"]) for part in quiet))
    seen = {run["timepoint"] for run in runs}   # the components replace a run's raw unexplained ions
    cleared = dict(data, lcms=[dict(run, unexplained=[]) if run["timepoint"] in seen else run for run in data["lcms"]])
    cleared, owned = _sole_owners(store, cleared)
    signals = sorted(distinctive(cleared) + components, key=_signal_order)
    asked = _pick(signals)
    if not text:   # the open items alone: the question's text (minutes of conditioning on a crowded tube) is not built
        return "", data, asked
    mismatch = _produced("tubes", "scheme_check", store, None)   # the app's check that the tube may not match the scheme
    lc = any(run.get("peaks") for run in data["lcms"])
    structure = STRUCTURE + (LC_FORM if lc else "") + "}"
    judged = _judged_evidence(store, cleared, owned)
    form = ('{"scheme_differs": "", "findings": "...", ' + (JUDGED_FORM if judged else "") + '"signals": [{"signal": "Q1", "group": "G1", '
            '"likely": "...", "listed": ["C2"], "confirm_by": "...", "structures": [' + structure + ']}], "experiments": [{"experiment": '
            '"...", "setting": "...", "settles": ["C2", "C3"], "shows": {"C2": "...", "C3": "..."}}]}')
    reply = ("Reply with JSON and nothing else, in exactly this form:\n" + form + "\n" + FINDINGS + (JUDGED_PHRASE if judged else "")
             + FOCUSED_PHRASES + PHRASES + (LC_PHRASES if lc else "") + _experiments() + ANSWERS_ONLY + "\n")
    lines = [DIGEST_ASK + _given(data, mismatch) + "\n" + reply]
    # every unexplained 1H multiplet, singlets and broad ones too, with its partners and carbons, ahead of the labeled
    # signals (lead with what nothing explains: the para-aryl m, a lactol's CH2 and NMe singlets)
    spectra_1h = [spectrum for spectrum in (cleared.get("unexplained") or {}).get("spectra", []) if spectrum["kind"] == "1H"]
    lead = _lead(dict(cleared, lcms=[], masses={}, unexplained=dict(cleared.get("unexplained") or {}, spectra=spectra_1h)))
    if lead:
        lines += lead
    if asked:
        lines += ["THE SIGNALS TO EXPLAIN"
                  + (f" ({len(signals) - len(asked)} less distinctive ones are left out)"
                     if len(signals) > len(asked) else "")] + _focused_lines(store, data, asked) + [""]
    else:
        lines += ["No distinctive signal is left open: give the experiments that would settle the compounds the "
                  f"comparison calls {_word('tentative')} or {_word('apart')}.", ""]
    ions = _reagent_ions(data)   # not offered as compounds to settle
    conditioning = _conditioning_lines(store, data, ((store.list("analysis") or [{}])[-1]).get("sample_id"))
    if conditioning:
        lines += ["WHAT THE APP DID TO THE SPECTRA AND LEARNED OF THE SCREEN BEFORE COMPARING"] + conditioning + [""]
    if credits:   # the model's own assignments from an earlier reply: said, so that a wrong one can be corrected
        lines += ["ASSIGNED BY AN EARLIER REPLY (the model's assignments, not the app's; not asked again; say so in findings "
                  "if one is wrong)"]
        lines += [f"{_place_words(store, item['place'])} → {labels.get(item['candidate_id'], '?')}"
                  + (f": {item['likely']}" if item["likely"] else "") for item in credits if item["candidate_id"] in labels] + [""]
    if owned:   # not asked: the only listed compound predicted at each (said, so that the model can disagree)
        lines += ["GIVEN TO THE ONLY LISTED COMPOUND PREDICTED THERE (not asked; say so in findings if one is not that compound's)"]
        # in full, its coupling partners with it: the 1.005 triplet given to 1-pentanol hid a propyl group (a nitration tube)
        lines += [f"{spectrum['label']} {item['text']} → {label}" for spectrum, item, label in owned] + [""]
    lines += _told_head(dict(data, listed=[{**item, "word": "a reagent's ion or the same species uncharged, not to be settled", "with": []}
                                           if item["label"] in ions else item for item in data["listed"]]))
    if judged:
        lines += ["", JUDGED_HEADING, "1H multiplets: shift (pattern, J in Hz; size on the scale of the open signals above)"]
        for item, given in judged:
            with_ = f" from {', '.join(item['with'])}" if item["with"] and item["word"] == _word("apart") else ""
            lines.append(f"{item['label']}: {item['smiles']}" + (f" ({item['role']})" if item["role"] else "")
                         + f": {item['word'] or 'not compared'}{with_}")
            lines += [f"  {line}" for line in given] or ["  no measured signal was given to it"]
    orphans = (cleared.get("unexplained") or {}).get("orphans") or []
    if orphans:   # neither open nor any listed compound's: without this the model never sees them
        lines += ["", ORPHAN_HEADING]
        for spectrum in orphans:
            hydrogens = spectrum["unit"].startswith("hydrogens")
            for item in spectrum["items"]:
                why = item.get("why") or _known_why(explained, spectrum["experiment_id"], item["known_at"])
                size = f"{item['size']:.2f} H" if hydrogens else f"{item['size']:.1f}"
                lines.append(f"{spectrum['label']} 1H {item['ppm']:.3f} ({item['category']}{_couplings(item['couplings'])}; {size}): {why}")
    known_lines = _known_lines(store, data, explained)
    if known_lines:
        lines += ["", "WHAT THE KNOWN COMPOUNDS EXPLAIN (positions in ppm, 2D as 1H/13C)"] + known_lines
    lines += context
    compositions = _composition_lines(store, data, [dict(entry, label=f"Q{number}") for number, entry in enumerate(asked, 1)
                                                    if entry["kind"] in ("ion", "ion-halogen")])
    if compositions:
        lines += ["", "WHAT THE OPEN MASSES COULD BE MADE OF (sums of the flask's units, and structures they reach by "
                      "elementary steps: leads, not evidence)"] + compositions
    typed = _lead(dict(cleared, unexplained={"compared": True, "spectra": []}))   # typed masses no listed compound fits
    if typed:
        lines += [""] + typed
    reach = []
    for spectrum in data["spectra"]:
        try:
            said = knowns.reach(store, spectrum["experiment_id"])
        except Exception:
            said = None
        if said and said.get("sentence"):
            reach.append(f"{spectrum['label']} {spectrum['kind']}: {said['sentence']}")
    if reach:
        lines += ["", "HOW LITTLE EACH SPECTRUM COULD SHOW"] + reach
    return "\n".join(lines), data, asked


# ---- Quick analysis: one call, a second only where it asks for measurements --------------------------------------
# One question holds the spectrum pictures, the peak and integration tables, the scheme and the app's suggestions
# (``quick_prepare``); its reply is the answer (``quick_apply``). The reply may name measurements beside its answer,
# each with the word it would change (``more_requests``); only then does the app make them and ask once more
# (``quick_second``), and that reply is final. By key the calls are one conversation; by copy and paste the same texts
# are pasted into one chat, so both routes ask and read the same.

QUICK_EFFORT = "medium"     # thinking per call (low missed compounds; high ran into the time limit)
QUICK_S = 240               # each call's time limit: a crude with 2D maps and LC-MS is not cut off mid-JSON
REQUEST_TIME_S = 30         # the app's measurements between the calls, all at once. A real structure is
                            # predicted in 0.1 to 6 s (a 28-atom photodimer in 5.7 s), one
                            # request at a time, so four of that size take about 23 s; the wait ends when all are back
MOST_MORE = 3               # measurements a reply may ask for, each tied to one word: the second call stays rare
QUICK_CONTINUE = """\
THIS RUN CONTINUES AN EARLIER ANALYSIS of this sample: {added} added since {since}. Its conclusions:
{earlier}
Keep each earlier conclusion unless the new data changes it, and add "change": "unchanged" or "changed" to each \
compounds entry; where changed, "why" says what in the new data changed it.
"""
QUICK_REQUESTS = """\
ONLY WHERE A WORD WOULD CHANGE: the answer above is due now and stands as it is. Where one measurement by the app \
would change a word you gave, add to the same JSON "more_requests": [{{"tool": "...", "arguments": {{}}, \
"would_change": "C5 Possibly to Likely"}}], at most {most}, each naming the label and the word it would change; the \
app then makes them and asks once more. Leave it out otherwise.
Spectra, as the tools name them: {spectra}
The tools (arguments, ? when optional; what each gives):
{tools}
"""
QUICK_SECOND = """\
The app made the measurements you asked for; the results are below. Give your final answer again as one JSON object \
in the same shape, with the words, amounts and assignments the results change, and nothing after it; no more requests.

RESULTS OF THE MEASUREMENTS
{results}
"""


def _argument_form(name: str, part: dict) -> str:
    """An argument's name, with the form of its entries where it is a list of objects (``windows: [{low_ppm,
    high_ppm}]``): pass 1 writes its requests from this menu alone, and wrote windows as bare pairs and a signal's
    multiplicity as "mult" in seven of 28 requests."""
    listed = part.get("type") == "array" and isinstance(part.get("items"), dict)
    held = part["items"] if listed else part if part.get("type") == "object" else {}
    inner, need = held.get("properties") or {}, set(held.get("required") or [])
    # an object says its fields too (``standard: {low_ppm, high_ppm, hydrogens}``): from the bare name three of ten
    # replies passed the standard's label, and the amount request failed
    form = "{" + ", ".join(key + ("" if key in need else "?") for key in inner) + "}"
    return name + (f": [{form}]" if inner and listed else f": {form}" if inner else "")


# Not offered between the passes: the answer is a picture, which the copy-and-paste route cannot carry (view), or a
# part of the sheet already (map_table: part 3b; inventory: part 1; amounts: parts 2 and 4).
MENU_LEFT_OUT = ("view", "map_table", "inventory", "amounts")
# Each tool in one short phrase for the menu (the descriptions' first sentences made it 9,500 of the question's 53,000
# characters); a tool not here is given its description's first sentence.
MENU_GISTS = {
    "amount_bounds": "every listed compound's amount: best fit and range", "read_trace": "a stretch of a 1D spectrum point by point",
    "integrate": "integrals of windows, as ratios to the first", "amount": "mol per mol of the standard; it divides by hydrogens",
    "fit_lines": "Lorentzian lines fitted to a window", "list_peaks": "the app's picked peaks and multiplets in a window",
    "read_map": "the maxima of a box of a 2D map (1H-13C or 1H-15N)", "map_partners": "every 2D partner of one 1H shift",
    "subtracted": "the medium's lines the app subtracted, its referencing", "difference": "one 1D spectrum minus another, point by point",
    "predict_shifts": "predicted 1H and 13C shifts of a structure", "find_coupling": "where else a coupling constant appears",
    "fit_multiplet": "a multiplet fitted with 1 to 5 couplings: its neighbours",
    "hydrogens_in_window": "hydrogens in a window against what listed compounds give",
    "upper_bound": "how much of a compound a window could hide", "cross_peak_at": "is there an HSQC cross-peak at this place",
    "partners_of": "the two pieces of each bond cleavage, checked", "unit_ledger": "your amounts summed per starting material",
    "check_candidate": "one candidate against all the data, in one call", "pick_window": "a window picked again at your threshold",
    "lookup_signals": "one compound's signals in residue and shift tables", "stack_1h": "one window of every 1H tube, with integral ratios",
    "open_fragments": "spin systems the app reads in the open signals"}


def _tool_menu(data: dict) -> str:
    """One line per tool the app can run between the passes for this experiment (``consult_tools.offered``: no LC-MS
    tools without a run; a batch's other vials are not this analysis's; no run_python, which only the Full Analysis
    runs, where the chemist allows it): its name, its arguments (? when optional) and the first sentence of what it
    gives."""
    from .consult_tools import RUN, offered
    lines = []
    for tool in offered(any(run.get("peaks") for run in data["lcms"]), batch=False, code=False):
        if tool["name"] not in RUN or tool["name"] in MENU_LEFT_OUT:
            continue
        schema = tool.get("input_schema") or {}
        required = set(schema.get("required") or [])
        arguments = ", ".join(_argument_form(name, part) + ("" if name in required else "?")
                              for name, part in (schema.get("properties") or {}).items())
        first = MENU_GISTS.get(tool["name"]) or re.split(r"(?<=\.)\s|: ", tool.get("description", ""), maxsplit=1)[0].rstrip(".")
        lines.append(f"- {tool['name']}({arguments}): {first}")
    return "\n".join(lines)


def stage(name: str, since: float) -> float:
    """Log one stage of a Quick analysis with its seconds since ``since`` (``time.monotonic()``), at INFO on this
    module's logger, and return the time now: the app's own share of a run, stage by stage, in the real window."""
    now = time.monotonic()
    logging.getLogger(__name__).info("Quick analysis: %s in %.1f s", name, now - since)
    return now


def _quick_physics_and_roesy_section(store, data: dict) -> str:
    """Fast (<0.15s) 1D broad-hump / upfield-hydride / artifact summary + ROESY/NOESY calibrated distances for Quick Pass 1."""
    parts = []
    # 1. Fast in-memory 1D hump & upfield-hydride check (replaces API-only overview PNG for 100% API/Copy-Paste parity)
    try:
        import numpy as np
        from . import physical_extract
        spec = next((s for s in data.get("spectra") or [] if s.get("kind") == "1H"), None)
        if spec is not None:
            (x,), y, noise = _arrays(store, spec["experiment_id"])
            sigma = max(float(noise), 1e-12)
            mhz = float(spec.get("frequency_mhz") or 400.0)
            _, broad_env, y_sharp = physical_extract._morph_decompose(x, y, mhz)
            # Broad humps (>12 Hz, >=6x noise)
            up = np.concatenate(([0], (broad_env >= 6.0 * sigma).astype(np.int8), [0]))
            edges = np.flatnonzero(np.diff(up))
            humps = []
            for s_idx, e_idx in zip(edges[::2], edges[1::2]):
                w_hz = abs(float(x[e_idx - 1] - x[s_idx])) * mhz
                if w_hz >= 12.0:
                    top = s_idx + int(np.argmax(broad_env[s_idx:e_idx]))
                    humps.append(f"{float(x[top]):.2f} ppm [{float(x[s_idx]):.2f}-{float(x[e_idx - 1]):.2f}] ({w_hz:.0f} Hz wide)")
            if humps:
                parts.append("BROAD EXCHANGEABLE HUMPS (>12 Hz): " + "; ".join(humps[:6]))
            # Upfield metal-hydride / shielded sharp signals (< -0.35 ppm, away from spectrum edge)
            x_min = float(x.min())
            hyd_mask = (x < -0.35) & (x > x_min + 0.20) & (y_sharp >= 8.0 * sigma)
            if np.any(hyd_mask):
                up_h = np.concatenate(([0], hyd_mask.astype(np.int8), [0]))
                eh = np.flatnonzero(np.diff(up_h))
                hyds = []
                for s_idx, e_idx in zip(eh[::2], eh[1::2]):
                    top = s_idx + int(np.argmax(y_sharp[s_idx:e_idx]))
                    hyds.append(f"{float(x[top]):.2f} ppm ({float(y_sharp[top] / sigma):.0f}x)")
                if hyds:
                    parts.append("UPFIELD / HYDRIDE SIGNALS (< -0.35 ppm): " + "; ".join(hyds[:8]))
    except Exception:
        pass
    # 2. Lightweight ROESY/NOESY calibrated distances (no pool_leads / preassigned overhead)
    if any(str(s.get("kind") or "").upper() in ("ROESY", "NOESY") for s in data.get("spectra") or []):
        import shutil
        import tempfile
        from pathlib import Path
        from . import consult_tools, roesy, workspace
        tmp = Path(tempfile.mkdtemp(prefix="quick_roesy_"))
        try:
            sample, samples, timepoints, analyzed = workspace._places(store, data)
            consult_tools._code_folder(store, data, tmp, residual=False, assigned=False)
            workspace._signals(store, data, tmp, sample, samples, timepoints)
            lines = roesy.roesy_brief_lines(tmp)
            if lines:
                parts.append("ROESY / NOESY CALIBRATED DISTANCES (geminal CH2 = 1.78 A; separates opposite-sign ROE/NOE from same-sign exchange):\n"
                             + "\n".join(lines))
        except Exception:
            pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    # 3. Chromatography / MS-only summary when no NMR spectra exist
    if not (data.get("spectra") or []):
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors
            from .providers import load_settings
            st = load_settings(store)
            facts = (st.get("lcms_run") or {}).get("facts") or {}
            tech = facts.get("technique") or "Chromatography / MS"
            ion_mode = facts.get("ionization") or "ESI"
            listed = data.get("listed") or []
            masses = []
            for item in listed:
                mol = Chem.MolFromSmiles(item.get("smiles") or "")
                if mol is not None:
                    masses.append((float(Descriptors.ExactMolWt(mol)), item.get("label") or "", item.get("name") or item.get("smiles") or ""))
            iso_groups = []
            used = set()
            for i, (m1, l1, n1) in enumerate(masses):
                if i in used:
                    continue
                grp = [f"{l1} {n1} ({m1:.2f})"]
                for j in range(i + 1, len(masses)):
                    if j not in used and abs(masses[j][0] - m1) <= 0.35:
                        used.add(j)
                        grp.append(f"{masses[j][1]} {masses[j][2]} ({masses[j][0]:.2f})")
                if len(grp) > 1:
                    used.add(i)
                    iso_groups.append(" = ".join(grp))
            ms_lines = [f"CHROMATOGRAPHY & MASS SPECTROMETRY SUMMARY (NO NMR IN THIS EXPERIMENT — {tech}, {ion_mode}):"]
            if iso_groups:
                ms_lines.append("  Mass-isomer groups (MS alone cannot tell apart without a reference run): " + "; ".join(iso_groups))
            ms_lines.append("  Confidence rule without NMR: Likely for an unshared peak with strong MS/isotope/fragment/UV fit and no mass-isomer rival; "
                            "Possibly when isomers share the mass/peak; Found only with authentic reference-run RT+MS/UV agreement; Not found when absent.")
            parts.append("\n".join(ms_lines))
        except Exception:
            pass
    return ("\n\n" + "\n".join(parts)) if parts else ""


def _new_information(store) -> dict | None:
    """What was added since the earlier Claude result (``sheet.new_information``: ``{"since", "added"}``),
    None when nothing was or while that function is not here: the run is then a first analysis."""
    from . import sheet
    given = getattr(sheet, "new_information", None)
    try:
        new = given(store) if given else None
    except Exception:   # failing on this experiment: a first analysis, as before
        return None
    return new if isinstance(new, dict) and new.get("added") else None


def _said_added(added: list) -> str:
    """The added spectra in a phrase: their names where given ("HSQC, 13C"), else their count."""
    names = [str(item.get("kind") or item.get("label") or item.get("name") or "") if isinstance(item, dict) else str(item)
             for item in added]
    names = [name for name in names if name]
    return ", ".join(names) + (" was" if len(names) == 1 else " were") if names else f"{len(added)} spectra were"


def _spectrum_labelled(request: dict, spectra: list) -> dict:
    """A request whose spectrum is named by its kind ("1H", "HSQC") as the sheet names them, given the label the tools
    take (S1): the first spectrum of that kind; a label or a name that fits none is left as it was."""
    given = (request.get("arguments") or {}).get("spectrum")
    if not isinstance(given, str) or any(spectrum["label"] == given for spectrum in spectra):
        return request
    kind = next((spectrum["label"] for spectrum in spectra if str(spectrum["kind"]).lower() == given.lower()), None)
    return dict(request, arguments=dict(request["arguments"], spectrum=kind)) if kind else request


class _Held(dict):
    """``consult_tools.answer``'s kept packets for one run of a reply's requests: ``data`` for this experiment whatever
    the store's revision. What is written meanwhile (the sheet's C-H table and measurements, built beside the
    requests) are records no packet reads."""

    def __init__(self, path, data):
        super().__init__()
        self.path, self.data = str(path), data

    def __contains__(self, key):
        return key[0] == self.path

    def __getitem__(self, key):
        return self.data


def _measured(store, data: dict, requests: list[dict], proposed=(), beside=None) -> str:
    """The results of a reply's requests (``R1``...) and its proposed structures laid against the peaks (``P1``...,
    ``assign``: predicted shifts beside the measured signals, position by position),
    run all at once for at most ``REQUEST_TIME_S`` seconds (what is not back by then is said, not waited for), one
    paragraph each. ``data``: the packet built for pass 1; every tool reads it instead of building its own (twelve at
    once, each seconds of work, held the step and everything after it up for minutes). ``beside``: a thread that works
    while they run (pass 2's sheet); the requests get their ``REQUEST_TIME_S`` after it ends, so none that would end
    alone in that time is cut (a 27 s multiplet fit was, sharing the processor with the sheet)."""
    from concurrent.futures import ThreadPoolExecutor, wait
    from .consult_tools import answer
    started = time.monotonic()
    kept = _Held(store.path, data)
    asked = [_spectrum_labelled(item, data["spectra"]) for item in requests]
    listed = {_canonical(item["smiles"]) for item in data["listed"]} - {None, ""}
    # every structure the jobs below will ask a prediction of, in one synchronous batched request before spawning
    # the worker pool (avoids CSP5 lock contention and 30 s REQUEST_TIME_S timeouts)
    checked = [str((item.get("arguments") or {}).get("compound") or "") for item in asked if item["tool"] == "check_candidate"]
    predicted_req = [str((item.get("arguments") or {}).get("smiles") or "") for item in asked if item["tool"] == "predict_shifts"]
    predict_ahead(data, [text for text in list(proposed) + checked + predicted_req if _canonical(text) not in listed], wait=True)
    jobs = [(f"R{number}", item["tool"], item["arguments"], item["settles"]) for number, item in enumerate(asked, 1)]
    jobs += [(f"P{number}", "assign", {"smiles": smiles}, "a structure you proposed, against the peaks")
             for number, smiles in enumerate(proposed, 1)]
    # a listed compound's prediction is in its evidence block on the sheet: asked for again, it is not run (last night
    # 13 of 71 requests were these)
    skipped = {label for label, tool, arguments, _ in jobs
               if tool == "predict_shifts" and _canonical(str(arguments.get("smiles") or "")) in listed}
    pool = ThreadPoolExecutor(max_workers=max(1, len(jobs)))
    # proposals in assign's brief form: ten in full were over half of pass 2's question and ran past the length cap
    futures = {label: pool.submit(answer, store.path, tool, dict(arguments, brief=True) if label.startswith("P") else arguments,
                                  kept=kept) for label, tool, arguments, _ in jobs if label not in skipped}
    if beside is not None:
        beside.join()
    wait(list(futures.values()), timeout=REQUEST_TIME_S)
    pool.shutdown(wait=False, cancel_futures=True)
    stage(f"measurements back ({len(futures)} run)", started)
    lines = []
    for label, tool, arguments, settles in jobs:
        future = futures.get(label)
        said = ("not run: a listed compound; its predicted shifts are in its evidence block on the sheet" if future is None
                else future.result()[0] if future.done() and not future.cancelled() and future.exception() is None else
                f"not finished within {REQUEST_TIME_S} s" if not future.done() else f"failed: {future.exception()}")
        lines.append(f"{label} {tool}({json.dumps(arguments)}), to settle: {settles or '-'}\n{said.strip()}")
    return "\n\n".join(lines)


def more_requests(reply: str) -> list[dict]:
    """The measurements a Quick analysis reply asks for beside its answer (``more_requests``), read strictly: a tool
    the app has, arguments as an object and the word it would change named, at most ``MOST_MORE``. The reply's answer
    stands; these only say what one more call may change. ``[{"tool", "arguments", "settles"}]``. Never run_python:
    a reply, by key or pasted from a chat, does not make this computer run code."""
    from .consult_tools import RUN
    asked = (_whole(reply or "", "more_requests") or {}).get("more_requests")
    return [{"tool": item["tool"], "arguments": item["arguments"], "settles": _phrase(item["would_change"])}
            for item in (asked if isinstance(asked, list) else [])
            if isinstance(item, dict) and item.get("tool") in RUN and item["tool"] != "run_python"
            and isinstance(item.get("arguments"), dict)
            and _phrase(item.get("would_change"))][:MOST_MORE]


def quick_second(controller, reply: str, data: dict | None = None) -> str:
    """The second and last question, after the app made the measurements the first reply asked for
    (``more_requests``): their results, and the answer asked again in the same shape. The same by key and by paste."""
    store = controller.store
    data = data or packet(store, unexplained=False)
    return QUICK_SECOND.replace("{results}", _measured(store, data, more_requests(reply)) or "(nothing could be run)")


def _keep_suggestions(controller, labels: list[str], session=None, shown=None) -> dict:
    """The app's unkept suggestions a reply kept by label (``sheet.keep_suggestions``, against ``shown``, the list
    the questions gave): ``{label: new candidate id}``; none while that function is not here."""
    from . import sheet
    keep = getattr(sheet, "keep_suggestions", None)
    return keep(controller, labels, session=session, shown=shown) if keep and labels else {}


CALL_FIELDS = ("status", "seconds", "first_seconds", "prepared_seconds", "asked_chars", "input_tokens", "cache_write",
               "cache_read", "output_tokens", "thinking_tokens", "effort", "model", "request_id")


def _call_line(number: int, call: dict) -> dict:
    """One call of a Quick analysis as its record keeps it: its pass, ``CALL_FIELDS`` (``prepared_seconds``: the app's
    time building its question; ``first_seconds``: when its visible text began), what it cost and how long its reply
    was. Without these the cost of a run could not be split between the passes, nor output between thinking and text."""
    line = {"pass": number, **{key: call.get(key) for key in CALL_FIELDS}, "reply_chars": len(call.get("text") or "")}
    if call.get("input_tokens") is not None:
        line["dollars"] = price(call["input_tokens"], call["output_tokens"], call.get("model"), call.get("cache_write") or 0,
                                call.get("cache_read") or 0)
    return line


def _keys(name, smiles="", label="") -> set:
    """What a reply may call a structure by: its name (lower case, a closing parenthesis dropped), its canonical
    SMILES and its K label (a suggestion's)."""
    from rdkit import rdBase
    bare = " ".join(re.sub(r"\s*\([^()]*\)\s*$", "", str(name or "")).casefold().split())
    with rdBase.BlockLogs():   # a name is tried as a SMILES too: a reply may label a structure by its SMILES
        written = {_canonical(str(text)) for text in (smiles, name) if text and not re.search(r"\s", str(text))}
    return ({bare, label or ""} | written) - {None, ""}


def _said_keys(text) -> set:
    """The names, SMILES and K labels a reply's phrase names compounds by ("4-phenylbutan-2-yl ester (K10)", "A (C5)
    and B (K7)"), in ``_keys``' form."""
    text = str(text or "")
    return set(re.findall(r"\bK\d+\b", text)).union(*(_keys(part) for part in re.split(r"\s+and\s+|;\s*", text)))


QUICK_PROMPT = """\
Tell me what compounds are in these spectra, assign their signals, and quantify their molar amounts from the \
provided spectrum pictures, peak/integration tables, and reaction scheme.

Guidelines:
- Listed compounds (C1, C2, ...) come from the reaction scheme and ticked rules. Judge EVERY listed compound \
(give "Not found" and amount null when its diagnostic signals are absent).
- Optional reaction-rule ideas (K1, K2, ...), when listed below, are unchecked mechanical hypotheses. Include a K \
idea ONLY if unshared spectral signals or LC-MS ions confirm it is actually present; ignore absent ideas.
- Propose any additional compound not in C or K as a complete valid SMILES (stereocenters marked) whenever \
unassigned signals require it.
- Confidence words:
  - "Found": full unshared 1H pattern/integrals match OR two independent channels (e.g. 1H + HSQC/HMBC/COSY/13C/19F/LC-MS) agree.
  - "Likely": clear unshared signal(s) of its own in one channel.
  - "Possibly": real observed signals fit it, but it cannot be confirmed uniquely (never pad "Possibly" with absent \
candidates; if regioisomers or stereoisomers cannot be distinguished by any observed signal, join their labels as "C4/K2" in one entry).
  - "Not found": diagnostic signals are absent.
- Quantification: choose one reference compound as "unit" (1.0 mol: the internal standard if present, else the \
intended product if present, else the major organic species). Compute each present compound's molar "amount" directly \
from unshared 1H integration-region % shares divided by proton count (area_% / n_H), relative to "unit" = 1.0.

End your reply with a single JSON object in exactly this shape (and nothing after it):
{
  "findings": "2-3 sentence summary of what is in the sample and the molar balance",
  "scheme_differs": "",
  "unit": "C2",
  "compounds": [
    {
      "label": "C2",
      "name": "compound name",
      "smiles": "SMILES",
      "word": "Found",
      "amount": 1.0,
      "from": "3.81 s (3 H)",
      "why": "concise spectral evidence",
      "assignments": [{"nucleus": "1H", "shift": 3.81, "atoms": "OCH3"}]
    }
  ],
  "ruled_out": [{"compound": "C1", "bound": "<0.02 equiv, absent 9.95 ppm CHO"}],
  "ledger": [{"signal": "S1 5.30", "is": "CH2Cl2 solvent"}],
  "next_experiment": "one sentence"
}
"""

_CONFIDENCE_TO_WORD = {
    "found": "Found",
    "certain": "Found",
    "likely": "Likely",
    "probable": "Likely",
    "possibly": "Possibly",
    "possible": "Possibly",
    "not found": "Not found",
    "not_found": "Not found",
    "absent": "Not found",
}


def _norm_word(value) -> str | None:
    if not isinstance(value, str):
        return None
    return _CONFIDENCE_TO_WORD.get(value.strip().lower())


def _ik14(smiles: str | None) -> str:
    if not smiles:
        return ""
    try:
        from rdkit import Chem, rdBase
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(str(smiles))
            if mol is None:
                return ""
            return (Chem.MolToInchiKey(mol) or "")[:14]
    except Exception:
        return ""


def quick_question(controller, data: dict | None = None, view: dict | None = None) -> str:
    """Build the 1-pass multimodal prompt text (identical for API Quick and Copy-Paste)."""
    from . import quick_view, sheet

    store = controller.store
    data = data or packet(store, unexplained=False)
    if "suggestions" not in data:
        data["suggestions"] = sheet.suggestions(store)
    view = view if view is not None else quick_view.build_quick_view(store, data)

    sections: list[str] = []
    images = view.get("images") or []
    if images:
        names = ", ".join(Path(img["name"]).stem for img in images)
        sections.append(f"The attached pictures show the NMR spectra of the sample ({names}).")

    # Reaction scheme, conditions, notes, sample type, internal standard
    rxn = data.get("reaction") or {}
    scheme_lines = ["REACTION SCHEME"]
    if rxn.get("reactants"):
        scheme_lines.append("Starting materials: " + ", ".join(str(x) for x in rxn["reactants"]))
    if rxn.get("products"):
        scheme_lines.append("Intended products: " + ", ".join(str(x) for x in rxn["products"]))
    if rxn.get("reagents"):
        scheme_lines.append("Reagents: " + ", ".join(str(x) for x in rxn["reagents"]))
    if rxn.get("conditions"):
        scheme_lines.append("Conditions: " + str(rxn["conditions"]))
    if rxn.get("notes"):
        scheme_lines.append("Notes: " + str(rxn["notes"]))
    solvents = sorted({str(s.get("solvent")) for s in (data.get("spectra") or []) if s.get("solvent")})
    if solvents:
        scheme_lines.append("NMR solvent: " + ", ".join(solvents))
    sections.append("\n".join(scheme_lines))

    # Listed candidates (C1..Cn): roles & SMILES only (no noisy No-model ratios/verdicts)
    listed = data.get("listed") or []
    if listed:
        c_lines = ["LISTED COMPOUNDS (judge every entry; roles and SMILES only)"]
        for item in listed:
            role = item.get("role") or item.get("origin") or "candidate"
            name = item.get("name") or item.get("label") or ""
            smi = item.get("smiles") or ""
            c_lines.append(f"- {item['label']}: {name} [{role}]  SMILES: {smi}")
        sections.append("\n".join(c_lines))

    # Optional textbook candidate ideas (K1..Km), capped at 30
    suggestions = (data.get("suggestions") or [])[:30]
    if suggestions:
        k_lines = ["OPTIONAL REACTION-RULE IDEAS (unchecked mechanical hypotheses — include ONLY if unshared spectral evidence confirms presence)"]
        for item in suggestions:
            k_lines.append(f"- {item['label']}: {item.get('name') or item['label']}  SMILES: {item.get('smiles') or ''}")
        sections.append("\n".join(k_lines))

    # LC-MS components / typed masses when present
    lcms_runs = data.get("lcms") or []
    if lcms_runs:
        lc_lines = ["LC-MS DATA"]
        for run in lcms_runs:
            tp = run.get("timepoint") or ""
            peaks = run.get("peaks") or []
            if peaks:
                lc_lines.append(f"Run ({tp}): " + "; ".join(
                    f"RT {p['retention_time_min']:.2f} min, " + (", ".join(
                        f"m/z {ion['mz']:.1f}" + (f" ({ion['polarity']})" if ion.get("polarity") else "") for ion in p["ions"]) or "no ion")
                    for p in peaks[:25]))
        if len(lc_lines) > 1:
            sections.append("\n".join(lc_lines))

    # Raw 1H integration regions & 1D/2D peak tables
    peaks_text = (view.get("peaks_text") or "").strip()
    if peaks_text:
        sections.append("PEAK AND INTEGRATION TABLES\n" + peaks_text)

    # Lightweight physics / ROESY / MS-only summary
    extra = _quick_physics_and_roesy_section(store, data).strip()
    if extra:
        sections.append(extra)

    # Continuation context if new spectra were added since an earlier consultation
    new = _new_information(store)
    if new:
        earlier = _earlier_quick(store, new)
        named = {item["id"]: item["label"] for item in listed}
        said = [f"  {named.get(line.get('candidate_id'), line.get('label') or '?')}: {line.get('word')}"
                + (f", {line['amount']:g}" if isinstance(line.get("amount"), (int, float)) else "")
                for line in earlier.get("judged") or []]
        sections.append(QUICK_CONTINUE.format(
            added=_said_added(new["added"]), earlier="\n".join(said) or "  (none kept)",
            since=f"the analysis of {earlier['created_at'][:16]}" if earlier.get("created_at") else new.get("since") or "the earlier analysis").strip())

    sections.append(QUICK_PROMPT.strip())
    sections.append(QUICK_REQUESTS.format(most=MOST_MORE, spectra=spectra_said(data), tools=_tool_menu(data)).strip())
    return "\n\n".join(sections)


def _earlier_quick(store, new: dict) -> dict:
    """The Quick analysis a continuation builds on: the record ``new["since"]`` names, else the newest one."""
    earlier = [record for record in store.list("consultation") if record.get("two_pass")]
    return next((record for record in earlier if record["id"] == new.get("since")),
                max(earlier, key=lambda record: record.get("created_at") or "", default={}))


def quick_prepare(controller, data: dict | None = None, picture_dir=None) -> dict:
    """Prepare the 1-pass multimodal Quick payload (identical for API Quick and Copy-Paste)."""
    from . import quick_view, sheet

    store = controller.store
    started = time.monotonic()
    if data is None:
        data = packet(store, unexplained=False)
    if "suggestions" not in data:
        data["suggestions"] = sheet.suggestions(store)
    view = quick_view.build_quick_view(store, data, picture_dir=picture_dir)
    text = quick_question(controller, data=data, view=view)
    stage("quick 1-pass prepared", started)
    return {"data": data, "view": view, "text": text, "images": view.get("images") or []}


def _parse_shift_number(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def _credit_quick_assignments(store, credited_rows: list[dict], consultation_id: str, model: str) -> list[dict]:
    """Store CREDIT_KIND records from Quick's compound assignments so that the spectra show assigned signals in their compounds' colors."""
    from .assignments import _offsets, analyzed, multiplet_ranges
    from .models import timestamp

    own_sample, exps = analyzed(store)
    if not own_sample or not exps or not credited_rows:
        return []
    exp_by_nuc: dict[str, dict] = {}
    for exp in exps:
        if exp.get("dimension") == 1:
            kind = str(exp.get("kind") or exp.get("experiment_type") or "").upper()
            if kind in ("1H", "13C", "19F", "31P") and kind not in exp_by_nuc:
                exp_by_nuc[kind] = exp

    m_ranges: dict[str, list[tuple[float, float]]] = {}
    for nuc, exp in exp_by_nuc.items():
        if nuc == "1H":
            try:
                m_ranges[exp["id"]] = multiplet_ranges(store, exp["id"], own_sample)
            except Exception:
                m_ranges[exp["id"]] = []

    now = timestamp()
    kept: list[dict] = []
    seen: set[tuple[str, str, int]] = set()
    for row in credited_rows:
        cid = row.get("candidate_id")
        if not cid:
            continue
        shifts_to_add: list[tuple[str, float, str]] = []
        for a in row.get("assignments") or []:
            if not isinstance(a, dict):
                continue
            nuc = str(a.get("nucleus") or "1H").upper().strip()
            ppm = _parse_shift_number(a.get("shift"))
            if ppm is not None and nuc in exp_by_nuc:
                shifts_to_add.append((nuc, ppm, _phrase(a.get("atoms"), 60) or row.get("name") or ""))
        if not shifts_to_add and row.get("from"):
            ppm = _parse_shift_number(row["from"])
            if ppm is not None and "1H" in exp_by_nuc:
                shifts_to_add.append(("1H", ppm, _phrase(row["from"], 60)))
        for nuc, ppm, desc in shifts_to_add:
            exp = exp_by_nuc.get(nuc)
            if exp is None:
                continue
            dedup_key = (exp["id"], cid, round(ppm * 100))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            offset = _offsets(store, exp)[0]
            acquired: dict = {"positions_ppm": [ppm - offset]}
            if nuc == "1H":
                for lo, hi in m_ranges.get(exp["id"], ()):
                    if lo - 0.03 <= ppm <= hi + 0.03:
                        acquired["range"] = [lo - offset, hi - offset]
                        break
            kept.append({
                "id": _credit_id(),
                "created_at": now,
                "updated_at": now,
                "experiment_id": exp["id"],
                "candidate_id": cid,
                "acquired": acquired,
                "source_data_hash": exp.get("data_hash"),
                "by": "model",
                "atom_ids": [],
                "signal": f"{nuc} {ppm:.2f}",
                "likely": desc,
                "consultation_id": consultation_id,
                "model": model or "a pasted reply",
            })
    if kept:
        with store.transaction():
            for rec in kept:
                store.put(CREDIT_KIND, rec)
    return kept


NAMED_OPEN = ("unassigned", "unknown", "unidentified", "not assigned", "unexplained")   # a ledger line that names nothing
NAMED_SIDE = ("satellite", "sideband", "artifact", "artefact")   # one that names no compound's own signal


def _ledger_reading(store, data: dict, ledger, by_label: dict) -> tuple[list[dict], list[dict]]:
    """A Quick analysis reply's ledger ("S1 5.30": "CH2Cl2 solvent"), read for the spectra (the
    ledger named 40 to 60 signals a tube that no spectrum showed): ``(rows for _credit_quick_assignments, named)``.
    A line that names exactly one compound of ``by_label`` (label -> candidate id; those called Not found left out)
    is that compound's signal, as its own assignments are. A line that names no label ("CH2Cl2 solvent", "grease") or
    a satellite or artifact is ``named``: ``{experiment_id, ppm (before the referencing offset), source_data_hash,
    text, kind}``, ``kind`` "medium" or "artifact" as ``Session.signal_owners`` draws them. A line that says the
    signal is unassigned, or names a label that is not a compound here, marks nothing. 1D spectra only."""
    from .assignments import _offsets
    experiments = {experiment["id"]: experiment for experiment in store.list("experiment")}
    spectra = {item.get("label"): experiments.get(item.get("experiment_id")) for item in data.get("spectra") or []}
    rows, named = {}, []
    for entry in ledger if isinstance(ledger, list) else []:
        where = re.match(r"\s*(S\d+)\b(.*)", str(entry.get("signal") or "")) if isinstance(entry, dict) else None
        number = where and (re.search(r"-?\d+\.\d+", where.group(2)) or re.search(r"-?\d+", where.group(2)))
        experiment = spectra.get(where.group(1)) if where else None
        text = _phrase(entry.get("is"), 80) if where else ""
        if not number or experiment is None or experiment.get("dimension") != 1 or not text or text.lower().startswith(NAMED_OPEN):
            continue
        ppm, side = float(number.group()), any(word in text.lower() for word in NAMED_SIDE)
        said = re.findall(r"\b[A-Z]\d+\b", text)   # C1, K2, or a label the reply gave its own structure (N1)
        owners = {by_label[label] for label in said if label in by_label}
        if len(owners) == 1 and not side:
            rows.setdefault(owners.pop(), []).append({"nucleus": experiment["isotopes"][0], "shift": ppm, "atoms": text})
        elif side or not said:
            named.append({"experiment_id": experiment["id"], "ppm": ppm - _offsets(store, experiment)[0],
                          "source_data_hash": experiment.get("data_hash"), "text": text, "kind": "artifact" if side else "medium"})
    return [{"candidate_id": candidate, "assignments": given} for candidate, given in rows.items()], named


def named_signals(store) -> list[dict]:
    """What the latest Quick analysis's ledger named that is no listed compound's (``_ledger_reading``), in each
    spectrum's present referencing: ``[{experiment_id, ppm, text, kind}]``; one on data reprocessed since is left out."""
    from .assignments import _offsets
    record = next((record for record in sorted(store.list("consultation"), key=lambda record: record.get("created_at") or "", reverse=True)
                   if record.get("two_pass")), None)
    experiments = {experiment["id"]: experiment for experiment in store.list("experiment")}
    return [{"experiment_id": item["experiment_id"], "ppm": item["ppm"] + _offsets(store, experiments[item["experiment_id"]])[0],
             "text": item["text"], "kind": item["kind"]}
            for item in (record or {}).get("named") or []
            if item["experiment_id"] in experiments and experiments[item["experiment_id"]].get("data_hash") == item.get("source_data_hash")]


def quick_table(reply: str) -> dict:
    """A Quick analysis reply's object where its compounds table arrived whole (the object closed); {} for a reply
    without the table or one that stops inside it."""
    return next((value for value in _values(reply) if isinstance(value, dict) and isinstance(value.get("compounds"), list)), {})


def quick_apply(controller, reply_text: str, calls=(), session=None, weighed=None,
                asked: str | None = None, data: dict | None = None, first: str = "") -> dict:
    """Keep a Quick analysis reply on one consultation record (the same by key and by paste): each listed compound's
    word and amount, the suggestions and new structures it found, its assignments. ``first``: the reply that asked for
    measurements, when ``reply_text`` is the second call's; it stands where the second holds no answer. A reply
    without the whole compounds table (a call that failed, was declined, or stopped at its length or time limit; a
    reply pasted in part) is recorded as what it is and changes no word: the compounds a part of the table had not
    reached would read as left out, and a listed compound the table leaves out is Not found.
    """
    import math
    from types import SimpleNamespace
    from . import assignments, result_text, sheet
    from .batch import _or_none

    store = controller.store
    data = data or packet(store, unexplained=False)
    if "suggestions" not in data:
        data["suggestions"] = sheet.suggestions(store)

    replies = [reply for reply in (first, reply_text) if reply]
    stopped = {call.get("text") for call in calls if call.get("status") not in (None, "answered")}
    tables = {reply: quick_table(reply) for reply in replies if reply not in stopped}   # of the calls that ended on their own
    reply_text = next((reply for reply in reversed(replies) if tables.get(reply)), reply_text or "")
    whole = tables.get(reply_text) or {}
    answered = bool(whole)
    failed = next((call for call in calls if call.get("status") not in (None, "answered")), {})

    listed = data.get("listed") or []
    suggestions = data.get("suggestions") or []
    labels = {item["label"]: item["id"] for item in listed}
    c_by_canon = {_canonical(item.get("smiles")): item for item in listed if _canonical(item.get("smiles"))}
    c_by_ik14: dict[str, list[dict]] = {}
    for item in listed:
        k14 = _ik14(item.get("smiles"))
        if k14:
            c_by_ik14.setdefault(k14, []).append(item)

    k_by_label = {item["label"]: item for item in suggestions}
    k_by_canon = {_canonical(item.get("smiles")): item for item in suggestions if _canonical(item.get("smiles"))}

    ruled_raw = whole.get("ruled_out") if isinstance(whole.get("ruled_out"), list) else []
    ruled = [(_said_keys(item.get("compound")), _phrase(item.get("bound"), 160)) for item in ruled_raw if isinstance(item, dict)]

    def _ruled_bound(keys: set) -> str | None:
        return next((bound for said, bound in ruled if said & keys), None)

    parsed_listed: dict[str, dict] = {}
    keep_k_labels: list[str] = []
    keep_k_meta: dict[str, dict] = {}
    de_novo_items: list[dict] = []
    de_novo_meta: dict[str, dict] = {}
    seen_denovo: set[str] = set()
    unit_raw = str(whole.get("unit") or "").strip()

    for entry in whole.get("compounds") or []:
        if not isinstance(entry, dict):
            continue
        word = _norm_word(entry.get("word")) or _norm_word(entry.get("confidence"))
        if word is None:
            continue
        raw_label = str(entry.get("label") or "").strip()
        name = _phrase(entry.get("name"), 120) or raw_label
        raw_smi = str(entry.get("smiles") or "").strip()
        canon = _canonical(raw_smi) if raw_smi and "*" not in raw_smi else None
        amt = entry.get("amount")
        amount = float(amt) if isinstance(amt, (int, float)) and not isinstance(amt, bool) and math.isfinite(amt) and amt >= 0 else None
        why = _phrase(entry.get("why"), 160) or _phrase(entry.get("from"), 80) or word
        frm = _phrase(entry.get("from"), 80)
        asgns = entry.get("assignments") if isinstance(entry.get("assignments"), list) else []

        # 1. Handle joined isomer labels like "C4/C5"
        members = [m.strip() for m in raw_label.split("/") if m.strip()]
        if len(members) > 1 and all(m in labels for m in members):
            together = f"together with {', '.join(members)}" + (f": {amount:.2g} for the set" if amount is not None else "")
            for m in members:
                if m not in parsed_listed:
                    parsed_listed[m] = {
                        "label": m, "word": word, "amount": None, "why": f"{why} ({together})",
                        "not_its_own": [], "set": members, "set_amount": amount,
                        **({"from": frm} if frm else {}), "assignments": asgns, "name": name,
                    }
            continue

        # 2. Match listed C1..Cn by label, canonical SMILES, or unique ik14
        matched_c = None
        if raw_label in labels:
            matched_c = next((it for it in listed if it["label"] == raw_label), None)
        elif canon and canon in c_by_canon:
            matched_c = c_by_canon[canon]
        elif canon:
            ik = _ik14(canon)
            if ik and len(c_by_ik14.get(ik, ())) == 1:
                matched_c = c_by_ik14[ik][0]

        if matched_c is not None:
            lbl = matched_c["label"]
            if lbl not in parsed_listed:
                parsed_listed[lbl] = {
                    "label": lbl, "word": word, "amount": None if word == "Not found" else amount,
                    "why": why, "not_its_own": [], **({"from": frm} if frm else {}),
                    "assignments": asgns, "name": name or matched_c.get("name") or lbl,
                }
            continue

        # Absent non-listed entries are never promoted onto the table
        if word == "Not found":
            continue

        # 3. Match waiting K1..Km suggestion
        matched_k = None
        if raw_label in k_by_label:
            matched_k = k_by_label[raw_label]
        elif canon and canon in k_by_canon:
            matched_k = k_by_canon[canon]

        if matched_k is not None:
            klbl = matched_k["label"]
            if _ruled_bound(_keys(matched_k.get("name"), matched_k.get("smiles"), klbl)) is None:
                if klbl not in keep_k_meta:
                    keep_k_labels.append(klbl)
                    keep_k_meta[klbl] = {
                        "label": klbl, "word": word, "amount": amount, "why": why,
                        "not_its_own": [], **({"from": frm} if frm else {}),
                        "assignments": asgns, "name": name or matched_k.get("name") or klbl,
                        "smiles": matched_k.get("smiles") or canon or "",
                    }
            continue

        # 4. De novo proposed structure
        if canon and canon not in seen_denovo and _ruled_bound(_keys(name, canon, raw_label)) is None:
            seen_denovo.add(canon)
            de_novo_items.append({
                "smiles": canon, "name": name or canon, "explains": why,
                "forms_by": "", "confirm_by": "", "shifts": frm, "lc_peaks": [],
            })
            de_novo_meta[canon] = {
                "label": raw_label or name or canon, "word": word, "amount": amount, "why": why,
                "not_its_own": [], **({"from": frm} if frm else {}),
                "assignments": asgns, "name": name or canon, "smiles": canon,
            }

    # Explicitly mark omitted/ruled-out listed compounds as Not found so noisy No-model guesses never leak through
    for item in listed if answered else []:
        lbl = item["label"]
        if lbl not in parsed_listed:
            bound = _ruled_bound(_keys(item.get("name"), item.get("smiles"), lbl))
            parsed_listed[lbl] = {
                "label": lbl, "word": "Not found", "amount": None,
                "why": f"ruled out: {bound}" if bound else "absent in spectra",
                "not_its_own": [], "assignments": [], "name": item.get("name") or lbl,
            }

    # Build outcome & call metadata
    counted = [call for call in calls if call.get("input_tokens") is not None]
    costs = [price(call["input_tokens"], call["output_tokens"], call.get("model"), call.get("cache_write") or 0,
                   call.get("cache_read") or 0) for call in counted]
    dollars = sum(costs) if costs and None not in costs else None   # a model without prices: not known, never $0.00
    call_lines = [_call_line(number, call) for number, call in enumerate(calls, 1)]
    extra = {
        "ruled_out": ruled_raw,
        "ledger": whole.get("ledger") if isinstance(whole.get("ledger"), list) else [],
        "next_experiment": _phrase(whole.get("next_experiment"), 400),
        "more_requests": more_requests(first),
        "keep": keep_k_labels,
        "replies": replies,
        "calls": call_lines,
    }
    new = _new_information(store)
    if new:   # a continuation: the earlier record stays, this one refers to it and says what changed
        extra["continues"] = _earlier_quick(store, new).get("id")
        extra["new_information"] = new
        extra["changed"] = [str(entry.get("label")) for entry in whole.get("compounds") or []
                            if isinstance(entry, dict) and entry.get("change") == "changed"]
    outcome = {
        "status": "answered" if answered else failed.get("status") or "unreadable",
        "text": reply_text,
        "structures": de_novo_items,
        "rejected": [],
        "lc_dropped": [],
        "findings": _phrase(whole.get("findings"), 600),
        "scheme_differs": _phrase(whole.get("scheme_differs"), 300),
        "experiments": [],
        "judged": [{k: v for k, v in row.items() if k not in ("assignments", "name")} for row in parsed_listed.values()],
        "labels": labels,
        "look": 1,
        "two_pass": extra,
        "signals": [],
        "calls": call_lines,
        "model": next((call.get("model") for call in calls if call.get("model")), None),
        "seconds": sum(call.get("seconds") or 0. for call in calls) or None,
        "input_tokens": sum(call["input_tokens"] + (call.get("cache_write") or 0) + (call.get("cache_read") or 0)
                            for call in counted) if counted else None,
        "output_tokens": sum(call["output_tokens"] or 0 for call in counted) if counted else None,
        "dollars": dollars,
        "message": _phrase(whole.get("findings"), 300) or ("Quick analysis complete." if answered else failed.get("message")
                                                            or "The reply held no complete compounds table; nothing was changed."),
    }

    # Never drop de novo structures that the multimodal LLM explicitly judged Found/Likely
    if weighed is None:
        weighed = {"kept": list(de_novo_items), "dropped": [], "checked": False, "why": ""}

    own_sample = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    screen = (assignments.current_screen(store)
              or next((s for s in store.newest("spectral-screen") if s.get("sample_id") == own_sample), None)
              or next(store.newest("spectral-screen"), {}))
    rule = {row["candidate_id"]: result_text.result(row, None, screen.get("fragments"))[0] for row in screen.get("results", [])}

    holder = session or SimpleNamespace(controller=controller, add_structures=lambda items: [_or_none(controller, item) for item in items])
    added_denovo = suggest(holder, outcome, asked or "", weighed=weighed)
    kept_k = _keep_suggestions(controller, keep_k_labels, session, suggestions)
    added = list(added_denovo) + list(kept_k.values())

    # Resolve unit_id across C1..Cn, promoted K1..Km, and newly added de novo compounds
    all_cands = store.list("candidate")
    cand_by_canon = {_canonical(c.get("smiles")): c["id"] for c in all_cands if c.get("included", True) and _canonical(c.get("smiles"))}
    unit_id = None
    if unit_raw in labels:
        unit_id = labels[unit_raw]
    elif unit_raw in kept_k:
        unit_id = kept_k[unit_raw]
    elif unit_raw:
        u_canon = _canonical(unit_raw) if "*" not in unit_raw and " " not in unit_raw else None
        if u_canon and u_canon in cand_by_canon:
            unit_id = cand_by_canon[u_canon]
        else:
            u_low = unit_raw.casefold()
            for c in all_cands:
                if c.get("included", True) and (str(c.get("name") or "").casefold() == u_low or u_low in _keys(c.get("name"), c.get("smiles"))):
                    unit_id = c["id"]
                    break
    if unit_id is None:
        # Fallback: pick the compound with amount == 1.0
        for lbl, row in parsed_listed.items():
            if row.get("amount") == 1.0 and lbl in labels:
                unit_id = labels[lbl]
                break

    # Build authoritative judged lines for ALL listed, promoted K, and added de novo compounds
    changes = {str(entry.get("label")): entry["change"] for entry in whole.get("compounds") or []
               if isinstance(entry, dict) and entry.get("change") in ("changed", "unchanged")}
    final_judged: list[dict] = []
    credited_rows: list[dict] = []
    for item in listed if answered else []:
        lbl = item["label"]
        row = parsed_listed[lbl]
        cid = item["id"]
        j = {k: v for k, v in row.items() if k not in ("assignments", "name")}
        j["candidate_id"] = cid
        if changes.get(lbl):
            j["change"] = changes[lbl]
        j["rule"] = rule.get(cid, "")
        if unit_id and (j.get("amount") is not None or j.get("set_amount") is not None):
            j["per_id"] = unit_id
        final_judged.append(j)
        if row["word"] != "Not found":
            credited_rows.append({"candidate_id": cid, "name": row.get("name"), "from": row.get("from"), "assignments": row.get("assignments")})

    for klbl, cid in kept_k.items():
        row = keep_k_meta.get(klbl)
        if not row:
            continue
        j = {k: v for k, v in row.items() if k not in ("assignments", "name", "smiles")}
        j["candidate_id"] = cid
        j["rule"] = ""
        if unit_id and j.get("amount") is not None:
            j["per_id"] = unit_id
        final_judged.append(j)
        credited_rows.append({"candidate_id": cid, "name": row.get("name"), "from": row.get("from"), "assignments": row.get("assignments")})

    cand_by_id = {c["id"]: c for c in all_cands}
    for cid in added_denovo:
        c = cand_by_id.get(cid)
        canon = _canonical((c or {}).get("smiles"))
        row = de_novo_meta.get(canon) if canon else None
        if not row:
            continue
        j = {k: v for k, v in row.items() if k not in ("assignments", "name", "smiles")}
        j["candidate_id"] = cid
        j["rule"] = ""
        if unit_id and j.get("amount") is not None:
            j["per_id"] = unit_id
        final_judged.append(j)
        credited_rows.append({"candidate_id": cid, "name": row.get("name"), "from": row.get("from"), "assignments": row.get("assignments")})

    by_label = {**labels, **kept_k, **{de_novo_meta[canon]["label"]: cid for cid in added_denovo
                                         for canon in [_canonical((cand_by_id.get(cid) or {}).get("smiles"))] if canon in de_novo_meta}}
    absent = {line["label"] for line in final_judged if line["word"] == "Not found"}
    ledger_rows, named = _ledger_reading(store, data, extra["ledger"], {label: cid for label, cid in by_label.items() if label not in absent})
    credited_rows += ledger_rows   # after each compound's own assignments, which stand where both speak of a shift

    with controller.lock, store.transaction():
        record = store.list("consultation")[-1]
        rec_id = record["id"]
        store.put("consultation", dict(record, judged=final_judged, named=named))

    _credit_quick_assignments(store, credited_rows, rec_id, outcome.get("model") or "a pasted reply")

    if session is not None and hasattr(session, "analysis_recorded"):
        session.analysis_recorded()

    names = {c["id"]: c.get("name") or c.get("smiles") or c["id"] for c in store.list("candidate")}
    compounds_out = [
        {"id": j["candidate_id"], "name": names.get(j["candidate_id"], j["label"]),
         "word": j["word"], "amount": j["amount"] if j.get("amount") is not None else j.get("set_amount"),
         "source": SOURCE_REPLY, "set": j.get("set") or []}
        for j in final_judged
    ]
    return {"added": added, "compounds": compounds_out, **extra, "seconds": outcome["seconds"],
            "dollars": outcome["dollars"], "statuses": [call.get("status") for call in calls] or ["answered"]}


def two_pass(controller, key, client=None, session=None, analysed=None, cancelled=lambda: False) -> dict | None:
    """Quick analysis with the LLM by key: one call with the spectrum pictures, the peak and integration tables, the
    scheme and the app's suggestions (``quick_prepare``), whose reply is the answer. Where the reply names measurements
    that would change a word (``more_requests``) the app makes them and a second call, the same conversation's next
    turn, answers again; never a third. Kept by ``quick_apply``, as a pasted reply is.

    The event given after ``session`` is set once the app's own analysis has ended; None when it has. The question is built after
    it, so the app's suggestions are in the one question. ``cancelled()`` stops the call on its way; once it is true
    nothing more is sent or kept, and None is returned."""
    import base64
    from . import workspace
    store = controller.store
    while analysed is not None and not analysed.wait(.2) and not cancelled():
        pass
    if cancelled():
        return None
    started = time.monotonic()
    made = workspace.quick_ahead(store) or quick_prepare(controller)   # made after the last analysis, while unchanged
    data, text1 = made["data"], made["text"]
    labels = {item["label"]: item["id"] for item in data["listed"]}
    listed = [item["smiles"] for item in data["listed"]]
    pictures = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(image["bytes"]).decode("ascii")}}
                for image in made["images"]]
    asked = {"role": "user", "content": pictures + [{"type": "text", "text": text1}]}

    def call(question, messages):
        return Consultation(question, key, listed, QUICK_S, client, labels=labels, runs=data["lcms"], effort=QUICK_EFFORT,
                            model=QUICK_MODEL, messages=messages).result(cancelled)
    prepared = [time.monotonic() - started]   # the app's seconds before each call: its question built, its measurements made
    calls, questions = [call(text1, [asked])], [text1]
    reply = calls[0].get("text") or ""
    if more_requests(reply) and not cancelled():   # it named a word a measurement may change: one more call, never a third
        mark = time.monotonic()
        text2 = quick_second(controller, reply, data)
        prepared.append(time.monotonic() - mark)
        calls.append(call(text2, [asked, {"role": "assistant", "content": reply}, {"role": "user", "content": text2}]))
        questions.append(text2)
    if cancelled():
        return None
    calls = [dict(one, prepared_seconds=round(spent, 1), asked_chars=len(question))
             for one, spent, question in zip(calls, prepared, questions)]
    kept = quick_apply(controller, calls[-1].get("text") or "", calls=calls, session=session, asked="\n\n".join(questions),
                       data=data, first=reply if len(calls) == 2 else "")
    return dict(kept, seconds=time.monotonic() - started, questions=questions)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["maps"]:
        raise SystemExit(_maps_main(sys.argv[2:]))
