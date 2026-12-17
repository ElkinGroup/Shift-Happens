"""The result line of each compound: one word, and the signal that decided it.

The logic is the unique-signal rule (``screening_workflow._distinguish``), the NMR verdict
(``lcms.nmr_supports``) and the 19F evidence (``fluorine_evidence.judge``); this module only words them. States: ``found``, ``apart`` (cannot be told apart from
another listed compound), ``tentative`` (its own signal lies only near the predicted position, too few of its
signals have a peak, or a ¹H spectrum is all there is), ``not_found`` and ``not_checked`` (no prediction to compare).
"""
from __future__ import annotations

import re

from .lcms import case_clues, nmr_supports
from .screening_workflow import pattern_position

AUTO_NAME = re.compile(r"Candidate \d+")   # the name a structure gets when it is listed without one (analysis.add_structure)
ORIGIN_LABEL = {"by mechanism": "by mechanism", "assembled from signals": "built from open signals",
                "pooled": "from another reaction of the batch", "suggested by the app": "suggested by the app",
                "suggested by the consultation": "suggested by the consultation"}


def label(candidate: dict) -> str:
    """A structure's name as the chemist reads it: its own name; one listed without a name ("Candidate 11") reads as
    its formula and where it came from in brackets ("C15H14N2 (by mechanism)"; a comma read as another item in a list),
    in the story, the found lists, the bank and the flask."""
    name = (candidate.get("name") or "").strip()
    if name and not AUTO_NAME.fullmatch(name):
        return name
    formula = candidate.get("formula") or ""
    if not formula and candidate.get("smiles"):
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        molecule = Chem.MolFromSmiles(candidate["smiles"])
        formula = CalcMolFormula(molecule, separateIsotopes=True) if molecule is not None else ""
    if not formula:
        return name or candidate.get("smiles") or candidate.get("id") or ""
    origin = ORIGIN_LABEL.get(candidate.get("origin") or "", "")
    return f"{formula} ({origin})" if origin else formula

# The one scale of result words: every caller (the window, the report, the batch) reads these, so a word
# is renamed here alone. The rule's scale is Found / Possibly / Not found, Not checked outside it;
# "Likely" only as the consultation's judged reading gives it (consult.JUDGED_STATES files it under tentative and shows
# the reply's own word). The keys are the states the verdict gives, which the rest of the app reads: tentative (one kind
# of evidence of its own, or a fit), lcms (its mass only) and apart (it fits, but every signal it has is shared, or it
# is a member of a look-alike set, whose set carries the word) all read Possibly; the reason names the basis.
WORDS = {"found": "Found", "tentative": "Possibly", "lcms": "Possibly (mass only)", "apart": "Possibly",
         "not_found": "Not found", "not_checked": "Not checked"}
ORDER = list(WORDS)   # the order of the compound list, strongest word first
# each word inside a sentence ("3 found, 2 possibly there")
PHRASES = {"found": "found", "tentative": "possibly there", "lcms": "possibly there (mass only)",
           "apart": "sharing every signal", "not_found": "not found", "not_checked": "not checked"}
# What each word means, for the key under a drawing or a table.
MEANING = {"found": "enough of its predicted signals have a peak in an HSQC, ¹³C or COSY spectrum, one of them a signal no other listed compound explains, or it alone explains a set of ¹⁹F signals, or with a ¹H spectrum alone a multiplet of a type no other listed compound predicts there, its other signals agreeing in area",
           "tentative": "one kind of evidence of its own, or it fits but every signal it has is shared: the reason says which",
           "lcms": "its mass is seen in the LC-MS run (a parent ion, or an in-source fragment of a group it has), at least two ions of it agreeing, and the NMR spectra cannot show it at the amount present",
           "apart": "it fits, but every signal it could show is shared with other listed compounds, or it is one of a look-alike set",
           "not_found": "its own signals have no peak, or a fluorine of it has no ¹⁹F signal where its kind lies",
           "not_checked": "it has no predicted shifts to compare, or no spectrum here can show it"}
# Plain sentences for the reasons the ranking gives for leaving a compound out.
LEFT_OUT = {"No completed compatible prediction": "It has no predicted shifts in the solvent of this spectrum.",
            "No eligible acquired 1D trace matches the predicted nuclei": "No spectrum here covers the nuclei its shifts were predicted for.",
            "No expected shifts inside an eligible acquired 1D window": "None of its predicted signals lies inside the measured range."}


def speaks_for(row):
    """Whether a spectrum speaks for the compound: a signal of its own is seen or near, or it shares all its signals
    with a listed compound, or the ¹H fit needs it, or a ¹H multiplet of its own type is seen (``claims``). A later tube's amounts are measured for these compounds
    (``tubes.gather``); this is a rule about what to integrate, not a result word."""
    distinct = (row or {}).get("distinct")
    if distinct:   # an alternative of a better-established compound leaves that compound's signals to it
        return distinct["status"] in ("found", "unclear") or distinct["status"] == "indistinguishable" and not (
            distinct.get("alternative_of") or distinct.get("outranked"))
    # a 1H spectrum alone: the fit needs it, or a multiplet of its own type is seen (claims)
    return ((row or {}).get("mixture_fit") or {}).get("call") == "present" or ((row or {}).get("claims") or {}).get("basis", "").startswith("own type")


def counts(row):
    """What a result rests on, as one short line that says what each number counts.

    "5 of 6 predicted signals seen", or with only a ¹H spectrum "5 of 6 predicted ¹H signals have a peak nearby · the
    ¹H fit needs it: 14–26% of the fitted mixture". The share is the compound's part
    of the mixture of listed compounds that the fit puts on the spectrum, with its range over the fits that explain
    the spectrum almost as well. None of these is a probability: the app has no calibrated confidence.
    """
    if not row or not row.get("eligible"):
        return ""
    parts, distinct, pattern, fit = [], row.get("distinct") or {}, row.get("pattern") or {}, row.get("mixture_fit") or {}
    accepted = distinct.get("fit")
    if accepted:
        parts.append(f"{accepted['seen']} of {accepted['signals']} {'measured' if accepted.get('measured') else 'predicted'} signals seen")
    elif pattern.get("total"):
        kind = "¹³C" if pattern.get("kind") == "13C" else pattern.get("kind")
        parts.append(f"{kind}: {pattern['matched']} of {pattern['total']} predicted signals have a peak")
    if distinct and not accepted:
        left = [(len(distinct.get(key) or []), word) for key, word in (("seen", "seen"), ("near", "only near"), ("missing", "missing"))]
        if any(count for count, _ in left):
            parts.append("signals no found compound takes: " + ", ".join(f"{count} {word}" for count, word in left if count))
    if not distinct and not pattern and row.get("total_group_count"):
        parts.append(f"{row.get('matched_group_count', 0)} of {row['total_group_count']} predicted ¹H signals have a peak nearby")
    if fit.get("call") in ("present", "undetermined"):
        parts.append(("the ¹H fit needs it: " if fit["call"] == "present" else
                      "the ¹H fit explains the spectrum with or without it: ")
                     + f"{100 * fit['low']:.0f}–{100 * fit['high']:.0f}% of the fitted mixture")
    elif fit.get("call") == "absent":
        parts.append("the ¹H fit gives it under 5% of the fitted mixture")
    return " · ".join(parts)


def _places(items):
    """Where signals are: the observed peak of a seen one (``peak``), else the predicted position."""
    return ", ".join(f"{'¹³C' if item['kind'] == '13C' else item['kind']} {pattern_position(item['kind'], item.get('peak') or item['position'])}"
                     for item in items[:2]) + " ppm"


def _listed(names):
    return ", ".join(names[:2]) + (f" and {len(names) - 2} more" if len(names) > 2 else "")


def own_fragments(fragments, candidate_id):
    """Texts of the fragments the spectra establish that this compound alone holds."""
    held = (fragments or {}).get("by_fragment", {})
    return [fragment["text"] for fragment in (fragments or {}).get("fragments", []) if held.get(fragment["id"]) == [candidate_id]]


# The word resolved multiplets of its own give with a 1H spectrum alone: the scheme's compounds and the standard
# read Found on at least two resolved multiplets of their own, the rules' and a consultation's proposals Tentative;
# and (claims) any compound with a multiplet of its own type whose areas agree reads claims.WORD (Found).


def _multiplets_text(test):
    return ", ".join(f"{item['ppm']:.2f} ({item['category']}" + (f", J = {', '.join(f'{j:.1f}' for j in item['couplings_hz'])} Hz" if item["couplings_hz"] else "")
                     + f", {item['hydrogens']} H)" for item in test["multiplets"][:3])


def _proton_only(fit, own, partners, resolved=None, claim=None):
    """State and reason for a compound when the sample has no HSQC, ¹³C or COSY spectrum.

    ``fit`` is the row's ``mixture_fit`` (``call``: present, undetermined or absent; ``low`` and ``high``: the range
    of its share among the listed compounds) or None; ``own`` the fragments only this compound holds (resolved
    multiplets such as a 16.0 Hz doublet); ``partners`` the names of the compounds the fit cannot separate it from.

    A ¹H spectrum alone gives "found" for a multiplet of its own type with agreeing areas (``claims``)
    and for a scheme compound's resolved multiplets; otherwise tentative (Possibly) when a
    signal of its own is seen or the fit needs it; apart (Possibly) when it fits but every signal is shared (a member of a look-alike set is the set's, ``_other_spectra``); not found when its
    signals are not there.
    """
    call, confirm = (fit or {}).get("call"), " An HSQC or ¹³C spectrum would confirm it."
    if (claim or {}).get("basis") == "own type":   # claims: a multiplet of its own type, areas agreeing
        from .claims import WORD, reason
        return WORD, reason(claim) + ("" if WORD == "found" else confirm)
    if (claim or {}).get("basis") == "own type, areas not compared" and call != "present":
        from .claims import reason
        return "tentative", reason(claim) + confirm
    if (resolved or {}).get("passed"):   # screening_workflow.resolved_multiplets
        if resolved.get("drawn"):
            return "found", f"Multiplets of its own are seen, their integrals in the ratio of their hydrogens: {_multiplets_text(resolved)}."
        return "tentative", (f"Multiplets of its own are seen, their integrals in the ratio of their hydrogens: {_multiplets_text(resolved)}. "
                             "It is a proposal, not a compound of the scheme: from a 1H spectrum alone, Possibly." + confirm)
    if own:
        return "tentative", f"Its own signal is seen: {own[0].rstrip('.')}." + confirm
    if call == "present":
        return "tentative", "The ¹H fit needs it to explain the spectrum, and a ¹H spectrum alone cannot confirm it. An HSQC or ¹³C spectrum would."   # says what it rests on and why only Possibly: no "Possibly, on" prefix
    if call == "absent":
        return "not_found", "Its signals are missing from the ¹H spectrum, or far too small."
    if call == "undetermined":
        return "apart", (f"It fits, but every signal it has is shared with {_listed(partners)}." if partners
                         else "It fits, but every signal it has is shared with the other listed compounds.")
    return "not_checked", "The ¹H spectrum could not be fitted. An HSQC or ¹³C spectrum would settle this."


LARGE_SET = 5   # a look-alike set of more members is named by its first few, the full list on expand


def counted(states, among=("found", "tentative", "apart")) -> list[str]:
    """How many compounds carry each word, as a line says it ("2 found", "3 possibly there"): ``states`` a Counter of
    result states. States sharing a word (tentative and apart are both Possibly) are counted once together, under
    the phrase of the first of them in ``among``."""
    totals = {}
    for state in among:
        first = next(other for other in among if WORDS[other] == WORDS[state])
        totals[first] = totals.get(first, 0) + states.get(state, 0)
    return [f"{count} {PHRASES[state]}" for state, count in totals.items() if count]


def group_word(group, names=None, listed=None) -> tuple[str, str]:
    """(state, reason) of a look-alike set of a 1H spectrum alone (``screen["mixture_fit"]["groups"]``): the word belongs
    to the set, not to its members, which read "In a set". Never above what the 1H fit gives
    one compound: Possibly. A set of more than ``LARGE_SET`` names the intended product (when it is a member) and the
    two others with the largest share; ``listed``: how many compounds are listed, to say when the set is most of them."""
    members = [(names or {}).get(identifier, identifier) for identifier in group["members"]]
    if len(members) > LARGE_SET:
        lead = [members[0]] if group.get("product") else []
        rest = members[len(lead):]
        named = (f"{lead[0]} or one of {len(rest)} look-alikes: " if lead else f"one of {len(rest)} look-alikes: ") + (
            f"{rest[0]}, {rest[1]} and {len(rest) - 2} others")
    else:
        named = ", ".join(members[:-1]) + f" or {members[-1]}" if len(members) > 2 else " or ".join(members)
    little = " This spectrum alone separates little here." if listed and len(members) * 2 > listed else ""
    if group.get("call") == "present":
        return "tentative", (f"One of these {len(members)} is there: {named[0].upper()}{named[1:]}. The ¹H spectrum needs between {group['low']:.0%} "
                             f"and {group['high']:.0%} of the mixture from them together and cannot say which; a compound not "
                             f"listed could also hold these signals.{little} An HSQC or ¹³C spectrum would tell them apart.")
    return "apart", f"It fits, but every signal of these is shared with one another or other listed compounds: {named}.{little}"


EXCLUDES_BELOW = .10   # a spectrum that shows the compound only above this share of its reference does not exclude it


def speaks_for_it(row) -> list[str]:
    """What other evidence speaks for a compound one of whose own signals is missing: a predicted signal seen, a 1H
    fit that needs it or fits it, a multiplet of its type, a 19F or 31P signal of its kind, or its mass in the LC-MS run."""
    row = row or {}
    distinct, fit = row.get("distinct") or {}, row.get("mixture_fit") or {}
    said = []
    seen = distinct.get("seen") or []
    # When 1H fit proves the compound absent, a single coincidental 13C or COSY peak in a crowded crude is not enough to rescue it.
    if seen and not (fit.get("call") == "absent" and len(seen) == 1 and seen[0].get("kind") in ("13C", "COSY")):
        kinds = sorted({item["kind"] for item in seen})
        said.append(f"{len(seen)} of its predicted signal{'s' if len(seen) > 1 else ''} {'have' if len(seen) > 1 else 'has'} a peak ({', '.join(kinds)})")
    if fit.get("call") == "present":
        said.append("the 1H fit needs it to explain the spectrum")
    elif fit.get("call") == "undetermined":
        said.append("its 1H signals fit, shared with other compounds")
    if any(claim.get("how") in ("type and shift", "collapsed") for claim in (row.get("claims") or {}).get("items") or []):
        said.append("a 1H multiplet of its type is where it is predicted")
    if (row.get("fluorine") or {}).get("signals"):
        said.append("19F signals of its kind are seen")
    if (row.get("phosphorus") or {}).get("signals"):
        said.append("31P signals of its kind are seen")
    if row.get("lcms_overruled") or row.get("lcms_seen") or (row.get("lcms_case") or {}).get("seen"):
        said.append("its mass is seen in the LC-MS run")
    return said


def _tolerant(row, state, reason, names=None):
    """The rule is tolerant: nothing that is possible is listed as Not found, and the model decides among what is
    possible. Not found stands only where the compound is excluded: an own signal is missing from a spectrum that shows
    it down to ``EXCLUDES_BELOW`` of its reference, and nothing else speaks for it; its reason states the bound. A
    compound with evidence for it, or missing only from a spectrum too insensitive to show it, is Possibly, its reason
    saying why. A fluorine type with no 19F signal in its range, and a medium compound looked for at its lines, stand."""
    if (state != "not_found" or not row or (row.get("distinct") or {}).get("fluorine") or row.get("medium_taken") or row.get("family")
            or (row.get("fluorine") or {}).get("status") in ("not_found", "ruled_out")):   # a fluorine type with no 19F signal in its range
        return state, reason
    floor = (row.get("distinct") or {}).get("floor")
    first = reason.split(". ")[0].rstrip(".")
    speaks = speaks_for_it(row)
    if speaks:
        return "tentative", (f"Not seen in one kind of data and seen in another: {first[0].lower()}{first[1:]}, but "
                             f"{'; '.join(speaks)}. Not excluded" + (f" ({floor['sentence'].rstrip('.')})" if floor else "") + ".")
    fit = row.get("mixture_fit") or {}
    # If the 1H spectrum itself excludes the compound down to <= EXCLUDES_BELOW (e.g., <2%), keep Not found even if 13C/HSQC is insensitive.
    if fit.get("call") == "absent" and fit.get("high") is not None and fit["high"] <= EXCLUDES_BELOW:
        return state, f"{reason.rstrip()} At most {100 * fit['high']:.1f} % of the fitted mixture."
    if floor and floor.get("least_fraction") is not None and floor["least_fraction"] > EXCLUDES_BELOW:
        return "tentative", (f"Not seen in a spectrum too insensitive to show it: {first[0].lower()}{first[1:]}. "
                             f"{floor['sentence']} Not excluded below that.")
    if row.get("distinct") and not floor:
        return "tentative", (f"{first}. How much of it that spectrum could miss is not known, so it is not excluded.")
    if floor and floor["sentence"].rstrip(".") not in reason:   # excluded: the reason states the bound
        return state, f"{reason.rstrip()} {floor['sentence']} At most about that much of it is there."
    if floor:   # the rule's sentence already states the floor
        return state, reason
    fit = row.get("mixture_fit") or {}
    if not row.get("distinct") and fit.get("high") is not None:
        return state, f"{reason.rstrip()} At most {100 * fit['high']:.1f} % of the fitted mixture."
    return state, reason


def result(row, names=None, fragments=None):
    """``_result`` with what the row's shifts are: reference environments alone (``fallback_only``), or the envelope of
    the stereoisomers of a structure drawn without its stereochemistry (``stereo_isomers``)."""
    ruled = _result(row, names, fragments)
    state, reason = _tolerant(row, *ruled, names)
    if state == "tentative" and ruled[0] == "tentative":   # the word no longer says what it rests on: the reason does
        basis = _basis(row, fragments)
        if basis:
            reason = f"Possibly, on {basis}: {reason[0].lower()}{reason[1:]}"
    notes = []
    if (row or {}).get("fallback_only"):   # HOSE values alone: the NMR gives no word either way
        seen = row.get("lcms_seen") or (row.get("distinct") or {}).get("mass_partner")
        if seen and seen.get("sentence"):
            state, reason = "lcms", seen["sentence"]
        elif seen:
            when = f" at {seen['retention_time_min']:.2f} min" if seen.get("retention_time_min") is not None else ""
            state, reason = "lcms", f"Seen by LC-MS: its mass is seen{when}."
        else:
            state, reason = "not_checked", "These spectra do not judge it."
        notes.append("No model could predict its shifts, and reference environments alone (nmrshiftdb2) are too far off "
                     "to say whether its signals are there or not.")
    isomers = (row or {}).get("stereo_isomers")
    if isomers:   # judged as its best-fitting stereoisomer; the name is not given: predicted shifts can prefer the wrong one
        decides = ("the coupling between its vinyl protons decides which" if any("/" in smiles or "\\" in smiles for smiles in isomers["isomers"])
                   else "a NOESY or its 1H couplings decide which")
        notes.append(f"Its stereochemistry is not drawn, and these data do not decide it: {decides}.")
    return state, " ".join([reason.rstrip(), *notes]).strip() if notes else reason


BASIS = {"own 2D": "an HSQC cross-peak of its own", "own 13C lines": "two ¹³C lines of its own",
         "COSY or HMBC": "a COSY or HMBC cross-peak of its own, its other signals only near",
         "near": "its signals near peaks, not on them"}


def _basis(row, fragments=None) -> str:
    """What a Possibly rests on, when it is evidence of its own or a near fit; empty where the reason already says it
    (every signal shared, a form's or a set's word)."""
    row = row or {}
    distinct = row.get("distinct") or {}
    if row.get("family") or row.get("lcms_seen"):
        return ""
    if not distinct:   # a 1H spectrum alone
        if (row.get("resolved_multiplets") or {}).get("passed"):
            return "resolved multiplets of its own"
        if own_fragments(fragments, row.get("candidate_id")):
            return "a fragment of its own"
        return ""   # the fit's own reason already says it rests on the ¹H fit
    if distinct.get("fluorine"):   # the 19F sentence leads, and says the spectra disagree
        return ""
    if distinct.get("stated"):
        return "shifts the consultation stated"
    if distinct["status"] == "indistinguishable":
        return ""
    if distinct["status"] != "unclear":
        return "a signal of its own, too few of the others seen"
    if row.get("library"):
        return "shifts measured in an earlier analysis"
    return BASIS.get(distinct.get("basis"), "")


def _result(row, names=None, fragments=None):
    """(state, reason) for one screening row; ``names`` maps candidate ids to compound names.

    Where the ¹⁹F spectrum decided the state (``row["distinct"]["fluorine"]``, ``screening_workflow._fluorine``) its
    sentence leads, followed by what the other spectra said before it; a compound ruled out on ¹⁹F gets its sentence
    alone, since it took no part in the other comparisons. Otherwise what the 19F spectrum says of the compound
    (``row["fluorine"]["text"]``) is added to the reason. What the ³¹P spectrum says (``row["phosphorus"]["text"]``,
    evidence only: ``screening_workflow._phosphorus``) is always added.
    """
    taken = (row or {}).get("medium_taken")   # screening_workflow._medium_taken: a reaction solvent removed as the medium
    if taken:   # taken away as the medium (found), or looked for at its lines and not seen there
        return taken.get("state", "found"), taken["sentence"]
    family = (row or {}).get("family")   # screening_workflow._fold_families: one compound with its forms or twins
    if family:
        return family["state"], family["reason"]
    together = (row or {}).get("fluorine_and_mass")   # screening_workflow._lcms_partner: a 19F set and the mass
    if together:
        return "found", together["sentence"]
    seen = (row or {}).get("lcms_seen")
    if seen:   # LC-MS an equal partner; the NMR spectra are silent on it, not against it
        return "lcms", seen["sentence"]
    state, reason = _nmr(row, names, fragments)
    phosphorus = ((row or {}).get("phosphorus") or {}).get("text")
    if phosphorus:
        reason = f"{reason} {phosphorus}"
    over = (row or {}).get("lcms_overruled")   # its mass is seen, and an NMR signal of its own is missing: NMR decides
    return (state, f"{reason} {over['sentence']}") if over and state == "not_found" else (state, reason)


def _nmr(row, names=None, fragments=None):
    """(state, reason) from the NMR spectra and the 19F evidence alone."""
    distinct = (row or {}).get("distinct") or {}
    decided = distinct.get("fluorine")
    if not decided:
        state, reason = _other_spectra(row, names, fragments)
        fluorine = (row or {}).get("fluorine") or {}
        return state, f"{reason} {fluorine['text']}" if fluorine.get("text") else reason
    if distinct["status"] == "not_found":
        return "not_found", decided["reason"]
    if not decided["before"]:   # no HSQC, ¹³C or COSY spectrum: the ¹⁹F spectrum is what shows it
        return "found", decided["reason"]
    _, other = _other_spectra(dict(row, distinct=dict(distinct, status=decided["before"])), names, fragments)
    if distinct["status"] == "unclear":
        return "tentative", (f"{decided['reason']} But {other[0].lower()}{other[1:]} The spectra disagree, so it is "
                             "neither counted as found nor ruled out.")
    return "found", f"{decided['reason']} {other}"


def _other_spectra(row, names=None, fragments=None):
    """(state, reason) from the HSQC, 13C, COSY, HMBC and 1H spectra."""
    if not row or not row.get("eligible"):
        reason = (row or {}).get("reason") or "It has no predicted shifts in the solvent of this spectrum."
        return "not_checked", LEFT_OUT.get(reason, reason)
    distinct = row.get("distinct")
    if not distinct:
        fit = row.get("mixture_fit")
        family = (row.get("claims") or {}).get("family")
        if (fit or {}).get("group"):   # a member of a look-alike set: the set carries the word (``group_word``)
            said = "One of a look-alike set the ¹H spectrum cannot tell apart: the set's word stands for it."
            if family:   # a diastereomer: its family's sets and whether anything here assigns them
                from .claims import family_sentence
                said = f"{said} {family_sentence(family)}"
            return "apart", said
        partners = [(names or {}).get(identifier, identifier) for identifier in (fit or {}).get("trades_with", [])]
        state, reason = _proton_only(fit, own_fragments(fragments, row["candidate_id"]), partners, row.get("resolved_multiplets"), row.get("claims"))
        if family and state != "not_found":   # a diastereomer: its family's sets and whether anything here assigns them
            from .claims import family_sentence
            reason = f"{reason} {family_sentence(family)}"
        return state, reason
    status, pattern = distinct["status"], row.get("pattern") or {}
    library = row.get("library")   # its shifts were measured in an earlier analysis (measured_library)
    where = f" where it was measured in {library.get('from_analysis') or 'an earlier analysis'}" if library else ""
    if status == "indistinguishable":
        if not distinct["shares_with_names"]:   # only an HMBC or a COSY could show it, none of its cross-peaks is seen, and a missing one says nothing
            return "not_checked", "None of its cross-peaks is seen, and these spectra cannot rule it out. An HSQC or ¹³C spectrum would settle it."
        leader = (names or {}).get(distinct.get("alternative_of"))
        return "apart", (f"It fits, but every signal it has is shared with {_listed(distinct['shares_with_names'])}"
                         + (f"; where they coincide with {leader}'s, which is better established (scheme, standard or solvent "
                            "before rules before consultation), they count for it." if leader else "."))
    if status == "not_found":
        if not distinct["missing"]:   # every signal it predicts lies where a compound that was found has its peaks
            return "not_found", "No peak is left for it once the compounds that were found are accounted for."
        floor = (distinct.get("floor") or {}).get("sentence")   # what it could have missed
        return "not_found", (f"It is not{where}: no peak near {_places(distinct['missing'])}." if library
                             else f"Its own signal is missing: no peak near {_places(distinct['missing'])}.") + (
                            f" {floor[:-1]}: less of it than that could still be there, or its signals lie away from "
                            "their predicted places." if floor else "")
    if status == "unclear":
        if distinct.get("stated"):   # screening_workflow._cap_stated
            return "tentative", (f"Its signals are seen ({_places(distinct['seen'])}) at the shifts as assigned by the consultation, "
                                 "which read them off these spectra: agreement is not independent evidence. Shifts measured "
                                 "elsewhere or its mass in the LC-MS run would confirm it.")
        if distinct["near"]:
            return "tentative", f"A peak lies near its own signal ({_places(distinct['near'])}), but not close enough to count."
        if library:
            return "tentative", (f"Too few of its signals are{where}" + (f": only {_places(distinct['seen'])}." if distinct["seen"] else "."))
        return "tentative", ("Too few of its signals have a peak of their own to count it as found"
                             + (f": only {_places(distinct['seen'])}." if distinct["seen"] else "."))
    partner = distinct.get("mass_partner")
    if partner:   # screening_workflow._lcms_partner: a strong LC-MS case beside an unclear NMR one
        clues = case_clues(partner)
        own = (f"its own signal is seen ({_places(distinct['seen'])})" if distinct.get("seen") else
               f"its signals lie near peaks ({_places(distinct['near'])})" if distinct.get("near") else
               "its signals coincide with those of compounds of another mass")
        when = (f" at {partner['retention_time_min']:.2f} min" if partner.get("retention_time_min") is not None else "") + (
            f" in the sibling sample {partner['sibling']}" if partner.get("sibling") else "")
        return "found", f"NMR and LC-MS together: {own}, and its mass is seen{when} ({clues})."
    if nmr_supports(row):
        fit = distinct.get("fit") or {}
        return "found", (f"Seen{where}: {fit['seen']} of {fit['signals']} measured signals, such as {_places(distinct['seen'])}."
                         if fit.get("measured") else f"Its own signal is seen: {_places(distinct['seen'])}.")
    return "tentative", (f"Its own signal is seen ({_places(distinct['seen'])}), but only {pattern.get('matched')} of "
                       f"{pattern.get('total')} predicted signals have a peak.")


def headline(states, unexplained=0):
    """One line for the whole sample, for example "4 compounds found · 1 possibly there · 12 signals not explained"."""
    words = PHRASES
    parts = []
    for state in ORDER:   # the first state that has compounds carries the noun: "5 compounds possibly there · 1 not found"
        count = sum(1 for item in states if item == state)
        if count:
            parts.append(f"{count} {words[state]}" if parts else f"{count} compound{'' if count == 1 else 's'} {words[state]}")
    if not parts:
        parts = ["No compound has been compared yet"]
    if unexplained:
        parts.append(f"{unexplained} signal{'' if unexplained == 1 else 's'} not explained")
    return " · ".join(parts)
