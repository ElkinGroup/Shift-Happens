"""What is in the flask, for the workbench's "In the flask" panel and the report.

One row per compound the analysis speaks for: its result word, its amount on the stated basis, a mark for each
technique, where it came from and its LC peak; below them how much of the 1H integral and of the UV area the listed
compounds explain, and what is left open. Everything is read from what the analysis saved: nothing is measured
again. No Qt, so the report and a batch can use it too.
"""
from __future__ import annotations

TECHNIQUES = ("¹H", "¹³C", "¹⁹F", "³¹P", "HSQC", "HMBC", "COSY", "LC-MS", "UV")   # the marks, in the order of their columns
IN_FLASK = ("found", "tentative", "lcms", "apart")   # result states listed as in the flask; the others go in one line under them
MERGE_PPM = {"1H": .03, "13C": .3, "19F": .05, "31P": .05}  # open peaks this close are one signal (a multiplet's lines)
MOST_OPEN = 12                                   # open signals listed per spectrum
LONG_RANGE = ("HMBC", "COSY")   # maps whose unassigned cross-peaks are mostly listed compounds' unpredicted ones: not listed as open
STATE_ORDER = {"found": 0, "tentative": 1, "lcms": 2, "apart": 3}
EQUAL_SHARE = .01         # two compounds' amounts this close are flagged as probably read from the same signals
FRAGMENT = "signal-fragment"   # the records of the fragments built from open signals (sample_id the timepoint)
ORIGIN_WORDS = {"scheme": "scheme", "drawn": "drawn by you", "suggested by the app": "rule",
                "suggested by the consultation": "consultation", "suggested by the detailed analysis": "full analysis",   # the mode's name before 2026-11-25 (``detailed.ORIGINS``)
                "suggested by the Analysis": "full analysis"}
BY_WORDS = {"chosen": "set to 1 by you", "intended product": "the intended product", "analysis": "set to 1 by the full analysis",
            "largest found compound": "the largest compound found", "largest compound": "the largest compound measured",
            "largest scheme compound": "the largest compound of the scheme"}


SOURCE_ANALYSIS = "the Analysis"   # consult.SOURCE_ANALYSIS, named here so that this module imports no model code


def _source_note(result) -> str:
    from .consult import source_note
    return source_note(result)


def basis(reference: dict | None, names: dict, standard_id: str | None) -> dict | None:
    """The unit of the amounts in words: ``{"id", "name", "by", "short", "sentence"}``, None before any amount.
    ``short`` fits a column header ("per mesitylene"); ``sentence`` says what the numbers are."""
    if not reference or not reference.get("id"):
        return None
    name = names.get(reference["id"], "the reference compound")
    standard = reference["id"] == standard_id
    why = "the internal standard" if standard else BY_WORDS.get(reference.get("by"), "the reference")
    if reference.get("source") == "analysis":   # the amounts are the Analysis's: its own measurements, in the unit shown
        return {"id": reference["id"], "name": name, "by": "internal standard" if standard else reference.get("by"), "short": f"per {name}",
                "sentence": f"Amounts are mol per mol {name} ({why}), as the full analysis measured them; a range is its own. "
                            "Choose another compound under \"Amounts relative to\" to see them per that compound. Ratios are not yields"
                            + ("." if standard else f" unless the amount of {name} that was charged is known: state it as the internal standard.")}
    sentence = (f"Amounts are mole ratios to {name} ({why}) = 1, per hydrogen from ¹H integrals; the range is the spread over "
                "the signals each was integrated from. Ratios are not yields."
                + ("" if standard else " No internal standard is the unit, so a ratio says nothing of how much was loaded."))
    return {"id": reference["id"], "name": name, "by": "internal standard" if standard else reference.get("by"),
            "short": f"per {name}", "sentence": sentence}


def build(store, rows: list[dict], timepoint_id: str, standard_id: str | None, tables: dict, tubes: list[dict]) -> dict:
    """The flask of one timepoint (pure but for the LC-MS run read from ``store``).

    ``rows`` are the session's ``structures()`` (each with its ``result`` for this timepoint), ``tables`` {compound id:
    ``evidence.table``} and ``tubes`` the measured tubes (``tubes.current``'s). Returns ``{"timepoint_id", "rows",
    "not_found", "basis", "explained_1h", "explained_uv", "balance", "open_components", "open_signals"}``; each row
    ``{id, name, smiles, molblock, marker, word, state, amount, low, high, by ("NMR", "UV" or ""), how (the basis in
    words), flags: [sentence], mmol, percent (when the unit is the standard and the conditions give its amount and the
    loading), marks: {technique: says}, origin, steps (a mechanism's, H4), lc: {minutes, mz, uv_share} | None, forms:
    [{id, name, amount, word, reason}]}``: a compound's other forms are folded into its row (``_folded``). ``fragments``
    are the records of the fragments built from open signals; ``assumption`` the amount of standard and loading the mmol assume. The session adds ``open_signals`` from its spectra's owners (``open_signals``),
    ``balance`` and ``scheme_check`` (``balance``, ``scheme_check``)."""
    from .evidence import families
    names = {row["id"]: row["name"] or row["smiles"] for row in rows}
    listed = [row for row in rows if row["listed"] and row["result"]]
    lc = _lcms(store, timepoint_id, rows)
    tube = next((item for item in tubes if item["sample_id"] == timepoint_id and item.get("measured")), None)
    measured = {row["id"]: row for row in (tube or {}).get("measured", {}).get("rows", [])}
    candidates = {item["id"]: item for item in store.list("candidate")}
    kept, missing, reference = [], [], None
    for row in listed:
        result = row["result"]
        if result["state"] not in IN_FLASK:
            missing.append(names[row["id"]])
            continue
        reference = reference or result.get("ratio_reference")
        marks = {item["technique"]: item["says"] for item in (tables.get(row["id"]) or {}).get("by", [])}
        place = lc["places"].get(row["id"])
        if place and place.get("uv_share") is not None:
            marks["UV"] = "supports"
        amount, how = _amount(result, measured.get(row["id"]) or {})
        candidate = candidates.get(row["id"], {})
        kept.append({"id": row["id"], "name": names[row["id"]], "smiles": row["smiles"], "molblock": row["molblock"],
                     "marker": row["marker"], "word": result["word"], "state": result["state"], **amount, "how": how,
                     "signals_how": signals_how(measured.get(row["id"]) or {}) if amount["by"] == "NMR" else "",
                     # whose word it is (Claude decides the undecided): the screens say so; the reply's amount is its own
                     "source": result.get("source", ""), "source_note": _source_note(result), "judged_amount": result.get("judged_amount"),
                     "analysis": result.get("analysis"),   # the Analysis's entry, for the rows it counted as one (_by_analysis)
                     "flags": [] if result.get("analysis") or amount["by"] == "Claude" else list((measured.get(row["id"]) or {}).get("flags") or []), "marks": marks,
                     "origin": "standard" if row["id"] == standard_id else "; ".join(   # one compound entered twice: both
                         ORIGIN_WORDS.get(part, part) for part in row["origin"].split("; ")),          # origins (stereo_duplicates)
                     "steps": _steps(candidate), "lc": place, "forms": []})
    told, kept = _by_analysis([row for row in kept if row["analysis"]]), [row for row in kept if not row["analysis"]]
    kept = _folded(kept, families([candidates[row["id"]] for row in kept if row["id"] in candidates]), candidates)
    kept = _isomers(kept, ((tube or {}).get("measured") or {}).get("isomers") or []) + told
    unit = basis(reference or (tube or {}).get("reference"), names, standard_id)
    assumption = _yields(kept, unit, nmr_yield(store, unit["name"]) if unit else None, candidates)
    _flag_equal(kept)
    # an Analysis's rows in its order: the compound the amounts are relative to, the compounds, then the medium
    kept.sort(key=lambda item: ((item.get("analysis") or {}).get("place", 1), item["amount"] is None, -(item["amount"] or 0.),
                                STATE_ORDER[item["state"]], item["name"].lower()))
    left = tube.get("unassigned") if tube else None
    total = sum(item["total_hydrogens"] for item in left or ())
    fragments = [{"id": item["id"], "text": item["text"], "per_standard": item.get("per_standard"), "signals": list(item.get("signals") or [])}
                 for item in store.list(FRAGMENT, sample_id=timepoint_id)]
    return {"timepoint_id": timepoint_id, "rows": kept, "not_found": missing, "basis": unit, "assumption": assumption,
            "fragments": fragments,
            "explained_1h": 1 - sum(item["unassigned_hydrogens"] for item in left) / total if left and total > 0 else None,
            "explained_uv": lc["explained_uv"], "open_components": lc["open"]}


def _steps(candidate) -> list[str]:
    """A mechanism's steps in words (``mechanism``'s candidates); [] for any other ("steps" is a count on a rule's)."""
    steps = candidate.get("steps")
    return [str(step) for step in steps] if isinstance(steps, list) else []


def signals_how(measured: dict) -> str:
    """What is behind an NMR amount, signal by signal: where it is, the hydrogens it was counted as and the amount it
    gives ("6.95 ppm as 8 H: 1.01; 4.57 ppm as 4 H: 0.55, not used"). A wrong count shows here: the anthracene
    photodimer's three signals stood as 1 H each (2026-11-26) and nothing on screen said so."""
    said = []
    for signal in measured.get("signals") or []:
        if signal.get("observed_ppm") is None or not signal.get("hydrogens"):
            continue
        amount = f": {signal['amount']:.2f}" if signal.get("amount") is not None else ""
        said.append(f"{signal['observed_ppm']:.2f} ppm as {signal['hydrogens']:g} H{amount}" + ("" if signal.get("used") else ", not used"))
    return "Signal by signal (hydrogens counted, amount each gives): " + "; ".join(said) + "." if said else ""


def _amount(result, measured) -> tuple[dict, str]:
    """({amount, low, high, by}, how it was read) of one compound: its NMR amount ("by NMR (3 signals, spread 12 %)"),
    else the UV estimate the second pass of Analyze wrote beside it ("about 0.09 by UV, calibrated on styrene", H2).
    Where an Analysis judged the compound the amount is the Analysis's, or none: the app's own is in another unit."""
    if result.get("source") == SOURCE_ANALYSIS:
        told = result["analysis"]
        return ({"amount": None if told["low"] is None else (told["low"] + told["high"]) / 2, "low": told["low"], "high": told["high"],
                 "by": "Analysis" if told["low"] is not None else ""}, told["how"])
    if result.get("ratio_by") == "reply":   # Claude's amount leads, as its word does; the app's own is in the sentence
        return {"amount": result["ratio"], "low": None, "high": None, "by": "Claude"}, result.get("ratio_text") or ""
    if result.get("ratio_by") == "reply bound":   # Claude gave the most there can be, no amount
        return {"amount": None, "low": None, "high": result["at_most"], "by": "Claude"}, result.get("ratio_text") or ""
    if result.get("ratio") is not None:
        used = sum(1 for signal in measured.get("signals") or [] if signal.get("used"))
        spread = measured.get("spread")
        low, high = result.get("low"), result.get("high")
        apart = (f", spread {100 * spread:.0f} %" if spread <= 1 else    # past 100 % a percentage says nothing: how many times
                 f", its signals differ {high / low:.0f}-fold" if low and high else "") if spread is not None and used > 1 else ""
        how = f"by NMR ({used} signal{'' if used == 1 else 's'}{apart})"
        # the two estimates apart (``amounts.FIT_DISAGREES``) are said where the amount's basis is read, not only as
        # a mark beside the number: a 2.9 to 1 mixture stood as 23 to 1 with the fit's 0.36 one hover away
        disagree = next((flag for flag in measured.get("flags") or [] if flag.startswith("fit and integral disagree")), "")
        how += f"; {disagree}" if disagree and used else ""
        return {"amount": result["ratio"], "low": result.get("low"), "high": result.get("high"), "by": "NMR"}, how if used else "by NMR"
    uv = measured.get("uv") or {}
    if uv.get("per_standard") is not None:
        how = f"by UV at {uv['wavelength']:.0f} nm, calibrated on {uv['calibrant']}" if uv.get("wavelength") else f"by UV, calibrated on {uv['calibrant']}"
        return {"amount": uv["per_standard"], "low": None, "high": None, "by": "UV"}, how
    return {"amount": None, "low": None, "high": None, "by": ""}, uv.get("note") or ""


def _folded(rows, family, candidates) -> list[dict]:
    """A compound and its other forms in the flask (``form_of``, ``evidence.families``) as one row: the parent's (the
    member that is no form, else the largest), the forms listed under it, the amounts summed, the best word and marks."""
    groups = {}
    for row in rows:
        groups.setdefault(family.get(row["id"], row["id"]), []).append(row)
    folded = []
    for members in groups.values():
        members.sort(key=lambda row: (bool(candidates.get(row["id"], {}).get("form_of")), -(row["amount"] or 0.)))
        parent = dict(members[0])
        if len(members) > 1:
            amounts = [row["amount"] for row in members if row["amount"] is not None]
            parent["amount"] = sum(amounts) if amounts else None
            parent["low"] = sum(row["low"] for row in members if row["low"] is not None) if amounts else None
            parent["high"] = sum(row["high"] for row in members if row["high"] is not None) if amounts else None
            best = min(members, key=lambda row: STATE_ORDER[row["state"]])
            parent["word"], parent["state"] = best["word"], best["state"]
            for row in members[1:]:
                for technique, says in row["marks"].items():
                    if technique not in parent["marks"] or says == "supports":
                        parent["marks"][technique] = says
            parent["forms"] = [{"id": row["id"], "name": row["name"], "amount": row["amount"], "word": row["word"],
                                "reason": candidates.get(row["id"], {}).get("note") or ""} for row in members[1:]]
            parent["how"] = "summed over its forms"
        folded.append(parent)
    return folded


WORD_RANK = {"Found": 0, "Likely": 1, "Possibly": 2}   # an Analysis's words for what is in the flask, strongest first


def _by_analysis(rows) -> list[dict]:
    """The rows an Analysis judged, as it counted them (one row with their sum): the listed
    stereoisomers of one compound it recorded are one row under its name, with its amount once; compounds it could not
    tell apart and measured together (its ``set``) are one row named for the set, with their sum. The members are listed
    under the row as its forms; ``shares`` are the listed structures that share the row's amount, each stereoisomer its
    own (``{name, smiles, molblock, label}``), for a drawing that shows every one of them."""
    groups = {}
    for row in rows:
        told = row["analysis"]
        groups.setdefault(("set", told["set"]) if told["set"] else ("compound", told["key"] or row["id"]), []).append(row)
    made = []
    for (kind, name), members in groups.items():
        # the strongest word leads and is the row's (Likely and Possibly are one state: by the word)
        members.sort(key=lambda row: (STATE_ORDER[row["state"]], WORD_RANK.get(row["word"], len(WORD_RANK))))
        told = members[0]["analysis"]
        low, high = (told["set_low"], told["set_high"]) if kind == "set" else (told["low"], told["high"])
        # every listed structure that shares the amount, each diastereomer its own with its stereocentres marked
        # explicitly; its label is what its name adds to the compound's ("cis")
        keys = [row["analysis"]["key"] for row in members]

        def label(row):
            """What stands under one framed structure: what tells a stereoisomer from the others of its compound ("cis",
            the end of its name). The compounds of a set have no numbers of their own to show: only their sum is known."""
            last = row["name"].rsplit(", ", 1)[-1] if ", " in row["name"] else ""
            return last if keys.count(row["analysis"]["key"]) > 1 and len(last) <= 14 else ""

        shares = [{"name": row["name"], "smiles": row["smiles"], "molblock": row["molblock"], "label": label(row)}
                  for row in members] if len(members) > 1 else []
        named = list(dict.fromkeys(row["analysis"]["name"] for row in members))   # the compounds, each once
        # a set's row has the set's own word, where the report gave the set one: each member alone is only possible;
        # a report saved before sets had a word: its strongest member's
        word = told.get("set_word") if kind == "set" else ""
        parent = dict(members[0], **({"word": word, "state": told["set_state"]} if word else {}), name=(told["set_name"] or " and/or ".join(named))
                      if kind == "set" else told["name"] or members[0]["name"],
                      amount=None if low is None else (low + high) / 2, low=low, high=high, by="Analysis" if low is not None else "",
                      marks=dict(members[0]["marks"]), shares=shares,
                      # an amount the Analysis wrote that is no number of moles ("0.026 H"): shown as written
                      amount_text=(told["set_text"] if kind == "set" else told["text"]) if low is None else "")
        if kind == "set":
            parent["how"] = "by the full analysis, for the compounds it could not tell apart, together"
        for row in members[1:]:
            for technique, says in row["marks"].items():
                if technique not in parent["marks"] or says == "supports":
                    parent["marks"][technique] = says
        if len(members) > 1 or kind == "set":
            parent["forms"] = [{"id": row["id"], "name": row["name"], "amount": None, "word": row["word"],
                                "reason": "measured together by the full analysis" if kind == "set" else "its stereoisomers are not told apart"}
                               for row in members]
        made.append(parent)
    return made


def _isomers(rows, found) -> list[dict]:
    """The members of a diastereomer family or a look-alike set of families (``isomers.rows``) as one row, named for
    the set ("Product 1, Product 2 or Product 3 together"), with its amount; its members listed under it as forms."""
    for entry in found:
        members = [row for row in rows if row["id"] in entry["covers"]]
        if not members:
            continue
        members.sort(key=lambda row: STATE_ORDER[row["state"]])
        parent = dict(members[0], name=entry["name"], amount=entry["amount"], low=entry["low"], high=entry["high"], by="NMR",
                      how=entry["isomers"]["text"], isomers=entry["isomers"],
                      forms=[form for row in members for form in [{"id": row["id"], "name": row["name"], "amount": None, "word": row["word"],
                                                                   "reason": "cannot be told apart"}] + row["forms"]][1:])
        rows = [row for row in rows if row["id"] not in entry["covers"]] + [parent]
    return rows


def nmr_yield(store, name: str) -> dict | None:
    """What makes an amount per mole of the internal standard an NMR yield, or None. Amounts are
    NMR yields only if the user specifies the standard and starting material. So: the conditions give the amount of the
    standard (``name``, the declared one; its line by the scheme writes the clause), and they give the amount of a
    starting material of the scheme in the same unit; in equivalents a starting material is 1 unless the conditions
    say otherwise (``flask_balance.inputs``).

    ``{"percent": percent per mole per mole of standard (None while the starting material's amount is missing), "of":
    the limiting starting material's name, "inputs": {canonical SMILES of each thing put in: the same factor against
    its own charge, None where its charge is not stated in that unit}, "mmol": the standard's mmol or None,
    "sentence": what was stated, in words}``. A percent of the limiting starting material is a yield only of what the
    reaction made; of something put in, the percent is of its own charge, and reads as what is left."""
    from . import flask_balance
    from .tubes import yield_percent
    entries = flask_balance.inputs(store)
    given = next((entry["charged"] for entry in entries if entry["role"] == "standard" and entry["charged"]), None)
    if given is None or not given["amount"]:
        return None
    substrates = [entry for entry in entries if entry["role"] == "substrate"]
    charged = [entry for entry in substrates if entry["charged"] and entry["charged"]["unit"] == given["unit"] and entry["charged"]["amount"]]
    own = {entry["smiles"]: yield_percent(given["amount"], entry["charged"]["amount"])[0]
           if entry["charged"] and entry["charged"]["unit"] == given["unit"] and entry["charged"]["amount"] else None
           for entry in entries if entry["smiles"] and entry["role"] != "standard"}
    found = {"percent": None, "of": "", "inputs": own, "mmol": given["amount"] if given["unit"] == "mmol" else None,
             "sentence": f"mmol assume {given['amount']:g} mmol of {name}, as the conditions state. An NMR yield also needs the "
                         "starting material's amount in mmol in the conditions."}
    if not charged:
        return found if found["mmol"] else None
    limiting = min(charged, key=lambda entry: entry["charged"]["amount"])
    return dict(found, percent=yield_percent(given["amount"], limiting["charged"]["amount"])[0], of=limiting["name"],
                sentence=f"NMR yields are against {limiting['name']} ({limiting['charged']['amount']:g} {given['unit']}), with {name} at "
                         f"{given['amount']:g} {given['unit']}, as the conditions state.")


def yield_words(amount: float, stated: dict, smiles: str | None) -> tuple[float | None, str]:
    """The percent and its words for ``amount`` moles per mole of standard: "62 % NMR yield" of a compound the
    reaction made, "38 % left" of something put in (of its own charge), (None, "") where that charge is not stated."""
    if smiles in stated["inputs"]:
        factor = stated["inputs"][smiles]
        return (None, "") if factor is None else (amount * factor, f"{amount * factor:.0f} % left")
    return amount * stated["percent"], f"{amount * stated['percent']:.0f} % NMR yield"


def _yields(rows, unit, stated, candidates) -> str:
    """mmol and the NMR yield beside each amount when the unit is the internal standard and the chemist stated what a
    yield needs (``nmr_yield``: ``stated``); what was stated, in words ("" when nothing). More than was put in
    (``tubes.yield_percent``) is flagged."""
    from .tubes import _canonical, yield_percent
    if not unit or unit["by"] != "internal standard" or not stated:
        return ""
    for row in rows:
        if row["amount"] is None:
            continue
        if stated["mmol"]:
            row["mmol"] = row["amount"] * stated["mmol"]
        if stated["percent"]:
            row["percent"], row["percent_words"] = yield_words(row["amount"], stated, _canonical((candidates.get(row["id"]) or {}).get("smiles")))
            if yield_percent(row["percent"] or 0., 100.)[1]:
                row["flags"].append(f"{row['percent']:.0f} % of the loading: more than was put in, so the amount or the loading is in doubt")
    return stated["sentence"]


def _flag_equal(rows) -> None:
    """Two compounds with the same amount (within ``EQUAL_SHARE``) were probably read from the same signals: both say so."""
    for row in rows:
        same = [other["name"] for other in rows if other is not row and row["amount"] and other["amount"]
                and row["by"] == other["by"] == "NMR" and abs(row["amount"] - other["amount"]) <= EQUAL_SHARE * row["amount"]]
        if same:
            row["flags"].append(f"equal to the amount of {', '.join(same)}: probably read from the same signals")


def balance(store, timepoint_id, screen=None) -> list[dict]:
    """The groups of the timepoint's balance per group (``tubes.balance``, with the standard's amount and the loading the
    conditions give, as the analysis takes them), [] when it cannot be made. ``screen``: the analysis's own comparison
    when the caller has it already."""
    from . import tubes
    from .batch import loading_mmol, standard_mmol
    conditions = ((store.list("reaction") or [{}])[-1]).get("conditions") or ""
    try:
        return next((entry["groups"] for entry in tubes.balance(store, standard_mmol(conditions), loading_mmol(conditions), screen)
                     if entry["sample_id"] == timepoint_id), [])
    except Exception:   # no standard measured, no reference: no balance
        return []


def scheme_check(store, timepoint_id) -> str:
    """The sentence the analysis saved when the reaction tube does not match its scheme (``tubes.SCHEME_CHECK``, kept
    for the scheme it was made for), "" when it matches, for a corrected scheme and for any other timepoint."""
    from . import tubes
    from .models import input_hash
    reaction = (store.list("reaction") or [{}])[-1]
    scheme = input_hash({key: reaction.get(key) for key in ("reactants", "products")})
    return next((record["sentence"] for record in store.list(tubes.SCHEME_CHECK, id=timepoint_id) if record.get("scheme") == scheme), "")


SUMMARY_STATES = ("found", "tentative", "lcms", "apart")   # counted in the summary line, in result_text.PHRASES


def summary_line(flask, counts: bool = True) -> str:
    """The flask in one line ("6 compounds: 5 tentative, 1 cannot be told apart · 2 seen by LC-MS only · 5 % of the ¹H
    signal unexplained · 2 signals open · unit: mesitylene (internal standard)"); without ``counts`` (the short
    report, whose headline counts the compounds) it starts at the unexplained share."""
    rows = flask["rows"]
    states = [row["state"] for row in rows]
    from .result_text import PHRASES
    words = [f"{states.count(state)} {PHRASES[state]}" for state in SUMMARY_STATES if states.count(state)]
    parts = [f"{len(rows)} compound{'' if len(rows) == 1 else 's'}" + (": " + ", ".join(words) if words else "")] if counts else []
    if flask["explained_1h"] is not None:
        parts.append(f"{100 * (1 - flask['explained_1h']):.0f} % of the ¹H signal unexplained")
    opened = len(flask.get("open_signals") or []) + len(flask["open_components"])
    if opened:
        parts.append(f"{opened} signal{'' if opened == 1 else 's'} open")
    if flask.get("fragments"):
        parts.append(f"{len(flask['fragments'])} fragment{'' if len(flask['fragments']) == 1 else 's'} built from them")
    basis = flask["basis"]
    if basis:
        parts.append(f"unit: {basis['name']}" + (" (internal standard)" if basis["by"] == "internal standard" else ""))   # why: the basis sentence
    return " · ".join(parts)


def balance_words(groups) -> str:
    """The balance in one line ("Balance: aryl 92 %, acetyl 61 % short"); "" without one."""
    if not groups:
        return ""
    return "Balance per group: " + ", ".join(f"{item['group']} {100 * item['share']:.0f} %" + (f" {item['flag']}" if item["flag"] else "")
                                             for item in groups)


def _lcms(store, timepoint_id, rows) -> dict:
    """Where each listed compound's mass is seen in the timepoint's LC-MS run, the share of the UV area the listed
    compounds explain, and the run's components no listed compound explains."""
    from . import lc_table, lcms
    from .headless import open_mass_words, run_settings
    from .providers import load_settings
    found = {"places": {}, "explained_uv": None, "open": []}
    run = run_settings(store, timepoint_id, load_settings(store))
    if not run or not run.get("lcms_peaks"):
        return found
    try:
        saved = lcms.saved_run(run, store.read_artifact(run["lcms_traces"]) if run.get("lcms_traces") else None)
        parts = lcms.components(saved, listed=False) if any(item["kind"] == "MS" and len(item["time_min"]) for item in saved["detectors"]) else []
    except Exception:   # a run kept in an older form: its compounds' places only
        saved, parts = {"peaks": run["lcms_peaks"]}, []
    structures = [{"id": row["id"], "name": row["name"], "smiles": row["smiles"], "role": row["role"]} for row in rows if row["listed"]]
    fits, _, _ = lc_table.matches(saved, structures, [], float(run.get("mz_tolerance_da", .3)), run.get("ms_polarity", "+"))
    owners = {}   # component id -> listed compound ids whose matched ions are its own (components can share a time)
    for part in parts:
        for fit in fits.get(round(part["retention_time_min"], 4), []):
            if any(abs(mz - ion["mz"]) <= .35 for mz in fit["mz"] for ion in part["ions"]):
                owners.setdefault(part["id"], []).append(fit["id"])
    for minutes, items in fits.items():
        for fit in items:
            if fit["reagent_adduct"] or fit["id"] in found["places"]:
                continue
            part = next((part for part in parts if fit["id"] in owners.get(part["id"], [])), None)
            found["places"][fit["id"]] = {"minutes": minutes, "mz": fit["mz"][0] if fit["mz"] else None,
                                          "uv_share": ((part or {}).get("uv") or {}).get("share")}
    shown = [part for part in parts if part.get("listed", True)]
    absorbing = [part for part in shown if (part.get("uv") or {}).get("share")]
    if absorbing:
        found["explained_uv"] = sum(part["uv"]["share"] for part in absorbing if part["id"] in owners) / sum(part["uv"]["share"] for part in absorbing)
    found["open"] = [{"minutes": part["retention_time_min"], "mass": part.get("neutral_mass"), "ionizes": part.get("ionizes", True),
                      "uv_share": (part.get("uv") or {}).get("share"), "contaminant": part.get("contaminant"),
                      # what the second pass made of the mass, "" when it kept nothing of it
                      "fits": open_mass_words(store, timepoint_id, minutes=part["retention_time_min"])}
                     for part in shown if part["id"] not in owners and not part.get("contaminant")]
    return found


def open_signals(spectra: dict) -> list[dict]:
    """The signals no one owns, from each spectrum's ``Session.signal_owners`` (``spectra``: {experiment id: (name,
    kind ("1H", "HSQC"...), isotopes, owners)}): open picked peaks within ``MERGE_PPM`` of each other are one signal (a multiplet's lines), and
    every one the picker took (5 times the noise) is a signal, none cut by the tallest's share. HMBC and COSY maps are left out (``LONG_RANGE``). The tallest first in each spectrum, at most ``MOST_OPEN``, 1D spectra first:
    ``[{"kind", "experiment_id", "signal": {"ppm", "ppm2"}, "text"}]``."""
    found = []
    for experiment_id, (name, kind, isotopes, owners) in sorted(spectra.items(), key=lambda item: len(item[1][2])):
        if kind in LONG_RANGE:
            continue
        tallest = max((item["height"] for item in owners if item["kind"] in ("compound", "open")), default=0.)
        groups = []
        for item in sorted((item for item in owners if item["kind"] == "open"), key=lambda item: item["position"][0]):
            last = groups[-1] if groups else None
            if last and all(abs(item["position"][axis] - last[-1]["position"][axis]) <= MERGE_PPM.get(isotope, .03)
                            for axis, isotope in enumerate(isotopes[:len(item["position"])])):
                last.append(item)
            else:
                groups.append([item])
        kept = []
        for group in groups:
            height = max(item["height"] for item in group)
            if tallest:   # every open signal the picker took (5 times the noise), none cut by the tallest's share
                middle = [sum(item["position"][axis] for item in group) / len(group) for axis in range(len(group[0]["position"]))]
                kept.append((height, middle, len(group)))
        for height, middle, lines in sorted(kept, reverse=True)[:MOST_OPEN]:
            label = kind
            where = " / ".join(f"{value:.2f}" for value in middle) + " ppm"
            found.append({"kind": label, "experiment_id": experiment_id, "signal": {"ppm": middle[0], "ppm2": middle[1] if len(middle) > 1 else None},
                          "text": f"{name}: a signal at {where}" + (f" ({lines} lines)" if lines > 1 else "")
                                  + f", {100 * height / tallest:.0f} % of the tallest compound peak; no listed or known compound explains it."})
    return found
